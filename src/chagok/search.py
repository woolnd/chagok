"""검색: 검색어 하나로 노트 조각을 찾아온다.

흐름
    검색어 → search (BM25 상위 10 + 벡터 상위 10 → RRF로 합쳐 10개) → rerank (리랭커로 3개만)
    make_find: store/와 모델을 한 번 불러 find(검색어)로 묶어 줌 (주말 흐름·실험·위키가 씀)

규칙 (기획서 처음 값)
    - top-k 10, BM25(kiwi 형태소) + 벡터를 RRF로 합침, HNSW ef_search 64
    - 리랭커 bge-reranker-v2-m3, 3개 남김 (4개 비교 후 결정)
"""

import json
import math
from collections import Counter

import faiss
from kiwipiepy import Kiwi
from sentence_transformers import CrossEncoder, SentenceTransformer

from chagok.store import EF_SEARCH, EMBED_MODEL, HNSW_M, ROOT, STORE, same_chunk, tokenize

TOP_K = 10
RRF_K = 60  # RRF 점수 = 1 / (RRF_K + 등수)

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_KEEP = 3
RERANK_MAX_LEN = 1024  # 검색어 + 조각 토큰 수 상한 (비교할 때 쓴 값)

# BM25 보통 값: K1 = 같은 단어가 여러 번 나올 때 점수가 얼마나 더 오를지, B = 긴 조각을 얼마나 깎을지
BM25_K1 = 1.5
BM25_B = 0.75


def load_store() -> tuple[list[dict], list[list[str]], faiss.Index]:
    """store/의 조각 원본, BM25 단어 목록, FAISS 인덱스 (i번째 = i번째 조각)."""
    chunks = json.loads((STORE / "chunks.json").read_text(encoding="utf-8"))
    tokens = json.loads((STORE / "bm25_tokens.json").read_text(encoding="utf-8"))
    return chunks, tokens, faiss.read_index(str(STORE / "faiss.index"))


def bm25_scores(query: list[str], docs: list[list[str]]) -> list[float]:
    """조각마다 BM25 점수: 단어마다 드문가(idf) × 많이 나오나(tf, 점점 덜 오름) × 길이 보정을 더한다.

    idf(q) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * 조각 길이 / 평균 길이)),  idf = log((N - n + 0.5) / (n + 0.5) + 1)
    """
    N = len(docs)
    avg_len = sum(len(d) for d in docs) / N
    n = Counter(w for d in docs for w in set(d))

    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0
        for q in query:
            if q in tf:
                idf = math.log((N - n[q] + 0.5) / (n[q] + 0.5) + 1)
                score += idf * tf[q] * (BM25_K1 + 1) / (tf[q] + BM25_K1 * (1 - BM25_B + BM25_B * len(d) / avg_len))
        scores.append(score)
    return scores


def search(
    query: str,
    kiwi: Kiwi,
    model: SentenceTransformer,
    chunks: list[dict],
    docs: list[list[str]],
    index: faiss.Index,
    k: int = TOP_K,
) -> list[dict]:
    """BM25 상위 k개 + 벡터 상위 k개 → RRF(등수마다 1 / (RRF_K + 등수)를 더함) → 상위 k개 조각 원본."""
    scores = bm25_scores(tokenize(kiwi, query), docs)
    bm25_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    _, vector_ids = index.search(model.encode([query], normalize_embeddings=True), k)

    rrf = {}
    for ranking in (bm25_ids, vector_ids[0].tolist()):
        for rank, i in enumerate(ranking, start=1):
            rrf[i] = rrf.get(i, 0) + 1 / (RRF_K + rank)
    return [chunks[i] for i in sorted(rrf, key=lambda i: rrf[i], reverse=True)[:k]]


def rerank(query: str, found: list[dict], reranker: CrossEncoder, keep: int = RERANK_KEEP) -> list[dict]:
    """리랭커가 (검색어, 조각)을 한 쌍씩 직접 읽고 점수를 매겨 다시 정렬, 상위 keep개만 남긴다.

    BM25·벡터는 검색어와 조각을 따로 보고 비교하지만, 리랭커는 둘을 같이 읽어서 더 정확하다.
    대신 느려서 RRF로 줄인 10개에만 쓴다. 한도(RERANK_MAX_LEN)를 넘는 조각은 뒤쪽을 못 읽는다 (store 확인에 나옴)
    """
    scores = reranker.predict([(query, chunk["text"]) for chunk in found])
    order = sorted(range(len(found)), key=lambda i: scores[i], reverse=True)[:keep]

    return [found[i] for i in order]


def make_find(top_k: int = TOP_K, keep: int = RERANK_KEEP, ef_search: int = EF_SEARCH):
    """store/와 모델을 불러 find(검색어) → 리랭크한 조각 keep개 를 만든다. (find, 전체 조각)을 돌려준다."""
    chunks, docs, index = load_store()
    index.hnsw.efSearch = ef_search
    kiwi, model = Kiwi(), SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)

    def find(query: str) -> list[dict]:
        return rerank(query, search(query, kiwi, model, chunks, docs, index, k=top_k), reranker, keep)

    return find, chunks


def first_hit_rank(ids: list[str], answers: list[str]) -> int | None:
    """검색 결과 id 목록에서 처음 맞힌 등수(1부터). 못 맞히면 None."""
    for rank, chunk_id in enumerate(ids, start=1):
        if same_chunk(chunk_id, answers):
            return rank
    return None


if __name__ == "__main__":
    # 평가 (실행: uv run python -m chagok.search)
    # 평가셋 개념 50개로 Recall@k·MRR(RRF 10개, 리랭크 후 3개), HNSW와 전부 비교(IndexFlatIP)가 겹치는 비율
    # 노트가 늘어도 같은 조건이게 평가셋을 고정한 노트 16개(EVAL_UNTIL까지)만으로 잰다
    import csv

    EVAL_UNTIL = "2026-12-03"
    assert same_chunk("a.md#제목 > 1. 소제목", ["a.md#제목 > 1. 소제목 > 세부"])
    assert not same_chunk("a.md#제목 > 1. 소제목", ["a.md#제목 > 10. 다른 소제목"])

    chunks, docs, index = load_store()
    keep = [i for i, ch in enumerate(chunks) if ch["date"] <= EVAL_UNTIL]
    vectors = index.reconstruct_n(0, index.ntotal)[keep]
    chunks, docs = [chunks[i] for i in keep], [docs[i] for i in keep]
    index = faiss.IndexHNSWFlat(index.d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = EF_SEARCH
    index.add(vectors)
    exact = faiss.IndexFlatIP(index.d)
    exact.add(vectors)

    kiwi, model = Kiwi(), SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)
    with open(ROOT / "eval" / "concepts.csv", encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    n = len(concepts)

    ranks, rerank_ranks, overlaps = {}, {}, []
    for c in concepts:
        answers = c["answers"].split(";")
        found = search(c["concept"], kiwi, model, chunks, docs, index)
        ranks[c["id"]] = first_hit_rank([ch["id"] for ch in found], answers)
        rerank_ranks[c["id"]] = first_hit_rank([ch["id"] for ch in rerank(c["concept"], found, reranker)], answers)
        v = model.encode([c["concept"]], normalize_embeddings=True)
        overlaps.append(len(set(index.search(v, TOP_K)[1][0]) & set(exact.search(v, TOP_K)[1][0])) / TOP_K)

    def report(name: str, ranks: dict, ks: tuple[int, ...]) -> str:
        recall = "  ".join(f"R@{k} {sum(r is not None and r <= k for r in ranks.values()) / n:.2f}" for k in ks)
        return f"{name}  {recall}  MRR {sum(1 / r for r in ranks.values() if r) / n:.3f}"

    print(f"개념 {n}개, 조각 {len(chunks)}개 (노트 {len({ch['file'] for ch in chunks})}개, {EVAL_UNTIL}까지)")
    print(report(f"RRF {TOP_K}개   ", ranks, (1, 3, 5, 10)))
    print(report(f"리랭크 {RERANK_KEEP}개", rerank_ranks, (1, 3)))
    print(f"HNSW vs 전부 비교 겹침 {sum(overlaps) / n:.2f}")
    misses = [f"{c['id']}({c['concept']}):{rerank_ranks[c['id']] or '-'}" for c in concepts if rerank_ranks[c["id"]] != 1]
    print("리랭크 후 1등 아님: " + (", ".join(misses) or "없음"))
