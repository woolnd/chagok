"""검색: 검색어 하나로 노트 조각을 찾아온다.

검색어를 BM25와 벡터로 각각 찾아 → RRF로 합쳐 상위 10개로 줄이고 → 리랭커로 3개만 남긴다
"""

import json
import math
from collections import Counter

import faiss
from kiwipiepy import Kiwi
from sentence_transformers import CrossEncoder, SentenceTransformer

from chagok.store import (
    EF_SEARCH,
    EMBED_MODEL,
    HNSW_M,
    ROOT,
    STORE,
    same_chunk,
    tokenize,
)

TOP_K = 10  # 1단계 검색에서 상위 몇 개 조각을 후보로 가져올지
RRF_K = 60  # RRF 점수 계산 시 상위권 순위 격차를 완화하는 기준값
RERANK_MODEL = (
    "BAAI/bge-reranker-v2-m3"  # 검색어와 조각을 나란히 읽고 재채점하는 리랭크 모델
)
RERANK_KEEP = 3  # 리랭크 후 최종적으로 남길 조각 개수
RERANK_MAX_LEN = 1024  # 검색어와 조각을 합친 토큰 수 상한

# BM25 기본 값: K1 = 같은 단어가 여러 번 나올 때 점수가 완만하게 오르도록 조절, B = 긴 조각의 점수를 깎는 정도
BM25_K1 = 1.5
BM25_B = 0.75


def load_store() -> tuple[list[dict], list[list[str]], faiss.Index]:
    """store/에 저장된 조각 원본, BM25 단어 목록, FAISS 인덱스를 불러온다."""
    chunks = json.loads((STORE / "chunks.json").read_text(encoding="utf-8"))
    tokens = json.loads((STORE / "bm25_tokens.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(STORE / "faiss.index"))
    return chunks, tokens, index


def bm25_scores(query: list[str], docs: list[list[str]]) -> list[float]:
    """키워드가 얼마나 비슷한지 조각마다 BM25 기본 공식으로 점수를 측정한다 -> idf(희귀도) × tf(빈도, 상승폭 완화) × 문서 길이 보정을 단어마다 더한다.

    [BM25 기본 공식]
    idf = log((전체 문서 수 - 단어 포함 문서 수 + 0.5) / (단어 포함 문서 수 + 0.5) + 1)
    점수 = idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * 조각 길이 / 평균 길이))
    """
    N = len(docs)  # 전체 문서 수
    avg_len = sum(len(d) for d in docs) / N  # 문서 평균 길이
    n = Counter(w for d in docs for w in set(d))  # 각 단어가 포함된 문서 수

    scores = []
    for d in docs:
        tf = Counter(d)  # 이 문서 안에서 각 단어가 나온 횟수
        score = 0.0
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
    tokens: list[list[str]],
    index: faiss.Index,
    k: int = TOP_K,
) -> list[dict]:
    """BM25 상위 k개 + 벡터 상위 k개를 RRF로 합쳐 최종 상위 k개 조각을 추린다.

    RRF(Reciprocal Rank Fusion): 서로 다른 검색기가 매긴 등수의 역수를 더해 하나로 합치는 방법.
    BM25 점수와 벡터 유사도는 단위와 범위가 달라 단순 합산이 불가능하므로,
    점수 대신 등수를 기준으로 `1 / (RRF_K + 등수)`를 더해 공정하게 결합한다.
    """
    scores = bm25_scores(tokenize(kiwi, query), tokens)
    bm25_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        :k
    ]  # 상위 등수 k만큼 인덱스 정리
    _, vector_ids = index.search(
        model.encode([query], normalize_embeddings=True), k
    )  # 상위 k개 검색

    rrf = {}
    # index.search()는 2차원으로 돌려주기에 [0]
    # bm25 상위 전체 리스트, vector 상위 전체 리스트를 돌면서 조각마다 순위를 rrf로 측정한다
    for ranking in (bm25_ids, vector_ids[0].tolist()):
        for rank, i in enumerate(ranking, start=1):
            rrf[i] = rrf.get(i, 0.0) + 1 / (RRF_K + rank)
    return [chunks[i] for i in sorted(rrf, key=lambda i: rrf[i], reverse=True)[:k]]


def rerank(
    query: str, found: list[dict], reranker: CrossEncoder, keep: int = RERANK_KEEP
) -> list[dict]:
    """리랭커가 (검색어, 조각)을 읽고 점수를 매겨 다시 정렬하여 상위 keep개만 남긴다.
    BM25·벡터는 검색어와 조각을 따로 보고 비교하지만, 리랭커는 둘을 같이 읽어서 더 정확하다.
    """
    scores = reranker.predict([(query, chunk["text"]) for chunk in found])
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:keep]

    return [found[i] for i in order]


def make_find(top_k: int = TOP_K, keep: int = RERANK_KEEP, ef_search: int = EF_SEARCH):
    """store/ 와 모델을 미리 불러와, 검색어로 리랭크된 조각을 찾는 find 함수를 반환한다."""
    chunks, tokens, index = load_store()
    index.hnsw.efSearch = ef_search
    kiwi, model = Kiwi(), SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)

    # 클로저로 무거운 모델과 데이터를 미리 올려두고, 질문이 들어올 때마다 가볍게 검색한다.
    def find(query: str) -> list[dict]:
        return rerank(
            query,
            search(query, kiwi, model, chunks, tokens, index, k=top_k),
            reranker,
            keep,
        )

    return find, chunks


def first_hit_rank(ids: list[str], answers: list[str]) -> int | None:
    """검색 성능 평가를 위해 정답 조각을 처음 맞힌 등수(1부터)를 반환한다. 못 맞히면 None."""
    for rank, chunk_id in enumerate(ids, start=1):
        if same_chunk(chunk_id, answers):
            return rank
    return None


if __name__ == "__main__":
    # 평가 (실행: uv run python -m chagok.retrieve)
    # 평가셋 개념 50개로 Recall@k·MRR(RRF 10개, 리랭크 후 3개), HNSW와 전부 비교(IndexFlatIP)가 겹치는 비율
    # 노트가 늘어도 같은 조건이게 평가셋을 고정한 노트 16개(EVAL_UNTIL까지)만으로 잰다
    import csv

    EVAL_UNTIL = "2026-12-03"
    assert same_chunk("a.md#제목 > 1. 소제목", ["a.md#제목 > 1. 소제목 > 세부"])
    assert not same_chunk("a.md#제목 > 1. 소제목", ["a.md#제목 > 10. 다른 소제목"])

    chunks, tokens, index = load_store()
    keep = [i for i, ch in enumerate(chunks) if ch["date"] <= EVAL_UNTIL]
    vectors = index.reconstruct_n(0, index.ntotal)[keep]
    chunks, tokens = [chunks[i] for i in keep], [tokens[i] for i in keep]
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
        found = search(c["concept"], kiwi, model, chunks, tokens, index)
        ranks[c["id"]] = first_hit_rank([ch["id"] for ch in found], answers)
        rerank_ranks[c["id"]] = first_hit_rank(
            [ch["id"] for ch in rerank(c["concept"], found, reranker)], answers
        )
        v = model.encode([c["concept"]], normalize_embeddings=True)
        overlaps.append(
            len(set(index.search(v, TOP_K)[1][0]) & set(exact.search(v, TOP_K)[1][0]))
            / TOP_K
        )

    def report(name: str, ranks: dict, ks: tuple[int, ...]) -> str:
        recall = "  ".join(
            f"R@{k} {sum(r is not None and r <= k for r in ranks.values()) / n:.2f}"
            for k in ks
        )
        return (
            f"{name}  {recall}  MRR {sum(1 / r for r in ranks.values() if r) / n:.3f}"
        )

    print(
        f"개념 {n}개, 조각 {len(chunks)}개 (노트 {len({ch['file'] for ch in chunks})}개, {EVAL_UNTIL}까지)"
    )
    print(report(f"RRF {TOP_K}개   ", ranks, (1, 3, 5, 10)))
    print(report(f"리랭크 {RERANK_KEEP}개", rerank_ranks, (1, 3)))
    print(f"HNSW vs 전부 비교 겹침 {sum(overlaps) / n:.2f}")
    misses = [
        f"{c['id']}({c['concept']}):{rerank_ranks[c['id']] or '-'}"
        for c in concepts
        if rerank_ranks[c["id"]] != 1
    ]
    print("리랭크 후 1등 아님: " + (", ".join(misses) or "없음"))
