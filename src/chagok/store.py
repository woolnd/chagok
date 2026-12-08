"""노트 적재: raw/ 노트를 ### 소제목 조각으로 자르고, BM25 단어 목록과 FAISS 벡터로 저장한다.

흐름 (새 노트가 생기면 raw/ 전체를 다시)
    raw/*.md → load_chunks (노트 → ## 페이지 → ### 조각) → ingest (chunks.json, bm25_tokens.json, faiss.index)

규칙 (기획서 처음 값, 청킹은 exp-004에서 ### 단위로 바꿈)
    - 페이지 = ## 섹션, 페이지 번호 = 순번. ### 하나 = 조각 하나 (### 앞 도입 문단도 조각 하나)
    - 조각 맨 앞에 "노트 제목 | 배운 날짜 | 소제목". id = "파일명#제목 > ## 소제목 > ### 소제목"
    - 표는 마크다운 그대로. BM25(kiwi 형태소) + bge-m3 벡터(FAISS HNSW M 16, ef_search 64)
    - store/ 세 파일은 같은 순서 (i번째 = i번째 조각)
"""

import json
import re
from pathlib import Path

import faiss
from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parents[2]
RAW = ROOT / "raw"
STORE = ROOT / "store"

# BM25에 남길 kiwi 품사: 명사(NNG·NNP), 영어(SL), 숫자(SN), 동사(VV), 형용사(VA), 어근(XR). 조사·어미·부사 등은 버림
KEEP_TAGS = {"NNG", "NNP", "SL", "SN", "VV", "VA", "XR"}

EMBED_MODEL = "BAAI/bge-m3"
HNSW_M = 16
EF_SEARCH = 64


def load_chunks(raw: Path = RAW) -> list[dict]:
    """raw/의 노트 전부 → 조각 목록 [{id, text, file, page, date, topic, kind}, ...] (노트 순서)."""
    chunks = []
    for path in sorted(raw.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        date = re.search(r"^date: (.+)", text, re.M).group(1).strip()
        title = re.search(r"^# (.+)", text, re.M).group(1).strip()

        for page, section in enumerate(re.split(r"^## ", text, flags=re.M)[1:], start=1):
            page_heading, _, body = section.partition("\n")
            parts = re.split(r"^### ", body.strip(), flags=re.M)
            subs = [("", parts[0].strip())] if parts[0].strip() else []  # ### 앞 도입 문단
            for part in parts[1:]:
                sub, _, sub_body = part.partition("\n")
                subs.append((sub.strip(), sub_body.strip()))

            for sub, sub_body in subs:
                heading = page_heading + (" > " + sub if sub else "")
                chunks.append({
                    "id": f"{path.name}#{title} > {heading}",
                    "text": f"{title} | {date} | {heading}\n{sub_body}",
                    "file": path.name,
                    "page": page,
                    "date": date,
                    "topic": title,
                    "kind": "이론",  # 성격(이론/실습/질문), 지금은 고정
                })
    return chunks


def same_chunk(chunk_id: str, ids: list[str]) -> bool:
    """조각이 ids 중 하나와 같은 조각인지. 같거나, 둘 중 하나가 다른 쪽 아래 소제목이면 같다고 본다 (## ↔ ###).

    ids: 비교할 조각 id (평가셋 정답, 위키 출처, 지난 문제 출처 등)
    """
    return any(
        i == chunk_id
        or i.startswith(chunk_id + " > ")
        or chunk_id.startswith(i + " > ")
        for i in ids
    )


def tokenize(kiwi: Kiwi, text: str) -> list[str]:
    """BM25에 쓸 단어 목록. 예: "기울기 소실 문제" → ["기울기", "소실", "문제"]"""
    return [t.form for t in kiwi.tokenize(text) if t.tag in KEEP_TAGS]


def ingest() -> list[dict]:
    """raw/ 전체를 store/에 저장한다: 조각 원본, BM25 단어 목록, FAISS HNSW 벡터."""
    chunks = load_chunks()
    STORE.mkdir(exist_ok=True)
    (STORE / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    kiwi = Kiwi()
    tokens = [tokenize(kiwi, ch["text"]) for ch in chunks]
    (STORE / "bm25_tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")

    # 길이 1로 맞추면 내적 = 코사인 유사도
    vectors = SentenceTransformer(EMBED_MODEL).encode([ch["text"] for ch in chunks], normalize_embeddings=True)
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = EF_SEARCH
    index.add(vectors)
    faiss.write_index(index, str(STORE / "faiss.index"))
    return chunks


if __name__ == "__main__":
    # 실행: uv run python -m chagok.store   raw/ 전체 적재 + 확인
    import csv

    from transformers import AutoTokenizer

    from chagok.search import RERANK_MAX_LEN, RERANK_MODEL, load_store

    chunks = ingest()
    saved, tokens, index = load_store()
    assert len(saved) == len(tokens) == index.ntotal == len(chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)  # id 중복 없음

    # 퍼셉트론 첫 조각: id·머리말·메타데이터, 단어 목록에 조사 없음, 표·### 소제목
    i, c = next((i, c) for i, c in enumerate(chunks) if c["file"] == "2026-10-15_perceptron.md")
    assert c["id"] == "2026-10-15_perceptron.md#퍼셉트론 > 1. 퍼셉트론이란", c["id"]
    assert c["text"].startswith("퍼셉트론 | 2026-10-15 | 1. 퍼셉트론이란\n")
    assert (c["page"], c["date"], c["topic"], c["kind"]) == (1, "2026-10-15", "퍼셉트론", "이론")
    assert "퍼셉트론" in tokens[i] and "은" not in tokens[i] and all(tokens)
    assert any("| x₁ | x₂ | y |" in c["text"] for c in chunks if c["file"] == "2026-10-15_perceptron.md")

    # 평가셋 정답마다 맞는 조각이 있는지
    with open(ROOT / "eval" / "concepts.csv", encoding="utf-8") as f:
        answers = [a for row in csv.DictReader(f) for a in row["answers"].split(";")]
    missing = [a for a in answers if not any(same_chunk(c["id"], [a]) for c in chunks)]
    assert not missing, missing

    # FAISS: 조각마다 자기 벡터로 찾으면 1등이 자기 자신
    assert (index.d, index.hnsw.efSearch) == (1024, EF_SEARCH)
    _, top = index.search(index.reconstruct_n(0, index.ntotal), 1)
    assert all(top[i][0] == i for i in range(len(chunks)))

    # 리랭커 한도를 넘는 조각: 뒤쪽을 리랭커가 못 읽음 → 노트에 ### 소제목을 더 넣어 나눈다 (#46)
    tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
    over = [c["id"] for c in chunks if len(tokenizer(c["text"])["input_ids"]) > RERANK_MAX_LEN]
    print(f"조각 {len(chunks)}개, 평가셋 정답 {len(answers)}개 모두 조각과 맞물림 → store/ 저장")
    print(f"리랭커 한도를 넘는 조각 {len(over)}개" + "".join(f"\n  {i}" for i in over))
    print("OK")
