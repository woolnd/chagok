"""노트 적재: raw/ 노트를 ### 소제목 조각으로 자르고, BM25 단어 목록과 FAISS 벡터로 저장한다.

노트를 ### 소제목 조각으로 자르고 → 조각마다 BM25용 단어 목록과 벡터로 바꿔 → store/에 3개 파일로 저장한다
"""

import json
import re
from pathlib import Path

import faiss
from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parents[2]  # 프로젝트 최상위 루트 경로
RAW = ROOT / "raw"  # 원본 마크다운(.md) 노트 위치
STORE = ROOT / "store"  # 변환된 청크, BM25 토큰, FAISS 인덱스 저장 위치

KEEP_TAGS = {"NNG", "NNP", "SL", "SN", "VV", "VA", "XR"}  # BM25에 남길 Kiwi 핵심 품사 (명사·영어·숫자·용언·어근)
EMBED_MODEL = "BAAI/bge-m3"  # 벡터 변환용 임베딩 모델
HNSW_M = 16  # HNSW 그래프 노드당 최대 연결 수
EF_SEARCH = 64  # 검색 시 탐색할 후보 수


def load_chunks(raw: Path = RAW) -> list[dict]:
    """raw/ 안의 모든 노트를 불러와 ### 소제목 단위의 청크 목록으로 만든다."""
    chunks = []

    for path in sorted(raw.glob("*.md")):
        text = path.read_text(encoding="utf-8")  # 문서 전체 텍스트 읽기
        date = re.search(r"^date: (.+)", text, re.M).group(1).strip()  # 메타데이터에서 날짜 추출
        title = re.search(r"^# (.+)", text, re.M).group(1).strip()  # H1(#) 문서 제목 추출

        # 1단계: ##(큰 섹션) 기준으로 분할 (맨 앞 메타데이터/제목 블록[0]은 제외)
        for page, section in enumerate(re.split(r"^## ", text, flags=re.M)[1:], start=1):
            page_heading, _, body = section.partition("\n")  # ## 제목과 나머지 본문 분리
            parts = re.split(r"^### ", body.strip(), flags=re.M)  # 2단계: 본문을 ###(소제목) 기준으로 분할

            # ## 큰제목 바로 아래, 첫 ### 소제목이 나오기 전의 '도입 문단(parts[0])'이 있으면 소제목 없이 단독 조각으로 추가
            subs = [("", parts[0].strip())] if parts[0].strip() else []

            for part in parts[1:]:
                sub, _, sub_body = part.partition("\n")  # ### 소제목과 그 아래 본문을 줄바꿈 기준으로 분리
                subs.append((sub.strip(), sub_body.strip()))

            for sub, sub_body in subs:
                # ### 소제목이 있으면 '## 제목 > ### 소제목'으로 경로 연결, 도입 문단이면 '## 제목'만 사용
                heading = page_heading + (" > " + sub if sub else "")

                # 나눈 본문에 문서 제목, 날짜, 상위 경로 메타데이터를 붙여 최종 청크로 저장
                chunks.append(
                    {
                        "id": f"{path.name}#{title} > {heading}",
                        "text": f"{title} | {date} | {heading}\n{sub_body}",
                        "file": path.name,
                        "page": page,
                        "date": date,
                        "topic": title,
                        "kind": "이론",  # 성격(이론/실습/질문), 지금은 고정
                    }
                )
    return chunks


def same_chunk(chunk_id: str, ids: list[str]) -> bool:
    """대상 조각(chunk_id)이 비교 목록(ids)의 조각과 같거나, 상·하위 소제목 관계인지 판단한다.

    주요 쓰임새:
    - 중복 출제 방지: 과거에 출제된 조각(또는 그 하위 소제목)에서 반복 출제되는 것을 차단
    - 위키 출처 관리: 출처 추가 시 중복 방지 및 삭제된 조각 정리
    - 검색 성능 평가: 검색 결과와 평가셋 정답 조각의 일치 여부 판정
    """
    return any(
        i == chunk_id
        or i.startswith(chunk_id + " > ")
        or chunk_id.startswith(i + " > ")
        for i in ids
    )


def tokenize(kiwi: Kiwi, text: str) -> list[str]:
    """BM25 검색용으로 텍스트를 형태소 단위 단어 목록으로 변환한다."""
    # 형태소 분석기(kiwi)로 쪼갠 뒤, 핵심 품사(KEEP_TAGS)에 해당하는 단어 원형(form)만 추출
    return [token.form for token in kiwi.tokenize(text) if token.tag in KEEP_TAGS]


def ingest() -> list[dict]:
    """raw/ 전체를 store/에 저장한다 (조각 원본, BM25 단어 목록, FAISS 벡터).

    이후 검색에서는 BM25(키워드 일치)와 FAISS 벡터(의미적으로 유사한 값)로
    조각 번호를 먼저 찾은 뒤, 그 번호로 chunks.json의 실제 조각을 꺼내 활용한다.
    """
    chunks = load_chunks()  # raw/에서 마크다운 노트를 불러와 조각 리스트로 분할
    STORE.mkdir(exist_ok=True)  # store/ 폴더 생성 (이미 존재하면 그대로 둠)
    (STORE / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")  # 조각 원본을 JSON 문자열로 저장

    kiwi = Kiwi()
    tokens = [tokenize(kiwi, chunk["text"]) for chunk in chunks]  # 조각마다 Kiwi로 형태소 분석 후 핵심 단어만 추출
    (STORE / "bm25_tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")  # BM25용 단어 목록을 JSON으로 저장

    # 1. 벡터화(임베딩): bge-m3 모델로 각 조각의 텍스트를 1024차원 숫자 배열로 변환한다.
    #    normalize_embeddings=True: 1024개 숫자를 각각 제곱해 더한 값의 제곱근(벡터 길이)으로 나누어 크기를 1로 통일한다.
    #    (모든 벡터의 길이를 1로 맞춰두면 단순 내적 계산만으로 코사인 유사도를 구할 수 있다.)
    vectors = SentenceTransformer(EMBED_MODEL).encode(
        [chunk["text"] for chunk in chunks], normalize_embeddings=True
    )

    # 2. 기본 검색기 설정 (HNSW 인덱스 틀 만들기):
    #    - vectors.shape[1]: 벡터의 차원 수(1024)
    #    - HNSW_M (16): 벡터들을 그래프로 엮을 때 한 점당 가장 가까운 이웃 16개와 미리 다리를 연결
    #    - faiss.METRIC_INNER_PRODUCT: 두 벡터가 얼마나 비슷한지 내적으로 점수 계산 (= 코사인 유사도)
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)

    # 3. 검색 정밀도 설정: 나중에 검색할 때 탐색 후보 대기열을 최대 64개까지 넓혀 꼼꼼히 살펴보도록 설정
    index.hnsw.efSearch = EF_SEARCH

    # 4. 데이터 적재: 위에서 설정한 HNSW 그래프 지도 안에 실제 조각 벡터들을 집어넣어 연결망 완성
    index.add(vectors)

    # 5. 파일로 저장: 완성된 FAISS 인덱스를 디스크에 저장
    faiss.write_index(index, str(STORE / "faiss.index"))
    return chunks


if __name__ == "__main__":
    # 실행: uv run python -m chagok.store   raw/ 전체 적재 + 확인
    import csv

    from transformers import AutoTokenizer

    from chagok.retrieve import RERANK_MAX_LEN, RERANK_MODEL, load_store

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
