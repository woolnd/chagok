"""문제 생성: 개념 하나와 노트 조각 3개로 복습 문제 하나를 만든다.

흐름
    "기울기 소실" + 리랭크로 남은 조각 3개
      │ load_examples     eval/review_examples.md에서 "승인" 문제만 꺼냄
      │ format_chunks     조각 3개 → 지시문에 넣을 글 (출처 id 포함)
      │ format_examples   승인 문제 → 지시문 뒤에 붙일 예시 글 (전부, 늘 같은 순서 → 캐시, #58)
      │ generate          Claude에 요청 → {질문, 모범 답안, 채점 포인트}
      ▼
    Question

규칙 (기획서 처음 값)
    - 생성 모델: Claude Haiku 5.5
    - 컨텍스트는 적게: 리랭크 후 조각 3개 + 내가 승인한 문제 예시
    - 문제의 근거는 항상 노트 원문(조각)에서 가져온다
    - 채점 포인트 칸은 반드시 채운다 (검사하지 않음 → 출력 형식으로 강제)
"""

import re  # 판정·질문 등 꺼내기, ## 기준 자르기
from pathlib import Path  # 예시 파일 경로

import anthropic  # Claude API
from pydantic import BaseModel  # 출력 형식 (질문·모범 답안·채점 포인트)

from chagok.store import ROOT

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000
EXAMPLES = ROOT / "eval" / "review_examples.md"
USE_EXAMPLES = True  # 승인 문제 예시를 보여 줄지 (#54: 제로샷 → 예시를 보고 질문 모양·범위를 맞추게, 기획서 원칙 4)

# 지시문. 다시 판정한 평가셋의 반려 사유(맞춤·분명함·수식·근거)에 맞춤, 받는 사람 상황은 검사·채점과 같은 글 (#54)
SYSTEM = """너는 학습 노트로 복습 문제를 만드는 출제자다.
문제를 받는 사람은 출근길에 메일로 받아, 노트 없이 머릿속으로 1분 안에 답한다.
주어진 노트 조각만 근거로, 주어진 개념에 대한 서술형 문제 하나를 만든다.

질문
- 이 개념이 무엇인지, 어떻게 동작하는지, 왜 필요한지, 다른 것과 어떻게 다른지 같은 기본을 묻는다
- 한 문장으로 짧고 쉽게 쓴다
- 답을 질문 안에 미리 말하지 않는다
- 노트를 봐야 아는 표현("모델 2", "위 그림", "뒤의")은 쓰지 않는다
모범 답안
- 2~4문장으로 쓰고, 묻는 것의 핵심을 첫 문장에 쓴다
- 노트 조각에 있는 내용만 쓴다. 표현은 바꿔도 되지만 노트에 없는 사실이나 노트보다 강한 단정(항상, 반드시)은 넣지 않는다
질문과 모범 답안 모두
- 수식, 식 속 기호, 세부 숫자 없이 말로 쓴다
채점 포인트
- 모범 답안에서 꼭 들어가야 할 핵심을 2~3개로 짧게 나눈다

[내가 승인한 문제 예시]가 있으면 질문 모양과 범위만 참고하고, 예시의 내용이나 문장은 가져오지 않는다."""


class Question(BaseModel):
    """만든 문제 하나. 세 칸 모두 반드시 채워짐 (출력 형식으로 강제)."""

    question: str  # 질문
    answer: str  # 모범 답안
    points: list[str]  # 채점 포인트


def load_examples(path: Path) -> list[dict]:
    """review_examples.md에서 판정이 "승인"인 문제만 꺼낸다.

    출력: [{"concept": "퍼셉트론", "question": ..., "answer": ..., "points": [...]}, ...]
      - "## r01 · 퍼셉트론" → concept
      - "- 질문: ..." / "- 모범 답안: ..." / "- 채점 포인트: a / b / c" → " / "로 나눠 리스트
      - "- 판정: 승인"인 것만 (파일 맨 위 안내문의 "승인 / 반려"는 빼야 함)
    """
    text = path.read_text(encoding="utf-8")
    split_text = re.split(r"^## ", text, flags=re.M)[1:]
    examples = []

    for block in split_text:
        verdict = re.search(r"^- 판정: (.+)", block, re.M).group(1).strip()
        if verdict != "승인":
            continue
        concept = block.partition("\n")[0].partition(" · ")[2]
        question = re.search(r"^- 질문: (.+)", block, re.M).group(1).strip()
        answer = re.search(r"^- 모범 답안: (.+)", block, re.M).group(1).strip()
        points = (
            re.search(r"^- 채점 포인트: (.+)", block, re.M)
            .group(1)
            .strip()
            .split(" / ")
        )

        examples.append(
            {
                "concept": concept,
                "question": question,
                "answer": answer,
                "points": points,
            }
        )
    return examples


def format_chunks(chunks: list[dict]) -> str:
    """조각들을 지시문에 넣을 글로 만든다. 조각마다 출처(id)와 본문(text)."""

    parts = []
    for chunk in chunks:
        parts.append(f"출처: {chunk['id']}\n{chunk['text']}")
    return "\n\n".join(parts)


def format_examples(examples: list[dict]) -> str:
    """승인 문제들을 예시 글로 만든다. 개념과 상관없이 전부, 파일 순서대로 (#58).

    같은 개념 예시를 빼면 개념마다 앞부분이 달라져 캐시가 안 맞는다.
    대신 같은 개념 예시는 generate가 user 메시지에서 "가져오지 마라"로 막는다 (same_examples).
    """

    parts = []
    for example in examples:
        parts.append(
            f"예시 {len(parts)+1} · {example['concept']}\n질문: {example['question']}\n모범 답안: {example['answer']}\n채점 포인트: {' / '.join(example['points'])}"
        )

    return "\n\n".join(parts)


def same_examples(examples: list[dict], concept: str) -> list[int]:
    """지금 만들 개념과 같은 예시의 번호 (format_examples의 "예시 N", 1부터)."""
    return [i for i, example in enumerate(examples, 1) if example["concept"] == concept]


def generate(
    concept: str,
    chunks: list[dict],
    examples: list[dict],
    client: anthropic.Anthropic,
    feedback: str = "",
    page: str = "",
    avoid: list[str] | tuple = (),
) -> Question:
    """개념 + 조각 → Claude → Question.

    - system = SYSTEM + 승인 예시(format_examples), cache_control로 캐시 (#58: 개념마다 같아서 계속 맞음)
      user 메시지 = (개념 페이지) + (같은 개념 예시 번호) + format_chunks
    - page: 위키 개념 페이지 글 (wiki.wiki_page). 비어 있으면 위키 없이 "검색만"
      전체 그림과 꼭 물어야 할 것(핵심 포인트)으로만 쓰고, 근거는 노트 조각에서만
    - avoid: 같은 조각을 보고 만든 지난 질문 (graph.related_questions). 같은 내용을 다시 묻지 않게
      (기본값을 []가 아니라 ()로: 리스트 기본값은 여러 호출이 같이 써서)
    - client.messages.parse(..., output_format=Question) → response.parsed_output
    - stop_reason이 "refusal"이나 "max_tokens"면 에러로 멈춘다
    """
    user = ""
    if page:
        user += (
            f"[개념 페이지]\n{page}\n"
            "개념 페이지는 전체 그림을 보는 용도다. 핵심 포인트 중 아래 노트 조각에 있는 것만 이 문제에서 꼭 물어야 할 것으로 참고한다. "
            "모범 답안의 근거는 아래 노트 조각에서만 가져온다.\n\n"
        )
    system = SYSTEM
    if USE_EXAMPLES and examples:
        # 바뀌지 않는 앞부분 (지시문 + 예시 전부) → 캐시. 개념마다 달라지는 건 모두 user 메시지로
        system = [
            {
                "type": "text",
                "text": f"{SYSTEM}\n\n[내가 승인한 문제 예시]\n{format_examples(examples)}",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        same = same_examples(examples, concept)
        if same:
            user += (
                f"예시 {', '.join(map(str, same))}번은 지금 만드는 개념과 같은 개념이다. "
                "그 예시의 질문·내용은 가져오지 말고, 아래 노트 조각으로 새로 만든다.\n\n"
            )
    user += (
        f"[노트 조각]\n{format_chunks(chunks)}\n\n"
        f'위 노트 조각만 근거로 "{concept}" 문제를 하나 만들어라.'
    )

    if feedback:
        user += f"\n\n[이전 문제가 탈락한 이유]\n{feedback}\n위 이유를 고쳐서 다시 만들어라."

    if avoid:
        user += (
            "\n\n[같은 노트 조각으로 이미 낸 질문]\n" + "\n".join(f"- {q}" for q in avoid)
            + "\n위 질문들과 같은 내용을 묻지 말고, 이 개념만의 다른 점을 묻는 문제를 만들어라."
        )

    response = client.messages.parse(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=Question,
    )

    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"{concept}: 생성 실패 ({response.stop_reason})")

    return response.parsed_output


if __name__ == "__main__":
    # 예시 꺼내기 확인 (API 없이). 문제 만들기는 graph·experiment(--limit)로
    examples = load_examples(EXAMPLES)
    text = format_examples(examples)
    assert text.startswith("예시 1 · ") and text.count("예시 ") == len(examples)  # 전부, 같은 순서
    assert "['" not in text  # 채점 포인트는 " / "로 이어짐
    same = same_examples(examples, "퍼셉트론")
    assert same and all(f"예시 {i} · 퍼셉트론\n" in text for i in same)  # 번호가 글 속 번호와 맞음
    assert same_examples(examples, "없는 개념") == []
    print(f"승인 예시 {len(examples)}개")
    print("OK")
