"""채점 AI: 내 주말 검토를 흉내 내 승인·반려를 추정해 추정 승인율(북극성 지표)을 낸다.
검사 AI(근거·형식만)와 달리 맞춤·중복까지 보고, 내가 판정한 문제(load_labeled)와의 일치율(agreement)로 믿을 만한지 확인한다.
"""

import re
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel

from chagok.generate import READER, ask_claude, criteria, format_chunks, tag

GRADE_MODEL = "claude-haiku-5-5"  # 채점 AI 모델명 (후보: Claude, Jev)

# 내 반려 사유 = 판정 기준 이름
REASONS = ["형식", "근거", "맞춤", "중복", "기타"]

# 복습 문제 검토 프롬프트
GRADE_SYSTEM = f"""<role>
복습 문제를 검토해서 승인할지 반려할지 정한다.
</role>

<context>
{READER}
</context>

<criteria>
하나라도 어기면 반려.
{criteria()}
</criteria>

<output>
1. 이유: 어긴 기준과 어느 부분인지 한 문장. 없으면 "반려할 기준 없음".
2. 판정: 승인 또는 반려.
</output>

<notes>
<examples>와 같은 기준으로 판정한다.
</notes>"""

# 판정 예시 (eval/review_examples.md id): 승인 4(형식마다 하나) + 반려 9(사유별)
# 반려: 차이 짝 r08·r35, 현상 형식 r21, 맞춤 r05·r29, 근거 r17, 반복 r20, 노트 표현 r12, 노트 숫자 r42
SHOT_IDS = [
    "r09",
    "r50",
    "r45",
    "r03",
    "r08",
    "r35",
    "r21",
    "r05",
    "r29",
    "r17",
    "r20",
    "r12",
    "r42",
]


# 수식 기호는 내가 늘 반려해서 API 없이 코드로 반려한다 (평가셋 55건: 반려 20건 잡음, 승인 잘못 잡음 0)
# 잡는 것: 아래·밑줄 첨자, 등호·화살표, 노름·미분·합, 그리스 문자, ∞·exp(, 글자 위 기호(h̃, x̂), LaTeX($...$, \Delta), F(x) 같은 한 글자 함수
# 안 잡는 것: ReLU(x)처럼 이름이 긴 함수
FORMULA = re.compile(
    r"[=←‖∂∑Σ√∞]|[₀-ₜ]|[α-ωΑ-Ω]|[\u0300-\u036f]|\bexp\(|\b\w_\w|\$[^$]+\$|\\[A-Za-z]+|(?<![A-Za-z])[A-Za-z]\([A-Za-z]\)"
)


class Grade(BaseModel):
    """채점 결과 하나."""

    reason: str  # 이유를 먼저 작성하고 판정한다 (Jev는 주지 않는 칸)
    decision: Literal["승인", "반려"]


def load_labeled(path: Path) -> list[dict]:
    """내가 판정한 마크다운 예시 파일을 읽어 딕셔너리 리스트로 변환한다."""

    def get(block: str, name: str) -> str:
        # "- 항목명: 값" 줄에서 값만 추출 (반려 사유처럼 비어 있으면 "")
        return re.search(rf"^- {name}:[ \t]*(.*)", block, re.M).group(1).strip()

    items = []

    # "## " 기준으로 나눠 각 예시 블록을 순회
    for block in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
        sources = get(block, "출처").split("; ")  # 여러 출처를 "; " 기준으로 분리
        head = sources[0].split(" > ")[0]  # 첫 출처의 "파일#제목" 부분
        reason, grounded, form_ok = (
            get(block, "반려 사유"),
            get(block, "근거"),
            get(block, "형식"),
        )
        if get(block, "판정") == "승인":
            label = "승인"
        else:
            # 반려 사유가 REASONS 중 하나로 시작하면 그 이름 사용
            label = next((d for d in REASONS if reason.startswith(d)), None)
            # 사유 앞부분이 REASONS에 없으면 근거·형식 탈락 여부로 대체, 둘 다 아니면 "기타"
            label = label or (
                "근거"
                if grounded == "탈락"
                else "형식" if form_ok == "탈락" else "기타"
            )
        items.append(
            {
                "concept": block.partition("\n")[0].partition(" · ")[2],  # 첫 줄 "rNN · 개념"에서 개념명 추출
                "question": get(block, "질문"),
                "answer": get(block, "모범 답안"),
                "points": get(block, "채점 포인트").split(" / "),  # " / "로 나눠 리스트화
                "sources": [
                    src if "#" in src else f"{head} > {src}"
                    for src in sources  # 파일#제목이 생략된 출처는 head 붙이기
                ],
                "label": label,  # 최종 분류 라벨 (승인 또는 반려 기준명)
                "id": block.partition(" · ")[0],  # 첫 줄에서 "rNN" ID 추출
                "note": reason,  # 반려 사유 원문 (판정 예시에 그대로 보여 줌)
                "grounded": grounded == "통과",  # 내 근거 판정 (check 일치율 비교용)
                "form_ok": form_ok == "통과",  # 내 형식 판정 (check 일치율 비교용)
            }
        )
    return items


def grade(
    item: dict,
    chunks: list[dict],
    previous: list[str],
    client: anthropic.Anthropic,
    labeled: list[dict],
    points: list[str],
) -> Grade:
    """문제 하나를 채점 AI에 보내 Grade(이유, 판정)를 받는다. 질문·답안에 수식이 있으면 API 없이 반려.
    system = 기준 + 판정 예시, user = 위키 핵심 포인트 + 노트 조각 + 지난 질문 + 문제.
    """
    # 코드 검사: 질문이나 답안에 수식·기호가 있으면 AI 호출 없이 바로 반려
    if FORMULA.search(item["question"]) or FORMULA.search(item["answer"]):
        return Grade(reason="수식 (코드 검사)", decision="반려")

    # 대표 예시(SHOT_IDS) 중 지금 채점할 개념과 다른 것만 골라 few-shot 예시로 사용 (평가 누수 방지)
    shots = [
        it
        for it in labeled
        if it["id"] in SHOT_IDS and it["concept"] != item["concept"]
    ]

    system = GRADE_SYSTEM
    if shots:
        shown = "\n".join(
            f"<example>\n개념: {s['concept']}\n질문: {s['question']}\n모범 답안: {s['answer']}\n"
            f"이유: {'반려할 기준 없음' if s['label'] == '승인' else s['note']}\n"
            f"판정: {'승인' if s['label'] == '승인' else '반려'}\n</example>"
            for s in shots
        )
        # 기준과 판정 예시를 합쳐 임시 프롬프트 캐싱 적용
        system = [
            {
                "type": "text",
                "text": f"{GRADE_SYSTEM}\n\n{tag('examples', shown)}",
                "cache_control": {"type": "ephemeral"},
            }
        ]

    user = ""
    if points:  # 위키 핵심 포인트 (없으면 태그 자체를 생략)
        user += tag("key_points", "\n".join(f"- {p}" for p in points)) + "\n\n"
    # 노트 조각, 같은 조각의 지난 질문, 채점할 문제를 XML 태그로 감싸 이어 붙임
    user += "\n\n".join(
        [
            tag("note_chunks", format_chunks(chunks)),
            tag("previous_questions", "\n".join(f"- {q}" for q in previous) or "없음"),
            tag(
                "problem",
                f"개념: {item['concept']}\n질문: {item['question']}\n모범 답안: {item['answer']}\n"
                f"채점 포인트: {' / '.join(item['points'])}",
            ),
        ]
    )
    return ask_claude(
        client, GRADE_MODEL, system, user, Grade, f"{item['concept']}: 채점"
    )


def agreement(items: list[dict], grades: list[Grade]) -> dict:
    """내 판정(item["label"])과 채점 AI 판정(Grade)을 비교해 일치율과 오판 목록을 반환한다.
    승인이 적어(13/55) 무조건 반려해도 일치 0.76 → 승인·반려 맞힘(approve_hit, reject_hit)을 따로 본다.
    """
    pairs = list(zip(items, grades))
    n = len(pairs)
    mine = [it["label"] == "승인" for it, _ in pairs]  # 내 승인 여부 (bool 리스트)
    ai = [g.decision == "승인" for _, g in pairs]  # AI 승인 여부 (bool 리스트)

    # 내 판정과 AI 판정이 엇갈린 문제만 (개념, 내 라벨, AI 판정, AI 이유)로 수집
    misses = [
        (it["concept"], it["label"], g.decision, g.reason)
        for (it, g), m, a in zip(pairs, mine, ai)
        if m != a
    ]
    return {
        "approve": 1 - len(misses) / n,  # 전체 승인/반려 일치율
        "my_rate": sum(mine) / n,  # 내 실제 승인율
        "ai_rate": sum(ai) / n,  # AI 추정 승인율
        "misses": misses,
        "approve_hit": (
            sum(m and a for m, a in zip(mine, ai)),
            sum(mine),
        ),  # (AI도 승인, 내가 승인)
        "reject_hit": (
            sum(not m and not a for m, a in zip(mine, ai)),
            n - sum(mine),
        ),  # (AI도 반려, 내가 반려)
    }


if __name__ == "__main__":
    # 내 판정과 일치율 (실행: uv run --env-file .env python -m chagok.grade)
    from chagok import db
    from chagok.generate import EXAMPLES
    from chagok.retrieve import load_store
    from chagok.store import same_chunk
    from chagok.wiki import key_points

    # 1. API 없이: 일치율 계산, 수식 검사
    fake = [
        Grade(decision=d, reason="")
        for d in ["승인", "반려", "반려", "반려"]
    ]
    r = agreement(
        [
            {"concept": c, "label": l}
            for c, l in zip("abcd", ["승인", "근거", "맞춤", "승인"])
        ],
        fake,
    )
    assert (
        r["approve"],
        r["my_rate"],
        r["ai_rate"],
        r["approve_hit"],
        r["reject_hit"],
    ) == (0.75, 0.5, 0.25, (1, 2), (2, 2)), r
    assert FORMULA.search("hₜ = tanh(cₜ)") and FORMULA.search("W_Q로 곱한다")
    assert not FORMULA.search("기울기가 0이 되어 학습이 멈춘다")
    assert all(
        FORMULA.search(t)
        for t in [
            "$\\Delta W$로 바꾼다",
            "$W$와 $B$",
            "\\frac 꼴",
            "잔차 함수 F(x)를 배운다",
        ]
    )  # #68 Gemma 반려
    assert all(FORMULA.search(t) for t in ["exp(−∞)가 0", "후보 h̃는", "x̂ᵢ"])  # #72 v2 평가셋
    assert not any(
        FORMULA.search(t)
        for t in ["ReLU(x)를 쓴다", "(A) 방식", "softmax(z) 출력", "GPU(L4)"]
    )

    # 2. 내가 판정한 문제를 채점 AI에 (지난 질문 = DB에서 같은 조각으로 만든 승인·대기 질문, 지금 문제는 빼고)
    chunks, _, _ = load_store()
    conn = db.connect()
    db.setup(conn)
    rows = conn.execute(
        "SELECT question, sources FROM questions WHERE status IN ('승인', '대기')"
    ).fetchall()
    items = load_labeled(EXAMPLES)
    client = anthropic.Anthropic()
    grades = []
    for it in items:
        found = [ch for ch in chunks if same_chunk(ch["id"], it["sources"])]
        assert found, (it["concept"], it["sources"])
        previous = [
            q
            for q, past in rows
            if q != it["question"]
            and any(same_chunk(s, (past or "").split("\n")) for s in it["sources"])
        ]
        grades.append(
            grade(it, found, previous, client, items, key_points(it["concept"]))
        )

    r = agreement(items, grades)
    print(f"내가 판정한 문제 {len(items)}개 (eval/review_examples.md)")
    print(
        f"승인/반려 일치 {r['approve']:.2f} (판정 예시 {len(SHOT_IDS)}개, 같은 개념은 빼고)"
    )
    print(
        f"승인 맞힘 {r['approve_hit'][0]}/{r['approve_hit'][1]}  반려 맞힘 {r['reject_hit'][0]}/{r['reject_hit'][1]}"
    )
    print(f"내 승인율 {r['my_rate']:.2f}  추정 승인율 {r['ai_rate']:.2f}")
    for concept, mine, ai, reason in r["misses"]:
        print(f"  {concept}: 나 {mine} / AI {ai} {reason}")
