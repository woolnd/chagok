"""채점 AI: 내 주말 검토를 흉내 내 승인할지 반려할지 추정한다 (추정 승인율 = 북극성 지표 추정).

흐름
    문제 + 출처 조각 + 같은 조각의 지난 질문 + 위키 핵심 포인트 + 내 판정 예시 → grade → Grade (이유, 판정)
    평가 (__main__): 내가 판정한 문제(load_labeled)를 채점해 일치율 (agreement)

규칙 (기획서)
    - 채점 AI 후보는 Claude와 Jev. 내 판정과 더 잘 맞는 쪽을 쓴다 → 일치율부터
    - 검사 AI(근거·형식만)와 달리 맞춤·중복까지 본다 (내가 실제로 반려하는 이유 전부)
    - 평가하는 문제를 예시로 보여주지 않는다 → 같은 개념의 예시는 빼고 보여 준다
"""

import re
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel

from chagok.generate import READER, ask_claude, criteria, format_chunks, tag

GRADE_MODEL = "claude-haiku-5-5"

# 내 반려 사유 = 판정 기준 이름 (평가셋 사유 칸 "근거 — 노트에 없음", 주말 검토 반려 메뉴)
REASONS = ["형식", "근거", "맞춤", "중복", "기타"]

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

# 판정 예시 (eval/review_examples.md id, v2 #72): 승인 4(형식마다 하나) + 사유별 반려 9
# 차이 짝(r08 상하위, r35 부품) · 현상 형식(r21) · 맞춤(r05 이유 아님, r29 주어) · 근거(r17 인과) · 반복(r20) · 노트 표현(r12) · 노트 숫자(r42)
USE_SHOTS = True
SHOT_IDS = ["r09", "r50", "r45", "r03", "r08", "r35", "r21", "r05", "r29", "r17", "r20", "r12", "r42"]

# 수식 기호: 아래첨자, 등호·화살표, 노름·미분·합, 그리스 문자, W_Q 같은 밑줄 첨자. 내가 늘 반려해서 API 없이 코드로 반려
# + LaTeX($...$, \Delta)·F(x) 같은 한 글자 함수 표기 (#70: #68 Gemma가 씀). ReLU(x)처럼 이름이 긴 함수는 안 잡음
# 평가셋 55건: 반려 20건 잡음, 승인 잘못 잡음 0
# + ∞·exp(·글자 위 기호(h̃, x̂) (#72: v2 평가셋 r37·r15가 빠져나감)
FORMULA = re.compile(
    r"[=←‖∂∑Σ√∞]|[₀-ₜ]|[α-ωΑ-Ω]|[\u0300-\u036f]|\bexp\(|\b\w_\w|\$[^$]+\$|\\[A-Za-z]+|(?<![A-Za-z])[A-Za-z]\([A-Za-z]\)"
)


class Grade(BaseModel):
    """채점 결과 하나."""

    reason: str  # 이유를 먼저 쓰고 그걸 보고 판정하게 (Jev는 주지 않는 칸)
    decision: Literal["승인", "반려"]


def load_labeled(path: Path) -> list[dict]:
    """eval/review_examples.md의 "## rNN · 개념" 블록마다 내 판정. 생성 예시(승인만)와 채점 평가가 같이 쓴다.

    출력: [{"id", "concept", "question", "answer", "points", "sources", "label", "note", "grounded", "form_ok"}, ...]
    - sources: "; "로 나눔. "5. 소제목"처럼 # 없는 건 앞 출처의 "파일#제목"을 붙임
    - label: "승인", 아니면 반려 사유 앞의 REASONS 이름 → 없으면 근거 탈락 "근거", 형식 탈락 "형식" → "기타"
    - 주말 검토 기록(DB)은 읽지 않는다. 평가셋을 고정하려고, 넣고 싶은 검토는 이 파일로 옮긴다
    """

    def get(block: str, name: str) -> str:
        # 반려 사유처럼 비어 있으면 콜론 뒤에 공백도 없음 (공백·탭만 건너뜀, 줄은 안 넘어감)
        return re.search(rf"^- {name}:[ \t]*(.*)", block, re.M).group(1).strip()

    items = []
    for block in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[
        1:
    ]:  # 맨 위 안내문은 빠짐
        sources = get(block, "출처").split("; ")
        head = sources[0].split(" > ")[0]
        reason, grounded, form_ok = (
            get(block, "반려 사유"),
            get(block, "근거"),
            get(block, "형식"),
        )
        if get(block, "판정") == "승인":
            label = "승인"
        else:
            label = next((d for d in REASONS if reason.startswith(d)), None)
            label = label or (
                "근거" if grounded == "탈락" else "형식" if form_ok == "탈락" else "기타"
            )
        items.append(
            {
                "concept": block.partition("\n")[0].partition(" · ")[2],
                "question": get(block, "질문"),
                "answer": get(block, "모범 답안"),
                "points": get(block, "채점 포인트").split(" / "),
                "sources": [
                    src if "#" in src else f"{head} > {src}" for src in sources
                ],
                "label": label,
                "id": block.partition(" · ")[0],
                "note": reason,  # 반려 사유 원문 (판정 예시에 그대로 보여 줌)
                "grounded": grounded == "통과",  # 내 근거·형식 판정 (check 일치율)
                "form_ok": form_ok == "통과",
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
    """문제 하나 → 채점 AI → Grade. 질문이나 답안에 수식이 있으면 API 없이 반려.

    - system = 기준 + 판정 예시(SHOT_IDS 중 같은 개념은 빼고) → 캐시 (#58)
    - user = 핵심 포인트(wiki.key_points, 없으면 칸을 뺌) + 조각 + 같은 조각으로 만든 지난 질문 + 문제
    - ponytail: Jev와 비교할 때는 같은 모양(Grade를 돌려줌)의 grade_jev를 하나 더 만든다
    """
    if FORMULA.search(item["question"]) or FORMULA.search(item["answer"]):
        return Grade(reason="수식 (코드 검사)", decision="반려")

    shots = [
        it
        for it in labeled
        if it["id"] in SHOT_IDS and it["concept"] != item["concept"]
    ]
    system = GRADE_SYSTEM
    if USE_SHOTS and shots:
        shown = "\n".join(
            f"<example>\n개념: {s['concept']}\n질문: {s['question']}\n모범 답안: {s['answer']}\n"
            f"이유: {'반려할 기준 없음' if s['label'] == '승인' else s['note']}\n"
            f"판정: {'승인' if s['label'] == '승인' else '반려'}\n</example>"
            for s in shots
        )
        system = [
            {
                "type": "text",
                "text": f"{GRADE_SYSTEM}\n\n{tag('examples', shown)}",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    user = ""
    if points:
        user += tag("key_points", "\n".join(f"- {p}" for p in points)) + "\n\n"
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
    """내 판정(item["label"])과 채점 AI 판정 비교.

    출력: {"approve": 승인/반려 일치율, "my_rate": 내 승인율, "ai_rate": 추정 승인율,
          "misses": [(개념, 내 판정, AI 판정, AI 이유), ...],
          "approve_hit": (AI도 승인, 내가 승인), "reject_hit": (AI도 반려, 내가 반려)}
    승인이 적어(13/55) 무조건 반려해도 일치 0.76 → 승인·반려 맞힘을 따로 본다
    """
    pairs = list(zip(items, grades))
    n = len(pairs)
    mine = [it["label"] == "승인" for it, _ in pairs]
    ai = [g.decision == "승인" for _, g in pairs]
    misses = [
        (it["concept"], it["label"], g.decision, g.reason)
        for (it, g), m, a in zip(pairs, mine, ai)
        if m != a
    ]
    return {
        "approve": 1 - len(misses) / n,
        "my_rate": sum(mine) / n,
        "ai_rate": sum(ai) / n,
        "misses": misses,
        "approve_hit": (sum(m and a for m, a in zip(mine, ai)), sum(mine)),
        "reject_hit": (sum(not m and not a for m, a in zip(mine, ai)), n - sum(mine)),
    }


if __name__ == "__main__":
    # 내 판정과 일치율 (실행: uv run --env-file .env python -m chagok.grade)
    from chagok import db
    from chagok.generate import EXAMPLES
    from chagok.search import load_store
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
        f"승인/반려 일치 {r['approve']:.2f} (판정 예시 {len(SHOT_IDS) if USE_SHOTS else 0}개, 같은 개념은 빼고)"
    )
    print(
        f"승인 맞힘 {r['approve_hit'][0]}/{r['approve_hit'][1]}  반려 맞힘 {r['reject_hit'][0]}/{r['reject_hit'][1]}"
    )
    print(f"내 승인율 {r['my_rate']:.2f}  추정 승인율 {r['ai_rate']:.2f}")
    for concept, mine, ai, reason in r["misses"]:
        print(f"  {concept}: 나 {mine} / AI {ai} {reason}")
