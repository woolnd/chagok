"""채점 AI: 내 주말 검토를 흉내 내 승인할지 반려할지 추정한다 (반려 이유는 글로).

흐름
    문제 (질문, 모범 답안, 채점 포인트) + 출처 노트 조각 + 같은 조각으로 만든 지난 질문 + 내 판정 예시 (pick_shots)
      │ grade            채점 AI → Grade (판정, 확신도, 이유)
      ▼
    approval_rate        여러 문제의 추정 승인율 (북극성 지표 추정)

평가 (__main__)
    load_labeled         내가 판정한 문제: 승인·반려 예시(eval/review_examples.md. 주말 검토는 이 파일로 옮김)
    agreement            채점 AI 판정과 내 판정이 맞는 비율
                         - 승인/반려 일치 (승인율 추정이 맞는지). 틀린 것은 내 사유와 AI 이유를 나란히

규칙 (기획서 처음 값)
    - 채점 AI 후보는 Claude와 Jev. Claude로 시작하고, 내 판정 50건으로 더 잘 맞는 쪽을 쓴다
    - 채점 AI가 내 판단과 다르면 추정 승인율도 의미가 없다 → 일치율부터
    - 검사 AI(근거·명확함만)와 달리 난이도·중복까지 본다 (내가 실제로 반려하는 이유 전부)
    - 점수가 애매한 문제만 나에게 보낸다 → 확신도를 같이 받는다
    - 평가하는 문제를 예시로 보여주지 않는다 (답을 보고 시험 보는 셈) → 같은 개념의 예시는 빼고 보여 준다
"""

import re  # 예시 파일에서 칸 꺼내기
from pathlib import Path  # 예시 파일 경로
from typing import Literal  # 판정 선택지

import anthropic  # Claude API
import psycopg  # Neon(Postgres) 연결 타입 (같은 조각으로 만든 지난 질문)
from pydantic import BaseModel  # 출력 형식 (판정)

from chagok.generate import MAX_TOKENS, format_chunks
from chagok.search import is_hit  # 같은 조각인지 (## ↔ ###)
from chagok.wiki import key_points  # 채점 기준: 이 개념에서 꼭 물어야 할 것

GRADE_MODEL = "claude-haiku-5-5"

# 채점 AI 판정: 승인 / 반려 둘만 (북극성은 승인율이라 이것만 맞으면 된다). 반려 이유는 고르지 않고 글로 쓴다 (#48)
# Jev의 Choice 질문과 같은 모양 (선택지 하나 + 확신도)
Decision = Literal["승인", "반려"]

# 내 반려 사유 = 판정 기준 이름 (평가셋 사유 칸 "난이도 — 수식 요구", 주말 검토 메뉴 graph.REJECT_REASONS)
REASONS = ["분명함", "개념", "난이도", "근거", "맞춤", "중복", "기타"]

# 판정 기준 (#48에서 확정, #54에서 다시 판정한 평가셋 55개에 맞춰 간결하게: 두 가지 묻기는 허용, 세부 사실·숫자는 난이도로 반려 (수식은 has_formula가 코드로 반려해서 뺌: 일치 0.85·0.85, 승인 맞힘 12/13) ("핵심 숫자는 괜찮음"은 AI가 0.25·0.5 같은 세부 숫자까지 넘겨서 뺌), 노트 속 표현은 분명함 한 줄로). 평가셋 안내문(eval/review_examples.md 맨 위)과 같은 글
CRITERIA = """질문
- 분명함: 한 번 읽고 무엇을 답할지 바로 떠오르는 질문 (반려: 돌려 말함, "~와 비교하여"·"~를 중심으로" 같은 조건이 겹침, 다른 것과 헷갈리는 이름)
- 개념: [개념]의 기본(무엇이고 어떻게 동작하는지)을 묻는 질문, [이 개념의 핵심 포인트] 중 하나 이상 (반려: 다른 개념, 핵심 포인트 밖의 세부, 쓰이는 분야만, 질문이 답을 먼저 말함)
- 난이도: 기본만, 말로 1분 안에 (반려: 세부 사실·숫자, 어려운 세부 동작, 설명에 필요 없는 다른 개념 엮기)
- 중복: 같은 조각으로 만든 지난 질문과 같은 내용이면 반려 (개념 이름이 달라도)
답안
- 근거: 노트와 같은 내용만 (반려: 노트에 없거나 노트와 다른 내용)
- 맞춤: 묻는 것의 핵심을 먼저, 빠짐없이 (반려: 핵심이 빠지거나 뒤에 묻힘)
질문과 답안 모두
- 노트를 봐야 아는 표현("모델 2", "뒤의")이 있으면 분명함으로 반려"""

# 채점 지시문: 기준 + 내 판정 예시. 생성·검사 지시문과 따로 둔다
GRADE_SYSTEM = f"""너는 복습 문제를 대신 검토하는 채점자다.
문제를 받는 사람은 출근길에 메일로 받아, 노트 없이 머릿속으로 1분 안에 답한다.
그 사람이 고치지 않고 바로 승인할 문제인지 판정한다.
아래 기준을 하나씩 확인하고, 하나라도 걸리면 반려, 아니면 승인한다.

{CRITERIA}

[이 사람의 판정 예시]와 같은 기준으로 판정한다. 예시의 문제와 비슷한지가 아니라, 같은 기준을 적용했는지를 따른다.

출력 순서
1. 이유: 걸린 기준이 있으면 어떤 기준인지와 질문이나 답안의 어느 부분인지 한두 문장으로 쓴다. 걸린 기준이 없으면 "걸린 기준 없음"이라고 쓴다
2. 판정: 승인 또는 반려
3. 확신도: 0~1
   - 기준에 분명히 걸리거나 분명히 걸리지 않으면 0.8 이상
   - 그 밖에 기준에 걸리는지 해석이 갈리면 0.6 이하"""

# 판정 예시로 보여 줄 문제 (eval/review_examples.md id): 승인 셋 + 기준 이름마다 반려 하나 이상
# 채점하는 문제와 같은 개념은 빼고 보여 준다 (pick_shots). 반려 전부(25개)를 넣으면 0.73으로 오히려 낮음 (승인한 문제까지 반려)
USE_SHOTS = True  # 판정 예시를 보여 줄지 (#54: 빼면 일치 0.82 → 0.71이라 켜 둠)
SHOT_IDS = [
    "r18",
    "r08",
    "r49",
    "r13",
    "r48",
    "r34",
    "r44",
    "r05",
    "r46",
    "r42",
    "r20",
    "r23",
    "r35",
]  # #54 다시 판정 후: 승인 셋 + 분명함·개념·난이도·근거·맞춤 반려 (중복은 평가셋 지난 질문을 못 봐서 뺌)

# 수식 기호: 아래첨자(₁ₖₜ), 등호·갱신 화살표(= ←), 노름·미분·합(‖ ∂ ∑), 그리스 문자, W_Q 같은 밑줄 첨자. 있으면 API 없이 반려 (has_formula)
# 평가셋 55건: 반려 20건 잡음, 승인 잘못 잡음 0 (r26 숫자만은 놓침 → AI가 봄)
FORMULA = re.compile(r"[=←‖∂∑Σ√]|[\u2080-\u209C]|[α-ωΑ-Ω]|\b\w_\w")


class Grade(BaseModel):
    """채점 결과 하나."""

    reason: str  # 판정 이유 (Jev는 주지 않는 칸. 내 판정과 다를 때 원인 찾기용). 맨 앞: 이유를 먼저 쓰고 그걸 보고 판정하게
    decision: Decision
    confidence: float  # 0~1. 낮으면 "애매한 문제" → 나에게 보낼 후보


def load_labeled(examples: Path) -> list[dict]:
    """내가 판정한 문제를 모은다. 출력: [{"concept", "question", "answer", "points", "sources", "label", "id", "note", "grounded", "clear"}, ...]

    eval/review_examples.md (50개): "## rNN · 개념" 블록마다
       - 질문, 모범 답안, 채점 포인트(" / "로 나눔), 출처("; "로 나눔. "5. 다층 퍼셉트론"처럼 # 없는 건 앞 출처의 "파일#제목"을 붙임)
       - label: 판정이 승인이면 "승인", 반려면 반려 사유를 REASONS로 옮김 (label_of)
    - 주말 검토 기록(DB)은 읽지 않는다. 평가셋을 고정하려고, 넣고 싶은 검토는 이 파일로 옮긴다
    """

    def get(block: str, name: str) -> str:
        """'- {name}: 값' 줄의 값. 반려 사유처럼 비어 있으면 콜론 뒤에 공백도 없음 (공백·탭만 건너뜀, 줄은 안 넘어감)"""
        return re.search(rf"^- {name}:[ \t]*(.*)", block, re.M).group(1).strip()

    items = []

    # 1. 승인·반려 예시 (판정 칸이 "승인 / 반려"인 맨 위 안내문은 [1:]로 빠짐)
    for block in re.split(r"^## ", examples.read_text(encoding="utf-8"), flags=re.M)[
        1:
    ]:
        sources = get(block, "출처").split("; ")
        head = sources[0].split(" > ")[0]  # "파일#제목"
        sources = [src if "#" in src else f"{head} > {src}" for src in sources]
        items.append(
            {
                "concept": block.partition("\n")[0].partition(" · ")[2],
                "question": get(block, "질문"),
                "answer": get(block, "모범 답안"),
                "points": get(block, "채점 포인트").split(" / "),
                "sources": sources,
                "label": label_of(
                    get(block, "판정"),
                    get(block, "반려 사유"),
                    get(block, "근거"),
                    get(block, "명확함"),
                ),
                "id": block.partition(" · ")[0],
                "note": get(
                    block, "반려 사유"
                ),  # 반려 사유 원문 (판정 예시에 그대로 보여 줌)
                "grounded": get(block, "근거") == "통과",  # 내 근거·명확함 판정 (check 일치율)
                "clear": get(block, "명확함") == "통과",
            }
        )

    return items


def label_of(verdict: str, reason: str, grounded: str = "", clear: str = "") -> str:
    """내 판정 → "승인" 또는 REASONS 중 하나.

    - 판정이 "승인"이면 "승인"
    - 반려 사유가 REASONS의 이름으로 시작하면 그것 (예: "난이도 — 수식 요구" → "난이도")
    - 아니면 예시의 근거·명확함 칸으로: 근거 탈락 → "근거", 명확함 탈락 → "분명함"
    - 그래도 아니면 "기타" (예: "모범답안 수정 필요")
    """
    if verdict == "승인":
        return "승인"
    for d in REASONS:
        if reason.startswith(d):
            return d
    if grounded == "탈락":
        return "근거"
    if clear == "탈락":
        return "분명함"
    return "기타"


def previous_questions(
    conn: psycopg.Connection, sources: list[str], question: str
) -> list[str]:
    """같은 조각으로 전에 만든 질문들 (승인·대기). 지금 문제는 뺀다. "중복" 판단용 (#60: 개념 이름이 달라도 같은 조각이면)."""
    rows = conn.execute(
        "SELECT question, sources FROM questions "
        "WHERE question != %s AND status IN ('승인', '대기')",
        (question,),
    ).fetchall()
    return [q for q, past in rows if any(is_hit(s, (past or "").split("\n")) for s in sources)]


def pick_shots(labeled: list[dict], concept: str) -> list[dict]:
    """판정 예시: SHOT_IDS 중 채점하는 개념과 같은 개념은 뺀다 (평가하는 문제를 예시로 보여주지 않게)."""
    return [it for it in labeled if it["id"] in SHOT_IDS and it["concept"] != concept]


def format_shots(shots: list[dict]) -> str:
    """판정 예시 → 지시문에 넣을 글. 노트 조각은 길어서 빼고 개념·질문·모범 답안·이유(내 반려 사유)·판정. Grade 칸 순서와 같게 이유 먼저."""
    return "\n\n".join(
        f"개념: {s['concept']}\n질문: {s['question']}\n모범 답안: {s['answer']}\n"
        f"이유: {'걸린 기준 없음' if s['label'] == '승인' else s['note']}\n"
        f"판정: {'승인' if s['label'] == '승인' else '반려'}"
        for s in shots
    )


def has_formula(text: str) -> bool:
    """질문·답안에 수식 기호(FORMULA)가 있나. 수식은 내가 늘 반려해서 채점 AI 대신 코드로 (기획서: 채점은 가능하면 코드로)."""
    return bool(FORMULA.search(text))


def grade(
    item: dict,
    chunks: list[dict],
    previous: list[str],
    client: anthropic.Anthropic,
    shots: list[dict],
    points: list[str],
) -> Grade:
    """문제 하나 → 채점 AI → Grade.

    - system = GRADE_SYSTEM + [이 사람의 판정 예시] format_shots(shots), cache_control로 캐시 (#58)
      같은 개념 예시를 빼는 건 그대로 (평가셋 문제의 내 판정을 보여주지 않게) → 그 개념만 캐시를 놓침
    - user = [이 개념의 핵심 포인트] points (wiki.key_points, 없으면 칸을 뺌)
             + [노트 조각] format_chunks(chunks)
             + [같은 조각으로 만든 지난 질문] (없으면 "없음") + [문제] 개념·질문·모범 답안·채점 포인트
    - output_format=Grade, stop_reason 확인 (generate와 같음)
    - ponytail: Jev와 비교할 때는 이 함수와 같은 모양(Grade를 돌려줌)의 grade_jev를 하나 더 만든다
    """
    # 질문이나 모범 답안에 수식 → API 안 부르고 바로 반려
    if has_formula(item["question"]) or has_formula(item["answer"]):
        return Grade(reason="난이도 — 수식 (코드 검사)", decision="반려", confidence=1.0)

    system = GRADE_SYSTEM
    if USE_SHOTS and shots:
        # 바뀌지 않는 앞부분 (지시문 + 판정 예시) → 캐시. 문제마다 달라지는 건 모두 user 메시지로
        system = [
            {
                "type": "text",
                "text": f"{GRADE_SYSTEM}\n\n[이 사람의 판정 예시]\n{format_shots(shots)}",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    user = ""
    if points:
        user += "[이 개념의 핵심 포인트]\n" + "\n".join(f"- {p}" for p in points) + "\n\n"
    user += (
        f"[노트 조각]\n{format_chunks(chunks)}\n\n"
        f"[같은 조각으로 만든 지난 질문]\n{chr(10).join(f'- {q}' for q in previous) or '없음'}\n\n"
        f"[문제]\n"
        f"개념: {item['concept']}\n"
        f"질문: {item['question']}\n"
        f"모범 답안: {item['answer']}\n"
        f"채점 포인트: {' / '.join(item['points'])}"
    )
    response = client.messages.parse(
        model=GRADE_MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=Grade,
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"{item['concept']}: 채점 실패 ({response.stop_reason})")
    return response.parsed_output


def approval_rate(grades: list[Grade]) -> float:
    """추정 승인율 = 채점 AI가 "승인"이라고 본 비율."""
    return sum(g.decision == "승인" for g in grades) / len(grades)


def agreement(items: list[dict], grades: list[Grade]) -> dict:
    """내 판정(item["label"])과 채점 AI 판정 비교.

    출력: {
        "approve": 승인/반려가 맞은 비율,
        "my_rate": 내 승인율, "ai_rate": 추정 승인율,
        "misses": [(개념, 내 판정(반려면 사유), AI 판정, 확신도, AI 이유), ...] 승인/반려가 다른 것만,
        "approve_hit": (AI도 승인한 수, 내가 승인한 수), "reject_hit": (AI도 반려한 수, 내가 반려한 수),
    }
    승인이 적어(13/55) 무조건 반려해도 일치 0.76 → 승인·반려 맞힘을 따로 본다
    """
    pairs = list(zip(items, grades))
    n = len(pairs)

    misses = [
        (it["concept"], it["label"], g.decision, g.confidence, g.reason)
        for it, g in pairs
        if (it["label"] == "승인") != (g.decision == "승인")
    ]

    return {
        "approve": 1 - len(misses) / n,
        "my_rate": sum(it["label"] == "승인" for it, _ in pairs) / n,
        "ai_rate": approval_rate(grades),
        "misses": misses,
        "approve_hit": (
            sum(it["label"] == "승인" and g.decision == "승인" for it, g in pairs),
            sum(it["label"] == "승인" for it, _ in pairs),
        ),
        "reject_hit": (
            sum(it["label"] != "승인" and g.decision == "반려" for it, g in pairs),
            sum(it["label"] != "승인" for it, _ in pairs),
        ),
    }


if __name__ == "__main__":
    # 내 판정과 일치율 (실행: uv run --env-file .env python -m chagok.grade)
    from chagok.generate import EXAMPLES
    from chagok import db
    from chagok.search import is_hit, load_store

    # 1. API 없이: label_of 규칙, approval_rate, agreement 계산
    assert label_of("승인", "") == "승인"
    assert label_of("반려", "난이도 — 수식 요구", "통과", "통과") == "난이도"
    assert label_of("반려", "근거 — 노트에 없는 배경 지식", "탈락", "통과") == "근거"
    assert (
        label_of("반려", "1969년 … 필요없음", "탈락", "통과") == "근거"
    )  # 사유가 형식에 안 맞으면 근거 탈락 → 근거
    assert (
        label_of("반려", "모델 2 …", "통과", "탈락") == "분명함"
    )  # 명확함 탈락 → 분명함
    assert label_of("반려", "모번답안 수정 필요", "통과", "통과") == "기타"
    fake = [
        Grade(decision=d, confidence=0.8, reason="")
        for d in ["승인", "반려", "반려", "반려"]
    ]
    labels = [
        {"concept": c, "label": l}
        for c, l in zip("abcd", ["승인", "근거 없음", "수식", "승인"])
    ]
    r = agreement(labels, fake)
    assert (r["approve"], r["my_rate"], r["ai_rate"]) == (0.75, 0.5, 0.25), r
    assert (r["approve_hit"], r["reject_hit"]) == ((1, 2), (2, 2)), r
    shot_pool = [
        {"id": "r18", "concept": "퍼셉트론", "label": "승인"},
        {"id": "r20", "concept": "드롭아웃", "label": "근거"},
        {"id": "r99", "concept": "x", "label": "승인"},
        {"id": "r98", "concept": "퍼셉트론", "label": "수식"},
    ]
    assert [s["id"] for s in pick_shots(shot_pool, "퍼셉트론")] == [
        "r20"
    ]  # 같은 개념·SHOT_IDS 밖은 빠짐
    assert has_formula("hₜ = tanh(cₜ)") and has_formula("W_Q로 곱한다")
    assert not has_formula("기울기가 0이 되어 학습이 멈춘다")

    # 2. 내가 판정한 문제를 채점 AI에 돌린다
    chunks, _, _ = load_store()
    conn = db.connect()
    db.setup(conn)
    items = load_labeled(EXAMPLES)
    client = anthropic.Anthropic()
    grades = []
    for it in items:
        found = [ch for ch in chunks if is_hit(ch["id"], it["sources"])]
        assert found, (it["concept"], it["sources"])
        shots = pick_shots(items, it["concept"])
        grades.append(
            grade(
                it,
                found,
                previous_questions(conn, it["sources"], it["question"]),
                client,
                shots,
                key_points(it["concept"]),
            )
        )

    r = agreement(items, grades)
    n = len(items)
    print(f"내가 판정한 문제 {n}개 (eval/review_examples.md)")
    print(
        f"승인/반려 일치 {r['approve']:.2f} (판정 예시 {len(SHOT_IDS) if USE_SHOTS else 0}개, 같은 개념은 빼고)"
    )
    print(
        f"승인 맞힘 {r['approve_hit'][0]}/{r['approve_hit'][1]}  반려 맞힘 {r['reject_hit'][0]}/{r['reject_hit'][1]}"
    )
    print(f"내 승인율 {r['my_rate']:.2f}  추정 승인율 {r['ai_rate']:.2f}")
    right = [
        g.confidence
        for it, g in zip(items, grades)
        if (it["label"] == "승인") == (g.decision == "승인")
    ]
    wrong = [
        g.confidence
        for it, g in zip(items, grades)
        if (it["label"] == "승인") != (g.decision == "승인")
    ]
    if right and wrong:
        print(
            f"확신도 평균: 맞힌 것 {sum(right) / len(right):.2f}, 틀린 것 {sum(wrong) / len(wrong):.2f}"
        )
    for concept, mine, ai, conf, reason in r["misses"]:
        print(f"  {concept}: 나 {mine} / AI {ai} ({conf:.2f}) {reason}")
