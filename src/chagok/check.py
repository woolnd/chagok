"""근거 루프: 만든 문제를 검사 AI가 근거·명확함으로 판정하고, 탈락이면 다시 만든다.

흐름
    문제 + 조각 묶음 → check (문장마다 근거 있나 + 명확한가) → Verdict.passed → 탈락이면 feedback을 generate에 넘겨 다시
    다시 만들기 루프는 graph의 generate·check 노드 (최대 MAX_RETRIES번, 계속 실패하면 버림)

규칙 (기획서 처음 값)
    - 기준 2개만, 통과/탈락: 근거(모범 답안 문장마다 노트에 있나), 명확함(무엇을 답할지 분명한가)
    - 검사 AI는 생성 AI와 다른 지시문. 난이도·채점 포인트는 검사하지 않는다
"""

import anthropic
from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema

from chagok.generate import READER, Question, ask_claude, criteria, format_chunks, tag
from chagok.grade import FORMULA

CHECK_MODEL = "claude-haiku-5-5"
MAX_RETRIES = 2  # 처음 1번 + 다시 만들기 2번 = 최대 3번 생성

# 검사 지시문: 근거·분명함 두 기준만 (기획서). 생성 지시문(SYSTEM)과 따로 둔다 (#54)
CHECK_SYSTEM = f"""<role>
너는 복습 문제를 검사하는 검사자다. 문제는 고치지 않고, 두 기준으로만 통과와 탈락을 판정한다.
</role>

<context>
{READER}
탈락한 문제는 네가 쓴 이유를 받아 다시 만들어진다.
</context>

<criteria>
아래 두 기준 중 하나라도 반려에 해당하면 탈락이다.
{criteria("근거", "분명함")}
</criteria>

<output>
1. 문장마다 근거가 된 노트 원문을 먼저 그대로 인용하고(찾을 수 없으면 "없음"), 그다음 판정한다.
2. 분명함이 탈락이면 무엇이 애매한지 한 줄로 쓴다.
</output>"""


class SentenceCheck(BaseModel):
    """모범 답안 문장 하나의 근거 판정."""

    sentence: str  # 모범 답안 문장
    quote: str  # 근거가 된 노트 원문 (없으면 "없음"). grounded보다 앞: 인용을 먼저 쓰고 판정하게
    grounded: bool  # 노트에 있는 내용인가


class Verdict(BaseModel):
    """검사 결과. 근거는 문장마다 판정하고, 하나라도 근거 없음이면 근거 탈락."""

    sentences: list[SentenceCheck]
    clear: bool  # 분명함 통과인가
    clear_reason: str  # 분명함 탈락 이유 (통과면 빈 문자열)
    formula: SkipJsonSchema[bool] = False  # 코드가 채움 (AI 출력 칸 아님): 질문·답안에 수식 기호 (grade.FORMULA)

    @property
    def grounded(self) -> bool:
        """근거 통과: 모든 문장이 근거 있음."""
        return all(s.grounded for s in self.sentences)

    @property
    def passed(self) -> bool:
        """근거·분명함 둘 다 통과, 수식 없음."""
        return self.clear and self.grounded and not self.formula


def check(question: Question, chunks: list[dict], client: anthropic.Anthropic) -> Verdict:
    """문제 + 조각 → 검사 AI → Verdict. 채점 포인트는 넣지 않는다 (검사 대상이 아님).

    수식 기호가 있으면 AI 없이 탈락 → 말로 바꿔 다시 만든다 (채점·내 검토에서 늘 반려라서. 예: 임계값(θ))
    """
    if FORMULA.search(question.question) or FORMULA.search(question.answer):
        return Verdict(sentences=[], clear=True, clear_reason="", formula=True)
    user = "\n\n".join([tag("note_chunks", format_chunks(chunks)), tag("question", question.question), tag("answer", question.answer)])
    return ask_claude(client, CHECK_MODEL, CHECK_SYSTEM, user, Verdict, f"검사: {question.question}")


def feedback(verdict: Verdict) -> str:
    """탈락 이유 → 다시 만들 때 생성 AI에게 줄 글. 예: 근거 없음: "1969년 …" -> 노트에 없는 내용"""
    lines = [f'근거 없음: "{s.sentence}" -> 노트에 없는 내용' for s in verdict.sentences if not s.grounded]
    if not verdict.clear:
        lines.append(f"분명함 탈락: {verdict.clear_reason}")
    if verdict.formula:
        lines.append("난이도 탈락: 수식·기호(θ 같은 그리스 문자 포함)가 있음 -> 말로 바꿔 쓴다")
    return "\n".join(lines)


if __name__ == "__main__":
    # 내 판정과 맞는지: eval/review_examples.md 50개를 검사 AI에 돌려 근거·명확함 일치율
    # 실행: uv run --env-file .env python -m chagok.check
    from chagok.generate import EXAMPLES
    from chagok.grade import load_labeled
    from chagok.search import load_store
    from chagok.store import same_chunk

    # 판정·feedback은 API 없이 먼저 확인
    ok = SentenceCheck(sentence="가", grounded=True, quote="가")
    bad = SentenceCheck(sentence="1969년", grounded=False, quote="")
    assert Verdict(sentences=[ok, ok], clear=True, clear_reason="").passed
    assert not Verdict(sentences=[ok, bad], clear=True, clear_reason="").passed
    assert not Verdict(sentences=[ok], clear=False, clear_reason="애매함").passed
    assert feedback(Verdict(sentences=[ok, bad], clear=False, clear_reason="애매함")).count("\n") == 1

    chunks, _, _ = load_store()
    client = anthropic.Anthropic()

    # 1. 예시 50개: 출처 → 조각, 내 근거·명확함 판정과 비교
    items = load_labeled(EXAMPLES)
    same = {"근거": 0, "명확함": 0}
    misses = []
    for it in items:
        rid = it["id"]
        found = [ch for ch in chunks if same_chunk(ch["id"], it["sources"])]
        assert found, (rid, it["sources"])

        q = Question(question=it["question"], answer=it["answer"], points=[])
        v = check(q, found, client)
        mine = {"근거": it["grounded"], "명확함": it["clear"]}
        ai = {"근거": v.grounded, "명확함": v.clear}
        for k in same:
            if mine[k] == ai[k]:
                same[k] += 1
            else:
                why = [s.sentence for s in v.sentences if not s.grounded] if k == "근거" else [v.clear_reason]
                misses.append(f"  {rid} {k}: 나 {'통과' if mine[k] else '탈락'} / AI {'통과' if ai[k] else '탈락'} {why}")

    n = len(items)
    print(f"예시 {n}개 · 내 판정과 일치: 근거 {same['근거']}/{n}, 명확함 {same['명확함']}/{n}")
    print("\n".join(misses) or "  다른 판정 없음")

    print("OK")
