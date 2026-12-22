"""문제 검사: 만든 문제를 검사 AI가 근거와 형식을 판정한다.
수식 기호·목록에 없는 비교 개념은 AI 없이 코드가 먼저 탈락시키고, 탈락 이유는 generate에 넘겨 다시 만들게 한다.
"""

import anthropic
from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema

from chagok.generate import Question, ask_claude, criteria, format_chunks, tag
from chagok.grade import FORMULA

CHECK_MODEL = "claude-haiku-5-5"  # 검사 AI 모델명
MAX_RETRIES = 2  # 처음 1번 + 다시 만들기 2번 = 최대 3번 생성

# 검사 관련 프롬프트
CHECK_SYSTEM = f"""<role>
복습 문제를 근거와 형식 두 가지로만 검사한다. 문제는 고치지 않는다.
</role>

<criteria>
{criteria("근거", "형식")}
</criteria>

<output>
1. 답안 문장마다 노트에서 찾은 문장을 그대로 옮긴다. 없으면 "없음".
2. 형식이 탈락이면 왜 탈락인지 한 줄로 쓴다. (예: 노트에 동작 순서가 없음)
</output>"""


class SentenceCheck(BaseModel):
    """모범 답안 문장 하나가 노트에 근거하는지 판정한 결과 클래스"""

    sentence: str  # 모범 답안 문장
    quote: str  # 근거가 된 노트 원문
    grounded: bool  # 노트에 있는 내용인가


class Verdict(BaseModel):
    """검사 결과 클래스이며 근거는 문장마다 판정하며 하나라도 근거가 없으면 근거를 탈락시킨다."""

    sentences: list[SentenceCheck]
    form_ok: bool  # 형식 통과인가
    form_reason: str  # 형식 탈락 이유
    code: SkipJsonSchema[str] = ""  # 코드로 검사 후 탈락 사유

    @property
    def grounded(self) -> bool:
        """모든 문장이 근거가 있는지"""
        return all(s.grounded for s in self.sentences)

    @property
    def passed(self) -> bool:
        """근거와 형식 둘 다 통과이며 코드로 된 검사 통과인지"""
        return self.form_ok and self.grounded and not self.code


def check(question: Question, chunks: list[dict], client: anthropic.Anthropic, concepts: list[str] | None = None) -> Verdict:
    """문제와 조각을 검사 AI로 판정해 Verdict를 반환한다. (채점 포인트는 제외)
    수식 기호나 목록(concepts)에 없는 비교 개념은 AI 호출 없이 코드로 먼저 탈락시킨다.
    """
    # 1. 코드 검사: 질문이나 모범 답안에 수식·그리스 문자 기호가 있으면 AI 호출 없이 탈락
    if FORMULA.search(question.question) or FORMULA.search(question.answer):
        return Verdict(sentences=[], form_ok=True, form_reason="", code="수식 탈락: 수식·기호(θ 같은 그리스 문자 포함)가 있음 -> 말로 바꿔 쓴다")
    # 2. 코드 검사: "차이" 형식인데 비교 대상(other)이 후보 목록(concepts)에 없으면 탈락 (concepts=None이면 생략)
    if concepts is not None and question.form == "차이" and question.other not in concepts:
        return Verdict(sentences=[], form_ok=True, form_reason="", code=f'비교 개념 탈락: "{question.other}"는 <concepts>에 없음 -> <concepts>에서 고르거나 다른 형식')

    # 노트 조각, 질문, 모범 답안을 XML 태그로 묶어 검사 AI 호출
    user = "\n\n".join([tag("note_chunks", format_chunks(chunks)), tag("question", question.question), tag("answer", question.answer)])
    return ask_claude(client, CHECK_MODEL, CHECK_SYSTEM, user, Verdict, f"검사: {question.question}")


def feedback(verdict: Verdict) -> str:
    """다시 만들 때 생성 AI에게 전달할 탈락 사유를 문자열로 정리한다."""
    # 근거 없는 문장들을 리스트로 먼저 수집
    lines = [f'근거 없음: "{s.sentence}" -> 노트에 없는 내용' for s in verdict.sentences if not s.grounded]
    if not verdict.form_ok:  # 형식 검사 탈락 사유 추가
        lines.append(f"형식 탈락: {verdict.form_reason}")
    if verdict.code:  # 코드 검사 탈락 사유 추가 (수식 기호, 목록 밖 비교 개념)
        lines.append(verdict.code)
    return "\n".join(lines)  # 수집한 탈락 사유들을 줄바꿈으로 이어 붙여 반환


if __name__ == "__main__":
    # 내 판정과 맞는지: eval/review_examples.md를 검사 AI에 돌려 근거·형식 일치율
    # 실행: uv run --env-file .env python -m chagok.generate_judge
    from chagok.generate import EXAMPLES
    from chagok.grade import load_labeled
    from chagok.retrieve import load_store
    from chagok.store import same_chunk

    # 판정·feedback은 API 없이 먼저 확인
    ok = SentenceCheck(sentence="가", grounded=True, quote="가")
    bad = SentenceCheck(sentence="1969년", grounded=False, quote="")
    assert Verdict(sentences=[ok, ok], form_ok=True, form_reason="").passed
    assert not Verdict(sentences=[ok, bad], form_ok=True, form_reason="").passed
    assert not Verdict(
        sentences=[ok], form_ok=False, form_reason="노트에 동작 순서가 없음"
    ).passed
    assert (
        feedback(
            Verdict(
                sentences=[ok, bad],
                form_ok=False,
                form_reason="노트에 동작 순서가 없음",
            )
        ).count("\n")
        == 1
    )
    # 코드 검사: 목록에 없는 비교 개념은 AI 없이 탈락 (client=None이라 AI를 부르면 터짐)
    diff = Question(
        form="차이",
        other="GRU",
        answer="가",
        points=[],
        question="LSTM과 GRU의 차이점을 설명해줘",
    )
    assert "비교 개념 탈락" in feedback(check(diff, [], None, concepts=["RNN"]))
    assert "수식 탈락" in feedback(
        check(diff.model_copy(update={"answer": "hₜ = tanh(cₜ)"}), [], None)
    )

    chunks, _, _ = load_store()
    client = anthropic.Anthropic()

    # 1. 예시: 출처 → 조각, 내 근거·형식 판정과 비교
    items = load_labeled(EXAMPLES)
    same = {"근거": 0, "형식": 0}
    misses = []
    for it in items:
        rid = it["id"]
        found = [ch for ch in chunks if same_chunk(ch["id"], it["sources"])]
        assert found, (rid, it["sources"])

        q = Question(
            form="설명",
            other="",
            question=it["question"],
            answer=it["answer"],
            points=[],
        )  # 형식·비교 개념은 코드 검사만 써서 아무 값
        v = check(q, found, client)
        mine = {"근거": it["grounded"], "형식": it["form_ok"]}
        ai = {"근거": v.grounded, "형식": v.form_ok}
        for k in same:
            if mine[k] == ai[k]:
                same[k] += 1
            else:
                why = (
                    [s.sentence for s in v.sentences if not s.grounded]
                    if k == "근거"
                    else [v.form_reason or v.code]
                )
                misses.append(
                    f"  {rid} {k}: 나 {'통과' if mine[k] else '탈락'} / AI {'통과' if ai[k] else '탈락'} {why}"
                )

    n = len(items)
    print(
        f"예시 {n}개 · 내 판정과 일치: 근거 {same['근거']}/{n}, 형식 {same['형식']}/{n}"
    )
    print("\n".join(misses) or "  다른 판정 없음")

    print("OK")
