"""근거 루프: 만든 문제를 검사 AI가 근거·명확함으로 판정하고, 탈락이면 다시 만든다.

흐름
    Question (generate가 만든 문제) + 조각 3개
      │ check            검사 AI → 문장마다 근거 있나 + 명확한가 → Verdict
      │ Verdict.passed   근거·명확함 둘 다 통과인가
      │ feedback         탈락 이유를 글로 → 다시 만들 때 generate에 넘김
      ▼
    다시 만들기 루프는 graph의 generate·check 노드 (최대 MAX_RETRIES번, 계속 실패하면 버림)

규칙 (기획서 처음 값)
    - 기준 2개만, 통과/탈락: 근거(모범 답안 문장마다 노트에 있나), 명확함(무엇을 답할지 분명한가)
    - 하나라도 탈락이면 이유를 알려주고 다시 만든다. 최대 2번, 계속 실패하면 버린다
    - 검사 AI는 생성 AI와 다른 지시문을 쓴다
    - 난이도·채점 포인트는 검사하지 않는다
    - 검사 AI는 Claude로 시작. Claude vs Jev는 3단계에서 내 판단과 더 맞는 쪽으로 정한다
"""

import anthropic  # Claude API
from pydantic import BaseModel  # 출력 형식 (판정)

from chagok.generate import MAX_TOKENS, Question, format_chunks

CHECK_MODEL = "claude-haiku-5-5"
MAX_RETRIES = 2  # 처음 1번 + 다시 만들기 2번 = 최대 3번 생성

# 검사 지시문: 근거·명확함 두 기준만 (기획서). 생성 지시문(SYSTEM)과 따로 둔다 (#54)
CHECK_SYSTEM = """너는 복습 문제를 검사하는 검사자다. 문제를 고치지 말고, 아래 두 기준으로만 판정한다.
문제를 받는 사람은 출근길에 메일로 받아, 노트 없이 머릿속으로 1분 안에 답한다.

1. 근거: 모범 답안의 모든 문장이 노트 조각에 있는 내용인가
   - 문장마다 근거가 된 노트 원문을 먼저 그대로 인용하고(찾을 수 없으면 "없음"), 그다음 판정한다
   - 노트 내용을 다른 말로 바꾸거나 여러 문장을 합친 것은 통과
   - 노트에 없는 내용이 한 문장이라도 있으면 탈락
     (노트와 다른 사실, 노트에 없는 단정 표현(항상, 반드시), 노트에 없는 새 결론도 포함)
2. 명확함: 노트 없이 질문을 한 번 읽고 무엇을 답할지 바로 떠오르는가
   - 돌려 말함, "~와 비교하여"·"~를 중심으로" 같은 조건이 겹침, 다른 것과 헷갈리는 이름이 있으면 탈락
   - 노트를 봐야 아는 표현("모델 2", "위 그림", "뒤의")이 있거나, 답이 여러 방향으로 갈 수 있으면 탈락
   - 탈락이면 무엇이 애매한지 한 줄로 쓴다"""


class SentenceCheck(BaseModel):
    """모범 답안 문장 하나의 근거 판정."""

    sentence: str  # 모범 답안 문장
    quote: str  # 근거가 된 노트 원문 (없으면 "없음"). grounded보다 앞: 인용을 먼저 쓰고 판정하게
    grounded: bool  # 노트에 있는 내용인가


class Verdict(BaseModel):
    """검사 결과. 근거는 문장마다 판정하고, 하나라도 근거 없음이면 근거 탈락."""

    sentences: list[SentenceCheck]
    clear: bool  # 명확함 통과인가
    clear_reason: str  # 명확함 탈락 이유 (통과면 빈 문자열)

    @property
    def grounded(self) -> bool:
        """근거 통과: 모든 문장이 근거 있음."""
        return all(s.grounded for s in self.sentences)

    @property
    def passed(self) -> bool:
        """근거·명확함 둘 다 통과."""
        return self.clear and self.grounded


def check(
    question: Question, chunks: list[dict], client: anthropic.Anthropic
) -> Verdict:
    """문제 + 조각 → 검사 AI → Verdict.

    - system=CHECK_SYSTEM, user 메시지 = 노트 조각(format_chunks) + 질문 + 모범 답안
    - 채점 포인트는 넣지 않는다 (검사 대상이 아님)
    - client.messages.parse(..., output_format=Verdict), generate와 같은 stop_reason 확인
    """
    user = (
        f"[노트 조각]\n{format_chunks(chunks)}\n\n"
        f"[질문]\n{question.question}\n\n"
        f"[모범 답안]\n{question.answer}"
    )

    response = client.messages.parse(
        model=CHECK_MODEL,
        max_tokens=MAX_TOKENS,
        system=CHECK_SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_format=Verdict,
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"검사 실패 ({response.stop_reason}): {question.question}")

    return response.parsed_output


def feedback(verdict: Verdict) -> str:
    """탈락 이유를 생성 AI에게 줄 글로 만든다.

    예:
        근거 없음: "1969년 민스키와 페퍼트가 지적해 ..." → 노트에 없는 내용
        명확함 탈락: 설명할 범위가 정해지지 않음
    """
    lines = []

    for s in verdict.sentences:
        if s.grounded:
            continue
        lines.append(f'근거 없음: "{s.sentence}" -> 노트에 없는 내용')

    if not verdict.clear:
        lines.append(f"명확함 탈락: {verdict.clear_reason}")
    return "\n".join(lines)


if __name__ == "__main__":
    # 내 판정과 맞는지: eval/review_examples.md 50개를 검사 AI에 돌려 근거·명확함 일치율
    # 실행: uv run --env-file .env python -m chagok.check
    import re

    from chagok.generate import EXAMPLES
    from chagok.search import is_hit, load_store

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
    def get(block: str, name: str) -> str:
        return re.search(rf"^- {name}: (.*)", block, re.M).group(1).strip()

    text = EXAMPLES.read_text(encoding="utf-8")
    blocks = re.split(r"^## ", text, flags=re.M)[1:]
    same = {"근거": 0, "명확함": 0}
    misses = []
    for block in blocks:
        rid = block.split(" · ")[0]
        # "a.md#제목 > 4. 소제목 > X; 5. 다른 소제목" → 뒤쪽은 앞의 "a.md#제목"을 붙여 완성
        sources = get(block, "출처").split("; ")
        head = sources[0].split(" > ")[0]
        sources = [s if "#" in s else f"{head} > {s}" for s in sources]
        found = [ch for ch in chunks if is_hit(ch["id"], sources)]
        assert found, (rid, sources)

        q = Question(question=get(block, "질문"), answer=get(block, "모범 답안"), points=[])
        v = check(q, found, client)
        mine = {"근거": get(block, "근거") == "통과", "명확함": get(block, "명확함") == "통과"}
        ai = {"근거": v.grounded, "명확함": v.clear}
        for k in same:
            if mine[k] == ai[k]:
                same[k] += 1
            else:
                why = [s.sentence for s in v.sentences if not s.grounded] if k == "근거" else [v.clear_reason]
                misses.append(f"  {rid} {k}: 나 {'통과' if mine[k] else '탈락'} / AI {'통과' if ai[k] else '탈락'} {why}")

    n = len(blocks)
    print(f"예시 {n}개 · 내 판정과 일치: 근거 {same['근거']}/{n}, 명확함 {same['명확함']}/{n}")
    print("\n".join(misses) or "  다른 판정 없음")

    print("OK")
