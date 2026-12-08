"""검색 루프 판단: 후보 조각으로 문제를 만들 수 있는지 AI가 보고 조각 묶음을 정한다. 부족하면 새 검색어를 낸다.

흐름
    "기울기 소실" + 후보 조각 (위키 출처 조각 + 앞뒤, 또는 검색 3개)
      │ judge            AI가 조각마다 관련 있나 + 조각 묶음(한 질문으로 같이 물을 수 있는 조각 1~3개) → Judgment (부족하면 새 검색어도)
      │ tidy             AI가 줄여 쓴 조각 id를 맞추고 묶음 정리
      ▼
    Judgment             다시 찾기 루프는 graph의 search·judge 노드 (최대 MAX_RETRIES번, 그래도 부족하면 노트 부족)

규칙 (기획서 처음 값)
    - AI가 조각마다 관련 있는지 보고, 문제를 만들 만큼 충분한지 판단한다
    - 부족하면 검색어를 바꿔 다시 찾는다. 최대 2번
    - 그래도 부족하면 "노트가 부족한 개념"으로 표시하고 넘어간다
    - 지표: 문맥 정밀도 = 관련 있는 조각 수 ÷ 찾아온 조각 수 (AI 판정, 계산은 코드)
    - 조각 묶음 하나 = 질문 하나 (개념당 최대 MAX_QUESTIONS개, graph.ask, #52)
"""


import anthropic  # Claude API
from pydantic import BaseModel  # 출력 형식 (판단)

from chagok.generate import MAX_TOKENS, format_chunks

RETRIEVE_MODEL = "claude-haiku-5-5"
MAX_RETRIES = 2  # 처음 1번 + 다시 찾기 2번 = 최대 3번 검색
MAX_QUESTIONS = 2  # 개념 하나에서 만들 질문(= 조각 묶음) 수 상한 (#52. 5개면 평가셋 50개에서 질문 119개라 너무 많음)

# 판단 지시문 초안. 생성·검사 지시문과 따로 둔다
RETRIEVE_SYSTEM = """너는 복습 문제를 만들기 전에 노트 조각을 살펴보는 검토자다.
개념 하나와 검색으로 찾아온 노트 조각들을 보고 세 가지를 판단한다.
노트 조각은 "출처:" 줄로 시작하는 덩어리 하나가 한 개다. 안의 ### 소제목으로 나누지 말고, 조각 수만큼만 판정하며, id는 출처를 그대로 쓴다.

1. 조각마다: 이 개념을 설명하는 내용이 들어 있는가. 이름만 스치듯 나오면 관련 없음이다.
2. 조각 묶음: 한 질문으로 같이 물을 수 있는 조각끼리 묶는다. 묶음 하나 = 질문 하나. 질문은 쓰지 않고 조각만 묶는다.
   - 묶음마다 조각 1~3개. 이어져야 설명되는 조각, 소제목 때문에 나뉜 한 설명은 같은 묶음에
   - 같은 개념의 다른 면은 다른 묶음에 (한 질문이 두 가지를 묻지 않게)
   - 이 개념이나 그 구성 요소를 설명하는 조각만. 한두 줄 언급뿐인 조각은 빼기
   - 한 조각은 한 묶음에만. 묶음은 최대 {max_q}개
   - 묶음마다 노트 내용만으로 서술형 문제 하나와 모범 답안을 쓸 수 있어야 한다. 묶음이 하나라도 있으면 충분하다.
3. 개념인가: 이 이름이 서술형 문제 하나를 낼 만한 독립된 개념인가. 다른 개념을 설명하는 중에 나오는 부품·용어면 아니다.
   예: "긍정적 예", "점수", "<eos>"는 개념이 아니다. "임계값", "패딩"은 개념이다.
   개념이 아니면 충분하지 않은 것으로 보고, 새 검색어는 비운다.

충분하지 않으면 무엇이 빠졌는지 짧게 쓰고, 노트에서 그 내용을 찾을 새 검색어를 하나 제안한다.
새 검색어는 노트에 나올 법한 용어로, 개념 이름을 다르게 부르거나 더 구체적으로 좁힌 것이다.""".replace("{max_q}", str(MAX_QUESTIONS))


class ChunkJudge(BaseModel):
    """조각 하나의 관련 판정."""

    id: str  # 조각 id (출처)
    relevant: bool  # 이 개념을 설명하는 내용이 있나 (문맥 정밀도)


class Judgment(BaseModel):
    """조각들 판단 결과. 충분하지 않으면 빠진 것과 새 검색어."""

    chunks: list[ChunkJudge]
    bundles: list[list[str]]  # 조각 묶음: 한 질문으로 같이 물을 수 있는 조각 id 1~3개. 묶음 하나 = 질문 하나
    enough: bool  # 조각 묶음이 하나라도 있나
    missing: str  # 빠진 내용 (충분하면 빈 문자열)
    new_query: str  # 다시 찾을 검색어 (충분하면 빈 문자열)
    is_concept: bool  # 문제 하나를 낼 만한 독립된 개념인가 (아니면 다시 찾지 않음)

    @property
    def precision(self) -> float:
        """문맥 정밀도: 관련 있는 조각 수 ÷ 조각 수."""
        count = 0
        for c in self.chunks:
            if c.relevant:
                count += 1
        return count / len(self.chunks)


def judge(concept: str, chunks: list[dict], client: anthropic.Anthropic, target: str = "") -> Judgment:
    """개념 + 조각 → AI → Judgment (조각 id를 맞춰 정리해서).

    - system=RETRIEVE_SYSTEM, user 메시지 = 개념 + format_chunks(조각)
    - client.messages.parse(..., output_format=Judgment), generate와 같은 stop_reason 확인
    - 조각이 많으면(위키 출처 + 앞뒤, 20개 안팎) AI가 일부를 빼먹거나 id를 줄여 쓴다 → tidy로 맞춤
    - target: 출제할 조각 id (#60). 있으면 그 조각을 반드시 넣은 묶음 하나만
    """
    ask = f'위 노트 조각으로 "{concept}" 조각 묶음을 정하라.'
    if target:
        ask += f"\n묶음은 하나만, 출제 조각 [{target}]을 반드시 넣는다."
    user = f"[개념]\n{concept}\n\n[노트 조각]\n{format_chunks(chunks)}\n\n{ask}"
    response = client.messages.parse(
        model=RETRIEVE_MODEL,
        max_tokens=MAX_TOKENS,
        system=RETRIEVE_SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_format=Judgment,
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"{concept}: 검색 판단 실패 ({response.stop_reason})")
    return tidy(response.parsed_output, [ch["id"] for ch in chunks], target)


def tidy(j: Judgment, ids: list[str], target: str = "") -> Judgment:
    """AI 판단의 조각 id를 실제 조각 id로 맞춘다.

    - 그대로 있으면 그대로, 없으면 마지막 소제목이 같은 조각으로 (AI가 id를 줄여 쓸 때), 그래도 없으면 버림
    - chunks: 조각마다 하나씩 (빠진 조각은 관련 없음으로) → 문맥 정밀도의 분모가 찾아온 조각 수
    - bundles: 한 조각은 한 묶음에만, 빈 묶음은 빼고, 최대 MAX_QUESTIONS개. enough는 묶음이 있을 때만
    - target이 있으면 그 조각이 든 묶음 하나만. 없으면 출제 조각이 관련 있을 때 그 조각 하나로 (#60)
    """
    tail = {i.split(" > ")[-1]: i for i in ids}

    def match(i: str) -> str | None:
        return i if i in ids else tail.get(i.split(" > ")[-1].strip())

    relevant = {match(c.id) for c in j.chunks if c.relevant}
    j.chunks = [ChunkJudge(id=i, relevant=i in relevant) for i in ids]
    used, bundles = set(), []
    for g in j.bundles:
        g = [m for m in dict.fromkeys(match(i) for i in g) if m and m not in used]
        if g:
            used.update(g)
            bundles.append(g)
    if target:
        bundles = [g for g in bundles if target in g][:1] or ([[target]] if target in relevant else [])
    j.bundles = bundles[:MAX_QUESTIONS]
    j.enough = j.enough and bool(j.bundles)
    return j


if __name__ == "__main__":
    # 판단 결과 정리 확인 (API 없이). 문맥 정밀도는 experiment가 잰다
    # precision은 API 없이 먼저 확인
    yes, no = ChunkJudge(id="a", relevant=True), ChunkJudge(id="b", relevant=False)
    j = Judgment(chunks=[yes, yes, no], bundles=[], enough=True, missing="", new_query="", is_concept=True)
    assert j.precision == 2 / 3
    # tidy: 줄여 쓴 id 맞추기, 빠진 조각은 관련 없음, 한 조각은 한 묶음에만, 빈 묶음이면 충분하지 않음
    ids = ["n.md#T > 1. 가 > 소제목A", "n.md#T > 1. 가 > 소제목B", "n.md#T > 2. 나"]
    j = tidy(Judgment(chunks=[ChunkJudge(id="소제목A", relevant=True)], bundles=[["소제목A", "없는 것"], ["n.md#T > 1. 가 > 소제목A"], ["2. 나"]],
                      enough=True, missing="", new_query="", is_concept=True), ids)
    assert [c.relevant for c in j.chunks] == [True, False, False] and j.bundles == [[ids[0]], [ids[2]]] and j.enough
    assert not tidy(Judgment(chunks=[], bundles=[["없는 것"]], enough=True, missing="", new_query="", is_concept=True), ids).enough
    # target (#60): 출제 조각이 든 묶음 하나만, 없으면 관련 있을 때 그 조각 하나로, 관련도 없으면 부족
    two = dict(chunks=[ChunkJudge(id=ids[1], relevant=True)], enough=True, missing="", new_query="", is_concept=True)
    assert tidy(Judgment(bundles=[[ids[0]], [ids[1], ids[2]]], **two), ids, ids[2]).bundles == [[ids[1], ids[2]]]
    assert tidy(Judgment(bundles=[[ids[0]]], **two), ids, ids[1]).bundles == [[ids[1]]]
    assert not tidy(Judgment(bundles=[[ids[0]]], **two), ids, ids[2]).enough
    print("OK")
