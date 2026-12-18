"""검색 루프 판단: 후보 조각으로 문제를 만들 수 있는지 AI가 보고, 출제 조각이 든 조각 묶음 하나를 정한다.

흐름
    이름표 + 후보 조각 (출제 조각 + 앞뒤, 다시 찾으면 검색 3개를 더함)
      → judge: AI가 조각마다 관련 있나 + 묶음 + 개념인가 (부족하면 새 검색어) → 줄여 쓴 id 맞추기 → Judgment
    다시 찾기 루프는 graph의 search·judge 노드 (최대 MAX_RETRIES번, 그래도 부족하면 노트 부족)

규칙 (기획서 처음 값)
    - 부족하면 검색어를 바꿔 다시 찾는다. 최대 2번. 그래도 부족하면 "노트가 부족한 개념"
    - 지표: 문맥 정밀도 = 관련 있는 조각 수 ÷ 찾아온 조각 수 (AI 판정, 계산은 코드)
"""

import anthropic
from pydantic import BaseModel

from chagok.generate import READER, ask_claude, format_chunks, tag

RETRIEVE_MODEL = "claude-haiku-5-5"
MAX_RETRIES = 2  # 처음 1번 + 다시 찾기 2번 = 최대 3번 검색

RETRIEVE_SYSTEM = f"""<role>
너는 복습 문제를 만들기 전에 노트 조각을 살펴보는 검토자다. 개념 하나와 검색으로 찾아온 노트 조각들을 보고 세 가지를 판단한다.
</role>

<context>
{READER}
네가 묶은 조각만 다음 단계에서 문제의 근거가 된다.
</context>

<criteria>
- 관련: 조각마다 이 개념을 설명하는 내용이 있는지 본다. 이름만 스치듯 나오면 관련 없음이다.
- 조각 묶음: 한 질문으로 같이 물을 수 있는 조각끼리 묶는다. 묶음 하나가 질문 하나다. 질문은 쓰지 않고 조각만 묶는다.
  - 묶음마다 조각은 1~3개다. 이어져야 설명되는 조각, 소제목 때문에 나뉜 한 설명은 같은 묶음에 넣는다.
  - 같은 개념의 다른 면은 다른 묶음에 넣는다. 한 질문이 두 가지를 묻지 않게 한다.
  - 이 개념이나 그 구성 요소를 설명하는 조각만 넣는다. 한두 줄 언급뿐인 조각은 뺀다.
  - 한 조각은 한 묶음에만 넣는다. 묶음은 최대 2개다.
  - 묶음마다 노트 내용만으로 서술형 문제 하나와 모범 답안을 쓸 수 있어야 한다. 묶음이 하나라도 있으면 충분하다.
- 독립된 개념: 이 이름이 서술형 문제 하나를 낼 만한 독립된 개념인지 본다. 다른 개념을 설명하는 중에 나오는 부품·용어면 개념이 아니다. 예: "긍정적 예", "점수", "<eos>"는 개념이 아니다. "임계값", "패딩"은 개념이다.
</criteria>

<output>
1. 조각마다 관련 있음과 없음을 쓴다. <note_chunks>는 "출처:" 줄로 시작하는 덩어리 하나가 조각 하나다. 조각 수만큼만 판정하고, id는 출처를 그대로 쓴다.
2. 조각 묶음을 쓴다.
3. 충분한지 쓴다.
4. 충분하지 않으면 무엇이 빠졌는지 짧게 쓰고, 노트에서 그 내용을 찾을 새 검색어를 하나 쓴다. 새 검색어는 노트에 나올 법한 용어로, 개념 이름을 다르게 부르거나 더 구체적으로 좁힌 것이다.
5. 독립된 개념인지 쓴다. 개념이 아니면 충분하지 않은 것으로 보고, 새 검색어는 비운다.
</output>"""


class ChunkJudge(BaseModel):
    """조각 하나의 관련 판정."""

    id: str  # 조각 id (출처)
    relevant: bool  # 이 개념을 설명하는 내용이 있나 (문맥 정밀도)


class Judgment(BaseModel):
    """조각들 판단 결과. 충분하지 않으면 빠진 것과 새 검색어."""

    chunks: list[ChunkJudge]
    bundles: list[list[str]]  # 조각 묶음: 한 질문으로 같이 물을 수 있는 조각 id 1~3개
    enough: bool  # 조각 묶음이 하나라도 있나
    missing: str  # 빠진 내용 (충분하면 빈 문자열)
    new_query: str  # 다시 찾을 검색어 (충분하면 빈 문자열)
    is_concept: bool  # 문제 하나를 낼 만한 독립된 개념인가 (아니면 다시 찾지 않음)

    @property
    def precision(self) -> float:
        """문맥 정밀도: 관련 있는 조각 수 ÷ 조각 수."""
        return sum(c.relevant for c in self.chunks) / len(self.chunks)


def judge(concept: str, chunks: list[dict], client: anthropic.Anthropic, target: str) -> Judgment:
    """이름표 + 후보 조각 → AI → Judgment. 묶음은 출제 조각(target)이 든 것 하나만 남긴다.

    AI가 조각을 빼먹거나 id를 줄여 쓸 수 있어 코드로 맞춘다:
    - id가 없으면 마지막 소제목이 같은 조각으로, 그래도 없으면 버림
    - chunks: 후보마다 하나씩 (빠진 조각은 관련 없음) → 정밀도의 분모 = 후보 수
    - bundles: 한 조각은 한 묶음에만. 출제 조각이 든 묶음이 없으면, 출제 조각이 관련 있을 때 그 조각 하나로
    """
    user = (
        f"{tag('concept', concept)}\n\n{tag('note_chunks', format_chunks(chunks))}\n\n"
        f'위 노트 조각으로 "{concept}" 조각 묶음을 정하라.\n묶음은 하나만, 출제 조각 [{target}]을 반드시 넣는다.'
    )
    j = ask_claude(client, RETRIEVE_MODEL, RETRIEVE_SYSTEM, user, Judgment, f"{concept}: 검색 판단")

    ids = [ch["id"] for ch in chunks]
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
    j.bundles = [g for g in bundles if target in g][:1] or ([[target]] if target in relevant else [])
    j.enough = j.enough and bool(j.bundles)
    return j


if __name__ == "__main__":
    # API 없이 가짜 AI로: 줄여 쓴 id 맞추기, 빠진 조각은 관련 없음, 출제 조각이 든 묶음 하나만 (실행: uv run python -m chagok.retrieve_judge)
    from types import SimpleNamespace

    def fake_ai(output):
        parse = lambda **_: SimpleNamespace(stop_reason="end_turn", parsed_output=output)  # noqa: E731
        return SimpleNamespace(messages=SimpleNamespace(parse=parse))

    ids = ["n.md#T > 1. 가 > 소제목A", "n.md#T > 1. 가 > 소제목B", "n.md#T > 2. 나"]
    chunks = [{"id": i, "text": ""} for i in ids]
    rest = dict(enough=True, missing="", new_query="", is_concept=True)

    j = judge("x", chunks, fake_ai(Judgment(chunks=[ChunkJudge(id="소제목A", relevant=True)],
                                            bundles=[["소제목A", "없는 것"], [ids[0]], ["2. 나"]], **rest)), ids[0])
    assert [c.relevant for c in j.chunks] == [True, False, False] and j.bundles == [[ids[0]]] and j.enough
    assert j.precision == 1 / 3
    assert not judge("x", chunks, fake_ai(Judgment(chunks=[], bundles=[["없는 것"]], **rest)), ids[0]).enough

    one = [ChunkJudge(id=ids[1], relevant=True)]
    assert judge("x", chunks, fake_ai(Judgment(chunks=one, bundles=[[ids[0]], [ids[1], ids[2]]], **rest)), ids[2]).bundles == [[ids[1], ids[2]]]
    assert judge("x", chunks, fake_ai(Judgment(chunks=one, bundles=[[ids[0]]], **rest)), ids[1]).bundles == [[ids[1]]]  # 묶음에 없어도 관련 있으면
    assert not judge("x", chunks, fake_ai(Judgment(chunks=one, bundles=[[ids[0]]], **rest)), ids[2]).enough  # 관련도 없으면 부족
    print("OK")
