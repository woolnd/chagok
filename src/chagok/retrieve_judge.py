"""검색 후 판단: 찾아온 조각으로 문제를 만들 수 있는지 AI가 보고, 이번에 문제를 낼 조각이 든 조각 묶음 하나를 정한다.
하나의 주제로 하나의 질문을 하기 위해서 관련된 조각을 묶어서 사용한다.
"""

import anthropic
from pydantic import BaseModel

from chagok.generate import READER, ask_claude, format_chunks, tag

RETRIEVE_MODEL = "claude-haiku-5-5"
MAX_RETRIES = 2  # 처음 1번 + 다시 찾기 2번 = 최대 3번 검색

# 검색 판단 프롬프트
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

    id: str  # 조각 id
    relevant: bool  # 개념을 설명할 수 있는 내용이 있는지


class Judgment(BaseModel):
    """조각들 판단 결과. 충분하지 않으면 빠진 것과 새 검색어."""

    chunks: list[ChunkJudge]
    bundles: list[list[str]]  # 조각 묶음
    enough: bool  # 조각 묶음 존재 여부 (문제 출제에 충분한지)
    missing: str  # 빠진 내용
    new_query: str  # 다시 찾을 검색어
    is_concept: bool  # 문제를 출제할 만한 개념이 되는가

    @property
    def precision(self) -> float:
        """문맥 정밀도: 후보 조각 중 개념을 설명하는 조각의 비율"""
        return sum(c.relevant for c in self.chunks) / len(self.chunks)


def judge(
    concept: str, chunks: list[dict], client: anthropic.Anthropic, target: str
) -> Judgment:
    """이름표 + 후보 조각 → AI → Judgment. 이미 정해진 출제 조각(target)을 혼자 낼지 다른 조각과 묶을지 판단하고, 그 묶음 하나만 남긴다."""

    # user 프롬프트
    user = (
        f"{tag('concept', concept)}\n\n{tag('note_chunks', format_chunks(chunks))}\n\n"
        f'위 노트 조각으로 "{concept}" 조각 묶음을 정하라.\n묶음은 하나만, 출제 조각 [{target}]을 반드시 넣는다.'
    )

    j = ask_claude(
        client, RETRIEVE_MODEL, RETRIEVE_SYSTEM, user, Judgment, f"{concept}: 검색 판단"
    )

    ids = [c["id"] for c in chunks]  # 후보 조각들의 전체 id 목록
    tail = {
        i.split(" > ")[-1]: i for i in ids
    }  # AI가 id를 소제목만 줄여 써도 복원할 수 있게 {소제목: 전체 id} 매핑표 생성

    def match(i: str) -> str | None:
        # AI가 준 id가 그대로 있으면 반환하고, 줄여 썼거나 일부가 다르면 마지막 소제목으로 전체 id를 복원 (못 찾으면 None)
        return i if i in ids else tail.get(i.split(" > ")[-1].strip())

    relevant = {
        match(c.id) for c in j.chunks if c.relevant
    }  # AI가 관련 있음으로 본 조각들의 전체 id만 복원해 집합으로 모음
    j.chunks = [
        ChunkJudge(id=i, relevant=i in relevant) for i in ids
    ]  # 후보 조각 전체(ids) 기준으로 목록을 재구성 (AI가 빼먹은 조각은 관련 없음으로 처리해 정밀도 분모를 맞춤)

    used, bundles = set(), []

    for g in j.bundles:
        # id 복원 후 중복 제거, 존재하지 않는 조각(None)과 앞선 묶음에 이미 쓴 조각 제외
        g = [m for m in dict.fromkeys(match(i) for i in g) if m and m not in used]
        if g:
            used.update(g)
            bundles.append(g)

    # target(출제 조각)이 포함된 첫 번째 묶음 1개만 남김. 없으면 target이 관련 있을 때만 단독 묶음 생성, 아니면 빈 리스트
    j.bundles = [g for g in bundles if target in g][:1] or (
        [[target]] if target in relevant else []
    )
    j.enough = j.enough and bool(
        j.bundles
    )  # AI가 충분하다고(True) 판단했더라도 최종 묶음이 비어 있으면 False로 보정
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
