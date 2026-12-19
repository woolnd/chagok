"""문제 생성: 개념과 조각 묶음으로 복습 문제 하나(형식·모범 답안·채점 포인트)를 만든다.
AI는 질문 형식만 고르고 질문 문장은 형식 템플릿으로 만든다. 문제의 근거는 항상 노트 원문(조각)에서 가져온다.
"""

import os
import re
from pathlib import Path
from typing import Literal

import anthropic
import httpx
from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema

from chagok.store import ROOT

MODEL = "gemma-4-e4b-q4"  # 생성 모델
FALLBACK_MODEL = "claude-haiku-5-5"  # 로컬 모델 실패 시 대체 모델
MAX_TOKENS = 16000  # Claude 출력 토큰 한도
OLLAMA_URL = os.environ.get(
    "OLLAMA_URL", "http://localhost:11434"
)  # 맥북 Ollama 기본 주소

OLLAMA_MAX_TOKENS = 2000  # 자체 모델 출력 한도
EXAMPLES = ROOT / "eval" / "review_examples.md"  # 내가 판정한 문제 예시 파일 (승인된 것만 지시문에 넣음)

# 공통 프롬프트
READER = "받는 사람은 출근길에 메일로 문제를 받고, 노트 없이 1분 안에 말로 답한다."

# 질문 형식 5개
FORMS = {
    "설명": ("{a}에 대해 설명해줘", "무엇인지 (한 줄 정의)"),
    "이유": ("{a}는 왜 필요한지 설명해줘", "왜 필요한지 (기법)"),
    "원인": ("{a}는 왜 생기는지 설명해줘", "왜 생기는지 (현상)"),
    "동작": ("{a}가 어떻게 동작하는지 설명해줘", "돌아가는 순서 (단계가 2개 이상)"),
    "차이": ("{a}와 {b}의 차이점을 설명해줘", "두 개념을 직접 나란히 비교한 내용"),
}
# 공통 기준: 생성·검사·채점이 같은 글을 쓴다 (이름 = grade.REASONS, 바꾸면 같이 바꿀 것)
CRITERIA = {
    "형식": "형식: 고른 형식에 답할 내용이 노트에 있어야 한다. "
    "과대적합처럼 현상인 개념은 설명이나 원인만 고른다. "
    "차이는 두 개념이 같은 층위여야 하고, 한쪽이 다른 쪽의 종류나 부품이면 안 된다.",
    "근거": "근거: 답안은 노트에 있는 내용만 쓴다.",
    "맞춤": "맞춤: 첫 문장에서 바로 답한다. 첫 문장의 주어는 질문한 개념이고, 이유·원인 형식이면 첫 문장이 이유·원인이다.",
    "중복": "중복: 지난 질문과 같은 걸 묻지 않는다.",
}


def criteria(*names: str) -> str:
    """공통 기준(CRITERIA) 중 이름으로 고른 것만 "- 기준" 줄로 만든다. 이름을 안 주면 전체."""
    return "\n".join(f"- {CRITERIA[n]}" for n in names or CRITERIA)


def tag(name: str, body: str) -> str:
    """지시문·자료를 XML 태그로 나눈다."""
    return f"<{name}>\n{body}\n</{name}>"


# 시스템 프롬프트
SYSTEM = f"""<role>
노트로 복습 문제를 만든다.
</role>

<context>
{READER}
</context>

<forms>
{chr(10).join(f'- {name}: "{tmpl}" — 노트에 있어야 할 것: {need}' for name, (tmpl, need) in FORMS.items())}
</forms>

<criteria>
{criteria()}
</criteria>

<output>
1. 형식: 노트에 맞는 형식 하나를 고른다.
2. 비교 개념: 차이일 때만 <concepts>에서 하나 고른다. 아니면 비운다.
3. 모범 답안: 2~4문장. 합니다체로, 수식 없이 말로 쓴다.
   첫 문장에 결론을 쓰고, 나머지 문장은 그 근거를 노트에서 붙인다.
4. 채점 포인트: 꼭 들어갈 내용 2~3개.
</output>

<notes>
<examples>는 답안 길이만 참고한다.
</notes>"""


class Question(BaseModel):
    """만든 문제 하나. AI 칸은 모두 반드시 채워짐 (출력 형식으로 강제)."""  # 이 글은 API 스키마 설명으로 전달됨 → 바꾸지 말 것

    form: Literal["설명", "이유", "원인", "동작", "차이"]  # 질문 형식
    other: str  # 비교 개념(차이점 문제일 때만 해당)
    answer: str  # 모범 답안
    points: list[str]  # 채점 포인트
    question: SkipJsonSchema[str] = ""  # 코드로 채우고 형식 템플릿에 개념을 넣는다 (SkipJsonSchema: AI 출력 칸에서 뺌)


def has_final(word: str) -> bool:
    """개념 이름의 끝소리에 받침이 있는지 없는지 판단하는 함수 (조사 은/는·이/가·과/와 선택용).

    괄호 설명은 빼고 앞부분의 마지막 글자만 본다: "순환 신경망(RNN)" → "망"
    - 한글: '가'부터 받침 28개 단위로 반복되므로, 28로 나눈 나머지가 0이 아니면 받침 있음
    - 영어·숫자: 끝 글자 발음으로 어림 (-net, -ng, L·M·N·R, l·m·n·c, 숫자 0·1·3·6·7·8이면 받침 있음)
    """

    w = word.split("(")[0].strip() or word
    c = w[-1]

    if "가" <= c <= "힣":
        return (ord(c) - 0xAC00) % 28 != 0
    return w.lower().endswith(("net", "ng")) or c in "LMNRlmnc013678"


def make_question(form: str, concept: str, other: str = "") -> str:
    """형식과 개념으로 질문 문장을 만든다. 개념 끝소리 받침에 맞춰 조사(은/는·이/가·과/와)도 자동으로 바꾼다."""
    names = {"a": concept, "b": other}  # {a}(주 개념), {b}(비교 개념) 매핑
    pairs = {"는": "은", "가": "이", "와": "과"}  # 받침 없을 때 → 있을 때

    return re.sub(
        r"\{(a|b)\}(는|가|와)?",  # 찾고자하는 패턴
        lambda m: names[
            m[1]
        ]  # m[0]: 패턴 전체, m[1]: a/b(key), m[2]: 조사 → a/b에 해당하는 개념 꺼내기
        + (
            (pairs[m[2]] if has_final(names[m[1]]) else m[2]) if m[2] else ""
        ),  # 조사가 있을 때만 받침 있으면 pairs로 교체, 없으면 그대로
        FORMS[form][0],  # 원본 질문 템플릿
    )


def ask_claude(
    client: anthropic.Anthropic, model: str, system, user: str, output_format, what: str
):
    """Claude를 호출해 output_format 형식의 파싱된 결과를 반환한다. 거절·토큰 초과면 예외를 발생시킨다."""
    response = client.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=output_format,  # 응답을 강제로 맞출 Pydantic 스키마 등
    )

    # 안전 정책 거절이나 길이 초과로 응답이 깨졌으면 바로 중단
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"{what} 실패 ({response.stop_reason})")
    return response.parsed_output  # 파싱 완료된 객체 반환


def ask_model(client, system, user: str, output_format, what: str):
    """설정에 따라 로컬 모델이나 Claude로 문제를 생성한다. 로컬 실패 시 Claude로 대체한다."""

    # 설정된 모델이 Claude면 로컬 호출 없이 바로 Claude로 실행
    if MODEL.startswith("claude-"):
        return ask_claude(client, MODEL, system, user, output_format, what)

    try:
        # 로컬 모델은 system으로 문자열만 받으므로, 블록 리스트면 text만 꺼내 하나로 합침
        text = (
            system
            if isinstance(system, str)
            else "".join(block["text"] for block in system)
        )

        response = httpx.post(
            OLLAMA_URL + "/api/chat",  # 로컬 Ollama 채팅 API 주소
            json={
                "model": MODEL,  # 사용할 로컬 모델 이름
                "stream": False,  # 스트림 끔
                "think": False,  # 추론 끔
                "format": output_format.model_json_schema(),  # 출력 형식
                "options": {"num_predict": OLLAMA_MAX_TOKENS},  # 최대 생성 토큰 수 제한
                "messages": [
                    {
                        "role": "system",
                        "content": text,
                    },  # 앞에서 단일 문자열로 합친 시스템 프롬프트
                    {"role": "user", "content": user},  # 실제 질문 생성 요청 프롬프트
                ],
            },
            timeout=600,  # 로컬 모델 응답 대기 시간 제한 (600초 = 10분)
        )

        response.raise_for_status()  # HTTP 에러(4xx·5xx)면 바로 예외를 발생시켜 중단
        body = response.json()  # 응답 JSON을 파이썬 딕셔너리로 파싱
        if body.get("done_reason") == "length":  # 멈춘 이유가 길이 초과인 경우
            raise RuntimeError(f"{what} 실패 (length)")

        # Claude 호출 기록과 형식을 맞춰 client.calls에 누적 → 나중에 사용량·비용을 한 번에 집계
        # (모델, 입력 토큰, 출력 토큰, 캐시 토큰 2개: Ollama는 캐시가 없어 0)
        client.calls.append(
            (MODEL, body["prompt_eval_count"], body["eval_count"], 0, 0)
        )
        # 응답 문자열(JSON)을 output_format으로 검증·변환해 반환
        return output_format.model_validate_json(body["message"]["content"])

    except Exception as e:
        # 로컬 호출·파싱 중 어떤 에러든 나면 로그를 찍고 FALLBACK_MODEL(Claude)로 대체 실행
        print(f"[대체] {what}: {e} → {FALLBACK_MODEL}", flush=True)
        return ask_claude(client, FALLBACK_MODEL, system, user, output_format, what)


def format_chunks(chunks: list[dict]) -> str:
    """조각 정보를 프롬프트에 넣기 위한 형식으로 정리"""
    return "\n\n".join(f"출처: {ch['id']}\n{ch['text']}" for ch in chunks)


def load_examples(path: Path = EXAMPLES) -> list[dict]:
    """review_examples.md에서 판정이 '승인'인 문제만 반환한다."""
    from chagok.grade import load_labeled 

    # label이 "승인"인 것만 필터링해 반환
    return [x for x in load_labeled(path) if x["label"] == "승인"]


def generate(
    concept: str,  # 출제할 핵심 개념
    chunks: list[dict],  # 근거로 삼을 노트 조각 묶음
    examples: list[dict],  # 참고용 승인된 문제 예시
    client: anthropic.Anthropic,  # LLM 호출용 클라이언트
    feedback: str = "",  # 재생성 시 반영할 검사 탈락 이유 (graph의 feedback)
    page: str = "",  # 위키 개념 페이지 (비면 "검색만")
    avoid: list[str] | tuple = (),  # 같은 조각으로 이미 낸 질문 (graph.related_questions)
    concepts: list[str] | tuple = (),  # 조각 묶음에 붙은 다른 개념 = 차이 형식의 비교 개념 후보
) -> Question:
    """개념과 근거 조각을 바탕으로 LLM에 요청해 Question 객체 하나를 생성한다."""
    user = ""
    if page:  # 위키 페이지가 있으면 참고 자료로 user 프롬프트에 추가
        user += (
            tag("concept_page", page) + "\n"
            "개념 페이지는 참고만 한다. 답안은 노트 조각으로 쓴다.\n\n"
        )

    system = SYSTEM  # 기본 시스템 프롬프트
    if examples:  # 승인된 예시가 있으면 few-shot용 문자열로 변환
        shown = "\n".join(
            f'<example index="{i}">\n개념: {e["concept"]}\n질문: {e["question"]}\n모범 답안: {e["answer"]}\n'
            f'채점 포인트: {" / ".join(e["points"])}\n</example>'
            for i, e in enumerate(examples, 1)  # 1번부터 번호를 매겨 순회
        )
        system = [
            {
                "type": "text",
                "text": f"{SYSTEM}\n\n{tag('examples', shown)}",  # 원본 시스템 프롬프트 + 예시(few-shot). 예시 순서가 바뀌면 캐시가 깨짐
                "cache_control": {"type": "ephemeral"},  # 임시(ephemeral) 프롬프트 캐싱 활성화
            }
        ]
        # 예시 중 현재 출제할 개념과 같은 항목의 번호(1부터)를 문자열 리스트로 수집
        same = [str(i) for i, e in enumerate(examples, 1) if e["concept"] == concept]
        if same:  # 같은 개념의 예시가 있으면 답안을 그대로 베끼지 않도록 user 프롬프트에 주의사항 추가
            user += f"예시 {', '.join(same)}번은 같은 개념이다. 그 답안을 베끼지 않는다.\n\n"

    # 비교 개념 후보를 글머리 기호(-) 목록으로 추가 (없으면 "없음")
    user += tag("concepts", "\n".join(f"- {n}" for n in concepts) or "없음") + "\n\n"
    # 출처 id가 붙은 노트 조각들을 태그로 감싸 추가하고, 최종 출제 지시문 붙이기
    user += (
        tag("note_chunks", format_chunks(chunks))
        + f'\n\n노트 조각으로 "{concept}" 문제를 하나 만든다.'
    )

    if feedback:  # 재생성 시 이전 검사 탈락 이유가 있으면 user 프롬프트에 추가
        user += "\n\n" + tag("feedback", feedback) + "\n위 이유를 고쳐서 다시 만든다."
    if avoid:  # 같은 조각으로 이미 낸 질문이 있으면 글머리 기호(-) 목록으로 추가해 다른 형식을 고르게 함
        user += (
            "\n\n"
            + tag("previous_questions", "\n".join(f"- {q}" for q in avoid))
            + "\n위 질문과 다른 형식을 고른다."
        )
    # 조립한 system/user 프롬프트로 LLM을 호출해 Question 객체 생성
    q = ask_model(client, system, user, Question, f"{concept}: 생성")
    # LLM이 고른 질문 형식(form), 개념(concept), 비교 대상(other)으로 최종 질문 문장 조립
    q.question = make_question(q.form, concept, q.other)
    return q


if __name__ == "__main__":
    # API 없이: 승인 예시를 지시문에 전부 넣고, 같은 개념 예시 번호를 글 속 번호와 맞게 (실행: uv run python -m chagok.generate)
    from types import SimpleNamespace

    sent = {}
    fake = SimpleNamespace(
        messages=SimpleNamespace(
            parse=lambda **kw: sent.update(kw)
            or SimpleNamespace(
                stop_reason="end_turn",
                parsed_output=Question(form="차이", other="B", answer="A", points=["p"]),
            )
        )
    )
    examples = [  # 평가셋 파일과 따로 (판정을 다시 달아도 안 깨지게)
        {"concept": c, "question": "Q", "answer": "A", "points": ["p"]} for c in ("XOR 게이트", "퍼셉트론", "시그모이드 함수")
    ]
    generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    text, user = sent["system"][0]["text"], sent["messages"][0]["content"]
    assert text.count("<example index=") == len(examples) and "['" not in text
    same = [i for i, e in enumerate(examples, 1) if e["concept"] == "퍼셉트론"]
    assert (
        same
        and all(f'<example index="{i}">\n개념: 퍼셉트론\n' in text for i in same)
        and f"예시 {same[0]}" in user
    )
    assert "<concepts>\n없음\n</concepts>" in user
    q = generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake, concepts=["XOR 게이트"])
    assert "<concepts>\n- XOR 게이트\n</concepts>" in sent["messages"][0]["content"]
    assert q.question == "퍼셉트론과 B의 차이점을 설명해줘" and "question" not in Question.model_json_schema()["properties"]
    assert make_question("이유", "LSTM") == "LSTM은 왜 필요한지 설명해줘"
    assert make_question("원인", "기울기 소실") == "기울기 소실은 왜 생기는지 설명해줘"
    assert make_question("동작", "순환 신경망(RNN)") == "순환 신경망(RNN)이 어떻게 동작하는지 설명해줘"
    assert make_question("차이", "GRU", "ResNet") == "GRU와 ResNet의 차이점을 설명해줘"
    assert make_question("설명", "LoRA") == "LoRA에 대해 설명해줘"
    assert make_question("동작", "Prompt Tuning") == "Prompt Tuning이 어떻게 동작하는지 설명해줘"
    print(f"승인 예시 {len(examples)}개")

    # 자체 모델 경로 (가짜 httpx): Ollama 자체 API로, 생각 끄고, 스키마 강제, system은 글자로 펴서, 토큰 기록 (#66·#74)
    MODEL = "fake-ollama"
    ollama_sent = {}
    reply = Question(form="차이", other="B", answer="A", points=["p"]).model_dump_json()
    body = {"message": {"content": reply}, "done_reason": "stop", "prompt_eval_count": 90, "eval_count": 15}
    httpx.post = lambda url, json, timeout: ollama_sent.update(url=url, **json) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: body
    )
    fake.calls = []
    q = generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    assert ollama_sent["url"] == OLLAMA_URL + "/api/chat" and ollama_sent["think"] is False
    assert ollama_sent["format"] == Question.model_json_schema() and q.answer == "A"
    assert ollama_sent["messages"][0]["content"].count("<example index=") == len(examples)
    assert fake.calls == [("fake-ollama", 90, 15, 0, 0)]

    # 대체 경로: 자체 모델이 터지면 Claude로, Claude엔 캐시 블록 그대로
    def down(*a, **kw):
        raise ConnectionError("Ollama 꺼짐")

    httpx.post = down
    sent.clear()
    generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    assert sent["model"] == FALLBACK_MODEL and sent["system"][0]["cache_control"] == {
        "type": "ephemeral"
    }
    print("OK")
