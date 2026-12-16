"""문제 생성: 이름표 개념과 조각 묶음으로 복습 문제 하나(형식·모범 답안·채점 포인트)를 만든다. 질문 문장은 형식 템플릿으로.

흐름
    개념 + 조각 묶음 (+ 비교 개념 후보, 위키 페이지, 탈락 이유, 같은 조각의 지난 질문) → generate → Question

규칙 (기획서 처음 값)
    - 생성 모델: Claude Haiku 5.5. 문제의 근거는 항상 노트 원문(조각)
    - 컨텍스트는 적게: 조각 묶음 + 내가 승인한 문제 예시 (eval/review_examples.md)
    - 채점 포인트 칸은 반드시 채운다 (검사하지 않음 → 출력 형식으로 강제)

여기에 같이 둔 공통: ask_claude (Claude 부르기), ask_model (생성 모델 고르기: Claude / 자체 모델, #66), format_chunks (조각 → 지시문 글). 위키·판단·검사·채점도 쓴다
"""

import os
import re
from pathlib import Path

import anthropic
import httpx
import openai
from typing import Literal

from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema

from chagok.store import ROOT

MODEL = "gemma-4-e4b-q4"  # 생성 모델. "claude-"로 시작하면 Claude, 아니면 자체 모델(Ollama·vLLM에 띄운 모델 이름) (#66). 운영은 맥북 Ollama Q4 (#78)
FALLBACK_MODEL = "claude-haiku-5-5"  # 자체 모델이 실패하면 쓰는 대체 경로
MAX_TOKENS = 16000
VLLM_MAX_TOKENS = 2000  # 자체 모델 출력 한도. 서버 --max-model-len 8192 = 입력 + 출력이라 작게, 문제 하나는 수백 토큰 (#68)
EXAMPLES = ROOT / "eval" / "review_examples.md"
USE_EXAMPLES = True  # 승인 문제 예시를 보여 줄지 (기획서 원칙 4)

# 공통: 받는 사람 문장과 반려 기준. 생성·검사·채점이 같은 글을 쓴다 (이름 = grade.REASONS)
READER = "받는 사람은 출근길에 메일로 문제를 받고, 노트 없이 1분 안에 말로 답한다."

# 질문 형식 5개 (#72, 원인은 #76): 이름 → (질문 템플릿, 노트에 있어야 할 것). AI는 형식만 고르고 질문 문장은 템플릿으로
FORMS = {
    "설명": ("{a}에 대해 설명해줘", "무엇인지 (한 줄 정의)"),
    "이유": ("{a}는 왜 필요한지 설명해줘", "왜 필요한지 (기법)"),
    "원인": ("{a}는 왜 생기는지 설명해줘", "왜 생기는지 (현상)"),
    "동작": ("{a}가 어떻게 동작하는지 설명해줘", "돌아가는 순서 (단계가 2개 이상)"),
    "차이": ("{a}와 {b}의 차이점을 설명해줘", "두 개념을 직접 나란히 비교한 내용"),
}
CRITERIA = {
    "형식": "형식: 고른 형식에 답할 내용이 노트에 있어야 한다. "
    "과대적합처럼 현상인 개념은 설명이나 원인만 고른다. "
    "차이는 두 개념이 같은 층위여야 하고, 한쪽이 다른 쪽의 종류나 부품이면 안 된다.",
    "근거": "근거: 답안은 노트에 있는 내용만 쓴다.",
    "맞춤": "맞춤: 첫 문장에서 바로 답한다. 첫 문장의 주어는 질문한 개념이고, 이유·원인 형식이면 첫 문장이 이유·원인이다.",
    "중복": "중복: 지난 질문과 같은 걸 묻지 않는다.",
}


def criteria(*names: str) -> str:
    """공통 기준 중 고른 것만 "- 기준" 줄로."""
    return "\n".join(f"- {CRITERIA[n]}" for n in names or CRITERIA)


def tag(name: str, body: str) -> str:
    """지시문·자료를 XML 태그로 나눈다 (Anthropic 권장)."""
    return f"<{name}>\n{body}\n</{name}>"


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
    """만든 문제 하나. AI 칸은 모두 반드시 채워짐 (출력 형식으로 강제)."""

    form: Literal["설명", "이유", "원인", "동작", "차이"]  # 질문 형식 (FORMS)
    other: str  # 비교 개념: 차이일 때만, 아니면 ""
    answer: str  # 모범 답안
    points: list[str]  # 채점 포인트
    question: SkipJsonSchema[str] = ""  # 코드가 채움 (AI 출력 칸 아님): 형식 템플릿에 개념을 넣은 질문


def has_final(word: str) -> bool:
    """개념 이름 끝소리에 받침이 있나 (조사 은/는·이/가·과/와 고르기). 괄호는 빼고 봄: "순환 신경망(RNN)" → "망"
    ponytail: 영어는 끝 글자로 어림 (L·M·N·R 엘·엠·엔·알, l·m·n·c, -net·-ng, 숫자 0·1·3·6·7·8). 틀린 이름이 나오면 여기에 더한다
    """
    w = word.split("(")[0].strip() or word
    c = w[-1]
    if "가" <= c <= "힣":
        return (ord(c) - 0xAC00) % 28 != 0
    return w.lower().endswith(("net", "ng")) or c in "LMNRlmnc013678"


def make_question(form: str, concept: str, other: str = "") -> str:
    """형식 + 개념 → 질문 문장. 조사는 받침 따라: ("차이", "RNN", "GRU") → "RNN과 GRU의 차이점을 설명해줘" """
    names = {"a": concept, "b": other}
    pairs = {"는": "은", "가": "이", "와": "과"}  # 받침 없을 때 → 있을 때
    return re.sub(
        r"\{(a|b)\}(는|가|와)?",
        lambda m: names[m[1]] + ((pairs[m[2]] if has_final(names[m[1]]) else m[2]) if m[2] else ""),
        FORMS[form][0],
    )


def ask_claude(
    client: anthropic.Anthropic, model: str, system, user: str, output_format, what: str
):
    """Claude에 한 번 묻고 출력 형식대로 받는다. 거절·길이 초과면 멈춘다."""
    response = client.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=output_format,
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"{what} 실패 ({response.stop_reason})")
    return response.parsed_output


def ask_model(client, system, user: str, output_format, what: str):
    """생성 전용: MODEL을 보고 Claude / 자체 모델(vLLM) 중 하나에 묻는다. 검사·채점은 ask_claude 그대로 (#66).

    - Claude: ask_claude 그대로 (보내는 지시문·설정이 감싸기 전과 같음)
    - 자체 모델: vLLM의 OpenAI 호환 API (주소는 .env의 VLLM_BASE_URL), 출력 형식은 vLLM이 스키마로 강제.
      system 블록의 cache_control은 Anthropic 전용이라 글자만 보냄 (vLLM은 서버가 알아서 캐시).
      토큰은 client.calls(ops.Meter)에 (모델, 입력, 출력, 0, 0)으로 기록
    - 주소가 Ollama(:11434)면 Ollama 자체 API(/api/chat, think false). /v1로는 생각을 못 꿔 답이 비었음 (#74)
    - 자체 모델이 실패하면(서버 꺼짐·형식 깨짐 등) Claude로 다시. 실험에선 "[대체]" 줄로 몇 번인지 본다
    """
    if MODEL.startswith("claude-"):
        return ask_claude(client, MODEL, system, user, output_format, what)
    try:
        text = (
            system
            if isinstance(system, str)
            else "".join(block["text"] for block in system)
        )
        base_url = os.environ["VLLM_BASE_URL"]
        if ":11434" in base_url:  # Ollama 기본 포트: /v1로는 생각 모드를 못 꿔 답이 비어서 자체 API로 (#74)
            response = httpx.post(
                base_url.removesuffix("/v1") + "/api/chat",
                json={
                    "model": MODEL,
                    "stream": False,
                    "think": False,
                    "format": output_format.model_json_schema(),
                    "options": {"num_predict": VLLM_MAX_TOKENS},
                    "messages": [
                        {"role": "system", "content": text},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=600,
            )
            response.raise_for_status()
            body = response.json()
            if body.get("done_reason") == "length":
                raise RuntimeError(f"{what} 실패 (length)")
            client.calls.append(
                (MODEL, body["prompt_eval_count"], body["eval_count"], 0, 0)
            )
            return output_format.model_validate_json(body["message"]["content"])
        vllm = openai.OpenAI(
            base_url=os.environ["VLLM_BASE_URL"], api_key=os.environ["VLLM_API_KEY"]
        )  # vLLM은 키 검사 안 함
        completion = vllm.chat.completions.parse(
            model=MODEL,
            max_tokens=VLLM_MAX_TOKENS,
            messages=[
                {"role": "system", "content": text},
                {"role": "user", "content": user},
            ],
            response_format=output_format,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # Qwen 생각 모드 끄기, 다른 모델은 무시 (#68)
        )
        choice = completion.choices[0]
        if choice.finish_reason == "length" or choice.message.parsed is None:
            raise RuntimeError(f"{what} 실패 ({choice.finish_reason})")
        client.calls.append(
            (
                MODEL,
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
                0,
                0,
            )
        )
        return choice.message.parsed
    except Exception as e:
        print(f"[대체] {what}: {e} → {FALLBACK_MODEL}", flush=True)
        return ask_claude(client, FALLBACK_MODEL, system, user, output_format, what)


def format_chunks(chunks: list[dict]) -> str:
    """조각들 → 지시문에 넣을 글. 조각마다 "출처: id" 줄 + 본문."""
    return "\n\n".join(f"출처: {chunk['id']}\n{chunk['text']}" for chunk in chunks)


def load_examples(path: Path = EXAMPLES) -> list[dict]:
    """review_examples.md에서 판정이 "승인"인 문제만 (grade.load_labeled와 같은 파일 읽기)."""
    from chagok.grade import load_labeled  # grade가 generate를 불러서 함수 안에서

    return [x for x in load_labeled(path) if x["label"] == "승인"]


def generate(
    concept: str,
    chunks: list[dict],
    examples: list[dict],
    client: anthropic.Anthropic,
    feedback: str = "",
    page: str = "",
    avoid: list[str] | tuple = (),
    concepts: list[str] | tuple = (),
) -> Question:
    """개념 + 조각 → 생성 모델 → Question (질문 문장은 형식 템플릿으로 채움).

    - system = 지시문 + 승인 예시 전부(늘 같은 순서) → 캐시 (#58). 같은 개념 예시는 user에서 "베끼지 마라"로
    - user = (위키 페이지) + (같은 개념 예시 번호) + 비교 개념 후보 + 조각 + (탈락 이유) + (같은 조각으로 이미 낸 질문)
    - page: 위키 개념 페이지 (비면 "검색만"), feedback: 근거 루프 탈락 이유, avoid: graph.related_questions
    - concepts: 차이 형식의 비교 개념 후보 = 조각 묶음에 붙은 다른 개념 (graph.bundle_concepts). 없으면 "없음"
    """
    user = ""
    if page:
        user += (
            tag("concept_page", page) + "\n"
            "개념 페이지는 참고만 한다. 답안은 노트 조각으로 쓴다.\n\n"
        )
    system = SYSTEM
    if USE_EXAMPLES and examples:
        shown = "\n".join(
            f'<example index="{i}">\n개념: {e["concept"]}\n질문: {e["question"]}\n모범 답안: {e["answer"]}\n'
            f'채점 포인트: {" / ".join(e["points"])}\n</example>'
            for i, e in enumerate(examples, 1)
        )
        system = [
            {
                "type": "text",
                "text": f"{SYSTEM}\n\n{tag('examples', shown)}",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        same = [str(i) for i, e in enumerate(examples, 1) if e["concept"] == concept]
        if same:
            user += (
                f"예시 {', '.join(same)}번은 같은 개념이다. 그 답안을 베끼지 않는다.\n\n"
            )
    user += tag("concepts", "\n".join(f"- {n}" for n in concepts) or "없음") + "\n\n"
    user += (
        tag("note_chunks", format_chunks(chunks))
        + f'\n\n노트 조각으로 "{concept}" 문제를 하나 만든다.'
    )
    if feedback:
        user += "\n\n" + tag("feedback", feedback) + "\n위 이유를 고쳐서 다시 만든다."
    if avoid:
        user += (
            "\n\n"
            + tag("previous_questions", "\n".join(f"- {q}" for q in avoid))
            + "\n위 질문과 다른 형식을 고른다."
        )
    q = ask_model(client, system, user, Question, f"{concept}: 생성")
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

    # 자체 모델 경로 (서버 없이, 가짜 openai): system이 글자로 펴지는지, 토큰이 기록되는지 (#66)
    MODEL = "fake-vllm"
    vllm_sent = {}
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    message = SimpleNamespace(parsed=Question(form="차이", other="B", answer="A", points=["p"]))
    completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=message)], usage=usage
    )
    openai.OpenAI = lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=lambda **kw: vllm_sent.update(kw) or completion
            )
        )
    )
    os.environ.setdefault("VLLM_BASE_URL", "http://fake")
    os.environ.setdefault("VLLM_API_KEY", "fake-key")
    fake.calls = []
    generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    system_text = vllm_sent["messages"][0]["content"]
    assert isinstance(system_text, str) and system_text.count("<example index=") == len(
        examples
    )
    assert vllm_sent["model"] == "fake-vllm" and fake.calls == [
        ("fake-vllm", 100, 20, 0, 0)
    ]
    assert vllm_sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}  # 생각 끄기 (#68)

    # Ollama 경로 (가짜 httpx): 자체 API로, 생각 끄고, 스키마 강제, 토큰 기록 (#74)
    ollama_sent = {}
    reply = Question(form="차이", other="B", answer="A", points=["p"]).model_dump_json()
    body = {"message": {"content": reply}, "done_reason": "stop", "prompt_eval_count": 90, "eval_count": 15}
    httpx.post = lambda url, json, timeout: ollama_sent.update(url=url, **json) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: body
    )
    os.environ["VLLM_BASE_URL"], vllm_url = "http://localhost:11434/v1", os.environ["VLLM_BASE_URL"]
    fake.calls = []
    q = generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    assert ollama_sent["url"] == "http://localhost:11434/api/chat" and ollama_sent["think"] is False
    assert ollama_sent["format"] == Question.model_json_schema() and q.answer == "A"
    assert fake.calls == [("fake-vllm", 90, 15, 0, 0)]
    os.environ["VLLM_BASE_URL"] = vllm_url

    # 대체 경로: 자체 모델이 터지면 Claude로, Claude엔 캐시 블록 그대로
    def down(**kw):
        raise ConnectionError("서버 꺼짐")

    openai.OpenAI = down
    sent.clear()
    generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    assert sent["model"] == FALLBACK_MODEL and sent["system"][0]["cache_control"] == {
        "type": "ephemeral"
    }
    print("OK")
