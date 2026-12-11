"""문제 생성: 이름표 개념과 조각 묶음으로 복습 문제 하나(질문·모범 답안·채점 포인트)를 만든다.

흐름
    개념 + 조각 묶음 (+ 위키 페이지, 탈락 이유, 같은 조각의 지난 질문) → generate → Question

규칙 (기획서 처음 값)
    - 생성 모델: Claude Haiku 5.5. 문제의 근거는 항상 노트 원문(조각)
    - 컨텍스트는 적게: 조각 묶음 + 내가 승인한 문제 예시 (eval/review_examples.md)
    - 채점 포인트 칸은 반드시 채운다 (검사하지 않음 → 출력 형식으로 강제)

여기에 같이 둔 공통: ask_claude (Claude 부르기), ask_model (생성 모델 고르기: Claude / 자체 모델, #66), format_chunks (조각 → 지시문 글). 위키·판단·검사·채점도 쓴다
"""

import os
from pathlib import Path

import anthropic
import openai
from pydantic import BaseModel

from chagok.store import ROOT

MODEL = "claude-haiku-5-5"  # 생성 모델. "claude-"로 시작하면 Claude, 아니면 자체 모델(vLLM에 띄운 모델 이름) (#66)
FALLBACK_MODEL = "claude-haiku-5-5"  # 자체 모델이 실패하면 쓰는 대체 경로
MAX_TOKENS = 16000
VLLM_MAX_TOKENS = 2000  # 자체 모델 출력 한도. 서버 --max-model-len 8192 = 입력 + 출력이라 작게, 문제 하나는 수백 토큰 (#68)
EXAMPLES = ROOT / "eval" / "review_examples.md"
USE_EXAMPLES = True  # 승인 문제 예시를 보여 줄지 (#54: 예시를 보고 질문 모양·범위를 맞추게, 기획서 원칙 4)

# 공통: 받는 사람 문장과 반려 기준. 생성·검사·채점(·평가셋 안내문)이 같은 글을 쓴다 (이름 = grade.REASONS)
READER = "문제를 받는 사람은 출근길에 메일로 문제를 받고, 노트 없이 머릿속으로 1분 안에 답한다."
CRITERIA = {
    "분명함": '분명함 (질문): 한 번 읽고 무엇을 답할지 바로 떠올라야 한다. 돌려 말함, 겹친 조건("~와 비교하여"·"~를 중심으로"), 다른 것과 헷갈리는 이름, 노트를 봐야 아는 표현("모델 2", "위 그림", "뒤의")이 있으면 반려한다.',
    "개념": "개념 (질문): 개념의 기본(무엇이고, 어떻게 동작하고, 왜 필요하고, 다른 것과 어떻게 다른지) 중 핵심 포인트에 있는 것을 물어야 한다. 다른 개념을 묻거나 답을 먼저 말하면 반려한다.",
    "난이도": "난이도 (질문·답안): 말로 1분 안에 답할 수 있어야 한다. 세부 사실·숫자, 어려운 세부 동작, 설명에 필요 없는 다른 개념 엮기, 수식·기호(θ 같은 그리스 문자 포함)가 있으면 반려한다.",
    "중복": "중복 (질문): 같은 조각으로 만든 지난 질문과 같은 내용이면 개념 이름이 달라도 반려한다.",
    "근거": "근거 (답안): 모든 문장이 노트에 있어야 한다. 다른 말로 바꾸거나 합친 것은 괜찮지만, 노트에 없거나 노트와 다른 사실·결론, 노트보다 강한 단정(항상, 반드시)이 있으면 반려한다.",
    "맞춤": "맞춤 (답안): 묻는 것의 핵심이 먼저, 빠짐없이 나와야 한다. 아니면 반려한다.",
}


def criteria(*names: str) -> str:
    """공통 기준 중 고른 것만 "- 기준" 줄로."""
    return "\n".join(f"- {CRITERIA[n]}" for n in names or CRITERIA)


def tag(name: str, body: str) -> str:
    """지시문·자료를 XML 태그로 나눈다 (Anthropic 권장)."""
    return f"<{name}>\n{body}\n</{name}>"


SYSTEM = f"""<role>
너는 학습 노트로 복습 문제를 만드는 출제자다. 노트 조각만 근거로, 주어진 개념에 대한 서술형 문제 하나를 만든다.
</role>

<context>
{READER}
</context>

<criteria>
아래 기준으로 반려되지 않을 문제를 만든다.
{criteria()}
</criteria>

<output>
1. 질문: 한 문장으로 짧고 쉽게, 한 가지만 묻는다.
2. 모범 답안: 2~4문장으로 수식·기호 없이 말로 쓰고, 묻는 것의 핵심을 첫 문장에 쓴다.
3. 채점 포인트: 모범 답안에서 꼭 들어가야 할 핵심을 2~3개로 짧게 나눈다.
</output>

<notes>
<examples>의 문제는 질문 모양과 범위만 참고하고, 내용과 문장은 이번 노트 조각으로 새로 쓴다.
</notes>"""


class Question(BaseModel):
    """만든 문제 하나. 세 칸 모두 반드시 채워짐 (출력 형식으로 강제)."""

    question: str  # 질문
    answer: str  # 모범 답안
    points: list[str]  # 채점 포인트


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
) -> Question:
    """개념 + 조각 → Claude → Question.

    - system = 지시문 + 승인 예시 전부(늘 같은 순서) → 캐시 (#58). 같은 개념 예시는 user에서 "가져오지 마라"로
    - user = (위키 페이지) + (같은 개념 예시 번호) + 조각 + (탈락 이유) + (같은 조각으로 이미 낸 질문)
    - page: 위키 개념 페이지 (비면 "검색만"), feedback: 근거 루프 탈락 이유, avoid: graph.related_questions
    """
    user = ""
    if page:
        user += (
            tag("concept_page", page) + "\n"
            "개념 페이지는 전체 그림을 보는 용도다. 핵심 포인트 중 아래 노트 조각에 있는 것만 이 문제에서 꼭 물어야 할 것으로 참고한다. "
            "모범 답안의 근거는 아래 노트 조각에서만 가져온다.\n\n"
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
                f"예시 {', '.join(same)}번은 지금 만드는 개념과 같은 개념이다. "
                "그 예시의 질문·내용은 가져오지 말고, 아래 노트 조각으로 새로 만든다.\n\n"
            )
    user += (
        tag("note_chunks", format_chunks(chunks))
        + f'\n\n위 노트 조각만 근거로 "{concept}" 문제를 하나 만들어라.'
    )
    if feedback:
        user += "\n\n" + tag("feedback", feedback) + "\n위 이유를 고쳐서 다시 만들어라."
    if avoid:
        user += (
            "\n\n"
            + tag("previous_questions", "\n".join(f"- {q}" for q in avoid))
            + "\n위 질문들과 같은 내용을 묻지 말고, 이 개념만의 다른 점을 묻는 문제를 만들어라."
        )
    return ask_model(client, system, user, Question, f"{concept}: 생성")


if __name__ == "__main__":
    # API 없이: 승인 예시를 지시문에 전부 넣고, 같은 개념 예시 번호를 글 속 번호와 맞게 (실행: uv run python -m chagok.generate)
    from types import SimpleNamespace

    sent = {}
    fake = SimpleNamespace(
        messages=SimpleNamespace(
            parse=lambda **kw: sent.update(kw)
            or SimpleNamespace(
                stop_reason="end_turn",
                parsed_output=Question(question="Q", answer="A", points=["p"]),
            )
        )
    )
    examples = load_examples()
    generate("퍼셉트론", [{"id": "a", "text": "t"}], examples, fake)
    text, user = sent["system"][0]["text"], sent["messages"][0]["content"]
    assert text.count("<example index=") == len(examples) and "['" not in text
    same = [i for i, e in enumerate(examples, 1) if e["concept"] == "퍼셉트론"]
    assert (
        same
        and all(f'<example index="{i}">\n개념: 퍼셉트론\n' in text for i in same)
        and f"예시 {same[0]}" in user
    )
    print(f"승인 예시 {len(examples)}개")

    # 자체 모델 경로 (서버 없이, 가짜 openai): system이 글자로 펴지는지, 토큰이 기록되는지 (#66)
    MODEL = "fake-vllm"
    vllm_sent = {}
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    message = SimpleNamespace(parsed=Question(question="Q", answer="A", points=["p"]))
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
