"""운영 지표: 문제를 만들 때마다 비용(토큰)·걸린 시간·다시 만든 횟수를 기록한다.

흐름
    Meter(client)       Claude 클라이언트를 한 겹 감싼다. generate·check·judge는 그대로 두고,
                        messages.parse를 부를 때마다 (모델, 입력 토큰, 출력 토큰)을 적어 둔다
      │
    generate_batch      개념마다: meter.calls 비우기 → 시간 재기 → 그래프 실행 → record_run
      │
    runs 표             그래프 실행 하나 = 한 줄 (실패한 실행도. 비용은 들었으니까)
      ▼
    summary             요약 (이번에 만든 문제들): 문제당 비용, 문제당 걸린 시간, 다시 만든 비율, 다시 찾은 비율

규칙 (기획서 정량 평가 "운영")
    - 문제당 비용, 걸린 시간, 다시 만든 비율 — 실행 기록 — 코드로 계산
    - 실험 보고서의 "문제당 비용 | 걸린 시간" 칸에 쓴다
    - 비용은 Anthropic 가격으로 계산한 추정값 (청구서 금액과 조금 다를 수 있음)

캐시 토큰 (#58 프롬프트 캐싱)
    response.usage 입력 토큰은 세 칸으로 나뉜다. 캐싱을 켜면 input_tokens만 세면 입력이 줄어든 것처럼 보임
      input_tokens                  캐시 안 된 입력 (기본 가격)
      cache_creation_input_tokens   캐시에 쓴 입력 (5분 캐시: 기본 가격 × 1.25)
      cache_read_input_tokens       캐시에서 읽은 입력 (기본 가격 × 0.1 안팎)
    → calls 한 줄 = (모델, 입력, 출력, 캐시 쓰기, 캐시 읽기)
    → 전체 입력 = 세 칸의 합, 캐시 읽은 비율 = 캐시 읽기 ÷ 전체 입력 (캐시가 맞았는지 보는 지표)
"""

from datetime import date  # 실행한 날

import psycopg  # Neon(Postgres) 연결 타입
from langsmith import (
    traceable,
)  # Claude 호출을 LangSmith에 기록 (LANGSMITH_TRACING이 꺼져 있으면 아무 일 안 함)

# 모델별 100만 토큰당 가격 (입력, 출력) 달러. 모델을 바꾸면 여기만 더한다
# ponytail: Haiku 5.5는 입력 10만 토큰 넘는 요청이 더 비싸지만, 우리 요청은 그보다 훨씬 작아서 한 가격으로
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
}
# TODO(#58): 캐시 가격 (100만 토큰당, 캐시 쓰기, 캐시 읽기) 달러. 모델마다
#   - 쓰기 = 입력 가격 × 1.25 (5분 캐시), 읽기 = 입력 가격 × 0.1 안팎
#   - Haiku 5.5 캐시 읽기 가격은 공식 가격표에서 확인해서 채우기 (Opus·Sonnet 5.5는 0.05배라 모델마다 다름)
#   - PRICES 튜플을 4칸으로 늘릴지, CACHE_PRICES를 따로 둘지 고르기
#     (experiment.py:78이 `cfg[key] in PRICES`로 모델 확인만 하니 어느 쪽이든 그대로 동작)
# CACHE_PRICES = {"claude-haiku-5-5": (쓰기, 읽기)}


class Meter:
    """client를 감싸 messages.parse 호출마다 토큰을 적는 기록기.

    쓰는 법:
        meter = Meter(anthropic.Anthropic())
        build_graph(find, examples, meter, conn)   # client 자리에 meter
        meter.calls  → [("claude-haiku-5-5", 3120, 410, 0, 2600), ...]   # (모델, 입력, 출력, 캐시 쓰기, 캐시 읽기)

    - self.messages = self 로 두면 meter.messages.parse(...)가 아래 parse를 부른다
    - parse는 진짜 client.messages.parse를 그대로 불러 결과를 돌려주고, response.usage만 적는다
    """

    def __init__(self, client):
        self.client = client
        self.messages = self
        self.calls = []

    @traceable(run_type="llm", name="Claude")
    def parse(self, **kwargs):
        # calls 한 줄 = (모델, 입력, 출력, 캐시 쓰기, 캐시 읽기). 캐시 칸이 None이면 0 (#58)
        response = self.client.messages.parse(**kwargs)
        self.calls.append(
            (
                kwargs["model"],
                response.usage.input_tokens,
                response.usage.output_tokens,
                response.usage.cache_creation_input_tokens or 0,
                response.usage.cache_read_input_tokens or 0,
            )
        )

        return response


def cost(calls: list[tuple[str, int, int]]) -> float:
    """호출 목록 → 달러. 모델마다 PRICES의 (입력, 출력) 가격 × 토큰 / 1,000,000을 더한다.

    TODO(#58): calls가 5칸이 되면
      - 반복문 풀기를 (model, input_tokens, output_tokens, cache_write, cache_read)로
      - 캐시 쓰기 × 쓰기 가격 + 캐시 읽기 × 읽기 가격을 더하기
      - 타입 힌트 list[tuple[str, int, int]] → 5칸으로 (record_run 인자도)
    """
    total = 0.0

    for model, input_tokens, output_tokens in calls:
        price_in, price_out = PRICES[model]
        total += ((price_in * input_tokens) + (price_out * output_tokens)) / 1_000_000
    return total


def record_run(
    conn: psycopg.Connection,
    thread: str,
    concept: str,
    result: str,
    out: dict,
    calls: list[tuple[str, int, int]],
    seconds: float,
) -> None:
    """그래프 실행 하나를 runs에 한 줄로 넣는다.

    - out: graph.invoke 결과 (State). search_tries·generate_tries가 없으면 0
    - calls: 이 실행 동안 meter.calls에 쌓인 것

    TODO(#58): runs에 캐시 두 칸 더 넣기 (db.setup에 칸 추가가 먼저)
      - INSERT 칸에 cache_write_tokens, cache_read_tokens 추가 → sum(c[3]), sum(c[4])
      - input_tokens 칸은 지금처럼 캐시 안 된 입력만 (뜻을 바꾸지 않음, 지난 실험과 비교되게)
    """
    conn.execute(
        "INSERT INTO runs (thread, concept, result, search_tries, generate_tries, "
        "calls, input_tokens, output_tokens, cost, seconds, created) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            thread,
            concept,
            result,
            out.get("search_tries", 0),
            out.get("generate_tries", 0),
            len(calls),
            sum(c[1] for c in calls),  # 입력 토큰 합
            sum(c[2] for c in calls),  # 출력 토큰 합
            cost(calls),
            seconds,
            date.today().isoformat(),
        ),
    )
    conn.commit()


def summary(conn: psycopg.Connection, threads: list[str]) -> dict:
    """실행들의 요약 (보통 이번에 만든 문제들의 thread).

    출력: {
        "runs": 실행 수, "made": 결과가 "대기"인 수 (= 만든 문제 수),
        "cost_per_question": 전체 비용 ÷ 만든 문제 수 (실패한 실행 비용까지 문제에 나눠 얹음),
        "seconds_per_question": 전체 시간 ÷ 만든 문제 수,
        "input_tokens_per_question": 전체 입력 토큰 ÷ 만든 문제 수,
        "regenerate_rate": 다시 만든 적 있는 실행 ÷ 생성까지 간 실행,
        "research_rate": 다시 찾은 적 있는 실행 ÷ 전체 실행,
    }
    - 만든 문제가 0개면 문제당 값은 None

    TODO(#58): 캐시 지표 더하기
      - SELECT에 cache_write_tokens, cache_read_tokens
      - "input_tokens_per_question"은 세 칸 합(캐시 안 됨 + 쓰기 + 읽기) ÷ 만든 문제 수
        → 캐싱 전 실험(입력 15,000~24,000)과 같은 뜻으로 비교됨
      - "cache_read_rate": 캐시 읽기 합 ÷ 세 칸 합 (0이면 캐시가 안 맞은 것)
      - experiment.report_line에 "캐시 읽음 0.xx"를 넣을지는 실험 단계에서
    """
    rows = conn.execute(
        "SELECT result, search_tries, generate_tries, cost, seconds, input_tokens FROM runs WHERE thread = ANY(%s)",
        (threads,),  # 리스트를 통째로 넘김
    ).fetchall()

    n = len(rows)
    made = sum(r[0] == "대기" for r in rows)
    generated = [r for r in rows if r[0] in ("대기", "버림")]  # 생성까지 간 실행
    return {
        "runs": n,
        "made": made,
        "cost_per_question": sum(r[3] for r in rows) / made if made else None,
        "seconds_per_question": sum(r[4] for r in rows) / made if made else None,
        "input_tokens_per_question": sum(r[5] for r in rows) / made if made else None,
        "regenerate_rate": (
            sum(r[2] > 0 for r in generated) / len(generated) if generated else None
        ),
        "research_rate": sum(r[1] > 0 for r in rows) / n if n else None,
    }


if __name__ == "__main__":
    # API 없이: 가짜 client로 Meter 기록, cost 계산, 시험용 브랜치에 runs 기록 → summary
    # 실행: uv run --env-file .env python -m chagok.ops
    from types import SimpleNamespace

    H = "claude-haiku-5-5"

    # 1. Meter: 진짜 client의 parse를 그대로 부르고 (모델, 입력, 출력, 캐시 쓰기, 캐시 읽기)만 적는다
    received = {}

    def fake_parse(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=3000,
                output_tokens=400,
                cache_creation_input_tokens=500,
                cache_read_input_tokens=2000,
            ),
            parsed_output="결과",
        )

    meter = Meter(SimpleNamespace(messages=SimpleNamespace(parse=fake_parse)))
    response = meter.messages.parse(model=H, system="s", max_tokens=10)
    assert meter.messages is meter and response.parsed_output == "결과"
    assert meter.calls == [(H, 3000, 400, 500, 2000)] and set(received) == {
        "model",
        "system",
        "max_tokens",
    }

    # 캐시를 안 쓴 호출: 캐시 칸이 None이면 0으로
    no_cache = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=3000, output_tokens=400, cache_creation_input_tokens=None, cache_read_input_tokens=None
        )
    )
    meter2 = Meter(SimpleNamespace(messages=SimpleNamespace(parse=lambda **kw: no_cache)))
    meter2.messages.parse(model=H)
    assert meter2.calls == [(H, 3000, 400, 0, 0)]

    # TODO(#58) 자체 시험
    #   - cost: 캐시 읽기 1,000,000개 = 읽기 가격과 같은지, 캐시 0이면 지금 값(0.0005) 그대로인지
    #   - summary: cache_read_rate, 입력 토큰이 세 칸 합인지
    #   - 아래 기존 assert·record_run의 calls도 5칸으로

    # 2. cost: 100만 토큰당 가격
    assert cost([(H, 3000, 400)]) == 0.0005 and cost([]) == 0.0

    # 3. runs 기록 → summary (실패한 실행 비용·시간도 만든 문제에 얹음). Neon 시험용 브랜치
    from chagok import db

    db.reset()
    conn = db.connect(test=True)
    db.setup(conn)
    record_run(
        conn,
        "퍼셉트론#",
        "퍼셉트론",
        "대기",
        {"generate_tries": 1},
        [(H, 3000, 400), (H, 5000, 600)],
        41.5,
    )
    record_run(
        conn,
        "GAN#",
        "GAN",
        "노트 부족",
        {"search_tries": 2},
        [(H, 1200, 200)] * 3,
        15.0,
    )
    record_run(conn, "점수#", "점수", "개념 아님", {}, [(H, 1000, 200)], 6.0)
    record_run(conn, "ReLU#", "ReLU", "대기", {}, [(H, 4000, 400)], 28.0)
    r = summary(conn, ["퍼셉트론#", "GAN#", "점수#", "ReLU#"])
    assert (r["runs"], r["made"]) == (4, 2)
    assert (
        round(r["cost_per_question"], 5) == 0.00138
        and r["seconds_per_question"] == 45.25
    )
    assert (
        r["regenerate_rate"] == 0.5 and r["research_rate"] == 0.25
    )  # 다시 만든 비율은 생성까지 간 2개 중
    assert (
        summary(conn, ["GAN#"])["cost_per_question"] is None
    )  # 만든 문제가 없으면 None
    db.reset()
    print(r)
    print("OK")
