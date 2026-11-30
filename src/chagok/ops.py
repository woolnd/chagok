"""운영 지표: 문제를 만들 때마다 비용(토큰)·걸린 시간·다시 만든 횟수를 기록한다.

흐름
    Meter(client)       Claude 클라이언트를 한 겹 감싼다. generate·check·judge는 그대로 두고,
                        messages.parse를 부를 때마다 (모델, 입력 토큰, 출력 토큰)을 적어 둔다
      │
    generate_batch      개념마다: meter.calls 비우기 → 시간 재기 → 그래프 실행 → record_run
      │
    runs 표             그래프 실행 하나 = 한 줄 (실패한 실행도. 비용은 들었으니까)
      ▼
    summary             묶음 요약: 문제당 비용, 문제당 걸린 시간, 다시 만든 비율, 다시 찾은 비율

규칙 (기획서 정량 평가 "운영")
    - 문제당 비용, 걸린 시간, 다시 만든 비율 — 실행 기록 — 코드로 계산
    - 실험 보고서의 "문제당 비용 | 걸린 시간" 칸에 쓴다
    - 비용은 Anthropic 가격으로 계산한 추정값 (청구서 금액과 조금 다를 수 있음)
"""

import sqlite3  # runs 표
from datetime import date  # 실행한 날

from langsmith import traceable  # Claude 호출을 LangSmith에 기록 (LANGSMITH_TRACING이 꺼져 있으면 아무 일 안 함)

# 모델별 100만 토큰당 가격 (입력, 출력) 달러. 모델을 바꾸면 여기만 더한다
# ponytail: Haiku 5.5는 입력 10만 토큰 넘는 요청이 더 비싸지만, 우리 요청은 그보다 훨씬 작아서 한 가격으로
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
}


class Meter:
    """client를 감싸 messages.parse 호출마다 토큰을 적는 기록기.

    쓰는 법:
        meter = Meter(anthropic.Anthropic())
        build_graph(find, examples, meter, conn)   # client 자리에 meter
        meter.calls  → [("claude-haiku-5-5", 3120, 410), ...]

    - self.messages = self 로 두면 meter.messages.parse(...)가 아래 parse를 부른다
    - parse는 진짜 client.messages.parse를 그대로 불러 결과를 돌려주고, response.usage만 적는다
    """

    def __init__(self, client):
        self.client = client
        self.messages = self
        self.calls = []

    @traceable(run_type="llm", name="Claude")
    def parse(self, **kwargs):
        response = self.client.messages.parse(**kwargs)
        self.calls.append(
            (kwargs["model"], response.usage.input_tokens, response.usage.output_tokens)
        )

        return response


def cost(calls: list[tuple[str, int, int]]) -> float:
    """호출 목록 → 달러. 모델마다 PRICES의 (입력, 출력) 가격 × 토큰 / 1,000,000을 더한다."""
    total = 0.0

    for model, input_tokens, output_tokens in calls:
        price_in, price_out = PRICES[model]
        total += ((price_in * input_tokens) + (price_out * output_tokens)) / 1_000_000
    return total


def open_runs(conn: sqlite3.Connection) -> None:
    """runs 표가 없으면 만든다.

    runs 표
        id INTEGER PRIMARY KEY, thread TEXT, concept TEXT,
        result TEXT (대기 / 노트 부족 / 개념 아님 / 버림),
        search_tries INTEGER, generate_tries INTEGER,
        calls INTEGER (Claude 부른 횟수), input_tokens INTEGER, output_tokens INTEGER,
        cost REAL (달러), seconds REAL, created TEXT
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY,
            thread TEXT,
            concept TEXT,
            result TEXT,
            search_tries INTEGER,
            generate_tries INTEGER,
            calls INTEGER,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cost REAL,
            seconds REAL,
            created TEXT
        )
    """)


def record_run(
    conn: sqlite3.Connection,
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
    """
    conn.execute(
        "INSERT INTO runs (thread, concept, result, search_tries, generate_tries, "
        "calls, input_tokens, output_tokens, cost, seconds, created) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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


def summary(conn: sqlite3.Connection, threads: list[str]) -> dict:
    """실행들의 요약 (보통 이번 묶음의 thread들).

    출력: {
        "runs": 실행 수, "made": 결과가 "대기"인 수 (= 만든 문제 수),
        "cost_per_question": 전체 비용 ÷ 만든 문제 수 (실패한 실행 비용까지 문제에 나눠 얹음),
        "seconds_per_question": 전체 시간 ÷ 만든 문제 수,
        "regenerate_rate": 다시 만든 적 있는 실행 ÷ 생성까지 간 실행,
        "research_rate": 다시 찾은 적 있는 실행 ÷ 전체 실행,
    }
    - 만든 문제가 0개면 문제당 값은 None
    """
    marks = ",".join("?" * len(threads))  # thread 개수만큼 "?,?,?"
    rows = conn.execute(
        f"SELECT result, search_tries, generate_tries, cost, seconds FROM runs WHERE thread IN ({marks})",
        threads,
    ).fetchall()

    n = len(rows)
    made = sum(r[0] == "대기" for r in rows)
    generated = [r for r in rows if r[0] in ("대기", "버림")]  # 생성까지 간 실행
    return {
        "runs": n,
        "made": made,
        "cost_per_question": sum(r[3] for r in rows) / made if made else None,
        "seconds_per_question": sum(r[4] for r in rows) / made if made else None,
        "regenerate_rate": (
            sum(r[2] > 0 for r in generated) / len(generated) if generated else None
        ),
        "research_rate": sum(r[1] > 0 for r in rows) / n if n else None,
    }


if __name__ == "__main__":
    # API 없이: 가짜 client로 Meter 기록, cost 계산, 메모리 DB에 runs 기록 → summary
    # 실행: uv run python -m chagok.ops
    from types import SimpleNamespace

    H = "claude-haiku-5-5"

    # 1. Meter: 진짜 client의 parse를 그대로 부르고 (모델, 입력, 출력)만 적는다
    received = {}

    def fake_parse(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=3000, output_tokens=400),
            parsed_output="결과",
        )

    meter = Meter(SimpleNamespace(messages=SimpleNamespace(parse=fake_parse)))
    response = meter.messages.parse(model=H, system="s", max_tokens=10)
    assert meter.messages is meter and response.parsed_output == "결과"
    assert meter.calls == [(H, 3000, 400)] and set(received) == {
        "model",
        "system",
        "max_tokens",
    }

    # 2. cost: 100만 토큰당 가격
    assert cost([(H, 3000, 400)]) == 0.0005 and cost([]) == 0.0

    # 3. runs 기록 → summary (실패한 실행 비용·시간도 만든 문제에 얹음)
    conn = sqlite3.connect(":memory:")
    open_runs(conn)
    open_runs(conn)  # 두 번 불러도 괜찮은지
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
    print(r)
    print("OK")
