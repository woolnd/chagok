"""DB: Neon(Postgres) 접속과 표 만들기. 문제 표·운영 지표·LangGraph 멈춘 흐름이 모두 여기에.

흐름
    .env  DATABASE_URL (진짜) / TEST_DATABASE_URL (시험용 Neon 브랜치)
      │ connect           앱 연결: 문제(questions)·운영 기록(runs)을 읽고 쓸 때. 줄은 튜플로 (r[0], r[1] …)
      │ setup             표가 없으면 만들기
      │ checkpointer      LangGraph 연결: 멈춘 흐름 저장소 (PostgresSaver). 앱 연결과 따로 연다
      ▼
    Neon

규칙
    - 주말 문제 만들기·검토(맥)와 평일 메일(GitHub Actions)이 같은 DB를 본다
    - 시험·실험은 test=True → 시험용 브랜치. 진짜 DB를 건드리지 않는다
    - reset은 시험용 브랜치에서만 (연결을 직접 test로 열어서 진짜 DB는 비울 수 없음)
    - 앱 연결과 LangGraph 연결은 따로 연다 (같이 쓰면 commit이 섞임, SQLite 때와 같은 이유)
    - prepare_threshold=None: Neon pooled 접속(pgbouncer)에서 미리 준비한 SQL이 꼬이지 않게
"""

import os  # .env 값 읽기

import psycopg  # Postgres 접속
from langgraph.checkpoint.postgres import PostgresSaver  # 멈춘 흐름 저장소
from psycopg.rows import dict_row  # PostgresSaver는 줄을 dict로 받아야 함


def url(test: bool = False) -> str:
    """접속 주소. test면 TEST_DATABASE_URL."""
    return os.environ["TEST_DATABASE_URL" if test else "DATABASE_URL"]


def connect(test: bool = False) -> psycopg.Connection:
    """앱 연결: 문제(questions)·운영 기록(runs)을 읽고 쓸 때. autocommit=True(각 SQL이 바로 저장), prepare_threshold=None.

    - 지금 코드의 conn.execute(...).fetchone()/fetchall(), conn.commit()은 그대로 쓸 수 있다
    - 바뀌는 것: 값 자리 ? → %s, 새 번호는 cur.lastrowid 대신 RETURNING id
    """
    return psycopg.connect(url(test), autocommit=True, prepare_threshold=None)


def setup(conn: psycopg.Connection) -> None:
    """표가 없으면 만든다 (graph.open_db·ops.open_runs에 있던 것을 Postgres 문법으로).

    questions: id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, thread, concept, question, answer,
               points, status, reason, created, reviewed, sent, sources (TEXT)
    runs:      id (identity), thread, concept, result (TEXT), search_tries, generate_tries, calls,
               input_tokens, output_tokens (INTEGER), cost, seconds (DOUBLE PRECISION), created (TEXT),
               cache_write_tokens, cache_read_tokens (INTEGER), cost_no_cache (DOUBLE PRECISION)
               — #58에서 추가. 그 전 줄은 NULL
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            thread TEXT, concept TEXT, question TEXT, answer TEXT, points TEXT,
            status TEXT, reason TEXT, created TEXT, reviewed TEXT, sent TEXT, sources TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            thread TEXT, concept TEXT, result TEXT,
            search_tries INTEGER, generate_tries INTEGER,
            calls INTEGER, input_tokens INTEGER, output_tokens INTEGER,
            cost DOUBLE PRECISION, seconds DOUBLE PRECISION, created TEXT
        )
    """)
    # 캐시 칸 (#58): CREATE TABLE IF NOT EXISTS는 이미 있는 표를 그대로 두니 칸은 따로 더한다
    conn.execute(
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS cache_write_tokens INTEGER, "
        "ADD COLUMN IF NOT EXISTS cache_read_tokens INTEGER, "
        "ADD COLUMN IF NOT EXISTS cost_no_cache DOUBLE PRECISION"
    )


def checkpointer(test: bool = False) -> PostgresSaver:
    """LangGraph 저장소. 연결을 따로 열고(autocommit, dict_row), 처음이면 저장소 표를 만든다(setup)."""
    conn = psycopg.connect(
        url(test), autocommit=True, prepare_threshold=None, row_factory=dict_row
    )
    saver = PostgresSaver(conn)
    saver.setup()
    return saver


def reset() -> None:
    """시험용 브랜치의 표를 비운다 (questions, runs, LangGraph 저장소 표).
    연결을 받지 않고 직접 test로 열어서, 진짜 DB는 비울 수 없다."""
    with connect(test=True) as conn:
        conn.execute(
            "TRUNCATE questions, runs, checkpoints, checkpoint_blobs, checkpoint_writes RESTART IDENTITY"
        )


if __name__ == "__main__":
    # 시험용 브랜치로: 표 만들기 → 한 줄 넣고 RETURNING id → 멈춘 흐름 저장·이어가기 → 비우기
    # 실행: uv run --env-file .env python -m chagok.db
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    conn = connect(test=True)
    setup(conn)
    setup(conn)  # 두 번 불러도 괜찮은지
    reset()

    # 1. 앱 연결: 자동 번호는 RETURNING id로, 값 자리는 %s
    qid = conn.execute(
        "INSERT INTO questions (concept, status) VALUES (%s, %s) RETURNING id", ("시험", "대기")
    ).fetchone()[0]
    assert qid == 1, qid
    assert conn.execute("SELECT concept FROM questions WHERE id = %s", (qid,)).fetchone() == ("시험",)

    # 2. LangGraph 연결: 멈춘 흐름이 저장되고, 저장소를 새로 열어도 이어간다 (껐다 켠 것처럼)
    class S(TypedDict, total=False):
        n: int
        review: str

    def make(saver):
        g = StateGraph(S)
        g.add_node("a", lambda s: {"n": 1})
        g.add_node("r", lambda s: {"review": interrupt({"n": s["n"]})})
        g.add_edge(START, "a")
        g.add_edge("a", "r")
        g.add_edge("r", END)
        return g.compile(checkpointer=saver)

    cfg = {"configurable": {"thread_id": "시험#1"}}
    out = make(checkpointer(test=True)).invoke({}, cfg)
    assert out["__interrupt__"][0].value == {"n": 1}
    out = make(checkpointer(test=True)).invoke(Command(resume="승인"), cfg)  # 새 연결로 이어가기
    assert out == {"n": 1, "review": "승인"}, out

    reset()
    assert conn.execute("SELECT count(*) FROM questions").fetchone() == (0,)
    print("OK")
