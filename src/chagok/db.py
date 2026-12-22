"""DB: Neon(Postgres) 접속과 표 만들기. 문제(questions)·운영 기록(runs)·LangGraph 멈춘 흐름이 모두 여기에 저장된다.
test=True면 시험용 브랜치를 써서 진짜 DB를 건드리지 않고, 앱 연결과 LangGraph 연결은 commit이 섞이지 않게 따로 연다.
"""

import os  # .env 값 읽기

import psycopg  # Postgres 접속
from langgraph.checkpoint.postgres import PostgresSaver  # 멈춘 흐름 저장소
from psycopg.rows import dict_row  # PostgresSaver는 줄을 dict로 받아야 함


def url(test: bool = False) -> str:
    """접속 주소이며 test면 TEST_DATABASE_URL 활용."""
    return os.environ["TEST_DATABASE_URL" if test else "DATABASE_URL"]


def connect(test: bool = False) -> psycopg.Connection:
    """questions·runs용 DB 연결을 반환한다 (test=True면 테스트 DB).
    autocommit=True(즉시 저장), prepare_threshold=None(풀러 충돌 방지)
    값 자리는 %s, 새 번호는 RETURNING id
    """
    return psycopg.connect(url(test), autocommit=True, prepare_threshold=None)


def setup(conn: psycopg.Connection) -> None:
    """questions(문제)·runs(실행 기록) 테이블이 없으면 생성하고, 누락된 캐시 컬럼을 추가한다."""

    # 생성된 문제와 출처, 검수 상태, 시간 기록을 저장하는 questions 테이블 (없을 때만 생성)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            thread TEXT, concept TEXT, question TEXT, answer TEXT, points TEXT,
            status TEXT, reason TEXT, created TEXT, reviewed TEXT, sent TEXT, sources TEXT
        )
    """)

    # 실행별 시도 횟수·토큰·비용·소요 시간을 기록하는 runs 테이블 (없을 때만 생성)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            thread TEXT, concept TEXT, result TEXT,
            search_tries INTEGER, generate_tries INTEGER,
            calls INTEGER, input_tokens INTEGER, output_tokens INTEGER,
            cost DOUBLE PRECISION, seconds DOUBLE PRECISION, created TEXT
        )
    """)
    # 기존 테이블에는 누락된 캐시 토큰·비용 컬럼을 별도로 추가 (CREATE TABLE은 기존 표를 수정하지 않음)
    conn.execute(
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS cache_write_tokens INTEGER, "
        "ADD COLUMN IF NOT EXISTS cache_read_tokens INTEGER, "
        "ADD COLUMN IF NOT EXISTS cost_no_cache DOUBLE PRECISION"
    )


def checkpointer(test: bool = False) -> PostgresSaver:
    """LangGraph 상태 저장용 PostgresSaver를 반환한다 (전용 연결을 열고 필요한 테이블을 자동 생성)."""
    conn = psycopg.connect(
        url(test),
        autocommit=True,  # SQL 실행마다 즉시 저장
        prepare_threshold=None,  # 트랜잭션 풀러(Neon 등) 충돌 방지
        row_factory=dict_row,  # PostgresSaver는 컬럼 이름으로 값을 조회
    )
    saver = PostgresSaver(conn)
    saver.setup()
    return saver


def reset() -> None:
    """테스트 DB의 questions·runs·LangGraph 표를 비우고 id를 초기화한다 (연결을 직접 test로 열어 운영 DB는 비울 수 없다)."""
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
