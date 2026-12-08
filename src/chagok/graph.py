"""전체 흐름 (LangGraph): 개념 하나로 검색 → 검색 루프 → 생성 → 근거 루프 → 내 검토에서 멈춤.

흐름 (질문 하나 = thread 하나. 개념 하나에서 조각 묶음마다 질문 하나, 최대 2개, #52)
    START
      ├─ 처음 ──────────────▶ search
      └─ 같은 개념 다음 묶음 ▶ generate (후보·판단은 첫 실행 것을 그대로)
    search        처음엔 출제 조각 + 앞뒤 (near_chunks), 다시 찾을 땐 거기에 find(검색어) 조각 3개를 더함
      ▼
    judge         검색 루프 판단 (retrieve.judge) → 조각 묶음 (bundles: 한 질문으로 같이 물을 수 있는 조각들)
      ├─ 충분 ──────────────▶ generate (bundles[focus] 조각만으로)
      ├─ 부족, 시도 남음 ───▶ search (검색어 = 새 검색어)
      ├─ 부족, 시도 끝 ─────▶ END   (노트 부족)
      └─ 개념 아님 ─────────▶ END   (목차에 x)
    generate      문제 만들기 (generate.generate, 위키 페이지·탈락 이유 같이)
      ▼
    check         근거 루프 검사 (check.check)
      ├─ 통과 ──────────────▶ save
      ├─ 탈락, 시도 남음 ───▶ generate (탈락 이유 넣어서)
      └─ 탈락, 시도 끝 ─────▶ END   (버림)
    save          문제를 DB에 "대기"로 저장
      ▼
    review        여기서 멈춤 (interrupt) → 내가 승인/반려하면 이어감 → DB 갱신, 승인이면 목차 날짜
      ▼
    END

밖에서 부르는 함수 (나중에 FastAPI가 그대로 부를 수 있게 셋으로 나눔)
    generate_batch(count)   이번 주 문제 만들기: 문제 count개가 될 때까지 조각을 골라(chunk_order) 이름표를 붙여 ask로 돌림 → review에서 멈춤
    ask(concept)            개념 하나: 첫 실행이 조각 묶음을 정하고, 나머지 묶음마다 다시 돌림
    pending()               검토 대기 문제 목록 (DB)
    review(qid, ok, reason) 멈춘 그래프를 승인/반려로 이어감

규칙 (기획서 처음 값)
    - 순서가 고정된 흐름, 검사는 검색 뒤와 생성 뒤 두 곳에만
    - 검색 루프·근거 루프 모두 다시 하기 최대 2번
    - 내 검토는 흐름이 멈추고 승인을 기다리는 곳 = 승인율이 측정되는 곳
    - 주말에 한 주 치를 만들고 바로 검토, 평일엔 승인된 문제를 랜덤으로 메일 (mail.py)
    - 주말 검토는 정한 개수만. 넘치게 만든 질문은 "대기"로 남아 다음 주에
    - 멈춘 흐름과 문제 표는 Neon(Postgres) 하나에 (db.py). 주말 검토(맥)와 평일 메일(GitHub Actions)이 같은 DB를 봄
"""

import threading  # 병렬로 일을 꺼낼 때 잠금 (#60)
import time  # 실행마다 걸린 시간 (운영 지표)
from collections.abc import Callable, Iterator  # find 함수 타입, 병렬로 꺼낼 일
from concurrent.futures import ThreadPoolExecutor  # 문제 병렬 생성 (#60)
from datetime import date  # 만든 날·검토한 날
from typing import TypedDict  # State

import anthropic  # Claude API
import psycopg  # Neon(Postgres) 연결 타입
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt  # 멈추기 / 이어가기

from chagok import db  # Neon 접속·표·LangGraph 저장소
from chagok.check import MAX_RETRIES as CHECK_RETRIES
from chagok.check import check, feedback
from chagok.generate import Question, generate
from chagok.grade import REASONS
from chagok.ops import Meter, record_run, summary
from chagok.retrieve import MAX_RETRIES as RETRIEVE_RETRIES
from chagok.retrieve import judge
from chagok.search import is_hit  # 조각 id 비교 (## ↔ ###)
from chagok.wiki import SKIP, load_index, mark_asked, mark_skipped, page_path, page_sources, wiki_page

WORKERS = 4  # 동시에 만드는 문제 수 (#60). Claude 응답을 기다리는 시간이 대부분이라 스레드로 충분
REJECT_REASONS = REASONS  # 내 반려 사유 = 판정 기준 이름 (평가셋 사유 칸과 같은 말)


class State(TypedDict, total=False):
    """기획서의 State. 무거운 것(모델, 클라이언트)은 넣지 않고 build_graph에 넘긴다."""

    concept: str  # 지금 다루는 개념 (#60부터: 출제 조각의 이름표)
    target: str  # 출제 조각 id (#60). 후보 = 이 조각 + 앞뒤, 묶음은 이 조각을 반드시 포함
    query: str  # 검색어
    chunks: list[dict]  # 찾아온 노트 조각
    page: str  # 위키 개념 페이지 (WIKI_ON이 False면 "")
    question: dict  # 문제 초안 (Question.model_dump(): question, answer, points)
    verdict: dict  # 채점 결과 (Verdict.model_dump())
    feedback: str  # 근거 탈락 이유 → 다시 생성할 때
    search_tries: int  # 검색 다시 한 횟수
    generate_tries: int  # 생성 다시 한 횟수
    result: str  # 끝난 이유: 대기 / 승인 / 반려 / 노트 부족 / 개념 아님 / 버림
    bundles: list[
        list[str]
    ]  # 조각 묶음 (judge_가 채움): 묶음마다 조각 id 1~3개. 질문 하나 = 묶음 하나
    focus: int  # 이번 실행의 묶음 번호 (bundles[focus], 없으면 0). 그 조각들이 근거이자 출처 (DB에 저장, 메일에 씀)
    thread: str  # 그래프 thread_id = "개념#날짜" (같은 개념이 다른 주에 다시 나와도 섞이지 않게)
    qid: int  # DB 문제 번호 (save 뒤)
    review: dict  # 내 검토 결과 {"ok": bool, "reason": str}
    enough: bool  # 검색 루프: 문제를 만들 만큼 충분한가 (judge_가 채움)
    passed: bool  # 근거 루프: 검사를 통과했나 (check_가 채움)
    precision: float  # 문맥 정밀도: 첫 검색에서 관련 있는 조각 비율 (judge_가 처음 한 번만 채움, 실험 점수용)


def build_graph(
    find: Callable[[str], list[dict]],
    examples: list[dict],
    client: anthropic.Anthropic,
    conn: psycopg.Connection,
    test: bool = False,
    candidates: Callable[[str], list[dict]] = lambda target: [],
):
    """노드를 만들고 이어서 compile한다. 노드는 이 함수 안에서 정의해 find·client·conn을 쓴다.

    - checkpointer=db.checkpointer(test): 멈춘 흐름이 Neon에 남아 다음 실행(다른 날, 다른 컴퓨터)에서 이어감
    - candidates(출제 조각 id): 질문 후보 조각 (near_chunks: 그 조각 + 앞뒤). 비면 find(개념)으로 검색
    - conn: 앱 연결 (db.connect). test=True면 LangGraph 저장소도 시험용 브랜치
    - 노드 함수는 State를 받아 바꿀 칸만 dict로 돌려준다

    노드 (각각 짧게)
        search(s)    처음: candidates(개념) (비면 find), 다시 찾을 땐 find(s["query"])
        judge_(s)    retrieve.judge → 개념 아님이면 mark_skipped, result 정하기, 충분하면 bundles, 다시 찾을 땐 query·search_tries
        generate_(s) generate(focus_chunks(s), ..., feedback=s.get("feedback", ""), page=s["page"]).model_dump()
        check_(s)    check(focus_chunks(s)) → 탈락이면 feedback·generate_tries, 시도 끝이면 result "버림"
        save(s)      DB에 status "대기"로 넣고 {"qid": ..., "result": "대기"}. 출처 = 묶음 조각
        review_(s)   decision = interrupt({...문제...}) → DB 갱신, 승인이면 mark_asked(concept, 오늘)

    조건 간선
        START 다음: route_start(s) → "search" / "generate" (같은 개념 다음 묶음)
        judge 다음: route_judge(s)  → "generate" / "search" / END
        check 다음: route_check(s)  → "save" / "generate" / END

    주의: 이어갈 때 review 노드는 처음부터 다시 실행된다 (interrupt 앞 코드가 두 번 돈다).
         그래서 DB에 넣는 일은 review가 아니라 그 앞의 save 노드에서 한다.
    """

    def search(s: State) -> dict:
        pool = candidates(s["target"]) if s.get("target") else []
        if s.get("search_tries") or not pool:  # 다시 찾을 땐 출제 조각은 두고 검색 결과를 더함
            ids = {ch["id"] for ch in pool}
            pool = pool + [ch for ch in find(s["query"]) if ch["id"] not in ids]
        return {"chunks": pool}

    def judge_(s: State) -> dict:
        """검색 루프 판단. 끝낼 일이면 result를 채운다 (route_judge가 END로)."""
        j = judge(s["concept"], s["chunks"], client, s.get("target", ""))
        first = (
            {} if "precision" in s else {"precision": j.precision}
        )  # 다시 찾기 전 첫 검색의 정밀도만
        if not j.is_concept:
            mark_skipped(s["concept"])
            return {**first, "enough": False, "result": "개념 아님"}
        if j.enough:
            return {**first, "enough": True, "bundles": j.bundles}
        tries = s.get("search_tries", 0)
        if tries >= RETRIEVE_RETRIES:
            return {**first, "enough": False, "result": "노트 부족"}
        # 새 검색어를 비워 보내면 원래 개념으로 (retrieve와 같은 규칙)
        return {
            **first,
            "enough": False,
            "search_tries": tries + 1,
            "query": j.new_query.strip() or s["concept"],
        }

    def generate_(s: State) -> dict:
        q = generate(
            s["concept"],
            focus_chunks(s),
            examples,
            client,
            feedback=s.get("feedback", ""),
            page=s.get("page", ""),
            avoid=related_questions(conn, focus_chunks(s)),
        )
        return {"question": q.model_dump()}

    def check_(s: State) -> dict:
        """근거 루프 검사. 탈락이면 이유를 남겨 다시 생성, 시도가 끝났으면 버림."""
        v = check(Question(**s["question"]), focus_chunks(s), client)
        if v.passed:
            return {"verdict": v.model_dump(), "passed": True}
        tries = s.get("generate_tries", 0)
        if tries >= CHECK_RETRIES:
            return {"verdict": v.model_dump(), "passed": False, "result": "버림"}
        return {
            "verdict": v.model_dump(),
            "passed": False,
            "feedback": feedback(v),
            "generate_tries": tries + 1,
        }

    def save(s: State) -> dict:
        """검사를 통과한 문제를 DB에 "대기"로 넣는다. thread = 이 흐름의 이름표 (review가 이걸로 이어감)."""
        q = s["question"]
        cur = conn.execute(
            "INSERT INTO questions (thread, concept, question, answer, points, status, created, sources) "
            "VALUES (%s, %s, %s, %s, %s, '대기', %s, %s) RETURNING id",
            (
                s["thread"],
                s["concept"],
                q["question"],
                q["answer"],
                " / ".join(q["points"]),
                date.today().isoformat(),
                "\n".join(ch["id"] for ch in focus_chunks(s)),
            ),
        )
        return {"qid": cur.fetchone()[0], "result": "대기"}

    def review_(s: State) -> dict:
        """여기서 멈춘다. review()가 {"ok", "reason"}으로 이어가면 그 아래가 돈다 (이 함수는 처음부터 다시 실행됨)."""
        decision = interrupt(
            {"qid": s["qid"], "concept": s["concept"], **s["question"]}
        )
        ok, reason, today = (
            decision["ok"],
            decision.get("reason", ""),
            date.today().isoformat(),
        )
        conn.execute(
            "UPDATE questions SET status = %s, reason = %s, reviewed = %s WHERE id = %s",
            ("승인" if ok else "반려", reason, today, s["qid"]),
        )
        if (
            ok
        ):  # 승인했을 때만 "마지막으로 문제를 낸 날짜". 반려면 다음 주에 다시 골라질 수 있음
            mark_asked(s["concept"], today)
        return {"review": decision, "result": "승인" if ok else "반려"}

    graph = StateGraph(State)
    graph.add_node("search", search)
    graph.add_node("judge", judge_)
    graph.add_node("generate", generate_)
    graph.add_node("check", check_)
    graph.add_node("save", save)
    graph.add_node("review", review_)

    graph.add_conditional_edges(START, route_start, ["search", "generate"])
    graph.add_edge("search", "judge")
    graph.add_conditional_edges("judge", route_judge, ["generate", "search", END])
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", route_check, ["save", "generate", END])
    graph.add_edge("save", "review")
    graph.add_edge("review", END)

    # 멈춘 흐름 저장소는 앱 연결(conn)과 따로 연다 (같이 쓰면 저장이 섞임)
    return graph.compile(checkpointer=db.checkpointer(test))


def route_start(state: State) -> str:
    """처음 갈 곳. 같은 개념의 다음 묶음(bundles를 받아 옴)이면 판단 없이 generate, 아니면 search."""
    return "generate" if state.get("bundles") else "search"


def focus_chunks(state: State) -> list[dict]:
    """이번 실행의 근거 조각 (bundles[focus], 노트 순서). 생성·검사·출처가 모두 이 조각만 본다."""
    wanted = set(state["bundles"][state.get("focus", 0)])
    return [ch for ch in state["chunks"] if ch["id"] in wanted]


def ask(graph, concept: str, thread: str, metadata: dict, target: str = ""):
    """개념 하나로 그래프를 돌린다. 실행마다 (thread, out)을 하나씩 내준다 (부른 쪽이 시간·호출을 실행마다 기록하게).

    - 첫 실행: 후보 → 판단으로 조각 묶음(bundles)을 정하고 bundles[0]으로 질문
    - bundles[1:]: 묶음마다 thread "개념#날짜#2", "#3"으로 다시. START에서 바로 generate (후보·판단은 첫 실행 것)
    - 첫 실행이 노트 부족 / 개념 아님이면 bundles가 없어 한 번으로 끝
    """

    def run(t: str, state: dict) -> dict:
        return graph.invoke(
            {"concept": concept, "page": wiki_page(concept), "thread": t, **state},
            # LangSmith 이름표: 화면에서 개념으로 찾고, thread로 검토 기록과 맞춰 보게
            {
                "configurable": {"thread_id": t},
                "run_name": concept,
                "metadata": {**metadata, "thread": t},
            },
        )

    first = run(thread, {"query": concept, "target": target})
    yield thread, first
    bundles = first.get("bundles", [])
    for i in range(1, len(bundles)):
        t = f"{thread}#{i + 1}"
        yield t, run(t, {"chunks": first["chunks"], "bundles": bundles, "focus": i})


def route_judge(state: State) -> str:
    """judge 다음 갈 곳. result가 정해졌으면(노트 부족 / 개념 아님) END, 충분하면 generate, 아니면 search."""
    if state.get("result"):
        return END
    if state.get("enough"):
        return "generate"
    return "search"


def route_check(state: State) -> str:
    """check 다음 갈 곳. 통과면 save, result "버림"이면 END, 아니면 generate."""
    if state.get("passed"):
        return "save"
    if state.get("result"):
        return END
    return "generate"


def chunk_concepts(chunks: list[dict], index: dict[str, str]) -> dict[str, list[str]]:
    """조각마다 그 조각에 들어 있는 개념 목록. 예: "5. 계단 함수와 시그모이드 함수 비교" → ["계단 함수", "시그모이드 함수"]"""
    # 개념마다 위키 출처를 한 번만 읽어 둔다 ("x"와 페이지 없는 개념은 뺌)
    sources = {
        n: page_sources(n)
        for n in index
        if index[n] != SKIP and page_path(n).exists()
    }
    concepts = {}
    for chunk in chunks:
        names = [n for n, src in sources.items() if is_hit(chunk["id"], src)]
        if names:  # 개념이 없는 조각은 출제하지 않음
            concepts[chunk["id"]] = names
    return concepts


def chunk_last_asked(conn: psycopg.Connection, chunks: list[dict]) -> dict[str, str]:
    """조각마다 마지막으로 문제를 만든 날 (DB의 승인·대기 문제 기준). 한 번도 없으면 빠짐"""
    rows = conn.execute(
        "SELECT sources, created FROM questions WHERE status IN ('승인', '대기')"
    ).fetchall()
    last = {}
    for sources, created in rows:
        past_ids = [s for s in (sources or "").split("\n") if s]
        for chunk in chunks:
            # 예전 문제는 출처가 ## 절일 수 있어 is_hit으로 그 아래 ### 조각까지
            if is_hit(chunk["id"], past_ids):
                last[chunk["id"]] = max(last.get(chunk["id"], ""), created)
    return last


def near_chunks(chunks: list[dict], target: str) -> list[dict]:
    """출제 조각과 같은 노트의 바로 앞뒤 조각 (노트 순서). 판단 AI가 이 안에서 묶음을 정한다"""
    i = next(n for n, ch in enumerate(chunks) if ch["id"] == target)
    return [
        chunks[j]
        for j in (i - 1, i, i + 1)
        if 0 <= j < len(chunks) and chunks[j]["file"] == chunks[i]["file"]
    ]


def chunk_order(
    chunks: list[dict], concepts: dict[str, list[str]], last: dict[str, str]
) -> list[dict]:
    """이번 주에 문제를 만들 조각 순서. 오래 안 나온 조각부터, 노트를 번갈아, 이미 고른 조각의 앞뒤는 건너뜀"""
    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    cands = [ch for ch in chunks if ch["id"] in concepts]

    # 같은 날짜끼리 노트를 번갈아: (날짜, 노트)마다 몇 번째인지
    nth, seen = {}, {}
    for ch in cands:
        key = (last.get(ch["id"], ""), ch["file"])
        nth[ch["id"]] = seen.get(key, 0)
        seen[key] = nth[ch["id"]] + 1
    cands.sort(key=lambda ch: (last.get(ch["id"], ""), nth[ch["id"]], pos[ch["id"]]))

    order, blocked = [], set()
    for ch in cands:
        if ch["id"] in blocked:
            continue
        order.append(ch)
        # 앞뒤 조각(같은 노트)은 이번 차례에서 건너뜀: 묶음에 같이 붙을 수 있어서
        blocked |= {c["id"] for c in near_chunks(chunks, ch["id"])}
    return order


def pick_label(names: list[str], used: set[str], index: dict[str, str]) -> str:
    """조각의 개념 중 문제 이름표 하나. 이번 주에 안 쓴 개념 먼저, 그다음 오래 안 나온 개념"""
    return min(names, key=lambda n: (n in used, index[n]))


def run_parallel(jobs: Iterator, work: Callable, done: Callable[[], bool], workers: int = WORKERS) -> None:
    """jobs를 workers개가 동시에 하나씩 꺼내 work(job)로 돌린다. done()이 참이면 새 일은 안 꺼냄 (#60)

    - 일을 꺼내는 것만 잠금 안에서 (이름표 고르기처럼 순서가 필요한 일은 jobs 안에서 하면 됨)
    - 이미 돌고 있는 일은 끝까지 → 문제가 count보다 최대 workers-1개 넘칠 수 있음 (넘친 건 다음 검토)
    - 한 스레드에서 에러가 나면 그대로 다시 던짐
    """
    lock = threading.Lock()

    def loop():
        while True:
            with lock:
                job = None if done() else next(jobs, None)
            if job is None:
                return
            work(job)

    with ThreadPoolExecutor(workers) as pool:
        for f in [pool.submit(loop) for _ in range(workers)]:
            f.result()


def generate_batch(
    count: int, graph, conn: psycopg.Connection, meter: Meter, chunks: list[dict], workers: int = WORKERS
) -> list[dict]:
    """오래 안 나온 조각부터 이름표를 붙여 ask로 돌려 검토 대기 문제를 count개 채운다 (#60).

    - 조각 하나 = 질문 하나. thread = "이름표#오늘#조각 번호" (같은 날 같은 이름표가 두 조각에 붙어도 안 겹치게)
    - 노트 부족 / 개념 아님 / 버림이면 다음 조각으로 넘어가 개수를 채운다
    - 대기 중인 조각(지난번에 만들고 검토 안 한 것)은 날짜가 최근이라 줄 뒤로 밀림
    - 실행마다 운영 지표를 runs에 기록 (meter: build_graph에 넘긴 것과 같은 Meter. 실패한 실행도)
    - workers개를 동시에 (run_parallel). 같은 차례의 조각은 서로 다르고 앞뒤도 아니라 서로의 질문을 볼 필요 없음
    출력: 실행마다 [{"concept": 이름표, "result": ..., "thread": ...}, ...] (끝난 순서)
    """
    index = load_index()
    concepts = chunk_concepts(chunks, index)
    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    results, used = [], set()

    def jobs():  # 조각 순서대로 이름표를 붙여 하나씩 (run_parallel이 잠금 안에서 꺼냄)
        for ch in chunk_order(chunks, concepts, chunk_last_asked(conn, chunks)):
            label = pick_label(concepts[ch["id"]], used, index)
            used.add(label)
            yield ch["id"], label

    def work(job):
        target, label = job
        meter.start()  # 이번 실행의 Claude 호출만 남게 (스레드마다 따로)
        start = time.time()
        thread = f"{label}#{date.today().isoformat()}#{pos[target]}"
        for t, out in ask(graph, label, thread, {"concept": label}, target):
            result = "대기" if "__interrupt__" in out else out["result"]  # review에서 멈췄으면 검토 대기
            record_run(conn, t, label, result, out, meter.calls, time.time() - start)
            results.append({"concept": label, "result": result, "thread": t})

    run_parallel(jobs(), work, lambda: sum(r["result"] == "대기" for r in results) >= count, workers)
    return results


def related_questions(
    conn: psycopg.Connection, chunks: list[dict], limit: int = 10
) -> list[str]:
    """지금 조각 중 하나라도 같은 조각을 출처로 쓴 지난 질문 (승인·대기). 최근 것부터 limit개.

    - 같은 내용을 보고 만들면 개념 이름이 달라도 같은 질문이 나온다
      (예: 계단 함수와 시그모이드 함수가 둘 다 "5. 계단 함수와 시그모이드 함수 비교"를 봄)
    - 반려한 질문은 메일로 안 나가서 뺀다. 이번에 먼저 만든 문제도 save에서 이미 "대기"로 들어가 있어 피해진다
    """
    ids = [ch["id"] for ch in chunks]  # 지금 만들 문제의 조각 id
    rows = conn.execute(
        "SELECT question, sources FROM questions WHERE status IN ('승인', '대기') ORDER BY id DESC"
    ).fetchall()
    found = []
    for question, sources in rows:
        past_ids = [
            s for s in (sources or "").split("\n") if s
        ]  # 지난 질문의 출처 조각 id
        # 같은 조각이 하나라도 있으면. ## 때 만든 문제(페이지 id)와 ### 조각(그 아래 소제목)도 같은 것으로 봄
        if any(is_hit(i, past_ids) for i in ids):
            found.append(question)
    return found[:limit]


def pending(conn: psycopg.Connection) -> list[dict]:
    """status "대기"인 문제 목록 (오래된 것부터)."""
    rows = conn.execute(
        "SELECT id, concept, question, answer, points FROM questions "
        "WHERE status = '대기' ORDER BY id"
    ).fetchall()

    return [
        {
            "qid": r[0],
            "concept": r[1],
            "question": r[2],
            "answer": r[3],
            "points": r[4].split(" / "),
        }
        for r in rows
    ]


def review(qid: int, ok: bool, reason: str, graph, conn: psycopg.Connection) -> None:
    """검토 대기 문제 하나를 이어간다: graph.invoke(Command(resume={"ok": ok, "reason": reason}), thread 설정)."""
    thread = conn.execute(
        "SELECT thread FROM questions WHERE id = %s", (qid,)
    ).fetchone()[0]
    graph.invoke(
        Command(resume={"ok": ok, "reason": reason}),
        {"configurable": {"thread_id": thread}},
    )


if __name__ == "__main__":
    # 주말에 돌리는 명령: 이번 주 문제 만들기 → 바로 터미널 검토
    # 실행: uv run --env-file .env python -m chagok.graph [개수, 기본 5]
    #       개수 = 이번에 검토할 문제 수. 대기가 이미 있으면 그만큼 덜 만들고, 넘치게 만든 건 다음 검토로
    #       개수 0이면 만들지 않고 남은 검토 대기를 전부 검토
    import sys

    import chagok.graph as me

    # 1. API 없이: 가짜 AI로 3개 만들기 → 껐다 켜고 승인·반려 → 대기 하나만 남는지
    real = (
        me.judge,
        me.generate,
        me.check,
        me.mark_asked,
        me.mark_skipped,
        me.load_index,
        me.page_sources,
        me.page_path,
    )
    from pathlib import Path

    from chagok.check import SentenceCheck, Verdict
    from chagok.retrieve import ChunkJudge, Judgment

    # 가짜 노트: a.md 조각 a1·a2·a3, b.md 조각 b1·b2 (노트 순서)
    fake_chunks = [{"id": i, "file": f"{i[0]}.md", "text": i} for i in ("a1", "a2", "a3", "b1", "b2")]
    # 가짜 위키 출처: a1에는 점수·퍼셉트론, a2에는 점수·XOR 게이트 … 패딩은 "x"라 b2는 출제 안 함
    fake_sources = {"퍼셉트론": ["a1"], "점수": ["a1", "a2"], "XOR 게이트": ["a2", "a3"], "GRU": ["b1"], "패딩": ["b2"]}
    fake_index = {"퍼셉트론": "2026-11-16", "점수": "-", "XOR 게이트": "-", "GRU": "-", "패딩": "x"}
    me.page_sources = fake_sources.get
    me.page_path = lambda n: Path(__file__)  # 페이지가 있다고 치고
    me.judge = lambda concept, chunks, client, target="": Judgment(  # 출제 조각 하나로 묶음
        chunks=[ChunkJudge(id=ch["id"], relevant=True) for ch in chunks],
        bundles=[[target]],
        enough=True,
        missing="",
        new_query="",
        is_concept=concept != "점수",  # "점수"는 개념 아님
    )
    me.generate = lambda *_, **__: Question(question="Q", answer="A", points=["p"])
    me.check = lambda *_: Verdict(
        sentences=[SentenceCheck(sentence="x", grounded=True, quote="x")],
        clear=True,
        clear_reason="",
    )
    asked, skipped = [], []
    me.mark_asked = lambda n, d: (asked.append(n), fake_index.__setitem__(n, d))
    me.mark_skipped = lambda n: (skipped.append(n), fake_index.__setitem__(n, SKIP))
    me.load_index = lambda: dict(fake_index)  # 가짜 목차도 x·날짜가 실제처럼 바뀌게

    # 고르기 (#60): 한 번도 안 낸 조각끼리 노트를 번갈아 a1, b1 → a2는 a1 옆이라 건너뜀 → a3
    concepts = me.chunk_concepts(fake_chunks, me.load_index())
    assert concepts == {"a1": ["퍼셉트론", "점수"], "a2": ["점수", "XOR 게이트"], "a3": ["XOR 게이트"], "b1": ["GRU"]}, concepts
    assert [ch["id"] for ch in me.chunk_order(fake_chunks, concepts, {})] == ["a1", "b1", "a3"]
    assert [ch["id"] for ch in me.chunk_order(fake_chunks, concepts, {"a1": "2026-12-01"})] == ["a2", "b1"]  # a2를 고르면 앞뒤 a1·a3은 건너뜀
    assert me.pick_label(["퍼셉트론", "점수"], set(), fake_index) == "점수"  # 한 번도 안 낸 개념 먼저
    assert me.pick_label(["점수", "XOR 게이트"], {"점수"}, fake_index) == "XOR 게이트"  # 이번 주에 안 쓴 개념 먼저

    db.reset()  # 시험용 브랜치를 비우고 시작 (진짜 DB는 건드리지 않음)
    conn = db.connect(test=True)
    db.setup(conn)
    fake_meter = Meter(None)  # 가짜 노드는 Claude를 안 불러서 호출 0개
    app = me.build_graph(
        lambda q: [], [], fake_meter, conn, test=True, candidates=lambda t: me.near_chunks(fake_chunks, t)
    )
    made = me.generate_batch(2, app, conn, fake_meter, fake_chunks, workers=1)  # 순서를 보려고 하나씩
    assert [(r["concept"], r["result"]) for r in made] == [
        ("점수", "개념 아님"),
        ("GRU", "대기"),
        ("XOR 게이트", "대기"),
    ], made  # a1(이름표 점수 → 개념 아님) → b1 → a3. 질문마다 출처 = 출제 조각
    assert skipped == ["점수"] and made[1]["thread"].endswith("#3")  # thread 끝 = 조각 번호
    assert [r[0] for r in conn.execute("SELECT sources FROM questions ORDER BY id").fetchall()] == ["b1", "a3"]
    # 대기 중인 b1·a3은 줄 뒤로, 점수가 빠져 a1 이름표는 퍼셉트론
    again = me.generate_batch(1, app, conn, fake_meter, fake_chunks, workers=1)
    assert [(r["concept"], r["result"]) for r in again] == [("퍼셉트론", "대기")], again
    # 운영 지표: 실행 4번(개념 아님 1 + 대기 3) 모두 runs에 기록
    ops = summary(conn, [r["thread"] for r in made + again])
    assert (ops["runs"], ops["made"], ops["cost_per_question"]) == (4, 3, 0.0), ops
    conn.close()
    conn = db.connect(test=True)  # 다른 날 다시 켰다고 치고
    app = me.build_graph(lambda q: [], [], None, conn, test=True)
    first, second = [q["qid"] for q in me.pending(conn)][:2]
    me.review(first, True, "", app, conn)
    me.review(second, False, "너무 쉬움", app, conn)
    # GRU 승인, XOR 게이트 반려 → 승인한 GRU만 목차 날짜가 바뀜
    assert [q["concept"] for q in me.pending(conn)] == ["퍼셉트론"] and asked == ["GRU"]
    assert conn.execute(
        "SELECT status, reason FROM questions WHERE id = %s", (second,)
    ).fetchone() == ("반려", "너무 쉬움")
    conn.close()
    db.reset()

    # 병렬 (#60): 3개를 동시에 → 결과는 하나씩과 같고, 호출 기록은 실행마다 따로 (생성 AI가 개념 글자 수만큼 토큰을 쓴다고 치고)
    from types import SimpleNamespace

    fake_index.update({"점수": "-", "GRU": "-"})
    usage = lambda n: SimpleNamespace(input_tokens=n, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    par_meter = Meter(SimpleNamespace(messages=SimpleNamespace(parse=lambda **kw: SimpleNamespace(usage=usage(kw["n"])))))

    def fake_generate(concept, chunks, examples, client, **_):
        client.messages.parse(model="claude-haiku-5-5", n=len(concept))
        time.sleep(0.1)  # 실행이 겹치게
        return Question(question="Q", answer="A", points=["p"])

    me.generate = fake_generate
    conn = db.connect(test=True)
    db.setup(conn)
    app = me.build_graph(lambda q: [], [], par_meter, conn, test=True, candidates=lambda t: me.near_chunks(fake_chunks, t))
    par = me.generate_batch(5, app, conn, par_meter, fake_chunks, workers=3)
    assert sorted((r["concept"], r["result"]) for r in par) == [("GRU", "대기"), ("XOR 게이트", "대기"), ("점수", "개념 아님")], par
    assert dict(conn.execute("SELECT concept, input_tokens FROM runs WHERE result = '대기'").fetchall()) == {"GRU": 3, "XOR 게이트": 7}
    conn.close()
    db.reset()
    (
        me.judge,
        me.generate,
        me.check,
        me.mark_asked,
        me.mark_skipped,
        me.load_index,
        me.page_sources,
        me.page_path,
    ) = real

    # 2. 진짜: 이번 주 문제 만들기 → 터미널 검토
    from kiwipiepy import Kiwi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from chagok.generate import EXAMPLES, load_examples
    from chagok.search import RERANK_MAX_LEN, RERANK_MODEL, load_store, rerank, search
    from chagok.store import EMBED_MODEL

    count = int(sys.argv[1]) if sys.argv[1:] else 5
    conn = db.connect()
    db.setup(conn)
    client = Meter(anthropic.Anthropic())  # Claude 호출마다 토큰을 적는 기록기로 감쌈
    graph = None
    to_make = max(
        0, count - len(me.pending(conn))
    )  # 지난주에 남은 대기도 이번 검토 개수에 넣음
    if to_make:
        chunks, docs, index = load_store()
        kiwi, model = Kiwi(), SentenceTransformer(EMBED_MODEL)
        reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)

        def find(query: str) -> list[dict]:
            return rerank(
                query, search(query, kiwi, model, chunks, docs, index), reranker
            )

        graph = me.build_graph(
            find,
            load_examples(EXAMPLES),
            client,
            conn,
            candidates=lambda t: me.near_chunks(chunks, t),
        )
        print(f"문제 {to_make}개 만드는 중...")
        made = me.generate_batch(to_make, graph, conn, client, chunks)
        for r in made:
            print(f"  {r['concept']}: {r['result']}")
        ops = summary(conn, [r["thread"] for r in made])
        if ops["made"]:
            print(
                f"실행 {ops['runs']}번 · 문제 {ops['made']}개 · 문제당 ${ops['cost_per_question']:.4f}"
                f" · 문제당 {ops['seconds_per_question']:.0f}초 · 다시 만든 비율 {ops['regenerate_rate']:.2f}"
                f" · 다시 찾은 비율 {ops['research_rate']:.2f}"
            )
    else:
        graph = me.build_graph(
            lambda q: [], [], client, conn
        )  # 이어가기만: 검색·생성은 안 씀

    todo = me.pending(conn)[: count or None]  # 정한 개수만 검토, 나머지는 대기로 다음에
    for i, q in enumerate(todo, start=1):
        print(f"\n[{i}/{len(todo)}] {q['concept']}")
        print(f"질문: {q['question']}")
        print(f"모범 답안: {q['answer']}")
        print(f"채점 포인트: {' / '.join(q['points'])}")
        answer = ""
        while answer not in ("a", "r", "s"):
            answer = input("승인(a) / 반려(r) / 나중에(s)? ").strip().lower()
        if answer == "s":
            continue
        reason = ""
        if answer == "r":
            menu = "  ".join(f"{n} {r}" for n, r in enumerate(REJECT_REASONS, start=1))
            pick = input(f"반려 사유: {menu} → ").strip()
            reason = (
                REJECT_REASONS[int(pick) - 1]
                if pick.isdigit() and 1 <= int(pick) <= len(REJECT_REASONS)
                else "기타"
            )
            detail = input(
                "  한 줄: "
            ).strip()  # 평가셋 사유 칸과 같은 모양 "난이도 — 수식 요구"
            if detail:
                reason = f"{reason} — {detail}"
        me.review(q["qid"], answer == "a", reason, graph, conn)

    approved = conn.execute(
        "SELECT COUNT(*) FROM questions WHERE status = '승인' AND sent IS NULL"
    ).fetchone()[0]
    print(
        f"\n검토 끝. 보낼 승인 문제 {approved}개, 다음 검토로 넘긴 대기 {len(me.pending(conn))}개"
    )
