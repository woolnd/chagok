"""주말 흐름 (LangGraph): 조각 고르기 → 검색 → 검색 루프 → 생성 → 근거 루프 → 저장 → 내 검토에서 멈춤.

흐름 (질문 하나 = thread 하나 = 출제 조각 하나, #60)
    pick_chunks   오래 안 나온 조각부터, 노트를 번갈아, 같은 차례 앞뒤 조각은 건너뜀. 이름표 = 그 조각의 개념
      ▼
    search        출제 조각 + 앞뒤 (near_chunks). 다시 찾을 땐 find(새 검색어) 조각 3개를 더함
    judge         검색 루프: 충분 → generate / 부족, 시도 남음 → search / 부족, 시도 끝 → END (노트 부족) / 개념 아님 → END (목차 x)
    generate      문제 만들기 (비교 개념 후보, 위키 페이지, 탈락 이유, 같은 조각의 지난 질문 같이)
    check         근거 루프: 통과 → save / 탈락, 시도 남음 → generate / 시도 끝 → END (버림)
    save          DB에 "대기"로
    review        멈춤 (interrupt) → 내가 승인/반려하면 이어감 → DB 갱신, 승인이면 목차 날짜
      ▼
    END

규칙 (기획서 처음 값)
    - 순서가 고정된 흐름, 검사는 검색 뒤와 생성 뒤 두 곳에만. 두 루프 모두 다시 하기 최대 2번
    - 내 검토는 흐름이 멈추고 승인을 기다리는 곳 = 승인율이 측정되는 곳
    - 주말에 한 주 치를 만들고 바로 검토 (정한 개수만, 넘친 건 다음 주에). 평일엔 mail.py가 승인 문제를 보냄
    - 멈춘 흐름과 문제 표는 Neon 하나에 (db.py). 주말 검토(맥)와 평일 메일(GitHub Actions)이 같은 DB를 봄
"""

import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import TypedDict

import anthropic
import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from chagok import db
from chagok.check import MAX_RETRIES as CHECK_RETRIES
from chagok.check import check, feedback
from chagok.generate import Question, generate
from chagok.grade import REASONS
from chagok.ops import Meter, record_run, summary
from chagok.retrieve import MAX_RETRIES as RETRIEVE_RETRIES
from chagok.retrieve import judge
from chagok.store import same_chunk
from chagok.wiki import SKIP, load_index, mark_asked, mark_skipped, page_path, page_sources, wiki_page

WORKERS = 4  # 동시에 만드는 문제 수 (#60). Claude 응답을 기다리는 시간이 대부분이라 스레드로 충분


class State(TypedDict, total=False):
    """기획서의 State. 무거운 것(모델, 클라이언트)은 넣지 않고 build_graph에 넘긴다."""

    concept: str  # 지금 다루는 개념 = 출제 조각의 이름표
    target: str  # 출제 조각 id. 후보 = 이 조각 + 앞뒤, 묶음은 이 조각을 반드시 포함
    query: str  # 검색어
    chunks: list[dict]  # 찾아온 노트 조각
    page: str  # 위키 개념 페이지 (WIKI_ON이 False면 "")
    question: dict  # 문제 초안 (form, other, answer, points, question)
    verdict: dict  # 검사 결과
    feedback: str  # 검사 탈락 이유 → 다시 생성할 때
    search_tries: int  # 검색 다시 한 횟수
    generate_tries: int  # 생성 다시 한 횟수
    result: str  # 끝난 이유: 대기 / 승인 / 반려 / 노트 부족 / 개념 아님 / 버림
    bundles: list[list[str]]  # 조각 묶음: 출제 조각이 든 묶음 하나. 그 조각들이 근거이자 출처
    thread: str  # 그래프 thread_id = "이름표#날짜#조각 번호"
    qid: int  # DB 문제 번호 (save 뒤)
    review: dict  # 내 검토 결과 {"ok": bool, "reason": str}
    enough: bool  # 검색 루프: 충분한가
    passed: bool  # 근거 루프: 통과했나
    precision: float  # 문맥 정밀도: 첫 검색에서 관련 있는 조각 비율 (실험 점수용)


# 1. 조각 고르기 ─────────────────────────────────────────


def near_chunks(chunks: list[dict], target: str) -> list[dict]:
    """출제 조각과 그 앞뒤 조각 (같은 노트만). 한 설명이 소제목으로 나뉘었을 수 있어서 같이 보여 준다."""
    i = next(n for n, ch in enumerate(chunks) if ch["id"] == target)
    return [chunks[j] for j in (i - 1, i, i + 1) if 0 <= j < len(chunks) and chunks[j]["file"] == chunks[i]["file"]]


def last_asked(conn: psycopg.Connection, chunks: list[dict]) -> dict[str, str]:
    """{조각 id: 마지막으로 문제 낸 날}. 승인·대기 문제만 셈, 안 낸 조각은 없음."""
    rows = conn.execute("SELECT sources, created FROM questions WHERE status IN ('승인', '대기')").fetchall()
    last = {}
    for sources, created in rows:
        past_ids = [s for s in (sources or "").split("\n") if s]
        for chunk in chunks:
            if same_chunk(chunk["id"], past_ids):
                last[chunk["id"]] = max(last.get(chunk["id"], ""), created)
    return last


def concept_sources(index: dict[str, str]) -> dict[str, list[str]]:
    """{개념: 위키 출처 조각 id}. 목차에서 뺀 개념·페이지 없는 개념은 빼고."""
    return {n: page_sources(n) for n in index if index[n] != SKIP and page_path(n).exists()}


def bundle_concepts(chunks: list[dict], concept: str) -> list[str]:
    """조각 묶음에 붙은 다른 개념 = 차이 형식의 비교 개념 후보 (#72)."""
    return [n for n, src in concept_sources(load_index()).items() if n != concept and any(same_chunk(ch["id"], src) for ch in chunks)]


def pick_chunks(chunks: list[dict], index: dict[str, str], last: dict[str, str]) -> Iterator[tuple[str, str]]:
    """문제 낼 (조각 id, 개념 이름)을 하나씩 내준다.

    - 오래 안 나온 조각부터, 날짜가 같으면 노트를 번갈아
    - 이미 고른 조각의 앞뒤는 건너뜀 (내용이 겹쳐서)
    - 개념 이름은 이번에 안 쓴 것 → 오래 안 나온 것 순
    """
    sources = concept_sources(index)
    concepts = {}
    for ch in chunks:
        names = [n for n, src in sources.items() if same_chunk(ch["id"], src)]
        if names:
            concepts[ch["id"]] = names

    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    cands = [ch for ch in chunks if ch["id"] in concepts]
    nth, seen = {}, {}  # (날짜, 노트)마다 몇 번째인지 → 같은 날짜끼리 노트를 번갈아
    for ch in cands:
        key = (last.get(ch["id"], ""), ch["file"])
        nth[ch["id"]] = seen.get(key, 0)
        seen[key] = nth[ch["id"]] + 1
    cands.sort(key=lambda ch: (last.get(ch["id"], ""), nth[ch["id"]], pos[ch["id"]]))

    blocked, used = set(), set()
    for ch in cands:
        if ch["id"] in blocked:
            continue
        blocked |= {c["id"] for c in near_chunks(chunks, ch["id"])}  # 묶음에 같이 붙을 수 있어서
        label = min(concepts[ch["id"]], key=lambda n: (n in used, index[n]))
        used.add(label)
        yield ch["id"], label


# 2. 그래프 ──────────────────────────────────────────────


def related_questions(conn: psycopg.Connection, chunks: list[dict], limit: int = 10) -> list[str]:
    """이 조각들로 전에 만든 질문. 생성 AI에게 "겹치지 마"로 준다."""
    ids = [ch["id"] for ch in chunks]
    rows = conn.execute(
        "SELECT question, sources FROM questions WHERE status IN ('승인', '대기') ORDER BY id DESC"
    ).fetchall()
    found = [q for q, sources in rows if any(same_chunk(i, [s for s in (sources or "").split("\n") if s]) for i in ids)]
    return found[:limit]


def focus_chunks(state: State) -> list[dict]:
    """후보 중 판단 AI가 묶은 조각만. 예: 후보 [A1, A2, A3], 묶음 ["A2", "A3"] → [A2, A3]
    생성·검사·저장이 모두 이 조각을 쓴다."""
    wanted = set(state["bundles"][0])
    return [ch for ch in state["chunks"] if ch["id"] in wanted]


def build_graph(
    find: Callable[[str], list[dict]],
    examples: list[dict],
    client: anthropic.Anthropic,
    conn: psycopg.Connection,
    test: bool = False,
    candidates: Callable[[str], list[dict]] = lambda target: [],
):
    """흐름 그래프를 만든다.

    - find: 다시 찾을 때 쓰는 검색, candidates: 처음 후보 (near_chunks)
    - 멈춘 흐름은 Neon에 저장돼 나중에 이어감 (test=True면 시험용 DB)
    - DB 저장은 save에서: review는 이어갈 때 처음부터 다시 돌아서, 거기서 넣으면 두 번 들어감
    """

    def search(s: State) -> dict:
        pool = candidates(s["target"])
        if s.get("search_tries"):  # 다시 찾을 땐 출제 조각은 두고 검색 결과를 더함
            ids = {ch["id"] for ch in pool}
            pool = pool + [ch for ch in find(s["query"]) if ch["id"] not in ids]
        return {"chunks": pool}

    def judge_(s: State) -> dict:
        j = judge(s["concept"], s["chunks"], client, s["target"])
        first = {} if "precision" in s else {"precision": j.precision}  # 다시 찾기 전 첫 검색의 정밀도만
        if not j.is_concept:
            mark_skipped(s["concept"])
            return {**first, "enough": False, "result": "개념 아님"}
        if j.enough:
            return {**first, "enough": True, "bundles": j.bundles}
        tries = s.get("search_tries", 0)
        if tries >= RETRIEVE_RETRIES:
            return {**first, "enough": False, "result": "노트 부족"}
        return {**first, "enough": False, "search_tries": tries + 1, "query": j.new_query.strip() or s["concept"]}

    def generate_(s: State) -> dict:
        q = generate(
            s["concept"], focus_chunks(s), examples, client,
            feedback=s.get("feedback", ""), page=s.get("page", ""), avoid=related_questions(conn, focus_chunks(s)),
            concepts=bundle_concepts(focus_chunks(s), s["concept"]),
        )
        return {"question": q.model_dump()}

    def check_(s: State) -> dict:
        v = check(Question(**s["question"]), focus_chunks(s), client, bundle_concepts(focus_chunks(s), s["concept"]))
        if v.passed:
            return {"verdict": v.model_dump(), "passed": True}
        tries = s.get("generate_tries", 0)
        if tries >= CHECK_RETRIES:
            return {"verdict": v.model_dump(), "passed": False, "result": "버림"}
        return {"verdict": v.model_dump(), "passed": False, "feedback": feedback(v), "generate_tries": tries + 1}

    def save(s: State) -> dict:
        q = s["question"]
        cur = conn.execute(
            "INSERT INTO questions (thread, concept, question, answer, points, status, created, sources) "
            "VALUES (%s, %s, %s, %s, %s, '대기', %s, %s) RETURNING id",
            (s["thread"], s["concept"], q["question"], q["answer"], " / ".join(q["points"]),
             date.today().isoformat(), "\n".join(ch["id"] for ch in focus_chunks(s))),
        )
        return {"qid": cur.fetchone()[0], "result": "대기"}

    def review_(s: State) -> dict:
        decision = interrupt({"qid": s["qid"], "concept": s["concept"], **s["question"]})
        ok, today = decision["ok"], date.today().isoformat()
        conn.execute(
            "UPDATE questions SET status = %s, reason = %s, reviewed = %s WHERE id = %s",
            ("승인" if ok else "반려", decision.get("reason", ""), today, s["qid"]),
        )
        if ok:  # 승인했을 때만 목차 날짜. 반려면 다음 주에 다시 골라질 수 있음
            mark_asked(s["concept"], today)
        return {"review": decision, "result": "승인" if ok else "반려"}

    graph = StateGraph(State)
    for name, node in [("search", search), ("judge", judge_), ("generate", generate_),
                       ("check", check_), ("save", save), ("review", review_)]:
        graph.add_node(name, node)
    # 시작: 저장된 입력(bundles)이 있으면 검색·판단을 건너뛰고 바로 생성 (#68 모델 비교), 없으면 검색부터
    graph.add_conditional_edges(START, lambda s: "generate" if s.get("bundles") else "search", ["search", "generate"])
    graph.add_edge("search", "judge")
    # 검색 루프: 끝난 이유(result)가 있으면 끝, 충분하면 생성, 아니면 다시 검색
    graph.add_conditional_edges(
        "judge", lambda s: END if s.get("result") else "generate" if s.get("enough") else "search",
        ["generate", "search", END],
    )
    graph.add_edge("generate", "check")
    # 근거 루프: 통과면 저장, 끝난 이유(버림)가 있으면 끝, 아니면 다시 생성
    graph.add_conditional_edges(
        "check", lambda s: "save" if s.get("passed") else END if s.get("result") else "generate",
        ["save", "generate", END],
    )
    graph.add_edge("save", "review")
    graph.add_edge("review", END)
    return graph.compile(checkpointer=db.checkpointer(test))  # 앱 연결(conn)과 따로 열어야 저장이 안 섞임


# 3. 이번 주 문제 만들기 ─────────────────────────────────


def ask(graph, concept: str, thread: str, metadata: dict, target: str, given: dict | None = None) -> dict:
    """조각 하나로 그래프를 돌린다 (검토 직전에 멈춤). 마지막 State를 돌려준다.

    given: 처음 State에 더할 값. 저장된 입력 {"chunks", "bundles", "page"}을 주면 검색·판단 없이 생성부터 (#68)
    """
    return graph.invoke(
        {"concept": concept, "page": wiki_page(concept), "thread": thread, "query": concept, "target": target, **(given or {})},
        {"configurable": {"thread_id": thread}, "run_name": concept, "metadata": {**metadata, "thread": thread}},
    )


def run_parallel(jobs: Iterator, work: Callable, done: Callable[[], bool], workers: int = WORKERS) -> None:
    """workers개가 동시에 jobs에서 하나씩 꺼내 work를 돌린다. done()이면 그만 꺼냄.

    꺼낼 때만 잠가서 같은 조각을 두 번 꺼내지 않는다. 돌던 일은 끝까지 가서 조금 더 만들어질 수 있다.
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
            f.result()  # 한 스레드에서 에러가 나면 그대로 다시 던짐


def generate_batch(
    count: int, graph, conn: psycopg.Connection, meter: Meter, chunks: list[dict], workers: int = WORKERS
) -> list[dict]:
    """검토 대기 문제가 count개 될 때까지 조각을 골라 문제를 만든다.

    실패(노트 부족·개념 아님·버림)면 다음 조각으로. 실행마다 비용·시간을 runs에 남긴다.
    돌려주는 것: [{"concept", "result", "thread"}, ...]
    """
    index = load_index()
    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    results = []

    def work(job):
        target, label = job
        meter.start()  # 이번 실행의 Claude 호출만 남게 (스레드마다 따로)
        start = time.time()
        thread = f"{label}#{date.today().isoformat()}#{pos[target]}"
        out = ask(graph, label, thread, {"concept": label}, target)
        result = "대기" if "__interrupt__" in out else out["result"]  # review에서 멈췄으면 검토 대기
        record_run(conn, thread, label, result, out, meter.calls, time.time() - start)
        results.append({"concept": label, "result": result, "thread": thread})

    jobs = pick_chunks(chunks, index, last_asked(conn, chunks))
    run_parallel(jobs, work, lambda: sum(r["result"] == "대기" for r in results) >= count, workers)
    return results


# 4. 검토 ────────────────────────────────────────────────


def pending(conn: psycopg.Connection) -> list[dict]:
    """검토 기다리는 문제들 (오래된 것부터)."""
    rows = conn.execute(
        "SELECT id, concept, question, answer, points FROM questions WHERE status = '대기' ORDER BY id"
    ).fetchall()
    return [{"qid": r[0], "concept": r[1], "question": r[2], "answer": r[3], "points": r[4].split(" / ")} for r in rows]


def review(qid: int, ok: bool, reason: str, graph, conn: psycopg.Connection) -> None:
    """멈춘 문제를 승인/반려로 이어간다."""
    thread = conn.execute("SELECT thread FROM questions WHERE id = %s", (qid,)).fetchone()[0]
    graph.invoke(Command(resume={"ok": ok, "reason": reason}), {"configurable": {"thread_id": thread}})


def make_week(count: int) -> None:
    """주말 명령 1 — 문제 만들기: 검토 대기가 count개가 되게 모자란 만큼 만든다 (입력 없음, 자동 실행 가능 #78)."""
    from chagok.generate import load_examples
    from chagok.search import make_find

    conn = db.connect()
    db.setup(conn)
    client = Meter(anthropic.Anthropic())  # Claude 호출마다 토큰을 적는 기록기로 감쌈
    to_make = max(0, count - len(pending(conn)))
    if to_make:
        find, chunks = make_find()
        graph = build_graph(find, load_examples(), client, conn, candidates=lambda t: near_chunks(chunks, t))
        print(f"문제 {to_make}개 만드는 중...")
        made = generate_batch(to_make, graph, conn, client, chunks)
        for r in made:
            print(f"  {r['concept']}: {r['result']}")
        ops = summary(conn, [r["thread"] for r in made])
        if ops["made"]:
            print(
                f"실행 {ops['runs']}번 · 문제 {ops['made']}개 · 문제당 ${ops['cost_per_question']:.4f}"
                f" · 문제당 {ops['seconds_per_question']:.0f}초 · 다시 만든 비율 {ops['regenerate_rate']:.2f}"
                f" · 다시 찾은 비율 {ops['research_rate']:.2f}"
            )
    print(f"검토 대기 {len(pending(conn))}개")


def review_week(count: int = 0) -> None:
    """주말 명령 2 — 검토: 대기 문제를 터미널에서 하나씩 승인/반려. count개만 (0이면 전부), 나머지는 다음에."""
    conn = db.connect()
    graph = build_graph(lambda q: [], [], Meter(anthropic.Anthropic()), conn)  # 이어가기만: 검색·생성은 안 씀
    todo = pending(conn)[: count or None]
    for i, q in enumerate(todo, start=1):
        print(f"\n[{i}/{len(todo)}] {q['concept']}\n질문: {q['question']}\n모범 답안: {q['answer']}\n채점 포인트: {' / '.join(q['points'])}")
        answer = ""
        while answer not in ("a", "r", "s"):
            answer = input("승인(a) / 반려(r) / 나중에(s)? ").strip().lower()
        if answer == "s":
            continue
        reason = ""
        if answer == "r":  # 평가셋 사유 칸과 같은 모양 "근거 — 노트에 없음"
            pick = input("반려 사유: " + "  ".join(f"{n} {r}" for n, r in enumerate(REASONS, start=1)) + " → ").strip()
            reason = REASONS[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(REASONS) else "기타"
            detail = input("  한 줄: ").strip()
            if detail:
                reason = f"{reason} — {detail}"
        review(q["qid"], answer == "a", reason, graph, conn)

    approved = conn.execute("SELECT COUNT(*) FROM questions WHERE status = '승인' AND sent IS NULL").fetchone()[0]
    print(f"\n검토 끝. 보낼 승인 문제 {approved}개, 다음 검토로 넘긴 대기 {len(pending(conn))}개")


def self_test() -> None:
    """API 없이 가짜 AI·가짜 위키로, Neon 시험용 브랜치에서: 고르기 → 만들기 → 껐다 켜고 검토 → 병렬."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from chagok.check import SentenceCheck, Verdict
    from chagok.retrieve import ChunkJudge, Judgment

    me = sys.modules[__name__]
    real = {k: getattr(me, k) for k in ("judge", "generate", "check", "mark_asked", "mark_skipped", "load_index", "page_sources", "page_path")}

    # 가짜 노트 a.md(a1·a2·a3), b.md(b1·b2). 개념 "점수"는 개념 아님, "패딩"은 이미 "x"라 b2는 출제 안 함
    chunks = [{"id": i, "file": f"{i[0]}.md", "text": i} for i in ("a1", "a2", "a3", "b1", "b2")]
    sources = {"퍼셉트론": ["a1"], "점수": ["a1", "a2"], "XOR 게이트": ["a2", "a3"], "GRU": ["b1"], "패딩": ["b2"]}
    index = {"퍼셉트론": "2026-11-16", "점수": "-", "XOR 게이트": "-", "GRU": "-", "패딩": "x"}
    asked, skipped = [], []
    me.page_sources, me.page_path = sources.get, lambda n: Path(__file__)
    me.load_index = lambda: dict(index)
    me.mark_asked = lambda n, d: (asked.append(n), index.__setitem__(n, d))
    me.mark_skipped = lambda n: (skipped.append(n), index.__setitem__(n, SKIP))
    me.judge = lambda concept, chunks, client, target: Judgment(
        chunks=[ChunkJudge(id=ch["id"], relevant=True) for ch in chunks], bundles=[[target]],
        enough=True, missing="", new_query="", is_concept=concept != "점수")
    me.generate = lambda *_, **__: Question(form="설명", other="", answer="A", points=["p"], question="Q")
    me.check = lambda *_: Verdict(sentences=[SentenceCheck(sentence="x", grounded=True, quote="x")], form_ok=True, form_reason="")

    # 고르기: 노트를 번갈아 a1, b1 → a2는 a1 옆이라 건너뜀 → a3. 이름표는 안 낸 개념 먼저, 이번 차례에 안 쓴 것 먼저
    assert list(pick_chunks(chunks, index, {})) == [("a1", "점수"), ("b1", "GRU"), ("a3", "XOR 게이트")]
    assert list(pick_chunks(chunks, index, {"a1": "2026-12-01"})) == [("a2", "점수"), ("b1", "GRU")]  # a2의 앞뒤 a1·a3은 건너뜀

    # 만들기 (하나씩): a1(점수 → 개념 아님) → b1 → a3. 질문 출처 = 출제 조각, thread 끝 = 조각 번호
    db.reset()
    conn = db.connect(test=True)
    db.setup(conn)
    meter = Meter(None)
    near = lambda t: near_chunks(chunks, t)  # noqa: E731
    app = build_graph(lambda q: [], [], meter, conn, test=True, candidates=near)
    made = generate_batch(2, app, conn, meter, chunks, workers=1)
    assert [(r["concept"], r["result"]) for r in made] == [("점수", "개념 아님"), ("GRU", "대기"), ("XOR 게이트", "대기")], made
    assert skipped == ["점수"] and made[1]["thread"].endswith("#3")
    assert [r[0] for r in conn.execute("SELECT sources FROM questions ORDER BY id").fetchall()] == ["b1", "a3"]
    again = generate_batch(1, app, conn, meter, chunks, workers=1)  # 대기 b1·a3은 뒤로, 점수가 빠져 a1 이름표는 퍼셉트론
    assert [(r["concept"], r["result"]) for r in again] == [("퍼셉트론", "대기")], again
    ops = summary(conn, [r["thread"] for r in made + again])
    assert (ops["runs"], ops["made"], ops["cost_per_question"]) == (4, 3, 0.0), ops

    # 다른 날 다시 켜서 검토: GRU 승인, XOR 게이트 반려 → 승인한 것만 목차 날짜
    conn.close()
    conn = db.connect(test=True)
    app = build_graph(lambda q: [], [], None, conn, test=True)
    first, second = [q["qid"] for q in pending(conn)][:2]
    review(first, True, "", app, conn)
    review(second, False, "너무 쉬움", app, conn)
    assert [q["concept"] for q in pending(conn)] == ["퍼셉트론"] and asked == ["GRU"]
    assert conn.execute("SELECT status, reason FROM questions WHERE id = %s", (second,)).fetchone() == ("반려", "너무 쉬움")
    conn.close()

    # 병렬: 3개 동시에 → 결과는 하나씩과 같고, 호출 기록은 실행마다 따로 (생성이 개념 글자 수만큼 토큰을 쓴다고 치고)
    db.reset()
    index.update({"점수": "-", "GRU": "-"})
    usage = lambda n: SimpleNamespace(input_tokens=n, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)  # noqa: E731
    meter = Meter(SimpleNamespace(messages=SimpleNamespace(parse=lambda **kw: SimpleNamespace(usage=usage(kw["n"])))))

    def slow_generate(concept, chunks, examples, client, **_):
        client.messages.parse(model="claude-haiku-5-5", n=len(concept))
        time.sleep(0.1)  # 실행이 겹치게
        return Question(form="설명", other="", answer="A", points=["p"], question="Q")

    me.generate = slow_generate
    conn = db.connect(test=True)
    db.setup(conn)
    app = build_graph(lambda q: [], [], meter, conn, test=True, candidates=near)
    par = generate_batch(5, app, conn, meter, chunks, workers=3)
    assert sorted((r["concept"], r["result"]) for r in par) == [("GRU", "대기"), ("XOR 게이트", "대기"), ("점수", "개념 아님")], par
    assert dict(conn.execute("SELECT concept, input_tokens FROM runs WHERE result = '대기'").fetchall()) == {"GRU": 3, "XOR 게이트": 7}
    conn.close()

    # 저장된 입력 (#68): bundles를 주면 검색 판단 없이 바로 생성 → 검사 → 저장. 판단이 불리면 기록돼서 실패
    judged = []
    me.judge = lambda concept, *_: judged.append(concept)
    me.generate = lambda *_, **__: Question(form="설명", other="", answer="A", points=["p"], question="Q")
    conn = db.connect(test=True)
    app = build_graph(lambda q: [], [], Meter(None), conn, test=True, candidates=near)
    out = ask(app, "GRU", "frozen#3", {}, "b1", given={"chunks": [chunks[3]], "bundles": [["b1"]], "page": ""})
    assert judged == [] and "__interrupt__" in out and out["question"]["question"] == "Q", (judged, out)
    conn.close()
    db.reset()
    for k, v in real.items():
        setattr(me, k, v)


if __name__ == "__main__":
    # 주말 명령: uv run --env-file .env python -m chagok.graph [make|review] [개수]
    #           make [개수, 기본 5]: 문제 만들기만 (자동 실행용, #78)
    #           review [개수, 기본 전부]: 대기 문제 검토만
    #           명령 없이 [개수, 기본 5]: 만들고 바로 검토
    #           --test: 자체 시험만 (API 없이, 시험용 브랜치)
    import sys

    self_test()
    if "--test" in sys.argv:
        print("OK")
        sys.exit()
    args = sys.argv[1:]
    cmd = args.pop(0) if args and args[0] in ("make", "review") else ""
    n = int(args[0]) if args else (0 if cmd == "review" else 5)
    if cmd != "review":
        make_week(n)
    if cmd != "make":
        review_week(n)
