"""주말 흐름 (LangGraph): 조각 고르기 → 검색 → 검색 루프 → 생성 → 근거 루프 → 저장 → 내 검토에서 멈춤.
두 루프는 다시 하기 최대 2번이고, 내 검토는 흐름이 멈춰 내 승인을 기다리는 곳이자 승인율이 측정되는 곳이다.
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
from chagok.generate_judge import MAX_RETRIES as CHECK_RETRIES
from chagok.generate_judge import check, feedback
from chagok.generate import Question, generate
from chagok.grade import REASONS
from chagok.ops import Meter, record_run, summary
from chagok.retrieve_judge import MAX_RETRIES as RETRIEVE_RETRIES
from chagok.retrieve_judge import judge
from chagok.store import same_chunk
from chagok.wiki import (
    SKIP,
    load_index,
    mark_asked,
    mark_skipped,
    page_path,
    page_sources,
    wiki_page,
)

WORKERS = 4  # 동시에 만드는 문제 수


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
    """출제 조각과 같은 노트 내 앞뒤 조각을 반환한다."""
    # target에 해당하는 조각의 인덱스 찾기
    i = next(n for n, ch in enumerate(chunks) if ch["id"] == target)
    return [
        chunks[j]
        for j in (i - 1, i, i + 1)  # i 앞뒤 조각 순회
        if 0 <= j < len(chunks)
        and chunks[j]["file"] == chunks[i]["file"]  # 범위 내 + 같은 노트만 포함
    ]


def last_asked(conn: psycopg.Connection, chunks: list[dict]) -> dict[str, str]:
    """DB의 승인·대기 문제로 {조각 id: 마지막으로 문제 낸 날}을 만든다. 한 번도 안 낸 조각은 키가 없다.
    pick_chunks()가 안 낸 조각과 오래된 조각부터 골고루 출제하도록 정렬할 때 쓰인다.
    """
    rows = conn.execute(
        "SELECT sources, created FROM questions WHERE status IN ('승인', '대기')"
    ).fetchall()
    last = {}

    for sources, created in rows:
        past_ids = [s for s in (sources or "").split("\n") if s]  # 과거 출제한 출처들
        for ch in chunks:
            # 과거 출제 조각과 맞물리면 더 최근 날짜로 기록
            if same_chunk(ch["id"], past_ids):
                last[ch["id"]] = max(last.get(ch["id"], ""), created)
    return last


def concept_sources(index: dict[str, str]) -> dict[str, list[str]]:
    """출제 가능한 {개념: [위키 출처 조각 id]} 딕셔너리를 반환한다.
    목차 날짜 칸이 "x"(개념 아님 표시)로 제외된 항목과 실제 페이지 파일이 없는 항목은 뺀다.
    """
    return {
        n: page_sources(n)
        for n in index
        if index[n] != SKIP and page_path(n).exists()
    }


def bundle_concepts(chunks: list[dict], concept: str) -> list[str]:
    """현재 조각 묶음에 붙은 다른 개념 목록을 반환한다 ('차이' 형식의 비교 개념 후보)."""
    return [
        n
        for n, src in concept_sources(load_index()).items()
        if n != concept and any(same_chunk(ch["id"], src) for ch in chunks)
    ]


def pick_chunks(
    chunks: list[dict], index: dict[str, str], last: dict[str, str]
) -> Iterator[tuple[str, str]]:
    """출제할 (조각 id, 개념) 쌍을 한 번도 안 낸 조각 -> 오래된 조각 순으로 내어준다.
    last는 last_asked()가 반환한 {조각 id: 마지막 출제 날짜} 딕셔너리다.
    """

    sources = concept_sources(index)
    concepts = {}
    for ch in chunks:
        # 이 조각에서 문제 낼 수 있는 개념 이름들만 모음
        names = [n for n, src in sources.items() if same_chunk(ch["id"], src)]
        if names:
            concepts[ch["id"]] = names

    # 출제 날짜가 같을 때 노트 원래 순서대로 정렬하기 위해 {조각 id: 인덱스} 저장
    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    # 출제 가능한 개념이 연결된 조각만 후보로 추림
    cands = [ch for ch in chunks if ch["id"] in concepts]

    # 같은 날짜끼리 한 노트만 몰리지 않고 번갈아 나오게 하려고 (날짜, 노트)별 순번(0, 1, 2...)을 기록
    nth, seen = {}, {}
    for ch in cands:
        key = (last.get(ch["id"], ""), ch["file"])
        nth[ch["id"]] = seen.get(key, 0)
        seen[key] = nth[ch["id"]] + 1

    # 1순위: 안 낸/오래된 날짜 → 2순위: 노트별 순번(노트 번갈아 출제) → 3순위: 노트 원래 순서
    cands.sort(key=lambda ch: (last.get(ch["id"], ""), nth[ch["id"]], pos[ch["id"]]))

    # 이번 차례에 이미 쓴 개념 이름(used)과, 이미 고른 조각의 앞뒤라 건너뛸 조각(blocked)
    blocked, used = set(), set()
    for ch in cands:
        if ch["id"] in blocked:
            continue
        # 이 조각의 근거 묶음에 함께 딸려 올 이웃 조각들은 중복 출제 막기 위해 차단
        blocked |= {c["id"] for c in near_chunks(chunks, ch["id"])}
        # 1순위: 아직 안 뽑은 개념(n in used가 False) → 2순위: 가장 오래전에 낸 개념
        label = min(concepts[ch["id"]], key=lambda n: (n in used, index[n]))
        used.add(label)
        yield ch["id"], label


# 2. 그래프 ──────────────────────────────────────────────


def related_questions(
    conn: psycopg.Connection, chunks: list[dict], limit: int = 10
) -> list[str]:
    """조각들과 출처가 겹치는 과거 출제 문제(승인·대기)를 최신순으로 최대 limit개 반환한다.
    generate()의 <previous_questions>에 넣어 중복 출제를 피하는 용도다.
    """
    ids = [ch["id"] for ch in chunks]
    rows = conn.execute(
        "SELECT question, sources FROM questions WHERE status IN ('승인', '대기') ORDER BY id DESC"
    ).fetchall()
    # DB 출처(줄바꿈 구분) 중 현재 조각 id와 같거나 상·하위 관계인 질문만 필터링
    found = [
        q
        for q, sources in rows
        if any(
            same_chunk(i, [s for s in (sources or "").split("\n") if s]) for i in ids
        )
    ]

    return found[:limit]


def focus_chunks(state: State) -> list[dict]:
    """후보 조각 중 판단 AI가 최종 묶음으로 고른 조각들만 추려 반환한다.
    생성·검사·저장이 모두 이 조각만 근거이자 출처로 쓴다.
    """
    # judge()가 출제 조각(target)이 든 묶음 1개만 남기므로 항상 첫 번째 묶음([0])을 사용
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
    """문제 생성·검토 흐름(검색 → 판단 → 생성 → 검사 → 저장 → 검토)의 LangGraph를 조립해 반환한다.

    - find: 재검색 시 사용하는 검색 함수
    - examples: 생성 프롬프트에 넣을 승인 예시 목록
    - client: LLM 호출용 클라이언트 (운영 지표 기록용 Meter로 감싼 객체)
    - conn: questions 표를 읽고 쓰는 앱 DB 연결
    - test: True면 LangGraph 체크포인터를 시험용 Neon 브랜치에 연결 (검토에서 멈춘 흐름을 DB에 저장해 나중에 이어감)
    - candidates: 검색할 때마다 출제 조각(target) 기준의 기본 후보를 가져오는 함수 (보통 near_chunks).
      다시 찾으면 여기에 find 결과를 더한다

    참고: DB 저장(save)을 review 노드 앞에 두는 이유는 review 재개 시 노드가 처음부터 다시 실행되어 중복 저장되는 것을 막기 위함이다.
    """

    def search(s: State) -> dict:
        """검색 노드: 출제 조각과 앞뒤 조각을 후보로 삼고, 다시 찾는 중이면 새 검색 결과를 더해 State의 chunks에 담는다."""
        pool = candidates(s["target"])  # 기본 후보군 (출제 조각 + 앞뒤 조각)
        if s.get(
            "search_tries"
        ):  # 재검색 시에만 기존 후보군에 없는 새 검색 결과를 추가
            ids = {ch["id"] for ch in pool}
            pool = pool + [ch for ch in find(s["query"]) if ch["id"] not in ids]
        return {"chunks": pool}

    def judge_(s: State) -> dict:
        """검색 루프 판단 노드: 후보 조각이 문제를 만들기에 충분한지 판단해 다음 갈 곳을 State에 남긴다.
        충분 → bundles 저장 / 개념 아님 → 목차에서 제외 후 끝 / 부족 → 시도가 남으면 새 검색어로 다시 찾고, 끝났으면 "노트 부족"으로 끝낸다.
        """
        j = judge(s["concept"], s["chunks"], client, s["target"])
        # 재검색 전 첫 번째 판단의 정밀도만 기록
        first = {} if "precision" in s else {"precision": j.precision}
        if not j.is_concept:  # 독립된 개념이 아니면 위키 목차에서 제외("x") 후 종료
            mark_skipped(s["concept"])
            return {**first, "enough": False, "result": "개념 아님"}
        if j.enough:  # 내용이 충분하면 확정된 묶음(bundles)과 함께 생성 단계로 이동
            return {**first, "enough": True, "bundles": j.bundles}
        tries = s.get("search_tries", 0)
        if tries >= RETRIEVE_RETRIES:  # 재검색 횟수 한도 초과 시 종료
            return {**first, "enough": False, "result": "노트 부족"}
        # 기회 남음: 시도 횟수 +1, AI가 제안한 새 검색어(없으면 기존 개념명)로 재검색
        return {
            **first,
            "enough": False,
            "search_tries": tries + 1,
            "query": j.new_query.strip() or s["concept"],
        }

    def generate_(s: State) -> dict:
        """검사 탈락 이유(feedback)·위키 페이지·지난 질문을 넣어 문제를 만들고, State의 question 칸만 갈아 끼운다."""
        q = generate(
            s["concept"],
            focus_chunks(s),
            examples,
            client,
            feedback=s.get("feedback", ""),
            page=s.get("page", ""),
            avoid=related_questions(conn, focus_chunks(s)),
            concepts=bundle_concepts(focus_chunks(s), s["concept"]),
        )
        return {
            "question": q.model_dump()
        }  # State는 DB에 저장되니 객체 대신 딕셔너리로

    def check_(s: State) -> dict:
        """근거 루프 검사 노드: 만든 문제가 근거·형식을 통과하는지 본다.
        통과 → passed / 탈락 → 시도가 남으면 탈락 이유(feedback)를 담아 다시 만들고, 끝났으면 "버림"으로 끝낸다.
        """
        v = check(
            Question(**s["question"]),
            focus_chunks(s),
            client,
            bundle_concepts(focus_chunks(s), s["concept"]),
        )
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
        """만든 문제를 DB에 "대기"로 저장한다 (출처 = 근거 조각 id). 문제 번호(qid)를 State에 남긴다."""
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
        """내 검토에서 멈추고(interrupt), 승인·반려를 받아 DB를 갱신한다. 승인일 때만 목차의 마지막 출제일을 올린다."""
        decision = interrupt(
            {"qid": s["qid"], "concept": s["concept"], **s["question"]}
        )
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
    graph.add_edge(START, "search")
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


def ask(graph, concept: str, thread: str, metadata: dict, target: str) -> dict:
    """조각 하나로 그래프를 돌린다 (검토 직전에 멈춤)."""
    return graph.invoke(
        {"concept": concept, "page": wiki_page(concept), "thread": thread, "query": concept, "target": target},
        {"configurable": {"thread_id": thread}, "run_name": concept, "metadata": {**metadata, "thread": thread}},
    )


def run_parallel(jobs: Iterator, work: Callable, done: Callable[[], bool], workers: int = WORKERS) -> None:
    """done()이 참이 될 때까지 workers개 스레드가 jobs에서 작업을 중복 없이 꺼내 work()를 병렬 실행한다.
    이미 돌고 있던 작업은 끝까지 가서 결과가 목표보다 조금 더 많을 수 있다.
    """

    lock = threading.Lock()

    def loop():
        while True:
            with lock:  # 여러 스레드가 같은 작업을 중복으로 꺼내지 않도록 잠금
                job = None if done() else next(jobs, None)
            if job is None:
                return
            work(job)

    # 최대 workers개의 스레드 풀을 열고, 모든 작업이 끝나면 자동으로 정리
    with ThreadPoolExecutor(workers) as pool:
        for f in [pool.submit(loop) for _ in range(workers)]:
            f.result()  # 한 스레드에서 에러가 나면 그대로 다시 던짐


def generate_batch(
    count: int, graph, conn: psycopg.Connection, meter: Meter, chunks: list[dict], workers: int = WORKERS
) -> list[dict]:
    """검토 대기 문제가 count개가 될 때까지 병렬로 문제를 생성하고(실패 시 다음 조각 진행), 실행 지표를 runs에 기록해 결과 목록을 반환한다."""

    index = load_index()
    pos = {ch["id"]: i for i, ch in enumerate(chunks)}
    results = []

    def work(job):
        """조각 하나에 대해 그래프를 실행하고 결과를 runs 표와 results에 기록한다."""
        target, label = job
        meter.start()  # 현재 스레드의 Claude 호출 기록 초기화
        start = time.time()
        thread = f"{label}#{date.today().isoformat()}#{pos[target]}"  # 개념명#날짜#조각인덱스
        out = ask(graph, label, thread, {"concept": label}, target)
        # review 노드의 interrupt에서 멈췄으면 "대기", 아니면 종료 사유(개념 아님·노트 부족 등)
        result = "대기" if "__interrupt__" in out else out["result"]
        record_run(conn, thread, label, result, out, meter.calls, time.time() - start)
        results.append({"concept": label, "result": result, "thread": thread})

    jobs = pick_chunks(chunks, index, last_asked(conn, chunks))
    run_parallel(jobs, work, lambda: sum(r["result"] == "대기" for r in results) >= count, workers)
    return results


# 4. 검토 ────────────────────────────────────────────────


def pending(conn: psycopg.Connection) -> list[dict]:
    """검토 대기 중인 문제를 오래된 순(id 오름차순)으로 조회한다."""
    rows = conn.execute(
        "SELECT id, concept, question, answer, points FROM questions WHERE status = '대기' ORDER BY id"
    ).fetchall()
    return [{"qid": r[0], "concept": r[1], "question": r[2], "answer": r[3], "points": r[4].split(" / ")} for r in rows]


def review(qid: int, ok: bool, reason: str, graph, conn: psycopg.Connection) -> None:
    """interrupt로 멈춘 문제의 thread를 찾아 승인/반려 결과로 그래프를 재개한다."""
    thread = conn.execute("SELECT thread FROM questions WHERE id = %s", (qid,)).fetchone()[0]
    graph.invoke(Command(resume={"ok": ok, "reason": reason}), {"configurable": {"thread_id": thread}})


def make_week(count: int) -> None:
    """[주말 명령 1] 검토 대기 문제가 count개가 될 때까지 부족한 만큼 병렬 생성하고 운영 지표를 출력한다."""
    from chagok.generate import load_examples
    from chagok.retrieve import make_find

    conn = db.connect()
    db.setup(conn)
    client = Meter(anthropic.Anthropic())  # 스레드별 토큰·비용 측정 래퍼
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
    """[주말 명령 2] 대기 문제를 터미널에서 하나씩 승인(a)/반려(r)/보류(s)한다. count가 0이면 전체 검토."""
    conn = db.connect()
    graph = build_graph(lambda q: [], [], Meter(anthropic.Anthropic()), conn)  # 재개 전용 (검색·생성 미사용)
    todo = pending(conn)[: count or None]
    for i, q in enumerate(todo, start=1):
        print(f"\n[{i}/{len(todo)}] {q['concept']}\n질문: {q['question']}\n모범 답안: {q['answer']}\n채점 포인트: {' / '.join(q['points'])}")
        answer = ""
        while answer not in ("a", "r", "s"):
            answer = input("승인(a) / 반려(r) / 나중에(s)? ").strip().lower()
        if answer == "s":
            continue
        reason = ""
        if answer == "r":  # 반려 사유 포맷: "사유 — 한 줄 상세"
            pick = input("반려 사유: " + "  ".join(f"{n} {r}" for n, r in enumerate(REASONS, start=1)) + " → ").strip()
            reason = REASONS[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(REASONS) else "기타"
            detail = input("  한 줄: ").strip()
            if detail:
                reason = f"{reason} — {detail}"
        review(q["qid"], answer == "a", reason, graph, conn)

    approved = conn.execute("SELECT COUNT(*) FROM questions WHERE status = '승인' AND sent IS NULL").fetchone()[0]
    print(f"\n검토 끝. 보낼 승인 문제 {approved}개, 다음 검토로 넘긴 대기 {len(pending(conn))}개")


def self_test() -> None:
    """가짜 AI·위키와 테스트 DB로 전체 흐름(선정→생성→재접속 검토→병렬 실행)을 검증한다."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from chagok.generate_judge import SentenceCheck, Verdict
    from chagok.retrieve_judge import ChunkJudge, Judgment

    me = sys.modules[__name__]
    real = {k: getattr(me, k) for k in ("judge", "generate", "check", "mark_asked", "mark_skipped", "load_index", "page_sources", "page_path")}

    # 0. 픽스처: a.md(a1~a3), b.md(b1~b2). "점수"=개념 아님, "패딩"=이미 제외("x")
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

    # 1. 조각 선정: 노트 번갈아 가며 선택하고, 이미 뽑힌 조각의 인접 조각은 건너뜀
    assert list(pick_chunks(chunks, index, {})) == [("a1", "점수"), ("b1", "GRU"), ("a3", "XOR 게이트")]
    assert list(pick_chunks(chunks, index, {"a1": "2026-12-01"})) == [("a2", "점수"), ("b1", "GRU")]

    # 2. 순차 생성: "점수"(개념 아님) 제외 → b1, a3 생성 → 재실행 시 a1의 다음 개념 "퍼셉트론" 생성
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
    again = generate_batch(1, app, conn, meter, chunks, workers=1)
    assert [(r["concept"], r["result"]) for r in again] == [("퍼셉트론", "대기")], again
    ops = summary(conn, [r["thread"] for r in made + again])
    assert (ops["runs"], ops["made"], ops["cost_per_question"]) == (4, 3, 0.0), ops

    # 3. 재접속 후 검토: 승인한 문제만 위키 목차에 날짜 기록
    conn.close()
    conn = db.connect(test=True)
    app = build_graph(lambda q: [], [], None, conn, test=True)
    first, second = [q["qid"] for q in pending(conn)][:2]
    review(first, True, "", app, conn)
    review(second, False, "너무 쉬움", app, conn)
    assert [q["concept"] for q in pending(conn)] == ["퍼셉트론"] and asked == ["GRU"]
    assert conn.execute("SELECT status, reason FROM questions WHERE id = %s", (second,)).fetchone() == ("반려", "너무 쉬움")
    conn.close()

    # 4. 병렬 실행: 동시 실행 시에도 결과는 동일하고 스레드별 토큰 집계가 섞이지 않음 검증
    db.reset()
    index.update({"점수": "-", "GRU": "-"})
    usage = lambda n: SimpleNamespace(input_tokens=n, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)  # noqa: E731
    meter = Meter(SimpleNamespace(messages=SimpleNamespace(parse=lambda **kw: SimpleNamespace(usage=usage(kw["n"])))))

    def slow_generate(concept, chunks, examples, client, **_):
        client.messages.parse(model="claude-haiku-5-5", n=len(concept))
        time.sleep(0.1)  # 스레드 실행 겹침 유도
        return Question(form="설명", other="", answer="A", points=["p"], question="Q")

    me.generate = slow_generate
    conn = db.connect(test=True)
    db.setup(conn)
    app = build_graph(lambda q: [], [], meter, conn, test=True, candidates=near)
    par = generate_batch(5, app, conn, meter, chunks, workers=3)
    assert sorted((r["concept"], r["result"]) for r in par) == [("GRU", "대기"), ("XOR 게이트", "대기"), ("점수", "개념 아님")], par
    assert dict(conn.execute("SELECT concept, input_tokens FROM runs WHERE result = '대기'").fetchall()) == {"GRU": 3, "XOR 게이트": 7}
    conn.close()
    db.reset()
    for k, v in real.items():  # 모킹한 모듈 속성 원복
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
