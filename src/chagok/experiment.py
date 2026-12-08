"""실험 스크립트: 설정 → 실행 → 점수 계산 → 보고서 한 줄을 명령 하나로.

흐름
    experiments/exp-000.json
      │ load_config      설정 읽기 (빠진 값은 DEFAULTS = 지금 처음 값)
      │ apply            모듈 상수 바꿔 끼우기 (생성·검사·검색 판단·채점 모델, 위키 켜기/끄기)
      │ search_scores    평가셋 개념으로 검색 점수 (Recall@1·3, MRR, 설정의 top_k·rerank_keep·ef_search로)
      │ run              평가셋 개념마다 그래프 실행 → 문제 (Neon 시험용 브랜치: 진짜 검토 목록·위키 목차는 안 건드림)
      │ grade_made       만든 문제를 채점 AI로 → 추정 승인율
      │ scores           지표 모으기
      ▼
    reports/experiments.md   보고서 표에 한 줄 추가 (결론 칸은 직접)

규칙 (기획서 "실험 방법")
    - 한 번에 하나만 바꾸고, 바꿀 때마다 보고서 표에 한 줄
    - 같은 조건: 평가셋(eval/concepts.csv 개념 50개 = 쉬운 c01~c30 25개 + 어려운 c31~c55 25개)·설정 파일 고정
    - 랜덤 시드는 고정할 수 없음 (Haiku 5.5는 temperature를 바꿀 수 없음) → 기준선은 두 번 돌려 흔들림 폭을 본다
    - 보고서 양식: 실험 번호 | 바꾼 것 | 추정 승인율 | 달라진 다른 지표 | 문제당 비용 | 걸린 시간 | 결론
"""

import json  # 설정 파일
import time  # 실행마다 걸린 시간
from pathlib import Path  # 설정·보고서 경로

import chagok.check
import chagok.generate
import chagok.grade
import chagok.retrieve
import chagok.graph as graph_mod  # ask·focus_chunks (조각 묶음마다 실행)
import chagok.wiki
from chagok.generate import EXAMPLES
from chagok.grade import grade, load_labeled, pick_shots
from chagok.wiki import key_points
from chagok.ops import PRICES, record_run
from chagok.search import first_hit_rank, is_hit
from chagok.store import ROOT

REPORT = ROOT / "reports" / "experiments.md"

# 지금 처음 값 (CLAUDE.md "단계별 값"). 설정 파일에 없는 값은 이걸 쓴다
DEFAULTS = {
    "name": "exp-000",
    "changed": "기준선",
    "gen_model": "claude-haiku-5-5",
    "check_model": "claude-haiku-5-5",
    "retrieve_model": "claude-haiku-5-5",
    "grade_model": "claude-haiku-5-5",
    "top_k": 10,
    "rerank_keep": 3,
    "ef_search": 64,
    "wiki_on": True,
    "workers": 1,  # 동시에 만드는 문제 수 (#60). 1 = 하나씩 (exp-017까지와 같음)
}


def load_config(path: Path) -> dict:
    """설정 파일(JSON) → DEFAULTS에 덮어쓴 dict. DEFAULTS에 없는 키가 있으면 오타일 수 있으니 멈춘다."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(cfg) - set(DEFAULTS)
    assert not unknown, f"모르는 설정: {unknown}"
    return {**DEFAULTS, **cfg}


def apply(cfg: dict) -> None:
    """설정을 각 모듈 상수에 바꿔 끼운다. 함수 안에서 상수를 읽는 곳만 이렇게 바꿀 수 있다.

    - generate.MODEL, check.CHECK_MODEL, retrieve.RETRIEVE_MODEL, grade.GRADE_MODEL, wiki.WIKI_ON
    - top_k·rerank_keep은 상수가 아니라 find를 만들 때 직접 넘긴다 (search·rerank의 기본값은
      함수를 정의할 때 정해져서, 상수를 나중에 바꿔도 안 바뀜)
    - ef_search는 FAISS 인덱스를 불러온 뒤 index.hnsw.efSearch에 넣는다
    - 가격표(ops.PRICES)에 없는 모델이면 비용 계산에서 멈추니 미리 확인
    """
    chagok.generate.MODEL = cfg["gen_model"]
    chagok.check.CHECK_MODEL = cfg["check_model"]
    chagok.retrieve.RETRIEVE_MODEL = cfg["retrieve_model"]
    chagok.grade.GRADE_MODEL = cfg["grade_model"]
    chagok.wiki.WIKI_ON = cfg["wiki_on"]
    for key in ("gen_model", "check_model", "retrieve_model", "grade_model"):
        assert cfg[key] in PRICES, f"가격표(ops.PRICES)에 없는 모델: {cfg[key]}"


def search_scores(concepts: list[dict], find) -> dict:
    """평가셋 개념마다 find(개념) → 조각 → 정답 조각이 몇 등인지 (search.first_hit_rank).

    출력: {"recall@1": ..., "recall@3": ..., "mrr": ...}
    - 전체 노트로 잰다 (실제로 문제를 만들 때와 같은 조건). search.py의 평가(노트 16개 고정)와는 다른 숫자
    """
    ranks = [first_hit_rank([ch["id"] for ch in find(c["concept"])], c["answers"].split(";")) for c in concepts]
    n = len(ranks)
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        "recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def run(cfg: dict, concepts: list[dict], graph, conn, meter, questions: int | None = None) -> list[dict]:
    """평가셋 개념마다 graph.ask로 돌린다 (generate_batch와 같지만 개념을 목차가 아니라 평가셋에서).

    - 개념 하나 = 실행 하나 (thread = f"{cfg['name']}#{개념}"), 출제 조각 = 평가셋 정답 조각 (#60). 실행마다 시간·호출 기록
    - cfg["workers"]개를 동시에 (graph.run_parallel)
    - questions: 만든 문제("대기")가 이만큼 모이면 멈춤 (실험끼리 채점 수를 같게). 동시에 돌던 게 넘치면 뒤는 버림
    - 출력: 실행마다 [{"concept", "thread", "result", "question"(대기일 때 dict), "chunks"(근거 조각), "precision", "verdict"}, ...]
    """
    results = []

    def work(c):
        concept = c["concept"]
        meter.start()
        start = time.time()
        for thread, out in graph_mod.ask(graph, concept, f"{cfg['name']}#{concept}", {"experiment": cfg["name"]}, c.get("target", "")):
            result = "대기" if "__interrupt__" in out else out["result"]
            record_run(conn, thread, concept, result, out, meter.calls, time.time() - start)
            results.append({
                "concept": concept,
                "thread": thread,
                "result": result,
                "question": out.get("question") if result == "대기" else None,
                "chunks": graph_mod.focus_chunks(out) if out.get("bundles") else out.get("chunks", []),  # 채점에 넘길 근거 조각
                "precision": out.get("precision"),
                "verdict": out.get("verdict"),
            })
            print(f"  {concept}: {result}", flush=True)

    made = lambda: sum(r["result"] == "대기" for r in results)
    graph_mod.run_parallel(iter(concepts), work, lambda: bool(questions) and made() >= questions, cfg["workers"])
    if questions:  # 넘친 대기는 버림 (실험끼리 채점 수를 같게)
        n, kept = 0, []
        for r in results:
            n += r["result"] == "대기"
            if r["result"] != "대기" or n <= questions:
                kept.append(r)
        results = kept
    return results


def grade_made(results: list[dict], client) -> list:
    """대기로 끝난(=만든) 문제마다 grade.grade → Grade 목록. 출처 조각은 results의 chunks를 그대로.
    판정 예시는 eval/review_examples.md에서 같은 개념을 빼고 (grade.pick_shots)."""
    labeled = load_labeled(EXAMPLES)
    return [
        grade({"concept": r["concept"], **r["question"]}, r["chunks"], [], client, pick_shots(labeled, r["concept"]), key_points(r["concept"]))
        for r in results
        if r["result"] == "대기"
    ]


def scores(results: list[dict], grades: list, ops_summary: dict, search: dict) -> dict:
    """지표 모으기.

    출력: {
        "approval": 추정 승인율 (채점 AI가 승인한 비율, 만든 문제 중),
        "approved": 채점 AI가 승인한 수, "made": 만든 문제 수, "concepts": 전체 개념 수,
        "precision": 문맥 정밀도 평균 (검색 판단),
        "grounded_rate": 근거 통과율, "clear_rate": 명확함 통과율 (마지막 검사 기준),
        "regenerate_rate", "research_rate", "cost_per_question", "seconds_per_question" (ops.summary),
        "recall@1", "recall@3", "mrr" (search_scores),
    }
    """
    made = sum(r["result"] == "대기" for r in results)
    approved = sum(g.decision == "승인" for g in grades)
    precisions = [r["precision"] for r in results if r["precision"] is not None]
    verdicts = [r["verdict"] for r in results if r["verdict"]]
    return {
        "approval": approved / made if made else 0.0,
        "approved": approved,
        "made": made,
        "concepts": len({r["concept"] for r in results}),
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "grounded_rate": sum(all(x["grounded"] for x in v["sentences"]) for v in verdicts) / len(verdicts) if verdicts else 0.0,
        "clear_rate": sum(v["clear"] for v in verdicts) / len(verdicts) if verdicts else 0.0,
        "regenerate_rate": ops_summary["regenerate_rate"] or 0.0,
        "research_rate": ops_summary["research_rate"] or 0.0,
        "cost_per_question": ops_summary["cost_per_question"] or 0.0,
        "seconds_per_question": ops_summary["seconds_per_question"] or 0.0,
        "input_tokens_per_question": ops_summary["input_tokens_per_question"] or 0.0,
        "cache_read_rate": ops_summary["cache_read_rate"] or 0.0,  # 캐시에서 읽은 입력 비율 (#58)
        "cache_saving": ops_summary["cache_saving"] or 0.0,  # 같은 실행 기준 캐시 절감률 (#58)
        **search,
    }


def report_line(cfg: dict, s: dict) -> str:
    """보고서 한 줄. 결론 칸은 비워 두고 직접 쓴다.

    | exp-000 | 기준선 | 0.75 (21/28) | R@1 0.97 · 정밀도 0.63 · 근거 1.00 · 다시 만듦 0.10 | $0.0028 | 17초 |  |
    캐시를 쓰면 (#58) 달라진 다른 지표 칸 끝에 "캐시 읽음 0.34 · 캐시 절감 14%"
    """
    cache = (
        f" · 캐시 읽음 {s['cache_read_rate']:.2f} · 캐시 절감 {s['cache_saving']:.0%}"
        if s.get("cache_read_rate")
        else ""
    )
    return (
        f"| {cfg['name']} | {cfg['changed']} "
        f"| {s['approval']:.2f} ({s['approved']}/{s['made']}) "
        f"| R@1 {s['recall@1']:.2f} · 정밀도 {s['precision']:.2f} · 근거 {s['grounded_rate']:.2f}"
        f" · 다시 만듦 {s['regenerate_rate']:.2f} · 입력 토큰 {s['input_tokens_per_question']:,.0f} · 조각 {s['chunks']}개{cache} "
        f"| ${s['cost_per_question']:.4f} | {s['seconds_per_question']:.0f}초"
        + (f" · 실제 {s['wall_per_question']:.0f}초" if s.get("wall_per_question") else "")
        + " |  |"
    )


def append_report(line: str) -> None:
    """reports/experiments.md 표 끝에 한 줄. 파일이 없으면 머리줄부터 만든다."""
    if not REPORT.exists():
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(
            "# 실험 보고서\n\n"
            "| 실험 번호 | 바꾼 것 | 추정 승인율 | 달라진 다른 지표 | 문제당 비용 | 걸린 시간 | 결론 |\n"
            "|---|---|---|---|---|---|---|\n",
            encoding="utf-8",
        )
    with open(REPORT, "a", encoding="utf-8") as f:  # "a": 지난 실험 줄은 그대로 두고 끝에 이어 쓰기
        f.write(line + "\n")


if __name__ == "__main__":
    # 실행: uv run --env-file .env python -m chagok.experiment experiments/exp-000.json [--limit N]
    #       --limit N: 개념 N개만 빠르게 돌려 보기 (보고서에는 안 남김). 쉬운·어려운 개념이 섞이게 고르게 띄워서 고름
    #       --questions N: 문제 N개가 모이면 멈춤 (보고서에는 안 남김). 쉬운·어려운 개념을 번갈아 매번 같은 순서로
    import csv
    import sys
    import tempfile

    import anthropic
    from kiwipiepy import Kiwi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from chagok.generate import EXAMPLES, load_examples
    from chagok.ops import Meter, summary
    from chagok.search import RERANK_MAX_LEN, RERANK_MODEL, load_store, rerank, search
    from chagok.store import EMBED_MODEL

    # 1. API 없이: 설정 오타, 보고서 한 줄 모양
    tmp = Path(tempfile.mkdtemp())
    (tmp / "typo.json").write_text(json.dumps({"wiki_onn": False}), encoding="utf-8")
    try:
        load_config(tmp / "typo.json")
        raise SystemExit("설정 오타를 못 잡음")
    except AssertionError:
        pass
    line = report_line(DEFAULTS, {"approval": 0.75, "approved": 21, "made": 28, "recall@1": 0.97, "precision": 0.63,
                                  "grounded_rate": 1.0, "regenerate_rate": 0.1, "cost_per_question": 0.0028,
                                  "seconds_per_question": 17.2, "input_tokens_per_question": 21000, "chunks": 109})
    assert line.count("|") == 8, line  # 칸 7개

    # 2. 설정
    cfg = load_config(Path(sys.argv[1]))
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    questions = int(sys.argv[sys.argv.index("--questions") + 1]) if "--questions" in sys.argv else None
    apply(cfg)
    with open(ROOT / "eval" / "concepts.csv", encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    if limit:
        concepts = concepts[:: max(1, len(concepts) // limit)][:limit]
    elif questions:  # 쉬운(앞 절반)·어려운(뒤 절반) 번갈아
        half = len(concepts) // 2
        concepts = [c for pair in zip(concepts[:half], concepts[half:]) for c in pair] + concepts[2 * half:]
    print(f"{cfg['name']} · {cfg['changed']} · 개념 {len(concepts)}개")

    chunks, docs, index = load_store()
    index.hnsw.efSearch = cfg["ef_search"]
    kiwi, model = Kiwi(), SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)

    def find(query: str) -> list[dict]:
        found = search(query, kiwi, model, chunks, docs, index, k=cfg["top_k"])
        return rerank(query, found, reranker, keep=cfg["rerank_keep"])

    # 3. 검색 점수
    search_result = search_scores(concepts, find)

    # 4. 실행: Neon 시험용 브랜치, 위키 목차는 건드리지 않음 (실험 문제가 진짜 검토 목록·메일에 섞이지 않게)
    from chagok import db

    graph_mod.mark_asked = lambda name, d: None
    graph_mod.mark_skipped = lambda name: None
    db.reset()
    conn = db.connect(test=True)
    db.setup(conn)
    meter = Meter(anthropic.Anthropic())
    graph = graph_mod.build_graph(find, load_examples(EXAMPLES), meter, conn, test=True,
                                  candidates=lambda t: graph_mod.near_chunks(chunks, t))
    # 출제 조각 (#60) = 평가셋 정답 조각 중 노트 순서로 첫 조각. 이름표 = 평가셋 개념
    for c in concepts:
        c["target"] = next(ch["id"] for ch in chunks if is_hit(ch["id"], c["answers"].split(";")))
    wall = time.time()
    results = run(cfg, concepts, graph, conn, meter, questions)
    wall = time.time() - wall  # 실제로 흐른 시간 (병렬이면 실행마다 시간을 더한 것보다 짧음, #60)

    # 5. 채점 (채점 비용은 문제 만드는 비용이 아니라서 따로 client)
    grades = grade_made(results, anthropic.Anthropic())
    conn = db.connect(test=True)  # 채점이 길면(질문 100개 넘게) 쉬던 연결을 Neon이 닫음 → 다시 연결 (exp-007에서 멈춤)

    # 6. 점수 → 보고서
    s = scores(results, grades, summary(conn, [r["thread"] for r in results]), search_result)
    s["chunks"] = len(chunks)
    s["wall_per_question"] = wall / s["made"] if s["made"] else 0.0
    line = report_line(cfg, s)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, ensure_ascii=False))
    print(line)

    # 7. 쉬운 개념(c01~c30, 처음 평가셋) / 어려운 개념(c31~, #44에서 추가) 나눠 보기. 줄 순서가 아니라 id 번호로
    made = [r for r in results if r["result"] == "대기"]
    easy = [c for c in concepts if int(c["id"][1:]) <= 30]
    for name, group in (("쉬운 c01~c30", easy), ("어려운 c31~", [c for c in concepts if c not in easy])):
        names = {c["concept"] for c in group}
        mine = [g for r, g in zip(made, grades) if r["concept"] in names]
        if group:
            sr = search_scores(group, find)
            print(f"{name}: 추정 승인율 {sum(g.decision == '승인' for g in mine)}/{len(mine)} · R@1 {sr['recall@1']:.2f} · MRR {sr['mrr']:.3f}")

    # 8. 반려된 문제와 이유 (지시문을 바꾸기 전·후로 반려 이유가 달라졌는지 보려고)
    for r, g in zip(made, grades):
        if g.decision != "승인":
            print(f"\n[반려] {r['concept']}\n  질문: {r['question']['question']}\n  이유: {g.reason}")

    if limit is None and questions is None:
        append_report(line)
        print(f"→ {REPORT.relative_to(ROOT)}에 추가")
