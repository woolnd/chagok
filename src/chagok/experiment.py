"""실험 스크립트: 설정 → 검색 점수 → 실행 → 채점 → 보고서 한 줄을 명령 하나로.

흐름
    experiments/exp-NNN.json → load_config (빠진 값은 처음 값, 모듈 상수에 바꿔 끼움)
      → 평가셋 개념으로 검색 점수 (Recall@1·3, MRR)
      → run: 개념마다 그래프 실행 (출제 조각 = 평가셋 정답 조각, Neon 시험용 브랜치라 진짜 검토 목록·목차는 안 건드림)
      → 만든 문제를 채점 AI로 → 추정 승인율
      → scores → report_line → reports/experiments.md 끝에 한 줄 (결론 칸은 직접)

규칙 (기획서 "실험 방법")
    - 한 번에 하나만 바꾸고, 바꿀 때마다 보고서 표에 한 줄. 평가셋·설정 파일 고정
    - Haiku 5.5는 랜덤 시드·temperature를 고정할 수 없어 같은 설정을 반복해 흔들림 폭을 본다
"""

import json
import time
from pathlib import Path

import chagok.check
import chagok.generate
import chagok.grade
import chagok.graph as graph_mod
import chagok.retrieve
import chagok.wiki
from chagok.ops import PRICES, record_run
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
    "inputs": "",  # 저장된 입력 파일 (#68). 있으면 검색·판단 없이 그 조각 묶음으로 바로 생성, 지난 질문도 안 줌 → 모델끼리 같은 입력
}


def load_config(path: Path) -> dict:
    """설정 파일 → DEFAULTS에 덮어쓴 dict, 모델·위키 켜기를 각 모듈 상수에 바꿔 끼운다.

    - DEFAULTS에 없는 키는 오타일 수 있어 멈춘다. 가격표(ops.PRICES)에 없는 모델도 비용 계산에서 멈추니 미리
    - top_k·rerank_keep·ef_search는 상수가 아니라 make_find에 넘긴다
    """
    cfg = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(cfg) - set(DEFAULTS)
    assert not unknown, f"모르는 설정: {unknown}"
    cfg = {**DEFAULTS, **cfg}
    for key in ("gen_model", "check_model", "retrieve_model", "grade_model"):
        assert cfg[key] in PRICES, f"가격표(ops.PRICES)에 없는 모델: {cfg[key]}"
    chagok.generate.MODEL = cfg["gen_model"]
    chagok.check.CHECK_MODEL = cfg["check_model"]
    chagok.retrieve.RETRIEVE_MODEL = cfg["retrieve_model"]
    chagok.grade.GRADE_MODEL = cfg["grade_model"]
    chagok.wiki.WIKI_ON = cfg["wiki_on"]
    return cfg


def run(cfg: dict, concepts: list[dict], graph, conn, meter, questions: int | None = None, inputs: dict | None = None) -> list[dict]:
    """평가셋 개념마다 그래프를 한 번 (generate_batch와 같지만 조각·이름표를 평가셋에서). cfg["workers"]개를 동시에.

    - thread = "실험 번호#개념", 실행마다 시간·호출을 runs에 기록
    - questions: 만든 문제가 이만큼 모이면 멈춤 (실험끼리 채점 수를 같게). 동시에 돌던 게 넘치면 뒤는 버림
    - inputs: {개념: 저장된 입력} (#68). 있으면 ask에 given으로 → 검색·판단 건너뜀
    출력: 실행마다 {"concept", "thread", "result", "question"(대기일 때), "chunks"(근거 조각), "precision", "verdict",
          "saved"(조각 묶음이 정해졌으면 저장할 입력 = --save-inputs)}
    """
    results = []

    def work(c):
        concept, thread = c["concept"], f"{cfg['name']}#{c['concept']}"
        meter.start()
        start = time.time()
        given = inputs[concept] if inputs else None
        out = graph_mod.ask(graph, concept, thread, {"experiment": cfg["name"]}, c["target"], given)
        result = "대기" if "__interrupt__" in out else out["result"]
        record_run(conn, thread, concept, result, out, meter.calls, time.time() - start)
        results.append({
            "concept": concept,
            "thread": thread,
            "result": result,
            "question": out.get("question") if result == "대기" else None,
            "chunks": graph_mod.focus_chunks(out) if result == "대기" else [],
            "precision": out.get("precision"),
            "verdict": out.get("verdict"),
            "saved": {"target": c["target"], "chunks": graph_mod.focus_chunks(out), "bundles": out["bundles"][:1],
                      "page": out.get("page", "")} if out.get("bundles") else None,
        })
        print(f"  {concept}: {result}", flush=True)

    made = lambda: sum(r["result"] == "대기" for r in results)  # noqa: E731
    graph_mod.run_parallel(iter(concepts), work, lambda: bool(questions) and made() >= questions, cfg["workers"])
    if questions:
        n, kept = 0, []
        for r in results:
            n += r["result"] == "대기"
            if r["result"] != "대기" or n <= questions:
                kept.append(r)
        results = kept
    return results


def scores(results: list[dict], grades: list, ops_summary: dict, search: dict) -> dict:
    """지표 모으기: 추정 승인율(만든 문제 중 채점 AI 승인), 문맥 정밀도 평균, 근거·명확함 통과율(마지막 검사),
    운영 지표(ops.summary), 검색 점수."""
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
        **{k: ops_summary[k] or 0.0 for k in ("regenerate_rate", "research_rate", "cost_per_question", "seconds_per_question",
                                               "input_tokens_per_question", "cache_read_rate", "cache_saving")},
        **search,
    }


def report_line(cfg: dict, s: dict) -> str:
    """보고서 한 줄: 실험 번호 | 바꾼 것 | 추정 승인율 | 달라진 다른 지표 | 문제당 비용 | 걸린 시간 | 결론(비움)."""
    cache = f" · 캐시 읽음 {s['cache_read_rate']:.2f} · 캐시 절감 {s['cache_saving']:.0%}" if s.get("cache_read_rate") else ""
    return (
        f"| {cfg['name']} | {cfg['changed']} "
        f"| {s['approval']:.2f} ({s['approved']}/{s['made']}) "
        f"| R@1 {s['recall@1']:.2f} · 정밀도 {s['precision']:.2f} · 근거 {s['grounded_rate']:.2f}"
        f" · 다시 만듦 {s['regenerate_rate']:.2f} · 입력 토큰 {s['input_tokens_per_question']:,.0f} · 조각 {s['chunks']}개{cache} "
        f"| ${s['cost_per_question']:.4f} | {s['seconds_per_question']:.0f}초"
        + (f" · 실제 {s['wall_per_question']:.0f}초" if s.get("wall_per_question") else "")
        + " |  |"
    )


if __name__ == "__main__":
    # 실행: uv run --env-file .env python -m chagok.experiment experiments/exp-000.json
    #       --limit N: 개념 N개만 고르게 띄워서 (보고서에는 안 남김)
    #       --questions N: 문제 N개가 모이면 멈춤, 쉬운·어려운 개념을 번갈아 매번 같은 순서로 (보고서에는 안 남김)
    #       --save-inputs 경로: 개념마다 정해진 조각 묶음·위키를 파일로 (#68, 보고서에는 안 남김). 설정 "inputs"로 다시 씀
    import csv
    import sys
    import tempfile

    import anthropic

    from chagok import db
    from chagok.generate import EXAMPLES, load_examples
    from chagok.grade import grade, load_labeled
    from chagok.ops import Meter, summary
    from chagok.search import first_hit_rank, make_find
    from chagok.store import same_chunk
    from chagok.wiki import key_points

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

    # 2. 설정, 평가셋 개념
    cfg = load_config(Path(sys.argv[1]))
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    questions = int(sys.argv[sys.argv.index("--questions") + 1]) if "--questions" in sys.argv else None
    save_to = Path(sys.argv[sys.argv.index("--save-inputs") + 1]) if "--save-inputs" in sys.argv else None
    with open(ROOT / "eval" / "concepts.csv", encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    if limit:
        concepts = concepts[:: max(1, len(concepts) // limit)][:limit]
    elif questions:  # 쉬운(앞 절반)·어려운(뒤 절반) 번갈아
        half = len(concepts) // 2
        concepts = [c for pair in zip(concepts[:half], concepts[half:]) for c in pair] + concepts[2 * half:]
    inputs = json.loads((ROOT / cfg["inputs"]).read_text(encoding="utf-8")) if cfg["inputs"] else None
    if inputs:  # 저장할 때 노트 부족·개념 아님으로 끝난 개념은 빠짐
        concepts = [c for c in concepts if c["concept"] in inputs]
    print(f"{cfg['name']} · {cfg['changed']} · 개념 {len(concepts)}개")

    # 3. 검색 점수 (전체 노트로, 실제로 문제를 만들 때와 같은 조건. search.py 평가(노트 16개 고정)와는 다른 숫자)
    find, chunks = make_find(cfg["top_k"], cfg["rerank_keep"], cfg["ef_search"])
    ranks = [first_hit_rank([ch["id"] for ch in find(c["concept"])], c["answers"].split(";")) for c in concepts]
    search_result = {
        "recall@1": sum(r == 1 for r in ranks) / len(ranks),
        "recall@3": sum(r is not None and r <= 3 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }

    # 4. 실행: 시험용 브랜치, 위키 목차는 건드리지 않음 (실험 문제가 진짜 검토 목록·메일에 섞이지 않게)
    graph_mod.mark_asked = lambda name, d: None
    graph_mod.mark_skipped = lambda name: None
    if inputs:  # 지난 질문은 먼저 끝난 문제에 따라 달라져서 (동시에 돌면 순서도) 모델끼리 입력이 같도록 뺌
        graph_mod.related_questions = lambda conn, chunks: []
    db.reset()
    conn = db.connect(test=True)
    db.setup(conn)
    meter = Meter(anthropic.Anthropic())
    graph = graph_mod.build_graph(find, load_examples(), meter, conn, test=True,
                                  candidates=lambda t: graph_mod.near_chunks(chunks, t))
    for c in concepts:  # 출제 조각 = 평가셋 정답 조각 중 노트 순서로 첫 조각, 이름표 = 평가셋 개념
        c["target"] = next(ch["id"] for ch in chunks if same_chunk(ch["id"], c["answers"].split(";")))
    wall = time.time()
    results = run(cfg, concepts, graph, conn, meter, questions, inputs)
    wall = time.time() - wall  # 실제로 흐른 시간 (병렬이면 실행마다 시간을 더한 것보다 짧음)
    if save_to:
        saved = {r["concept"]: r["saved"] for r in results if r["saved"]}
        save_to.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"→ {save_to}에 개념 {len(saved)}개 (빠진 것: {[r['concept'] for r in results if not r['saved']]})")

    # 5. 채점 (채점 비용은 문제 만드는 비용이 아니라서 따로 client)
    labeled, client = load_labeled(EXAMPLES), anthropic.Anthropic()
    made = [r for r in results if r["result"] == "대기"]
    grades = [grade({"concept": r["concept"], **r["question"]}, r["chunks"], [], client, labeled, key_points(r["concept"])) for r in made]
    conn = db.connect(test=True)  # 채점이 길면 쉬던 연결을 Neon이 닫음 → 다시 연결 (exp-007에서 멈춤)

    # 6. 점수 → 보고서
    s = scores(results, grades, summary(conn, [r["thread"] for r in results]), search_result)
    s["chunks"] = len(chunks)
    s["wall_per_question"] = wall / s["made"] if s["made"] else 0.0
    line = report_line(cfg, s)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, ensure_ascii=False))
    print(line)
    for r, g in zip(made, grades):  # 반려 이유 (지시문을 바꾸기 전·후로 달라졌는지 보려고)
        if g.decision != "승인":
            print(f"\n[반려] {r['concept']}\n  질문: {r['question']['question']}\n  이유: {g.reason}")
    if limit is None and questions is None and save_to is None:
        with open(REPORT, "a", encoding="utf-8") as f:  # 지난 실험 줄은 그대로 두고 끝에 이어 쓰기
            f.write(line + "\n")
        print(f"→ {REPORT.relative_to(ROOT)}에 추가")
