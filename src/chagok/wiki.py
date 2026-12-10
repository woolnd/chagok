"""LLM Wiki: 노트로 개념 페이지(wiki/*.md)와 목차(wiki/index.md)를 만들고, 문제 만들 때 꺼내 쓴다.

흐름
    0. 바뀐 조각만 (#64)             chunks.json 해시와 비교 → drop_sources(사라진 출처 정리) → rewrite_pages → build(새 개념)
    1. 만들기 (새 노트를 적재한 뒤)  build: 노트마다 개념 뽑기 → 같은 개념 합치기 → 개념마다 페이지 쓰기 → 목차에 "-"
    2. 출처 채우기 (만든 뒤, #50)    fill_sources: 개념 이름으로 검색한 조각 중 "[개념]에 대한 조각"을 출처에 더함
    3. 쓰기 (문제 만들 때)           wiki_page·key_points(생성·채점 맥락), page_sources(조각의 이름표), mark_asked·mark_skipped(목차)

규칙 (기획서)
    - raw/ 원본은 읽기만. 문제의 근거는 항상 원문 조각 (위키는 전체 그림)
    - 개념 하나당 페이지 하나: 정의, 핵심 포인트, 관련 개념 링크, 출처. 원문 용어 그대로
    - 목차는 개념 이름과 마지막 출제 날짜만 ("-" 한 번도 안 냄, "x" 개념 아님)
    - 켜고 끌 수 있다 (WIKI_ON). "검색만" vs "위키 + 검색"을 승인율로 비교하려고
"""

import hashlib
import json
import re
import threading
from pathlib import Path

import anthropic
from pydantic import BaseModel

from chagok.generate import ask_claude, format_chunks, tag
from chagok.store import ROOT, ingest, load_chunks, same_chunk

WIKI_ON = True  # False면 위키 없이 "검색만"
WIKI_MODEL = "claude-haiku-5-5"
WIKI = ROOT / "wiki"
INDEX = WIKI / "index.md"
SKIP = "x"  # 목차 날짜 칸: 개념 아님으로 빠진 개념

# 0. 바뀐 조각 찾기 (#64) ────────────────────────────────

# {조각 id: 조각 글 sha256}. 위키가 어느 버전의 노트 조각을 반영했는지.
# 노트 단위로 비교하면 한 글자만 고쳐도 그 노트를 쓰는 페이지 12~52개를 다시 써서, 조각 단위로 비교한다
HASHES = WIKI / "chunks.json"


def chunk_hashes(chunks: list[dict]) -> dict[str, str]:
    """조각마다 글(머리말 포함) sha256. {조각 id: 해시}"""
    return {c["id"]: hashlib.sha256(c["text"].encode()).hexdigest() for c in chunks}


def diff_hashes(old: dict, new: dict) -> tuple[list[str], list[str], list[str]]:
    """지난번 해시(old)와 지금 해시(new) → (새로 생김, 고침, 지움) 조각 id 목록."""
    added = sorted(new.keys() - old.keys())
    deleted = sorted(old.keys() - new.keys())
    changed = sorted(key for key in old.keys() & new.keys() if old[key] != new[key])
    return added, changed, deleted


def drop_sources(ids: set[str]) -> list[str]:
    """위키 출처 중 지금 조각 목록(ids)에 없는 조각을 뺀다. 지운 개념 이름을 돌려준다.

    - ids: 적재를 다시 돌린 뒤의 조각 id 전체 → 지운 노트의 조각, 고친 노트에서 소제목이 바뀐 조각은 여기 없음
    - 비교는 same_chunk (## 단위로 적힌 옛 출처도 그 아래 ### 조각과 맞물리게)
    - 출처가 하나도 안 남은 개념은 페이지 파일과 목차 줄을 지우고,
      남은 페이지의 '관련 개념' 링크에서도 그 이름을 지운다 (build 끝부분과 같은 처리)
    """
    index = load_index()
    removed = []
    for name in [n for n in index if page_path(n).exists()]:
        sources = page_sources(name)
        keep = [s for s in sources if any(same_chunk(i, [s]) for i in ids)]
        if not keep:
            page_path(name).unlink()
            del index[name]
            removed.append(name)
        elif len(keep) < len(sources):
            head = read_page(name).split("## 출처\n")[0]
            page_path(name).write_text(head + "## 출처\n" + "".join(f"- {s}\n" for s in keep), encoding="utf-8")

    if removed:
        save_index(index)
        links = {f"- [[{r}]]" for r in removed}
        for name in [n for n in index if page_path(n).exists()]:
            lines = read_page(name).split("\n")
            if links & set(lines):
                page_path(name).write_text("\n".join(x for x in lines if x not in links), encoding="utf-8")
    return removed


def rewrite_pages(names: list[str], chunks: list[dict], client) -> None:
    """개념 페이지를 지금 출처 조각으로 다시 쓴다 (PAGE_SYSTEM 그대로). 출처 목록·목차 출제 날짜는 그대로.

    - names: 고치거나 지운 조각을 출처로 쓰던 개념 (drop_sources 뒤에 남은 것)
    - 핵심 포인트가 0개로 나오면 옛 페이지를 그대로 둠 (build처럼 지우면 목차·출제 기록이 흔들림)
    """
    index = list(load_index())
    for name in names:
        sources = page_sources(name)
        page = ask_page(name, sources, chunks, index, client)
        if not page.points:
            print(f"그대로 둠: {name} (핵심 포인트 0개)")
            continue
        save_page(Concept(name=name, sources=sources), page)


# 1. 만들기 ──────────────────────────────────────────────

EXTRACT_SYSTEM = """<role>
너는 학습 노트에서 복습할 개념을 뽑는 정리자다. 노트 조각을 읽고, 복습 문제 하나를 낼 수 있는 개념을 뽑는다.
</role>

<context>
뽑은 개념은 위키 페이지가 되고, 문제를 낼 때 조각의 이름표로 쓰인다.
</context>

<criteria>
- 뽑을 개념: 노트에서 따로 설명하고 있어서 서술형 문제 하나를 낼 수 있는 개념만 뽑는다. 다른 개념을 설명하다 잠깐 나오는 용어나 "등장 배경", "두 단계 계산" 같은 소제목은 뽑지 않는다.
- 이름: 노트에 쓰인 용어를 그대로 쓴다. 바꿔 부르거나 번역하지 않는다. 용어 뒤 괄호의 영어 표기는 넣지 않는다. 예: "과대적합(overfitting)" → "과대적합"
- 이미 있는 개념: <known_concepts>에 같은 개념이 있으면 그 이름을 글자 하나 바꾸지 않고 쓴다. 띄어쓰기만 다른 이름도 같은 개념이다.
- 같은 이름 다른 뜻: 띄어 쓴 괄호로 구분한다. 예: "패딩 (CNN)", "패딩 (자연어 처리)"
</criteria>

<output>
1. 이름: 개념 이름을 쓴다.
2. 출처: 그 개념을 설명하는 조각의 "출처:" 값을 그대로 쓴다. 여러 개일 수 있다.
</output>"""

# 합치기만 한다 (개념이 아닌 용어는 문제 만들 때 걸러짐)
TIDY_SYSTEM = """<role>
너는 학습 노트에서 뽑은 개념 목록을 정리하는 정리자다. 목록 전체를 한 번에 보고, 다른 개념과 하나로 합쳐야 할 개념만 고른다.
</role>

<criteria>
- 합친다: 같은 개념인데 표기만 다른 경우다 (한글/영어, 약어, 띄어쓰기, 붙임표). 예: "skip 연결" → "스킵 연결", "bag-of-words" → "BoW"
- 합친다: 노트에서 따로 설명하지 않고 다른 개념의 일부로만 나오는 경우다. 예: "자연어" → "자연어 처리"
- 합치지 않는다: 관련만 있는 다른 개념이다. 예: LSTM과 RNN, CBOW 모델과 skip-gram 모델, L1 정규화와 L2 정규화
- 합치지 않는다: 노트에서 따로 설명하는 개념은 다른 개념의 일부여도 그대로 둔다. 예: Truncated SVD와 특잇값분해
- <known_concepts>는 바꾸지 않는다. 새 개념을 그쪽으로 합치는 것은 된다.
</criteria>

<output>
1. 합칠 개념만 쓰고, into에 합칠 대상 이름을 목록에서 그대로 쓴다.
2. 그대로 둘 개념은 쓰지 않는다. 개념을 빼지 않는다.
</output>"""

PAGE_SYSTEM = """<role>
너는 학습 노트로 개념 페이지를 쓰는 정리자다. <note_chunks>에 있는 내용만 근거로 <concept>의 개념 페이지를 쓴다. 노트에 없는 내용은 넣지 않는다.
</role>

<context>
핵심 포인트는 채점 AI가 "이 문제에서 꼭 물어야 할 것"으로 쓴다.
</context>

<output>
1. 정의: 한두 문장으로 쓴다. 노트의 표현을 최대한 그대로 쓴다.
2. 핵심 포인트: 이 개념으로 문제를 낸다면 꼭 물어야 할 것을 3개 안팎으로 쓴다.
3. 관련 개념: <related_candidates> 안에서만 고른다. 없으면 비운다.
</output>"""


class Concept(BaseModel):
    """뽑은 개념 하나."""

    name: str  # 개념 이름 (노트 용어 그대로)
    sources: list[str]  # 출처 조각 id


class ConceptList(BaseModel):
    concepts: list[Concept]


class Change(BaseModel):
    """합치기 하나. 목록에 없는 개념은 그대로 둔다."""

    name: str  # 합칠 개념
    into: str  # 합쳐질 개념 이름


class Tidy(BaseModel):
    changes: list[Change]


class Page(BaseModel):
    """개념 페이지 내용. 출처는 Concept.sources를 그대로 쓴다 (AI가 쓰지 않음)."""

    definition: str  # 정의
    points: list[str]  # 핵심 포인트
    related: list[str]  # 관련 개념 이름 (출처는 Concept.sources 그대로, AI가 쓰지 않음)


def tidy_concepts(
    merged: dict[str, Concept], existing: list[str], chunks: list[dict], client: anthropic.Anthropic
) -> tuple[dict[str, Concept], list[str]]:
    """새 개념 목록 전체를 AI에 한 번 보여 같은 개념을 합친다 (빼지 않음). (정리된 새 개념, 합친 내역)을 돌려준다.

    - existing(목차에 있는 이름)은 바꾸지 않고 합칠 대상으로만. 없는 대상·자기 자신이면 버림
    - A → B → C 처럼 이어지면 C로, 돌고 돌면 그대로
    """
    lines = []
    for name, c in merged.items():
        heads = []  # 출처 조각의 ## 소제목(id 끝)과 ### 소제목(본문)
        for ch in chunks:
            if ch["id"] in c.sources:
                heads.append(ch["id"].split(" > ", 1)[1])
                heads += re.findall(r"^### (.+)", ch["text"], re.M)
        lines.append(f"- {name} | 출처 소제목: {', '.join(heads)}")
    user = tag("known_concepts", ", ".join(existing) or "없음") + "\n\n" + tag("new_concepts", "\n".join(lines))
    changes = ask_claude(client, WIKI_MODEL, TIDY_SYSTEM, user, Tidy    , "개념 정리").changes

    targets = set(merged) | set(existing)
    into = {ch.name: ch.into for ch in changes if ch.name in merged and ch.into in targets and ch.into != ch.name}

    def final(name: str) -> str:
        start, seen = name, {name}
        while name in into:
            name = into[name]
            if name in seen:
                return start
            seen.add(name)
        return name

    ends = {name: final(name) for name in into}
    tidied = {name: c for name, c in merged.items() if ends.get(name, name) == name}
    log = []
    for name, end in ends.items():
        if end == name:
            continue
        if end in tidied:
            tidied[end].sources += [s for s in merged[name].sources if s not in tidied[end].sources]
            log.append(f"합침: {name} → {end}")
        else:  # 이미 있는 개념으로 합침. 그 페이지 출처는 그대로 (--fill이 채움)
            log.append(f"합침: {name} → {end} (이미 있는 개념)")
    return tidied, log


def ask_page(name: str, sources: list[str], chunks: list[dict], names: list[str], client: anthropic.Anthropic) -> Page:
    """출처 조각만 보고 개념 페이지 내용을 쓴다 (build·rewrite_pages 공통). 관련 개념은 names(목차) 안에서만."""
    found = [ch for ch in chunks if any(same_chunk(ch["id"], [s]) for s in sources)]
    user = "\n\n".join([tag("concept", name), tag("related_candidates", ", ".join(names)), tag("note_chunks", format_chunks(found))])
    page = ask_claude(client, WIKI_MODEL, PAGE_SYSTEM, user, Page, f"{name}: 페이지 쓰기")
    page.related = [r for r in page.related if r in names and r != name]
    return page


def save_page(concept: Concept, page: Page) -> None:
    """wiki/{개념}.md: # 이름 / ## 정의 / ## 핵심 포인트 / ## 관련 개념 ([[이름]]) / ## 출처 (조각 id)"""
    lines = [f"# {concept.name}", "", "## 정의", page.definition, "", "## 핵심 포인트"]
    lines += [f"- {p}" for p in page.points]
    lines += ["", "## 관련 개념"] + [f"- [[{r}]]" for r in page.related]
    lines += ["", "## 출처"] + [f"- {s}" for s in concept.sources]
    WIKI.mkdir(exist_ok=True)
    page_path(concept.name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(notes: list[str], chunks: list[dict], client: anthropic.Anthropic) -> list[str]:
    """노트들(파일 이름)로 개념을 뽑아 페이지를 만들고 목차에 더한다. 더한 개념 이름을 돌려준다.

    - 목차에 이미 있는 개념은 건너뜀 (날짜를 지우지 않게). 출처는 --fill, 정의·핵심 포인트는 주간 점검에서
    - 핵심 포인트가 0개면 그 개념은 건너뜀 (노트에 설명이 거의 없음)
    """
    index = load_index()

    # 노트마다 개념 뽑기. 다른 노트에서 뽑은 이름(known)을 보여 같은 개념은 같은 이름으로, 같은 이름은 출처를 합침
    merged: dict[str, Concept] = {}
    for note in notes:
        note_chunks = [c for c in chunks if c["file"] == note]
        assert note_chunks, f"{note}: 조각이 없음 (적재를 먼저 돌렸는지)"
        known = ", ".join(list(index) + list(merged)) or "없음"
        user = tag("known_concepts", known) + "\n\n" + tag("note_chunks", format_chunks(note_chunks))
        ids = {c["id"] for c in note_chunks}
        concepts = []
        for c in ask_claude(client, WIKI_MODEL, EXTRACT_SYSTEM, user, ConceptList, f"{note}: 개념 뽑기").concepts:
            c.sources = [s for s in c.sources if s in ids]  # 실제 조각 id만
            if c.sources:
                concepts.append(c)
        if not concepts:  # 조용히 넘어가면 노트 하나가 위키에서 빠짐
            raise RuntimeError(f"{note}: 뽑힌 개념이 없음 (출처가 모두 틀렸을 수 있음, 다시 돌리기)")
        for c in concepts:
            if c.name in merged:
                merged[c.name].sources += [s for s in c.sources if s not in merged[c.name].sources]
            else:
                merged[c.name] = c

    merged = {name: c for name, c in merged.items() if name not in index}
    if merged:
        merged, log = tidy_concepts(merged, list(index), chunks, client)
        print("\n".join(log) or "정리할 것 없음")

    # 개념마다 출처 조각만 보고 페이지 쓰기
    names = list(index) + list(merged)
    pages, skipped = {}, []
    for c in merged.values():
        page = ask_page(c.name, c.sources, chunks, names, client)
        if not page.points:
            skipped.append(c.name)
            print(f"건너뜀: {c.name} (핵심 포인트 0개)")
            continue
        save_page(c, page)
        pages[c.name] = (c, page)
        index[c.name] = "-"
        save_index(index)  # 페이지마다 저장: 중간에 멈춰도 만든 만큼은 목차에 남게

    # 건너뛴 개념으로 가는 관련 개념 링크는 지움 (먼저 쓴 페이지가 가리킬 수 있어서)
    for c, page in pages.values():
        if set(page.related) & set(skipped):
            page.related = [r for r in page.related if r not in skipped]
            save_page(c, page)
    return list(pages)


def save_graph(path: Path = ROOT / "docs" / "graph.json") -> None:
    """위키 그래프 데이터 (docs/graph.html이 읽음): 개념 노드(첫 출처 노트) + 관련 개념 링크(목차 안, 같은 쌍은 한 번)."""
    names = list(load_index())
    nodes, links, seen = [], [], set()
    for name in names:
        text = read_page(name)
        first = text.split("## 출처\n")[1].split("\n")[0]
        nodes.append({"id": name, "note": first.partition("#")[2].partition(" > ")[0], "file": f"wiki/{page_path(name).name}"})
        for r in re.findall(r"\[\[(.+?)\]\]", text):
            pair = tuple(sorted((name, r)))
            if r in names and r != name and pair not in seen:
                seen.add(pair)
                links.append({"source": name, "target": r})
    path.write_text(json.dumps({"nodes": nodes, "links": links}, ensure_ascii=False), encoding="utf-8")


# 2. 출처 채우기 ─────────────────────────────────────────

# #48 시뮬레이션으로 정함: 이보다 넓으면 어텐션에 뉴럴 튜링 머신·GPT 절까지 붙음
FILL_SYSTEM = """<role>
너는 개념을 설명하는 노트 조각을 고르는 정리자다. <note_chunks> 중 <concept>을 설명하는 조각의 id만 고른다. 다른 개념을 설명하다 지나가며 나오는 조각은 고르지 않는다.
</role>

<output>
1. id: "출처:" 줄을 그대로 쓴다.
</output>"""


class Picked(BaseModel):
    ids: list[str]  # 고른 조각 id


def fill_sources(name: str, found: list[dict], client: anthropic.Anthropic) -> list[str]:
    """검색 조각(found) 중 AI가 고른 "[개념]에 대한 조각"을 지금 출처에 없으면 끝에 더한다. 더한 id를 돌려준다.

    (만들 때는 노트 하나씩 뽑아서, 나중 노트가 설명한 개념이 출처에서 빠짐. 예: RAG)
    AI가 id를 줄여 쓰면 마지막 소제목이 같은 조각으로 맞추고, 이미 있는 출처(## 절이면 그 아래 ###도)와 겹치면 뺀다
    """
    user = tag("concept", name) + "\n\n" + tag("note_chunks", format_chunks(found))
    picked_ids = ask_claude(client, WIKI_MODEL, FILL_SYSTEM, user, Picked, f"{name}: 출처 채우기").ids
    ids = [c["id"] for c in found]
    tail = {i.split(" > ")[-1]: i for i in ids}
    picked = [i if i in ids else tail.get(i.split(" > ")[-1].strip()) for i in picked_ids]
    old = page_sources(name)
    new = [i for i in dict.fromkeys(p for p in picked if p) if not same_chunk(i, old)]
    if new:
        text = read_page(name).rstrip("\n")
        page_path(name).write_text(text + "".join(f"\n- {i}" for i in new) + "\n", encoding="utf-8")
    return new


# 3. 쓰기 ────────────────────────────────────────────────


def page_path(name: str) -> Path:
    """개념 이름 → wiki/{이름}.md. 파일 이름에 못 쓰는 "/"는 "-"로."""
    return WIKI / f"{name.replace('/', '-')}.md"


def read_page(name: str) -> str:
    """개념 페이지 md 그대로."""
    return page_path(name).read_text(encoding="utf-8")


def wiki_page(name: str) -> str:
    """생성에 넘길 개념 페이지. 위키를 껐거나(WIKI_ON) 페이지가 없으면 "" → "검색만"."""
    if not WIKI_ON or not page_path(name).exists():
        return ""
    return read_page(name)


def key_points(name: str) -> list[str]:
    """채점 기준: 핵심 포인트 줄들 (= 이 문제에서 꼭 물어야 할 것). 위키를 껐거나 페이지가 없으면 []."""
    page = wiki_page(name)
    if not page:
        return []
    section = page.split("## 핵심 포인트\n")[1].split("\n\n")[0]
    return [s.removeprefix("- ") for s in section.splitlines() if s.strip()]


def page_sources(name: str) -> list[str]:
    """개념 페이지의 출처 조각 id (페이지 맨 끝 절)."""
    return [s.removeprefix("- ") for s in read_page(name).split("## 출처\n")[1].splitlines() if s.strip()]


def load_index() -> dict[str, str]:
    """index.md → {개념 이름: 마지막 출제 날짜}. 표: | 개념 | 마지막 출제 | / | 퍼셉트론 | 2026-11-20 |"""
    if not INDEX.exists():
        return {}
    index = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines()[2:]:
        cells = line.split("|")
        index[cells[1].strip()] = cells[2].strip()
    return index


def save_index(index: dict[str, str]) -> None:
    """{개념 이름: 날짜} → index.md."""
    lines = ["| 개념 | 마지막 출제 |", "|---|---|"] + [f"| {name} | {date} |" for name, date in index.items()]
    WIKI.mkdir(exist_ok=True)
    INDEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


INDEX_LOCK = threading.Lock()  # 병렬 생성 중 목차를 동시에 고치지 않게 (#60)


def mark_asked(name: str, date: str) -> None:
    """목차의 개념 날짜를 바꾼다 (승인하면 오늘)."""
    with INDEX_LOCK:
        index = load_index()
        index[name] = date
        save_index(index)


def mark_skipped(name: str) -> None:
    """검색 루프가 개념이 아니라고 본 개념을 목차에서 "x"로 (다시 고르지 않음, 주말 검토에서 지우면 되살아남)."""
    mark_asked(name, SKIP)


if __name__ == "__main__":
    # 실행: uv run --env-file .env python -m chagok.wiki
    #       wiki/chunks.json과 조각 해시를 비교해 새로 생기거나 고치거나 지운 조각만 반영 → 확인, docs/graph.json
    #       바뀐 조각이 없으면 위키를 건드리지 않음 (실험 조건 고정)
    #       --fill [개념 ...]: 출처 채우기 (개념을 안 주면 목차 전체, "x"는 빼고)
    import sys
    import tempfile
    from types import SimpleNamespace

    from chagok.search import make_find

    def fake_ai(output):  # 가짜 Claude: 늘 같은 출력
        parse = lambda **_: SimpleNamespace(stop_reason="end_turn", parsed_output=output)  # noqa: E731
        return SimpleNamespace(messages=SimpleNamespace(parse=parse))

    # 1. API 없이 (임시 폴더): 목차, 출처 채우기, 개념 합치기
    real_wiki, real_index = WIKI, INDEX
    WIKI = Path(tempfile.mkdtemp()) / "wiki"
    INDEX = WIKI / "index.md"
    assert load_index() == {}
    save_index({"퍼셉트론": "2026-11-20", "XOR 게이트": "-", "패딩 (CNN)": "2026-11-15"})
    mark_asked("XOR 게이트", "2026-11-21")
    mark_skipped("패딩 (CNN)")
    assert load_index() == {"퍼셉트론": "2026-11-20", "XOR 게이트": "2026-11-21", "패딩 (CNN)": SKIP}
    assert page_path("입력/출력").name == "입력-출력.md"

    # 출처 채우기: 이미 있는 절 아래 조각은 안 더함, 줄여 쓴 id는 맞춤, 없는 id는 버림, 두 번 돌려도 그대로
    save_page(Concept(name="RAG", sources=["b.md#B > 7. 왜 GPT인가"]), Page(definition="d", points=["p"], related=[]))
    found = [{"id": i, "text": ""} for i in ("b.md#B > 7. 왜 GPT인가 > RAG 언급", "a.md#A > 3. RAG > RAG의 개념", "a.md#A > 4. 파이프라인 > (6) 검색")]
    fake = fake_ai(Picked(ids=[found[0]["id"], found[1]["id"], "(6) 검색", "없는 조각"]))
    assert fill_sources("RAG", found, fake) == [found[1]["id"], found[2]["id"]]
    assert page_sources("RAG") == ["b.md#B > 7. 왜 GPT인가", found[1]["id"], found[2]["id"]]
    assert "## 정의\nd" in read_page("RAG") and fill_sources("RAG", found, fake) == []

    # 출처 정리 (#64): b.md를 지움 → b.md만 쓰던 개념은 페이지·목차·링크까지 지움, ## 단위 옛 출처는 ### 조각과 맞물려 남음
    save_page(Concept(name="남음", sources=["a.md#A > 1", "b.md#B > 2"]), Page(definition="d", points=["p"], related=["지움"]))
    save_page(Concept(name="지움", sources=["b.md#B > 2"]), Page(definition="d", points=["p"], related=["남음"]))
    save_index({**load_index(), "남음": "2026-12-01", "지움": "-"})
    assert drop_sources({"a.md#A > 1 > 세부"}) == ["지움"]
    assert page_sources("남음") == ["a.md#A > 1"] and "[[지움]]" not in read_page("남음")
    assert not page_path("지움").exists() and load_index()["남음"] == "2026-12-01" and "지움" not in load_index()
    assert drop_sources({"a.md#A > 1 > 세부"}) == []  # 두 번 돌려도 그대로

    # 페이지 다시 쓰기: 새 내용, 출처·출제 날짜는 그대로, 목차에 없는 관련 개념은 뺌, 핵심 포인트 0개면 옛 페이지 그대로
    chunks = [{"id": "a.md#A > 1 > 세부", "text": "t"}]
    rewrite_pages(["남음"], chunks, fake_ai(Page(definition="새 정의", points=["새 포인트"], related=["퍼셉트론", "없는 개념"])))
    assert "새 정의" in read_page("남음") and "[[퍼셉트론]]" in read_page("남음") and "없는 개념" not in read_page("남음")
    assert page_sources("남음") == ["a.md#A > 1"] and load_index()["남음"] == "2026-12-01"
    rewrite_pages(["남음"], chunks, fake_ai(Page(definition="빈", points=[], related=[])))
    assert "새 정의" in read_page("남음")
    WIKI, INDEX = real_wiki, real_index

    # 개념 합치기: 합침, 없는 대상이면 무시, 순환은 그대로
    src = {"스킵 연결": "n#t > 1", "skip 연결": "n#t > 2", "긍정적 예": "n#t > 4", "가중치": "n#t > 5", "A": "n#t > 6", "B": "n#t > 7"}
    fake = fake_ai(Tidy(changes=[Change(name="skip 연결", into="스킵 연결"), Change(name="가중치", into="없는 개념"),
                                 Change(name="A", into="B"), Change(name="B", into="A")]))
    tidied, _ = tidy_concepts({n: Concept(name=n, sources=[s]) for n, s in src.items()}, [],
                              [{"id": s, "text": ""} for s in src.values()], fake)
    assert sorted(tidied) == ["A", "B", "가중치", "긍정적 예", "스킵 연결"] and len(tidied["스킵 연결"].sources) == 2

    # 2. 출처 채우기 (--fill)
    if "--fill" in sys.argv:
        find, _ = make_find(keep=10)
        client = anthropic.Anthropic()
        index = load_index()
        names = sys.argv[sys.argv.index("--fill") + 1 :] or [n for n in index if index[n] != SKIP]
        one_note = lambda: sum(len({s.split("#")[0] for s in page_sources(n)}) == 1 for n in index)  # noqa: E731
        before = one_note()
        for n, name in enumerate(names, start=1):
            new = fill_sources(name, find(name), client)
            print(f"[{n}/{len(names)}] {name}: +{len(new)} " + ", ".join(i.split("#")[0][11:-3] + " " + i.split(" > ")[-1] for i in new), flush=True)
        print(f"출처 노트가 1개뿐인 개념 {before} → {one_note()} (전체 {len(index)})")
        sys.exit(0)

    # 3. 바뀐 조각만 반영 (#64): 해시 비교 → 적재 다시 → 사라진 출처 정리 → 페이지 다시 쓰기 → 새 개념 → 해시 저장
    chunks = load_chunks()  # raw/ 자르기만 (임베딩 없이 빠름)
    new = chunk_hashes(chunks)
    save_hashes = lambda: HASHES.write_text(json.dumps(new, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")  # noqa: E731
    # chunks.json이 없으면(처음 한 번) 지금 위키가 지금 노트를 반영한다고 보고 기록만 (노트 전부를 다시 뽑지 않게)
    old = json.loads(HASHES.read_text(encoding="utf-8")) if HASHES.exists() else new
    added_ids, changed_ids, deleted_ids = diff_hashes(old, new)
    if not (added_ids or changed_ids or deleted_ids):
        save_hashes()
        print("바뀐 조각 없음 → 위키 그대로")
        sys.exit(0)
    notes = sorted({i.split("#")[0] for i in added_ids + changed_ids})  # 새 개념을 뽑을 노트
    print(f"조각 새로 생김 {len(added_ids)}, 고침 {len(changed_ids)}, 지움 {len(deleted_ids)} (노트 {notes})")

    client = anthropic.Anthropic()
    ingest()  # 검색용 store/도 지금 노트로 (로컬이라 돈 안 듦)
    gone = changed_ids + deleted_ids
    touched = [n for n in load_index() if page_path(n).exists() and any(same_chunk(i, page_sources(n)) for i in gone)]
    removed = drop_sources(set(new))
    rewrite_pages([n for n in touched if n not in removed], chunks, client)
    added = build(notes, chunks, client)  # 목차에 이미 있는 개념은 build가 건너뜀
    save_hashes()  # 마지막에: 중간에 멈추면 다음 실행에서 다시 "바뀐 조각"으로 잡힘
    print(f"지운 개념 {len(removed)}개, 다시 쓴 페이지 {len(touched) - len(removed)}개")

    # 페이지마다: 출처가 실제 조각(## 때 출처는 ### 조각의 위 단계라 same_chunk), 관련 개념이 목차에 있는지
    index = load_index()
    ids = [c["id"] for c in chunks]
    for name in index:
        text = read_page(name)
        assert text.startswith(f"# {name}\n"), name
        assert all(any(same_chunk(i, [s]) for i in ids) for s in page_sources(name)), name
        related = text.split("## 관련 개념\n")[1].split("\n## 출처")[0].strip().split("\n")
        assert all(r[4:-2] in index for r in related if r), (name, related)
    save_graph()
    print(f"노트 {len(notes)}개 → 새 개념 {len(added)}개, 목차 {len(index)}개")
    print(", ".join(added))
    print("OK")
