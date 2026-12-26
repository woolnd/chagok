"""MCP 서버: Claude가 내 학습 노트를 검색하고 개념 페이지를 본다. 읽기만 한다."""

import sys
from functools import lru_cache
from mcp.server import MCPServer
from chagok.retrieve import make_find
from chagok.wiki import load_index, wiki_page

mcp = MCPServer("chagok")


@lru_cache(maxsize=1)
def get_find():
    """검색 모델을 최초 호출 시 한 번만 로드해 캐싱한다."""
    find, _ = make_find()
    return find


@mcp.tool()
def search_notes(query: str) -> str:
    """내 학습 노트에서 질문과 관련된 조각을 찾는다.
    관련 없는 조각도 나올 수 있다. 조각에 답이 없으면 노트에 없다고 말한다."""
    find = get_find()
    found = find(query)

    parts = []

    for chunk in found:
        parts.append(f"출처: {chunk['file']}, {chunk['page']}페이지\n{chunk['text']}")

    return "\n\n".join(parts)


@mcp.tool()
def get_concept(name: str) -> str:
    """지정한 개념의 정의, 핵심 포인트, 관련 개념, 출처를 반환한다.

    목차에 등록된 개념 페이지만 조회하며, 페이지가 없으면 search_notes 도구로
    대체 검색하도록 안내 메시지를 반환한다.
    """

    missing = f"'{name}' 개념 페이지가 없습니다. search_notes로 노트를 찾아보세요."
    index = load_index()
    if name not in index:
        return missing

    return wiki_page(name) or missing


if __name__ == "__main__":
    if "--http" in sys.argv:  # 쿠버네티스용: 계속 떠서 네트워크로 접속을 받음
        mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
    else:  # 기본: Claude Code가 직접 켜는 방식
        mcp.run()
