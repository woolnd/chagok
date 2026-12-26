# 차곡 (chagok)

> 내가 쓴 학습 노트로 복습 문제를 만들어, 평일 아침마다 메일로 보내주는 서비스.
> **내가 한 번 확인한 문제만 메일로 나간다.**

<img src="docs/images/hero.svg" alt="차곡: 내가 쓴 학습 노트로 만든 복습 문제를 평일 아침마다 메일로" width="100%">

## 어떻게 동작하나

새 노트가 생기면 조각과 위키를 만들어 두고, 주말에 한 주 치 문제를 만들어 내가 검토한다. 평일 아침에는 승인한 문제를 하나씩 보낸다.

```mermaid
flowchart TB
    subgraph A["① 노트가 생기면"]
        direction LR
        N[/"학습 노트<br/>raw/*.md"/] --> P["조각 나누기<br/>### 소제목 하나 = 조각 하나"]
        P --> I[("검색 저장소<br/>BM25 + FAISS")]
        P --> WK[("LLM Wiki<br/>개념 페이지 + 목차")]
    end
    subgraph B["② 주말 · 맥에서 (LangGraph)"]
        direction LR
        PK["조각 고르기<br/>오래 안 낸 조각"] --> S["근거 모으기<br/>고른 조각 + 앞뒤 조각"]
        S --> J{"조각이<br/>충분한가"}
        J -- "부족하면 검색<br/>BM25 + 벡터 → 리랭크" --> S
        J -- 충분 --> G["문제 만들기<br/>Gemma 4 E4B (Ollama)"]
        G --> C{"AI 검사<br/>근거 · 형식"}
        C -- 탈락 --> G
        C -- 통과 --> R[/"내 검토<br/>승인 · 반려"/]
    end
    subgraph D["③ 평일 아침 · GitHub Actions"]
        direction LR
        DB[("Neon<br/>승인한 문제")] --> M["메일 한 통"]
    end
    A --> B
    B -- 승인한 문제 --> D
```

- 다시 찾기·다시 만들기는 각각 최대 2번. 그래도 안 되면 "노트 부족" / "버림"으로 넘어간다
- 문제의 근거는 항상 노트 원문. 모범 답안의 문장마다 노트에 있는지 검사한다

## 북극성 지표

**검토 승인율** = 내가 고치지 않고 바로 승인한 문제 수 ÷ 내가 본 문제 수

실제 승인율은 첫 주말 **0.89** (8/9), Gemma로 바꾼 뒤 2주 **0.93** (13/14). 목표는 0.85 이상.

주말 검토를 기다리지 않고 **채점 AI로 승인율을 추정**한다. 채점 AI와 내 판정의 일치율은 기준 정리·예시만 있을 때 0.71에서, 수식을 코드로 검사하고 위키 핵심 포인트를 준 뒤 **0.85** (판정 55건, 5번 평균). 새로 판정한 50건(v2)에서는 0.86 · 0.80이고, 추정이 실제보다 0.1쯤 높게 나온다. 일치율은 모두 Claude가 만든 문제로 쟀다.

## 기능마다 얼마나 달라졌나

지금 운영 설정에서 **기능을 하나씩만 껐다 켜서** 쟀다. 문제 생성은 맥북 Ollama의 Gemma 4 E4B Q4, 검색 판단·검사·채점은 Claude Haiku 5.5, 평가셋은 개념 50개. 승인율은 채점 AI의 추정값이고, 같은 설정을 반복해도 ±0.05~0.06은 흔들려서 그보다 작은 차이는 우연으로 본다.

| 기능 | 지표 | 끔 → 켬 | 결론 |
|---|---|---|---|
| `###` 소제목으로 자르기 * | 문맥 정밀도 | 0.60 → 0.75 | **+25%** |
| 하이브리드 검색 (BM25 + 벡터) | Hit@1 · Hit@3 | 0.72 → 0.72 · 0.94 → 0.94 | 차이 없음 |
| 리랭커 | Hit@1 · Hit@3 | 0.60 → 0.72 · 0.84 → 0.94 | **+20% · +12%** |
| LLM Wiki | 추정 승인율 | 0.89 → 0.94 | 흔들림 폭 안, 효과 확인 안 됨 |
| 노트 조각 기준 출제 | 같은 조각 재사용 | 22% → 5% | **-77%**, 대신 버리는 문제가 늘어남 |
| 프롬프트 캐싱 | Claude 비용 (판단 · 검사 · 채점) | -21% · -15% · -39% | **합계 -23%**, 지금은 실험 채점에만 켬 |
| 병렬 생성 (1개 → 4개) | 문제당 시간 | 20초 → 13초 | **-34%** |

- \* 이 줄만 Claude로 만들고 개념 이름으로 출제하던 때의 값. Hit@k는 상위 k개 안에 정답 조각이 있는 개념의 비율
- 조각 기준 출제는 승인율이 아니라 **반복을 줄이는** 기능이다. 버린 문제는 26 → 46개로 늘고 추정 승인율은 0.84 → 0.76으로 내려갔다 (100문제씩)
- 잰 조건과 자세한 숫자는 [성능 표 설명](docs/pipeline.md#성능-표-설명), [실험 보고서](reports/experiments.md), [측정 기록](logs/test.md)

## LLM Wiki

노트에서 개념 334개를 뽑아 개념 하나당 페이지 하나로 정리했다. 문제 낼 개념 고르기, 문제에서 꼭 물어야 할 것(핵심 포인트, 채점 AI 기준)에 쓴다.

개념 페이지는 `[[관련 개념]]`으로 서로 이어진다. **[🕸 위키 그래프 열기](https://woolnd.github.io/chagok/graph.html)**: 확대·이동하고, 개념에 올리면 연결된 개념만, 누르면 개념 페이지.

<a href="https://woolnd.github.io/chagok/graph.html"><img src="docs/images/wiki-graph.png" alt="위키 그래프: 개념 334개, 노트마다 색" width="100%"></a>

## 노트 검색 MCP

Claude와 대화하다가 내 노트를 바로 찾아볼 수 있다. 문제 만들 때 쓰는 검색과 위키를 그대로 쓰고, 읽기만 한다 (`src/chagok/mcp_server.py`).

| 도구 | 하는 일 | 질문 예 |
|---|---|---|
| `search_notes` | 질문과 관련된 노트 조각 3개를 출처(파일명 · 페이지)와 함께 | "내 노트에서 드롭아웃을 왜 쓰는지 찾아줘" |
| `get_concept` | 위키 개념 페이지 (정의 · 핵심 포인트 · 관련 개념 · 출처) | "Adam 개념 페이지 보여줘" |

노트에 없는 내용은 없다고 답하도록 도구 설명에 적어 두었다. 연결 방법은 [실행](#실행)에.

## 🛠 사용 기술

- **흐름**: LangGraph (검사에서 떨어지면 되돌아가고, 내 검토에서 멈춤)
- **AI**: Claude Haiku 5.5 (검사 · 채점, Ollama가 꺼져 있으면 생성도), LangSmith (실행 기록)
- **자체 모델**: Gemma 4 E4B GGUF Q4_K_M (llama.cpp로 양자화) → 맥북 Ollama로 주말 생성. 후보 비교(Qwen3.5-9B · Kanana-2-3B)는 Colab L4 vLLM으로 했음
- **검색**: BM25(kiwi 형태소) + bge-m3 벡터(FAISS HNSW) → RRF → bge-reranker-v2-m3
- **MCP**: MCP Python SDK (stdio · HTTP) → Claude Code · Claude Desktop
- **운영**: Neon(Postgres), GitHub Actions(cron-job.org가 평일 7:30에 깨움), Resend(메일)
- **컨테이너**: Docker, Kubernetes(Minikube, 연습용)

## 실행

```bash
uv sync
uv run --env-file .env python -m chagok.graph   # 주말: 문제 만들고 바로 검토 (a 승인 / r 반려 / s 나중에)
uv run --env-file .env python -m chagok.graph make     # 만들기만 (주말 자동 실행)
uv run --env-file .env python -m chagok.graph review   # 쌓인 문제 검토만
```

평일 메일은 cron-job.org가 깨우는 GitHub Actions가 보낸다. `.env` 설정과 운영 구조는 [docs/operations.md](docs/operations.md)

노트 검색 MCP를 Claude Code에 연결 (레포 폴더에서 한 번만):

```bash
claude mcp add --scope user chagok -- uv run --directory "$PWD" python -m chagok.mcp_server
```

Claude Desktop 연결, Docker · Minikube로 실행하는 방법은 [docs/operations.md](docs/operations.md#claude-desktop에-노트-검색-mcp-연결)

## 더 보기

- [단계별 설명](docs/pipeline.md): 조각 · 적재 · 검색 · 생성 · 근거 루프 · 검색 루프 · 위키 · LangGraph · 메일 · 채점 AI · 운영 지표 · LangSmith · 실험
- [운영](docs/operations.md): `.env`, Neon, GitHub Actions, Docker, Minikube
- [위키 그래프](https://woolnd.github.io/chagok/graph.html): `docs/graph.html` + `docs/graph.json` (위키를 만들면 `wiki.save_graph`가 다시 만듦)
- [실험 보고서](reports/experiments.md)
- [기획서](CLAUDE.md)
