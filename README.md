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
        PK["조각 고르기<br/>오래 안 낸 조각"] --> S["검색<br/>BM25 + 벡터 → 리랭크"]
        S --> J{"조각이<br/>충분한가"}
        J -- 부족 --> S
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

첫 주말 실제 승인율 **0.89** (8/9), 목표는 0.85 이상. 주말 검토를 기다리지 않고 **채점 AI로 승인율을 추정**한다. 내 판정 50건과 일치 0.86 · 0.80 (추정이 실제보다 0.1쯤 높게 나옴)

## 바꿀 때마다 얼마나 달라졌나

지시문·승인 예시·채점 AI·평가셋(개념 50개)은 고정하고 한 번에 하나씩 바꿨다. 바로 앞 단계와 비교, 승인율은 같은 설정 두 번의 평균. 같은 설정 반복 흔들림(±0.05~0.06)보다 작은 변화는 우연으로 본다.

- 바닥: 벡터 검색만, 리랭커 없음, `##` 페이지 통째로, 위키 끔, 개념 이름으로 출제, 캐싱 끔, 하나씩 (생성 Claude Haiku 5.5)
- 모델 교체부터는 기능 전부 켬. Gemma 4 E4B는 맥북에서도 돌릴 수 있는 공개 모델(10B 이하) 중 고름. 검사·채점은 모두 Claude. 운영 생성은 맥북 Ollama의 Gemma Q4 (꺼져 있으면 Claude), 파인튜닝은 안 함

| 단계 | 바꾼 것 | 승인율 Before → After | 변화 | 달라진 다른 지표 |
|---|---|---|---|---|
| 기능 | 하이브리드 검색 (BM25 + 벡터) | 0.74 → 0.75 | +0.01 (+1%) | 검색 R@3 0.78 → 0.86 (+10%) |
| | 리랭커 | 0.75 → 0.79 | +0.04 (+5%) | R@1 0.64 → 0.80 (+25%), MRR +19% |
| | `###` 소제목으로 자르기 | 0.79 → 0.74 | -0.05 (-6%) | 문맥 정밀도 +25%, 입력 토큰 -23% |
| | **LLM Wiki** | 0.74 → 0.84 | **+0.10 (+13%)** | |
| | **노트 조각 기준 출제** | 0.84 → 0.95 | **+0.11 (+14%)** | |
| | 프롬프트 캐싱 | 0.95 → 0.90 | -0.05 (-5%) | 문제당 비용 -34% |
| | 병렬 생성 | 0.90 → 0.91 | +0.01 (+1%) | 문제당 실제 시간 19초 → 5초 (-74%) |
| | **기능 전체** | 0.74 → 0.91 | **+0.17 (+23%)** | 비용 $0.0067 → $0.0030 (-55%), 다시 만듦 0.56 → 0.24 |
| 모델 | Claude → Gemma 4 E4B bf16 (Colab L4, vLLM) | 0.91 → 0.94 | +0.03 (+3%) | 비용 $0.0030 → $0.0017 + GPU (-43%), 시간 5초 → 7~8초 |
| 양자화 | Gemma bf16 → GGUF Q4_K_M (맥북 Ollama) | 0.94 → 0.90 | -0.04 (-4%) | 크기 15GB → 5GB (**-67%**), 시간 → 38~46초, GPU 없이 16GB 맥북에서 |
| 형식 | 질문 형식에 원인(왜 생기는지) 추가, Claude | 0.91 → 0.92 | +0.01 (+1%) | 다시 만듦 0.24 → 0.20 |
| | 같은 변경, Gemma Q4 | 0.90 → 0.98 | +0.08 (+9%) | 다시 만듦 0.35 → 0.28 (한 번만 잼) |

- 승인율을 확실히 올린 건 위키와 조각 기준 출제. 검색 기능은 검색 점수를, 캐싱·병렬은 비용·시간을 줄였다
- 기능을 다 켜면 Gemma도 0.83 → 0.94 (+0.11, +14%)로 올라, 작은 모델에도 기능이 통한다
- Gemma 원본은 Claude와 비슷하고, 4bit로 줄여도 품질은 흔들림 폭 안. 양자화 시간은 실행 환경(L4 → 맥북, 동시 4개 → 하나씩)도 같이 바뀐 값
- 채점 AI 일치율은 Claude가 만든 문제로만 쟀다. 자세한 건 [실험 보고서](reports/experiments.md) exp-035~050

## LLM Wiki

노트에서 개념 334개를 뽑아 개념 하나당 페이지 하나로 정리했다. 문제 낼 개념 고르기, 문제에서 꼭 물어야 할 것(핵심 포인트, 채점 AI 기준)에 쓴다.

개념 페이지는 `[[관련 개념]]`으로 서로 이어진다. **[🕸 위키 그래프 열기](https://woolnd.github.io/chagok/graph.html)**: 확대·이동하고, 개념에 올리면 연결된 개념만, 누르면 개념 페이지.

<a href="https://woolnd.github.io/chagok/graph.html"><img src="docs/images/wiki-graph.png" alt="위키 그래프: 개념 334개, 노트마다 색" width="100%"></a>

예를 들어 어텐션에서 LLM까지:

```mermaid
graph LR
    seq2seq --- 어텐션 --- 셀프어텐션
    셀프어텐션 --- 트랜스포머
    셀프어텐션 --- 멀티헤드["멀티헤드 어텐션"]
    트랜스포머 --- BERT & GPT
    BERT --- GPT
    BERT --- MLM
    BERT --- 사전학습
    GPT --- 사전학습
    GPT --- LLM --- RAG
    BERT --- CE["Cross-Encoder"] --- 리랭킹
    RAG --- 리랭킹
```

## 노트 검색 MCP

Claude와 대화하다가 내 노트를 바로 찾아볼 수 있다. 문제 만들 때 쓰는 검색과 위키를 그대로 쓰고, 읽기만 한다 (`src/chagok/mcp_server.py`).

| 도구 | 하는 일 | 질문 예 |
|---|---|---|
| `search_notes` | 질문과 관련된 노트 조각 3개를 출처(파일명 · 페이지)와 함께 | "내 노트에서 드롭아웃을 왜 쓰는지 찾아줘" |
| `get_concept` | 위키 개념 페이지 (정의 · 핵심 포인트 · 관련 개념 · 출처) | "Adam 개념 페이지 보여줘" |

노트에 없는 내용은 없다고 답하도록 도구 설명에 적어 두었다. 연결 방법은 [실행](#실행)에.

## 🛠 사용 기술

- **흐름**: LangGraph (검사에서 떨어지면 되돌아가고, 내 검토에서 멈춤)
- **AI**: Claude Haiku 5.5 (생성 · 검사 · 채점), LangSmith (실행 기록)
- **자체 모델**: Gemma 4 E4B GGUF Q4_K_M (llama.cpp로 양자화) → 맥북 Ollama로 주말 생성. 후보 비교(Qwen3.5-9B · Kanana-2-3B)는 Colab L4 vLLM으로 했음
- **검색**: BM25(kiwi 형태소) + bge-m3 벡터(FAISS HNSW) → RRF → bge-reranker-v2-m3
- **MCP**: MCP Python SDK (stdio) → Claude Code · Claude Desktop
- **운영**: Neon(Postgres), GitHub Actions(cron-job.org가 평일 7:30에 깨움), Resend(메일)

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

Claude Desktop은 `claude_desktop_config.json`의 `mcpServers`에 넣고 앱을 다시 켠다 (`uv`와 레포는 전체 경로로):

```json
"chagok": {
  "command": "/전체/경로/uv",
  "args": ["run", "--directory", "/전체/경로/chagok", "python", "-m", "chagok.mcp_server"]
}
```

## 더 보기

- [단계별 설명](docs/pipeline.md): 조각 · 적재 · 검색 · 생성 · 근거 루프 · 검색 루프 · 위키 · LangGraph · 메일 · 채점 AI · 운영 지표 · LangSmith · 실험
- [운영](docs/operations.md): `.env`, Neon, GitHub Actions
- [위키 그래프](https://woolnd.github.io/chagok/graph.html): `docs/graph.html` + `docs/graph.json` (위키를 만들면 `wiki.save_graph`가 다시 만듦)
- [실험 보고서](reports/experiments.md)
- [기획서](CLAUDE.md)
