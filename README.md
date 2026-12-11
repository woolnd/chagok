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
        PK["개념 고르기<br/>오래 안 낸 것"] --> S["검색<br/>BM25 + 벡터 → 리랭크"]
        S --> J{"조각이<br/>충분한가"}
        J -- 부족 --> S
        J -- 충분 --> G["문제 만들기<br/>Claude"]
        G --> C{"AI 검사<br/>근거 · 명확함"}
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

| 실제 승인율 | 검색 R@1 | 다시 만든 비율 | 문제당 비용 | 문제당 시간 |
|---|---|---|---|---|
| **0.89** (8/9, 첫 주말) | 0.87 | 0.00 | 약 $0.002 | 약 13초 |

검색·다시 만든 비율·비용·시간은 exp-004(`###` 소제목 단위로 자르기, 지금 운영 값) 측정값. 목표는 실제 승인율 0.85 이상. 실험 기록은 [reports/experiments.md](reports/experiments.md)

주말 검토를 기다리지 않고 **채점 AI로 승인율을 추정**한다. 내 판정 55건과 일치 **0.89 · 0.91** (목표 0.85). 수식이 있으면 코드로 바로 반려하고, 위키 핵심 포인트를 "꼭 물어야 할 것" 기준으로 준다. 생성·검사·채점 지시문을 정리한 뒤 추정 승인율 0.40 → **0.80** (exp-015, 같은 채점 AI로 비교)

## 공개 모델 직접 서빙 (Claude와 비교)

생성 모델만 바꿔 끼워, 직접 띄운 공개 모델이 Claude와 얼마나 차이 나는지 잰다. 운영 기본값은 Claude, 파인튜닝은 하지 않는다.

- **모델 고르기**: 맥북에서도 돌릴 수 있는 2026년 공개 모델(10B 이하) 3개를 Colab L4에서 vLLM으로 띄우고, 맥북에서 터널로 불렀다. 검색 결과를 저장해 모든 모델에 같은 입력을 넣고, 검사·채점은 Claude로 같게
- 개념 50개 중 승인 (같은 설정 두 번):

| 모델 | 승인 | 근거 통과 | 메모 |
|---|---|---|---|
| Claude Haiku 5.5 (API) | 45 · 47 | 0.98 · 1.00 | 기준 |
| **Gemma 4 E4B** | **36 · 38** | 0.98 · 0.96 | 안정적, 후보로 고름 |
| Qwen3.5-9B | 30 · 21 | 0.90 · 0.86 | 실행마다 크게 흔들림, 한자·러시아어 섞임 |
| Kanana-2-3B | 19 · 16 | 0.72 · 0.60 | 절반 넘게 버려짐 |

- **Gemma에 맞춰 다듬기**: 반려 이유가 수식(LaTeX)·질문 두 개 묶기라, 수식 코드 검사에 LaTeX를 더하고 생성 지시문에 두 줄(질문은 한 가지만, 답안은 수식 없이 말로)을 넣었다. Claude는 그대로, Gemma는 36·38 → **42**

| (같은 지시문) | 개념 50개 중 승인 | 근거 통과 | 문제당 시간 | 문제당 비용 |
|---|---|---|---|---|
| Claude Haiku 5.5 (API) | 44 | 1.00 | 2.8초 | $0.0019 |
| Gemma 4 E4B (L4 bf16) | 42 | 1.00 | 7.3초 | 약 $0.0015 (검사·채점 Claude + GPU) |

품질 차이는 같은 설정 반복의 흔들림 폭(2개) 안. Gemma는 L4 메모리가 빠듯해 CUDA 그래프를 끄고 돌려 시간은 참고용. 다음은 양자화(4bit)로 맥북에서도 이만큼 나오는지 잰다. 자세한 건 [실험 보고서](reports/experiments.md) exp-023~034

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

## 🛠 사용 기술

- **흐름**: LangGraph (검사에서 떨어지면 되돌아가고, 내 검토에서 멈춤)
- **AI**: Claude Haiku 5.5 (생성 · 검사 · 채점), LangSmith (실행 기록)
- **자체 모델 비교**: vLLM (Colab L4, OpenAI 호환 API) + cloudflared 터널, Gemma 4 E4B · Qwen3.5-9B · Kanana-2-3B
- **검색**: BM25(kiwi 형태소) + bge-m3 벡터(FAISS HNSW) → RRF → bge-reranker-v2-m3
- **운영**: Neon(Postgres), GitHub Actions(cron-job.org가 평일 7:30에 깨움), Resend(메일)

## 실행

```bash
uv sync
uv run --env-file .env python -m chagok.graph   # 주말: 문제 만들고 바로 검토 (a 승인 / r 반려 / s 나중에)
```

평일 메일은 cron-job.org가 깨우는 GitHub Actions가 보낸다. `.env` 설정과 운영 구조는 [docs/operations.md](docs/operations.md)

## 더 보기

- [단계별 설명](docs/pipeline.md): 조각 · 적재 · 검색 · 생성 · 근거 루프 · 검색 루프 · 위키 · LangGraph · 메일 · 채점 AI · 운영 지표 · LangSmith · 실험
- [운영](docs/operations.md): `.env`, Neon, GitHub Actions
- [위키 그래프](https://woolnd.github.io/chagok/graph.html): `docs/graph.html` + `docs/graph.json` (위키를 만들면 `wiki.save_graph`가 다시 만듦)
- [실험 보고서](reports/experiments.md)
- [기획서](CLAUDE.md)
