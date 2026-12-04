# LLM

## 정의
오늘날 LLM(Large Language Model)이 다음 토큰을 하나씩 예측하는 방식은 결국 언어 모델(앞 단어들이 주어졌을 때 다음 단어의 확률 예측)을 트랜스포머 Decoder로 구현한 것이다.

## 핵심 포인트
- 트랜스포머는 계산량을 줄이고 GPU 병렬 계산의 혜택을 더 많이 누려 GNMT보다 학습 시간을 크게 줄였다
- 트랜스포머의 Encoder만 쓴 대표 모델은 BERT, Decoder만 쓴 대표 모델은 GPT이다
- 셀프어텐션은 문장 길이 n에 대해 O(n²)의 계산량과 메모리를 가져 아주 긴 입력 처리가 약점이다

## 관련 개념
- [[언어 모델]]
- [[트랜스포머]]
- [[Decoder]]
- [[BERT]]
- [[GPT]]
- [[셀프어텐션]]
- [[RNN 언어 모델]]
- [[seq2seq]]
- [[어텐션]]

## 출처
- 2026-11-17_attention.md#어텐션 > 20. 트랜스포머의 성과와 그 이후
- 2026-12-03_agent_rag.md#LLM 에이전트와 RAG > 6. 에이전트 > Function Calling: LLM이 도구를 쓰는 방법
- 2026-10-26_word_representation.md#자연어와 단어의 분산 표현 > 4. 말뭉치와 전처리 > LLM과 토큰 수
- 2026-12-03_agent_rag.md#LLM 에이전트와 RAG > 1. LLM을 더 잘 쓰는 세 가지 방향
