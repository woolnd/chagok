# RAG

## 정의
RAG(Retrieval-Augmented Generation)는 질문에 맞는 문서를 먼저 검색한 뒤, 찾은 문서를 근거로 LLM이 답변을 생성하는 방식이다.

## 핵심 포인트
- 질문 → Encoder 계열 임베딩 모델(Bi-Encoder)이 관련 문서 후보를 검색한다
- Cross-Encoder 리랭커가 후보의 순서를 정밀하게 조정한다
- Decoder 계열 LLM(GPT 등)이 찾은 문서를 근거로 답변을 생성한다
- BERT 계열은 '찾는' 역할, GPT 계열은 '답하는' 역할로 함께 쓰인다

## 관련 개념
- [[Bi-Encoder]]
- [[Cross-Encoder]]
- [[리랭킹]]
- [[LLM]]
- [[BERT]]
- [[GPT]]

## 출처
- 2026-11-27_bert_gpt.md#BERT와 GPT > 7. 왜 지금 LLM은 GPT 구조인가
