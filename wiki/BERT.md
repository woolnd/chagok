# BERT

## 정의
BERT(Bidirectional Encoder Representations from Transformers)는 2018년 구글이 발표했다. 이름 그대로 트랜스포머의 Encoder만 쌓아, 문장을 양방향(bidirectional)으로 보고 이해하는 모델이다.

## 핵심 포인트
- MLM: 입력 토큰의 15%를 골라 맞히며, 고른 토큰은 80% [MASK], 10% 무작위 단어, 10% 그대로 둔다
- NSP: 두 문장을 주고 B가 A의 실제 다음 문장인지(IsNext/NotNext, 50%씩) [CLS] 벡터로 이진 분류한다
- 입력은 토큰 임베딩, 세그먼트 임베딩, 위치 임베딩을 더한 것이며 [CLS]는 문장 전체의 대표 벡터로 쓰인다

## 관련 개념
- [[트랜스포머]]
- [[Encoder]]
- [[셀프어텐션]]
- [[MLM]]
- [[NSP]]
- [[CBOW 모델]]
- [[word2vec]]
- [[사전학습]]
- [[LLM]]
- [[GPT]]
- [[문맥적 임베딩]]
- [[위치 인코딩]]

## 출처
- 2026-11-27_bert_gpt.md#BERT와 GPT > 3. BERT
- 2026-11-27_bert_gpt.md#BERT와 GPT > 4. BERT 미세조정과 활용 > Cross-Encoder와 Bi-Encoder
- 2026-11-27_bert_gpt.md#BERT와 GPT > 4. BERT 미세조정과 활용 > BERT의 약점
- 2026-11-27_bert_gpt.md#BERT와 GPT > 4. BERT 미세조정과 활용 > 미세조정: 출력층만 바꿔 끼운다
- 2026-11-27_bert_gpt.md#BERT와 GPT > 7. 왜 지금 LLM은 GPT 구조인가 > 그래도 BERT 계열이 쓰이는 곳
- 2026-11-27_bert_gpt.md#BERT와 GPT > 6. BERT와 GPT 비교 > 왜 BERT는 생성을, GPT는 양방향 이해를 못 하나
- 2026-11-27_bert_gpt.md#BERT와 GPT > 8. 그 밖의 모델들
- 2026-11-27_bert_gpt.md#BERT와 GPT > 4. BERT 미세조정과 활용
- 2026-11-27_bert_gpt.md#BERT와 GPT > 6. BERT와 GPT 비교 > 한눈에 보기
