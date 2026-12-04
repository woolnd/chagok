# NSP

## 정의
NSP(Next Sentence Prediction)는 두 문장을 주고, B가 A의 실제 다음 문장인지 맞히게 하는 사전학습 문제다.

## 핵심 포인트
- 두 문장을 주고 B가 A의 실제 다음 문장인지(IsNext) 아닌지(NotNext) 맞히는 이진 분류 문제다.
- [CLS] 위치의 벡터로 이진 분류를 한다.
- 두 문장의 관계를 이해해야 하는 문제(예: 질의응답)를 위해 넣었지만, 이후 RoBERTa(2019) 연구에서 NSP를 빼도 성능이 떨어지지 않거나 오히려 좋아져 이후 BERT 계열 모델들은 NSP를 빼거나 다른 문제로 바꾸었다.

## 관련 개념
- [[BERT]]
- [[MLM]]
- [[Encoder]]
- [[이진 분류]]
- [[사전학습]]
- [[자기지도 학습]]

## 출처
- 2026-11-27_bert_gpt.md#BERT와 GPT > 3. BERT
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 3. BERT 미세조정
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 3. BERT 미세조정 > [CLS] 벡터를 출력층에 넣는 이유
- 2026-11-27_bert_gpt.md#BERT와 GPT > 8. 그 밖의 모델들
- 2026-11-27_bert_gpt.md#BERT와 GPT > 6. BERT와 GPT 비교 > 한눈에 보기
