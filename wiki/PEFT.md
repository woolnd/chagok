# PEFT

## 정의
PEFT(Parameter-Efficient Fine-Tuning)는 원래 모델의 가중치는 전부 고정하고, 적은 수의 매개변수를 새로 추가해서 그것만 학습한다. 보통 전체 매개변수의 1% 이하만 학습한다.

## 핵심 포인트
- 원래 모델의 가중치는 모두 고정하고 새로 추가한 매개변수만 학습하며, 보통 전체의 1% 이하를 학습한다.
- 효과는 메모리와 계산이 크게 줄어드는 것, 원래 모델에 문제별 작은 추가 파일만 바꿔 끼워 문제 전환이 쉬운 것, 원래 가중치를 건드리지 않아 파괴적 망각이 적은 것이다.
- 기울기와 옵티마이저 상태는 추가 매개변수에 대해서만 저장하면 된다.

## 관련 개념
- [[전체 파인튜닝]]
- [[사전학습]]
- [[Adapter]]
- [[LoRA]]
- [[QLoRA]]
- [[Prompt Tuning]]
- [[Prefix Tuning]]

## 출처
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 2. 미세조정 방식 > PEFT
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 6. PEFT 방식 비교
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > Adapter
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 7. 미세조정 vs 프롬프트 vs RAG
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > 프롬프트형: Prompt Tuning과 Prefix Tuning
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > Prefix Tuning: 모든 층에 벡터를 붙인다
