# Prompt Tuning

## 정의
Prompt Tuning(2021)은 지시문 자리를 학습되는 벡터(소프트 프롬프트, soft prompt) 몇십 개로 바꾸고, 그 벡터만 학습한다. 입력 문장은 평소처럼 단어 벡터로 들어간다.

## 핵심 포인트
- 학습 시 모델 가중치는 전부 고정하고, 역전파로 지시문 벡터 v1~v20의 값만 갱신한다.
- 학습할 매개변수는 20 × 768 = 15,360개뿐이다.
- 사람이 단어로 쓰는 하드 프롬프트와 달리 소프트 프롬프트는 연속적인 값이라 사람이 읽을 수 없다.
- 지시문 벡터만 저장해 두고 바꿔 끼우면 같은 모델이 다른 일을 할 수 있다.
- 학습할 매개변수가 매우 적지만 모델이 충분히 클 때 효과가 좋다.

## 관련 개념
- [[PEFT]]
- [[LLM]]
- [[역전파]]
- [[경사법]]
- [[프롬프트 엔지니어링]]
- [[Prefix Tuning]]
- [[LoRA]]
- [[Adapter]]
- [[사전학습]]
- [[파인튜닝]]

## 출처
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > Prompt Tuning: 지시문을 벡터로 학습한다
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > 프롬프트형: Prompt Tuning과 Prefix Tuning
