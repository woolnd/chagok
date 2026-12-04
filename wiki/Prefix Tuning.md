# Prefix Tuning

## 정의
Prefix Tuning(2021)은 입력층뿐 아니라 모든 층의 어텐션에 학습되는 벡터를 붙여, Prompt Tuning보다 표현력이 높다.

## 핵심 포인트
- Prompt Tuning은 벡터를 입력층에만 붙이지만, Prefix Tuning은 모든 층의 어텐션마다 K, V 앞에 학습되는 벡터를 붙인다.
- Prefix Tuning은 층마다 자기 전용 벡터를 가지므로, 각 층의 어텐션이 학습된 K, V를 직접 참고해 모델 동작을 층마다 직접 조정할 수 있다.
- 매개변수 수: Prompt Tuning은 20개×768=15,360개, Prefix Tuning은 12층×20개×2(K, V)×768=368,640개로 늘어나지만 모델 전체(1억 개 이상)에 비하면 여전히 아주 작다.

## 관련 개념
- [[Prompt Tuning]]
- [[PEFT]]
- [[어텐션]]
- [[KV 캐시]]
- [[Key]]
- [[Value]]
- [[Query]]
- [[Adapter]]
- [[LoRA]]

## 출처
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > Prefix Tuning: 모든 층에 벡터를 붙인다
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > 프롬프트형: Prompt Tuning과 Prefix Tuning
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 5. PEFT의 대표 방식 > Prompt Tuning: 지시문을 벡터로 학습한다
