# RMSProp

## 정의
RMSProp(Root Mean Square Propagation)은 AdaGrad의 문제를 개선한 방법이다. 과거 기울기를 모두 똑같이 더하지 않고, 먼 과거의 기울기는 점점 잊고 최근 기울기를 크게 반영한다. 이를 지수이동평균(EMA, Exponential Moving Average)이라 한다.

## 핵심 포인트
- h ← ρh + (1 − ρ) ∂L/∂W ⊙ ∂L/∂W 로 갱신하며, ρ는 보통 0.9로 잡는다.
- AdaGrad는 h가 계속 커지기만 해서 1/√h가 0에 가까워지고 갱신이 거의 멈추는데, RMSProp은 h가 무한히 커지지 않아 학습이 멈추지 않는다.
- 모멘텀이 방향을, AdaGrad·RMSProp이 매개변수별 보폭을 개선했고, RMSProp의 2차 모멘트 아이디어는 Adam에 쓰인다.

## 관련 개념
- [[AdaGrad]]
- [[지수이동평균]]
- [[학습률]]
- [[옵티마이저]]
- [[Adam]]
- [[모멘텀]]
- [[비등방성 함수]]
- [[확률적 경사 하강법]]
- [[기울기]]

## 출처
- 2026-10-19_learning_techniques.md#학습 관련 기술들 > 1. 매개변수 갱신
