# Time 계층

## 정의
기존 계층(Embedding, Affine, Softmax with Loss 등)에 시간 축을 추가해 T개 시각의 데이터를 (N, T, …) 형태로 한꺼번에 처리하도록 확장한 계층. 이름 앞에 "Time"을 붙인다.

## 핵심 포인트
- Time Embedding, Time RNN, Time Affine, Time Softmax with Loss가 RNNLM을 구성하는 계층이며 각각 어떻게 계산되는지(독립 계산 vs 시각 순서대로 계산)
- 모든 Time 계층에서 가중치는 모든 시각이 공유한다
- Time Softmax with Loss는 시각마다 손실을 구한 뒤 손실들의 평균을 최종 손실로 쓰며, 확률(출력)은 합치지 않는다

## 관련 개념
- [[순환 신경망(RNN)]]
- [[RNN 언어 모델]]
- [[Embedding 계층]]
- [[은닉 상태]]
- [[가중치 공유]]
- [[시계열 데이터]]
- [[언어 모델]]

## 출처
- 2026-11-05_rnn.md#순환 신경망(RNN) > 6. Time 계층
