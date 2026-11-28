# RNN 언어 모델

## 정의
RNN 언어 모델(RNNLM, RNN Language Model)은 다음 순서로 쌓는다. Time Embedding → Time RNN → Time Affine → Time Softmax with Loss. 각 시각마다 단어를 넣으면, 그 시각까지 본 단어들로 다음 단어를 예측한다.

## 핵심 포인트
- 각 Time 계층은 T개 시각을 한꺼번에 처리하며 (N, T, …) 형태의 데이터를 받는다. 이름 앞에 "Time"을 붙인다.
- Time RNN은 이전 시각의 은닉 상태를 이어받아야 하므로 시각 순서대로 계산하고, Time Embedding과 Time Affine은 시각마다 독립적으로 한 번에 계산한다.
- Time Softmax with Loss는 시각마다 손실을 따로 구한 뒤 그 평균을 최종 손실로 쓴다. 확률(출력)은 합치지 않고 손실만 평균 낸다.

## 관련 개념
- [[Embedding 계층]]
- [[Time 계층]]
- [[은닉 상태]]
- [[순환 신경망]]
- [[언어 모델]]
- [[조건부 확률]]
- [[퍼플렉서티]]
- [[BPTT]]
- [[Truncated BPTT]]
- [[소프트맥스 함수]]
- [[교차 엔트로피 오차]]
- [[가중치 공유 (언어 모델)]]

## 출처
- 2026-11-05_rnn.md#순환 신경망(RNN) > 6. Time 계층
