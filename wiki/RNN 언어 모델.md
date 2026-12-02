# RNN 언어 모델

## 정의
RNN 언어 모델(RNNLM, RNN Language Model)은 Time Embedding, Time RNN, Time Affine, Time Softmax with Loss 계층을 순서대로 쌓아 만든다.

## 핵심 포인트
- 각 시각마다 단어를 넣으면 그 시각까지 본 단어들로 다음 단어를 예측한다
- Time Embedding, Time Affine은 시각마다 독립적으로 계산하고, Time RNN은 이전 시각의 은닉 상태를 이어받아 시각 순서대로 계산한다
- Time 계층들은 모든 시각이 가중치를 공유하며, Time Softmax with Loss는 시각별 손실의 평균을 최종 손실로 쓴다

## 관련 개념
- [[순환 신경망(RNN)]]
- [[언어 모델]]
- [[시계열 데이터]]
- [[은닉 상태]]
- [[Embedding 계층]]
- [[Time 계층]]
- [[가중치 공유]]
- [[BPTT]]
- [[퍼플렉서티]]
- [[교차 엔트로피 오차]]
- [[단어 임베딩]]
- [[조건부 언어 모델]]

## 출처
- 2026-11-05_rnn.md#순환 신경망(RNN) > 6. Time 계층
