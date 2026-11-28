# Decoder

## 정의
Decoder는 앞에서 만든 RNN 언어 모델과 구조가 똑같다. 차이는 단 하나, LSTM 계층이 처음에 Encoder의 h를 받는다는 것이다.

## 핵심 포인트
- 언어 모델에서는 LSTM이 아무것도 받지 않고 0벡터에서 시작했다. Decoder는 h에서 시작한다.
- Decoder는 'h라는 조건이 주어진 언어 모델'이다.
- <eos>는 Decoder에게 생성 시작 신호이며, Decoder가 <eos>를 출력하면 생성을 멈추는 종료 신호이기도 하다.

## 관련 개념
- [[Encoder]]
- [[seq2seq]]
- [[언어 모델]]
- [[LSTM]]
- [[은닉 상태]]
- [[<eos>]]
- [[RNN 언어 모델]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
