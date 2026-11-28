# seq2seq

## 정의
seq2seq(sequence to sequence)는 시계열 데이터를 다른 시계열 데이터로 바꾸는 문제를 2개의 RNN으로 푸는 방법이다. Encoder-Decoder 모델이라고도 한다.

## 핵심 포인트
- Encoder는 입력 문장을 LSTM으로 읽어 마지막 은닉 상태 h라는 고정 길이 벡터로 인코딩한다.
- Decoder는 언어 모델과 구조가 같고, 첫 LSTM 계층이 Encoder의 h를 받아 출력 문장을 생성한다.
- <eos>는 Decoder에게 생성 시작 신호이자 출력되면 생성을 멈추는 종료 신호로 쓰인다.
- 은닉 상태 h가 두 LSTM을 잇는 가교이며, 기울기도 h를 통해 Decoder에서 Encoder로 흘러 두 LSTM을 한 번에 학습할 수 있다.

## 관련 개념
- [[RNN 언어 모델]]
- [[Embedding 계층]]
- [[LSTM]]
- [[은닉 상태]]
- [[고정 길이 벡터]]
- [[Encoder]]
- [[Decoder]]
- [[<eos>]]
- [[언어 모델]]
- [[인코딩]]
- [[디코딩]]
- [[시계열 데이터]]
- [[순환 신경망]]
- [[어텐션]]
- [[BPTT]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
