# <eos>

## 정의
seq2seq는 시계열 데이터를 다른 시계열 데이터로 바꾸는 문제를 2개의 RNN으로 푸는 방법이다. Encoder-Decoder 모델이라고도 한다.

## 핵심 포인트
- Encoder는 입력 문장을 은닉 상태 벡터 h로 인코딩하고, Decoder는 h를 받아 출력 문장을 생성한다.
- h는 고정 길이 벡터이므로 입력 문장의 길이와 관계없이 크기가 같다.
- Decoder는 h에서 시작하는 RNN 언어 모델이며, <eos>는 생성 시작 신호이자 종료 신호다.
- h가 가교 역할을 하여 순전파는 Encoder에서 Decoder로, 역전파는 Decoder에서 Encoder로 흐르므로 두 LSTM을 한 번에 학습할 수 있다.

## 관련 개념
- [[언어 모델]]
- [[Encoder]]
- [[Decoder]]
- [[고정 길이 벡터]]
- [[LSTM]]
- [[은닉 상태]]
- [[순환 신경망]]
- [[GRU]]
- [[word2vec]]
- [[인코딩]]
- [[디코딩]]
- [[Embedding 계층]]
- [[순전파]]
- [[기울기]]
- [[어텐션]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
