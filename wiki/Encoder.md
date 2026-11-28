# Encoder

## 정의
Encoder는 RNN으로 입력 문장을 은닉 상태 벡터(hidden state vector) h로 바꾼다. 여기서는 LSTM(Long Short-Term Memory)을 쓰지만 GRU 등도 쓸 수 있다.

## 핵심 포인트
- Encoder의 출력 h는 LSTM의 마지막 은닉 상태이며, 문장을 끝까지 읽은 뒤의 상태이다.
- h는 고정 길이 벡터이다. 입력 문장이 3단어든 30단어든 h의 크기는 같으므로, 인코딩은 임의 길이의 문장을 고정 길이 벡터로 바꾸는 일이다.
- 순전파 때 Encoder의 정보가 h를 통해 Decoder로 전달되고, 역전파 때 기울기가 h를 통해 Decoder에서 Encoder로 흘러 두 LSTM을 한 번에 학습할 수 있다.

## 관련 개념
- [[Decoder]]
- [[LSTM]]
- [[고정 길이 벡터]]
- [[seq2seq]]
- [[GRU]]
- [[인코딩]]
- [[디코딩]]
- [[순환 신경망]]
- [[Embedding 계층]]
- [[순전파]]
- [[기울기 소실]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
