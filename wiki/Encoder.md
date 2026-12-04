# Encoder

## 정의
Encoder는 RNN으로 입력 문장을 은닉 상태 벡터(hidden state vector) h로 바꾼다. 여기서는 LSTM(Long Short-Term Memory)을 쓰지만 GRU 등도 쓸 수 있다.

## 핵심 포인트
- Encoder의 출력 h는 LSTM의 마지막 은닉 상태이며, 문장을 끝까지 읽은 뒤의 상태다.
- h는 고정 길이 벡터이므로 입력 문장이 3단어든 30단어든 크기가 같다. 즉 인코딩은 임의 길이의 문장을 고정 길이 벡터로 바꾸는 일이다.
- Encoder 클래스는 Time Embedding과 Time LSTM으로 구성되며, 마지막 시각의 은닉 상태만 꺼내 h로 Decoder에 보낸다.

## 관련 개념
- [[seq2seq]]
- [[Encoder-Decoder 모델]]
- [[고정 길이 벡터]]
- [[LSTM]]
- [[은닉 상태]]
- [[Embedding 계층]]
- [[Decoder]]
- [[인코딩]]
- [[디코딩]]
- [[시계열 데이터]]
- [[RNN 언어 모델]]
- [[기억 셀]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 4. seq2seq 구현
- 2026-11-17_attention.md#어텐션 > 1. seq2seq의 문제점
- 2026-11-17_attention.md#어텐션 > 18. Encoder 블록과 Decoder 블록
- 2026-11-17_attention.md#어텐션 > 6. 어텐션을 갖춘 seq2seq의 역전파 > Encoder의 hs: 모든 시각에서 기울기를 받는다
- 2026-11-17_attention.md#어텐션 > 2. Encoder 개선 > 모든 시각의 은닉 상태 이용하기
