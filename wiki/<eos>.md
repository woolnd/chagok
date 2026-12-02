# <eos>

## 정의
Encoder-Decoder 모델은 seq2seq라고도 하며, 2개의 RNN으로 시계열 데이터를 다른 시계열 데이터로 바꾸는 방법이다. Encoder가 입력 문장을 벡터 h로 인코딩하고, Decoder가 h를 받아 출력 문장을 생성한다.

## 핵심 포인트
- Encoder는 입력 문장을 마지막 LSTM의 은닉 상태 h로 바꾸며, h는 임의 길이의 문장을 고정 길이 벡터로 바꾼 것이다
- Decoder는 RNN 언어 모델과 구조가 같고, 첫 LSTM 계층이 Encoder의 h를 받는다는 점만 다르다
- <eos>는 Decoder에게 생성 시작 신호이자 출력 시 생성을 멈추는 종료 신호이다

## 관련 개념
- [[seq2seq]]
- [[Encoder]]
- [[Decoder]]
- [[Encoder-Decoder 모델]]
- [[고정 길이 벡터]]
- [[LSTM]]
- [[RNN 언어 모델]]
- [[은닉 상태]]
- [[인코딩]]
- [[디코딩]]
- [[시계열 데이터]]
- [[순환 신경망(RNN)]]
- [[Embedding 계층]]
- [[word2vec]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
