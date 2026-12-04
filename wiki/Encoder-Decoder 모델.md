# Encoder-Decoder 모델

## 정의
seq2seq는 Encoder-Decoder 모델이라고도 한다. word2vec에서 본 인코딩(encoding)과 디코딩(decoding)을 그대로 이름에 쓴 것이다. Encoder는 RNN으로 입력 문장을 은닉 상태 벡터(hidden state vector) h로 바꾸고, Decoder는 h를 받아 출력 문장을 생성한다.

## 핵심 포인트
- Encoder의 출력 h는 LSTM의 마지막 은닉 상태이며, 입력 문장의 정보가 모두 담긴 고정 길이 벡터다
- 입력 문장의 길이와 관계없이 h의 크기는 같다. 인코딩은 임의 길이의 문장을 고정 길이 벡터로 바꾸는 일이다
- Decoder는 RNN 언어 모델과 구조가 같고, 첫 LSTM 계층이 Encoder의 h를 받는다는 점만 다르다. <eos>는 생성 시작 신호이자 종료 신호이다

## 관련 개념
- [[Encoder]]
- [[Decoder]]
- [[seq2seq]]
- [[고정 길이 벡터]]
- [[<eos>]]
- [[RNN 언어 모델]]
- [[은닉 상태]]
- [[LSTM]]
- [[인코딩]]
- [[디코딩]]
- [[시계열 데이터]]
- [[순환 신경망(RNN)]]
- [[Embedding 계층]]
- [[역전파]]
- [[word2vec]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 4. seq2seq 구현 > Encoder 클래스
- 2026-11-17_attention.md#어텐션 > 20. 트랜스포머의 성과와 그 이후 > 트랜스포머 이후
