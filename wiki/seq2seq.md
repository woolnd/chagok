# seq2seq

## 정의
주어진 시계열 데이터를 또 다른 시계열 데이터로 바꾸는 문제를 2개의 RNN으로 푸는 방법이다. Encoder-Decoder 모델이라고도 한다.

## 핵심 포인트
- Encoder는 입력 문장을 고정 길이 벡터 h로 인코딩하고, Decoder는 h를 받아 출력 문장을 생성한다
- Decoder는 h가 조건으로 주어진 RNN 언어 모델과 구조가 같으며, 첫 LSTM 계층이 Encoder의 h를 받는다는 점만 다르다
- 고정 길이 벡터 h에 긴 문장의 정보를 모두 담아야 하므로 문장이 길어질수록 정보 손실이 생기며, 이를 해결하는 방법이 어텐션이다

## 관련 개념
- [[Encoder]]
- [[Decoder]]
- [[Encoder-Decoder 모델]]
- [[고정 길이 벡터]]
- [[<eos>]]
- [[RNN 언어 모델]]
- [[LSTM]]
- [[어텐션]]
- [[시계열 데이터]]
- [[순환 신경망(RNN)]]
- [[은닉 상태]]
- [[교사 강요]]
- [[역전파]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
- 2026-11-17_attention.md#어텐션 > 1. seq2seq의 문제점
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 7. seq2seq를 이용하는 애플리케이션
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 6. seq2seq 개선
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 4. seq2seq 구현 > seq2seq 클래스
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 4. seq2seq 구현
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 5. seq2seq 학습과 평가
