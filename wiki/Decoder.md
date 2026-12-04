# Decoder

## 정의
seq2seq(sequence to sequence)는 2개의 RNN으로 시계열 데이터를 다른 시계열 데이터로 바꾸는 방법이며, Encoder-Decoder 모델이라고도 한다. Encoder는 입력 문장을 은닉 상태 벡터 h로 바꾸고, Decoder는 h를 받아 출력 문장을 생성한다.

## 핵심 포인트
- Decoder는 언어 모델과 구조가 같고, 차이는 첫 LSTM 계층이 Encoder의 h를 초기 은닉 상태로 받는다는 점이다
- Encoder와 Decoder 사이를 오가는 정보는 h 하나뿐이며, Decoder의 기억 셀은 0에서 시작한다
- 학습 시에는 교사 강요로 정답 단어를 입력하고, 생성 시에는 <eos>에서 시작해 생성한 단어를 다음 입력으로 넣는다

## 관련 개념
- [[Encoder]]
- [[Encoder-Decoder 모델]]
- [[LSTM]]
- [[은닉 상태]]
- [[고정 길이 벡터]]
- [[<eos>]]
- [[교사 강요]]
- [[노출 편향]]
- [[시계열 데이터]]
- [[Embedding 계층]]
- [[RNN 언어 모델]]

## 출처
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 2. seq2seq
- 2026-11-11_rnn_text_generation.md#RNN을 사용한 문장 생성 > 4. seq2seq 구현
- 2026-11-17_attention.md#어텐션 > 1. seq2seq의 문제점
- 2026-11-17_attention.md#어텐션 > 18. Encoder 블록과 Decoder 블록
- 2026-11-17_attention.md#어텐션 > 3. Decoder 개선 ①: 선택을 가중합으로 > 사람은 어떻게 번역하나?
- 2026-11-17_attention.md#어텐션 > 19. 출력층과 추론 > 출력층과 학습, 추론
