# Time Attention 계층

## 정의
여러 시각의 Attention 계층을 한꺼번에 처리하도록 묶은 것이 Time Attention 계층이다. 각 시각의 Attention 계층은 같은 hs를 받고, 그 시각의 h만 다르다.

## 핵심 포인트
- 각 시각마다 Decoder LSTM의 은닉 상태 h와 Encoder 출력 hs를 내적해 유사도 점수를 구하고, 소프트맥스로 가중치 a를 만든 뒤 가중합으로 맥락 벡터 c를 얻는다.
- Time Attention 계층의 출력 c와 LSTM 은닉 상태 h를 연결(concatenate)해 Time Affine 계층에 입력한다.
- 고정 길이 벡터 하나에 입력 전체를 압축하던 seq2seq의 한계를, 매 시각 필요한 입력 정보를 새로 꺼내 쓰는 방식으로 해결한다.

## 관련 개념
- [[어텐션]]
- [[맥락 벡터]]
- [[seq2seq]]
- [[내적 어텐션]]
- [[Encoder]]
- [[Decoder]]
- [[은닉 상태]]
- [[소프트맥스 함수]]
- [[LSTM]]
- [[Time 계층]]
- [[얼라인먼트]]

## 출처
- 2026-11-17_attention.md#어텐션 > 5. Decoder 개선 ③: Attention 계층
