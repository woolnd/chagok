# Time Attention 계층

## 정의
Attention 계층은 두 단계로 계산한다. 1. Attention Weight 계층: Encoder가 출력한 각 단어의 벡터 hs와 Decoder LSTM의 은닉 상태 h를 내적해 유사도 점수 s를 구하고, 소프트맥스로 정규화해 가중치 a를 얻는다. 2. Weight Sum 계층: 이 가중치 a의 비율대로 hs의 단어 벡터들을 실제로 가중합해, 지금 필요한 입력 정보를 담은 맥락 벡터 c를 만든다. 여러 시각의 Attention 계층을 한꺼번에 처리하도록 묶은 것이 Time Attention 계층이다.

## 핵심 포인트
- 각 시각의 Attention 계층은 같은 hs를 받고, 그 시각의 h만 다르다
- 각 시각마다 Time Attention이 맥락 벡터 c를 만들고, c와 LSTM의 은닉 상태 h를 연결(concatenate)해 Affine 계층에 입력한다
- 입력 전체를 고정 길이 벡터 하나에 압축하던 seq2seq의 한계를, 매 시각 필요한 입력 정보를 새로 꺼내 쓰는 방식으로 해결했다

## 관련 개념
- [[Attention 계층]]
- [[어텐션]]
- [[seq2seq]]
- [[Encoder]]
- [[Decoder]]
- [[은닉 상태]]
- [[맥락 벡터]]
- [[가중합]]
- [[가중치 a]]
- [[점수]]
- [[내적 어텐션]]
- [[고정 길이 벡터]]
- [[Time 계층]]
- [[소프트맥스 함수]]
- [[시계열 데이터]]
- [[LSTM]]

## 출처
- 2026-11-17_attention.md#어텐션 > 5. Decoder 개선 ③: Attention 계층
- 2026-11-17_attention.md#어텐션 > 9. Attention 계층 사용 방법
