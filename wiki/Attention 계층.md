# Attention 계층

## 정의
지금까지 본 두 계산을 합친 것이 Attention 계층이다. Attention 계층은 두 단계로 계산한다.

## 핵심 포인트
- Attention Weight 계층: Encoder 출력 hs와 Decoder LSTM의 은닉 상태 h를 내적해 유사도 점수 s를 구하고, 소프트맥스로 정규화해 가중치 a를 얻는다.
- Weight Sum 계층: 가중치 a의 비율대로 hs를 가중합해 필요한 입력 정보를 담은 맥락 벡터 c를 만든다.
- Attention 계층은 Decoder의 LSTM과 Affine 계층 사이에 들어가며, c와 h를 연결(concatenate)해 Affine 계층에 입력한다.

## 관련 개념
- [[LSTM]]
- [[seq2seq]]
- [[Encoder-Decoder 모델]]
- [[Time Attention 계층]]
- [[내적 어텐션]]
- [[맥락 벡터]]
- [[가중합]]
- [[소프트맥스 함수]]
- [[기울기 소실]]
- [[Encoder]]
- [[Decoder]]
- [[은닉 상태]]
- [[가중치 a]]
- [[점수]]

## 출처
- 2026-11-17_attention.md#어텐션 > 5. Decoder 개선 ③: Attention 계층
- 2026-11-17_attention.md#어텐션 > 6. 어텐션을 갖춘 seq2seq의 역전파
- 2026-11-17_attention.md#어텐션 > 9. Attention 계층 사용 방법
- 2026-11-17_attention.md#어텐션 > 4. Decoder 개선 ②: 가중치 a 구하기 > 어디에 주목할지는 어떻게 학습되나?
