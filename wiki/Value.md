# Value

## 정의
Value는 Scaled Dot-Product Attention에서 실제로 가져올 정보를 담은 벡터다. 입력 단어 벡터 x에 가중치 행렬 W_V를 곱해 V = X × W_V로 만든다.

## 핵심 포인트
- Value는 실제로 가져올 정보를 나타내며, 가중합의 대상이 된다
- Q, K, V는 각 단어 벡터 X에 서로 다른 가중치 행렬 W_Q, W_K, W_V를 곱해 따로 만든다
- Attention(Q, K, V) = softmax(Q × Kᵀ / √d_k) × V에서 V는 소프트맥스 가중치로 가중합된다

## 관련 개념
- [[Query]]
- [[Scaled Dot-Product Attention]]
- [[멀티헤드 어텐션]]
- [[셀프어텐션]]
- [[트랜스포머]]

## 출처
- 2026-11-17_attention.md#어텐션 > 14. 트랜스포머의 구조
