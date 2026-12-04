# GNMT

## 정의
GNMT(Google Neural Machine Translation)는 2016년부터 구글 번역이 사용하는 신경망 번역 방식이다.

## 핵심 포인트
- GNMT는 Encoder, Decoder, Attention으로 구성되며 어텐션을 갖춘 seq2seq와 같은 구조다.
- 번역 정확도를 높이기 위해 LSTM 8층 다층화, Encoder 첫 번째 계층만 양방향 LSTM, skip 연결, 다수 GPU 분산 학습이 더해졌다.
- 기존 구문 기반 기계 번역(PBMT)보다 번역 품질이 크게 향상되어 사람의 번역에 가까워졌지만, 대량의 학습 데이터와 많은 컴퓨팅 자원이 필요하다.

## 관련 개념
- [[seq2seq]]
- [[Encoder-Decoder 모델]]
- [[Encoder]]
- [[Decoder]]
- [[어텐션]]
- [[양방향 LSTM]]
- [[LSTM]]

## 출처
- 2026-11-17_attention.md#어텐션 > 11. 구글 신경망 기계 번역(GNMT)
- 2026-11-17_attention.md#어텐션 > 20. 트랜스포머의 성과와 그 이후 > 성과와 의의
