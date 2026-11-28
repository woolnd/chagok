# GNMT

## 정의
GNMT(Google Neural Machine Translation)는 2016년부터 구글 번역이 사용하는 신경망 번역이다.

## 핵심 포인트
- GNMT도 어텐션을 갖춘 seq2seq처럼 Encoder, Decoder, Attention으로 구성된다
- LSTM 계층을 8층으로 다층화하고, 양방향 LSTM은 Encoder의 첫 번째 계층에만 적용한다
- skip 연결과 다수의 GPU 분산 학습을 사용한다
- 기존 구문 기반 기계 번역(PBMT)보다 번역 품질을 크게 끌어올려 사람의 번역에 가까워졌다
- 대량의 학습 데이터가 필요하고 모델 하나를 학습하는 데 100개 가까운 GPU로 6일이 걸릴 만큼 컴퓨팅 자원이 많이 든다

## 관련 개념
- [[seq2seq]]
- [[Encoder]]
- [[Decoder]]
- [[어텐션]]
- [[LSTM]]
- [[양방향 LSTM]]
- [[신경망 기계 번역]]
- [[얼라인먼트]]

## 출처
- 2026-11-17_attention.md#어텐션 > 11. 구글 신경망 기계 번역(GNMT)
