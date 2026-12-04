# GPT

## 정의
GPT(Generative Pre-trained Transformer)는 2018년 OpenAI가 발표했다. 트랜스포머의 Decoder만 쌓아, 앞 단어들로 다음 단어를 예측하는 모델이다.

## 핵심 포인트
- GPT 블록은 원래 Decoder 블록에서 크로스 어텐션을 뺀 구조이며, 이유는 Encoder가 없어 볼 대상이 없기 때문이다.
- 마스크드 셀프어텐션 때문에 앞 단어만 보는 인과적(causal) 언어 모델, 즉 자기회귀 모델이다.
- 사전학습은 입력을 한 칸 밀어 정답을 만드는 다음 단어 예측이며, 이 덕분에 정답 없이 인터넷 텍스트를 학습에 쓸 수 있다.

## 관련 개념
- [[트랜스포머]]
- [[크로스 어텐션]]
- [[Feed Forward 계층]]
- [[자기회귀 모델]]
- [[언어 모델]]
- [[사전학습]]
- [[맥락 내 학습]]
- [[제로샷]]
- [[퓨샷]]
- [[지시 미세조정]]
- [[RLHF]]
- [[BERT]]
- [[LLM]]
- [[RNN 언어 모델]]

## 출처
- 2026-11-27_bert_gpt.md#BERT와 GPT > 5. GPT
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 4. GPT 미세조정 > GPT의 사전학습
- 2026-11-27_bert_gpt.md#BERT와 GPT > 7. 왜 지금 LLM은 GPT 구조인가
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 4. GPT 미세조정 > GPT 미세조정의 형태
