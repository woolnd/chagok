# Cross-Encoder

## 정의
두 문장을 함께 넣어 단어끼리 서로 어텐션하게 하여 유사도 점수를 구하는 방식. 정확하지만 문장 쌍마다 BERT를 새로 돌려야 해서 느리다.

## 핵심 포인트
- 두 문장을 [CLS] 문장 A [SEP] 문장 B [SEP] 형태로 함께 넣어 BERT를 한 번 돌려 유사도 점수를 얻는다
- 단어끼리 서로 어텐션하므로 정확하다
- 문장 쌍마다 BERT를 새로 돌려야 해서 느리다
- Bi-Encoder와 달리 문서 벡터를 미리 저장해 둘 수 없다

## 관련 개념
- [[Bi-Encoder]]
- [[리랭킹]]
- [[BERT]]
- [[어텐션]]
- [[자연어 처리]]
- [[코사인 유사도]]

## 출처
- 2026-11-27_bert_gpt.md#BERT와 GPT > 4. BERT 미세조정과 활용
- 2026-12-03_agent_rag.md#LLM 에이전트와 RAG > 4. RAG 파이프라인 > (7) 리랭킹
- 2026-11-29_peft.md#PEFT (Parameter-Efficient Fine-Tuning) > 3. BERT 미세조정
- 2026-11-27_bert_gpt.md#BERT와 GPT > 7. 왜 지금 LLM은 GPT 구조인가 > 그래도 BERT 계열이 쓰이는 곳
