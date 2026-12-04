# TorchAO

## 정의
PyTorch 2.x의 공식 양자화·희소화 라이브러리. PyTorch 안에서 바로 PTQ와 QAT를 한다

## 핵심 포인트
- W8A8, INT4 가중치 전용, 채널 단위, KV 캐시 양자화 등 세밀하게 설정할 수 있다
- 출력은 양자화 정보가 담긴 PyTorch 그래프(ExportedProgram)이며, ExecuTorch로 모바일·엣지에 배포한다
- PyTorch 생태계에 묶여 있어 다른 프레임워크와 주고받기 어렵다

## 관련 개념
- [[양자화]]
- [[PTQ]]
- [[QAT]]
- [[W8A8]]
- [[W4A16]]
- [[ONNX]]

## 출처
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 8. 모델 포맷과 양자화 도구 > 양자화·변환 도구
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 10. 배포 환경별 전략
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 8. 모델 포맷과 양자화 도구 > 양자화·변환 도구 비교
