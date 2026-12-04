# ONNX

## 정의
프레임워크에 독립적인 표준 모델 형식(.onnx). PyTorch, TensorFlow 모델을 같은 형식으로 변환한다

## 핵심 포인트
- ONNX Runtime의 양자화 도구로 그래프에 양자화 노드(QuantizeLinear/DequantizeLinear, QDQ)를 넣어 INT8 정적·동적 양자화를 한다
- Netron으로 모델 구조를 그림으로 볼 수 있고, TensorRT·OpenVINO 같은 엔진으로 넘기기 쉽다
- 주의: 최신·커스텀 연산은 변환(torch.onnx.export) 때 연산자 버전(opset) 오류가 나기 쉽고, PyTorch에서의 결과와 미세한 차이가 생길 수 있다

## 관련 개념
- [[모델 포맷]]
- [[양자화]]
- [[PTQ]]
- [[QAT]]
- [[정적 PTQ]]
- [[동적 PTQ]]
- [[실행 엔진]]

## 출처
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 8. 모델 포맷과 양자화 도구 > 양자화·변환 도구
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 10. 배포 환경별 전략
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 9. 실행 엔진 > 플랫폼 중심 엔진
- 2026-12-04_model_compression.md#모델 경량화와 양자화 > 8. 모델 포맷과 양자화 도구 > 양자화·변환 도구 비교
