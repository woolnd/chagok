# 1. 바탕 이미지
FROM python:3.12-slim

# 2. uv 실행 파일만 가져오기
COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /bin/uv

WORKDIR /app

# 3. 패키지 먼저 설치 (코드만 고치면 이 단계는 다시 하지 않음)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# 4. 코드와 승인 예시 복사
COPY README.md ./
COPY src ./src
COPY eval ./eval
RUN uv sync --frozen --no-dev

# 5. 기본 명령: 자체 시험
CMD ["uv", "run", "--no-sync", "python", "-m", "chagok.graph", "--test"]