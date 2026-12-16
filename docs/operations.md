# 운영

> 설정·실행 방법과 운영 구조. 요약은 [README](../README.md)

## 설정
```bash
uv sync
```

`.env`
```
ANTHROPIC_API_KEY=…         # 생성·검사·채점
DATABASE_URL=postgresql://… # Neon 진짜 DB (문제·검토·운영 기록·멈춘 흐름)
TEST_DATABASE_URL=postgresql://…  # Neon 시험용 브랜치 (시험·실험)
RESEND_API_KEY=… MAIL_TO=…  # 메일
VLLM_BASE_URL=http://localhost:11434/v1  # 자체 생성 모델 서버. 운영은 맥북 Ollama(:11434, #78), 실험 때 Colab vLLM 주소로 바꿈
LANGSMITH_TRACING=true LANGSMITH_API_KEY=… LANGSMITH_PROJECT=chagok  # 실행 기록 (선택)
```


## 운영 (Neon + GitHub Actions)
나 혼자 복습하려고 쓰는 도구라 항상 켜 둘 서버가 없다. DB는 Neon, 평일 메일은 cron-job.org가 깨우는 GitHub Actions.

```
주말 (맥, launchd)   문제 만들기 (chagok.graph make, Ollama) → 알림 → 검토 (chagok.graph review) ──┐
                                                              ├──▶ Neon (진짜 DB, main 브랜치)
평일 아침 (cron-job.org → GitHub Actions) 메일 하나 (python -m chagok.mail) ──┘
시험·실험                                         ─────────────▶ Neon (test 브랜치)
```

- DB (`db.py`): 앱 연결(`connect`)과 LangGraph 연결(`checkpointer`)을 따로 연다. 표는 `setup`이 만든다
  - Neon 무료 요금제: 쓸 때만 켜지고 몇 분 뒤 잠듦. 우리 사용량은 한 달 compute 10~15시간 (한도 100시간)
  - 시험·실험은 `test=True` → 시험용 브랜치. `reset`은 시험용 브랜치만 비울 수 있다
- 메일 (`.github/workflows/mail.yml`)
  - cron-job.org가 평일 7:30(Asia/Seoul)에 GitHub API로 버튼 실행(`workflow_dispatch`, `{"ref": "main", "inputs": {"test": false}}`)을 부른다. 버튼 실행은 요청하면 바로 시작
    - 토큰: fine-grained, 이 레포만, 권한은 Actions Read and write (+ Metadata). cron-job.org에만 저장. 만료되면 새로 만들어 바꿔 넣기
  - GitHub 예약(schedule)은 뺐다: 몇 시간씩 밀리거나 빠짐 (12/2 빠짐, 12/3 새벽 2:46에 돎)
  - 오늘 이미 보냈으면 건너뜀 (`send_today`) → 하루 한 통
  - cron-job.org가 실패하면 그날은 안 감 (cron-job.org가 실패 알림 메일을 보냄) → Actions 탭 Run workflow에서 "시험 발송"을 끄고 직접 보내기
  - 날짜는 한국 기준 (GitHub 서버는 UTC라 아침 7:30이 전날로 찍힘)
  - `mail` 의존성 그룹만 설치 (httpx, psycopg, langgraph-checkpoint-postgres): torch·모델 없이 44MB, 버전은 uv.lock
  - 레포 Secrets: `RESEND_API_KEY`, `MAIL_TO`, `DATABASE_URL`
  - Actions 탭 → 평일 아침 메일 → Run workflow: "시험 발송"이 기본으로 켜져 있어 예시 문제만 보냄
- 주말 문제 만들기 (#78): 생성은 맥북 Ollama의 Gemma 4 E4B Q4(`generate.MODEL = "gemma-4-e4b-q4"`), 검사·채점은 Claude. Ollama가 꺼져 있으면 `[대체]` 줄을 남기고 Claude로
  - `scripts/weekly.sh`: 주말(토·일)이고 이번 주에 안 만들었으면 → Ollama 켜기(`open -a Ollama`) → `chagok.graph make`(기본 5개) → 맥 알림 "검토 대기 N개". 만든 주는 `~/.chagok-weekly`에 (예: 2026-W51)
  - `scripts/chagok.weekly.plist` (launchd): 토요일 10시 + 로그인 때. 잠자기였으면 깨어날 때 돎, 꺼져 있었으면 다음 로그인 때
  - 등록: `ln -s "$PWD/scripts/chagok.weekly.plist" ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/chagok.weekly.plist`. 상태 `launchctl list | grep chagok` (가운데 0 = 정상), 로그 `~/Library/Logs/chagok-weekly.log`
  - 프로젝트가 바탕화면(보호 폴더)에 있어 시스템 설정 → 전체 디스크 접근 권한에 `/bin/zsh`를 넣어야 launchd가 스크립트를 염 (안 넣으면 127 "can't open input file")
  - 시험: `launchctl setenv FORCE 1 && launchctl start chagok.weekly && launchctl unsetenv FORCE` (요일·이번 주 검사 건너뜀, 진짜 DB에 만들어짐)
  - 검토는 알림을 보고 직접 `chagok.graph review`. 나중에 웹을 만들면 웹에서
- Docker + Railway는 구독형 웹서비스로 넓힐 때 쓴다 (항상 켜진 서버가 생길 때)
