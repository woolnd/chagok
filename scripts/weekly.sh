#!/bin/zsh
# 주말 자동 문제 만들기 (#78). launchd(chagok.weekly.plist)가 화면 잠금을 풀 때·로그인 때 부른다.
# Ollama 켜기 → 주말이고 이번 주에 아직 안 만들었으면 만들기만 → 맥 알림. 검토는 직접: python -m chagok.graph review
# 로그: ~/Library/Logs/chagok-weekly.log

cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:$PATH"  # launchd는 PATH가 짧아서 uv·ollama를 못 찾음
STAMP="$HOME/.chagok-weekly"  # 마지막으로 만든 주 (예: 2026-W51)
WEEK=$(date +%G-W%V)

notify() { osascript -e "display notification \"$1\" with title \"차곡\""; }

if [[ -z $FORCE ]]; then  # FORCE=1이면 요일·이번 주 검사 건너뜀 (시험용: FORCE=1 scripts/weekly.sh)
  [[ $(date +%u) -ge 6 ]] || exit 0                        # 주말(토·일)만
  [[ "$(cat "$STAMP" 2>/dev/null)" == "$WEEK" ]] && exit 0  # 이번 주에 이미 만듦
fi

open -a Ollama
for _ in {1..30}; do curl -s localhost:11434 >/dev/null && break; sleep 2; done  # 서버 뜰 때까지 최대 1분

echo "=== $(date) ==="
if out=$(caffeinate -i uv run --env-file .env python -m chagok.graph make 2>&1); then  # caffeinate: 만드는 동안 잠들지 않게
  echo "$out"
  echo "$WEEK" > "$STAMP"
  notify "$(echo "$out" | tail -1). 터미널에서 python -m chagok.graph review"
else
  echo "$out"
  notify "문제 만들기 실패. ~/Library/Logs/chagok-weekly.log 확인"
  exit 1
fi
