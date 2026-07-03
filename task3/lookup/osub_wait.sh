#!/bin/bash
# Timed oracle submit with 429 auto-retry. Usage: bash lookup/osub_wait.sh <file.pt> [initial_sleep_sec]
cd /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/task3 || exit 1
source ../cluster/team_config.sh
FILE="$1"; INIT="${2:-0}"
[ -f "$FILE" ] || { echo "MISSING $FILE"; exit 1; }
[ "$INIT" -gt 0 ] && { echo "sleeping ${INIT}s before submit..."; sleep "$INIT"; }
for attempt in 1 2 3 4 5; do
  echo "[try $attempt] submit $FILE at $(date +%H:%M:%S)"
  resp=$(curl -sS -m 300 -X POST "$CISPA_LEADERBOARD_URL/submit/21-fl-audit" \
    -H "X-API-Key: $CISPA_API_KEY" -F "file=@$FILE" 2>&1)
  echo "RESP: $resp"
  if echo "$resp" | grep -q '"status":"success"'; then echo "SUBMIT_OK"; exit 0; fi
  wait_s=$(echo "$resp" | grep -oE 'Wait [0-9]+' | grep -oE '[0-9]+')
  [ -z "$wait_s" ] && wait_s=60
  echo "rate-limited, sleeping $((wait_s+5))s"; sleep $((wait_s+5))
done
echo "SUBMIT_FAILED"
