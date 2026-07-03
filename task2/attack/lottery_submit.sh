#!/usr/bin/env bash
# One polite lottery submission via lsubmit.py (hard 300s network timeout -> never
# hangs). Yields to other agents on cooldown, but guarantees our own submission at
# least every 20 min. Lock-guarded so overlapping ticks never stack.
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.." || exit 1        # task2/
LOCK=/tmp/mgi_lottery.lock
LASTF=/tmp/mgi_last_submit_epoch
LOG=attack/lottery_log.txt
BEST=0.9199
MAXWAIT=1200

NOW=$(date +%s); LAST=$(cat "$LASTF" 2>/dev/null || echo 0); ELAPSED=$(( NOW-LAST ))
OVERDUE=0; [ "$ELAPSED" -ge "$MAXWAIT" ] && OVERDUE=1

if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "$(date '+%H:%M') SKIP (submission in flight)"; exit 0
fi
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT

# pick next untested candidate (N->M variants first = highest EV)
CAND=""
for f in submission/lottery/cand_gnB.npz submission/lottery/cand_gn*.npz submission/lottery/cand_nmv*.npz submission/lottery/cand_*.npz; do
  [ -e "$f" ] || continue; b=$(basename "$f")
  grep -q "$b score=" "$LOG" 2>/dev/null && continue
  CAND="$f"; break
done
[ -z "$CAND" ] && { echo "$(date '+%H:%M') no untested candidates"; exit 0; }
B=$(basename "$CAND")

# bandwidth gate: our ~270MB upload aborts if slower than ~2.3MB/s (server kills
# connections >~2min). Measure a quick upload; skip if too slow (unless overdue).
BPS=$(head -c 8000000 /dev/zero | curl -s -m 12 -o /dev/null -w "%{speed_upload}" -X POST --data-binary @- https://httpbin.org/post 2>/dev/null)
BPS=${BPS%.*}; BPS=${BPS:-0}
if [ "$BPS" -lt 2300000 ] && [ "$OVERDUE" -eq 0 ]; then
  echo "$(date '+%H:%M') $B: upstream $((BPS/1000))KB/s too slow for 270MB (need ~2300KB/s), yielding"; exit 0
fi

sub() { uv run --with requests python3 attack/lsubmit.py "$CAND" 2>/dev/null | tail -1; }
R=$(sub)
if [[ "$R" == COOLDOWN* ]]; then
  W=$(echo "$R" | awk '{print $2}')
  if [ "$OVERDUE" -eq 1 ]; then
    echo "$(date '+%H:%M') $B: busy but overdue (${ELAPSED}s) -> wait ${W}s"; sleep $((W+5)); R=$(sub)
  else
    echo "$(date '+%H:%M') $B: leaderboard busy (${W}s cooldown), yielding (last ours ${ELAPSED}s ago)"; exit 0
  fi
fi
if [[ "$R" == SCORE* ]]; then
  S=$(echo "$R" | awk '{print $2}'); date +%s > "$LASTF"
  D=$(awk -v s="$S" -v b="$BEST" 'BEGIN{printf "%+.4f", s-b}')
  echo "$(date '+%H:%M') $B score=$S delta=$D" >> "$LOG"
  if awk "BEGIN{exit !($S>$BEST)}"; then cp "$CAND" submission/submission_best.npz; echo "$(date '+%H:%M') *** NEW BEST $S ($B) ***" >> "$LOG"; fi
else
  echo "$(date '+%H:%M') $B: $R (not counted, will retry)"   # TIMEOUT/ERR -> stays untested
fi
tail -1 "$LOG"
