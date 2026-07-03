#!/usr/bin/env bash
# One polite lottery submission. Yields to other agents on the shared leaderboard
# (skips when busy) BUT guarantees our own submission at least every 20 min.
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.." || exit 1        # task2/
LOCK=/tmp/mgi_lottery.lock
LASTF=/tmp/mgi_last_submit_epoch
LOG=attack/lottery_log.txt
BEST=0.9194
MAXWAIT=1200                             # 20 min hard cap before we push regardless

NOW=$(date +%s)
LAST=$(cat "$LASTF" 2>/dev/null || echo 0)
ELAPSED=$(( NOW - LAST ))
OVERDUE=0; [ "$ELAPSED" -ge "$MAXWAIT" ] && OVERDUE=1

# --- lock: another submission of ours is in flight ---
if [ -f "$LOCK" ]; then
  PID=$(cat "$LOCK" 2>/dev/null)
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    echo "$(date '+%H:%M') SKIP (our submission $PID still in flight)"; exit 0
  fi
fi
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT

# --- pick next untested candidate ---
CAND=""
for f in submission/lottery/cand_*.npz; do
  [ -e "$f" ] || continue; b=$(basename "$f")
  grep -q "$b score=" "$LOG" 2>/dev/null && continue
  CAND="$f"; break
done
[ -z "$CAND" ] && { echo "$(date '+%H:%M') no untested candidates"; exit 0; }
B=$(basename "$CAND")

sub() { uv run --with requests python3 submit.py "$CAND" 2>&1 | grep -iE "Server response|too recently"; }
R=$(sub)
if echo "$R" | grep -qi "too recently"; then
  W=$(echo "$R" | grep -oE "Wait [0-9]+" | grep -oE "[0-9]+"); W=${W:-180}
  if [ "$OVERDUE" -eq 1 ]; then
    echo "$(date '+%H:%M') $B: leaderboard busy but we're overdue (${ELAPSED}s) -> waiting ${W}s"
    sleep $((W+5)); R=$(sub)
  else
    echo "$(date '+%H:%M') $B: leaderboard busy (cooldown ${W}s), yielding to others (last ours ${ELAPSED}s ago)"; exit 0
  fi
fi
S=$(echo "$R" | grep -oE "'score': [0-9.]+" | grep -oE "[0-9.]+")
if [ -n "$S" ]; then
  date +%s > "$LASTF"
  D=$(awk -v s="$S" -v b="$BEST" 'BEGIN{printf "%+.4f", s-b}')
  echo "$(date '+%H:%M') $B score=$S delta=$D" >> "$LOG"
  if awk "BEGIN{exit !($S>$BEST)}"; then cp "$CAND" submission/submission_best.npz; echo "$(date '+%H:%M') *** NEW BEST $S ($B) ***" >> "$LOG"; fi
else
  echo "$(date '+%H:%M') $B submit FAILED (no score)" >> "$LOG"
fi
tail -1 "$LOG"
