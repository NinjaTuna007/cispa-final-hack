#!/usr/bin/env bash
# One polite lottery submission via lsubmit.py (hard 300s network timeout -> never
# hangs). Yields to other agents on cooldown, but guarantees our own submission at
# least every 20 min. Lock-guarded so overlapping ticks never stack.
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.." || exit 1        # task2/
LOCK=/tmp/mgi_lottery.lock
LASTF=/tmp/mgi_last_submit_epoch
LOG=attack/lottery_log.txt
BEST=0.9588
MAXWAIT=1200

NOW=$(date +%s); LAST=$(cat "$LASTF" 2>/dev/null || echo 0); ELAPSED=$(( NOW-LAST ))
OVERDUE=0; [ "$ELAPSED" -ge "$MAXWAIT" ] && OVERDUE=1

# atomic lock via mkdir (no TOCTOU race). Steal if the holder pid is dead.
LOCKD="$LOCK.d"
if ! mkdir "$LOCKD" 2>/dev/null; then
  HP=$(cat "$LOCKD/pid" 2>/dev/null)
  if [ -n "$HP" ] && kill -0 "$HP" 2>/dev/null; then
    echo "$(date '+%H:%M') SKIP (submission $HP in flight)"; exit 0
  fi
  rm -rf "$LOCKD"; mkdir "$LOCKD" 2>/dev/null || { echo "$(date '+%H:%M') SKIP (lock race)"; exit 0; }
fi
echo $$ > "$LOCKD/pid"; trap 'rm -rf "$LOCKD"' EXIT

# pick next untested candidate (N->M variants first = highest EV)
CAND=""
for f in submission/lottery/cand_gnB.npz submission/lottery/cand_gn*.npz submission/lottery/cand_nmv*.npz submission/lottery/cand_*.npz; do
  [ -e "$f" ] || continue; b=$(basename "$f")
  grep -q "$b score=" "$LOG" 2>/dev/null && continue
  CAND="$f"; break
done
[ -z "$CAND" ] && { echo "$(date '+%H:%M') no untested candidates"; exit 0; }
B=$(basename "$CAND")
# (uploads use a big connect timeout in lsubmit.py; slow upstream is fine)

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
