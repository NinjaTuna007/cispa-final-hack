#!/bin/bash
cd /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/task3
source /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/cluster/team_config.sh
FILE="${1:-reverse/submission_hybrid.pt}"
sleep 296
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt ($(date +%H:%M:%S)) ==="
  resp=$(.venv/bin/python dataset/submission_template.py "$FILE" --submit 2>&1)
  echo "$resp"
  if echo "$resp" | grep -q "'improved'"; then echo "SUBMITTED OK"; break; fi
  w=$(echo "$resp" | grep -oE "Wait [0-9]+ seconds" | grep -oE "[0-9]+")
  if [ -n "$w" ]; then echo "waiting $((w+6))s..."; sleep $((w+6)); else echo "non-rate error, stop"; break; fi
done
