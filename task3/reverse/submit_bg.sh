#!/bin/bash
cd /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/task3
source /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/cluster/team_config.sh
FILE="$1"
for attempt in $(seq 1 12); do
  echo "=== attempt $attempt ($(date +%H:%M:%S)) ==="
  resp=$(.venv/bin/python dataset/submission_template.py "$FILE" --submit 2>&1)
  echo "$resp" | grep -E "submission_id|score|improved|previous_best|error|Wait|Successfully" | tail -3
  if echo "$resp" | grep -q "'improved'"; then echo "DONE"; break; fi
  w=$(echo "$resp" | grep -oE "Wait [0-9]+ seconds" | grep -oE "[0-9]+")
  if [ -n "$w" ]; then sleep $((w+8)); else sleep 15; fi
done
