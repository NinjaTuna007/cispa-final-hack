#!/bin/bash
cd /Users/michael/Documents/GitHub/cispa-worktrees/cispa-task-2-judge-man/task2
for f in "$@"; do
  [ -f "$f" ] || { echo "SKIP missing $f"; continue; }
  echo "=== SUBMIT $(basename $f) @ $(date +%H:%M:%S) ==="
  uv run --with requests python -u compose/lb.py submit "$f" 2>&1
  echo "=== after $(basename $f): score=$(uv run --quiet --with requests python compose/lb.py score) ==="
done
echo "=== BRUTE QUEUE DONE ==="
