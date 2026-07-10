#!/bin/bash
# Oracle submit helper for task3 (fl-audit). Usage: bash lookup/osub.sh <file.pt>
# Rank-safe: leaderboard keeps best. Handles 429 (shared-key rate limit) by reporting it.
cd /Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/task3 || exit 1
source ../cluster/team_config.sh
FILE="$1"
if [ ! -f "$FILE" ]; then echo "MISSING $FILE"; exit 1; fi
echo "submitting $FILE ($(du -h "$FILE" | cut -f1)) at $(date +%H:%M:%S)"
resp=$(curl -sS -m 300 -X POST "$CISPA_LEADERBOARD_URL/submit/21-fl-audit" \
  -H "X-API-Key: $CISPA_API_KEY" -F "file=@$FILE" 2>&1)
echo "RESP: $resp"
