#!/usr/bin/env bash
# Start (or restart) the local leaderboard watch stack:
#   poll_leaderboard.py --watch   (30s default, logs + snapshot + cheer.ogg)
#   agent hype loop               (30s tick -> lb_briefing for Cursor agent)
#
# Usage: ./cluster/start_lb_watch.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER="$ROOT/cluster"
INTERVAL=30

stop_pattern() {
  local pat="$1"
  pkill -f "$pat" 2>/dev/null || true
}

echo "[lb] stopping old watchers..."
if [[ -f "$CLUSTER/.lb_poll.pid" ]]; then
  kill "$(cat "$CLUSTER/.lb_poll.pid")" 2>/dev/null || true
fi
stop_pattern 'poll_leaderboard.py --watch'
stop_pattern 'AGENT_LOOP_TICK_lb'
stop_pattern 'lb_briefing.py >'
stop_pattern 'sleep 300.*poll_leaderboard'
sleep 0.5

echo "[lb] seeding snapshot (once)..."
cd "$ROOT"
python3 "$CLUSTER/poll_leaderboard.py" --once --init >/dev/null

echo "[lb] starting poll daemon (interval=${INTERVAL}s)..."
nohup python3 "$CLUSTER/poll_leaderboard.py" --watch --interval "$INTERVAL" \
  >>"$CLUSTER/.lb_poll.log" 2>&1 &
sleep 1
echo "[lb] poll PID: $(cat "$CLUSTER/.lb_poll.pid")"

echo "[lb] starting agent hype loop (${INTERVAL}s)..."
nohup bash -c "
  while true; do
    sleep $INTERVAL
    python3 '$CLUSTER/lb_briefing.py' >| '$CLUSTER/.lb_briefing.json' 2>/dev/null || true
    echo 'AGENT_LOOP_TICK_lb_hype {\"prompt\":\"Read cluster/.lb_briefing.json (or run python3 cluster/lb_briefing.py). Give a punchy hype-man SeeWeedZ leaderboard briefing: per-task rank/score/gaps, who moved, threats if teams are closing in, cheer if we expanded gaps or gained rank. Skip if nothing changed since last tick.\"}'
  done
" >>"$CLUSTER/.lb_hype_loop.log" 2>&1 &
echo "$!" >|"$CLUSTER/.lb_hype_loop.pid"
echo "[lb] hype loop PID: $(cat "$CLUSTER/.lb_hype_loop.pid")"
echo "[lb] logs: $CLUSTER/.lb_poll.log  $CLUSTER/.lb_hype_loop.log"
python3 "$CLUSTER/lb_briefing.py" | head -40
