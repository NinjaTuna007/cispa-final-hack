#!/usr/bin/env python3
"""Print a human-readable SeeWeedZ leaderboard report from cluster/.lb_snapshot.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / ".lb_snapshot.json"
TEAM = "SeeWeedZ"


def fmt_gap(label: str, g: dict | None) -> str:
    if not g:
        return f"  {label}: —"
    if label == "leader":
        return f"  leader gap: {g['gap']:+.4f} ({g['team']} {g['score']:.4f})"
    return f"  {label}: {g['gap']:+.4f} vs {g['team']} #{g['rank']} ({g['score']:.4f})"


def main() -> None:
    if not SNAPSHOT.exists():
        print("No snapshot yet — is poll_leaderboard.py --watch running?", file=sys.stderr)
        sys.exit(1)
    snap = json.loads(SNAPSHOT.read_text())
    ts = snap.get("updated_at", "?")
    print(f"SeeWeedZ @ {ts}")
    print()

    for key in ("task1", "task2", "task3"):
        t = snap["tasks"].get(key)
        if not t:
            continue
        if not t.get("submitted"):
            print(f"{t['label']}: NOT SUBMITTED")
            leader = t.get("leader")
            if leader:
                print(f"  leader: {leader['team']} {leader['score']:.4f}")
            print()
            continue
        print(f"{t['label']}: #{t['rank']}  score={t['score']:.4f}")
        print(fmt_gap("above", t.get("above")))
        print(fmt_gap("below", t.get("below")))
        if t["rank"] != 1:
            print(fmt_gap("leader", t.get("leader_gap")))
        print()

    ov = snap.get("overall")
    if ov:
        if not ov.get("ranked"):
            print("Overall: NOT RANKED (need all 3 tasks)")
        else:
            print(f"Overall: #{ov['rank']}  norm_avg={ov['score']:.4f}")
            print(fmt_gap("above", ov.get("above")))
            print(fmt_gap("below", ov.get("below")))
            if ov["rank"] != 1:
                print(fmt_gap("leader", ov.get("leader_gap")))
    print()
    print(f"source: {SNAPSHOT}")


if __name__ == "__main__":
    main()
