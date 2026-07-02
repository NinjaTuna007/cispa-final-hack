#!/usr/bin/env python3
"""Hype-man briefing from poll_leaderboard snapshots (current vs previous tick).

Reads cluster/.lb_snapshot.json (+ .lb_prev_snapshot.json when present) and
prints JSON with per-task standings, gap deltas, competitor movers, threats,
and wins for SeeWeedZ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CLUSTER_DIR = Path(__file__).resolve().parent
SNAPSHOT = CLUSTER_DIR / ".lb_snapshot.json"
PREV = CLUSTER_DIR / ".lb_prev_snapshot.json"
TEAM = "SeeWeedZ"
TASK_KEYS = ("task1", "task2", "task3")
THREAT_GAP_SHRINK = 0.0005
THREAT_SCORE_GAIN = 0.001
WIN_GAP_EXPAND = 0.0005
WIN_SCORE_GAIN = 0.0001


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def team_map(standings: list[dict]) -> dict[str, dict]:
    return {row["team"]: row for row in standings}


def task_briefing(key: str, cur: dict, prev: dict | None) -> dict:
    out: dict = {
        "task": key,
        "label": cur.get("label", key),
        "submitted": cur.get("submitted", False),
        "rank": cur.get("rank"),
        "score": cur.get("score"),
        "leader": cur.get("leader"),
        "above": cur.get("above"),
        "below": cur.get("below"),
        "leader_gap": cur.get("leader_gap"),
        "our_delta": None,
        "rank_delta": None,
        "gap_above_delta": None,
        "gap_below_delta": None,
        "gap_leader_delta": None,
        "movers": [],
        "threats": [],
        "wins": [],
    }
    if not cur.get("submitted"):
        return out

    prev_task = (prev or {}).get("tasks", {}).get(key) if prev else None
    if prev_task and prev_task.get("submitted") and cur.get("score") is not None:
        ps, cs = prev_task["score"], cur["score"]
        out["our_delta"] = cs - ps
        if prev_task.get("rank") and cur.get("rank"):
            out["rank_delta"] = prev_task["rank"] - cur["rank"]  # + = moved up

        for gap_key, delta_key in (
            ("above", "gap_above_delta"),
            ("below", "gap_below_delta"),
            ("leader_gap", "gap_leader_delta"),
        ):
            pg, cg = prev_task.get(gap_key), cur.get(gap_key)
            if pg and cg and "gap" in pg and "gap" in cg:
                out[delta_key] = cg["gap"] - pg["gap"]

    prev_stand = team_map((prev_task or {}).get("standings") or [])
    cur_stand = team_map(cur.get("standings") or [])
    for name, row in cur_stand.items():
        if name == TEAM:
            continue
        prev_row = prev_stand.get(name)
        if not prev_row:
            continue
        ds = row["score"] - prev_row["score"]
        dr = prev_row["rank"] - row["rank"]
        if abs(ds) >= 1e-9 or dr:
            out["movers"].append(
                {
                    "team": name,
                    "rank": row["rank"],
                    "rank_delta": dr,
                    "score_delta": ds,
                    "score": row["score"],
                }
            )
    out["movers"].sort(key=lambda m: (-abs(m["score_delta"]), -m["rank_delta"]))

    rank = cur.get("rank")
    above, below, lg = cur.get("above"), cur.get("below"), cur.get("leader_gap")

    if rank == 1:
        if below and (out["gap_below_delta"] or 0) > WIN_GAP_EXPAND:
            out["wins"].append(
                f"Padded #1 cushion vs {below['team']} (+{out['gap_below_delta']:.4f} gap)"
            )
        elif below:
            out["wins"].append(f"Holding #1 — {below['team']} still {below['gap']:.4f} back")
    else:
        if lg and (out["gap_leader_delta"] or 0) < -THREAT_GAP_SHRINK:
            out["threats"].append(
                f"{lg['team']} pulling away (#1 gap widened {abs(out['gap_leader_delta']):.4f})"
            )
        elif lg and (out["gap_leader_delta"] or 0) > WIN_GAP_EXPAND:
            out["wins"].append(
                f"Closing on {lg['team']} — leader gap shrunk {out['gap_leader_delta']:.4f}"
            )

    if above and (out["gap_above_delta"] or 0) < -THREAT_GAP_SHRINK:
        out["threats"].append(
            f"{above['team']} closing from above (gap now {above['gap']:.4f}, was tighter)"
        )

    for m in out["movers"][:3]:
        if m["score_delta"] >= THREAT_SCORE_GAIN:
            rel = "above us" if m["rank"] < rank else "below us" if rank and m["rank"] > rank else "nearby"
            out["threats"].append(
                f"{m['team']} surged +{m['score_delta']:.4f} ({rel}, now #{m['rank']})"
            )

    if (out["our_delta"] or 0) > WIN_SCORE_GAIN:
        out["wins"].append(f"Our score +{out['our_delta']:.4f}")
    if (out["rank_delta"] or 0) > 0:
        out["wins"].append(f"Rank up {out['rank_delta']} places → #{rank}")

    return out


def overall_briefing(cur: dict, prev: dict | None) -> dict:
    ov = cur.get("overall") or {}
    prev_ov = (prev or {}).get("overall") if prev else None
    out = {
        "ranked": ov.get("ranked", False),
        "rank": ov.get("rank"),
        "score": ov.get("score"),
        "above": ov.get("above"),
        "below": ov.get("below"),
        "leader_gap": ov.get("leader_gap"),
        "our_delta": None,
        "rank_delta": None,
        "gap_leader_delta": None,
        "threats": [],
        "wins": [],
    }
    if not ov.get("ranked"):
        return out

    if prev_ov and prev_ov.get("ranked"):
        if ov.get("score") is not None and prev_ov.get("score") is not None:
            out["our_delta"] = ov["score"] - prev_ov["score"]
        if ov.get("rank") and prev_ov.get("rank"):
            out["rank_delta"] = prev_ov["rank"] - ov["rank"]
        pg, cg = prev_ov.get("leader_gap"), ov.get("leader_gap")
        if pg and cg:
            out["gap_leader_delta"] = cg["gap"] - pg["gap"]

    rank = ov.get("rank")
    if rank == 1:
        below = ov.get("below")
        out["wins"].append("OVERALL #1 — we're on top of the board")
        if below:
            out["wins"].append(f"Overall cushion vs {below['team']}: {below['gap']:.4f}")
    else:
        lg = ov.get("leader_gap")
        if lg and (out["gap_leader_delta"] or 0) > WIN_GAP_EXPAND:
            out["wins"].append(f"Overall: closing on {lg['team']} by {out['gap_leader_delta']:.4f}")

    return out


def main() -> None:
    cur = load(SNAPSHOT)
    if not cur:
        print(json.dumps({"error": "no snapshot — start poll_leaderboard.py --watch"}))
        sys.exit(1)
    prev = load(PREV)

    briefing = {
        "team": TEAM,
        "updated_at": cur.get("updated_at"),
        "prev_at": prev.get("updated_at") if prev else None,
        "tasks": [task_briefing(k, cur["tasks"][k], prev) for k in TASK_KEYS if k in cur.get("tasks", {})],
        "overall": overall_briefing(cur, prev),
        "headline": [],
    }

    if briefing["overall"].get("rank") == 1:
        briefing["headline"].append("Overall #1")
    t1 = next((t for t in briefing["tasks"] if t["task"] == "task1"), {})
    if t1.get("rank") == 2 and t1.get("leader_gap", {}).get("gap", 99) < 0.005:
        briefing["headline"].append("Task1 knife-fight: ~0.002 from Syntax Terror")

    all_threats = [t for x in briefing["tasks"] for t in x.get("threats", [])] + briefing["overall"].get("threats", [])
    all_wins = [w for x in briefing["tasks"] for w in x.get("wins", [])] + briefing["overall"].get("wins", [])
    briefing["threats"] = all_threats[:8]
    briefing["wins"] = all_wins[:8]

    print(json.dumps(briefing, indent=2))


if __name__ == "__main__":
    main()
