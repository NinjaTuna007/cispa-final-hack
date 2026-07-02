#!/usr/bin/env python3
"""Poll the CISPA leaderboard for SeeWeedZ; celebrate on #1 or score improvement.

State is kept in cluster/.lb_state.json (local only). First run seeds baseline
silently so existing scores don't trigger a celebration storm.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

TEAM = "SeeWeedZ"
URL = "http://35.192.205.84/leaderboard_page"
STATE_FILE = Path(__file__).resolve().parent / ".lb_state.json"
SOUND = Path(__file__).resolve().parent / "sounds" / "cheer.ogg"

TASK_LABELS = {
    "30_watermark_localization": "Task 1 — Watermark localization",
    "29_mgi": "Task 2 — MGI",
    "21_fl_audit": "Task 3 — FL reconstruction",
}


def fetch() -> str:
    with urllib.request.urlopen(URL, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_scores(html: str) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    for m in re.finditer(
        r'currentScores\["([^"]+)::([^"]+)"\]\s*=\s*([\d.eE+-]+);',
        html,
    ):
        task, team, raw = m.group(1), m.group(2), m.group(3)
        scores.setdefault(task, {})[team] = float(raw)
    return scores


def parse_task_table(html: str, task_id: str) -> list[tuple[int, str, float]]:
    block = re.search(
        rf'id="{re.escape(task_id)}"[^>]*>.*?<tbody>(.*?)</tbody>',
        html,
        re.S,
    )
    if not block:
        return []
    rows: list[tuple[int, str, float]] = []
    for row in re.finditer(r"<tr>(.*?)</tr>", block.group(1), re.S):
        chunk = row.group(1)
        rank_m = re.search(r'<span class="chip">(\d+)</span>', chunk)
        team_m = re.search(r'<span class="dot"></span>([^<]+)</span>', chunk)
        score_m = re.search(r'<td class="score-cell">([\d.]+)</td>', chunk)
        if rank_m and team_m and score_m:
            rows.append((int(rank_m.group(1)), team_m.group(1).strip(), float(score_m.group(1))))
    return rows


def parse_overall_teams(html: str) -> list[str]:
    block = re.search(r'id="Total"[^>]*>.*?<tbody>(.*?)</tbody>', html, re.S)
    if not block:
        return []
    return [t.strip() for t in re.findall(r'<span class="dot"></span>([^<]+)</span>', block.group(1))]


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"scores": {}, "ranks": {}, "overall_ranked": False}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


def play_celebration() -> None:
    try:
        subprocess.Popen(
            ["paplay", str(SOUND)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        sys.stdout.write("\a")
        sys.stdout.flush()


def poll(*, init: bool = False) -> dict:
    html = fetch()
    scores = parse_scores(html)
    state = load_state()
    first_run = init or not STATE_FILE.exists()

    reasons: list[str] = []
    snapshot: dict = {"team": TEAM, "tasks": {}, "overall_ranked": False, "overall_rank": None}

    for task_id, label in TASK_LABELS.items():
        task_scores = scores.get(task_id, {})
        our_score = task_scores.get(TEAM)
        rows = parse_task_table(html, task_id)
        our_rank = next((r for r, team, _ in rows if team == TEAM), None)

        leader_team, leader_score = (rows[0][1], rows[0][2]) if rows else (None, None)
        snapshot["tasks"][task_id] = {
            "label": label,
            "score": our_score,
            "rank": our_rank,
            "submitted": our_score is not None,
            "leader": leader_team,
            "leader_score": leader_score,
            "on_top": our_rank == 1,
        }

        if first_run or our_score is None:
            continue

        prev_score = state.get("scores", {}).get(task_id)
        prev_rank = state.get("ranks", {}).get(task_id)

        if prev_score is None:
            rank_note = f" (#{our_rank})" if our_rank else ""
            reasons.append(f"NEW submission on {label}: {our_score:.6f}{rank_note}")
        elif our_score > prev_score + 1e-12:
            reasons.append(f"Score UP on {label}: {prev_score:.6f} → {our_score:.6f}")

        if our_rank == 1 and prev_rank != 1:
            reasons.append(f"NOW #1 on {label} ({our_score:.6f})")

    overall_teams = parse_overall_teams(html)
    snapshot["overall_ranked"] = TEAM in overall_teams
    if TEAM in overall_teams:
        snapshot["overall_rank"] = overall_teams.index(TEAM) + 1

    if not first_run:
        if snapshot["overall_ranked"] and not state.get("overall_ranked"):
            reasons.append("NOW RANKED OVERALL — all three tasks have scores!")

    new_state = {
        "scores": {t: scores.get(t, {}).get(TEAM) for t in TASK_LABELS if TEAM in scores.get(t, {})},
        "ranks": {
            t: next((r for r, team, _ in parse_task_table(html, t) if team == TEAM), None)
            for t in TASK_LABELS
        },
        "overall_ranked": snapshot["overall_ranked"],
    }
    save_state(new_state)

    event = "init" if first_run else ("celebrate" if reasons else "tick")
    payload = {"event": event, "reasons": reasons, "snapshot": snapshot}
    print(json.dumps(payload, indent=2))

    if reasons and not first_run:
        for reason in reasons:
            print(f"CELEBRATE: {reason}", flush=True)
        play_celebration()
        print("LB_POLL_CELEBRATE", flush=True)
    else:
        print("LB_POLL_OK", flush=True)

    return payload


def main() -> None:
    init = "--init" in sys.argv
    try:
        poll(init=init)
    except urllib.error.URLError as exc:
        print(json.dumps({"event": "error", "message": str(exc)}))
        print("LB_POLL_ERROR", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
