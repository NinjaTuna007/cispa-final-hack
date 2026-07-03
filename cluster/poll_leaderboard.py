#!/usr/bin/env python3
"""Poll the CISPA leaderboard for SeeWeedZ; celebrate on #1 or score improvement.

Usage:
  python poll_leaderboard.py --once          # single poll (stdout JSON)
  python poll_leaderboard.py --once --init   # seed baseline silently
  python poll_leaderboard.py --watch         # daemon: poll every 30s, log + cheer
  python poll_leaderboard.py --watch --interval 5

State:   cluster/.lb_state.json
Snapshot cluster/.lb_snapshot.json  (full standings + score gaps, for lb_report.py)
Log:     cluster/.lb_poll.log
PID:     cluster/.lb_poll.pid
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TEAM = "SeeWeedZ"
URL = "http://35.192.205.84/leaderboard_page"
CLUSTER_DIR = Path(__file__).resolve().parent
STATE_FILE = CLUSTER_DIR / ".lb_state.json"
SNAPSHOT_FILE = CLUSTER_DIR / ".lb_snapshot.json"
PREV_SNAPSHOT_FILE = CLUSTER_DIR / ".lb_prev_snapshot.json"
LOG_FILE = CLUSTER_DIR / ".lb_poll.log"
PID_FILE = CLUSTER_DIR / ".lb_poll.pid"
SOUND = CLUSTER_DIR / "sounds" / "cheer.ogg"
DEFAULT_INTERVAL = 30

TASK_IDS = ("30_watermark_localization", "29_mgi", "21_fl_audit")
TASK_LABELS = {
    "30_watermark_localization": "Task 1 — Watermark localization",
    "29_mgi": "Task 2 — MGI",
    "21_fl_audit": "Task 3 — FL reconstruction",
}
TASK_SHORT = {
    "30_watermark_localization": "task1",
    "29_mgi": "task2",
    "21_fl_audit": "task3",
}


def log(msg: str, *, also_stdout: bool = False) -> None:
    line = f"{datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')} {msg}"
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    if also_stdout:
        print(line, flush=True)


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


def neighbor_gaps(rows: list[tuple[int, str, float]], team: str) -> dict:
    """rows sorted by rank (#1 first). Returns above/below/leader_gap dicts."""
    idx = next((i for i, (_, t, _) in enumerate(rows) if t == team), None)
    if idx is None:
        return {"above": None, "below": None, "leader_gap": None}

    rank, _, our_score = rows[idx]
    out: dict = {"rank": rank, "score": our_score, "above": None, "below": None, "leader_gap": None}

    if idx > 0:
        r, t, s = rows[idx - 1]
        out["above"] = {"rank": r, "team": t, "score": s, "gap": s - our_score}
    if idx + 1 < len(rows):
        r, t, s = rows[idx + 1]
        out["below"] = {"rank": r, "team": t, "score": s, "gap": our_score - s}
    if idx > 0:
        _, lt, ls = rows[0]
        out["leader_gap"] = {"rank": 1, "team": lt, "score": ls, "gap": ls - our_score}
    return out


def compute_overall_scores(scores: dict[str, dict[str, float]]) -> list[tuple[str, float]]:
    """Min-max normalize each task, average across tasks (teams need all 3)."""
    teams: set[str] = set()
    for task_scores in scores.values():
        teams.update(task_scores.keys())

    ranked: list[tuple[str, float]] = []
    for team in teams:
        normed: list[float] = []
        for task_id in TASK_IDS:
            task_scores = scores.get(task_id, {})
            if team not in task_scores:
                break
            s = task_scores[team]
            mn, mx = min(task_scores.values()), max(task_scores.values())
            normed.append((s - mn) / (mx - mn) if mx > mn else 1.0)
        else:
            ranked.append((team, sum(normed) / len(normed)))
    ranked.sort(key=lambda x: -x[1])
    return ranked


def build_public_snapshot(html: str, scores: dict[str, dict[str, float]]) -> dict:
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    snap: dict = {"team": TEAM, "updated_at": now, "tasks": {}, "overall": {}}

    for task_id in TASK_IDS:
        rows = parse_task_table(html, task_id)
        task_scores = scores.get(task_id, {})
        our_score = task_scores.get(TEAM)
        our_rank = next((r for r, team, _ in rows if team == TEAM), None)
        gaps = neighbor_gaps(rows, TEAM) if our_rank else {}
        leader = {"team": rows[0][1], "score": rows[0][2]} if rows else None

        snap["tasks"][TASK_SHORT[task_id]] = {
            "label": TASK_LABELS[task_id],
            "submitted": our_score is not None,
            "score": our_score,
            "rank": our_rank,
            "leader": leader,
            "above": gaps.get("above"),
            "below": gaps.get("below"),
            "leader_gap": gaps.get("leader_gap"),
            "standings": [{"rank": r, "team": t, "score": s} for r, t, s in rows],
        }

    overall_ranked = parse_overall_teams(html)
    norm = compute_overall_scores(scores)
    norm_rows = [(i + 1, team, score) for i, (team, score) in enumerate(norm)]
    our_norm = next((score for team, score in norm if team == TEAM), None)
    our_overall_rank = next((r for r, team, _ in norm_rows if team == TEAM), None)

    gaps = neighbor_gaps([(r, t, s) for r, t, s in norm_rows], TEAM) if our_overall_rank else {}

    snap["overall"] = {
        "ranked": TEAM in overall_ranked,
        "rank": our_overall_rank,
        "score": our_norm,
        "above": gaps.get("above"),
        "below": gaps.get("below"),
        "leader_gap": gaps.get("leader_gap"),
        "standings": [{"rank": r, "team": t, "score": s} for r, t, s in norm_rows[:10]],
    }
    return snap


def save_snapshot(snap: dict) -> None:
    if SNAPSHOT_FILE.exists():
        PREV_SNAPSHOT_FILE.write_text(SNAPSHOT_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    SNAPSHOT_FILE.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")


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


def poll(*, init: bool = False, quiet: bool = False) -> dict:
    html = fetch()
    scores = parse_scores(html)
    state = load_state()
    first_run = init or not STATE_FILE.exists()

    public_snap = build_public_snapshot(html, scores)
    save_snapshot(public_snap)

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

    if not first_run and snapshot["overall_ranked"] and not state.get("overall_ranked"):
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
    payload = {"event": event, "reasons": reasons, "snapshot": snapshot, "public_snapshot": public_snap}

    if not quiet:
        print(json.dumps(payload, indent=2))

    if reasons and not first_run:
        for reason in reasons:
            msg = f"CELEBRATE: {reason}"
            log(msg, also_stdout=not quiet)
            if not quiet:
                print(msg, flush=True)
        play_celebration()
    elif quiet and not first_run:
        overall = snapshot.get("overall_rank")
        overall_s = f" overall=#{overall}" if overall else ""
        parts = []
        short = {"30_watermark_localization": "T1", "29_mgi": "T2", "21_fl_audit": "T3"}
        for task_id in TASK_LABELS:
            t = snapshot["tasks"][task_id]
            if t["submitted"]:
                parts.append(f"{short[task_id]} #{t['rank']} {t['score']:.4f}")
        log(f"tick {' '.join(parts)}{overall_s}")
    elif quiet and first_run:
        log("init baseline seeded from current leaderboard")

    return payload


def write_pid() -> None:
    PID_FILE.write_text(f"{os.getpid()}\n")


def remove_pid() -> None:
    PID_FILE.unlink(missing_ok=True)


def watch_loop(interval: int) -> None:
    write_pid()
    log(f"watch started (interval={interval}s, team={TEAM})")
    try:
        while True:
            try:
                poll(quiet=True)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                log(f"ERROR fetch failed: {exc}")
            time.sleep(interval)
    except KeyboardInterrupt:
        log("watch stopped (keyboard interrupt)")
    finally:
        remove_pid()


def main() -> None:
    parser = argparse.ArgumentParser(description="Poll CISPA leaderboard for SeeWeedZ")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="single poll, JSON to stdout")
    mode.add_argument("--watch", action="store_true", help="daemon loop (background-friendly)")
    parser.add_argument("--init", action="store_true", help="seed baseline without celebrating")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="seconds between polls (watch mode)")
    args = parser.parse_args()

    if args.watch:
        watch_loop(args.interval)
        return

    try:
        poll(init=args.init, quiet=False)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(json.dumps({"event": "error", "message": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
