"""Cooldown-guarded leaderboard submission for task1.

Reads the team API key from cluster/team_config.sh (never hardcode it), POSTs
the submission file to the leaderboard, prints the returned score, and appends
the result to RUNLOG. Refuses to submit if the last submission was < COOLDOWN
seconds ago (the leaderboard enforces ~5 min; we self-throttle to avoid wasting
attempts). This is the ONLY place that talks to the leaderboard.

Usage:
    python -m common.submit path/to/submission.jsonl "note about this run"
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import data

BASE_URL = "http://35.192.205.84:80"
TASK_ID = "30-watermark-localization"
COOLDOWN = 300  # seconds; leaderboard enforces ~5 min

ROOT = data.TASK_DIR.parents[0]  # repo root (finals/cispa-final-hack)
STAMP_FILE = data.TASK_DIR / "solution" / ".last_submit"
RUNLOG = data.TASK_DIR / "solution" / "RUNLOG.md"


def get_api_key() -> str:
    cfg = ROOT / "cluster" / "team_config.sh"
    key = subprocess.check_output(
        ["bash", "-lc", f"source '{cfg}' && printf %s \"$CISPA_API_KEY\""],
        text=True,
    ).strip()
    if not key:
        raise RuntimeError("CISPA_API_KEY empty/missing in cluster/team_config.sh")
    return key


def _seconds_since_last() -> float:
    if not STAMP_FILE.exists():
        return 1e9
    return time.time() - float(STAMP_FILE.read_text().strip() or 0)


def submit(file_path: str | Path, note: str = "", force: bool = False) -> dict:
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    waited = _seconds_since_last()
    if waited < COOLDOWN and not force:
        remain = COOLDOWN - waited
        raise RuntimeError(
            f"Cooldown: last submit {waited:.0f}s ago; wait {remain:.0f}s more "
            f"(or pass force=True if you're sure the server cooldown has passed)."
        )

    import requests

    key = get_api_key()
    with open(file_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": key},
            files={"file": (file_path.name, f, "jsonl")},
            timeout=(120, 300),
        )
    STAMP_FILE.write_text(str(time.time()))
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}
    body["_status_code"] = resp.status_code

    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    with open(RUNLOG, "a", encoding="utf-8") as log:
        log.write(f"\n- **{ts}** submit `{file_path.name}` — {note}\n"
                  f"  - HTTP {resp.status_code} · response: `{body}`\n")
    print(f"HTTP {resp.status_code} · {body}")
    return body


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    note = sys.argv[2] if len(sys.argv) > 2 else ""
    submit(sys.argv[1], note)
