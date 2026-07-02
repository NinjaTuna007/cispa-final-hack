"""
Task 3 submission uploader. Posts a reconstruction .pt to the leaderboard,
mirroring dataset/task_template.py's logic but pulling credentials from
cluster/team_config.py instead of hardcoding them.

SAFETY: SUBMIT defaults to False — this script will NOT upload anything until
you flip SUBMIT = True. Mind the leaderboard cooldown (5 min normal / 2 min
after an errored attempt) before firing.

Run:  python submit.py
"""
import os
import sys

import requests

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
from cluster.team_config import (          # noqa: E402
    CISPA_API_KEY, CISPA_LEADERBOARD_URL, TASK_IDS,
)

TASK_ID = TASK_IDS[3]                       # "21-fl-audit"
FILE_PATH = os.path.join(os.path.dirname(__file__), "submission.pt")
SUBMIT = False                              # set True to actually upload FILE_PATH


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def main():
    if not SUBMIT:
        print("SUBMIT is False -- set SUBMIT = True to upload", FILE_PATH)
        return
    if not os.path.isfile(FILE_PATH):
        die(f"File not found: {FILE_PATH}")

    with open(FILE_PATH, "rb") as f:
        files = {"file": (os.path.basename(FILE_PATH), f, "application/octet-stream")}
        resp = requests.post(
            f"{CISPA_LEADERBOARD_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": CISPA_API_KEY},
            files=files,
            timeout=(10, 120),
        )

    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    try:
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Submission error: {e}")
        print("Server response:", body)
        sys.exit(1)

    print("Successfully submitted.")
    print("Server response:", body)


if __name__ == "__main__":
    main()
