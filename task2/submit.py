"""
Task 2 (MGI) - submit a built submission.npz to the leaderboard.

Mirrors task_template.py's submit() but pulls credentials from
cluster/team_config.py instead of hardcoding the key. This script does NOT run
automatically anywhere - invoke it explicitly when you decide to submit:

    python submit.py submission/submission.npz
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent


def load_team_config():
    spec = importlib.util.spec_from_file_location(
        "team_config", REPO_ROOT / "cluster" / "team_config.py"
    )
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def submit(file_path: str) -> None:
    if not os.path.isfile(file_path):
        print(f"File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_team_config()
    base_url = cfg.CISPA_LEADERBOARD_URL
    api_key = cfg.CISPA_API_KEY
    task_id = cfg.TASK_IDS[2]
    print(f"submitting {file_path} to {base_url}/submit/{task_id} as team {cfg.CISPA_TEAM_NAME}")

    try:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, "application/octet-stream")}
            resp = requests.post(
                f"{base_url}/submit/{task_id}",
                headers={"X-API-Key": api_key},
                files=files,
            )
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text}

        if resp.status_code == 413:
            print("Upload rejected: file too large (HTTP 413).", file=sys.stderr)
            sys.exit(1)

        resp.raise_for_status()
        print("Successfully submitted.")
        print("Server response:", body)
        if body.get("submission_id"):
            print(f"Submission ID: {body['submission_id']}")
    except requests.exceptions.RequestException as e:
        print(f"Submission error: {e}", file=sys.stderr)
        detail = getattr(e, "response", None)
        if detail is not None:
            print("Server response (text):", detail.text, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=str(BASE_DIR / "submission" / "submission.npz"))
    args = ap.parse_args()
    submit(args.file)
