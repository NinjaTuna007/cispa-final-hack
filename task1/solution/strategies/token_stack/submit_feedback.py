#!/usr/bin/env python3
"""Submission-feedback hyperparameter tuner (public score as objective).

WARNING: uses PUBLIC leaderboard score only (scalar) -- high overfit risk on the
30% public split. Use sparingly; prefer train+val pooled metrics first.

Workflow:
  1. Build candidate submission locally
  2. Submit via common.submit
  3. Log (config, public_score) to feedback_log.jsonl
  4. Pick next config heuristically

This is the "submission hack" the user asked for -- NOT training on labels from
the server (we never get those), only using the returned scalar score to rank
configs we cannot distinguish locally.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
sys.path.insert(0, str(SOLUTION))

from common import submit  # noqa: E402

LOG = HERE / "feedback_log.jsonl"


def log_entry(entry: dict):
    with open(LOG, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def do_submit(path: Path, note: str, force: bool = False):
    try:
        body = submit.submit(path, note, force=force)
    except RuntimeError as e:
        if "Cooldown" in str(e):
            print(str(e))
            return None
        raise
    entry = dict(ts=time.time(), file=str(path), note=note, response=body)
    log_entry(entry)
    print(json.dumps(body, indent=2))
    return body


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--note", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    do_submit(args.file, args.note, force=args.force)
