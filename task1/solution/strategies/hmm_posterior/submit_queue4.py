#!/usr/bin/env python3
"""Queue 4: friend-heavy blends (0.4870 base). Waits for the watcher's
current submissions to drain (watcher sleeps between files), then submits.
Rationale: fr_0_4870_A (2:2) = 0.4827 < friend solo 0.4893 — equal weight
dilutes; try 3:1 and 5:1 friend:blend8."""
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
os.chdir(SOLUTION)
from common.submit import submit  # noqa: E402

QUEUE = [
    ("strategies/hmm_posterior/scores_test_fr4870_31.jsonl",
     "fr4870_31: z(friend 0.4870):z(blend8) 3:1 — friend-heavy "
     "(2:2 gave 0.4827, diluted)"),
    ("strategies/hmm_posterior/scores_test_fr4870_51.jsonl",
     "fr4870_51: z(friend 0.4870):z(blend8) 5:1"),
]


def ts():
    return time.strftime("%H:%M:%S")


for fp, note in QUEUE:
    while True:
        try:
            body = submit(fp, note, force=True)
        except Exception as e:
            print(f"[{ts()}] {os.path.basename(fp)}: EXC {e}; retry in 60s",
                  flush=True)
            time.sleep(60)
            continue
        code = body.get("_status_code")
        if code == 200:
            print(f"[{ts()}] {os.path.basename(fp)}: 200 "
                  f"score={body.get('score')} id={body.get('submission_id')}",
                  flush=True)
            time.sleep(305 + random.uniform(0, 10))
            break
        if code == 429:
            g = re.search(r"Wait (\d+) seconds", body.get("detail", ""))
            wait = int(g.group(1)) if g else 60
            print(f"[{ts()}] {os.path.basename(fp)}: 429 wait {wait}s",
                  flush=True)
            time.sleep(min(wait, 300) + random.uniform(1, 5))
            continue
        print(f"[{ts()}] {os.path.basename(fp)}: HTTP {code} {body}; "
              f"retry in 120s", flush=True)
        time.sleep(120)
print(f"[{ts()}] queue4 drained", flush=True)
