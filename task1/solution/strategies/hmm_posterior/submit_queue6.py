#!/usr/bin/env python3
"""Queue 6: trio refinements around the 0.4881 (79/63/b8 2:1:1) result."""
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
    ("strategies/hmm_posterior/scores_test_tri_79_63_b8_311.jsonl",
     "tri 3:1:1 z(0.4879)+z(0.4763)+z(blend8) — friend-heavier variant of "
     "the 0.4881 trio"),
    ("strategies/hmm_posterior/scores_test_tri_79_63_b13.jsonl",
     "tri 2:1:1 z(0.4879)+z(0.4763)+z(blend13) — blend13 base swap"),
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
print(f"[{ts()}] queue6 drained", flush=True)
