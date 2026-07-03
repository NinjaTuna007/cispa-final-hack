#!/usr/bin/env python3
"""Submission queue #3: fable+blend13. Waits for queues 1 and 2."""
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
os.chdir(SOLUTION)
from common.submit import submit  # noqa: E402

QUEUE = [
    ("strategies/hmm_posterior/scores_test_fable_b13_13.jsonl",
     "v31 fable_b13_13: z(fable):z(blend13) 1:3 — blend13 = randomized "
     "coarse-weight search winner (val 0.5184: +condrank2 +condmar1 flatB2)"),
]


def ts():
    return time.strftime("%H:%M:%S")


def earlier_queue_alive():
    out = subprocess.run(
        ["pgrep", "-f", "submit_queue2?\\.py"],
        capture_output=True, text=True).stdout.strip().splitlines()
    me = str(os.getpid())
    return any(pid != me for pid in out)


while earlier_queue_alive():
    print(f"[{ts()}] earlier queue running; waiting 60s", flush=True)
    time.sleep(60)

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
        print(f"[{ts()}] {os.path.basename(fp)}: HTTP {code} {body} — "
              f"retry in 120s", flush=True)
        time.sleep(120)
print(f"[{ts()}] queue3 drained", flush=True)
