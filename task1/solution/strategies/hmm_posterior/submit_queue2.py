#!/usr/bin/env python3
"""Submission queue #2 (queue #1 drains fable_b12_12 then exits).
Waits for queue #1 to finish before starting."""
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
    ("strategies/hmm_posterior/scores_test_fable_b8_14.jsonl",
     "v30 fable_b8_14: z(fable):z(blend8) 1:4 — bracketing the optimum "
     "(0->0.4678, 1/4->0.4798, 1/3->0.4787, 1/2->0.4656)"),
    ("strategies/hmm_posterior/scores_test_fable_b12_13.jsonl",
     "v30b fable_b12_13: z(fable):z(blend12) 1:3 — blend12 base at the "
     "proven 1/4 fable weight"),
]


def ts():
    return time.strftime("%H:%M:%S")


def queue1_alive():
    out = subprocess.run(["pgrep", "-f", "submit_queue.py"],
                         capture_output=True, text=True).stdout.strip()
    return bool(out)


while queue1_alive():
    print(f"[{ts()}] queue1 still running; waiting 60s", flush=True)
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
print(f"[{ts()}] queue2 drained", flush=True)
