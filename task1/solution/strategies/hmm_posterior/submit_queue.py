#!/usr/bin/env python3
"""Persistent submission queue: retries each file until HTTP 200, then moves
on. Survives team-cooldown collisions (429 -> wait what the server says + a
small jitter, retry). Logs every attempt; RUNLOG gets the usual stamp from
common.submit. Run detached: nohup python3 submit_queue.py > log 2>&1 &
Queue defined in QUEUE below (file, note)."""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
os.chdir(SOLUTION)
from common.submit import submit  # noqa: E402

QUEUE = [
    ("strategies/hmm_posterior/scores_test_fable_b8_13.jsonl",
     "v28c fable_b8_13: z(fable):z(blend8) 1:3 — bisecting "
     "(0->0.4678, 1/3->0.4787, 1/2->0.4656)"),
    ("strategies/hmm_posterior/scores_test_fable_b12_12.jsonl",
     "v29 fable_b12_12: z(fable):z(blend12) 1:2 — blend12 = b8 + condrank w2 "
     "(val 0.5153, local record)"),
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
            m = body.get("detail", "")
            import re
            g = re.search(r"Wait (\d+) seconds", m)
            wait = int(g.group(1)) if g else 60
            print(f"[{ts()}] {os.path.basename(fp)}: 429 wait {wait}s",
                  flush=True)
            time.sleep(min(wait, 300) + random.uniform(1, 5))
            continue
        print(f"[{ts()}] {os.path.basename(fp)}: HTTP {code} {body} — "
              f"retry in 120s", flush=True)
        time.sleep(120)
print(f"[{ts()}] queue drained", flush=True)
