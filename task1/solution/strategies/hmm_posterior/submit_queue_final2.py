#!/usr/bin/env python3
"""Queue 2: decorrelated blends (no 4879/4870 — avoid internal-blend dilution)."""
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

FB = "strategies/hmm_posterior/final_blends"
QUEUE = [
    (f"{FB}/nodecor_nodecor_63f8.jsonl",
     "nodecor tri z(4763)+z(fable)+z(b8) 2:2:2 no high-score friends"),
    (f"{FB}/nodecor_nodecor_63f8b.jsonl",
     "nodecor quad 4763+fable+4858b+b8 2:1:1:2"),
    (f"{FB}/nodecor_nodecor_5way.jsonl",
     "nodecor 5-way 4763+fable+4858b+4861+b8"),
    (f"{FB}/nodecor_nodecor_63f13.jsonl",
     "nodecor tri 4763+fable+blend13 2:1:2"),
    (f"{FB}/nodecor_nodecor_63f861.jsonl",
     "nodecor quad 4763+fable+4861+b8"),
    (f"{FB}/mega_r3.jsonl",
     "random mega r3: 4879+4763+fable+4711+4863+4861+b8"),
    (f"{FB}/mega_r5.jsonl",
     "random mega r5: 4711+4858+4858b+fable+4879+4763+b8"),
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
print(f"[{ts()}] queue2 drained", flush=True)
