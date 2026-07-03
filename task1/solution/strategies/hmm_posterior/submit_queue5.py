#!/usr/bin/env python3
"""Queue 5: multi-member decorrelated blends around friends' 0.4879/0.4763."""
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
    ("strategies/hmm_posterior/scores_test_quad_79_63_fable_b8.jsonl",
     "quad: z(0.4879)x2 + z(0.4763) + z(fable) + z(blend8)x2 — max "
     "decorrelation stack (fr63+b8 2:2 gave +0.0107 over solo)"),
    ("strategies/hmm_posterior/scores_test_tri_79_63_b8.jsonl",
     "tri: z(0.4879)x2 + z(0.4763) + z(blend8) 2:1:1"),
    ("strategies/hmm_posterior/scores_test_tri_63_fable_b8.jsonl",
     "tri: z(0.4763)x2 + z(fable) + z(blend8)x2 — friend63-centered"),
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
print(f"[{ts()}] queue5 drained", flush=True)
