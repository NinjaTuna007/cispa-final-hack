#!/usr/bin/env python3
"""Final stretch: submit mega-blend candidates (friends+ours, no new files needed)."""
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__DIR__ := __file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
os.chdir(SOLUTION)
from common.submit import submit  # noqa: E402

FB = "strategies/hmm_posterior/final_blends"
# Priority: most decorrelated stacks first; skip tri791 (already 0.4881)
QUEUE = [
    (f"{FB}/mega_quad834.jsonl",
     "quad z(4879)+z(4763)+z(fable4083)+z(blend8) 1:1:1:2 — fable decorrelator"),
    (f"{FB}/mega_quad8358.jsonl",
     "quad z(4763)+z(fable)+z(4858b)+z(b8) 2:1:1:2"),
    (f"{FB}/mega_63+4083+b8.jsonl",
     "tri z(4763)+z(fable)+z(b8) 2:2:2 equal strong decorrelators"),
    (f"{FB}/mega_penta.jsonl",
     "penta z(4879)+z(4763)+z(fable)+z(4858b)+z(b8) 1:1:1:1:2"),
    (f"{FB}/mega_top4+b8.jsonl",
     "5-way top friends + heavy b8 (4879/4870/4863/4763/b8)"),
    (f"{FB}/mega_quad834b.jsonl",
     "quad z(4763)+z(fable)+z(4861)+z(b8) 2:1:1:2"),
    (f"{FB}/mega_penta2.jsonl",
     "penta z(4763)+z(fable)+z(4705)+z(4856)+z(b8) historical friends"),
    (f"{FB}/mega_63+4083+b13.jsonl",
     "tri z(4763)+z(fable)+z(blend13) 2:1:2"),
    (f"{FB}/mega_allfriends+b8.jsonl",
     "ALL 11 friends + b8/b12/b13/fable (3x ours) democratic mega-blend"),
    (f"{FB}/mega_b13tri.jsonl",
     "tri z(4879)+z(4763)+z(blend13) 2:1:1"),
    (f"{FB}/mega_b12tri.jsonl",
     "tri z(4879)+z(4763)+z(blend12) 2:1:1"),
    (f"{FB}/mega_fabletri.jsonl",
     "tri z(4879)+z(4763)+z(fable+b8) 2:1:1"),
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
print(f"[{ts()}] final queue drained", flush=True)
