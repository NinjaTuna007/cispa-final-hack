#!/usr/bin/env python3
"""ENDGAME LADDER — the last ~60 minutes, one controlled submission queue.

Replaces submit_queue_final*.py + watch_friends.py (killed 08:55). Strategy:
every ~5.2 min submit the next-highest-EV candidate, re-checking friends/
before each slot so a newly pulled friend file preempts everything.

Priority:
  1. Any NEW friend file with score-name >= 0.4880: tri z(new)+z(0.4763)
     +z(blend8) 2:1:1 (the proven 0.4881 shape), then quad with 0.4879.
  2. Pre-built untried candidates, best-first (see LADDER).
Stops at T_STOP (09:56 local) to guarantee the last upload completes.
Logs to stdout + RUNLOG via common.submit.
"""
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
FRIENDS = os.path.join(SOLUTION, "strategies", "friends")
sys.path.insert(0, SOLUTION)
from common import data  # noqa: E402
from common.submit import submit  # noqa: E402

import numpy as np  # noqa: E402

T_STOP = time.mktime(time.strptime("2026-07-03 09:56:00", "%Y-%m-%d %H:%M:%S"))
PACE = 312   # seconds between successful submissions

BLEND8 = os.path.join(HERE, "scores_test_hsmm_blend8.jsonl")
FR63 = os.path.join(FRIENDS, "0_4763.jsonl")
FR79 = os.path.join(FRIENDS, "0_4879.jsonl")

# fallback ladder: untried, best-expected-first (queue2 leftovers curated)
BLEND12 = os.path.join(HERE, "scores_test_hsmm_blend12.jsonl")
LADDER = [
    ("vE_b8_w55", [(FR63, 55), (BLEND8, 45)],
     "untested 0.55/0.45 side of Michael's v15 bracket (0.6->0.4879, 0.65->0.4858)"),
    ("vE_b12_w60", [(FR63, 60), (BLEND12, 40)],
     "Michael's v15 shape with our condrank-upgraded blend12 base"),
    ("vE_b8_79_631", [(FR63, 6), (BLEND8, 3), (FR79, 1)],
     "v15 + light 4879 stabilizer"),
    ("tri_76_63_b8", [(os.path.join(FRIENDS, "0_4876.jsonl"), 2), (FR63, 1), (BLEND8, 1)],
     "newest friend line in the proven shape"),
]

_done = set()


def zblend(members, out_path):
    rows = data.load("test")
    order = [r["document_id"] for r in rows]
    zs, ws = [], []
    for path, w in members:
        m = {}
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                m[d["document_id"]] = np.asarray(d["scores"], float)
        flat = np.concatenate([m[did] for did in order])
        zs.append((flat - flat.mean()) / (flat.std() + 1e-12))
        ws.append(float(w))
    w = np.asarray(ws); w /= w.sum()
    blend = sum(wi * zi for wi, zi in zip(w, zs))
    lo, hi = blend.min(), blend.max()
    b01 = (blend - lo) / (hi - lo + 1e-12)
    i = 0
    with open(out_path, "w") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.round(b01[i:i + n], 6); i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(v) for v in sc]},
                                separators=(",", ":")) + "\n")
    return out_path


def new_friend_candidates():
    """Friend files >= 0.4880 not yet used -> highest first."""
    out = []
    for fp in glob.glob(os.path.join(FRIENDS, "0_*.jsonl")):
        m = re.match(r"0_(\d{4})b?\.jsonl", os.path.basename(fp))
        if not m:
            continue
        score = int(m.group(1))
        if score >= 4880 and fp not in _done:
            out.append((score, fp))
    return [fp for _, fp in sorted(out, reverse=True)]


def try_pull():
    subprocess.run(["git", "-C", SOLUTION, "pull", "--rebase", "-q"],
                   timeout=60, capture_output=True)


def submit_retry(fp, note):
    for k in range(6):
        if time.time() > T_STOP + 120:
            return False
        try:
            body = submit(fp, note, force=True)
            if body.get("_status_code") != 200:
                det = str(body.get("detail", body))
                m2 = re.search(r"Wait (\d+) seconds", det)
                w2 = int(m2.group(1)) + 4 if m2 else 65
                print(f"http {body.get('_status_code')}: wait {w2}", flush=True)
                time.sleep(min(w2, 310))
                continue
            print(f"OK {os.path.basename(fp)} -> {body.get('score')}", flush=True)
            return True
        except Exception as e:
            msg = str(e)
            mwait = re.search(r"Wait (\d+) seconds", msg)
            wait = int(mwait.group(1)) + 4 if mwait else 65
            print(f"retry {k}: {msg[:90]} (wait {wait})", flush=True)
            time.sleep(min(wait, 310))
    return False


def main():
    ladder = list(LADDER)
    while time.time() < T_STOP:
        try:
            try_pull()
        except Exception:
            pass
        # priority 1: new strong friend file
        fps = new_friend_candidates()
        if fps:
            fp = fps[0]
            _done.add(fp)
            tag = os.path.basename(fp)[:-6]
            out = os.path.join(HERE, f"final_tri_{tag}.jsonl")
            zblend([(fp, 2), (FR63, 1), (BLEND8, 1)], out)
            ok = submit_retry(out, f"FINAL tri z({tag})+z(4763)+z(b8) 2:1:1 (proven shape, new friend file)")
            # follow-up quad next round via ladder push
            ladder.insert(0, (f"quad_{tag}_79_b8", [(fp, 2), (FR79, 1), (BLEND8, 1)],
                              "quad on the new friend file"))
        elif ladder:
            name, members, why = ladder.pop(0)
            out = os.path.join(HERE, f"final_{name}.jsonl")
            try:
                zblend(members, out)
            except Exception as e:
                print(f"skip {name}: {e}", flush=True)
                continue
            submit_retry(out, f"FINAL {name}: {why}")
        else:
            time.sleep(30)
            continue
        time.sleep(PACE)
    print("T_STOP reached — ladder closed.", flush=True)


if __name__ == "__main__":
    main()
