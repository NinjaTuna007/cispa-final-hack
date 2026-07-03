#!/usr/bin/env python3
"""Friends-folder watcher: git-pull loop; for every NEW score file pushed by
teammates to strategies/friends/ (named like 0_4856.jsonl = public 0.4856),
schema-validate, z-blend with our best base + fable v7, and submit via the
same retry-until-200 logic as the queues. Single-threaded; safe to leave
running. State in /tmp/friends_seen.txt.

Blend policy per new file (2 submissions):
  A: z(new):z(blend8_base) at w_new:w_base by relative public strength
  B: triple z(new) + z(fable_v7) + z(blend8_base) at (2,1,2)
Skips fable_v7 (already exploited) and files we generated ourselves.
"""
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
ROOT = SOLUTION.parents[1]
FRIENDS = HERE.parent / "friends"
sys.path.insert(0, str(SOLUTION))
os.chdir(SOLUTION)
from common import data  # noqa: E402
from common.submit import submit  # noqa: E402

BASE = HERE / "scores_test_hsmm_blend8.jsonl"   # best public base (0.4678)
FABLE = FRIENDS / "0_4083.jsonl"   # fable v7 (decorrelated older model)
SEEN = Path("/tmp/friends_seen.txt")
BASE_PUB = 0.4678


def ts():
    return time.strftime("%H:%M:%S")


def load_seen():
    if SEEN.exists():
        return set(SEEN.read_text().split())
    return set()


def mark_seen(name):
    with open(SEEN, "a") as fh:
        fh.write(name + "\n")


def git_pull():
    r = subprocess.run(
        ["git", "-C", str(ROOT), "pull", "--rebase", "--autostash"],
        capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        print(f"[{ts()}] git pull failed: {r.stderr.strip()[:200]}",
              flush=True)


def validate(fp, expected):
    try:
        seen = set()
        with open(fp) as fh:
            for line in fh:
                o = json.loads(line)
                if set(o) != {"document_id", "scores"}:
                    return False
                d = o["document_id"]
                if d not in expected or d in seen:
                    return False
                seen.add(d)
                s = o["scores"]
                if len(s) != expected[d]:
                    return False
                a = np.asarray(s, float)
                if not np.all(np.isfinite(a)) or a.min() < 0 or a.max() > 1:
                    return False
        return len(seen) == len(expected)
    except Exception as e:
        print(f"[{ts()}] validate error {fp}: {e}", flush=True)
        return False


def zblend(files, weights, order, out_fp):
    members = []
    for f in files:
        m = {}
        with open(f) as fh:
            for line in fh:
                d = json.loads(line)
                m[d["document_id"]] = np.asarray(d["scores"], float)
        members.append(np.concatenate([m[did] for did in order]))
    zs = [(p - p.mean()) / (p.std() + 1e-12) for p in members]
    w = np.asarray(weights, float)
    w = w / w.sum()
    blend = sum(wi * zi for wi, zi in zip(w, zs))
    lo, hi = blend.min(), blend.max()
    return (blend - lo) / (hi - lo + 1e-12)


def write_scores(flat, rows, out_fp):
    i = 0
    with open(out_fp, "w") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.round(flat[i:i + n], 6)
            i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in sc]},
                                separators=(",", ":")) + "\n")


def submit_until_200(fp, note):
    while True:
        try:
            body = submit(str(fp), note, force=True)
        except Exception as e:
            print(f"[{ts()}] {fp.name}: EXC {e}; retry in 60s", flush=True)
            time.sleep(60)
            continue
        code = body.get("_status_code")
        if code == 200:
            print(f"[{ts()}] {fp.name}: 200 score={body.get('score')} "
                  f"id={body.get('submission_id')}", flush=True)
            time.sleep(305 + random.uniform(0, 10))
            return body
        if code == 429:
            g = re.search(r"Wait (\d+) seconds", body.get("detail", ""))
            wait = int(g.group(1)) if g else 60
            print(f"[{ts()}] {fp.name}: 429 wait {wait}s", flush=True)
            time.sleep(min(wait, 300) + random.uniform(1, 5))
            continue
        print(f"[{ts()}] {fp.name}: HTTP {code} {body}; retry in 120s",
              flush=True)
        time.sleep(120)


def main():
    rows = data.load("test")
    expected = {r["document_id"]: len(r["token_ids"]) for r in rows}
    order = [r["document_id"] for r in rows]
    seen = load_seen()
    seen.add("submission_fable_v7.jsonl")
    print(f"[{ts()}] watcher up; seen={len(seen)}", flush=True)
    while True:
        git_pull()
        for fp in sorted(FRIENDS.glob("*.jsonl")):
            if fp.name in seen:
                continue
            seen.add(fp.name)
            mark_seen(fp.name)
            m = re.match(r"(\d)_(\d+)", fp.stem)
            pub = float(f"{m.group(1)}.{m.group(2)}") if m else None
            print(f"[{ts()}] NEW friend file {fp.name} (public={pub})",
                  flush=True)
            if not validate(fp, expected):
                print(f"[{ts()}] {fp.name}: INVALID schema — skipped",
                      flush=True)
                continue
            w_new = 2 if (pub or 0) >= BASE_PUB else 1
            tag = fp.stem
            outA = HERE / f"scores_test_fr_{tag}_A.jsonl"
            write_scores(zblend([fp, BASE], [w_new, 2], order, outA),
                         rows, outA)
            outB = HERE / f"scores_test_fr_{tag}_B.jsonl"
            write_scores(zblend([fp, FABLE, BASE], [2, 1, 2], order, outB),
                         rows, outB)
            submit_until_200(outA, f"fr_{tag}_A: z(friend {pub}):z(blend8) "
                                   f"{w_new}:2")
            submit_until_200(outB, f"fr_{tag}_B: z(friend {pub}) + "
                                   f"z(fable) + z(blend8) 2:1:2")
        time.sleep(120)


if __name__ == "__main__":
    main()
