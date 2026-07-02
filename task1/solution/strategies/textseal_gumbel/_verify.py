"""Verify the numpy PRF matches the repo's torch prf_uniform bit-for-bit, then
sanity-check raw score separation on the train split."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "repo")
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, SOLUTION)

import wm_detect as wd  # noqa: E402


def _load_repo_core():
    """Import repo's core.py in isolation (its package __init__ pulls in heavy
    optional deps like sentence_transformers we don't need)."""
    import importlib.util
    import types

    for name in ("textseal", "textseal.watermarking"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = []  # mark as package
            sys.modules[name] = mod
    for name, rel in (("textseal.watermarking.config", "textseal/watermarking/config.py"),
                      ("textseal.watermarking.core", "textseal/watermarking/core.py")):
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["textseal.watermarking.core"]


def verify_prf():
    import torch
    prf_uniform = _load_repo_core().prf_uniform

    rng = np.random.default_rng(0)
    vocab = 151936
    for k in (2, 3):
        for sk in (2004683203, 947821031, 1562881159, 42):
            N = 5000
            windows = rng.integers(0, vocab, size=(N, k), dtype=np.int64)
            targets = rng.integers(0, vocab, size=(N,), dtype=np.int64)
            mine = wd._prf_uniform(windows, targets, sk)   # float64
            theirs = prf_uniform(
                torch.tensor(windows, dtype=torch.long),
                torch.tensor(targets, dtype=torch.long),
                int(sk),
            ).numpy()                                        # float32 (repo .float())
            # what MUST match is the integer hash h = round(r * M)
            h_mine = np.rint(mine * float(wd._M)).astype(np.int64)
            h_theirs = np.rint(theirs.astype(np.float64) * float(wd._M)).astype(np.int64)
            if not np.array_equal(h_mine, h_theirs):
                diff = int((h_mine != h_theirs).sum())
                raise SystemExit(f"HASH MISMATCH k={k} sk={sk}: {diff}/{N} integer hashes differ")
            max_float_gap = float(np.max(np.abs(mine - theirs.astype(np.float64))))
            print(f"  ok k={k} sk={sk}: {N} integer hashes identical "
                  f"(max f32/f64 gap={max_float_gap:.2e})")
    print("PRF verification PASSED (integer hashes match; float gap is f32-vs-f64 only)\n")


def check_separation():
    from common import data, metric

    rows = data.load("train")
    # per-token raw scores pooled
    sg_pos, sg_neg, st_pos, st_neg = [], [], [], []
    pooled_g, pooled_t, labels = [], [], []
    for r in rows:
        t = r["token_ids"]
        y = np.asarray(r["labels"])
        sg = wd.raw_gumbel(t)
        st = wd.raw_textseal(t)
        pooled_g.append(sg)
        pooled_t.append(st)
        labels.append(y)
        sg_pos.append(sg[y == 1]); sg_neg.append(sg[y == 0])
        st_pos.append(st[y == 1]); st_neg.append(st[y == 0])
    sg_pos = np.concatenate(sg_pos); sg_neg = np.concatenate(sg_neg)
    st_pos = np.concatenate(st_pos); st_neg = np.concatenate(st_neg)
    print("RAW per-token score means (H0 expect ~1.0):")
    print(f"  gumbel   : pos={sg_pos.mean():.3f}  neg={sg_neg.mean():.3f}  "
          f"(pos frac={len(sg_pos)/(len(sg_pos)+len(sg_neg)):.3f})")
    print(f"  textseal : pos={st_pos.mean():.3f}  neg={st_neg.mean():.3f}")

    # How many positive tokens does each channel 'light up' (raw > 2.5)?
    thr = 2.5
    print(f"\nfraction of POSITIVE tokens with raw>{thr} (rough family coverage):")
    print(f"  gumbel   : {(sg_pos>thr).mean():.3f}   textseal: {(st_pos>thr).mean():.3f}")
    print(f"fraction of NEGATIVE tokens with raw>{thr}:")
    print(f"  gumbel   : {(sg_neg>thr).mean():.3f}   textseal: {(st_neg>thr).mean():.3f}")

    # raw (unsmoothed) pooled TPR@0.1%FPR per channel and max
    g = np.concatenate(pooled_g); tt = np.concatenate(pooled_t); yy = np.concatenate(labels)
    def squash(x):
        return 1.0 - np.exp(-np.maximum(x, 0.0))
    for name, arr in (("gumbel", g), ("textseal", tt), ("max", np.maximum(g, tt))):
        tpr = metric.tpr_at_fpr(squash(arr), yy, 0.001)
        print(f"  RAW TPR@0.1%FPR [{name}] = {tpr:.4f}")


if __name__ == "__main__":
    verify_prf()
    check_separation()
