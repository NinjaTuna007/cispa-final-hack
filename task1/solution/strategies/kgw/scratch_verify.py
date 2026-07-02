"""Scratch: verify CUDA greenlist gotcha, sweep vocab_size, confirm fast path matches repo.

Not a deliverable; used to lock down correctness before building run.py.
"""
import sys, time, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "lm-watermarking"
SOL = HERE.parents[1]  # task1/solution
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SOL))

import numpy as np
import torch
from common import data

SCHEME = "ff-anchored_minhash_prf-4-True-1306382177"
GAMMA = 0.25

from extended_watermark_processor import WatermarkDetector
import alternative_prf_schemes as aps


def build_detector(vocab_size, device):
    return WatermarkDetector(
        vocab=list(range(vocab_size)),
        gamma=GAMMA,
        delta=1.5,
        seeding_scheme=SCHEME,
        select_green_tokens=True,
        device=torch.device(device),
        tokenizer=object(),  # bypass assert; we never call raw-text path
        normalizers=[],
        ignore_repeated_ngrams=True,
    )


def green_mask_repo(det, token_ids):
    """Per-token green indicator via repo _score_sequence; index k -> token k+3."""
    ids = torch.tensor(token_ids, dtype=torch.long)
    sd = det._score_sequence(ids, return_green_token_mask=True)
    return np.array(sd["green_token_mask"], dtype=np.int8), sd["z_score"], sd["green_fraction"]


def sanity(split, vocab_size, device, n_docs=20):
    det = build_detector(vocab_size, device)
    rows = data.load(split)[:n_docs]
    pos_green = pos_tot = neg_green = neg_tot = 0
    t = time.time()
    for r in rows:
        tid = r["token_ids"]
        lab = r["labels"]
        gm, z, gf = green_mask_repo(det, tid)
        # gm[k] corresponds to token index k+3
        for k, g in enumerate(gm):
            i = k + 3
            if lab[i] == 1:
                pos_green += int(g); pos_tot += 1
            else:
                neg_green += int(g); neg_tot += 1
    dt = time.time() - t
    pf = pos_green / max(pos_tot, 1)
    nf = neg_green / max(neg_tot, 1)
    print(f"  vocab={vocab_size} device={device}: "
          f"green-frac POS={pf:.3f} (n={pos_tot})  NEG={nf:.3f} (n={neg_tot})  "
          f"[{dt:.1f}s/{n_docs}docs]")
    return pf, nf


if __name__ == "__main__":
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    print("fixed_table[:5]", aps.fixed_table[:5].tolist(), "(should be deterministic)")

    print("\n=== CUDA gotcha + vocab sweep (validation, 20 docs) ===")
    for vs in (151936, 151665, 151643):
        sanity("validation", vs, "cuda", n_docs=20)
    print("  --- CPU (should look ~gamma everywhere if gotcha is real) ---")
    sanity("validation", 151936, "cpu", n_docs=20)
