"""Per-token KGW green MASS g0_i and unigram green mass u0_i (0.5B proxy).

g0_i = P(next token is KGW-green | proxy logits at step i)
     = sum over the position's greenlist of softmax(logits).
The greenlist per position is the CUDA randperm seeded by the anchored-
minhash PRF of the 4-gram ending at i (same construction as
strategies/kgw/kgw_detector.py, bit-verified vs the official repo).

Under KGW watermarking (delta added to green logits) the exact green
probability is the closed form   q1 = e^d*g0 / (e^d*g0 + 1 - g0),  d=1.5.
u0_i is the same with the FIXED unigram partition (fraction=0.5, key
1873092841), strength d=1.0.

Cache: common/greenmass_cache/<model_tag>/<split>.npz with two arrays per
doc: '<doc_id>/g0' and '<doc_id>/u0' (float32[n]). Positions without a full
4-gram context (first 3) carry g0=0.25.

Run:  python -m common.greenmass --split validation
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import data

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = data.TASK_DIR / "solution" / "common" / "greenmass_cache"
KGW_GAMMA = 0.25


def _tag(model_name: str) -> str:
    return model_name.split("/")[-1]


def cache_path(split: str, model_name: str) -> Path:
    return CACHE_DIR / _tag(model_name) / f"{split}.npz"


def compute_split(split: str, model_name: str = DEFAULT_MODEL,
                  device: str = "cuda") -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM

    sol = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(sol / "strategies" / "kgw"))
    sys.path.insert(0, str(sol / "strategies" / "unigram"))
    from kgw_detector import compute_seeds_targets, VOCAB_SIZE, _MOD  # noqa: E402
    import run as unirun  # noqa: E402  (strategies/unigram/run.py)

    uni_mask_np = unirun.build_green_mask(unirun.get_vocab_size(),
                                          unirun.FRACTION, unirun.WATERMARK_KEY)

    rows = data.load(split)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype).to(device).eval()
    model_vocab = model.config.vocab_size

    gl_size = int(VOCAB_SIZE * KGW_GAMMA)
    rng = torch.Generator(device=device)
    uni_mask = torch.from_numpy(
        uni_mask_np[:model_vocab].astype(np.bool_)).to(device)

    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            ids = torch.tensor(r["token_ids"], dtype=torch.long,
                               device=device).unsqueeze(0)
            n = ids.shape[1]
            logits = model(ids).logits[0].float()          # (n, V)
            probs = torch.softmax(logits, dim=-1)          # (n, V)
            # green mass for the step PREDICTING token i uses probs[i-1]
            g0 = np.full(n, KGW_GAMMA, dtype=np.float32)
            seeds, _tg = compute_seeds_targets(r["token_ids"])
            # seeds[j] seeds the greenlist for token index j+3
            for j, seed in enumerate(seeds.tolist()):
                i = j + 3                     # token position this greenlist governs
                if i == 0:
                    continue
                rng.manual_seed(int(seed) % _MOD)
                perm = torch.randperm(VOCAB_SIZE, device=device, generator=rng)
                green_ids = perm[:gl_size]
                green_ids = green_ids[green_ids < model_vocab]
                g0[i] = float(probs[i - 1, green_ids].sum())
            u0_t = (probs[:-1] * uni_mask[None, :]).sum(dim=1)   # (n-1,)
            u0 = np.empty(n, dtype=np.float32)
            u0[1:] = u0_t.cpu().numpy()
            u0[0] = 0.5
            out[f"{r['document_id']}/g0"] = g0
            out[f"{r['document_id']}/u0"] = u0
            if (k + 1) % 50 == 0:
                print(f"  {split}: {k+1}/{len(rows)} docs, {time.time()-t0:.0f}s",
                      flush=True)
    print(f"  {split}: done {len(rows)} docs in {time.time()-t0:.0f}s", flush=True)
    return out


def save(split: str, model_name: str, mapping) -> Path:
    fp = cache_path(split, model_name)
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp, **mapping)
    return fp


def load_greenmass(split: str, model_name: str = DEFAULT_MODEL):
    fp = cache_path(split, model_name)
    if not fp.exists():
        raise FileNotFoundError(
            f"{fp} missing — run: python -m common.greenmass --split {split}")
    z = np.load(fp)
    g0, u0 = {}, {}
    for key in z.files:
        doc, kind = key.rsplit("/", 1)
        (g0 if kind == "g0" else u0)[doc] = z[key]
    return g0, u0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True,
                    choices=["train", "validation", "test"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    fp = cache_path(args.split, args.model)
    if fp.exists():
        print(f"already cached: {fp}")
    else:
        m = compute_split(args.split, args.model)
        print(f"saved {save(args.split, args.model, m)}")
