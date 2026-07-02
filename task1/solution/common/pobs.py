"""Per-token observed-token probability p_i from the Qwen2.5-0.5B proxy.

Companion to common/entropy.py (same teacher-forcing pattern, same cache
layout). For each position i, p_i = softmax(logits at step i)[token_i] — the
proxy's probability of the token that actually appears. This is the exact
per-token watermark-strength parameter for the Gumbel-max family: under
watermarking, the selected token's PRF value r has CDF r^(1/p) (density
(1/p) r^{(1-p)/p}); under H0 it is U(0,1). p_i turns the HMM's entropy-binned
histogram emissions into exact analytic LLRs.

Cache: common/pobs_cache/<model_tag>/<split>.npz  ({doc_id: float32[n]}).
Position 0 (no prefix) is backfilled with p at position 1.

Run:  python -m common.pobs --split validation
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import data

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = data.TASK_DIR / "solution" / "common" / "pobs_cache"


def _tag(model_name: str) -> str:
    return model_name.split("/")[-1]


def cache_path(split: str, model_name: str) -> Path:
    return CACHE_DIR / _tag(model_name) / f"{split}.npz"


def compute_split(split: str, model_name: str = DEFAULT_MODEL,
                  device: str = "cuda") -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM

    rows = data.load(split)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype).to(device).eval()

    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            ids = torch.tensor(r["token_ids"], dtype=torch.long,
                               device=device).unsqueeze(0)
            logits = model(ids).logits[0]          # (n, V) fp16
            logp = torch.log_softmax(logits.float(), dim=-1)  # fp32
            # p for token i comes from the step that PREDICTS token i,
            # i.e. logits at position i-1
            tgt = ids[0, 1:]                        # (n-1,)
            lp = logp[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)  # (n-1,)
            p = torch.exp(lp).clamp_(1e-8, 1.0).cpu().numpy().astype(np.float32)
            full = np.empty(len(r["token_ids"]), dtype=np.float32)
            full[1:] = p
            full[0] = p[0] if len(p) else 1.0
            out[r["document_id"]] = full
            if (k + 1) % 100 == 0:
                print(f"  {split}: {k+1}/{len(rows)} docs, {time.time()-t0:.0f}s",
                      flush=True)
    print(f"  {split}: done {len(rows)} docs in {time.time()-t0:.0f}s", flush=True)
    return out


def save(split: str, model_name: str, mapping: dict[str, np.ndarray]) -> Path:
    fp = cache_path(split, model_name)
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp, **mapping)
    return fp


def load_pobs(split: str, model_name: str = DEFAULT_MODEL) -> dict[str, np.ndarray]:
    fp = cache_path(split, model_name)
    if not fp.exists():
        raise FileNotFoundError(
            f"{fp} missing — run: python -m common.pobs --split {split}")
    z = np.load(fp)
    return {k: z[k] for k in z.files}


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
