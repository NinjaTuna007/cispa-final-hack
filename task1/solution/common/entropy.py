"""Per-token entropy proxy for task1 (TextSeal entropy-weighted detection).

TextSeal weights each token's watermark score by the local entropy of the
generating distribution: low-entropy (confident) tokens carry ~no watermark
signal, high-entropy tokens carry it. We don't have the exact generator logits,
so we use a small Qwen2.5 proxy (same tokenizer family as the real generator,
Qwen2.5-7B-Instruct) and teacher-force the AUTHORITATIVE token_ids to get, for
each position i, the entropy H_i of the model's predictive distribution for
token i given the true prefix.

GPU-bound and singular by design (one process on the 12GB GPU). Caches results
to `common/entropy_cache/<model_tag>/<split>.npz` (keyed by document_id) so all
CPU strategy/fusion agents can consume entropies without touching the GPU.

Run:  python -m common.entropy --split validation --model Qwen/Qwen2.5-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import data

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = data.TASK_DIR / "solution" / "common" / "entropy_cache"


def _tag(model_name: str) -> str:
    return model_name.split("/")[-1]


def cache_path(split: str, model_name: str) -> Path:
    return CACHE_DIR / _tag(model_name) / f"{split}.npz"


def compute_split(split: str, model_name: str = DEFAULT_MODEL,
                  device: str = "cuda") -> dict[str, np.ndarray]:
    """Teacher-force each doc's token_ids and return {doc_id: per-token entropy}.

    H_for_token[i] = entropy of the distribution that predicts token i (i.e. the
    model's uncertainty at the step that emitted token i). Position 0 (no prefix)
    is backfilled with H at position 1. One doc per forward pass to bound memory
    (logits are (n, ~152k)); entropy computed in fp32 via logsumexp for stability.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = data.load(split)
    AutoTokenizer.from_pretrained(model_name)  # ensure tokenizer is cached
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype).to(device).eval()

    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            ids = torch.tensor(r["token_ids"], dtype=torch.long,
                               device=device).unsqueeze(0)
            logits = model(ids).logits[0].float()          # (n, vocab)
            logZ = torch.logsumexp(logits, dim=-1)          # (n,)
            p = torch.softmax(logits, dim=-1)               # (n, vocab)
            # H = logZ - E_p[logit]  (numerically stable entropy of softmax)
            H = logZ - (p * logits).sum(dim=-1)             # (n,)
            Hn = H.detach().cpu().numpy()
            n = len(r["token_ids"])
            Ht = np.empty(n, dtype=np.float32)
            if n > 1:
                Ht[1:] = Hn[:n - 1]
                Ht[0] = Hn[0]
            elif n == 1:
                Ht[0] = 0.0
            out[r["document_id"]] = Ht
            del logits, p, H
            if (k + 1) % 200 == 0:
                print(f"  {split}: {k+1}/{len(rows)} docs, {time.time()-t0:.0f}s")
    p_out = cache_path(split, model_name)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p_out, **out)
    tot = sum(len(v) for v in out.values())
    print(f"wrote {p_out}  ({len(out)} docs, {tot} tokens, {time.time()-t0:.0f}s)")
    return out


def load_entropy(split: str, model_name: str = DEFAULT_MODEL) -> dict[str, np.ndarray]:
    """Load cached per-token entropies for a split (dict doc_id -> float array)."""
    p = cache_path(split, model_name)
    if not p.exists():
        raise FileNotFoundError(f"No entropy cache at {p}; run `python -m common.entropy --split {split}`")
    z = np.load(p)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "validation", "test"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    compute_split(args.split, args.model, args.device)
