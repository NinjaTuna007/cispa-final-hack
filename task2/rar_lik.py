"""
RAR-XL likelihood helpers (Task 2, MGI - step 3 escalation).

Stands up the white-box RAR-XL autoregressive generator and exposes the
per-token log-likelihood used by the detector's Stage-2 membership signal:
  Delta(x) = log P_G(E(x) | c) - log P_G(E(x))     (CPD, members score higher)

Env notes: this venv runs a nightly torch with no matching torchvision, and the
upstream RAR code needs timm + (transitively) torchvision. We shadow timm with a
tiny checkpoint-compatible Mlp (vendor/timm_shim) and stub the few torchvision
symbols the import chain touches (vendor/tvstub), and we construct RAR directly
(not via demo_util, which drags in transformers -> torchvision.io).
"""
import contextlib
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
for _p in ("vendor/timm_shim", "vendor/tvstub", "vendor/pydeps", "vendor/1d-tokenizer"):
    _fp = str(BASE / _p)
    if _fp not in sys.path:
        sys.path.insert(0, _fp)

import torch
from omegaconf import OmegaConf
from modeling.rar import RAR

RAR_CKPT = BASE / "dataset" / "model" / "rar_xl.bin"
RAR_CFG = BASE / "dataset" / "model" / "rar.yaml"


def load_rar(device):
    cfg = OmegaConf.load(RAR_CFG)
    gen = RAR(cfg)
    gen.load_state_dict(torch.load(RAR_CKPT, map_location="cpu"), strict=True)
    gen = gen.to(device).eval()
    gen.requires_grad_(False)
    gen.set_random_ratio(0)          # deterministic raster order
    return gen


def cond_ids_for_class(gen, c):
    """Raw class ids c (B,) in [0,999] -> RAR condition token ids (B,)."""
    return gen.preprocess_condition(c.clone().view(-1), 0.0)


def null_ids(gen, batch, device):
    """Unconditional (class-dropped) condition ids (B,)."""
    return torch.full((batch,), gen.none_condition_id, dtype=torch.long, device=device)


@torch.no_grad()
def token_logprob(gen, tokens, cond_ids, orders=None):
    """Sum_t log P(token_t | tokens_<t, condition) per sample.
    tokens (B,256) long; cond_ids (B,) in RAR token-id space. Returns (B,)."""
    if orders is None:
        orders = gen.get_raster_orders(tokens)
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if tokens.is_cuda else contextlib.nullcontext())
    with amp:
        logits, labels = gen.forward_fn(
            tokens, cond_ids, return_labels=True, orders=orders, is_sampling=True)
    lp = torch.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1).sum(1)


@torch.no_grad()
def estimate_class(gen, tokens_1, class_chunk=500):
    """Best class c* = argmax_c log P(tokens | c) for a single image's tokens
    (1,256). Returns (c_star:int, logp_cstar:float)."""
    device = tokens_1.device
    C = gen.condition_num_classes
    best_lp = torch.full((C,), -1e30, device=device)
    for s in range(0, C, class_chunk):
        classes = torch.arange(s, min(s + class_chunk, C), device=device)
        b = len(classes)
        toks = tokens_1.expand(b, -1)
        cond = cond_ids_for_class(gen, classes)
        best_lp[s:s + b] = token_logprob(gen, toks, cond)
    c_star = int(best_lp.argmax())
    return c_star, float(best_lp[c_star])


@torch.no_grad()
def delta_for_tokens(gen, tokens, class_chunk=500):
    """Per-image CPD Delta = logP|c* - logP|null, plus logP|c* and c*.
    tokens (B,256). Returns dict of numpy arrays."""
    import numpy as np
    device = tokens.device
    B = tokens.shape[0]
    c_star = np.zeros(B, dtype=np.int64)
    logp_c = np.zeros(B, dtype=np.float64)
    for i in range(B):
        cs, lp = estimate_class(gen, tokens[i:i + 1], class_chunk)
        c_star[i], logp_c[i] = cs, lp
        if (i + 1) % 25 == 0:
            print(f"    ...class-scan {i + 1}/{B}", flush=True)
    logp_null = token_logprob(gen, tokens, null_ids(gen, B, device)).cpu().numpy()
    return {"delta": logp_c - logp_null, "logp_c": logp_c,
            "logp_null": logp_null, "c_star": c_star}
