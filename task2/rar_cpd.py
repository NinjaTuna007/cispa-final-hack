"""Task 2 (MGI) -- RAR-XL conditional-prior-density (CPD) membership signal.

The hidden detector's core claim (paper): model-*generated* (G) images look
member-like because they sit in the high-density region of the generator's own
autoregressive prior. This file quantifies that with the REAL RAR-XL: for each
image we compute the mean per-token *negative log-likelihood* (NLL) of the
image's own MaskGIT-VQGAN token sequence under RAR, using the UNCONDITIONAL
(null / none-condition) prompt because we do NOT have the images' class labels.

    lower NLL  ==  more model-typical  ==  more member-like
    higher NLL ==  more surprising     ==  more non-member-like

We deliberately mirror RAR's own training objective (`ARLoss` in
modeling/modules/losses.py) so the score is exactly the loss the model was
trained to minimise:

    logits, labels = rar(input_ids, condition, return_labels=True)   # forward_fn
    shift_logits   = logits[..., :-1, :]         # drop the last position
    NLL_i          = mean_t CrossEntropy(shift_logits_i, labels_i)   # per image

`condition` is the none-condition id (get_none_condition), so this is the
label-free unconditional density. With set_random_ratio(0) RAR uses a
deterministic raster factorisation order; with k_orders>1 we average the NLL
over that many random factorisation orders for a more stable density estimate.

Run (on Modal, cwd /task2, weights symlinked):
    python rar_cpd.py --out submission/rar_nll_report.json --batch 8 --k-orders 1

Deps: torch, timm, omegaconf, numpy (+ vendored 1d-tokenizer & the two weights).
CLUSTER-ONLY: imports the real tokenizer + RAR-XL and needs both .bin weights.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
VENDOR = BASE_DIR / "vendor"
# omegaconf lives in the vendored pydeps target dir; RAR lives in the clone.
sys.path.insert(0, str(VENDOR / "pydeps"))
sys.path.insert(0, str(VENDOR / "1d-tokenizer"))

# Proven tokenizer loader + converters + the 900-image reference loader.
from reconstruct_to_g import (  # noqa: E402
    MaskGitVQTokenizer,
    TOKENIZER_WEIGHT,
    DEVICE,
    u8_hwc_to_chw01,
    load_reference_images,
)

RAR_WEIGHT = BASE_DIR / "dataset" / "model" / "rar_xl.bin"
DEFAULT_OUT = BASE_DIR / "submission" / "rar_nll_report.json"

# RAR-XL hyperparameters (the runtime weight is the XL generator, 32 layers).
RAR_XL_CONFIG = {
    "experiment": {
        "generator_checkpoint": str(RAR_WEIGHT),
    },
    "model": {
        "vq_model": {
            "codebook_size": 1024,
            "token_size": 256,
            "num_latent_tokens": 256,
        },
        "generator": {
            "hidden_size": 1280,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "intermediate_size": 5120,
            "image_seq_len": 256,
            "condition_num_classes": 1000,
            "dropout": 0.1,
            "attn_drop": 0.1,
            "class_label_dropout": 0.1,
            "use_checkpoint": False,
        },
    },
}


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rar(weight=RAR_WEIGHT, device=DEVICE):
    """Build RAR-XL, load the REAL weights, eval + frozen + deterministic order.

    Replicates demo_util.get_rar_generator without importing the heavy demo_util
    module chain (TiTok/TATiTok/MaskGen). Returns the model on `device`.
    """
    from omegaconf import OmegaConf
    from modeling.rar import RAR

    cfg = OmegaConf.create(RAR_XL_CONFIG)
    cfg.experiment.generator_checkpoint = str(weight)

    rar = RAR(cfg)
    state = torch.load(str(weight), map_location="cpu")
    # Some checkpoints wrap the weights; accept a bare state_dict or a dict with
    # a 'model'/'state_dict' key.
    if isinstance(state, dict) and "model" in state and "cls_token" not in state:
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state and "cls_token" not in state:
        state = state["state_dict"]
    rar.load_state_dict(state)
    rar.eval()
    rar.requires_grad_(False)
    rar.set_random_ratio(0)  # deterministic raster order
    return rar.to(device)


@torch.no_grad()
def images_to_tokens(tok: MaskGitVQTokenizer, imgs_u8: np.ndarray, batch: int) -> np.ndarray:
    """(K,256,256,3) uint8 -> (K,256) int64 MaskGIT-VQGAN VQ token ids.

    ids = tok.quantize(tok.encoder(x))[1], i.e. the hard nearest-codebook index
    per latent position (0..1023), the exact sequence RAR is a prior over.
    """
    out = []
    for i in range(0, len(imgs_u8), batch):
        x = u8_hwc_to_chw01(imgs_u8[i:i + batch])
        h = tok.encoder(x)
        _, indices, _ = tok.quantize(h)      # (b, 256)
        out.append(indices.to(torch.int64).cpu())
    return torch.cat(out, dim=0).numpy()


@torch.no_grad()
def _nll_one_pass(rar, token_ids: torch.Tensor, batch: int) -> np.ndarray:
    """One factorisation-order pass: per-image mean per-token NLL, (N,) numpy.

    Uses forward(..., return_labels=True) so ordering/target alignment matches
    RAR's own ARLoss exactly: shift_logits = logits[:, :-1, :], targets = labels
    (both already permuted consistently by RAR's sampled order).
    """
    N = token_ids.shape[0]
    nll = np.empty(N, dtype=np.float64)
    for i in range(0, N, batch):
        ids = token_ids[i:i + batch]                       # (b, 256) long, on device
        b = ids.shape[0]
        # Label-free: unconditional / none-condition prompt.
        cond = torch.zeros(b, dtype=torch.long, device=ids.device)
        null = rar.get_none_condition(cond)                # full of none_condition_id
        logits, labels = rar(ids, null, return_labels=True)  # (b, 257, V), (b, 256)
        shift_logits = logits[:, :-1, :].contiguous()       # (b, 256, V)
        V = shift_logits.shape[-1]
        ce = F.cross_entropy(
            shift_logits.reshape(-1, V).float(),
            labels.reshape(-1),
            reduction="none",
        ).view(b, -1)                                        # (b, 256)
        nll[i:i + b] = ce.mean(dim=1).double().cpu().numpy()
    return nll


def rar_nll(rar, token_ids, batch: int, k_orders: int = 1, seed: int = 0) -> np.ndarray:
    """Per-image mean per-token unconditional NLL under RAR. (N,) numpy, float64.

    k_orders == 1 : deterministic raster order (set_random_ratio(0)), matching
                    RAR's default sampling factorisation. Fully deterministic.
    k_orders  > 1 : average NLL over that many RANDOM factorisation orders
                    (set_random_ratio(1.0)); seeded per pass for determinism.
    Lower NLL == more member-like.
    """
    dev = next(rar.parameters()).device
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=dev)

    if k_orders <= 1:
        rar.set_random_ratio(0.0)
        _seed_all(seed)
        return _nll_one_pass(rar, ids, batch)

    rar.set_random_ratio(1.0)
    acc = np.zeros(ids.shape[0], dtype=np.float64)
    for k in range(k_orders):
        _seed_all(seed + k)                                  # deterministic order draws
        acc += _nll_one_pass(rar, ids, batch)
    rar.set_random_ratio(0.0)                                # restore default
    return acc / k_orders


def membership_score(rar, tok, imgs_u8, batch: int = 8, k_orders: int = 1, seed: int = 0):
    """Convenience: (K,256,256,3) uint8 -> per-image NLL. Lower == more member-like."""
    token_ids = images_to_tokens(tok, imgs_u8, batch)
    return rar_nll(rar, token_ids, batch, k_orders=k_orders, seed=seed)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _stats(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    pct = np.percentile(a, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "median": float(np.median(a)),
        "p1": float(pct[0]), "p5": float(pct[1]), "p10": float(pct[2]),
        "p25": float(pct[3]), "p50": float(pct[4]), "p75": float(pct[5]),
        "p90": float(pct[6]), "p95": float(pct[7]), "p99": float(pct[8]),
    }


def _auc_lower_is_positive(pos_nll: np.ndarray, neg_nll: np.ndarray) -> float:
    """AUC where the POSITIVE class has LOWER NLL (member-like).

    Exact Mann-Whitney: P(pos_nll < neg_nll) + 0.5 * P(tie). 300x300 pairs is
    cheap so we broadcast directly.
    """
    pos = np.asarray(pos_nll, dtype=np.float64)[:, None]
    neg = np.asarray(neg_nll, dtype=np.float64)[None, :]
    lower = np.mean(pos < neg)
    ties = np.mean(pos == neg)
    return float(lower + 0.5 * ties)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--k-orders", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.use_deterministic_algorithms(False)  # SDPA has no deterministic kernel; we seed instead
    _seed_all(args.seed)

    print(f"device: {DEVICE}")
    print(f"loading tokenizer: {TOKENIZER_WEIGHT.name}")
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    print(f"loading RAR-XL   : {RAR_WEIGHT.name}")
    rar = load_rar(RAR_WEIGHT, DEVICE)

    imgs = load_reference_images()  # (900,256,256,3) uint8, [M(0:300) N(300:600) G(600:900)]
    assert imgs.shape[0] == 900, imgs.shape

    print("tokenizing 900 reference images -> (900,256) VQ ids ...")
    token_ids = images_to_tokens(tok, imgs, args.batch)

    print(f"computing unconditional RAR NLL (k_orders={args.k_orders}) ...")
    nll = rar_nll(rar, token_ids, args.batch, k_orders=args.k_orders, seed=args.seed)

    m_nll, n_nll, g_nll = nll[0:300], nll[300:600], nll[600:900]

    # membership AUC: members (M) should have LOWER NLL than non-members (N).
    auc_m_vs_n = _auc_lower_is_positive(m_nll, n_nll)
    # where does G sit? treat G as the "positive" (member-like) side.
    auc_g_vs_n = _auc_lower_is_positive(g_nll, n_nll)  # >0.5 => G lower NLL than N
    auc_g_vs_m = _auc_lower_is_positive(g_nll, m_nll)  # >0.5 => G lower NLL than M
    # fraction of G below the member (M) / non-member (N) medians.
    frac_g_below_m_median = float(np.mean(g_nll < np.median(m_nll)))
    frac_g_below_n_median = float(np.mean(g_nll < np.median(n_nll)))

    report = {
        "signal": "unconditional_rar_nll",
        "description": "mean per-token negative log-likelihood of each image's own "
                       "MaskGIT-VQGAN token sequence under RAR-XL with the "
                       "none-condition (label-free). Lower NLL = more member-like.",
        "params": {
            "batch": args.batch,
            "k_orders": args.k_orders,
            "seed": args.seed,
            "random_ratio": (0.0 if args.k_orders <= 1 else 1.0),
            "device": str(DEVICE),
            "rar_weight": RAR_WEIGHT.name,
            "tokenizer_weight": TOKENIZER_WEIGHT.name,
        },
        "per_class_nll": {
            "M_member": _stats(m_nll),
            "N_nonmember": _stats(n_nll),
            "G_generated": _stats(g_nll),
        },
        "membership": {
            "auc_member_vs_nonmember_lower_nll_is_member": auc_m_vs_n,
        },
        "generated_positioning": {
            "hypothesis": "generated (G) images are natively member-like => LOW NLL",
            "mean_nll": {
                "M": float(m_nll.mean()),
                "N": float(n_nll.mean()),
                "G": float(g_nll.mean()),
            },
            "median_nll": {
                "M": float(np.median(m_nll)),
                "N": float(np.median(n_nll)),
                "G": float(np.median(g_nll)),
            },
            "auc_G_vs_N_lower_nll_is_G": auc_g_vs_n,
            "auc_G_vs_M_lower_nll_is_G": auc_g_vs_m,
            "frac_G_below_M_median": frac_g_below_m_median,
            "frac_G_below_N_median": frac_g_below_n_median,
            "G_reads_member_like": bool(g_nll.mean() <= m_nll.mean()),
        },
    }

    # console summary
    print("\n=== unconditional RAR NLL (lower = more member-like) ===")
    for name, arr in (("M(member)", m_nll), ("N(nonmember)", n_nll), ("G(generated)", g_nll)):
        s = _stats(arr)
        print(f"  {name:14s} mean={s['mean']:.4f}  median={s['median']:.4f}  "
              f"p10={s['p10']:.4f}  p90={s['p90']:.4f}")
    print(f"\n  AUC member-vs-nonmember (lower NLL=member): {auc_m_vs_n:.4f}")
    print(f"  AUC G-vs-N (lower NLL=G): {auc_g_vs_n:.4f}   "
          f"AUC G-vs-M (lower NLL=G): {auc_g_vs_m:.4f}")
    print(f"  mean NLL  M={m_nll.mean():.4f}  N={n_nll.mean():.4f}  G={g_nll.mean():.4f}")
    print(f"  frac G below M-median={frac_g_below_m_median:.3f}  "
          f"below N-median={frac_g_below_n_median:.3f}")
    print(f"  G reads member-like (mean G <= mean M): {report['generated_positioning']['G_reads_member_like']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
