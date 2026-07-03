"""Off-manifold PGD: flip model-generated (G) images off the DCB detector's
'generated' verdict by RAISING the Stage-1 attribution score L_A = rho_Rec * L_Q
into the natural (M/N) range, with a tiny, MSE-cheap perturbation on the REAL
MaskGIT-VQGAN tokenizer.

Why this is the strong lever: submission 1 (reconstruct_to_g.py) proved the
hidden detector's 'generated' axis IS this exact tokenizer manifold, scored on
submitted pixels (its M/N -> G reconstruction trick hit ~theoretical max). So
raising L_A on the real tokenizer is effectively white-box on the detector's
Stage-1 feature extractor -- the lowest-transfer-risk axis available.

Two modes (see ATTACK_G.md):
  --mode free    (G->N target block 1500-1799): token indices free to flip;
                 maximise log L_Q + log L_Rec hard. Bigger, cheaper signal gain.
                 (The membership half -- driving CPD toward non-member -- is a
                 separate RAR-based step, deliberately NOT in this script; the
                 leaderboard probe decides whether G->N actually needs it.)
  --mode frozen  (G->M target block 1200-1499): raise L_Q *within* each Voronoi
                 cell with token IDs FROZEN to the original, so the RAR token
                 sequence -- and thus the membership signal -- is provably
                 unchanged (stays member-like). Verified on uint8 + per-image
                 fallback: any image whose codes moved, or that fails to clear
                 the target, reverts to the untouched original (score 0, never
                 negative).

Output: (300,256,256,3) uint8 .npy of escaped G images + a JSON report.
Deterministic. CLUSTER-ONLY (needs torch + weights + vendor/).

Run:  python attack_g_escape.py --mode frozen --out submission/escaped_gm.npy
      python attack_g_escape.py --mode free   --out submission/escaped_gn.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import mgi_signals as S
from reconstruct_to_g import (
    load_reference_images,
    u8_hwc_to_chw01,
    chw01_to_u8_hwc,
    DEVICE,
)

BASE_DIR = Path(__file__).resolve().parent
G_SLICE = slice(600, 900)           # the 300 model-generated reference images
DEFAULT_TARGETS = BASE_DIR / "submission" / "overshoot_targets.json"


def _obj(sig, w_q: float, w_rec: float) -> torch.Tensor:
    """Scalar to MAXIMISE: log-domain so both terms move on a comparable scale
    and neither saturates. Per-sample then meaned over the batch."""
    per = w_q * torch.log(sig["L_Q"] + S.EPS) + w_rec * torch.log(sig["L_Rec"] + S.EPS)
    return per.mean()


def attack_batch(tok, x0: torch.Tensor, mode: str, eps: float, steps: int,
                 lr: float, w_q: float, w_rec: float):
    """PGD on an L-inf delta to maximise the off-manifold objective.
    Returns the final float images (clamped to [0,1]); frozen codes if any."""
    frozen = None
    if mode == "frozen":
        with torch.no_grad():
            frozen, _ = S.hard_codes(tok, tok.encoder(x0))   # e_orig, held fixed

    delta = torch.zeros_like(x0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        x_adv = torch.clamp(x0 + delta, 0.0, 1.0)
        sig, _ = S.signals(tok, x_adv, frozen_codes=frozen, need_rho=False)
        (-_obj(sig, w_q, w_rec)).backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
    with torch.no_grad():
        x_adv = torch.clamp(x0 + delta, 0.0, 1.0)
    return x_adv, frozen


def run(mode: str, target_la: float, eps: float, steps: int, lr: float,
        w_q: float, w_rec: float, batch: int, limit: int):
    tok = S.load_tokenizer()
    g_u8 = load_reference_images()[G_SLICE]                  # (300,256,256,3)
    if limit:
        g_u8 = g_u8[:limit]
    n = len(g_u8)

    # authoritative pre-attack signals + original codes (detector's-eye view)
    pre, idx_orig = S.signals_u8(tok, g_u8, batch=batch)

    adv_u8 = g_u8.copy()
    for i in range(0, n, batch):
        x0 = u8_hwc_to_chw01(g_u8[i:i + batch])
        x_adv, _ = attack_batch(tok, x0, mode, eps, steps, lr, w_q, w_rec)
        adv_u8[i:i + batch] = chw01_to_u8_hwc(x_adv)         # round-trip to uint8

    # verify on the SUBMITTED uint8 bytes, codes re-assigned (true detector view)
    post, idx_post = S.signals_u8(tok, adv_u8, batch=batch)

    cleared = post["L_A"] >= target_la
    tokens_ok = np.array([bool(np.array_equal(idx_post[j], idx_orig[j]))
                          for j in range(n)])
    if mode == "frozen":
        success = cleared & tokens_ok                        # member-preserving
    else:
        success = cleared

    # per-image fallback: failures revert to the untouched original G image
    out_u8 = g_u8.copy()
    out_u8[success] = adv_u8[success]

    # per-pixel MSE of the SHIPPED images (0 where we fell back)
    mse01 = ((out_u8.astype(np.float64) / 255.0
              - g_u8.astype(np.float64) / 255.0) ** 2).mean(axis=(1, 2, 3))

    report = {
        "mode": mode, "n": n, "target_la": target_la,
        "eps_over_255": round(eps * 255, 3), "steps": steps,
        "success_rate": float(success.mean()),
        "cleared_la_rate": float(cleared.mean()),
        "tokens_preserved_rate": float(tokens_ok.mean()),
        "L_A_pre_median": float(np.median(pre["L_A"])),
        "L_A_post_median": float(np.median(post["L_A"])),
        "L_Q_pre_median": float(np.median(pre["L_Q"])),
        "L_Q_post_median": float(np.median(post["L_Q"])),
        "mean_quality_1_minus_mse_shipped": float(1.0 - mse01.mean()),
        "mean_quality_on_successes": float(1.0 - mse01[success].mean()) if success.any() else 1.0,
    }
    return out_u8, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["free", "frozen"], required=True,
                    help="free=G->N (tokens flip), frozen=G->M (tokens preserved)")
    ap.add_argument("--out", type=Path, required=True, help="output .npy path")
    ap.add_argument("--targets", type=Path, default=DEFAULT_TARGETS,
                    help="overshoot_targets.json from offline_stats.py")
    ap.add_argument("--target-la", type=float, default=None,
                    help="override L_A clear threshold (else read from --targets)")
    ap.add_argument("--eps", type=float, default=None,
                    help="L-inf budget in [0,1]; default 8/255 free, 4/255 frozen")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--w-q", type=float, default=1.0)
    ap.add_argument("--w-rec", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="attack only first N (smoke test)")
    args = ap.parse_args()

    if args.eps is None:
        args.eps = (8.0 if args.mode == "free" else 4.0) / 255.0

    if args.target_la is not None:
        target_la = args.target_la
    elif args.targets.exists():
        target_la = json.loads(args.targets.read_text())["la_target_overshoot"]
    else:
        raise SystemExit(
            f"no --target-la and {args.targets} missing; run offline_stats.py first")

    print(f"device={DEVICE} mode={args.mode} eps={args.eps*255:.2f}/255 "
          f"target_la={target_la:.4f}")
    out_u8, report = run(args.mode, target_la, args.eps, args.steps, args.lr,
                         args.w_q, args.w_rec, args.batch, args.limit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out_u8)
    (args.out.with_suffix(".report.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"saved -> {args.out}  ({out_u8.shape} {out_u8.dtype})")


if __name__ == "__main__":
    main()
