"""Offline calibration for the G-escape attack: compute the DCB Stage-1
attribution signals (L_Rec, rho_Rec, L_Q, L_A) on the 300 M, 300 N, and 300 G
reference images through the REAL tokenizer, and derive the overshoot target the
attack pushes L_A past.

Also the first, free test of the cascade-inversion hypothesis: report where the
G images' L_A sits relative to the natural (M/N) band. (The membership routing
question -- does an escaped G default to M or N -- needs RAR-CPD and the live
leaderboard probe; this script only characterises the Stage-1 axis.)

Writes submission/overshoot_targets.json for attack_g_escape.py.

Optionally --check an escaped .npy to report post-attack L_A vs the target.
CLUSTER-ONLY.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import mgi_signals as S
from reconstruct_to_g import load_reference_images

BASE_DIR = Path(__file__).resolve().parent
SRC = {"M": slice(0, 300), "N": slice(300, 600), "G": slice(600, 900)}
PCTS = (1, 5, 10, 25, 50, 75, 90, 99)
DEFAULT_OUT = BASE_DIR / "submission" / "overshoot_targets.json"


def _describe(name, arr):
    qs = np.percentile(arr, PCTS)
    body = "  ".join(f"p{p}={q:.4f}" for p, q in zip(PCTS, qs))
    print(f"  {name:8s} mean={arr.mean():.4f}  {body}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--check", type=Path, default=None,
                    help="an escaped .npy (300,256,256,3) to score vs the target")
    args = ap.parse_args()

    tok = S.load_tokenizer()
    imgs = load_reference_images()
    sig, _ = S.signals_u8(tok, imgs, batch=args.batch)     # all 900

    print("DCB Stage-1 signals by class (HIGH L_A = natural, LOW = generated):")
    for cls, sl in SRC.items():
        print(f" [{cls}]")
        for k in ("L_Rec", "rho_Rec", "L_Q", "L_A"):
            _describe(k, sig[k][sl])

    la = sig["L_A"]
    natural = np.concatenate([la[SRC["M"]], la[SRC["N"]]])
    g = la[SRC["G"]]

    # detector's likely flag threshold ~ low percentile of natural (see
    # carbon_copy/mgi_pipeline.py: thr = quantile(natural, 0.05)); overshoot
    # well past it into the solid natural band since the real threshold is hidden.
    thr_lowfpr = float(np.percentile(natural, 5))
    la_target = float(np.percentile(natural, 90))
    g_already_natural = float((g >= thr_lowfpr).mean())

    print("\nStage-1 separation / targets:")
    print(f"  natural L_A: p5={thr_lowfpr:.4f}  p90={la_target:.4f}")
    print(f"  generated L_A: median={np.median(g):.4f}  max={g.max():.4f}")
    print(f"  fraction of G already >= natural p5 (would evade unperturbed): "
          f"{g_already_natural:.3f}")

    targets = {
        "la_lowfpr_thresh_natural_p5": thr_lowfpr,
        "la_target_overshoot": la_target,
        "lq_natural_p90": float(np.percentile(
            np.concatenate([sig["L_Q"][SRC["M"]], sig["L_Q"][SRC["N"]]]), 90)),
        "note": "raise escaped-G L_A past la_target_overshoot; p5 is the likely flag line",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(targets, indent=2))
    print(f"\nwrote {args.out}: {json.dumps(targets)}")

    if args.check is not None:
        adv = np.load(args.check)
        post, _ = S.signals_u8(tok, adv, batch=args.batch)
        cleared = (post["L_A"] >= la_target).mean()
        print(f"\n[check {args.check.name}] post L_A median={np.median(post['L_A']):.4f}  "
              f"cleared p90 target: {cleared:.3f}")


if __name__ == "__main__":
    main()
