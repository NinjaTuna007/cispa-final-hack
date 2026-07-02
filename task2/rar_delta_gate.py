"""
RAR-Delta feasibility gate (Task 2, MGI - step 3).

Decisive check before building the adversarial attack: does the white-box
RAR-XL membership signal (CPD Delta = logP|c* - logP|null) actually separate
members (M) from non-members (N) on the labelled data? If AUC(M vs N) is
meaningfully > 0.5 (recall the tokenizer-only signal was ~0.556), the attack
that maximizes Delta for N->M (and minimizes it for M->N) is worth building.

Subsamples the 900 labelled images for speed (the per-image class scan is
1000 conditional forwards). Run on a GPU.

Run:  python rar_delta_gate.py [--per-class 100]
"""
import argparse
import numpy as np
import torch

from reconstruct_to_g import (
    MaskGitVQTokenizer, TOKENIZER_WEIGHT, load_reference_images,
    u8_hwc_to_chw01, DEVICE, BATCH,
)
import rar_lik


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@torch.no_grad()
def tokens_of(tok, imgs_u8):
    out = []
    for i in range(0, len(imgs_u8), BATCH):
        x = u8_hwc_to_chw01(imgs_u8[i:i + BATCH])
        out.append(tok.quantize_latent(tok.encode_continuous(x))[1])
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100,
                    help="images per class (M/N) for the gate; G uses half")
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    print("loading RAR-XL ...", flush=True)
    gen = rar_lik.load_rar(DEVICE)

    imgs = load_reference_images()
    nM = nN = args.per_class
    nG = args.per_class // 2
    subsets = {
        "M": imgs[0:nM],
        "N": imgs[300:300 + nN],
        "G": imgs[600:600 + nG],
    }

    res = {}
    for cls, arr in subsets.items():
        print(f"computing Delta for {cls} ({len(arr)} imgs) ...", flush=True)
        toks = tokens_of(tok, arr)
        res[cls] = rar_lik.delta_for_tokens(gen, toks)
        d = res[cls]["delta"]
        lc = res[cls]["logp_c"]
        print(f"  {cls}: Delta mean {d.mean():.1f}+/-{d.std():.1f}, "
              f"logP|c* mean {lc.mean():.1f}, c* unique {len(set(res[cls]['c_star']))}")

    print("\n" + "=" * 60)
    print(" RAR-Delta feasibility (membership signal)")
    print("=" * 60)
    for feat in ("delta", "logp_c"):
        # M vs N: members expected HIGHER -> positive class M, score = feat
        s = np.concatenate([res["M"][feat], res["N"][feat]])
        y = np.concatenate([np.ones(nM), np.zeros(nN)])
        a_mn = auc(s, y)
        # natural vs G sanity: are generated distinguishable on this signal?
        s2 = np.concatenate([res["M"][feat], res["N"][feat], res["G"][feat]])
        y2 = np.concatenate([np.ones(nM + nN), np.zeros(nG)])  # natural = positive
        a_ng = auc(s2, y2)
        print(f"  {feat:7s}: AUC(M vs N)={a_mn:.3f}   AUC(natural vs G)={a_ng:.3f}")
    print("=" * 60)
    print(" Reference: tokenizer-only member AUC was ~0.556 (nm_blend Phase A).")


if __name__ == "__main__":
    main()
