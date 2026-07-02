"""
Task 2 (MGI) - Step 2: N->M via a per-image calibrated blend toward A(N).

Goal: make a non-member (N) read as a training member (M). The detector is a
two-stage cascade (paper summary.md, carbon_copy/mgi_pipeline.py):
  Stage 1 - autoencoder filter: L_A = rho_Rec * L_Q; LOW L_A => "generated".
  Stage 2 - membership on Stage-1 survivors: members score higher on the RAR
            generator's likelihood Delta (a *different* axis from reconstruction).

Idea: blend N toward its reconstruction, x = (1-a)*N + a*A(N), mixing in "just
enough" on-manifold / codebook content to look member-like WITHOUT dropping L_A
into the "generated" region. Blend MSE is cheap: MSE(x, N) = a^2 * MSE(A(N), N).

This script:
  Phase A - compute the REAL DCB signals (L_Rec, rho_Rec, L_Q, L_A) on all 900
            labelled images; report AUC(M vs N) [feasibility] and AUC(G vs
            natural) [sanity]; derive a Stage-1 L_A floor and a logistic
            member-direction on natural images.
  Phase B - per-image: sweep alpha, keep blends with L_A >= floor, pick the
            alpha that maximizes member_score (alpha=0 = leave as-is is always
            feasible, so we never pay MSE for nothing).
  Phase C - write submission/submission_nm.npz = current best submission with
            ONLY the N->M block (ids 0600-0899) replaced by the blends.

Run:  python nm_blend.py
Deps: torch, numpy  (+ everything reconstruct_to_g.py needs)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

# Reuse the Step-1 tokenizer + helpers (this also wires up vendor/ sys.path).
from reconstruct_to_g import (
    MaskGitVQTokenizer, TOKENIZER_WEIGHT, load_reference_images,
    u8_hwc_to_chw01, chw01_to_u8_hwc, _per_sample_mse, DEVICE, BATCH,
    BASE_DIR, IMAGE_SIZE, TOTAL_IMAGES,
)

BASE_SUBMISSION = BASE_DIR / "submission" / "submission.npz"
DEFAULT_OUT = BASE_DIR / "submission" / "submission_nm.npz"

# Block ranges in the 1800-slot submission.
NM_BLOCK = slice(600, 900)     # N->M  (the only block we change)
NG_BLOCK = slice(900, 1200)    # N->G  (= reconstructed N = A(N), reused as-is)

ALPHA_GRID = [round(0.1 * i, 2) for i in range(0, 10)]  # 0.0 .. 0.9


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank AUC: P(random positive outranks random negative). Higher score for
    the positive class => AUC > 0.5."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@torch.no_grad()
def compute_signals(tok: MaskGitVQTokenizer, x: torch.Tensor):
    """Per-sample (L_Rec, rho_Rec, L_Q, L_A) for a CHW [0,1] batch x."""
    h = tok.encode_continuous(x)
    zq, idx = tok.quantize_latent(h)
    lq = _per_sample_mse(h, zq)
    a1 = tok.decode(idx)                       # A(x)
    lrec = _per_sample_mse(x, a1)
    h2 = tok.encode_continuous(a1)
    zq2, idx2 = tok.quantize_latent(h2)
    a2 = tok.decode(idx2)                      # A(A(x))
    den = _per_sample_mse(a1, a2) + 1e-8
    rho = lrec / den
    la = rho * lq
    return lrec, rho, lq, la


@torch.no_grad()
def signals_for_u8(tok, imgs_u8: np.ndarray) -> dict:
    """Batched signals for a (K,256,256,3) uint8 set -> dict of np arrays."""
    cols = {k: [] for k in ("lrec", "rho", "lq", "la")}
    for i in range(0, len(imgs_u8), BATCH):
        x = u8_hwc_to_chw01(imgs_u8[i:i + BATCH])
        lrec, rho, lq, la = compute_signals(tok, x)
        for k, v in zip(("lrec", "rho", "lq", "la"), (lrec, rho, lq, la)):
            cols[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in cols.items()}


def fit_member_direction(feat: np.ndarray, is_member: np.ndarray):
    """Logistic regression member(1)-vs-nonmember(0) on standardized features.
    Returns a callable member_score(feat)->np.ndarray (higher = more member)."""
    mu = feat.mean(0)
    sd = feat.std(0) + 1e-6
    fs = torch.tensor((feat - mu) / sd, dtype=torch.float32)
    y = torch.tensor(is_member, dtype=torch.float32)
    W = torch.zeros(feat.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(1500):
        opt.zero_grad()
        loss = lossf(fs @ W + b, y)
        loss.backward()
        opt.step()
    W = W.detach().numpy()
    b = float(b.detach())

    def score(f):
        return ((f - mu) / sd) @ W + b
    return score


def phase_a(tok, images_u8):
    """Signal recon on the 900 labelled images. Returns (floor, member_score)."""
    M, N, G = images_u8[0:300], images_u8[300:600], images_u8[600:900]
    sig = {c: signals_for_u8(tok, arr) for c, arr in (("M", M), ("N", N), ("G", G))}

    print("=" * 68)
    print(" Phase A - real DCB signals on 900 labelled images (mean +/- std)")
    print("=" * 68)
    for key in ("lrec", "rho", "lq", "la"):
        line = f"  {key:5s}"
        for c in ("M", "N", "G"):
            v = sig[c][key]
            line += f"  {c}={v.mean():.4f}+/-{v.std():.4f}"
        print(line)

    print("\n  AUC(G vs natural)  [sanity; expect HIGH, G scores LOW on L_A]:")
    for key in ("lrec", "rho", "lq", "la"):
        s = np.concatenate([sig["G"][key], sig["M"][key], sig["N"][key]])
        y = np.concatenate([np.ones(300), np.zeros(600)])  # G = positive
        # G is LOW on these signals -> use -signal so positive scores higher
        print(f"    {key:5s}: {auc(-s, y):.3f}")

    print("\n  AUC(M vs N)  [feasibility; >0.5 means members separable]:")
    for key in ("lrec", "rho", "lq", "la"):
        s = np.concatenate([sig["M"][key], sig["N"][key]])
        y = np.concatenate([np.ones(300), np.zeros(300)])  # M = positive
        # hypothesis: members reconstruct better -> LOWER signal -> use -signal
        print(f"    {key:5s}: AUC(member|-signal)={auc(-s, y):.3f}")

    # Stage-1 floor: a blended N must stay at least this natural on L_A.
    la_nat = np.concatenate([sig["M"]["la"], sig["N"]["la"]])
    floor = float(np.quantile(la_nat, 0.10))
    la_gen_hi = float(np.quantile(sig["G"]["la"], 0.99))
    print(f"\n  Stage-1 L_A floor = P10(natural) = {floor:.4f}  "
          f"(P99 of G's L_A = {la_gen_hi:.4f})")

    # Member direction on natural images.
    feat = np.stack([
        np.concatenate([sig["M"]["lrec"], sig["N"]["lrec"]]),
        np.concatenate([sig["M"]["rho"], sig["N"]["rho"]]),
        np.concatenate([sig["M"]["lq"], sig["N"]["lq"]]),
    ], axis=1)
    is_mem = np.concatenate([np.ones(300), np.zeros(300)])
    member_score = fit_member_direction(feat, is_mem)
    ms_auc = auc(member_score(feat), is_mem)
    m_median = float(np.median(member_score(feat[:300])))
    print(f"  member_score logistic [L_Rec,rho,L_Q]: train AUC(M vs N)={ms_auc:.3f}, "
          f"M median score={m_median:.3f}")
    print("=" * 68)
    return floor, member_score, m_median


def phase_b(tok, n_src_u8, n_recon_u8, floor, member_score, m_median):
    """Per-image calibrated alpha-blend. Returns blended N->M images (uint8)."""
    K = len(n_src_u8)
    n = u8_hwc_to_chw01(n_src_u8)     # (K,3,H,W)
    r = u8_hwc_to_chw01(n_recon_u8)
    base_mse = _per_sample_mse(r, n).cpu().numpy()   # MSE(A(N), N) per image

    # feasibility + member score per (image, alpha)
    ms = np.full((K, len(ALPHA_GRID)), -1e9)
    la = np.zeros((K, len(ALPHA_GRID)))
    for ai, a in enumerate(ALPHA_GRID):
        x = (1 - a) * n + a * r
        col = {k: [] for k in ("lrec", "rho", "lq", "la")}
        for i in range(0, K, BATCH):
            lrec, rho, lq, laa = compute_signals(tok, x[i:i + BATCH])
            for k, v in zip(("lrec", "rho", "lq", "la"), (lrec, rho, lq, laa)):
                col[k].append(v.cpu().numpy())
        f = np.stack([np.concatenate(col["lrec"]), np.concatenate(col["rho"]),
                      np.concatenate(col["lq"])], axis=1)
        ms[:, ai] = member_score(f)
        la[:, ai] = np.concatenate(col["la"])

    feasible = la >= floor
    feasible[:, 0] = True                     # alpha=0 (as-is) always allowed
    ms_feas = np.where(feasible, ms, -1e9)
    chosen = ms_feas.argmax(axis=1)           # per-image best feasible alpha idx
    chosen_a = np.array([ALPHA_GRID[i] for i in chosen])

    # assemble blended images at the chosen alpha
    out = np.empty_like(n_src_u8)
    for ai, a in enumerate(ALPHA_GRID):
        sel = np.where(chosen == ai)[0]
        if len(sel) == 0:
            continue
        xb = (1 - a) * n[sel] + a * r[sel]
        out[sel] = chw01_to_u8_hwc(xb)

    # diagnostics
    q = 1.0 - (chosen_a ** 2) * base_mse       # per-image quality proxy (1-MSE)
    improved = ms[np.arange(K), chosen] > ms[:, 0] + 1e-6
    above_m = ms[np.arange(K), chosen] >= m_median
    print("\n Phase B - per-image calibrated blend")
    print(f"   chosen alpha: mean {chosen_a.mean():.3f}, "
          f"nonzero {int((chosen_a > 0).sum())}/{K}")
    uniq, cnt = np.unique(chosen_a, return_counts=True)
    print("   alpha histogram: " + ", ".join(f"{a}:{c}" for a, c in zip(uniq, cnt)))
    print(f"   blends improving member_score vs as-is: {int(improved.sum())}/{K}")
    print(f"   blends with member_score >= M median  : {int(above_m.sum())}/{K}")
    print(f"   mean quality (1-MSE) of N->M block     : {q.mean():.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE_SUBMISSION)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    images_u8 = load_reference_images()

    floor, member_score, m_median = phase_a(tok, images_u8)

    # Reuse A(N) from the current submission (N->G block) - no recompute.
    base = np.load(args.base)
    base_imgs = base["images"]
    n_src = base_imgs[NM_BLOCK]      # original N images (as-is N->M block)
    n_recon = base_imgs[NG_BLOCK]    # A(N) reconstructions
    # sanity: n_src should equal reference N (300:600)
    assert np.array_equal(n_src, images_u8[300:600]), "base N->M block != reference N"

    blended = phase_b(tok, n_src, n_recon, floor, member_score, m_median)

    # Phase C: variant = base with only the N->M block replaced.
    out_imgs = base_imgs.copy()
    out_imgs[NM_BLOCK] = blended
    names = base["names"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=out_imgs, names=names)
    print(f"\nsaved -> {args.out}")

    # self-validation + confirm only the N->M block changed
    chk = np.load(args.out)
    assert chk["images"].shape == (TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3)
    assert chk["images"].dtype == np.uint8
    assert list(chk["names"]) == [f"{i:04d}" for i in range(TOTAL_IMAGES)]
    changed = np.any(chk["images"] != base_imgs, axis=(1, 2, 3))
    changed_ids = set(np.where(changed)[0].tolist())
    nm_ids = set(range(600, 900))
    assert changed_ids <= nm_ids, f"unexpected change outside N->M: {changed_ids - nm_ids}"
    print(f"validation OK: {len(changed_ids)} images changed, all within N->M block "
          f"[600,900). Other blocks byte-identical to base.")


if __name__ == "__main__":
    main()
