"""
Task 2 (MGI) - step 4: G->M / G->N attack (defeat Stage 1).

G images sit on the decoder manifold + codebook grid -> LOW L_Rec, LOW L_Q ->
low L_A, so Stage 1 flags them "generated". To make G look natural we MAXIMIZE
L_Q and L_Rec (push off the manifold / off the codebook) to raise L_A above the
natural threshold, keeping MSE small.

Stage-2 consequence (from the gate: G Δ≈104 >> M≈31 >> N≈-2.6):
  - G->M: escape Stage 1 only; Δ stays high -> reads as M.
  - G->N: escape Stage 1 AND lower Δ below the ~14 M/N threshold.

Differentiability: L_Q = ||E(x) - Q(E(x))||^2 is directly differentiable in the
encoder output. L_Rec = MSE(x, A(x)) needs the decoder on quantized latents, so
we STE the quantizer (hard forward, soft-codebook backward). Δ reuses the STE
path from delta_attack. All gradients reach pixels.

Modes: verify (few G imgs, report L_A + Δ), shard (one range+direction), combine.
Run:  python g_attack.py --mode verify
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reconstruct_to_g import (
    MaskGitVQTokenizer, TOKENIZER_WEIGHT, load_reference_images,
    u8_hwc_to_chw01, chw01_to_u8_hwc, DEVICE,
)
import rar_lik
from delta_attack import delta_from_x
from nm_blend import compute_signals   # no_grad real (L_Rec, rho, L_Q, L_A)


def diff_signals(tok, x, tau=1.0):
    """Differentiable (L_Q, L_Rec) and hard token indices for CHW [0,1] x."""
    h = tok.encoder(x)                                  # (B,C,16,16), grad
    B, C, Hh, Ww = h.shape
    z = h.permute(0, 2, 3, 1).reshape(-1, C)            # (B*256, C)
    emb = tok.quantize.embedding.weight                 # (1024, C)
    dist = (z.pow(2).sum(1, keepdim=True)
            + emb.pow(2).sum(1)[None, :] - 2.0 * z @ emb.t())
    mind, idx = dist.min(dim=1)
    z_q = emb[idx]                                      # (B*256, C) hard nearest
    L_Q = (z - z_q).pow(2).view(B, Hh * Ww, C).mean(dim=(1, 2))
    # STE decode for L_Rec
    p = F.softmax(-dist / tau, dim=1)
    z_q_soft = p @ emb
    z_q_ste = z_q + (z_q_soft - z_q_soft.detach())
    z_img = z_q_ste.view(B, Hh, Ww, C).permute(0, 3, 1, 2).contiguous()
    a = torch.clamp(tok.decoder(z_img), 0.0, 1.0)       # A(x), grad via STE
    L_Rec = (x - a).pow(2).mean(dim=(1, 2, 3))
    return L_Q, L_Rec, idx.view(B, Hh * Ww)


@torch.no_grad()
def monitor(tok, gen, x, c_star):
    """Real L_A and Δ (no grad) for the 'reached' test."""
    lrec, rho, lq, la = compute_signals(tok, x)
    d, _ = delta_from_x(gen, tok, x, c_star, tau=1.0)
    return la, d


def attack_g(gen, tok, x0, c_star, mode, *, steps=180, lr=0.02, eps=0.12,
             w_rec=1.0, lam_mse=0.3, w_delta=0.1, la_target=5.0,
             delta_lo=22.0, delta_hi=5.0, thresh=14.0, tau=1.0):
    """Raise L_A (escape Stage 1) AND control Δ via a hinge:
      gm: hold Δ up   -> penalty relu(delta_lo - Δ)  (raising L_A drags Δ down)
      gn: push Δ down -> penalty relu(Δ - delta_hi)  (cooperates with the escape)
    Keeps smallest-MSE image that 'reaches' (L_A>=la_target AND Δ on the correct
    side of the ~14 M/N threshold)."""
    use_rar = (w_delta > 0)              # both directions need the CPD term now
    if use_rar:
        gen.use_checkpoint = True
    la0, d0 = monitor(tok, gen, x0, c_star)

    d = torch.zeros_like(x0, requires_grad=True)
    opt = torch.optim.Adam([d], lr=lr)
    B = x0.shape[0]
    best_x = x0.clone()
    best_mse = torch.full((B,), 1e9, device=x0.device)
    reached = torch.zeros(B, dtype=torch.bool, device=x0.device)

    for _ in range(steps):
        opt.zero_grad()
        x = torch.clamp(x0 + d, 0.0, 1.0)
        L_Q, L_Rec, _ = diff_signals(tok, x, tau)
        mse = ((x - x0) ** 2).mean(dim=(1, 2, 3))
        loss = -(L_Q + w_rec * L_Rec) + lam_mse * mse
        if use_rar:
            delta, _ = delta_from_x(gen, tok, x, c_star, tau)
            if mode == "gm":
                loss = loss + w_delta * F.relu(delta_lo - delta)   # hold Δ up
            else:
                loss = loss + w_delta * F.relu(delta - delta_hi)   # push Δ down
        loss.mean().backward()
        opt.step()
        with torch.no_grad():
            d.clamp_(-eps, eps)
            x = torch.clamp(x0 + d, 0.0, 1.0)
            la = compute_signals(tok, x)[3]           # real L_A
            cur_mse = ((x - x0) ** 2).mean(dim=(1, 2, 3))
            hit = la >= la_target
            if use_rar:
                dd, _ = delta_from_x(gen, tok, x, c_star, tau)
                hit = hit & ((dd >= thresh) if mode == "gm" else (dd <= thresh))
            improve = (hit & ~reached) | (hit & reached & (cur_mse < best_mse))
            reached = reached | hit
            best_x[improve] = x[improve]
            best_mse[improve] = cur_mse[improve]

    la1, d1 = monitor(tok, gen, best_x, c_star)
    stats = {"la0": la0.cpu().numpy(), "la1": la1.cpu().numpy(),
             "d0": d0.cpu().numpy(), "d1": d1.cpu().numpy(),
             "mse": best_mse.clamp(max=1).cpu().numpy(), "reached": reached.cpu().numpy()}
    return best_x, stats


def _verify(n=6, steps=150):
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    imgs = load_reference_images()
    G = u8_hwc_to_chw01(imgs[600:600 + n])
    with torch.no_grad():
        tokens = tok.quantize_latent(tok.encode_continuous(G))[1]
        c = torch.tensor([rar_lik.estimate_class(gen, tokens[i:i + 1])[0]
                          for i in range(n)], device=DEVICE)
    print("pure Stage-1 escape (maximize L_Q+L_Rec), steps", steps)
    _, st = attack_g(gen, tok, G, c, "gm", steps=steps, lr=0.02, eps=0.12,
                     w_rec=1.0, lam_mse=0.3, la_target=5.0)
    print("  L_A : ", np.round(st["la0"], 2), "->", np.round(st["la1"], 2),
          "(natural median ~4.9, G mean ~2.4)")
    print("  Δ   : ", np.round(st["d0"], 1), "->", np.round(st["d1"], 1),
          "(M~31, N~-2.6; if stays high -> G->M works)")
    print("  mse(uint8^2):", np.round(st["mse"] * 255 * 255, 1))
    print("  reached(L_A>=5):", st["reached"].tolist())


# ---------------------------------------------------------------- shard/combine
def _shard(args):
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    imgs = load_reference_images()
    G = imgs[600:900]
    sl = slice(args.start, args.end)
    x0 = u8_hwc_to_chw01(G[sl])
    # estimate c* for this slice inline (keeps shards self-contained + parallel)
    with torch.no_grad():
        toks = tok.quantize_latent(tok.encode_continuous(x0))[1]
        c = torch.tensor([rar_lik.estimate_class(gen, toks[i:i + 1])[0]
                          for i in range(len(toks))], device=DEVICE)
    # chunk within the shard to bound GPU memory (decoder/RAR at full 50 OOMs)
    K = len(c)
    outs, agg = [], {k: [] for k in ("la0", "la1", "d0", "d1", "mse", "reached")}
    for i in range(0, K, args.chunk):
        adv, st = attack_g(gen, tok, x0[i:i + args.chunk], c[i:i + args.chunk],
                           args.which, steps=args.steps, lr=args.lr, eps=args.eps,
                           w_rec=args.w_rec, lam_mse=args.lam_mse, w_delta=args.w_delta,
                           la_target=args.la_target, delta_lo=args.delta_lo,
                           delta_hi=args.delta_hi, thresh=args.thresh)
        outs.append(chw01_to_u8_hwc(adv))
        for k in agg:
            agg[k].append(st[k])
    adv_u8 = np.concatenate(outs)
    st = {k: np.concatenate(v) for k, v in agg.items()}
    Path("submission/shards").mkdir(parents=True, exist_ok=True)
    outp = f"submission/shards/{args.which}_{args.start:03d}_{args.end:03d}.npy"
    np.save(outp, adv_u8)
    print(f"  {args.which}[{args.start}:{args.end}]: reached {int(st['reached'].sum())}/{K}, "
          f"L_A {st['la0'].mean():.2f}->{st['la1'].mean():.2f}, Δ {st['d0'].mean():.1f}->{st['d1'].mean():.1f}, "
          f"q {(1 - st['mse']).mean():.4f}")
    print(f"shard saved -> {outp}")


def _estimate_g_classes():
    """Cache c* for the 300 G images."""
    if Path("submission/cstar_G.npy").exists():
        print("cstar_G.npy exists")
        return
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    imgs = load_reference_images()[600:900]
    with torch.no_grad():
        toks = []
        for i in range(0, 300, 32):
            x = u8_hwc_to_chw01(imgs[i:i + 32])
            toks.append(tok.quantize_latent(tok.encode_continuous(x))[1])
        toks = torch.cat(toks)
        c = np.zeros(300, dtype=np.int64)
        for i in range(300):
            c[i] = rar_lik.estimate_class(gen, toks[i:i + 1])[0]
            if (i + 1) % 50 == 0:
                print(f"  G class-scan {i + 1}/300", flush=True)
    Path("submission").mkdir(exist_ok=True)
    np.save("submission/cstar_G.npy", c)
    print("saved submission/cstar_G.npy")


def _combine(args):
    base = np.load(args.base)
    out = base["images"].copy()
    for which, block_start in (("gm", 1200), ("gn", 1500)):
        files = sorted(glob.glob(f"submission/shards/{which}_*.npy"),
                       key=lambda p: int(Path(p).stem.split("_")[1]))
        if not files:
            print(f"  {which}: no shards, leaving base block unchanged")
            continue
        arr = np.concatenate([np.load(f) for f in files])
        assert len(arr) == 300, f"{which}: got {len(arr)}"
        out[block_start:block_start + 300] = arr
        print(f"  {which} <- {len(files)} shards")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=out, names=base["names"])
    print(f"saved -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "estimate", "shard", "combine"], default="verify")
    ap.add_argument("--which", choices=["gm", "gn"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=300)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=0.12)
    ap.add_argument("--w-rec", type=float, default=1.0)
    ap.add_argument("--lam-mse", type=float, default=0.3)
    ap.add_argument("--w-delta", type=float, default=0.1)
    ap.add_argument("--la-target", type=float, default=5.0)
    ap.add_argument("--delta-lo", type=float, default=22.0)   # gm: hold Δ above
    ap.add_argument("--delta-hi", type=float, default=5.0)    # gn: push Δ below
    ap.add_argument("--thresh", type=float, default=14.0)     # reached test
    ap.add_argument("--base", default="submission/submission_delta.npz")
    ap.add_argument("--out", default="submission/submission_g.npz")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    print(f"device: {DEVICE}")
    if args.mode == "verify":
        _verify(args.n, args.steps)
    elif args.mode == "estimate":
        _estimate_g_classes()
    elif args.mode == "shard":
        _shard(args)
    elif args.mode == "combine":
        _combine(args)


if __name__ == "__main__":
    main()
