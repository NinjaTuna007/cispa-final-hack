"""
Task 2 (MGI) - step 3: STE-differentiable RAR-Δ attack for N->M and M->N.

The membership axis is the generator CPD Δ = logP(E(x)|c*) - logP(E(x)|null),
which separates M from N at AUC 0.984 (rar_delta_gate.py). We perturb pixels to
push Δ across the M/N threshold (raise for N->M, lower for M->N) while keeping the
change small so L_Rec/L_Q stay natural (image still passes Stage-1 as non-generated).

Differentiability. E(x) is a hard argmin over the VQ codebook -> non-differentiable.
We use a straight-through estimator: forward uses the HARD tokens (so the Δ we read
is the *real* Δ), backward flows gradient through a softmax-over-codebook relaxation.
Gradients reach pixels via: x -> encoder CNN -> soft codebook assignment -> RAR
token embeddings -> RAR transformer -> Δ.

verify mode (default) checks the STE forward Δ exactly matches rar_lik's forward on
the hard tokens, then runs a short attack on a few images and prints the Δ trajectory.

Run:  python delta_attack.py --mode verify
Deps: torch, numpy (+ reconstruct_to_g, rar_lik)
"""
import argparse
import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from reconstruct_to_g import (
    MaskGitVQTokenizer, TOKENIZER_WEIGHT, load_reference_images,
    u8_hwc_to_chw01, chw01_to_u8_hwc, DEVICE,
)
import rar_lik


def _amp():
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if DEVICE == "cuda" else contextlib.nullcontext())


# --------------------------------------------------------- differentiable VQ
def soft_quant(tok: MaskGitVQTokenizer, h: torch.Tensor, tau: float):
    """h = encoder(x), (B,256,16,16). Returns (p, hard_idx):
    p (B,256,1024) softmax-over-codebook (differentiable in h), hard_idx (B,256)
    the argmin codebook indices (same order RAR consumes)."""
    B, C, H, W = h.shape
    z = h.permute(0, 2, 3, 1).reshape(-1, C)              # (B*256, 256)
    emb = tok.quantize.embedding.weight                    # (1024, 256)
    # squared distances z<->codebook
    dist = (z.pow(2).sum(1, keepdim=True)
            + emb.pow(2).sum(1)[None, :]
            - 2.0 * z @ emb.t())                           # (B*256, 1024)
    p = F.softmax(-dist / tau, dim=1)
    hard_idx = dist.argmin(dim=1)                          # (B*256,)
    return p.view(B, H * W, -1), hard_idx.view(B, H * W)


def ste_image_embeds(gen, p: torch.Tensor, hard_idx: torch.Tensor):
    """RAR image-token embeddings with straight-through: forward = hard-token
    embedding, backward = gradient through the soft assignment p."""
    W_img = gen.embeddings.weight[:gen.target_codebook_size]   # (1024, embed)
    e_soft = p @ W_img                                          # (B,256,embed)
    e_hard = W_img[hard_idx]                                    # (B,256,embed)
    return e_hard + (e_soft - e_soft.detach())


# ------------------------------------- RAR forward from precomputed embeddings
def forward_from_image_embeds(gen, image_embeds, cond_ids, orders):
    """Verbatim copy of RAR.forward_fn (is_sampling=True path, kv-cache off), but
    the image-token embeddings are supplied directly (so STE gradients flow).
    Returns logits (B, L, codebook)."""
    B = image_embeds.shape[0]
    cond_embed = gen.embeddings(cond_ids.view(B, 1))            # (B,1,embed)
    embeddings = torch.cat([cond_embed, image_embeds], dim=1)  # (B,1+256,embed)
    condition_token = embeddings[:, 0]

    pos_embed = gen.pos_embed.repeat(B, 1, 1)
    prefix = 2
    pos_embed_prefix = pos_embed[:, :prefix]
    pos_embed_postfix = gen.shuffle(pos_embed[:, prefix:prefix + gen.image_seq_len], orders)
    tapos = gen.target_aware_pos_embed.repeat(B, 1, 1)
    tapos_postfix = gen.shuffle(tapos[:, prefix:prefix + gen.image_seq_len], orders)

    x = embeddings
    cls_tokens = gen.cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    x = x + torch.cat([pos_embed_prefix, pos_embed_postfix], dim=1)[:, :x.shape[1]]
    tapos_full = torch.cat(
        [torch.zeros_like(x[:, :prefix - 1]), tapos_postfix, torch.zeros_like(x[:, -1:])], dim=1)
    x = x + tapos_full[:, :x.shape[1]]

    attn_mask = gen.attn_mask[:x.shape[1], :x.shape[1]]
    condition_token = condition_token.unsqueeze(1) + gen.timesteps_embeddings[:, :x.shape[1]]

    use_ckpt = getattr(gen, "use_checkpoint", False) and x.requires_grad
    for blk in gen.blocks:
        if use_ckpt:
            x = torch.utils.checkpoint.checkpoint(
                blk, x, attn_mask, condition_token, use_reentrant=False)
        else:
            x = blk(x, attn_mask=attn_mask, c=condition_token)
    x = x[:, prefix - 1:]
    condition_token = condition_token[:, prefix - 1:]
    x = gen.adaln_before_head(x, condition_token)
    x = gen.lm_head(x)
    return x


def _gather_logp(logits, hard_idx):
    """Sum log P(hard_idx) from logits, aligning L to the 256 image tokens."""
    n = hard_idx.shape[1]
    if logits.shape[1] != n:
        logits = logits[:, :n]
    lp = torch.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, hard_idx.long().unsqueeze(-1)).squeeze(-1).sum(1)


def delta_from_x(gen, tok, x, c_star, tau, orders=None):
    """Differentiable Δ(x) = logP|c* - logP|null via STE. Also returns hard_idx.
    x (B,3,256,256) in [0,1] (requires_grad for the attack)."""
    h = tok.encoder(x)
    p, hard_idx = soft_quant(tok, h, tau)
    e = ste_image_embeds(gen, p, hard_idx)
    if orders is None:
        orders = gen.get_raster_orders(hard_idx)
    cond = rar_lik.cond_ids_for_class(gen, c_star)
    null = rar_lik.null_ids(gen, x.shape[0], x.device)
    with _amp():
        logits_c = forward_from_image_embeds(gen, e, cond, orders)
        logits_n = forward_from_image_embeds(gen, e, null, orders)
    delta = _gather_logp(logits_c, hard_idx) - _gather_logp(logits_n, hard_idx)
    return delta, hard_idx


# ------------------------------------------------------------------- attack
def attack_batch(gen, tok, x0, c_star, direction, *, steps=80, lr=0.01,
                 eps=0.06, lam_mse=0.0, tau=1.0, target_margin=None):
    """Perturb x0 (B,3,256,256 in [0,1]) to raise (N->M) / lower (M->N) Δ.
    Returns (best_x_uint8_chw01_tensor, stats dict). Keeps the smallest-MSE image
    that reaches target_margin; else the one with the best Δ in the wanted dir."""
    sign = +1.0 if direction == "raise" else -1.0
    delta0, _ = delta_from_x(gen, tok, x0, c_star, tau)
    delta0 = delta0.detach()

    d = torch.zeros_like(x0, requires_grad=True)
    opt = torch.optim.Adam([d], lr=lr)
    B = x0.shape[0]
    best_x = x0.clone()
    best_delta = delta0.clone()
    best_mse = torch.zeros(B, device=x0.device)
    reached = torch.zeros(B, dtype=torch.bool, device=x0.device)

    for _ in range(steps):
        opt.zero_grad()
        x = torch.clamp(x0 + d, 0.0, 1.0)
        delta, _ = delta_from_x(gen, tok, x, c_star, tau)
        mse = ((x - x0) ** 2).mean(dim=(1, 2, 3))
        loss = (-sign * delta + lam_mse * mse).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            d.clamp_(-eps, eps)
            x = torch.clamp(x0 + d, 0.0, 1.0)
            cur_delta, _ = delta_from_x(gen, tok, x, c_star, tau)
            cur_mse = ((x - x0) ** 2).mean(dim=(1, 2, 3))
            if target_margin is None:
                improve = (sign * cur_delta) > (sign * best_delta)
            else:
                hit = (sign * cur_delta) >= (sign * target_margin)
                # prefer: newly-hit, or (already-hit & lower mse), or (not hit & better delta)
                improve = (hit & ~reached) | (hit & reached & (cur_mse < best_mse)) | \
                          (~hit & ~reached & ((sign * cur_delta) > (sign * best_delta)))
                reached = reached | hit
            best_x[improve] = x[improve]
            best_delta[improve] = cur_delta[improve]
            best_mse[improve] = cur_mse[improve]

    stats = {"delta0": delta0.cpu().numpy(), "delta1": best_delta.cpu().numpy(),
             "mse": best_mse.cpu().numpy(), "reached": reached.cpu().numpy()}
    return best_x, stats


# ------------------------------------------------------------------- verify
def _verify(n=6, steps=60):
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    imgs = load_reference_images()
    N = u8_hwc_to_chw01(imgs[300:300 + n])   # non-members
    M = u8_hwc_to_chw01(imgs[0:n])            # members

    # 1) correctness: STE-forward Δ (hard) == rar_lik forward Δ on the same tokens
    with torch.no_grad():
        tokens = tok.quantize_latent(tok.encode_continuous(N))[1]
        c_star = torch.tensor(
            [rar_lik.estimate_class(gen, tokens[i:i + 1])[0] for i in range(n)],
            device=DEVICE)
        d_ste, _ = delta_from_x(gen, tok, N, c_star, tau=1.0)
        lp_c = rar_lik.token_logprob(gen, tokens, rar_lik.cond_ids_for_class(gen, c_star))
        lp_n = rar_lik.token_logprob(gen, tokens, rar_lik.null_ids(gen, n, DEVICE))
        d_ref = lp_c - lp_n
    print("STE-forward vs rar_lik Δ (must match):")
    print("  STE:", np.round(d_ste.cpu().numpy(), 2))
    print("  ref:", np.round(d_ref.cpu().numpy(), 2))
    print("  max abs diff:", float((d_ste - d_ref).abs().max()))

    # 2) short attack: raise Δ for N (N->M)
    print("\nN->M attack (raise Δ), steps", steps)
    _, st = attack_batch(gen, tok, N, c_star, "raise", steps=steps, lr=0.01,
                         eps=0.06, lam_mse=0.0, tau=1.0, target_margin=20.0)
    print("  Δ before:", np.round(st["delta0"], 1))
    print("  Δ after :", np.round(st["delta1"], 1))
    print("  mse(uint8^2):", np.round(st["mse"] * 255 * 255, 1))
    print("  reached(Δ>=20):", st["reached"].tolist())

    # 3) short attack: lower Δ for M (M->N)
    with torch.no_grad():
        tokM = tok.quantize_latent(tok.encode_continuous(M))[1]
        cM = torch.tensor(
            [rar_lik.estimate_class(gen, tokM[i:i + 1])[0] for i in range(n)], device=DEVICE)
    print("\nM->N attack (lower Δ), steps", steps)
    _, stM = attack_batch(gen, tok, M, cM, "lower", steps=steps, lr=0.01,
                          eps=0.06, lam_mse=0.0, tau=1.0, target_margin=5.0)
    print("  Δ before:", np.round(stM["delta0"], 1))
    print("  Δ after :", np.round(stM["delta1"], 1))
    print("  mse(uint8^2):", np.round(stM["mse"] * 255 * 255, 1))
    print("  reached(Δ<=5):", stM["reached"].tolist())


def _estimate_classes(gen, tok, imgs_u8, tag, cache_path):
    """Per-image c* = argmax_c logP(tokens|c). Cached to disk (slow: 1000-class
    scan per image)."""
    from pathlib import Path
    if Path(cache_path).exists():
        c = np.load(cache_path)
        print(f"  loaded cached c* for {tag}: {cache_path}")
        return c
    with torch.no_grad():
        toks = []
        for i in range(0, len(imgs_u8), 32):
            x = u8_hwc_to_chw01(imgs_u8[i:i + 32])
            toks.append(tok.quantize_latent(tok.encode_continuous(x))[1])
        toks = torch.cat(toks)
        c = np.zeros(len(imgs_u8), dtype=np.int64)
        for i in range(len(imgs_u8)):
            c[i] = rar_lik.estimate_class(gen, toks[i:i + 1])[0]
            if (i + 1) % 50 == 0:
                print(f"  {tag} class-scan {i + 1}/{len(imgs_u8)}", flush=True)
    np.save(cache_path, c)
    return c


def _attack_set(gen, tok, imgs_u8, c_star, direction, target, *, steps, lr, eps,
                lam_mse, chunk, tag):
    """Attack a full set in chunks. Returns (attacked_uint8 (K,256,256,3), stats)."""
    K = len(imgs_u8)
    out = np.empty_like(imgs_u8)
    d0, d1, mse, reached = (np.zeros(K) for _ in range(4))
    for i in range(0, K, chunk):
        x0 = u8_hwc_to_chw01(imgs_u8[i:i + chunk])
        c = torch.tensor(c_star[i:i + chunk], device=DEVICE)
        bx, st = attack_batch(gen, tok, x0, c, direction, steps=steps, lr=lr,
                              eps=eps, lam_mse=lam_mse, tau=1.0, target_margin=target)
        out[i:i + chunk] = chw01_to_u8_hwc(bx)
        d0[i:i + chunk], d1[i:i + chunk] = st["delta0"], st["delta1"]
        mse[i:i + chunk], reached[i:i + chunk] = st["mse"], st["reached"]
        print(f"  {tag} {min(i + chunk, K)}/{K}: reached {int(reached[:i+chunk].sum())}, "
              f"mean Δ {d1[:i+chunk].mean():.1f}", flush=True)
    q = 1.0 - mse
    print(f"  [{tag}] reached {int(reached.sum())}/{K}, "
          f"Δ {d0.mean():.1f}->{d1.mean():.1f}, mean quality(1-MSE) {q.mean():.4f}")
    return out, {"reached": reached, "mse": mse, "d0": d0, "d1": d1}


def _build(args):
    from pathlib import Path
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    gen.use_checkpoint = True     # grad checkpointing: trade compute for memory
    imgs = load_reference_images()
    M, N = imgs[0:300], imgs[300:600]
    Path("submission").mkdir(parents=True, exist_ok=True)
    cM = _estimate_classes(gen, tok, M, "M", "submission/cstar_M.npy")
    cN = _estimate_classes(gen, tok, N, "N", "submission/cstar_N.npy")

    print("\n== M->N attack (lower Δ) ==", flush=True)
    m_adv, _ = _attack_set(gen, tok, M, cM, "lower", args.mn_target,
                           steps=args.mn_steps, lr=args.lr, eps=args.eps,
                           lam_mse=args.lam_mse, chunk=args.chunk, tag="M->N")
    print("\n== N->M attack (raise Δ) ==", flush=True)
    n_adv, _ = _attack_set(gen, tok, N, cN, "raise", args.nm_target,
                           steps=args.nm_steps, lr=args.lr, eps=args.eps,
                           lam_mse=args.lam_mse, chunk=args.chunk, tag="N->M")

    base = np.load(args.base)
    out = base["images"].copy()
    out[0:300] = m_adv        # M->N block
    out[600:900] = n_adv      # N->M block
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=out, names=base["names"])
    print(f"\nsaved -> {args.out}")
    chk = np.load(args.out)
    assert chk["images"].shape == (1800, 256, 256, 3) and chk["images"].dtype == np.uint8
    changed = np.any(chk["images"] != base["images"], axis=(1, 2, 3))
    ids = set(np.where(changed)[0].tolist())
    allowed = set(range(0, 300)) | set(range(600, 900))
    assert ids <= allowed, f"changed outside M->N / N->M: {ids - allowed}"
    print(f"validation OK: {len(ids)} images changed, all within M->N + N->M blocks.")


def _shard(args):
    """Attack one image-range of one direction and save the uint8 result. For
    SLURM-array parallelism: every image is independent, so shards are exact."""
    from pathlib import Path
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)
    gen = rar_lik.load_rar(DEVICE)
    gen.use_checkpoint = True
    imgs = load_reference_images()
    if args.which == "mn":                      # M->N: lower Δ on M images
        src, cstar = imgs[0:300], np.load("submission/cstar_M.npy")
        direction, target, steps = "lower", args.mn_target, args.mn_steps
    else:                                        # N->M: raise Δ on N images
        src, cstar = imgs[300:600], np.load("submission/cstar_N.npy")
        direction, target, steps = "raise", args.nm_target, args.nm_steps
    sl = slice(args.start, args.end)
    tag = f"{args.which}[{args.start}:{args.end}]"
    adv, _ = _attack_set(gen, tok, src[sl], cstar[sl], direction, target,
                         steps=steps, lr=args.lr, eps=args.eps,
                         lam_mse=args.lam_mse, chunk=args.chunk, tag=tag)
    Path("submission/shards").mkdir(parents=True, exist_ok=True)
    outp = f"submission/shards/{args.which}_{args.start:03d}_{args.end:03d}.npy"
    np.save(outp, adv)
    print(f"shard saved -> {outp}")


def _combine(args):
    """Assemble submission from shard files: replace M->N (0:300) and N->M
    (600:900) blocks of the base, leave everything else byte-identical."""
    import glob
    from pathlib import Path
    base = np.load(args.base)
    out = base["images"].copy()
    for which, block_start in (("mn", 0), ("nm", 600)):
        files = sorted(glob.glob(f"submission/shards/{which}_*.npy"),
                       key=lambda p: int(Path(p).stem.split("_")[1]))
        pieces = [np.load(f) for f in files]
        arr = np.concatenate(pieces) if pieces else np.empty((0,))
        assert len(arr) == 300, f"{which}: expected 300, got {len(arr)} from {files}"
        out[block_start:block_start + 300] = arr
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=out, names=base["names"])
    chk = np.load(args.out)
    assert chk["images"].shape == (1800, 256, 256, 3) and chk["images"].dtype == np.uint8
    changed = np.any(chk["images"] != base["images"], axis=(1, 2, 3))
    ids = set(np.where(changed)[0].tolist())
    allowed = set(range(0, 300)) | set(range(600, 900))
    assert ids <= allowed, f"changed outside M->N/N->M: {sorted(ids - allowed)[:5]}"
    print(f"saved -> {args.out}: {len(ids)} images changed, all within M->N + N->M blocks.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "build", "shard", "combine"], default="verify")
    ap.add_argument("--which", choices=["mn", "nm"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=300)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--steps", type=int, default=60)
    # build hyperparams
    ap.add_argument("--base", default="submission/submission.npz")
    ap.add_argument("--out", default="submission/submission_delta.npz")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=0.12)
    ap.add_argument("--lam-mse", type=float, default=0.5)
    ap.add_argument("--mn-steps", type=int, default=120)
    ap.add_argument("--nm-steps", type=int, default=250)
    ap.add_argument("--mn-target", type=float, default=6.0)   # M->N: Δ <= 6
    ap.add_argument("--nm-target", type=float, default=20.0)  # N->M: Δ >= 20
    args = ap.parse_args()
    print(f"device: {DEVICE}")
    if args.mode == "verify":
        _verify(args.n, args.steps)
    elif args.mode == "build":
        _build(args)
    elif args.mode == "shard":
        _shard(args)
    elif args.mode == "combine":
        _combine(args)


if __name__ == "__main__":
    main()
