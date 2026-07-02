"""
Task 2 (MGI) — randomized candidate GENERATOR for the white-box RAR-Δ attack.

Faithful port of the teammate's hypertuned optimizer (attack/modal_attack.py:
attack_block for M<->N, attack_g for G->M/G->N) to JURECA, wrapped in a
RANDOMIZED multi-candidate loop. For each source image we run R independent
attack "rounds", each with injected randomness so different rounds escape
different local minima and flip different images:

  - random δ init      (uniform, scaled fraction of eps)
  - Langevin step noise (gaussian added to δ each step)
  - jittered temp / eps / lr / mse_λ per round
  - a RANDOM class sampled from the per-image top-K classes (the highest-variance
    knob — class choice is what flips different N->M / G->M images)

Every candidate is saved WITH its local white-box metrics (hard Δ, L_A, L_Rec,
MSE, and a per-direction "flip" flag) so the teammate can filter to survivors and
pick the best per image. Output goes to a new `generated/<dir>/` folder.

Directions: mn (M->N, lower Δ), nm (N->M, raise Δ),
            gm (G->M, escape+hold Δ), gn (G->N, escape+push Δ down).

Env: owner MGI venv + vendor/{timm_shim,tvstub,pydeps,1d-tokenizer} + local weights.
Modes: classes (compute RAR top-K), verify (tiny), shard (one range+direction).
"""
import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
# priority: timm_shim > tvstub > 1d-tokenizer > pydeps  (insert low priority first)
for _p in ("vendor/pydeps", "vendor/1d-tokenizer", "vendor/tvstub", "vendor/timm_shim"):
    sys.path.insert(0, str(BASE / _p))

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

CODEBOOK, NCLASS, SEQ, IMG = 1024, 1000, 256, 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
W_TOK = BASE / "dataset" / "model" / "maskgit-vqgan-imagenet-f16-256.bin"
W_RAR = BASE / "dataset" / "model" / "rar_xl.bin"
DATA = BASE / "dataset" / "data"
OUT = BASE / "generated"
THRESH, LA_NAT = 14.0, 4.0            # M/N Δ threshold; natural L_A floor
SRC = {"mn": 0, "nm": 300, "gm": 600, "gn": 600}


# ------------------------------------------------------------------- models
def _rar_config():
    return OmegaConf.create({"model": {
        "vq_model": {"codebook_size": CODEBOOK, "token_size": 256,
                     "num_latent_tokens": 256, "finetune_decoder": False},
        "generator": {"hidden_size": 1280, "num_hidden_layers": 32,
                      "num_attention_heads": 16, "intermediate_size": 5120,
                      "dropout": 0.1, "attn_drop": 0.1, "class_label_dropout": 0.1,
                      "image_seq_len": SEQ, "condition_num_classes": NCLASS,
                      "use_checkpoint": True}}})


def load_models(device):
    import importlib.util
    from modeling.rar import RAR
    mg_spec = importlib.util.spec_from_file_location(
        "maskgit_vqgan", str(BASE / "vendor/1d-tokenizer/modeling/modules/maskgit_vqgan.py"))
    mg = importlib.util.module_from_spec(mg_spec); mg_spec.loader.exec_module(mg)
    conf = OmegaConf.create({"channel_mult": [1, 1, 2, 2, 4], "num_resolutions": 5,
        "dropout": 0.0, "hidden_channels": 128, "num_channels": 3,
        "num_res_blocks": 2, "resolution": 256, "z_channels": 256})

    class Tok(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.encoder = mg.Encoder(conf); self.decoder = mg.Decoder(conf)
            self.quantize = mg.VectorQuantizer(CODEBOOK, 256, 0.25)
            self.load_state_dict(torch.load(w, map_location="cpu"), strict=True)
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    tok = Tok(str(W_TOK)).to(device).eval()
    rar = RAR(_rar_config())
    rar.load_state_dict(torch.load(str(W_RAR), map_location="cpu"), strict=True)
    rar.eval().to(device)
    for p in rar.parameters():
        p.requires_grad_(False)
    rar.set_random_ratio(0)
    return tok, rar


def load_refs():
    arr = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(DATA / f"img_{i:03d}.png") as im:
            arr[i] = np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    return arr


# ------------------------------------------- differentiable RAR log-likelihood
def encode_soft(tok, x, temp):
    h = tok.encoder(x)
    soft, hard = tok.quantize.get_soft_code(h, temp=temp)
    return soft, hard, h


def ste_image_embeds(rar, soft, hard):
    tok_emb = rar.embeddings.weight[:CODEBOOK]
    return rar.embeddings(hard) + (soft @ tok_emb - (soft @ tok_emb).detach())


def _cond_ids(classes):
    return classes + CODEBOOK + 1


def _null_ids(rar, B, dev):
    return torch.full((B,), rar.none_condition_id, device=dev, dtype=torch.long)


def rar_logits(rar, image_embeds, cond_ids):
    B, S, D = image_embeds.shape
    cond_emb = rar.embeddings(cond_ids.view(B, 1))
    condition_token = cond_emb[:, 0]
    x = torch.cat([rar.cls_token.expand(B, -1, -1), cond_emb, image_embeds], dim=1)
    prefix = 2
    pe = rar.pos_embed.repeat(B, 1, 1)
    pe = torch.cat([pe[:, :prefix], pe[:, prefix:prefix + S]], dim=1)
    x = x + pe[:, :x.shape[1]]
    tap = rar.target_aware_pos_embed.repeat(B, 1, 1)[:, prefix:prefix + S]
    tap = torch.cat([torch.zeros_like(x[:, :prefix - 1]), tap, torch.zeros_like(x[:, -1:])], dim=1)
    x = x + tap[:, :x.shape[1]]
    attn_mask = rar.attn_mask[:x.shape[1], :x.shape[1]]
    ctok = condition_token.unsqueeze(1) + rar.timesteps_embeddings[:, :x.shape[1]]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for blk in rar.blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, attn_mask, ctok, use_reentrant=False) \
                if (rar.use_checkpoint and x.requires_grad) else blk(x, attn_mask=attn_mask, c=ctok)
        x = x[:, prefix - 1:]
        x = rar.adaln_before_head(x, ctok[:, prefix - 1:])
        logits = rar.lm_head(x)
    return logits.float()


def delta(rar, image_embeds, soft, classes, hard, expected):
    B = image_embeds.shape[0]
    dev = image_embeds.device
    lc = rar_logits(rar, image_embeds, _cond_ids(classes))[:, :SEQ]
    lu = rar_logits(rar, image_embeds, _null_ids(rar, B, dev))[:, :SEQ]
    lpc, lpu = F.log_softmax(lc, -1), F.log_softmax(lu, -1)
    if expected:
        return (soft * lpc).sum(dim=(1, 2)) - (soft * lpu).sum(dim=(1, 2))
    idx = hard.unsqueeze(-1)
    return (lpc.gather(-1, idx).squeeze(-1).sum(1) - lpu.gather(-1, idx).squeeze(-1).sum(1))


def _mse01(a, b):
    return ((a - b) ** 2).mean(dim=(1, 2, 3))


def soft_zq(tok, soft, hard):
    cb = tok.quantize.embedding.weight
    B = soft.shape[0]
    zq_soft = (soft @ cb).reshape(B, 16, 16, 256).permute(0, 3, 1, 2)
    return tok.quantize.get_codebook_entry(hard) + (zq_soft - zq_soft.detach())


def stage1_signals(tok, x):
    h = tok.encoder(x)
    zq, idx, _ = tok.quantize(h)
    lq = _mse01(h, zq)
    ax = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx)), 0, 1)
    lrec = _mse01(x, ax)
    h2 = tok.encoder(ax)
    zq2, idx2, _ = tok.quantize(h2)
    aax = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx2)), 0, 1)
    return lrec, lq, lrec / (_mse01(ax, aax) + 1e-8)


# ------------------------------------------------------------- randomized attack
def _rng(seed):
    g = torch.Generator(device=DEVICE); g.manual_seed(seed); return g


def attack_round(tok, rar, x0, classes, direction, hp, seed):
    """One randomized attack pass over a batch (B images) -> best-per-image image
    + hard metrics. classes (B,) already chosen for this round."""
    g = _rng(seed)
    B = x0.shape[0]
    sign = 1.0 if direction == "nm" else (-1.0 if direction == "mn" else 0.0)
    # random δ init + per-round jittered hyperparams
    eps = hp["eps"] * float(1 + hp["jit"] * (torch.rand(1, generator=g, device=DEVICE) - 0.5) * 2)
    lr = hp["lr"] * float(1 + hp["jit"] * (torch.rand(1, generator=g, device=DEVICE) - 0.5) * 2)
    temp = float(hp["temp"] + hp["temp_jit"] * (torch.rand(1, generator=g, device=DEVICE) - 0.5) * 2)
    temp = max(0.3, temp)
    d = (torch.rand(x0.shape, generator=g, device=DEVICE) - 0.5) * 2 * (eps * hp["init_frac"])
    d.requires_grad_(True)
    opt = torch.optim.Adam([d], lr=lr)
    best = x0.clone(); best_score = torch.full((B,), -1e30, device=DEVICE)

    for step in range(hp["steps"]):
        opt.zero_grad()
        xadv = torch.clamp(x0 + d, 0, 1)
        soft, hard, h = encode_soft(tok, xadv, temp)
        emb = ste_image_embeds(rar, soft, hard)
        d_exp = delta(rar, emb, soft, classes, hard, expected=True)
        mse = _mse01(xadv, x0)
        if direction in ("mn", "nm"):
            loss = (-sign * d_exp + hp["mse_lambda"] * mse * SEQ).mean()
        else:  # gm / gn: Stage-1 escape + Stage-2 hinge
            zq = soft_zq(tok, soft, hard)
            lq = _mse01(h, zq)
            rec = torch.clamp(tok.decoder(zq), 0, 1)
            lrec = _mse01(xadv, rec)
            stage1 = hp["w_rec"] * torch.relu(hp["target_lrec"] - lrec) \
                + hp["w_lq"] * torch.relu(hp["target_lq"] - lq)
            stage2 = hp["w_delta"] * (torch.relu(d_exp - hp["delta_hi"]) if direction == "gn"
                                      else torch.relu(hp["delta_lo"] - d_exp))
            loss = (stage1 + stage2 + hp["mse_lambda"] * mse * SEQ).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            if hp["noise"] > 0:                       # Langevin exploration
                d.add_(torch.randn(d.shape, generator=g, device=DEVICE) * hp["noise"] * eps)
            d.clamp_(-eps, eps)
            xadv = torch.clamp(x0 + d, 0, 1)
            soft, hard, _ = encode_soft(tok, xadv, temp)
            d_hard = delta(rar, rar.embeddings(hard), soft, classes, hard, expected=False)
            cur_mse = _mse01(xadv, x0)
            if direction in ("mn", "nm"):
                score = sign * d_hard - hp["mse_lambda"] * cur_mse * SEQ
            else:
                lrec_h, lq_h, rho_h = stage1_signals(tok, xadv)
                la_h = rho_h * lq_h
                ok = (la_h >= LA_NAT) & ((d_hard <= THRESH) if direction == "gn" else (d_hard >= THRESH))
                score = torch.where(ok, 10.0 - cur_mse * SEQ, -cur_mse * SEQ + 0.01 * la_h)
            imp = score > best_score
            best[imp] = xadv[imp]; best_score[imp] = score[imp]

    # final hard metrics for the kept candidate
    with torch.no_grad():
        soft, hard, _ = encode_soft(tok, best, temp)
        d_hard = delta(rar, rar.embeddings(hard), soft, classes, hard, expected=False)
        lrec, lq, rho = stage1_signals(tok, best)
        la = rho * lq
        mse = _mse01(best, x0)
        if direction == "nm":
            flip = d_hard >= THRESH
        elif direction == "mn":
            flip = d_hard <= THRESH
        elif direction == "gm":
            flip = (la >= LA_NAT) & (d_hard >= THRESH)
        else:
            flip = (la >= LA_NAT) & (d_hard <= THRESH)
        u8 = (best.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return u8, dict(delta=d_hard.cpu().numpy(), la=la.cpu().numpy(), lrec=lrec.cpu().numpy(),
                    mse=mse.cpu().numpy(), flip=flip.cpu().numpy(), temp=temp, eps=eps)


def _hp(args):
    return dict(steps=args.steps, lr=args.lr, eps=args.eps, mse_lambda=args.mse_lambda,
                temp=args.temp, jit=args.jit, temp_jit=args.temp_jit, init_frac=args.init_frac,
                noise=args.noise, w_rec=args.w_rec, w_lq=args.w_lq, w_delta=args.w_delta,
                target_lrec=args.target_lrec, target_lq=args.target_lq,
                delta_lo=args.delta_lo, delta_hi=args.delta_hi)


def run_shard(args):
    tok, rar = load_models(DEVICE)
    refs = load_refs()
    lo = SRC[args.direction] + args.start
    hi = SRC[args.direction] + args.end
    n = hi - lo
    topk = np.load(args.classes)                     # (900, K)
    classes_topk = topk[lo:hi]                        # (n, K)
    K = classes_topk.shape[1]
    hp = _hp(args)

    imgs = np.zeros((n, args.R, IMG, IMG, 3), np.uint8)
    met = {k: np.zeros((n, args.R), np.float32) for k in ("delta", "la", "lrec", "mse")}
    met["flip"] = np.zeros((n, args.R), bool)
    met["cls"] = np.zeros((n, args.R), np.int64)

    outdir = OUT / args.direction
    outdir.mkdir(parents=True, exist_ok=True)
    fn = outdir / f"cand_{args.start:03d}_{args.end:03d}.npz"

    def _save():
        # incremental: written after every round so a walltime kill keeps finished
        # rounds (unfinished rounds are all-zero -> flip=False -> ignored downstream)
        np.savez_compressed(fn, images=imgs, src_ids=np.arange(lo, hi),
                            rounds_done=np.array(r + 1), **met)

    for r in range(args.R):
        rng = np.random.default_rng(args.seed + r)
        # per-round random class per image from the top-K (candidate 0 = top-1, rest random)
        pick = np.zeros(n, np.int64) if r == 0 else rng.integers(0, K, size=n)
        cls_r = classes_topk[np.arange(n), pick]
        for bi in range(0, n, args.chunk):
            sl = slice(bi, bi + args.chunk)
            x0 = torch.from_numpy(refs[lo + bi:lo + min(bi + args.chunk, n)]).float().div(255) \
                .permute(0, 3, 1, 2).to(DEVICE)
            cls = torch.tensor(cls_r[sl], device=DEVICE)
            u8, m = attack_round(tok, rar, x0, cls, args.direction, hp,
                                 seed=args.seed + r * 100003 + bi)
            imgs[sl, r] = u8
            for k in ("delta", "la", "lrec", "mse", "flip"):
                met[k][sl, r] = m[k]
            met["cls"][sl, r] = cls_r[sl]
        fr = met["flip"][:, r].mean()
        print(f"  {args.direction} round {r+1}/{args.R}: flip {fr:.2%} "
              f"(temp {m['temp']:.2f} eps {m['eps']:.3f})", flush=True)
        _save()                                       # persist after each round

    any_flip = met["flip"].any(1).mean()
    print(f"saved {fn}  shape {imgs.shape}  images with >=1 flipping candidate: {any_flip:.1%}")


def compute_rar_topk(args):
    """RAR generative top-K classes for all 900 refs (fallback conditioning)."""
    tok, rar = load_models(DEVICE)
    refs = load_refs()
    top = np.zeros((900, args.K), np.int64)
    chunk = 250
    with torch.no_grad():
        for i in range(args.start, args.end):
            x = torch.from_numpy(refs[i:i + 1]).float().div(255).permute(0, 3, 1, 2).to(DEVICE)
            _, hard, _ = encode_soft(tok, x, 1.0)
            all_ll = torch.full((NCLASS,), -1e30, device=DEVICE)
            for c0 in range(0, NCLASS, chunk):
                cs = torch.arange(c0, min(c0 + chunk, NCLASS), device=DEVICE)
                emb = rar.embeddings(hard.expand(len(cs), -1))
                lg = rar_logits(rar, emb, _cond_ids(cs))[:, :SEQ]
                all_ll[c0:c0 + len(cs)] = torch.log_softmax(lg, -1).gather(
                    -1, hard.expand(len(cs), -1).unsqueeze(-1)).squeeze(-1).sum(1)
            top[i] = torch.topk(all_ll, args.K).indices.cpu().numpy()
            if i % 50 == 0:
                print(f"  class {i}: top{args.K} {top[i].tolist()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"rar_top{args.K}_{args.start}_{args.end}.npy"
    np.save(fn, top[args.start:args.end])
    print(f"saved {fn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["classes", "shard"], required=True)
    ap.add_argument("--direction", choices=["mn", "nm", "gm", "gn"])
    ap.add_argument("--classes", default=str(OUT / "classes_top5.npy"),
                    help="(900,K) top-K class array for conditioning (clf preferred)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=300)
    ap.add_argument("--R", type=int, default=8, help="candidates per image")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=5)          # for classes mode
    # optimizer (teammate defaults) + randomness scales
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.06)
    ap.add_argument("--mse-lambda", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--jit", type=float, default=0.4, help="frac jitter on eps/lr")
    ap.add_argument("--temp-jit", type=float, default=0.3)
    ap.add_argument("--init-frac", type=float, default=0.5, help="δ init as frac of eps")
    ap.add_argument("--noise", type=float, default=0.01, help="Langevin step noise (×eps)")
    ap.add_argument("--w-rec", type=float, default=400.0)
    ap.add_argument("--w-lq", type=float, default=4.0)
    ap.add_argument("--w-delta", type=float, default=0.3)
    ap.add_argument("--target-lrec", type=float, default=0.016)
    ap.add_argument("--target-lq", type=float, default=2.0)
    ap.add_argument("--delta-lo", type=float, default=30.0)
    ap.add_argument("--delta-hi", type=float, default=0.0)
    args = ap.parse_args()
    print(f"device: {DEVICE}")
    if args.mode == "classes":
        compute_rar_topk(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
