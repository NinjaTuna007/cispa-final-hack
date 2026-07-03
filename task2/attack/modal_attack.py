"""
Task 2 (MGI) — white-box likelihood attack on the DCB Stage-2 membership signal.

Strategy (paper-aligned, see paper/summary.md + PIAR ICML'25):
  The hidden detector (Data Circuit Breaker) is a cascade:
    Stage 1  autoencoder self-consistency (L_Rec, L_Q)  -> generated vs real
    Stage 2  membership inference via CPD                -> member vs non-member
             Delta(x) = log P_G(E(x)|c) - log P_G(E(x)|null)   (higher => member)
  N->M and M->N live entirely in Stage 2 (both are "real", so Stage 1 passes
  them through as non-generated). We attack Stage 2 directly with the WHITE-BOX
  RAR generator — the *real* signal, not a surrogate:
    N->M : maximize Delta (make the non-member look like a memorized member)
    M->N : minimize Delta (make the member look atypical / non-member)
  We keep the perturbation small (MSE-regularized) so Stage 1 keeps reading the
  image as "real" (L_Rec stays at natural-image levels, never collapses to ~0),
  and quality (1 - MSE) stays high.

  The VQ tokenizer E is non-differentiable (argmin over the 1024 codebook), so we
  backprop through it with a straight-through soft-codebook relaxation: RAR
  consumes soft-code-weighted token embeddings (forward = hard tokens, backward =
  soft assignment), letting gradients flow pixels -> encoder -> codebook -> RAR
  -> Delta.

Functions (run individually with `modal run modal_attack.py::<fn>`):
  download_weights   one-time: pull rar_xl.bin + maskgit-vqgan into a Volume
  calibrate          baseline Delta for all 900 labelled imgs -> M/N/G separation
  attack_block       run the STE-PGD attack for one direction, save result array

Local entrypoint `main` orchestrates calibrate + attacks + assembles submission.
"""
import io
import sys
import math
from pathlib import Path

import modal

APP_NAME = "mgi-attack"
LOCAL_DIR = Path(__file__).resolve().parent
ONEDTOK = LOCAL_DIR / "onedtok"                       # vendored bytedance/1d-tokenizer
DATASET = LOCAL_DIR.parent / "dataset" / "data"       # 900 reference PNGs

GPU = "H200"           # torch 2.5.1 has no sm_100 kernels -> B200 fails; H200 is best usable
CODEBOOK = 1024
NCLASS = 1000
SEQ = 256              # 16x16 tokens
IMG = 256

weights_vol = modal.Volume.from_name("mgi-weights", create_if_missing=True)
out_vol = modal.Volume.from_name("mgi-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy<2",
        "pillow",
        "omegaconf",
        "einops",
        "timm",
        "huggingface_hub",
        "requests",
    )
    .add_local_dir(str(ONEDTOK), "/root/onedtok", copy=True)
    .add_local_dir(str(DATASET), "/root/refs", copy=True)
)

app = modal.App(APP_NAME, image=image)


# --------------------------------------------------------------------------- #
# model / data loading (runs inside the container)
# --------------------------------------------------------------------------- #
def _rar_config():
    from omegaconf import OmegaConf
    return OmegaConf.create({
        "model": {
            "vq_model": {"codebook_size": CODEBOOK, "token_size": 256,
                         "num_latent_tokens": 256, "finetune_decoder": False},
            "generator": {
                "hidden_size": 1280, "num_hidden_layers": 32,
                "num_attention_heads": 16, "intermediate_size": 5120,
                "dropout": 0.1, "attn_drop": 0.1, "class_label_dropout": 0.1,
                "image_seq_len": SEQ, "condition_num_classes": NCLASS,
                "use_checkpoint": False,
            },
        },
    })


def _load_models(device):
    sys.path.insert(0, "/root/onedtok")
    import torch
    import importlib.util
    from omegaconf import OmegaConf
    from modeling.rar import RAR

    # --- MaskGIT-VQGAN tokenizer (encoder + codebook + decoder), grad-enabled
    # path via encoder/quantize (we bypass the @no_grad wrapper deliberately).
    mgpath = "/root/onedtok/modeling/modules/maskgit_vqgan.py"
    spec = importlib.util.spec_from_file_location("maskgit_vqgan", mgpath)
    mg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mg)
    conf = OmegaConf.create({
        "channel_mult": [1, 1, 2, 2, 4], "num_resolutions": 5, "dropout": 0.0,
        "hidden_channels": 128, "num_channels": 3, "num_res_blocks": 2,
        "resolution": 256, "z_channels": 256})

    class Tok(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.encoder = mg.Encoder(conf)
            self.decoder = mg.Decoder(conf)
            self.quantize = mg.VectorQuantizer(CODEBOOK, 256, 0.25)
            self.load_state_dict(torch.load(w, map_location="cpu"), strict=True)
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    tok = Tok("/weights/maskgit-vqgan-imagenet-f16-256.bin").to(device).eval()

    rar = RAR(_rar_config())
    rar.load_state_dict(torch.load("/weights/rar_xl.bin", map_location="cpu"), strict=True)
    rar.eval().to(device)
    for p in rar.parameters():
        p.requires_grad_(False)
    rar.set_random_ratio(0)          # raster order, deterministic
    return tok, rar


def _load_refs():
    """900 reference images -> uint8 (900,256,256,3), BILINEAR (matches official)."""
    import numpy as np
    from PIL import Image
    arr = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(f"/root/refs/img_{i:03d}.png") as im:
            arr[i] = np.asarray(
                im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    return arr


# --------------------------------------------------------------------------- #
# differentiable RAR log-likelihood (STE through the VQ codebook)
# --------------------------------------------------------------------------- #
def _encode_soft(tok, x, temp):
    """x (B,3,256,256) in [0,1] -> (soft_code (B,256,K), hard_ids (B,256), h)."""
    import torch
    h = tok.encoder(x)                                   # (B,256,16,16) continuous
    soft, hard = tok.quantize.get_soft_code(h, temp=temp)  # (B,256,K),(B,256)
    return soft, hard, h


def _rar_logits_from_embeds(rar, image_embeds, cond_ids):
    """Replicate RAR.forward_fn (raster order, is_sampling=False) but with
    precomputed image-token embeddings. cond_ids (B,) preprocessed condition ids.
    Returns logits (B, 257, K)."""
    import torch
    B, S, D = image_embeds.shape                          # S == SEQ
    cond_emb = rar.embeddings(cond_ids.view(B, 1))         # (B,1,D)
    condition_token = cond_emb[:, 0]                       # (B,D)
    embeddings = torch.cat([cond_emb, image_embeds], dim=1)  # (B, 1+S, D)
    cls = rar.cls_token.expand(B, -1, -1)
    x = torch.cat([cls, embeddings], dim=1)               # (B, 2+S, D)

    prefix = 2
    pe = rar.pos_embed.repeat(B, 1, 1)
    pe = torch.cat([pe[:, :prefix], pe[:, prefix:prefix + S]], dim=1)  # raster => no shuffle
    x = x + pe[:, :x.shape[1]]
    tap = rar.target_aware_pos_embed.repeat(B, 1, 1)[:, prefix:prefix + S]
    tap = torch.cat([torch.zeros_like(x[:, :prefix - 1]), tap,
                     torch.zeros_like(x[:, -1:])], dim=1)
    x = x + tap[:, :x.shape[1]]

    attn_mask = rar.attn_mask[:x.shape[1], :x.shape[1]]
    ctok = condition_token.unsqueeze(1) + rar.timesteps_embeddings[:, :x.shape[1]]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for blk in rar.blocks:
            x = blk(x, attn_mask=attn_mask, c=ctok)
        x = x[:, prefix - 1:]
        ctok2 = ctok[:, prefix - 1:]
        x = rar.adaln_before_head(x, ctok2)
        logits = rar.lm_head(x)                            # (B, 1+S, K)
    return logits.float()


def _ste_image_embeds(rar, soft_code, hard_ids):
    """Straight-through token embeddings for RAR: forward=hard, backward=soft."""
    import torch
    tok_emb = rar.embeddings.weight[:CODEBOOK]             # (K, D)
    emb_soft = soft_code @ tok_emb                         # (B,256,D) differentiable
    emb_hard = rar.embeddings(hard_ids)                    # (B,256,D) forward value
    return emb_hard + (emb_soft - emb_soft.detach())


def _cond_ids(rar, classes):
    """class idx in [0,999] -> RAR conditional token id."""
    return classes + CODEBOOK + 1


def _null_ids(rar, B, device):
    import torch
    return torch.full((B,), rar.none_condition_id, device=device, dtype=torch.long)


def _delta(rar, image_embeds, soft_code, classes, hard_ids, expected=True):
    """CPD Delta = logP(t|c) - logP(t|null), per sample (B,).
    expected=True uses soft-code targets (differentiable in target); else hard."""
    import torch
    import torch.nn.functional as F
    B = image_embeds.shape[0]
    dev = image_embeds.device
    cond = _cond_ids(rar, classes)
    null = _null_ids(rar, B, dev)
    lc = _rar_logits_from_embeds(rar, image_embeds, cond)[:, :SEQ]   # (B,256,K)
    lu = _rar_logits_from_embeds(rar, image_embeds, null)[:, :SEQ]
    lpc = F.log_softmax(lc, dim=-1)
    lpu = F.log_softmax(lu, dim=-1)
    if expected:
        ll_c = (soft_code * lpc).sum(dim=(1, 2))
        ll_u = (soft_code * lpu).sum(dim=(1, 2))
    else:
        idx = hard_ids.unsqueeze(-1)
        ll_c = lpc.gather(-1, idx).squeeze(-1).sum(1)
        ll_u = lpu.gather(-1, idx).squeeze(-1).sum(1)
    return ll_c - ll_u, ll_c, ll_u


# --------------------------------------------------------------------------- #
# functions
# --------------------------------------------------------------------------- #
@app.function(volumes={"/weights": weights_vol}, timeout=3600)
def download_weights():
    from huggingface_hub import hf_hub_download
    for repo, fn in [("yucornetto/RAR", "rar_xl.bin"),
                     ("fun-research/TiTok", "maskgit-vqgan-imagenet-f16-256.bin")]:
        print("downloading", repo, fn)
        hf_hub_download(repo, fn, local_dir="/weights")
    weights_vol.commit()
    import os
    print("weights:", os.listdir("/weights"))


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=1200)
def verify():
    """Sanity: (1) my STE-forward on HARD tokens must equal RAR.forward_fn
    (raster, is_sampling=False); (2) tokenizer round-trip L_Rec at natural level."""
    import torch
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    x = torch.from_numpy(refs[300:304]).float().div(255).permute(0,3,1,2).to(dev)
    with torch.no_grad():
        _, hard, h = _encode_soft(tok, x, temp=1.0)
        cls = torch.tensor([1, 7, 282, 604], device=dev)
        cond = _cond_ids(rar, cls)
        # mine
        mine = _rar_logits_from_embeds(rar, rar.embeddings(hard), cond)
        # native
        orders = rar.get_raster_orders(hard)
        native = rar.forward_fn(hard, cond, orders=orders, is_sampling=False)
        diff = (mine - native).abs().max().item()
        print(f"max|mine-native| logits = {diff:.3e}  (should be ~0)")
        rec = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hard)), 0, 1)
        print(f"L_Rec (natural imgs) = {_mse01(x, rec).mean().item():.4f}")
    return diff


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def predict_classes(idx_lo: int, idx_hi: int, chunk: int = 250):
    """c*[i] = argmax_c logP(t0_i | c) for reference images [idx_lo, idx_hi)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    out = np.zeros(idx_hi - idx_lo, np.int64)
    topk = np.zeros((idx_hi - idx_lo, 5), np.int64)
    with torch.no_grad():
        for k, i in enumerate(range(idx_lo, idx_hi)):
            x = torch.from_numpy(refs[i:i+1]).float().div(255).permute(0,3,1,2).to(dev)
            _, hard, _ = _encode_soft(tok, x, temp=1.0)         # (1,256)
            tok_ids = hard.expand(chunk, -1).contiguous()
            all_ll = torch.full((NCLASS,), -1e30, device=dev)
            for c0 in range(0, NCLASS, chunk):
                cs = torch.arange(c0, min(c0+chunk, NCLASS), device=dev)
                n = cs.shape[0]
                emb = rar.embeddings(tok_ids[:n])               # hard embeds
                cond = _cond_ids(rar, cs)
                lg = _rar_logits_from_embeds(rar, emb, cond)[:, :SEQ]
                lp = torch.log_softmax(lg, -1)
                ll = lp.gather(-1, tok_ids[:n].unsqueeze(-1)).squeeze(-1).sum(1)
                all_ll[c0:c0+n] = ll
            top5 = torch.topk(all_ll, 5).indices.cpu().numpy()
            out[k] = int(top5[0]); topk[k] = top5
            if k % 25 == 0:
                print(f"img {i}: c*={int(top5[0])} top5={top5.tolist()} ll={all_ll[top5[0]].item():.1f}")
    np.save(f"/out/cstar_{idx_lo}_{idx_hi}.npy", out)
    np.save(f"/out/ctop_{idx_lo}_{idx_hi}.npy", topk)
    out_vol.commit()
    return out.tolist()


def _read_cstar():
    """Concatenate cstar_*.npy parts from /out into a 900 array."""
    import numpy as np, glob, os
    parts = {}
    for f in glob.glob("/out/cstar_*.npy"):
        lo = int(os.path.basename(f).split("_")[1])
        parts[lo] = np.load(f)
    cstar = np.zeros(900, np.int64)
    for lo, arr in parts.items():
        cstar[lo:lo+len(arr)] = arr
    return cstar


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=1800)
def predict_classes_clf(idx_lo: int = 0, idx_hi: int = 900,
                        model_name: str = "convnext_large.fb_in22k_ft_in1k"):
    """Discriminative ImageNet top-1/top-5 per image (a far better proxy for the
    detector's ground-truth class than RAR's generative argmax). Saves clfc_/clft_."""
    import torch, numpy as np, timm
    import torch.nn.functional as F
    dev = "cuda"
    model = timm.create_model(model_name, pretrained=True).to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    sz = cfg["input_size"][-1]
    mean = torch.tensor(cfg["mean"], device=dev).view(1,3,1,1)
    std = torch.tensor(cfg["std"], device=dev).view(1,3,1,1)
    refs = _load_refs()
    top1 = np.zeros(idx_hi-idx_lo, np.int64); top5 = np.zeros((idx_hi-idx_lo,5), np.int64)
    with torch.no_grad():
        for i in range(idx_lo, idx_hi, 50):
            j = min(i+50, idx_hi)
            x = torch.from_numpy(refs[i:j]).float().div(255).permute(0,3,1,2).to(dev)
            x = F.interpolate(x, size=(sz,sz), mode="bicubic", align_corners=False)
            x = (x - mean) / std
            logits = model(x)
            tk = logits.topk(5, dim=1).indices.cpu().numpy()
            top1[i-idx_lo:j-idx_lo] = tk[:,0]; top5[i-idx_lo:j-idx_lo] = tk
    np.save(f"/out/clfc_{idx_lo}_{idx_hi}.npy", top1)
    np.save(f"/out/clft_{idx_lo}_{idx_hi}.npy", top5)
    out_vol.commit()
    print(f"clf classes [{idx_lo},{idx_hi}) via {model_name} (in{sz}); sample top1 {top1[:8].tolist()}")
    return top1.tolist()


def _read_clf(topk=False):
    import numpy as np, glob, os
    pref = "clft" if topk else "clfc"
    parts = {}
    for f in glob.glob(f"/out/{pref}_*.npy"):
        lo = int(os.path.basename(f).split("_")[1])
        parts[lo] = np.load(f)
    shape = (900,5) if topk else (900,)
    arr = np.zeros(shape, np.int64)
    for lo, a in parts.items():
        arr[lo:lo+len(a)] = a
    return arr


# 3-model ensemble true-class; models ordered by accuracy (first = tiebreak winner).
ENS_MODELS = [
    "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",   # ~90.0 top-1, tiebreak winner
    "beit_large_patch16_512.in22k_ft_in22k_in1k",       # ~88.6 top-1
    "convnext_large.fb_in22k_ft_in1k",                  # ~87.5 top-1
]


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def predict_classes_ens(idx_lo: int = 300, idx_hi: int = 600,
                        out_name: str = "clf_ens_300_600"):
    """Ensemble ImageNet top-1 for refs [idx_lo,idx_hi): majority vote over 3 strong
    classifiers (EVA-02-L-448, BEiT-L-512, ConvNeXt-L-in22k); ties -> most accurate
    model (EVA-02, listed first). Writes NEW file /out/{out_name}.npy (never clobbers
    clfc_*). Also saves per-model preds to /out/{out_name}_permodel.npy for auditing."""
    import torch, numpy as np, timm
    import torch.nn.functional as F
    dev = "cuda"
    n = idx_hi - idx_lo
    refs = _load_refs()
    per = np.zeros((len(ENS_MODELS), n), np.int64)
    for mi, mname in enumerate(ENS_MODELS):
        model = timm.create_model(mname, pretrained=True).to(dev).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        sz = cfg["input_size"][-1]
        mean = torch.tensor(cfg["mean"], device=dev).view(1,3,1,1)
        std = torch.tensor(cfg["std"], device=dev).view(1,3,1,1)
        with torch.no_grad():
            for i in range(idx_lo, idx_hi, 25):
                j = min(i+25, idx_hi)
                x = torch.from_numpy(refs[i:j]).float().div(255).permute(0,3,1,2).to(dev)
                x = F.interpolate(x, size=(sz,sz), mode="bicubic", align_corners=False)
                x = (x - mean) / std
                per[mi, i-idx_lo:j-idx_lo] = model(x).argmax(1).cpu().numpy()
        print(f"[{mname}] in{sz} done; sample {per[mi,:8].tolist()}")
        del model; torch.cuda.empty_cache()
    # majority vote, tie -> earliest model (most accurate)
    ens = np.zeros(n, np.int64)
    for k in range(n):
        votes = per[:, k]
        vals, cnts = np.unique(votes, return_counts=True)
        mx = cnts.max()
        cand = set(vals[cnts == mx].tolist())
        for mi in range(len(ENS_MODELS)):      # earliest model breaks ties
            if int(per[mi, k]) in cand:
                ens[k] = int(per[mi, k]); break
    np.save(f"/out/{out_name}.npy", ens)
    np.save(f"/out/{out_name}_permodel.npy", per)
    out_vol.commit()
    # agreement stats
    for mi, mname in enumerate(ENS_MODELS):
        print(f"  ens vs {mname.split('.')[0]}: {(ens==per[mi]).mean():.1%} agree")
    unan = (per[0]==per[1]) & (per[1]==per[2])
    print(f"  all-3-agree {unan.mean():.1%}; ens differs from EVA-02 (model0) on "
          f"{(ens!=per[0]).sum()}/{n} imgs")
    return ens.tolist()


def _read_topk():
    """Concatenate ctop_*.npy parts into a (900,5) top-class array."""
    import numpy as np, glob, os
    parts = {}
    for f in glob.glob("/out/ctop_*.npy"):
        lo = int(os.path.basename(f).split("_")[1])
        parts[lo] = np.load(f)
    ctop = np.zeros((900, 5), np.int64)
    for lo, arr in parts.items():
        ctop[lo:lo+len(arr)] = arr
    return ctop


def _delta_multi(rar, image_embeds, soft_code, classes_k, hard_ids, expected=True):
    """CPD Delta robust to class choice: mean over K candidate classes of
    logP(t|c_k) minus the unconditional logP(t|null). classes_k: (B,K)."""
    import torch
    import torch.nn.functional as F
    B, K = classes_k.shape
    dev = image_embeds.device
    lpu = F.log_softmax(_rar_logits_from_embeds(rar, image_embeds, _null_ids(rar, B, dev))[:, :SEQ], -1)
    if expected:
        ll_u = (soft_code * lpu).sum(dim=(1, 2))
    else:
        ll_u = lpu.gather(-1, hard_ids.unsqueeze(-1)).squeeze(-1).sum(1)
    ll_c = torch.zeros(B, device=dev)
    for j in range(K):
        cond = _cond_ids(rar, classes_k[:, j])
        lpc = F.log_softmax(_rar_logits_from_embeds(rar, image_embeds, cond)[:, :SEQ], -1)
        if expected:
            ll_c = ll_c + (soft_code * lpc).sum(dim=(1, 2))
        else:
            ll_c = ll_c + lpc.gather(-1, hard_ids.unsqueeze(-1)).squeeze(-1).sum(1)
    return ll_c / K - ll_u, ll_c / K, ll_u


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def calibrate(temp: float = 1.0):
    """Baseline Delta (hard) for all 900 imgs under c*, report M/N/G separation."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    cstar = torch.tensor(_read_cstar(), device=dev)
    deltas = np.zeros(900); llc = np.zeros(900); llu = np.zeros(900)
    B = 30
    with torch.no_grad():
        for i in range(0, 900, B):
            x = torch.from_numpy(refs[i:i+B]).float().div(255).permute(0,3,1,2).to(dev)
            soft, hard, _ = _encode_soft(tok, x, temp=temp)
            emb = rar.embeddings(hard)
            d, c, u = _delta(rar, emb, soft, cstar[i:i+B], hard, expected=False)
            deltas[i:i+B] = d.cpu().numpy(); llc[i:i+B] = c.cpu().numpy(); llu[i:i+B] = u.cpu().numpy()
    np.savez("/out/calib.npz", delta=deltas, llc=llc, llu=llu, cstar=cstar.cpu().numpy())
    out_vol.commit()
    def stat(name, s):
        seg = deltas[s]
        print(f"  {name}: Delta mean {seg.mean():8.2f}  median {np.median(seg):8.2f}  "
              f"std {seg.std():7.2f}  llc {llc[s].mean():8.1f}  llu {llu[s].mean():8.1f}")
    print("baseline CPD Delta by class (higher => more member-like):")
    stat("M(0-299)  ", slice(0,300)); stat("N(300-599)", slice(300,600)); stat("G(600-899)", slice(600,900))
    M_, N_ = deltas[:300], deltas[300:600]
    thr = 0.5*(np.median(M_)+np.median(N_))
    print(f"  M vs N: member>non-member? {np.median(M_) > np.median(N_)}  "
          f"suggested threshold {thr:.2f}; N above thr at baseline: {(N_>thr).mean():.1%}, "
          f"M below thr: {(M_<thr).mean():.1%}")
    return {"delta": deltas.tolist(), "thr": float(thr)}


def _mse01(a, b):
    return ((a - b) ** 2).mean(dim=(1, 2, 3))


def _stage1_signals(tok, x):
    """L_Rec = MSE(x, A(x)), L_Q = MSE(h, z_q), rho_Rec = L_Rec / MSE(A(x),A(A(x)))."""
    import torch
    h = tok.encoder(x)
    zq, idx, _ = tok.quantize(h)
    lq = _mse01(h, zq)
    ax = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx)), 0, 1)
    lrec = _mse01(x, ax)
    h2 = tok.encoder(ax)
    zq2, idx2, _ = tok.quantize(h2)
    aax = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx2)), 0, 1)
    ldbl = _mse01(ax, aax) + 1e-8
    return lrec, lq, lrec / ldbl


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=1800)
def calibrate_stage1():
    """Per-class L_Rec, L_Q, rho_Rec, and L_A = rho_Rec*L_Q — the Stage-1 gen filter."""
    import torch, numpy as np
    dev = "cuda"
    tok, _ = _load_models(dev)
    refs = _load_refs()
    lrec = np.zeros(900); lq = np.zeros(900); rho = np.zeros(900)
    with torch.no_grad():
        for i in range(0, 900, 50):
            x = torch.from_numpy(refs[i:i+50]).float().div(255).permute(0,3,1,2).to(dev)
            a, b, c = _stage1_signals(tok, x)
            lrec[i:i+50]=a.cpu().numpy(); lq[i:i+50]=b.cpu().numpy(); rho[i:i+50]=c.cpu().numpy()
    la = rho * lq
    np.savez("/out/calib_stage1.npz", lrec=lrec, lq=lq, rho=rho, la=la)
    out_vol.commit()
    for nm, s in [("M",slice(0,300)),("N",slice(300,600)),("G",slice(600,900))]:
        print(f"  {nm}: L_Rec {lrec[s].mean():.4f} (med {np.median(lrec[s]):.4f})  "
              f"L_Q {lq[s].mean():.4f}  rho_Rec {rho[s].mean():.3f}  "
              f"L_A {la[s].mean():.4f} (med {np.median(la[s]):.4f})")
    # target = natural (M∪N) medians
    nat = np.r_[lrec[:600]]
    print(f"  natural L_Rec median {np.median(nat):.4f}; G L_Rec median {np.median(lrec[600:]):.4f}")
    return {"lrec": lrec.tolist(), "lq": lq.tolist(), "la": la.tolist()}


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def attack_block(src_lo: int, direction: str, tag: str = "",
                 steps: int = 250, lr: float = 0.01, eps: float = 0.06,
                 mse_lambda: float = 2.0, temp: float = 0.7, batch: int = 30,
                 n_limit: int = 300, topk: int = 1, clf: int = 0, cls_file: str = ""):
    """STE-PGD attack. direction in {'up','down'} for Delta. Saves uint8 (300,256,256,3).
    Conditioning class source (priority): cls_file (path to a NEW /out .npy holding a
    (300,) class array, e.g. an ensemble true-class) -> discriminative classifier class
    clf=1 (true visual class, essential for N->M since RAR-argmax is only ~37% right on
    non-members) -> RAR-argmax c* (topk>1 uses RAR top-k mean, deprecated - too diffuse).
    n_limit<300 => probe mode (process first n_limit imgs only, no full save)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    if cls_file:
        cf = np.load(cls_file)
        assert cf.shape == (300,), f"cls_file must be (300,), got {cf.shape}"
        classes = torch.tensor(cf, device=dev).unsqueeze(1)
    elif clf:
        classes = torch.tensor(_read_clf()[src_lo:src_lo+300], device=dev).unsqueeze(1)
    elif topk > 1:
        classes = torch.tensor(_read_topk()[src_lo:src_lo+300, :topk], device=dev)  # (300,k)
    else:
        classes = torch.tensor(_read_cstar()[src_lo:src_lo+300], device=dev).unsqueeze(1)
    sign = 1.0 if direction == "up" else -1.0
    result = np.empty((300, IMG, IMG, 3), np.uint8)
    probe = n_limit < 300
    dfn = _delta_multi

    for bi in range(0, n_limit, batch):
        idx = slice(src_lo + bi, src_lo + bi + batch)
        cls = classes[bi:bi+batch]
        x0 = torch.from_numpy(refs[idx]).float().div(255).permute(0,3,1,2).to(dev)
        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        best = x0.clone()
        best_score = torch.full((x0.shape[0],), -1e30, device=dev)

        # baseline hard Delta
        with torch.no_grad():
            s0, h0, _ = _encode_soft(tok, x0, temp=temp)
            d0, _, _ = dfn(rar, rar.embeddings(h0), s0, cls, h0, expected=False)

        for step in range(steps):
            opt.zero_grad()
            xadv = torch.clamp(x0 + delta, 0, 1)
            soft, hard, _ = _encode_soft(tok, xadv, temp=temp)
            emb = _ste_image_embeds(rar, soft, hard)
            d_exp, _, _ = dfn(rar, emb, soft, cls, hard, expected=True)
            mse = _mse01(xadv, x0)
            loss = (-sign * d_exp + mse_lambda * mse * SEQ).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
                xadv = torch.clamp(x0 + delta, 0, 1)
                soft, hard, _ = _encode_soft(tok, xadv, temp=temp)
                d_hard, _, _ = dfn(rar, rar.embeddings(hard), soft, cls, hard, expected=False)
                cur_mse = _mse01(xadv, x0)
                # score: how far Delta moved in target direction, penalized by MSE
                score = sign * d_hard - mse_lambda * cur_mse * SEQ
                improve = score > best_score
                best[improve] = xadv[improve]
                best_score[improve] = score[improve]
            if step % 50 == 0:
                nflip = (hard != h0).float().mean().item()
                print(f"  {direction} blk@{src_lo}+{bi} step{step}: "
                      f"d_hard {d_hard.mean():.1f} (base {d0.mean():.1f}) "
                      f"mse {cur_mse.mean()*255*255:.1f} flips {nflip:.2%}")

        with torch.no_grad():
            xb = best
            u8 = (xb.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            result[bi:bi+batch] = u8
            sb, hb, _ = _encode_soft(tok, xb, temp=temp)
            db, _, _ = _delta(rar, rar.embeddings(hb), sb, cls, hb, expected=False)
            # Stage-1 monitor: L_Rec must stay high (natural), not collapse.
            rec = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hb)), 0, 1)
            lrec = _mse01(xb, rec)
            print(f"  [done {direction}@{src_lo}+{bi}] Delta {d0.mean():.1f}->{db.mean():.1f} "
                  f"mse {_mse01(xb,x0).mean()*255*255:.1f} (q={1-_mse01(xb,x0).mean().item():.4f}) "
                  f"L_Rec {lrec.mean():.4f}")

    if probe:
        print(f"  [PROBE n={n_limit}] not saving full block")
        return "probe"
    fn = f"/out/attack_{tag or direction}_{src_lo}.npy"
    np.save(fn, result)
    out_vol.commit()
    return fn


def _soft_zq(tok, h, soft, hard):
    """STE quantized latent (B,256,16,16): forward=hard codebook, backward=soft."""
    import torch
    cb = tok.quantize.embedding.weight                    # (1024, 256)
    B = h.shape[0]
    zq_soft = (soft @ cb).reshape(B, 16, 16, 256).permute(0, 3, 1, 2)
    zq_hard = tok.quantize.get_codebook_entry(hard)
    return zq_hard + (zq_soft - zq_soft.detach())


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def attack_g(direction: str, steps: int = 300, lr: float = 0.02, eps: float = 0.12,
             mse_lambda: float = 1.0, temp: float = 0.7, batch: int = 30,
             target_lrec: float = 0.016, target_lq: float = 2.0,
             delta_lo: float = 30.0, delta_hi: float = 0.0,
             w_rec: float = 400.0, w_lq: float = 4.0, w_delta: float = 0.3,
             n_limit: int = 300, clf: int = 0, out_tag: str = "", cls_file: str = "",
             adaptive: int = 0):
    """G-> attack (src ids 600..899). direction 'gm' (->member) or 'gn' (->non-member).
    Raise Stage-1 L_Rec/L_Q to natural levels (defeat the generated filter); set
    Stage-2 Delta: gm keeps Delta>=delta_lo (member), gn pushes Delta<=delta_hi.
    Conditioning class source (priority): cls_file (path to a NEW /out .npy holding a
    (300,) class array, e.g. an ensemble true-class) -> clf=1 discriminative class ->
    RAR-argmax c*. cls_file lets us test a stronger true-class (ensemble) for gm.
    adaptive=1: per-image, images already at/above delta_lo skip the Stage-2 hold
    penalty (w_delta->0 for them) so they can spend the whole budget on Stage-1 L_A
    without the L_A<->Delta tug-of-war dragging their already-member Delta down.
    out_tag disambiguates parallel sweep outputs -> attack_{direction}_{out_tag}600.npy."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    if cls_file:
        cf = np.load(cls_file)
        assert cf.shape == (300,), f"cls_file must be (300,), got {cf.shape}"
        classes = torch.tensor(cf, device=dev)
    else:
        classes = torch.tensor((_read_clf() if clf else _read_cstar())[600:900], device=dev)
    result = np.empty((300, IMG, IMG, 3), np.uint8)
    diag = np.zeros((300, 3), np.float32)      # per-image [L_A, Delta, quality]
    probe = n_limit < 300

    for bi in range(0, n_limit, batch):
        cls = classes[bi:bi+batch]
        x0 = torch.from_numpy(refs[600+bi:600+bi+batch]).float().div(255).permute(0,3,1,2).to(dev)
        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        best = x0.clone(); best_score = torch.full((x0.shape[0],), -1e30, device=dev)
        with torch.no_grad():
            lr0, lq0, _ = _stage1_signals(tok, x0)
            s0, h0, _ = _encode_soft(tok, x0, temp=temp)
            d0, _, _ = _delta(rar, rar.embeddings(h0), s0, cls, h0, expected=False)
        # adaptive: per-image membership floor. Forcing a global delta_lo on a G
        # image whose baseline Delta is only ~15 is infeasible and just burns the
        # Stage-1 budget; instead let each image hold what it can (its own baseline
        # minus a small slack), floored at the member threshold (~14). Images with
        # large Delta headroom still hold the full delta_lo.
        if direction != "gn" and adaptive:
            delta_lo_vec = torch.clamp(torch.minimum(
                torch.full_like(d0, delta_lo), d0 - 5.0), min=15.0)
        else:
            delta_lo_vec = torch.full_like(d0, delta_lo)

        for step in range(steps):
            opt.zero_grad()
            xadv = torch.clamp(x0 + delta, 0, 1)
            h = tok.encoder(xadv)
            soft, hard = tok.quantize.get_soft_code(h, temp=temp)
            zq_ste = _soft_zq(tok, h, soft, hard)
            lq = _mse01(h, zq_ste)                                  # maximize toward target_lq
            rec = torch.clamp(tok.decoder(zq_ste), 0, 1)
            lrec = _mse01(xadv, rec)                                # maximize toward target_lrec
            emb = _ste_image_embeds(rar, soft, hard)
            d_exp, _, _ = _delta(rar, emb, soft, cls, hard, expected=True)
            mse = _mse01(xadv, x0)
            stage1 = w_rec * torch.relu(target_lrec - lrec) + w_lq * torch.relu(target_lq - lq)
            if direction == "gn":
                stage2 = w_delta * torch.relu(d_exp - delta_hi)    # push Delta down
            else:  # gm: keep Delta member-high (per-image floor when adaptive)
                stage2 = w_delta * torch.relu(delta_lo_vec - d_exp)
            loss = (stage1 + stage2 + mse_lambda * mse * SEQ).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
                xadv = torch.clamp(x0 + delta, 0, 1)
                lrec_h, lq_h, rho_h = _stage1_signals(tok, xadv)
                la_h = rho_h * lq_h
                s_h, hard_h, _ = _encode_soft(tok, xadv, temp=temp)
                d_h, _, _ = _delta(rar, rar.embeddings(hard_h), s_h, cls, hard_h, expected=False)
                cur_mse = _mse01(xadv, x0)
                s1ok = (lrec_h >= target_lrec*0.95) & (lq_h >= target_lq*0.95)
                s2ok = (d_h <= delta_hi) if direction == "gn" else (d_h >= delta_lo_vec)
                sat = s1ok & s2ok
                prog = (lrec_h/target_lrec).clamp(max=1) + (lq_h/target_lq).clamp(max=1)
                score = torch.where(sat, 10.0 - cur_mse*SEQ, prog - 0.001*cur_mse*SEQ)
                imp = score > best_score
                best[imp] = xadv[imp]; best_score[imp] = score[imp]
            if step % 60 == 0:
                print(f"  {direction}@{bi} step{step}: L_Rec {lrec_h.mean():.4f}->{target_lrec} "
                      f"L_Q {lq_h.mean():.3f} L_A {la_h.mean():.3f} Delta {d_h.mean():.1f} "
                      f"mse {cur_mse.mean()*255*255:.1f} sat {sat.float().mean():.2f}")

        with torch.no_grad():
            u8 = (best.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            result[bi:bi+batch] = u8
            lrb, lqb, rhob = _stage1_signals(tok, best)
            sb, hb, _ = _encode_soft(tok, best, temp=temp)
            db, _, _ = _delta(rar, rar.embeddings(hb), sb, cls, hb, expected=False)
            qb = 1 - _mse01(best, x0)
            diag[bi:bi+batch, 0] = (rhob*lqb).cpu().numpy()
            diag[bi:bi+batch, 1] = db.cpu().numpy()
            diag[bi:bi+batch, 2] = qb.cpu().numpy()
            print(f"  [done {direction}@{bi}] L_A {(rhob*lqb).mean():.2f} L_Rec {lrb.mean():.4f} "
                  f"L_Q {lqb.mean():.3f} Delta {d0.mean():.0f}->{db.mean():.0f} "
                  f"q={qb.mean().item():.4f}")

    if probe:
        print(f"  [PROBE n={n_limit}]"); return "probe"
    fn = f"/out/attack_{direction}_{out_tag}600.npy"
    np.save(fn, result)
    np.save(f"/out/diag_{direction}_{out_tag}600.npy", diag)
    out_vol.commit()
    return fn


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def attack_gm_preserve(steps: int = 300, lr: float = 0.02, eps: float = 0.10,
                       target_lrec: float = 0.014, w_rec: float = 300.0,
                       w_tok: float = 30.0, temp: float = 0.7, batch: int = 30,
                       n_limit: int = 300):
    """G->M without the L_A<->Delta conflict: keep the tokens fixed at t0 (so the
    membership Delta stays ~100 = member) while moving pixels off the decoder
    reconstruction decode(t0) to raise Stage-1 L_Rec to natural. Token-preserving,
    so no perturbation-driven Delta collapse. Saves attack_gm_600.npy."""
    import torch, numpy as np
    import torch.nn.functional as F
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    result = np.empty((300, IMG, IMG, 3), np.uint8)
    probe = n_limit < 300

    for bi in range(0, n_limit, batch):
        x0 = torch.from_numpy(refs[600+bi:600+bi+batch]).float().div(255).permute(0,3,1,2).to(dev)
        with torch.no_grad():
            h0 = tok.encoder(x0); _, t0, _ = tok.quantize(h0)          # (B,256) original tokens
            recon0 = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(t0)), 0, 1)  # decode(t0)
        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        best = x0.clone(); best_score = torch.full((x0.shape[0],), -1e30, device=dev)

        for step in range(steps):
            opt.zero_grad()
            xadv = torch.clamp(x0 + delta, 0, 1)
            h = tok.encoder(xadv)
            soft, hard = tok.quantize.get_soft_code(h, temp=temp)      # (B,256,K),(B,256)
            # keep tokens on t0: maximize soft prob mass on original tokens
            keep = -torch.log(soft.gather(-1, t0.unsqueeze(-1)).squeeze(-1) + 1e-8).mean(1)
            lrec = _mse01(xadv, recon0)                                # raise toward target
            loss = (w_rec * torch.relu(target_lrec - lrec) + w_tok * keep).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
                xadv = torch.clamp(x0 + delta, 0, 1)
                h = tok.encoder(xadv); _, hard = tok.quantize.get_soft_code(h, temp=temp)
                same = (hard == t0).float().mean(1)                   # token retention
                lrec_h = _mse01(xadv, torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hard)),0,1))
                # success: L_Rec natural AND tokens mostly preserved (Delta stays member)
                sat = (lrec_h >= target_lrec*0.9) & (same >= 0.85)
                q = 1 - _mse01(xadv, x0)
                score = torch.where(sat, 10.0 + q, (lrec_h/target_lrec).clamp(max=1) + same)
                imp = score > best_score
                best[imp] = xadv[imp]; best_score[imp] = score[imp]
            if step % 60 == 0:
                print(f"  gmp@{bi} step{step}: L_Rec {lrec_h.mean():.4f} tok_same {same.mean():.2%} "
                      f"q {q.mean():.4f} sat {sat.float().mean():.2f}")

        with torch.no_grad():
            result[bi:bi+batch] = (best.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            hb = tok.quantize(tok.encoder(best))[1]
            sb,_,_ = _encode_soft(tok, best, temp=temp)
            # Delta under RAR-argmax as a member sanity check
            db,_,_ = _delta(rar, rar.embeddings(hb), sb, torch.tensor(_read_cstar()[600+bi:600+bi+batch],device=dev), hb, expected=False)
            lrb = _mse01(best, torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hb)),0,1))
            print(f"  [done gmp@{bi}] L_Rec {lrb.mean():.4f} tok_same {(hb==t0).float().mean():.2%} "
                  f"Delta {db.mean():.0f} q {1-_mse01(best,x0).mean().item():.4f}")

    if probe:
        print(f"  [PROBE n={n_limit}]"); return "probe"
    np.save("/out/attack_gm_600.npy", result); out_vol.commit()
    return "attack_gm_600.npy"


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=1800)
def reconstruct_g():
    """A(x)=decode(encode(x)) for M and N sources -> the winning sub-69 ->G blocks."""
    import torch, numpy as np
    dev = "cuda"
    tok, _ = _load_models(dev)
    refs = _load_refs()
    out = {}
    for name, lo in [("M", 0), ("N", 300)]:
        res = np.empty((300, IMG, IMG, 3), np.uint8)
        for bi in range(0, 300, 50):
            x = torch.from_numpy(refs[lo+bi:lo+bi+50]).float().div(255).permute(0,3,1,2).to(dev)
            with torch.no_grad():
                _, hard, _ = _encode_soft(tok, x, temp=1.0)
                rec = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hard)), 0, 1)
            res[bi:bi+50] = (rec*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
        np.save(f"/out/recon_{name}.npy", res)
    out_vol.commit()
    return "recon done"


@app.function(volumes={"/out": out_vol}, timeout=600)
def assemble(mn_tag: str = "down", nm_tag: str = "up",
             gm_mode: str = "asis", gn_mode: str = "asis"):
    """Build the 1800-slot submission.npz from block arrays in /out + as-is sources.
    Returns the npz bytes."""
    import numpy as np, io
    # as-is reference sources (recompute identically to load_reference_images)
    from PIL import Image
    refs = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(f"/root/refs/img_{i:03d}.png") as im:
            refs[i] = np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    reconM = np.load("/out/recon_M.npy"); reconN = np.load("/out/recon_N.npy")
    mn = np.load(f"/out/attack_{mn_tag}_0.npy")       # M->N
    nm = np.load(f"/out/attack_{nm_tag}_300.npy")     # N->M
    def blk(mode, lo, tag):
        if mode == "asis":
            return refs[lo:lo+300]
        return np.load(f"/out/attack_{tag}_{lo}.npy")
    blocks = {
        ("M","N"): mn,
        ("M","G"): reconM,
        ("N","M"): nm,
        ("N","G"): reconN,
        ("G","M"): blk(gm_mode, 600, "gm"),
        ("G","N"): blk(gn_mode, 600, "gn"),
    }
    order = [("M","N"),("M","G"),("N","M"),("N","G"),("G","M"),("G","N")]
    out = np.empty((1800, IMG, IMG, 3), np.uint8)
    for i, k in enumerate(order):
        out[i*300:(i+1)*300] = blocks[k]
    names = np.array([f"{i:04d}" for i in range(1800)])
    buf = io.BytesIO()
    np.savez_compressed(buf, images=out, names=names)
    np.savez_compressed("/out/submission.npz", images=out, names=names)
    out_vol.commit()
    return buf.getvalue()


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def diag_blocks_jm(names: str = "attack_gn_600", src_lo: int = 600, temp: float = 0.7,
                   batch: int = 30):
    """NON-DESTRUCTIVE white-box scorer for existing /out block arrays. `names` is a
    comma-separated list of basenames (without .npy) of (300,256,256,3) uint8 blocks
    on /out. Computes per-image L_A (=rho*L_Q), Delta under the discriminative clf
    class and under RAR-argmax c*, and q=1-normMSE vs the SOURCE refs[src_lo:src_lo+300].
    Prints summary; returns nothing persisted unless the block lacks a diag (never
    overwrites)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    clf = _read_clf()[src_lo:src_lo+300]
    cstar = _read_cstar()[src_lo:src_lo+300]
    src = torch.from_numpy(refs[src_lo:src_lo+300]).float().div(255).permute(0,3,1,2).to(dev)
    results = {}
    for name in names.split(","):
        name = name.strip()
        arr = np.load(f"/out/{name}.npy")
        assert arr.shape == (300, IMG, IMG, 3), f"{name}: {arr.shape}"
        n = 300
        la = np.zeros(n); dcl = np.zeros(n); dcs = np.zeros(n); q = np.zeros(n); lrec = np.zeros(n)
        with torch.no_grad():
            for i in range(0, n, batch):
                j = min(i+batch, n)
                x = torch.from_numpy(arr[i:j]).float().div(255).permute(0,3,1,2).to(dev)
                lr, lqv, rho = _stage1_signals(tok, x)
                la[i:j] = (rho*lqv).cpu().numpy(); lrec[i:j] = lr.cpu().numpy()
                _, hard, _ = _encode_soft(tok, x, temp=temp)
                emb = rar.embeddings(hard)
                cc = torch.tensor(clf[i:j], device=dev)
                cs = torch.tensor(cstar[i:j], device=dev)
                dclt, _, _ = _delta(rar, emb, None, cc, hard, expected=False)
                dcst, _, _ = _delta(rar, emb, None, cs, hard, expected=False)
                dcl[i:j] = dclt.cpu().numpy(); dcs[i:j] = dcst.cpu().numpy()
                q[i:j] = (1 - _mse01(x, src[i:j])).cpu().numpy()
        results[name] = dict(la=la, dcl=dcl, dcs=dcs, q=q, lrec=lrec)
        print(f"[{name}] L_A mean {la.mean():.3f} med {np.median(la):.3f} | "
              f"L_Rec med {np.median(lrec):.4f} | "
              f"Delta_clf mean {dcl.mean():.2f} med {np.median(dcl):.2f} | "
              f"Delta_c* mean {dcs.mean():.2f} med {np.median(dcs):.2f} | "
              f"q mean {q.mean():.4f} | frac dclf<13.8 {(dcl<13.78).mean():.2%} "
              f"frac dclf<-1.4 {(dcl<-1.39).mean():.2%}")
    return {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in results.items()}


# 5-model ensemble true-class for N->M max flip. Extends ENS_MODELS with two more
# strong, architecturally-diverse ImageNet classifiers so a wrong RAR-conditioning
# class (the main N->M failure cause) is corrected on more images.
ENS5_MODELS = [
    "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",           # ~90.0
    "beit_large_patch16_512.in22k_ft_in22k_in1k",               # ~88.6
    "convnext_large.fb_in22k_ft_in1k",                          # ~87.5
    "beitv2_large_patch16_224.in1k_ft_in22k_in1k",              # ~88.4
    "swinv2_large_window12to24_192to384.ms_in22k_ft_in1k",      # ~87.1
]


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=5400)
def predict_classes_ens5(idx_lo: int = 300, idx_hi: int = 600,
                         out_name: str = "clf_ens5_300_600_nmmax",
                         models: str = ""):
    """5-classifier ensemble ImageNet top-1 for refs [idx_lo,idx_hi): majority vote,
    ties -> most accurate (earliest listed) model. NEW file /out/{out_name}.npy plus
    per-model preds. `models` = optional comma-separated timm names (default ENS5)."""
    import torch, numpy as np, timm
    import torch.nn.functional as F
    dev = "cuda"
    mlist = [m.strip() for m in models.split(",") if m.strip()] or ENS5_MODELS
    n = idx_hi - idx_lo
    refs = _load_refs()
    per = np.zeros((len(mlist), n), np.int64)
    for mi, mname in enumerate(mlist):
        model = timm.create_model(mname, pretrained=True).to(dev).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        sz = cfg["input_size"][-1]
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        with torch.no_grad():
            for i in range(idx_lo, idx_hi, 25):
                j = min(i + 25, idx_hi)
                x = torch.from_numpy(refs[i:j]).float().div(255).permute(0, 3, 1, 2).to(dev)
                x = F.interpolate(x, size=(sz, sz), mode="bicubic", align_corners=False)
                x = (x - mean) / std
                per[mi, i - idx_lo:j - idx_lo] = model(x).argmax(1).cpu().numpy()
        print(f"[{mname}] in{sz} done; sample {per[mi, :8].tolist()}")
        del model; torch.cuda.empty_cache()
    ens = np.zeros(n, np.int64)
    for k in range(n):
        votes = per[:, k]
        vals, cnts = np.unique(votes, return_counts=True)
        mx = cnts.max(); cand = set(vals[cnts == mx].tolist())
        for mi in range(len(mlist)):
            if int(per[mi, k]) in cand:
                ens[k] = int(per[mi, k]); break
    np.save(f"/out/{out_name}.npy", ens)
    np.save(f"/out/{out_name}_permodel.npy", per)
    out_vol.commit()
    for mi, mname in enumerate(mlist):
        print(f"  ens5 vs {mname.split('.')[0]}: {(ens == per[mi]).mean():.1%} agree")
    unan = np.all(per == per[0], axis=0)
    print(f"  all-5-agree {unan.mean():.1%}; ens5 differs from EVA-02 on {(ens != per[0]).sum()}/{n}")
    # compare vs existing 3-clf ensemble if present
    try:
        e3 = np.load("/out/clf_ens_300_600.npy")
        print(f"  ens5 differs from 3-clf ens on {(ens != e3).sum()}/{n} imgs")
    except Exception as e:
        print(f"  (no 3-clf ens to compare: {e})")
    return ens.tolist()


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def diag_nm(names: str, cls_files: str = "", src_lo: int = 300, temp: float = 0.7,
            batch: int = 30, thr: float = 13.78):
    """N->M diagnostic: for each block basename in `names` (on /out, (300,256,256,3)
    uint8), compute per-image HARD Delta under each class source in `cls_files`
    (comma-separated: '' means the 3-clf ens clf_ens_300_600; a path to a (300,) .npy;
    or 'clf'/'cstar'), plus L_Rec and q=1-normMSE vs source refs[src_lo:src_lo+300].
    Reports fraction with Delta<thr (marginal/failing) per (block,class). Persists
    per-image arrays to /out/diagnm_<block>.npz. Non-destructive."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    src = torch.from_numpy(refs[src_lo:src_lo + 300]).float().div(255).permute(0, 3, 1, 2).to(dev)

    def load_cls(spec):
        spec = spec.strip()
        if spec == "" or spec == "ens3":
            return np.load("/out/clf_ens_300_600.npy"), "ens3"
        if spec == "clf":
            return _read_clf()[src_lo:src_lo + 300], "clf"
        if spec == "cstar":
            return _read_cstar()[src_lo:src_lo + 300], "cstar"
        arr = np.load(spec if spec.startswith("/") else f"/out/{spec}")
        assert arr.shape == (300,), f"{spec}: {arr.shape}"
        return arr, spec.split("/")[-1].replace(".npy", "")

    cls_specs = [c for c in (cls_files.split(",") if cls_files else [""])]
    clsmap = {tag: torch.tensor(a, device=dev) for a, tag in (load_cls(c) for c in cls_specs)}
    out = {}
    for name in names.split(","):
        name = name.strip()
        arr = np.load(f"/out/{name}.npy")
        assert arr.shape == (300, IMG, IMG, 3), f"{name}: {arr.shape}"
        n = 300
        deltas = {t: np.zeros(n) for t in clsmap}
        lrec = np.zeros(n); q = np.zeros(n)
        with torch.no_grad():
            for i in range(0, n, batch):
                j = min(i + batch, n)
                x = torch.from_numpy(arr[i:j]).float().div(255).permute(0, 3, 1, 2).to(dev)
                _, hard, _ = _encode_soft(tok, x, temp=temp)
                emb = rar.embeddings(hard)
                for t, cls in clsmap.items():
                    d, _, _ = _delta(rar, emb, None, cls[i:j], hard, expected=False)
                    deltas[t][i:j] = d.cpu().numpy()
                rec = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(hard)), 0, 1)
                lrec[i:j] = _mse01(x, rec).cpu().numpy()
                q[i:j] = (1 - _mse01(x, src[i:j])).cpu().numpy()
        print(f"[{name}] L_Rec med {np.median(lrec):.4f} q mean {q.mean():.4f}")
        for t in clsmap:
            d = deltas[t]
            print(f"   Delta[{t}]: mean {d.mean():.2f} med {np.median(d):.2f} "
                  f"min {d.min():.2f} | frac<thr({thr}) {(d < thr).mean():.2%} "
                  f"frac<{thr-15:.0f} {(d < thr-15).mean():.2%}")
        np.savez(f"/out/diagnm_{name}.npz", lrec=lrec, q=q,
                 **{f"delta_{t}": deltas[t] for t in clsmap})
        out[name] = {"lrec": lrec.tolist(), "q": q.tolist(),
                     **{t: deltas[t].tolist() for t in clsmap}}
    out_vol.commit()
    return out


@app.local_entrypoint()
def main():
    print("Run pieces with:  modal run modal_attack.py::verify")
    print("  modal run modal_attack.py::predict_classes --idx-lo 0 --idx-hi 300")
    print("  modal run modal_attack.py::calibrate")
    print("Full pipeline is driven from pipeline.py")
