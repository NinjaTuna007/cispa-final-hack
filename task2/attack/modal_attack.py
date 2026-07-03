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

GPU = "H200"           # best-available; bump/downgrade here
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


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def predict_classes_ensemble(idx_lo: int = 0, idx_hi: int = 900):
    """Ensemble of strong ImageNet classifiers (avg softmax) for the most accurate
    true class -> best N->M conditioning. Overwrites clfc_/clft_."""
    import torch, numpy as np, timm
    import torch.nn.functional as F
    dev = "cuda"
    names = ["eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
             "eva_giant_patch14_336.clip_ft_in1k",
             "convnextv2_huge.fcmae_ft_in22k_in1k_384"]
    refs = _load_refs()
    probs_sum = torch.zeros(idx_hi-idx_lo, NCLASS, device=dev)
    for nm in names:
        try:
            model = timm.create_model(nm, pretrained=True).to(dev).eval()
        except Exception as e:
            print(f"skip {nm}: {e}"); continue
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
                probs_sum[i-idx_lo:j-idx_lo] += F.softmax(model(x).float(), dim=1)
        del model; torch.cuda.empty_cache()
        print(f"  added {nm} (in{sz})")
    tk = probs_sum.topk(5, dim=1).indices.cpu().numpy()
    np.save(f"/out/clfc_{idx_lo}_{idx_hi}.npy", tk[:,0].astype(np.int64))
    np.save(f"/out/clft_{idx_lo}_{idx_hi}.npy", tk.astype(np.int64))
    out_vol.commit()
    print(f"ensemble classes saved; sample top1 {tk[:8,0].tolist()}")
    return tk[:,0].tolist()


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
                 n_limit: int = 300, topk: int = 1, clf: int = 0):
    """STE-PGD attack. direction in {'up','down'} for Delta. Saves uint8 (300,256,256,3).
    Conditioning class source: clf=1 -> discriminative classifier class (true visual
    class, essential for N->M since RAR-argmax is only ~37% right on non-members);
    else RAR-argmax c* (topk>1 uses RAR top-k mean, deprecated - too diffuse).
    n_limit<300 => probe mode (process first n_limit imgs only, no full save)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    if clf:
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
             n_limit: int = 300, clf: int = 0, out_tag: str = ""):
    """G-> attack (src ids 600..899). direction 'gm' (->member) or 'gn' (->non-member).
    Raise Stage-1 L_Rec/L_Q to natural levels (defeat the generated filter); set
    Stage-2 Delta: gm keeps Delta>=delta_lo (member), gn pushes Delta<=delta_hi.
    clf=1 conditions Delta on the discriminative true class.
    out_tag disambiguates parallel sweep outputs -> attack_{direction}_{out_tag}600.npy."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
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
            else:  # gm: keep Delta member-high
                stage2 = w_delta * torch.relu(delta_lo - d_exp)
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
                s2ok = (d_h <= delta_hi) if direction == "gn" else (d_h >= delta_lo)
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


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def attack_g_residual(direction: str, mode: str = "self", alpha: float = 1.0,
                      out_tag: str = "", batch: int = 60, refine_steps: int = 0,
                      lr: float = 0.01, eps: float = 0.06, temp: float = 0.7,
                      delta_lo: float = 28.0, delta_hi: float = 0.0,
                      w_delta: float = 6.0, n_limit: int = 300):
    """G-> attack using a NATURAL reconstruction residual (the off-manifold signature
    real images actually carry) instead of an optimized adversarial perturbation —
    hypothesis: transfers better to the real Stage-1.
      mode='self': x' = x + alpha*(x - A(x))   (amplify the image's own residual)
      mode='bank': x' = x + alpha*r_real        (add a real M/N image's residual)
    direction 'gn' just injects (off-manifold lowers Delta -> non-member). 'gm' then
    runs refine_steps of PGD to pull Delta back up (member) while holding the residual.
    Saves attack_{direction}res_{out_tag}600.npy."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    classes = torch.tensor(_read_clf()[600:900], device=dev)
    result = np.empty((300, IMG, IMG, 3), np.uint8)
    # real residual bank (M and N images): r_i = x_i - A(x_i)
    if mode == "bank":
        rres = np.empty((600, 3, IMG, IMG), np.float32)
        for i in range(0, 600, 60):
            x = torch.from_numpy(refs[i:i+60]).float().div(255).permute(0,3,1,2).to(dev)
            with torch.no_grad():
                _, t0, _ = tok.quantize(tok.encoder(x))
                ax = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(t0)),0,1)
            rres[i:i+60] = (x-ax).cpu().numpy()
    for bi in range(0, n_limit, batch):
        x0 = torch.from_numpy(refs[600+bi:600+bi+batch]).float().div(255).permute(0,3,1,2).to(dev)
        cls = classes[bi:bi+batch]
        with torch.no_grad():
            _, t0, _ = tok.quantize(tok.encoder(x0))
            ax0 = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(t0)),0,1)
            if mode == "self":
                r = x0 - ax0
            else:
                idx = [(600+bi+k) % 600 for k in range(x0.shape[0])]
                r = torch.from_numpy(rres[idx]).to(dev)
            xadv = torch.clamp(x0 + alpha*r, 0, 1)
        if refine_steps > 0:
            # start from the natural residual, then nudge Delta: gm raises it
            # (keep member), gn lowers it (non-member) — while the residual keeps
            # the off-manifold structure that transfers to Stage-1.
            d0 = (xadv - x0).clone().detach()
            delta = d0.clone().requires_grad_(True)
            opt = torch.optim.Adam([delta], lr=lr)
            for _ in range(refine_steps):
                opt.zero_grad()
                xc = torch.clamp(x0+delta,0,1)
                soft, hard = tok.quantize.get_soft_code(tok.encoder(xc), temp=temp)
                emb = _ste_image_embeds(rar, soft, hard)
                d_exp,_,_ = _delta(rar, emb, soft, cls, hard, expected=True)
                if direction == "gm":
                    dloss = torch.relu(delta_lo - d_exp)
                else:  # gn: push Delta below delta_hi (non-member)
                    dloss = torch.relu(d_exp - delta_hi)
                # keep the residual structure: penalize drifting from d0
                anchor = ((delta - d0)**2).mean(dim=(1,2,3))
                loss = (w_delta*dloss + 40.0*anchor).mean()
                loss.backward(); opt.step()
            with torch.no_grad(): xadv = torch.clamp(x0+delta,0,1)
        with torch.no_grad():
            result[bi:bi+batch] = (xadv.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            lrec,lq,rho = _stage1_signals(tok, xadv)
            s,h,_ = _encode_soft(tok, xadv, temp=temp)
            d,_,_ = _delta(rar, rar.embeddings(h), s, cls, h, expected=False)
            print(f"  [{direction} {mode} a={alpha} @{bi}] L_A {(rho*lq).mean():.2f} "
                  f"L_Rec {lrec.mean():.4f} Delta {d.mean():.0f} q {1-_mse01(xadv,x0).mean().item():.4f}")
    if n_limit < 300:
        print("  [PROBE]"); return "probe"
    fn = f"/out/attack_{direction}res_{out_tag}600.npy"
    np.save(fn, result); out_vol.commit()
    return fn


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def attack_to_g(src_lo: int, steps: int = 200, lr: float = 0.01, eps: float = 0.10,
                target_lrec: float = 0.008, w_rec: float = 300.0, temp: float = 0.7,
                batch: int = 50, out_tag: str = "", n_limit: int = 300):
    """Higher-quality M->G / N->G: instead of the full reconstruction A(x) (q~0.984),
    find the on-manifold ('generated') point CLOSEST to x. Init at A(x), then pull
    toward x while a penalty keeps L_Rec <= target (stays generated). src_lo: 0=M, 300=N.
    Saves attack_toG_{out_tag}{src_lo}.npy (uint8 300x256x256x3)."""
    import torch, numpy as np
    dev = "cuda"
    tok, _ = _load_models(dev)
    refs = _load_refs()
    result = np.empty((300, IMG, IMG, 3), np.uint8)
    probe = n_limit < 300
    for bi in range(0, n_limit, batch):
        x0 = torch.from_numpy(refs[src_lo+bi:src_lo+bi+batch]).float().div(255).permute(0,3,1,2).to(dev)
        with torch.no_grad():
            _, t0, _ = tok.quantize(tok.encoder(x0))
            xr = torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(t0)), 0, 1)  # A(x0)
        xv = xr.clone().detach().requires_grad_(True)                # start on-manifold
        opt = torch.optim.Adam([xv], lr=lr)
        best = xr.clone(); best_q = 1 - _mse01(xr, x0)               # full-recon baseline
        for step in range(steps):
            opt.zero_grad()
            xc = torch.clamp(xv, 0, 1)
            h = tok.encoder(xc)
            soft, hard = tok.quantize.get_soft_code(h, temp=temp)
            zq = _soft_zq(tok, h, soft, hard)
            rec = torch.clamp(tok.decoder(zq), 0, 1)
            lrec = _mse01(xc, rec)
            mse = _mse01(xc, x0)
            loss = (mse + w_rec * torch.relu(lrec - target_lrec)).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                xc = torch.clamp(xv, 0, 1)
                lr_h, lq_h, rho_h = _stage1_signals(tok, xc)
                la_h = rho_h * lq_h
                q = 1 - _mse01(xc, x0)
                # accept only if still 'generated' (L_A low, near original G level ~2.2)
                gen = (la_h <= 2.6)
                imp = gen & (q > best_q)
                best[imp] = xc[imp]; best_q[imp] = q[imp]
            if step % 50 == 0:
                print(f"  toG@{src_lo}+{bi} step{step}: L_A {la_h.mean():.2f} L_Rec {lr_h.mean():.4f} "
                      f"q {q.mean():.4f} gen {gen.float().mean():.2f}")
        result[bi:bi+batch] = (best.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
        with torch.no_grad():
            lrb, lqb, rhob = _stage1_signals(tok, best)
            print(f"  [done toG@{src_lo}+{bi}] L_A {(rhob*lqb).mean():.2f} q {best_q.mean():.4f} "
                  f"(recon baseline q {(1-_mse01(xr,x0)).mean():.4f})")
    if probe:
        print(f"  [PROBE n={n_limit}]"); return "probe"
    np.save(f"/out/attack_toG_{out_tag}{src_lo}.npy", result); out_vol.commit()
    return f"attack_toG_{out_tag}{src_lo}.npy"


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


@app.local_entrypoint()
def main():
    print("Run pieces with:  modal run modal_attack.py::verify")
    print("  modal run modal_attack.py::predict_classes --idx-lo 0 --idx-hi 300")
    print("  modal run modal_attack.py::calibrate")
    print("Full pipeline is driven from pipeline.py")
