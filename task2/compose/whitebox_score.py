"""
Task 2 (MGI) — WHITE-BOX CANDIDATE SCORER for the golden-set composer.

Given a pool of candidate perturbed images per block, compute the DCB white-box
signals that estimate whether each candidate flips the hidden detector:

  Stage-1 (generated vs real):  L_Rec, L_Q, rho_Rec, L_A = rho_Rec * L_Q
        generated images sit LOW on L_A (decoder manifold); natural sit HIGH.
  Stage-2 (member vs non-member): Delta = logP_G(E(x)|c) - logP_G(E(x)|c_null)
        member HIGH, non-member LOW. Conditioning class c is the SOURCE image's
        class (perturbation is small): we score Delta under both the
        discriminative-classifier class (`delta_clf`, the detector-ground-truth
        proxy, essential for N->M) and RAR's argmax (`delta_cstar`).

These are exactly the signals attack/modal_attack.py optimizes and that have
been shown to transfer to the live detector. golden.py turns them into P_flip.

The signal helpers below MIRROR attack/modal_attack.py (the source of truth,
verified bit-exact there via `verify()`), replicated so this scorer is fully
self-contained and never collides with the attack driver.

Inputs (on the `mgi-compose` Modal volume, populated with `modal volume put`):
  /candidates/{MN,MG,NM,NG,GM,GN}/<config>.npy   (300,256,256,3) uint8
Conditioning classes (read from the shared `mgi-out` volume, already computed by
modal_attack.predict_classes / predict_classes_clf):
  clfc_*.npy  (discriminative top-1),  cstar_*.npy  (RAR argmax)
Outputs (written back to `mgi-compose:/scores`, fetched with `modal volume get`):
  /scores/{BLOCK}__<config>.npz  { lrec, lq, la, delta_clf, delta_cstar }
  /scores/calib_labelled.npz     { la, delta(=delta_clf), delta_cstar } over the 900 refs

Run:
  modal run compose/whitebox_score.py::calibrate_labelled     # thresholds from the labelled 900
  modal run compose/whitebox_score.py::score_candidates       # score every candidate in /candidates
"""
import sys
from pathlib import Path

import modal

APP_NAME = "mgi-compose"
LOCAL_DIR = Path(__file__).resolve().parent
ATTACK_DIR = LOCAL_DIR.parent / "attack"
ONEDTOK = ATTACK_DIR / "onedtok"
DATASET = LOCAL_DIR.parent / "dataset" / "data"

GPU = "B200"           # best-available; H200 also fine
CODEBOOK = 1024
NCLASS = 1000
SEQ = 256
IMG = 256

weights_vol = modal.Volume.from_name("mgi-weights", create_if_missing=True)
out_vol = modal.Volume.from_name("mgi-out", create_if_missing=True)       # clf/cstar classes
compose_vol = modal.Volume.from_name("mgi-compose", create_if_missing=True)  # candidates + scores

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2", "pillow",
                 "omegaconf", "einops", "timm", "huggingface_hub")
    .add_local_dir(str(ONEDTOK), "/root/onedtok", copy=True)
    .add_local_dir(str(DATASET), "/root/refs", copy=True)
)
app = modal.App(APP_NAME, image=image)

BLOCKS = [("MN", 0), ("MG", 0), ("NM", 300), ("NG", 300), ("GM", 600), ("GN", 600)]


# --------------------------------------------------------------------------- #
# signal helpers — MIRROR attack/modal_attack.py (source of truth)
# --------------------------------------------------------------------------- #
def _rar_config():
    from omegaconf import OmegaConf
    return OmegaConf.create({"model": {
        "vq_model": {"codebook_size": CODEBOOK, "token_size": 256,
                     "num_latent_tokens": 256, "finetune_decoder": False},
        "generator": {"hidden_size": 1280, "num_hidden_layers": 32,
                      "num_attention_heads": 16, "intermediate_size": 5120,
                      "dropout": 0.1, "attn_drop": 0.1, "class_label_dropout": 0.1,
                      "image_seq_len": SEQ, "condition_num_classes": NCLASS,
                      "use_checkpoint": False}}})


def _load_models(device):
    sys.path.insert(0, "/root/onedtok")
    import torch, importlib.util
    from omegaconf import OmegaConf
    from modeling.rar import RAR
    mgpath = "/root/onedtok/modeling/modules/maskgit_vqgan.py"
    spec = importlib.util.spec_from_file_location("maskgit_vqgan", mgpath)
    mg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mg)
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

    tok = Tok("/weights/maskgit-vqgan-imagenet-f16-256.bin").to(device).eval()
    rar = RAR(_rar_config())
    rar.load_state_dict(torch.load("/weights/rar_xl.bin", map_location="cpu"), strict=True)
    rar.eval().to(device)
    for p in rar.parameters():
        p.requires_grad_(False)
    rar.set_random_ratio(0)
    return tok, rar


def _load_refs():
    import numpy as np
    from PIL import Image
    arr = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(f"/root/refs/img_{i:03d}.png") as im:
            arr[i] = np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    return arr


def _encode_soft(tok, x, temp):
    h = tok.encoder(x)
    soft, hard = tok.quantize.get_soft_code(h, temp=temp)
    return soft, hard, h


def _rar_logits_from_embeds(rar, image_embeds, cond_ids):
    import torch
    B, S, D = image_embeds.shape
    cond_emb = rar.embeddings(cond_ids.view(B, 1))
    condition_token = cond_emb[:, 0]
    embeddings = torch.cat([cond_emb, image_embeds], dim=1)
    cls = rar.cls_token.expand(B, -1, -1)
    x = torch.cat([cls, embeddings], dim=1)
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
            x = blk(x, attn_mask=attn_mask, c=ctok)
        x = x[:, prefix - 1:]
        ctok2 = ctok[:, prefix - 1:]
        x = rar.adaln_before_head(x, ctok2)
        logits = rar.lm_head(x)
    return logits.float()


def _cond_ids(rar, classes):
    return classes + CODEBOOK + 1


def _null_ids(rar, B, device):
    import torch
    return torch.full((B,), rar.none_condition_id, device=device, dtype=torch.long)


def _delta_hard(rar, image_embeds, classes, hard_ids):
    """Delta = logP(t|c) - logP(t|null), hard targets, per sample (B,)."""
    import torch, torch.nn.functional as F
    B = image_embeds.shape[0]; dev = image_embeds.device
    lc = _rar_logits_from_embeds(rar, image_embeds, _cond_ids(rar, classes))[:, :SEQ]
    lu = _rar_logits_from_embeds(rar, image_embeds, _null_ids(rar, B, dev))[:, :SEQ]
    idx = hard_ids.unsqueeze(-1)
    ll_c = F.log_softmax(lc, -1).gather(-1, idx).squeeze(-1).sum(1)
    ll_u = F.log_softmax(lu, -1).gather(-1, idx).squeeze(-1).sum(1)
    return ll_c - ll_u


def _mse01(a, b):
    return ((a - b) ** 2).mean(dim=(1, 2, 3))


def _stage1_signals(tok, x):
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


def _read_classes(kind):
    """Concatenate clfc_*.npy (kind='clf') or cstar_*.npy (kind='cstar') from /out -> (900,)."""
    import numpy as np, glob, os
    pref = "clfc" if kind == "clf" else "cstar"
    out = np.zeros(900, np.int64)
    for f in glob.glob(f"/out/{pref}_*.npy"):
        lo = int(os.path.basename(f).split("_")[1])
        a = np.load(f); out[lo:lo + len(a)] = a
    return out


# --------------------------------------------------------------------------- #
# core: score a (N,256,256,3) uint8 array -> per-image signals
# --------------------------------------------------------------------------- #
def _score_array(tok, rar, imgs_u8, cls_clf, cls_cstar, temp=0.7, batch=30):
    import torch, numpy as np
    dev = "cuda"
    n = imgs_u8.shape[0]
    lrec = np.zeros(n); lq = np.zeros(n); la = np.zeros(n)
    d_clf = np.zeros(n); d_cstar = np.zeros(n)
    with torch.no_grad():
        for i in range(0, n, batch):
            j = min(i + batch, n)
            x = torch.from_numpy(imgs_u8[i:j]).float().div(255).permute(0, 3, 1, 2).to(dev)
            lr, lqv, rho = _stage1_signals(tok, x)
            lrec[i:j] = lr.cpu().numpy(); lq[i:j] = lqv.cpu().numpy()
            la[i:j] = (rho * lqv).cpu().numpy()
            _, hard, _ = _encode_soft(tok, x, temp=temp)
            emb = rar.embeddings(hard)
            cc = torch.tensor(cls_clf[i:j], device=dev)
            cs = torch.tensor(cls_cstar[i:j], device=dev)
            d_clf[i:j] = _delta_hard(rar, emb, cc, hard).cpu().numpy()
            d_cstar[i:j] = _delta_hard(rar, emb, cs, hard).cpu().numpy()
    return dict(lrec=lrec, lq=lq, la=la, delta_clf=d_clf, delta_cstar=d_cstar)


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol,
                                "/compose": compose_vol}, timeout=7200)
def score_candidates(temp: float = 0.7):
    """Score every /compose/candidates/{BLOCK}/*.npy -> /compose/scores/{BLOCK}__<name>.npz."""
    import numpy as np, glob, os
    dev = "cuda"
    tok, rar = _load_models(dev)
    clf = _read_classes("clf"); cstar = _read_classes("cstar")
    os.makedirs("/compose/scores", exist_ok=True)
    done = []
    for block, lo in BLOCKS:
        cls_clf = clf[lo:lo + 300]; cls_cstar = cstar[lo:lo + 300]
        for npy in sorted(glob.glob(f"/compose/candidates/{block}/*.npy")):
            name = os.path.basename(npy)[:-4]
            imgs = np.load(npy)
            assert imgs.shape == (300, IMG, IMG, 3), f"{npy}: {imgs.shape}"
            sig = _score_array(tok, rar, imgs, cls_clf, cls_cstar, temp=temp)
            outp = f"/compose/scores/{block}__{name}.npz"
            np.savez(outp, **sig)
            done.append(f"{block}/{name}")
            print(f"  scored {block}/{name}: L_A {sig['la'].mean():.2f} "
                  f"L_Rec {sig['lrec'].mean():.4f} d_clf {sig['delta_clf'].mean():.1f} "
                  f"d_cstar {sig['delta_cstar'].mean():.1f}")
    compose_vol.commit()
    print(f"scored {len(done)} candidate arrays")
    return done


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol,
                                "/compose": compose_vol}, timeout=3600)
def calibrate_labelled(temp: float = 0.7):
    """Compute L_A and Delta over the 900 labelled refs (under the clf class) ->
    /compose/scores/calib_labelled.npz, so golden.py can derive tau_g/thr_mn."""
    import numpy as np, os
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    clf = _read_classes("clf"); cstar = _read_classes("cstar")
    sig = _score_array(tok, rar, refs, clf, cstar, temp=temp)
    os.makedirs("/compose/scores", exist_ok=True)
    np.savez("/compose/scores/calib_labelled.npz",
             la=sig["la"], delta=sig["delta_clf"], delta_cstar=sig["delta_cstar"],
             lrec=sig["lrec"], lq=sig["lq"])
    compose_vol.commit()
    la, d = sig["la"], sig["delta_clf"]
    for nm, s in [("M", slice(0, 300)), ("N", slice(300, 600)), ("G", slice(600, 900))]:
        print(f"  {nm}: L_A med {np.median(la[s]):.2f}  Delta med {np.median(d[s]):.1f}")
    print(f"  derived tau_g ~ {0.5*(np.median(la[600:900])+np.median(la[:600])):.2f}  "
          f"thr_mn ~ {0.5*(np.median(d[:300])+np.median(d[300:600])):.2f}")
    return "ok"


@app.local_entrypoint()
def main():
    print("modal run compose/whitebox_score.py::calibrate_labelled")
    print("modal run compose/whitebox_score.py::score_candidates")
