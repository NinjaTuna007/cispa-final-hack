"""
G->N crack — NATURAL transforms that raise Stage-1 L_A (off decoder manifold =
reads "real"/non-generated) while LOWERING the Stage-2 CPD membership Delta
(atypical => non-member). Self-contained; does NOT touch attack/modal_attack.py.

Motivation (from the natural-residual lesson that broke G->M): transforms that
move an image in a NATURAL pixel direction transfer to the *real* hidden Stage-1
far better than adversarial PGD, which overfits the white-box RAR surrogate. For
G->N we additionally need the tokens to become ATYPICAL of the class c* so the
conditional log-likelihood advantage Delta = logP(t|c*) - logP(t|null) drops.

Natural transforms tried (no gradient optimization at all — pure pixel algebra):
  selfres  : x + a*(x - A(x))          amplify the image's OWN residual (baseline;
             sibling says this keeps Delta HIGH -> we confirm/quantify)
  crossres : x + a*(r_N)               inject a DIFFERENT real image's residual
             r_N = N_ref - A(N_ref): genuine off-manifold high-freq that belongs
             to another class -> raises L_A, lowers c*-typicality
  blendN   : (1-b)*x + b*N_ref         blend toward a real NON-MEMBER reference:
             natural pixels of a different class lower class-typicality (Delta
             down) and sit off the G decoder manifold (L_A up)
  blendrec : (1-b)*x + b*A(N_ref)      blend toward another image's *reconstruction*
             (on-manifold but wrong-class) — lowers Delta, gentler on L_A
  combo    : blendN then + a*selfres   stack a small blend with residual amplify

A(x) = decode(quantize(encode(x))) is the class-unconditional VQGAN autoencoder
(same as attack/modal_attack.py::_stage1_signals). N references = refs[300:600]
(real non-members). G sources = refs[600:900]. Output block = G->N slots.

Run e.g.:
  modal run compose/modal_gn_crack.py::gn_natural --mode blendN --param 0.15 --tag bN15
  modal run compose/modal_gn_crack.py::sweep         # runs a preset battery
  modal run compose/modal_gn_crack.py::compose_bestof --tags bN15,cR20,B  # per-img
Outputs on /out (mgi-out volume): attack_gncrack_<tag>600.npy (300,256,256,3)uint8
and diag_gncrack_<tag>600.npy (300,6): [L_A, Delta_c*, Delta_clf, q, L_Rec, jointOK].
"""
import sys
from pathlib import Path
import modal

APP_NAME = "mgi-gncrack"
LOCAL_DIR = Path(__file__).resolve().parent
ATTACK_DIR = LOCAL_DIR.parent / "attack"
ONEDTOK = ATTACK_DIR / "onedtok"
DATASET = LOCAL_DIR.parent / "dataset" / "data"

GPU = "H200"
CODEBOOK = 1024
NCLASS = 1000
SEQ = 256
IMG = 256

weights_vol = modal.Volume.from_name("mgi-weights", create_if_missing=True)
out_vol = modal.Volume.from_name("mgi-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2", "pillow",
                 "omegaconf", "einops", "timm", "huggingface_hub", "requests")
    .add_local_dir(str(ONEDTOK), "/root/onedtok", copy=True)
    .add_local_dir(str(DATASET), "/root/refs", copy=True)
)
app = modal.App(APP_NAME, image=image)


# ---- model / data (faithful copies of modal_attack helpers) --------------- #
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
    mg = importlib.util.module_from_spec(spec); spec.loader.exec_module(mg)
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
        logits = rar.lm_head(x)
    return logits.float()


def _cond_ids(rar, classes):
    return classes + CODEBOOK + 1


def _null_ids(rar, B, device):
    import torch
    return torch.full((B,), rar.none_condition_id, device=device, dtype=torch.long)


def _delta(rar, image_embeds, classes, hard_ids):
    """HARD-token Delta = logP(t|c*) - logP(t|null), per sample (B,)."""
    import torch, torch.nn.functional as F
    B = image_embeds.shape[0]; dev = image_embeds.device
    lc = _rar_logits_from_embeds(rar, image_embeds, _cond_ids(rar, classes))[:, :SEQ]
    lu = _rar_logits_from_embeds(rar, image_embeds, _null_ids(rar, B, dev))[:, :SEQ]
    lpc = F.log_softmax(lc, dim=-1); lpu = F.log_softmax(lu, dim=-1)
    idx = hard_ids.unsqueeze(-1)
    ll_c = lpc.gather(-1, idx).squeeze(-1).sum(1)
    ll_u = lpu.gather(-1, idx).squeeze(-1).sum(1)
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


def _recon(tok, x):
    """A(x) = decode(quantize(encode(x))), clamped to [0,1]."""
    import torch
    h = tok.encoder(x)
    _, idx, _ = tok.quantize(h)
    return torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx)), 0, 1)


def _read_cstar():
    import numpy as np, glob, os
    cstar = np.zeros(900, np.int64)
    for f in glob.glob("/out/cstar_*.npy"):
        lo = int(os.path.basename(f).split("_")[1]); a = np.load(f)
        cstar[lo:lo + len(a)] = a
    return cstar


def _read_clf():
    import numpy as np, glob, os
    arr = np.zeros(900, np.int64)
    for f in glob.glob("/out/clfc_*.npy"):
        lo = int(os.path.basename(f).split("_")[1]); a = np.load(f)
        arr[lo:lo + len(a)] = a
    return arr


# ---- natural transform builders (pure pixel algebra, no gradients) -------- #
def _build_block(tok, mode, param, dev, gsrc, nref, pair):
    """Return (300,3,256,256) float in [0,1]. gsrc/nref float tensors on dev.
    pair: (300,) long index into nref for each G image."""
    import torch
    n = gsrc.shape[0]
    out = torch.empty_like(gsrc)
    B = 30
    for i in range(0, n, B):
        g = gsrc[i:i + B]
        nr = nref[pair[i:i + B]]
        if mode == "selfres":
            x = g + param * (g - _recon(tok, g))
        elif mode == "crossres":
            rN = nr - _recon(tok, nr)
            x = g + param * rN
        elif mode == "blendN":
            x = (1 - param) * g + param * nr
        elif mode == "blendrec":
            x = (1 - param) * g + param * _recon(tok, nr)
        elif mode == "combo":
            b, a = param  # (blend beta, selfres alpha)
            xb = (1 - b) * g + b * nr
            x = xb + a * (xb - _recon(tok, xb))
        else:
            raise ValueError(mode)
        out[i:i + B] = torch.clamp(x, 0, 1)
    return out


def _score_block(tok, rar, block, gsrc, cstar_g, clf_g, dev, temp=0.7):
    """block,gsrc: (300,3,256,256). Returns dict of per-image arrays + prints."""
    import torch, numpy as np
    n = block.shape[0]; B = 30
    la = np.zeros(n); dcs = np.zeros(n); dcl = np.zeros(n); q = np.zeros(n); lrec = np.zeros(n)
    with torch.no_grad():
        for i in range(0, n, B):
            j = min(i + B, n)
            x = block[i:j]
            lr, lqv, rho = _stage1_signals(tok, x)
            la[i:j] = (rho * lqv).cpu().numpy(); lrec[i:j] = lr.cpu().numpy()
            _, hard, _ = _encode_soft(tok, x, temp=temp)
            emb = rar.embeddings(hard)
            dcs[i:j] = _delta(rar, emb, cstar_g[i:j], hard).cpu().numpy()
            dcl[i:j] = _delta(rar, emb, clf_g[i:j], hard).cpu().numpy()
            q[i:j] = (1 - _mse01(x, gsrc[i:j])).cpu().numpy()
    return dict(la=la, dcs=dcs, dcl=dcl, q=q, lrec=lrec)


def _summ(tag, s):
    import numpy as np
    la, dcs, dcl, q, lrec = s["la"], s["dcs"], s["dcl"], s["q"], s["lrec"]
    # joint whitebox flip proxy: real (L_A>5) AND non-member (Delta<13.8), under c*
    joint = ((dcs < 13.8) & (la > 5)).mean()
    print(f"[{tag}] L_A {la.mean():5.2f}(med {np.median(la):5.2f}) "
          f"Delta_c* {dcs.mean():7.2f}(med {np.median(dcs):7.2f}) "
          f"Delta_clf {dcl.mean():7.2f} q {q.mean():.4f} L_Rec {np.median(lrec):.4f} "
          f"| D<13.8 {(dcs<13.8).mean():5.1%} L_A>5 {(la>5).mean():5.1%} "
          f"JOINT {joint:5.1%}")
    return joint


# ---- entrypoints ---------------------------------------------------------- #
@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def gn_natural(mode: str = "blendN", param: float = 0.15, tag: str = "",
               pair: str = "aligned", temp: float = 0.7, n_limit: int = 300,
               save: int = 1):
    """Build + white-box score one natural G->N block. pair in {aligned,reversed,shift}."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    gsrc = torch.from_numpy(refs[600:900]).float().div(255).permute(0, 3, 1, 2).to(dev)
    nref = torch.from_numpy(refs[300:600]).float().div(255).permute(0, 3, 1, 2).to(dev)
    cstar_g = torch.tensor(_read_cstar()[600:900], device=dev)
    clf_g = torch.tensor(_read_clf()[600:900], device=dev)
    if pair == "aligned":
        pidx = torch.arange(300, device=dev)
    elif pair == "reversed":
        pidx = torch.arange(299, -1, -1, device=dev)
    elif pair == "shift":
        pidx = (torch.arange(300, device=dev) + 150) % 300
    else:
        raise ValueError(pair)
    tag = tag or f"{mode}{int(param*100)}"
    block = _build_block(tok, mode, param, dev, gsrc, nref, pidx)
    s = _score_block(tok, rar, block[:n_limit], gsrc[:n_limit], cstar_g[:n_limit],
                     clf_g[:n_limit], dev, temp)
    _summ(tag, s)
    if save and n_limit >= 300:
        u8 = (block.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        np.save(f"/out/attack_gncrack_{tag}600.npy", u8)
        diag = np.stack([s["la"], s["dcs"], s["dcl"], s["q"], s["lrec"],
                         ((s["dcs"] < 13.8) & (s["la"] > 5)).astype(np.float32)], 1)
        np.save(f"/out/diag_gncrack_{tag}600.npy", diag.astype(np.float32))
        out_vol.commit()
        print(f"  saved attack_gncrack_{tag}600.npy")
    return tag


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def sweep(temp: float = 0.7):
    """Preset battery of natural transforms, probe-scored on all 300 (saved)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    gsrc = torch.from_numpy(refs[600:900]).float().div(255).permute(0, 3, 1, 2).to(dev)
    nref = torch.from_numpy(refs[300:600]).float().div(255).permute(0, 3, 1, 2).to(dev)
    cstar_g = torch.tensor(_read_cstar()[600:900], device=dev)
    clf_g = torch.tensor(_read_clf()[600:900], device=dev)
    aligned = torch.arange(300, device=dev)
    shift = (torch.arange(300, device=dev) + 150) % 300

    battery = [
        ("selfres", 1.0, aligned, "sr10"),
        ("selfres", 2.0, aligned, "sr20"),
        ("crossres", 1.5, aligned, "cR15"),
        ("crossres", 2.0, aligned, "cR20"),
        ("crossres", 3.0, aligned, "cR30"),
        ("crossres", 2.0, shift, "cR20s"),
        ("blendN", 0.10, aligned, "bN10"),
        ("blendN", 0.15, aligned, "bN15"),
        ("blendN", 0.20, aligned, "bN20"),
        ("blendN", 0.15, shift, "bN15s"),
        ("blendrec", 0.20, aligned, "bR20"),
        ("blendrec", 0.30, aligned, "bR30"),
        ("combo", (0.10, 1.0), aligned, "co10"),
        ("combo", (0.15, 1.5), aligned, "co15"),
    ]
    results = {}
    for mode, param, pidx, tag in battery:
        block = _build_block(tok, mode, param, dev, gsrc, nref, pidx)
        s = _score_block(tok, rar, block, gsrc, cstar_g, clf_g, dev, temp)
        j = _summ(tag, s)
        u8 = (block.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        np.save(f"/out/attack_gncrack_{tag}600.npy", u8)
        diag = np.stack([s["la"], s["dcs"], s["dcl"], s["q"], s["lrec"],
                         ((s["dcs"] < 13.8) & (s["la"] > 5)).astype(np.float32)], 1)
        np.save(f"/out/diag_gncrack_{tag}600.npy", diag.astype(np.float32))
        results[tag] = float(j)
    out_vol.commit()
    print("\n=== JOINT proxy ranking ===")
    for tag, j in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"  {tag:8s} {j:5.1%}")
    return results


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def compose_bestof(tags: str, out_tag: str = "bestof", temp: float = 0.7,
                   la_floor: float = 5.0):
    """Per-image best-of across candidate gncrack/gn blocks already on /out. For each
    of the 300 slots pick the candidate that is NON-member (min Delta_c*) subject to
    L_A>la_floor (real), tie-broken by higher q. Saves attack_gncrack_<out_tag>600.npy."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    gsrc = torch.from_numpy(refs[600:900]).float().div(255).permute(0, 3, 1, 2).to(dev)
    cstar_g = torch.tensor(_read_cstar()[600:900], device=dev)
    clf_g = torch.tensor(_read_clf()[600:900], device=dev)
    taglist = [t.strip() for t in tags.split(",") if t.strip()]
    blocks = {}; scores = {}
    for t in taglist:
        for cand in (f"/out/attack_gncrack_{t}600.npy", f"/out/attack_gn_{t}600.npy",
                     f"/out/attack_{t}_600.npy"):
            try:
                arr = np.load(cand); break
            except FileNotFoundError:
                arr = None
        if arr is None:
            print(f"  MISSING {t}, skip"); continue
        blk = torch.from_numpy(arr).float().div(255).permute(0, 3, 1, 2).to(dev)
        blocks[t] = blk
        scores[t] = _score_block(tok, rar, blk, gsrc, cstar_g, clf_g, dev, temp)
        _summ(t, scores[t])
    if not blocks:
        print("no blocks"); return {}
    taglist = list(blocks.keys())
    n = 300
    out = np.empty((n, IMG, IMG, 3), np.uint8)
    pick = np.empty(n, object)
    diag = np.zeros((n, 6), np.float32)
    for i in range(n):
        best_t, best_key = None, None
        for t in taglist:
            la = scores[t]["la"][i]; dcs = scores[t]["dcs"][i]; q = scores[t]["q"][i]
            real = la > la_floor
            # prefer real+non-member; key = (real, -Delta, q)
            key = (1 if real else 0, -dcs, q)
            if best_key is None or key > best_key:
                best_key, best_t = key, t
        out[i] = (blocks[best_t][i].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        pick[i] = best_t
        s = scores[best_t]
        diag[i] = [s["la"][i], s["dcs"][i], s["dcl"][i], s["q"][i], s["lrec"][i],
                   float((s["dcs"][i] < 13.8) and (s["la"][i] > 5))]
    joint = ((diag[:, 1] < 13.8) & (diag[:, 0] > 5)).mean()
    from collections import Counter
    print(f"\n[bestof {out_tag}] pick dist {dict(Counter(pick.tolist()))}")
    print(f"  L_A {diag[:,0].mean():.2f} Delta_c* {diag[:,1].mean():.2f} "
          f"q {diag[:,3].mean():.4f} JOINT {joint:.1%}")
    np.save(f"/out/attack_gncrack_{out_tag}600.npy", out)
    np.save(f"/out/diag_gncrack_{out_tag}600.npy", diag)
    out_vol.commit()
    return {"joint": float(joint)}


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def crossres_adaptive(out_tag: str = "cRadap", pair: str = "aligned",
                      la_target: float = 6.0, delta_target: float = 0.0,
                      alphas: str = "1.0,1.5,2.0,2.5,3.0,3.5,4.0", temp: float = 0.7):
    """Per-image MSE-efficient crossres: for each G image pick the SMALLEST residual
    gain alpha such that L_A>la_target (reads real) AND Delta_c*<delta_target
    (non-member); fallback = alpha with the lowest Delta among those clearing L_A;
    final fallback = largest alpha. Minimizes perturbation per image so DetectorScore
    stays high while (1-MSE) is as high as each image allows. Saves gncrack_<out_tag>."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    gsrc = torch.from_numpy(refs[600:900]).float().div(255).permute(0, 3, 1, 2).to(dev)
    nref = torch.from_numpy(refs[300:600]).float().div(255).permute(0, 3, 1, 2).to(dev)
    cstar_g = torch.tensor(_read_cstar()[600:900], device=dev)
    clf_g = torch.tensor(_read_clf()[600:900], device=dev)
    pidx = {"aligned": torch.arange(300, device=dev),
            "reversed": torch.arange(299, -1, -1, device=dev),
            "shift": (torch.arange(300, device=dev) + 150) % 300}[pair]
    agrid = [float(a) for a in alphas.split(",")]
    n = 300
    # precompute per-alpha per-image (L_A, Delta_c*, Delta_clf, q, block)
    LA = np.zeros((len(agrid), n)); DC = np.zeros((len(agrid), n))
    DL = np.zeros((len(agrid), n)); Q = np.zeros((len(agrid), n)); LR = np.zeros((len(agrid), n))
    blocks = torch.empty((len(agrid), n, 3, IMG, IMG), device="cpu")
    for k, a in enumerate(agrid):
        blk = _build_block(tok, "crossres", a, dev, gsrc, nref, pidx)
        s = _score_block(tok, rar, blk, gsrc, cstar_g, clf_g, dev, temp)
        LA[k] = s["la"]; DC[k] = s["dcs"]; DL[k] = s["dcl"]; Q[k] = s["q"]; LR[k] = s["lrec"]
        blocks[k] = blk.cpu()
        _summ(f"a={a}", s)
    out = np.empty((n, IMG, IMG, 3), np.uint8)
    diag = np.zeros((n, 6), np.float32)
    chosen_a = np.zeros(n)
    for i in range(n):
        la_ok = LA[:, i] > la_target
        both = la_ok & (DC[:, i] < delta_target)
        if both.any():
            k = int(np.where(both)[0][0])                    # smallest alpha clearing both
        elif la_ok.any():
            cand = np.where(la_ok)[0]
            k = int(cand[np.argmin(DC[cand, i])])            # lowest Delta among real
        else:
            k = len(agrid) - 1                               # max alpha
        chosen_a[i] = agrid[k]
        out[i] = (blocks[k, i].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        diag[i] = [LA[k, i], DC[k, i], DL[k, i], Q[k, i], LR[k, i],
                   float((DC[k, i] < 13.8) and (LA[k, i] > 5))]
    joint = ((diag[:, 1] < 13.8) & (diag[:, 0] > 5)).mean()
    from collections import Counter
    print(f"\n[crossres_adaptive {out_tag}] alpha dist {dict(sorted(Counter(chosen_a.tolist()).items()))}")
    print(f"  L_A {diag[:,0].mean():.2f} Delta_c* {diag[:,1].mean():.2f} "
          f"Delta_clf {diag[:,2].mean():.2f} q {diag[:,3].mean():.4f} JOINT {joint:.1%}")
    np.save(f"/out/attack_gncrack_{out_tag}600.npy", out)
    np.save(f"/out/diag_gncrack_{out_tag}600.npy", diag)
    out_vol.commit()
    return {"joint": float(joint), "q": float(diag[:, 3].mean())}


@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=1800)
def fetch(names: str):
    """Return dict of {name: npy bytes} for downloading blocks/diags to local."""
    import numpy as np, io
    out = {}
    for nm in names.split(","):
        nm = nm.strip()
        arr = np.load(f"/out/{nm}.npy")
        buf = io.BytesIO(); np.save(buf, arr); out[nm] = buf.getvalue()
    return out


@app.local_entrypoint()
def main():
    print("modal run compose/modal_gn_crack.py::sweep")
    print("modal run compose/modal_gn_crack.py::gn_natural --mode blendN --param 0.15")
    print("modal run compose/modal_gn_crack.py::compose_bestof --tags bN15,cR20,B")
