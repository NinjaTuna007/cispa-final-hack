"""
Task 2 (MGI) — G->M via PER-IMAGE ADAPTIVE natural self-residual.

Method (natural self-residual, the team-best G->M mechanism):
    A(x)   = decode(encode(x))                    (hard tokenizer reconstruction)
    x'(a)  = clip(x + a*(x - A(x)), 0, 1)          (amplify the image's OWN residual)
Amplifying the natural residual pushes x off the decoder manifold, so Stage-1
L_A rises to natural ("reads real") levels, WHILE the Stage-2 membership Delta
stays member-high. The current team best uses a UNIFORM a=2.0. This file sweeps a
per image and (locally, in select_gm_adaptive.py) picks the SMALLEST a that clears
a "reads-real" L_A threshold with Delta still member-high -> more images flipped
at equal-or-better quality (less residual = higher q where a smaller a suffices).

Self-contained: does NOT import / modify modal_attack.py. All outputs tagged
`gmadapt` and NEVER overwrite existing /out files. White-box does not perfectly
predict the real score; parent leaderboard-validates. The natural residual is
known to TRANSFER better than optimized attacks.

Run:
  modal run modal_gm_adaptive.py::sweep_gm            # full sweep + save blocks
  modal run modal_gm_adaptive.py::sweep_gm --n-limit 30   # probe (no save)
  modal run modal_gm_adaptive.py::fetch --fname gmadapt_sweep.npz
"""
import sys
import importlib.util
from pathlib import Path

import modal

APP_NAME = "mgi-gm-adaptive"
LOCAL_DIR = Path(__file__).resolve().parent
ONEDTOK = LOCAL_DIR.parent / "attack" / "onedtok"
DATASET = LOCAL_DIR.parent / "dataset" / "data"

GPU = "H200"          # torch 2.5.1 has no sm_100 kernels -> B200 fails; H200 is best usable
CODEBOOK = 1024
NCLASS = 1000
SEQ = 256
IMG = 256

weights_vol = modal.Volume.from_name("mgi-weights", create_if_missing=True)
out_vol = modal.Volume.from_name("mgi-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1", "torchvision==0.20.1", "numpy<2", "pillow",
        "omegaconf", "einops", "timm", "huggingface_hub", "requests",
    )
    .add_local_dir(str(ONEDTOK), "/root/onedtok", copy=True)
    .add_local_dir(str(DATASET), "/root/refs", copy=True)
)

app = modal.App(APP_NAME, image=image)


# --------------------------------------------------------------------------- #
# model / data loading (copied to stay parallel-safe; identical to modal_attack)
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
    from omegaconf import OmegaConf
    from modeling.rar import RAR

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
    rar.set_random_ratio(0)
    return tok, rar


def _load_refs():
    import numpy as np
    from PIL import Image
    arr = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(f"/root/refs/img_{i:03d}.png") as im:
            arr[i] = np.asarray(
                im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    return arr


def _mse01(a, b):
    return ((a - b) ** 2).mean(dim=(1, 2, 3))


def _recon(tok, x):
    """A(x) = decode(encode(x)) hard reconstruction, in [0,1]."""
    import torch
    h = tok.encoder(x)
    _, idx, _ = tok.quantize(h)
    return torch.clamp(tok.decoder(tok.quantize.get_codebook_entry(idx)), 0, 1)


def _stage1_signals(tok, x):
    """L_Rec = MSE(x,A(x)), L_Q = MSE(h,z_q), rho_Rec = L_Rec/MSE(A(x),A(A(x)));
    L_A = rho_Rec * L_Q (the Stage-1 generated filter). Generated -> LOW L_A."""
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


def _encode_hard(tok, x):
    import torch
    h = tok.encoder(x)
    _, idx, _ = tok.quantize(h)
    return idx


def _cond_ids(rar, classes):
    return classes + CODEBOOK + 1


def _null_ids(rar, B, device):
    import torch
    return torch.full((B,), rar.none_condition_id, device=device, dtype=torch.long)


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


def _delta_hard(rar, hard_ids, classes):
    """CPD Delta = logP(t|c) - logP(t|null), HARD tokens (matches detector). (B,)."""
    import torch
    import torch.nn.functional as F
    B = hard_ids.shape[0]
    dev = hard_ids.device
    emb = rar.embeddings(hard_ids)
    cond = _cond_ids(rar, classes)
    null = _null_ids(rar, B, dev)
    lc = _rar_logits_from_embeds(rar, emb, cond)[:, :SEQ]
    lu = _rar_logits_from_embeds(rar, emb, null)[:, :SEQ]
    lpc = F.log_softmax(lc, dim=-1)
    lpu = F.log_softmax(lu, dim=-1)
    idx = hard_ids.unsqueeze(-1)
    ll_c = lpc.gather(-1, idx).squeeze(-1).sum(1)
    ll_u = lpu.gather(-1, idx).squeeze(-1).sum(1)
    return ll_c - ll_u


def _read_npy_out(fname):
    import numpy as np
    return np.load(f"/out/{fname}")


# --------------------------------------------------------------------------- #
# adaptive-alpha sweep
# --------------------------------------------------------------------------- #
@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def sweep_gm(alphas: str = "0.0,1.4,1.6,1.8,2.0,2.2,2.4,2.6",
             cls_file: str = "clf_ens_600_900_gmbreak.npy",
             batch: int = 30):
    """Per-image natural self-residual sweep for G (refs 600-899).
    For each alpha: y = clip(x + a*(x-A(x)),0,1); save uint8 block
    /out/gmadapt_a{tag}.npy and record per-image L_A, Delta(hard, under cls_file
    class), L_Rec, q=1-normMSE vs original G. Also records the natural M/N L_A
    band (for the reads-real threshold calibration). Persists all diagnostics to
    /out/gmadapt_sweep.npz. a=0.0 == original G (baseline reference).
    NEVER overwrites existing files (gmadapt_* is a fresh namespace)."""
    import torch, numpy as np
    dev = "cuda"
    tok, rar = _load_models(dev)
    refs = _load_refs()
    alist = [float(a) for a in alphas.split(",")]

    # conditioning class for the membership Delta
    classes_np = _read_npy_out(cls_file)
    assert classes_np.shape == (300,), f"{cls_file}: {classes_np.shape}"
    classes = torch.tensor(classes_np, device=dev)

    # ----- natural M/N L_A band (calibration for "reads real") -----
    def band_la(lo):
        la = np.zeros(300)
        with torch.no_grad():
            for i in range(0, 300, batch):
                x = torch.from_numpy(refs[lo+i:lo+i+batch]).float().div(255).permute(0,3,1,2).to(dev)
                lr, lq, rho = _stage1_signals(tok, x)
                la[i:i+batch] = (rho*lq).cpu().numpy()
        return la
    nat_la_M = band_la(0)
    nat_la_N = band_la(300)
    print(f"natural L_A  M med {np.median(nat_la_M):.3f} (p10 {np.percentile(nat_la_M,10):.3f} "
          f"p25 {np.percentile(nat_la_M,25):.3f})  N med {np.median(nat_la_N):.3f} "
          f"(p10 {np.percentile(nat_la_N,10):.3f} p25 {np.percentile(nat_la_N,25):.3f})")

    # ----- G source + recon A(x) -----
    xg = torch.from_numpy(refs[600:900]).float().div(255).permute(0,3,1,2).to(dev)

    K = len(alist)
    la = np.zeros((300, K)); delta = np.zeros((300, K))
    lrec = np.zeros((300, K)); q = np.zeros((300, K))
    blocks = {}

    with torch.no_grad():
        for ai, a in enumerate(alist):
            u8 = np.empty((300, IMG, IMG, 3), np.uint8)
            for i in range(0, 300, batch):
                x0 = xg[i:i+batch]
                ax = _recon(tok, x0)
                y = torch.clamp(x0 + a * (x0 - ax), 0, 1)
                lr, lq, rho = _stage1_signals(tok, y)
                la[i:i+batch, ai] = (rho*lq).cpu().numpy()
                lrec[i:i+batch, ai] = lr.cpu().numpy()
                hy = _encode_hard(tok, y)
                d = _delta_hard(rar, hy, classes[i:i+batch])
                delta[i:i+batch, ai] = d.cpu().numpy()
                q[i:i+batch, ai] = (1 - _mse01(y, x0)).cpu().numpy()
                u8[i:i+batch] = (y*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            tag = f"{a:g}".replace(".", "p")
            fn = f"/out/gmadapt_a{tag}.npy"
            np.save(fn, u8)
            blocks[a] = fn
            print(f"  a={a:<4} L_A mean {la[:,ai].mean():.3f} med {np.median(la[:,ai]):.3f} | "
                  f"Delta mean {delta[:,ai].mean():.2f} med {np.median(delta[:,ai]):.2f} "
                  f"(>=30 {(delta[:,ai]>=30).mean():.0%}) | q {q[:,ai].mean():.4f} | saved {Path(fn).name}")

    np.savez("/out/gmadapt_sweep.npz", alphas=np.array(alist), la=la, delta=delta,
             lrec=lrec, q=q, nat_la_M=nat_la_M, nat_la_N=nat_la_N,
             classes=classes_np)
    out_vol.commit()

    # quick natural-threshold diagnostics
    for T in (np.percentile(np.r_[nat_la_M, nat_la_N], 10),
              np.percentile(np.r_[nat_la_M, nat_la_N], 25),
              float(np.median(np.r_[nat_la_M, nat_la_N]))):
        a20 = alist.index(2.0) if 2.0 in alist else None
        if a20 is not None:
            cleared = (la[:, a20] >= T).mean()
            print(f"  reads-real T={T:.3f}: a=2.0 clears {cleared:.0%} of G")
    print("saved /out/gmadapt_sweep.npz")
    return {"alphas": alist, "blocks": {str(k): v for k, v in blocks.items()}}


@app.function(volumes={"/out": out_vol}, timeout=600)
def fetch(fname: str):
    """Return raw bytes of /out/{fname}."""
    with open(f"/out/{fname}", "rb") as f:
        return f.read()
