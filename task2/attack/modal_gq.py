"""
Task 2 (MGI) — raise QUALITY (1-MSE) on the two `->G` blocks (M->G, N->G) while
keeping their ~100% flip to "generated".

Baseline (sub 69): submit A(x)=decode(encode(x)) (full tokenizer reconstruction).
Reads generated because Stage-1 L_Rec(A(x)) collapses (A(x) is already on the
decoder/codebook manifold, so re-encode->decode barely changes it). But it costs
q ~= 0.984 (MSE(A(x),x) ~= 0.0157).

Two cheaper ways to reach "generated" with LESS pixel change (higher q):
  1. blend_g : y = (1-a)*x + a*A(x)  for several a. Higher a -> closer to full
     recon (safer flip, lower q). We report Stage-1 L_Rec/L_A(y) vs the natural
     band (M/N originals) and the full-recon band (a=1) so the parent can judge
     how likely each still reads generated.
  2. pgd_g  : start from x, minimize an STE proxy of L_Rec (push onto the manifold)
     under an L-inf budget eps. Reaches low L_Rec with (possibly) less MSE than a
     full recon, and gives a different point on the quality<->flip curve.

Self-contained (does NOT import the shared modal_attack.py, which parallel agents
are editing). Same volumes; ALL outputs tagged `_jm` and never overwrite existing
files. White-box does NOT reliably predict the real flip — parent leaderboard-validates.

Run:
  modal run modal_gq.py::blend_g
  modal run modal_gq.py::pgd_g
"""
import sys
import importlib.util
from pathlib import Path

import modal

APP_NAME = "mgi-gq"
LOCAL_DIR = Path(__file__).resolve().parent
ONEDTOK = LOCAL_DIR / "onedtok"
DATASET = LOCAL_DIR.parent / "dataset" / "data"

GPU = "H200"   # B200 (sm_100) has no torch-2.5.1 kernel; H200 is the working config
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
# model / data loading (copied from modal_attack.py to stay parallel-safe)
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


def _load_tok(device):
    """Only the MaskGIT-VQGAN tokenizer is needed for ->G Stage-1 signals."""
    sys.path.insert(0, "/root/onedtok")
    import torch
    from omegaconf import OmegaConf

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

    return Tok("/weights/maskgit-vqgan-imagenet-f16-256.bin").to(device).eval()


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
    L_A = rho_Rec * L_Q (the Stage-1 generated filter). Generated -> LOW."""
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
    rho = lrec / ldbl
    return lrec, lq, rho


def _soft_zq(tok, h, soft, hard):
    """STE quantized latent (B,256,16,16): forward=hard codebook, backward=soft."""
    import torch
    cb = tok.quantize.embedding.weight                    # (1024, 256)
    B = h.shape[0]
    zq_soft = (soft @ cb).reshape(B, 16, 16, 256).permute(0, 3, 1, 2)
    zq_hard = tok.quantize.get_codebook_entry(hard)
    return zq_hard + (zq_soft - zq_soft.detach())


def _measure(tok, y, x0):
    """Return dict of mean Stage-1 signals + quality for block y vs originals x0.
    y, x0: (B,3,256,256) in [0,1]. Uses hard signals (matches detector)."""
    import numpy as np, torch
    with torch.no_grad():
        lrec, lq, rho = _stage1_signals(tok, y)
        la = rho * lq
        q = 1 - _mse01(y, x0)
    return {
        "lrec": lrec.cpu().numpy(), "lq": lq.cpu().numpy(),
        "la": la.cpu().numpy(), "q": q.cpu().numpy(),
    }


# --------------------------------------------------------------------------- #
# blend candidates
# --------------------------------------------------------------------------- #
@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=3600)
def blend_g(alphas: str = "0.5,0.7,0.85,1.0"):
    """y = (1-a)*x + a*A(x) for each a. For M (refs 0-299) and N (refs 300-599)
    save blocks /out/gq_mg_a{a}_jm.npy and gq_ng_a{a}_jm.npy (uint8 300x256x256x3),
    and report Stage-1 L_Rec/L_A(y) vs natural(x) and full-recon(a=1) bands."""
    import torch, numpy as np
    dev = "cuda"
    tok = _load_tok(dev)
    refs = _load_refs()
    alist = [float(a) for a in alphas.split(",")]

    report = {}
    for name, lo in [("mg", 0), ("ng", 300)]:
        x0 = torch.from_numpy(refs[lo:lo+300]).float().div(255).permute(0, 3, 1, 2).to(dev)
        # natural + full-recon reference bands
        with torch.no_grad():
            nat = _measure(tok, x0, x0)          # L_Rec(x) natural, q=1
            ax = torch.empty_like(x0)
            for bi in range(0, 300, 50):
                ax[bi:bi+50] = _recon(tok, x0[bi:bi+50])
        rec = _measure(tok, ax, x0)              # full-recon band (a=1)
        print(f"\n=== {name.upper()} ({'M' if name=='mg' else 'N'} refs {lo}-{lo+299}) ===")
        print(f"  NATURAL  x   : L_Rec {nat['lrec'].mean():.4f}  L_A {nat['la'].mean():.3f}  q 1.0000")
        print(f"  FULL-RECON A : L_Rec {rec['lrec'].mean():.4f}  L_A {rec['la'].mean():.3f}  q {rec['q'].mean():.4f}")
        report[name] = {"natural": {k: float(v.mean()) for k, v in nat.items()},
                        "recon_a1": {k: float(v.mean()) for k, v in rec.items()},
                        "alphas": {}}
        for a in alist:
            y = (1 - a) * x0 + a * ax
            m = _measure(tok, y, x0)
            tag = f"{a:g}".replace(".", "p")
            u8 = (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            fn = f"/out/gq_{name}_a{tag}_jm.npy"
            np.save(fn, u8)
            report[name]["alphas"][a] = {k: float(v.mean()) for k, v in m.items()}
            # how far L_Rec sits between recon(gen) and natural: 0=full recon, 1=natural
            frac = (m["lrec"].mean() - rec["lrec"].mean()) / (nat["lrec"].mean() - rec["lrec"].mean() + 1e-9)
            print(f"  a={a:<4} L_Rec {m['lrec'].mean():.4f}  L_Q {m['lq'].mean():.3f}  "
                  f"L_A {m['la'].mean():.3f}  q {m['q'].mean():.4f}  "
                  f"[L_Rec {frac*100:4.0f}% of the way natural->  saved {Path(fn).name}]")
    out_vol.commit()
    import json
    print("\nJSON:", json.dumps(report))
    return report


# --------------------------------------------------------------------------- #
# small-budget PGD toward generated (minimize STE L_Rec under an L-inf budget)
# --------------------------------------------------------------------------- #
@app.function(gpu=GPU, volumes={"/weights": weights_vol, "/out": out_vol}, timeout=7200)
def pgd_g(eps_list: str = "0.03,0.06,0.10", steps: int = 200, lr: float = 0.01,
          temp: float = 0.7, batch: int = 50, n_limit: int = 300,
          mse_lambda: float = 0.0):
    """Start from x, minimize L_Rec_ste = MSE(xadv, decode(soft_zq(enc(xadv)))) (push
    onto the manifold => reads generated) under L-inf budget eps. For each eps in
    eps_list, for M and N, save /out/gq_{mg,ng}_pgd_e{eps}_jm.npy and report the
    achieved L_Rec/L_A(y) vs natural & full-recon bands and q. mse_lambda>0 adds a
    soft pull toward the original (keeps more quality inside the eps ball)."""
    import torch, numpy as np
    dev = "cuda"
    tok = _load_tok(dev)
    refs = _load_refs()
    epslist = [float(e) for e in eps_list.split(",")]
    probe = n_limit < 300
    report = {}

    for name, lo in [("mg", 0), ("ng", 300)]:
        x0f = torch.from_numpy(refs[lo:lo+300]).float().div(255).permute(0, 3, 1, 2).to(dev)
        with torch.no_grad():
            nat = _measure(tok, x0f, x0f)
            axf = torch.empty_like(x0f)
            for bi in range(0, 300, 50):
                axf[bi:bi+50] = _recon(tok, x0f[bi:bi+50])
            rec = _measure(tok, axf, x0f)
        print(f"\n=== {name.upper()} PGD  NATURAL L_Rec {nat['lrec'].mean():.4f} "
              f"L_A {nat['la'].mean():.3f} | FULL-RECON L_Rec {rec['lrec'].mean():.4f} "
              f"L_A {rec['la'].mean():.3f} q {rec['q'].mean():.4f} ===")
        report[name] = {"natural": {k: float(v.mean()) for k, v in nat.items()},
                        "recon_a1": {k: float(v.mean()) for k, v in rec.items()},
                        "eps": {}}
        for eps in epslist:
            out = np.empty((300, IMG, IMG, 3), np.uint8)
            for bi in range(0, n_limit, batch):
                x0 = x0f[bi:bi+batch]
                delta = torch.zeros_like(x0, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=lr)
                best = x0.clone()
                best_lrec = torch.full((x0.shape[0],), 1e30, device=dev)
                for step in range(steps):
                    opt.zero_grad()
                    xadv = torch.clamp(x0 + delta, 0, 1)
                    h = tok.encoder(xadv)
                    soft, hard = tok.quantize.get_soft_code(h, temp=temp)
                    zq = _soft_zq(tok, h, soft, hard)
                    rec_ste = torch.clamp(tok.decoder(zq), 0, 1)
                    lrec_ste = _mse01(xadv, rec_ste)
                    loss = (lrec_ste + mse_lambda * _mse01(xadv, x0)).mean()
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        delta.clamp_(-eps, eps)
                        xadv = torch.clamp(x0 + delta, 0, 1)
                        lrec_h, _, _ = _stage1_signals(tok, xadv)
                        imp = lrec_h < best_lrec
                        best[imp] = xadv[imp]
                        best_lrec[imp] = lrec_h[imp]
                out[bi:bi+batch] = (best.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            yb = torch.from_numpy(out).float().div(255).permute(0, 3, 1, 2).to(dev)[:n_limit]
            m = _measure(tok, yb, x0f[:n_limit])
            frac = (m["lrec"].mean() - rec["lrec"].mean()) / (nat["lrec"].mean() - rec["lrec"].mean() + 1e-9)
            tag = f"{eps:g}".replace(".", "p")
            report[name]["eps"][eps] = {k: float(v.mean()) for k, v in m.items()}
            if not probe:
                fn = f"/out/gq_{name}_pgd_e{tag}_jm.npy"
                np.save(fn, out)
                saved = Path(fn).name
            else:
                saved = f"PROBE n={n_limit} (not saved)"
            print(f"  eps={eps:<5} L_Rec {m['lrec'].mean():.4f}  L_Q {m['lq'].mean():.3f}  "
                  f"L_A {m['la'].mean():.3f}  q {m['q'].mean():.4f}  "
                  f"[L_Rec {frac*100:4.0f}% natural]  {saved}")
    if not probe:
        out_vol.commit()
    import json
    print("\nJSON:", json.dumps(report))
    return report


# --------------------------------------------------------------------------- #
# fetch a saved block from the volume to local
# --------------------------------------------------------------------------- #
@app.function(volumes={"/out": out_vol}, timeout=600)
def fetch(fname: str):
    """Return raw bytes of /out/{fname} so the driver can save it locally."""
    with open(f"/out/{fname}", "rb") as f:
        return f.read()
