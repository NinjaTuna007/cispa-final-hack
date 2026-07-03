"""Gradient-inversion attack on ViT models 9 & 11 (Geiping/Inverting-Gradients
style: cosine grad-matching + TV prior), run on the SYNTHETIC replica so we have
ground truth. We give the attack the TRUE labels — a generous upper bound; if it
fails even with known labels + cleaner-than-real synthetic gradients, real is
strictly worse.

Usage: .venv/bin/python vit_attack/attack.py <model> <batch> <iters>
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib, vit_attack as va

DEV = vlib.DEV


def tv(x):
    return (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + \
           (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def invert(i, faces, labels, iters=300, lr=0.1, tvw=1e-2, face_init=None,
           log_every=50):
    """Cosine grad-matching over the input batch on the replica. Returns
    (recon (B,3,64,64), history of Hungarian SSIM vs true faces)."""
    cfg = va.vit_config(i)
    B = faces.shape[0]
    faces = faces.to(DEV)
    labels = labels.to(DEV)
    sd = {k: v.float().to(DEV) for k, v in vlib.lib.state(i).items()}

    # target gradient (real forward+backward on the true faces)
    sdg = {k: v.clone().requires_grad_(True) for k, v in sd.items()}
    loss = F.cross_entropy(va.vit_forward(faces, sdg, cfg), labels)
    keys = [k for k in sdg]
    tgt = [g.detach() if g is not None else None for g in
           torch.autograd.grad(loss, [sdg[k] for k in keys], allow_unused=True)]
    tk = [k for k, g in zip(keys, tgt) if g is not None]
    tg = [g for g in tgt if g is not None]
    tgn = torch.sqrt(sum((g * g).sum() for g in tg))

    if face_init is not None:
        x = face_init.clone().to(DEV)
    else:
        x = torch.rand(B, 3, 64, 64, device=DEV)
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    hist = []
    init_ssim = vlib.hungarian_ssim(x.detach().cpu(), faces.cpu())[0]
    for it in range(iters):
        opt.zero_grad()
        sd2 = {k: v.clone().requires_grad_(True) for k, v in sd.items()}
        cl = F.cross_entropy(va.vit_forward(x, sd2, cfg), labels)
        g = torch.autograd.grad(cl, [sd2[k] for k in tk], create_graph=True)
        num = sum((gi * ti).sum() for gi, ti in zip(g, tg))
        gn = torch.sqrt(sum((gi * gi).sum() for gi in g))
        rec = 1 - num / (gn * tgn)
        (rec + tvw * tv(x)).backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        if (it + 1) % log_every == 0 or it == iters - 1:
            s = vlib.hungarian_ssim(x.detach().cpu(), faces.cpu())[0]
            hist.append((it + 1, float(rec.item()), float(s)))
            print(f"    it{it+1:4d} cos-rec={rec.item():.4f} "
                  f"Hung-SSIM={s:.4f}", flush=True)
    return x.detach().cpu(), init_ssim, hist


if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    torch.manual_seed(0)
    allf = vlib.facebank("test")
    faces = allf[:B]
    labels = torch.randint(0, 200, (B,))
    # face-init from DIFFERENT faces (fair: prior is "a face", not "the face")
    finit = allf[1000:1000 + B].clone()
    t0 = time.time()
    print(f"model{i} B={B} iters={iters} face-init")
    rec, init_s, hist = invert(i, faces, labels, iters=iters, face_init=finit)
    print(f"  init Hung-SSIM={init_s:.4f}  final={hist[-1][2]:.4f}  "
          f"floor=0.445  ({time.time()-t0:.0f}s)")
