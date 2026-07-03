"""Stream A -- optimization refinement (Inverting Gradients / Geiping et al.).

Seeds x from the analytic candidate (optionally TV-denoised) and refines it by
minimizing  (1 - cos(flat grad_theta L(x, y), G)) + alpha * TV(x)  with Adam,
where G is the observed gradient and y are labels (known in the synthetic replica;
recovered via iDLG for the real attack).

VERDICT after offline validation on the calibrated synthetic replica (models 1
MLP and 6 CNN, >=3 seeds): DROP. Gradient matching does not beat analytic+TV.
- The analytic trap-neuron attack already inverts the attackable-layer gradient
  near-exactly; the residual error is *collision noise* that is itself gradient-
  consistent, so pushing cos higher does not recover structure.
- Model 6: refinement drives cos 0.60 -> 0.91 (matching succeeds!) yet SSIM
  DROPS 0.380 -> 0.333. The grad-match objective is anti-correlated with SSIM.
- Model 1: SSIM is flat (+0.003, within seed noise) even with TRUE labels.
- This holds even in the best case (true labels supplied); label recovery on the
  real attack can only be worse.

Kept as a reusable, documented negative result + the machinery to reproduce it.
Run:  ../.venv/bin/python optim_refine.py 1 16     # model, batch size
"""
import sys, time
import numpy as np
import torch
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle
import lib
import replica


# --------------------------------------------------------------------- utilities
def tv_img(x):
    """Anisotropic TV of a batch (n,3,H,W)."""
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return dh + dw


def _flat(gdict, keys):
    return torch.cat([gdict[k].reshape(-1) for k in keys])


def recover_labels_idlg(gdict, fam, n):
    """iDLG label recovery from the last layer's weight-gradient. The rows of the
    final-layer weight gradient whose row-sum is most negative correspond to the
    true classes present in the batch. Returns n labels (with multiplicity by
    magnitude). For batches this is only approximate."""
    wkey = "net.5.weight" if fam == "mlp" else "head.weight"
    rowsum = gdict[wkey].sum(dim=1)          # (num_classes,)
    # most-negative rows are the present classes; take the n smallest.
    return rowsum.argsort()[:n]


def tv_seed(cand, conf, n, w=0.2):
    sel = cand[conf.argsort(descending=True)[:n]].clamp(0, 1)
    out = np.stack([denoise_tv_chambolle(im.numpy().transpose(1, 2, 0),
                    weight=w, channel_axis=2) for im in sel])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


# --------------------------------------------------------------------- refinement
def refine(i, seed_imgs, gdict, labels, iters=100, lr=0.01, alpha=0.3,
           layers=None, faces=None):
    """Refine `seed_imgs` (n,3,64,64 in [0,1]) to match gradient `gdict` of model
    i under labels `labels`. Returns refined images in [0,1]. If `faces` given,
    also returns an SSIM trajectory for diagnostics."""
    sd = {k: v.float() for k, v in lib.state(i).items()}
    gd = lib.grads(i)
    fam, act, fs = gd["family"], gd["activation"], gd["feature_shape"]
    if layers is None:
        layers = [k for k in gdict if gdict[k] is not None]
    Gn = _flat(gdict, layers)
    Gn = Gn / (Gn.norm() + 1e-12)

    z = torch.logit(seed_imgs.clamp(1e-3, 1 - 1e-3)).clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    traj = []
    for it in range(iters):
        opt.zero_grad()
        X = torch.sigmoid(z)
        pmap = {k: sd[k].clone().requires_grad_(True) for k in sd}
        logits = (replica.forward_mlp(X, pmap, act) if fam == "mlp"
                  else replica.forward_cnn(X, pmap, act, fs))
        grads = torch.autograd.grad(F.cross_entropy(logits, labels),
                                    [pmap[k] for k in layers], create_graph=True)
        g = torch.cat([gg.reshape(-1) for gg in grads])
        cos = (g * Gn).sum() / (g.norm() + 1e-12)
        ((1 - cos) + alpha * tv_img(X)).backward()
        opt.step()
        if faces is not None and (it % 20 == 0 or it == iters - 1):
            traj.append((it, cos.item(),
                         float(replica.hungarian_ssim(
                             torch.sigmoid(z).detach().clamp(0, 1), faces)[0])))
    return torch.sigmoid(z).detach().clamp(0, 1), traj


def produce_fn(seed_w=0.2, iters=60, lr=0.01, alpha=0.3, layers=None):
    """Harness-compatible produce_fn: TV-seed then gradient-refine. Labels are
    recovered via iDLG (the real-attack path). NOTE: validated as DROP -- kept
    only to let the orchestrator re-measure if desired."""
    def f(cand, conf, gdict, faces, i):
        n = 128
        seed = tv_seed(cand, conf, n, seed_w)
        labels = recover_labels_idlg(gdict, lib.family(i), n)
        out, _ = refine(i, seed, gdict, labels, iters=iters, lr=lr,
                        alpha=alpha, layers=layers)
        return out
    return f


# ------------------------------------------------------------------------ self-test
if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    for seed in range(3):
        torch.manual_seed(seed)
        faces = torch.load("celeba64.pt")[:n]
        labels = torch.randint(0, 200, (n,))
        gdict, cand, conf = replica.make_synth(i, faces, labels, True, seed + 1)
        tvs = tv_seed(cand, conf, n, 0.2)
        base = float(replica.hungarian_ssim(tvs, faces)[0])
        t0 = time.time()
        out, tr = refine(i, tvs, gdict, labels, iters=60, lr=0.01, alpha=0.3,
                         faces=faces)
        r = float(replica.hungarian_ssim(out, faces)[0])
        print(f"model{i} seed{seed} n={n}  tv-base={base:.4f}  refined={r:.4f}  "
              f"d={r-base:+.4f}  ({time.time()-t0:.1f}s)  "
              f"cos:{tr[0][1]:.2f}->{tr[-1][1]:.2f}")
