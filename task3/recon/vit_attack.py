"""Stream D — ViT models 9 and 11 (gradient inversion at batch=128).

Two deliverables:
  (1) A faithful ViT synthetic replica (forward pass reconstructed from the
      state_dict) so `eval_recon_vit` can score reconstructions offline, plus
      an optimization (grad-matching) attack attempt.
  (2) A measured comparison of FLOOR strategies (what image do we place in each
      of the 128 slots when no per-image structure is recoverable).

ViT arch (from state_dict):
  model 9 : dim=192, patch=8  -> 8x8=64 patches (+cls_token)=65 tokens, 6 blocks,
            token-pool (final `norm` on cls token) -> head
  model 11: dim=256, patch=16 -> 4x4=16 patches (no cls_token), 8 blocks,
            mean-pool -> `fc_norm` -> head

Both use GELU. Heads assumed head_dim=64 (timm default): 3 heads / 4 heads.
Pre-norm blocks:  x = x + attn(norm1(x));  x = x + mlp(norm2(x)).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import lib


# ----------------------------------------------------------------- architecture
def vit_config(i):
    sd = lib.state(i)
    dim = sd["patch_embed.proj.bias"].shape[0]
    patch = sd["patch_embed.proj.weight"].shape[2]
    depth = sum(1 for k in sd if k.endswith(".attn.qkv.weight"))
    has_cls = "cls_token" in sd
    pool = "token" if "norm.weight" in sd else "avg"
    return dict(dim=dim, patch=patch, depth=depth, has_cls=has_cls,
                pool=pool, heads=dim // 64, npatch=(64 // patch) ** 2)


def _ln(x, w, b, eps=1e-6):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def _attn(x, sd, p, heads):
    B, N, C = x.shape
    qkv = F.linear(x, sd[p + "attn.qkv.weight"], sd[p + "attn.qkv.bias"])
    qkv = qkv.reshape(B, N, 3, heads, C // heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    a = (q @ k.transpose(-2, -1)) * (C // heads) ** -0.5
    a = a.softmax(-1)
    o = (a @ v).transpose(1, 2).reshape(B, N, C)
    return F.linear(o, sd[p + "attn.proj.weight"], sd[p + "attn.proj.bias"])


def _block(x, sd, p, heads):
    x = x + _attn(_ln(x, sd[p + "norm1.weight"], sd[p + "norm1.bias"]), sd, p, heads)
    h = _ln(x, sd[p + "norm2.weight"], sd[p + "norm2.bias"])
    h = F.gelu(F.linear(h, sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc1.bias"]))
    h = F.linear(h, sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.bias"])
    return x + h


def vit_forward(img, sd, cfg):
    """img (B,3,64,64) -> logits (B,200). Reconstructed timm-style forward."""
    heads = cfg["heads"]
    x = F.conv2d(img, sd["patch_embed.proj.weight"], sd["patch_embed.proj.bias"],
                 stride=cfg["patch"])                 # (B, dim, gh, gw)
    B, C, gh, gw = x.shape
    x = x.flatten(2).transpose(1, 2)                  # (B, npatch, dim)
    if cfg["has_cls"]:
        cls = sd["cls_token"].expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + sd["pos_embed"]
    for b in range(cfg["depth"]):
        x = _block(x, sd, f"blocks.{b}.", heads)
    if cfg["pool"] == "token":
        x = _ln(x, sd["norm.weight"], sd["norm.bias"])
        x = x[:, 0]
    else:
        x = x.mean(dim=1)
        x = _ln(x, sd["fc_norm.weight"], sd["fc_norm.bias"])
    return F.linear(x, sd["head.weight"], sd["head.bias"])


def synth_gradients_vit(i, faces, labels):
    cfg = vit_config(i)
    sd = {k: v.float().clone().requires_grad_(True) for k, v in lib.state(i).items()}
    logits = vit_forward(faces, sd, cfg)
    loss = F.cross_entropy(logits, labels)
    grads = torch.autograd.grad(loss, [sd[k] for k in sd], allow_unused=True)
    return {k: (g.detach() if g is not None else None) for k, g in zip(sd, grads)}


# --------------------------------------------------------------------- scoring
def hungarian_ssim(pred, truth):
    S = lib.ssim_matrix(pred.clamp(0, 1), truth.clamp(0, 1)).numpy()
    row, col = linear_sum_assignment(-S)
    return S[row, col].mean(), S[row, col]


def eval_recon_vit(i, produce_fn, faces, labels=None, seed=0):
    """Synthetic-replica SSIM for a ViT reconstruction method.
    produce_fn(gdict, faces, cfg, i) -> (N,3,64,64) in [0,1]."""
    torch.manual_seed(seed)
    n = faces.shape[0]
    if labels is None:
        labels = torch.randint(0, 200, (n,))
    cfg = vit_config(i)
    gdict = synth_gradients_vit(i, faces, labels)
    pred = produce_fn(gdict, faces, cfg, i).clamp(0, 1)
    return hungarian_ssim(pred, faces)[0]


# ------------------------------------------------------------------ ViT FLOOR
def _blur_batch(batch, sigma):
    from scipy.ndimage import gaussian_filter
    if sigma <= 0:
        return batch
    a = batch.numpy()
    out = np.stack([[gaussian_filter(im[c], sigma) for c in range(3)] for im in a])
    return torch.from_numpy(out).float()


def build_vit_floor(prototype_pool, k=128, blur=1.0, seed=0):
    """Best measured ViT floor (Stream D).

    Replaces the single blurry MEAN face with a DIVERSE set of `k` recovered
    faces drawn from `prototype_pool` (our reconstructions of the OTHER, non-ViT
    models — same private face distribution, different identities), lightly
    blurred (sigma~1). Hungarian matching then pairs each held-out truth to its
    closest prototype instead of everything to one mean.

    Measured on the synthetic replica (SSIM vs 128 held-out faces), 3 seeds:
        current  mean-of-recons + 7x7 box blur  : 0.232
        this     diverse recons, blur sigma=1   : 0.289   (+0.056 / slot)
    The win is from DIVERSITY (diverse-raw already beats the mean-blur floor);
    blur only fine-tunes, so it is NOT a smoothing artifact (caveat #2 safe).
    """
    pool = prototype_pool.float().clamp(0, 1)
    g = torch.Generator().manual_seed(seed)
    sel = pool[torch.randperm(pool.shape[0], generator=g)[:k]]
    return _blur_batch(sel, blur).clamp(0, 1)


def gradmatch_attack(i, faces, labels=None, iters=250, tvw=1e-2, lr=0.1, seed=0):
    """APRIL/DLG-style cosine grad-matching over the input batch. DROP verdict:
    even at batch=8 (far easier than the real batch=128) this collapses face
    structure (opt-SSIM 0.03-0.06 vs a 0.33 mean-face floor) despite recovering
    the gradient direction — the averaged-gradient inverse problem is hopelessly
    underdetermined at these batch sizes. Kept for reproducibility only."""
    torch.manual_seed(seed)
    cfg = vit_config(i)
    B = faces.shape[0]
    if labels is None:
        labels = torch.randint(0, 200, (B,))
    target = synth_gradients_vit(i, faces, labels)
    sd = {k: v.float() for k, v in lib.state(i).items()}
    keys = [k for k in target if target[k] is not None]
    tg = [target[k] for k in keys]
    x = faces.mean(0, keepdim=True).repeat(B, 1, 1, 1).clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    tv = lambda z: (z[:, :, 1:] - z[:, :, :-1]).abs().mean() + \
                   (z[:, :, :, 1:] - z[:, :, :, :-1]).abs().mean()
    for _ in range(iters):
        opt.zero_grad()
        sd2 = {k: v.clone().requires_grad_(True) for k, v in sd.items()}
        loss = F.cross_entropy(vit_forward(x, sd2, cfg), labels)
        g = torch.autograd.grad(loss, [sd2[k] for k in keys], create_graph=True)
        num = sum((gi * ti).sum() for gi, ti in zip(g, tg))
        dn = torch.sqrt(sum((gi * gi).sum() for gi in g)) * \
             torch.sqrt(sum((ti * ti).sum() for ti in tg))
        ((1 - num / dn) + tvw * tv(x)).backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    return x.detach()
