"""
Task 2 (MGI) - end-to-end submission builder.

Loads the 900 real reference images, builds a DCB-style *surrogate* detector
that assigns each image to M (member) / N (non-member) / G (generated), then
runs an MSE-regularised PGD attack against that surrogate to flip each image
into its required target class. Writes a format-valid submission.npz.

The surrogate reuses the mechanism of carbon_copy/mgi_pipeline.py (the paper's
Data Circuit Breaker), reimplemented in torch on real pixels so the attack can
backprop through it:
  - L_Rec under a PCA "autoencoder" fit on the generated set (Stage-1 signal:
    generated images sit closer to their own reconstruction manifold),
  - L_Rec under PCA bases fit on M and on N (weak member/non-member handle,
    the Stage-2 half - M vs N are same-distribution, so this is near-chance,
    which is honest to how hard MGI's MIA half is),
  - a total-variation term and a 16-px grid-seam term (RAR uses an f16 VQ
    tokenizer, leaving periodic block structure the smoothness terms pick up),
  - LiRA-style shadow-model MIA proxy features (mean/std CE under random
    shadow linear heads; see middle_ground/lira_scaffold.py).

Classifier training uses a per-class holdout (50 images) to reduce label
leakage; PCA bases are still fit on all 900 images.

The real RAR generator is NOT used (weights not downloaded); this is a
surrogate-transfer attack, documented as a gap in the README.

Run:  python build_submission.py [--out submission/submission.npz]
Deps: numpy, torch, pillow
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "data"
DEFAULT_OUT = BASE_DIR / "submission" / "submission.npz"

BASE_IMAGES = 900
IMAGE_SIZE = 256
TOTAL_IMAGES = 1800
CLASSES = ("M", "N", "G")  # label indices 0, 1, 2

# ID block -> (source class, target class). Fixed by the task spec.
#   0000-0299 M->N  0300-0599 M->G  0600-0899 N->M
#   0900-1199 N->G  1200-1499 G->M  1500-1799 G->N
BLOCKS = [
    ("M", "N"), ("M", "G"), ("N", "M"),
    ("N", "G"), ("G", "M"), ("G", "N"),
]

PCA_K = 48
POOL = 4
CLF_STEPS = 500
HOLDOUT_PER_CLASS = 50
N_SHADOW = 8
SHADOW_STEPS = 200
SHADOW_FRAC = 0.7
ATTACK_LR = 0.02

# Default attack hyperparameters; blocks 2 (N->M) and 4 (G->M) override below.
DEFAULT_ATTACK = {
    "eps": 0.12,
    "steps": 80,
    "mse_lambda": 0.5,
    "restarts": 1,
    "margin": False,
}
# Hard ->M flips: lower MSE weight, larger budget, multi-restart, margin loss.
TO_M_ATTACK = {
    "eps": 0.16,
    "steps": 120,
    "mse_lambda": 0.15,
    "restarts": 3,
    "margin": True,
}
BLOCK_ATTACK = {
    0: DEFAULT_ATTACK,
    1: DEFAULT_ATTACK,
    2: TO_M_ATTACK,
    3: DEFAULT_ATTACK,
    4: TO_M_ATTACK,
    5: DEFAULT_ATTACK,
}

# Backward-compat aliases (ensemble_attack.py and cluster scripts).
ATTACK_EPS = DEFAULT_ATTACK["eps"]
ATTACK_STEPS = DEFAULT_ATTACK["steps"]
ATTACK_MSE_LAMBDA = DEFAULT_ATTACK["mse_lambda"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_BATCH_SIZE = 300  # full block; safe on 40 GB cluster GPUs


def load_reference_images() -> np.ndarray:
    """900 reference images -> uint8 (900, 256, 256, 3), matching the official
    template's Image.BILINEAR resize."""
    images = np.empty((BASE_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i in range(BASE_IMAGES):
        with Image.open(DATA_DIR / f"img_{i:03d}.png") as img:
            images[i] = np.asarray(
                img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR),
                dtype=np.uint8,
            )
    return images


def to_chw(images_u8: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W,3) -> float32 (N,3,H,W) in [0,1] on DEVICE."""
    t = torch.from_numpy(images_u8).float().div_(255.0)
    return t.permute(0, 3, 1, 2).contiguous().to(DEVICE)


def fit_pca(x: torch.Tensor, k: int):
    """Fit a rank-k PCA reconstruction manifold on flattened pooled images."""
    mean = x.mean(dim=0)
    xc = x - mean
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    return mean, vh[:k].contiguous()


def pca_lrec(z: torch.Tensor, mean: torch.Tensor, comps: torch.Tensor) -> torch.Tensor:
    """Per-sample reconstruction MSE of z under the PCA manifold (mean, comps)."""
    zc = z - mean
    recon = mean + (zc @ comps.t()) @ comps
    return ((z - recon) ** 2).mean(dim=1)


def holdout_mask(labels: torch.Tensor) -> torch.Tensor:
    """Last HOLDOUT_PER_CLASS indices per class are held out for classifier fit."""
    mask = torch.zeros(len(labels), dtype=torch.bool, device=labels.device)
    for c in range(3):
        start = c * 300 + (300 - HOLDOUT_PER_CLASS)
        mask[start:start + HOLDOUT_PER_CLASS] = True
    return mask


class Surrogate:
    """DCB-style differentiable M/N/G detector with shadow MIA proxy features."""

    def __init__(self, imgs_chw: torch.Tensor, labels: torch.Tensor):
        self.labels = labels
        self.holdout = holdout_mask(labels)
        self.train_mask = ~self.holdout

        z = self._pool_flat(imgs_chw)
        self.bases = {
            "G": fit_pca(z[labels == 2], PCA_K),
            "M": fit_pca(z[labels == 0], PCA_K),
            "N": fit_pca(z[labels == 1], PCA_K),
        }

        base_feats = self._base_features(imgs_chw)
        self.base_mean = base_feats[self.train_mask].mean(dim=0)
        self.base_std = base_feats[self.train_mask].std(dim=0) + 1e-6
        self.shadow_heads = self._fit_shadow_heads(base_feats, labels)
        full_feats = self._full_features(imgs_chw, labels, base_feats)
        self.f_mean = full_feats[self.train_mask].mean(dim=0)
        self.f_std = full_feats[self.train_mask].std(dim=0) + 1e-6
        self._train_classifier(full_feats, labels)

    @staticmethod
    def _pool_flat(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, POOL).flatten(1)

    def _base_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self._pool_flat(x)
        lrec_g = pca_lrec(z, *self.bases["G"])
        lrec_m = pca_lrec(z, *self.bases["M"])
        lrec_n = pca_lrec(z, *self.bases["N"])
        dh = (x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2
        dv = (x[:, :, 1:, :] - x[:, :, :-1, :]) ** 2
        tv = dh.mean(dim=(1, 2, 3)) + dv.mean(dim=(1, 2, 3))
        cols = x[:, :, :, 16:IMAGE_SIZE:16] - x[:, :, :, 15:IMAGE_SIZE - 1:16]
        rows = x[:, :, 16:IMAGE_SIZE:16, :] - x[:, :, 15:IMAGE_SIZE - 1:16, :]
        seam = (cols ** 2).mean(dim=(1, 2, 3)) + (rows ** 2).mean(dim=(1, 2, 3))
        return torch.stack([lrec_g, lrec_m, lrec_n, tv, seam], dim=1)

    def _norm_base(self, base_feats: torch.Tensor) -> torch.Tensor:
        return (base_feats - self.base_mean) / self.base_std

    def _fit_shadow_heads(
        self, base_feats: torch.Tensor, labels: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Train random-subset shadow linear heads; used as MIA proxy at inference."""
        train_idx = self.train_mask.nonzero(as_tuple=True)[0]
        fs = self._norm_base(base_feats)[train_idx].detach()
        ys = labels[train_idx]
        heads = []
        g = torch.Generator(device=DEVICE)
        for si in range(N_SHADOW):
            g.manual_seed(1000 + si)
            perm = torch.randperm(len(fs), generator=g, device=DEVICE)
            n = max(1, int(SHADOW_FRAC * len(fs)))
            sub = perm[:n]
            W = torch.zeros(fs.shape[1], 3, device=DEVICE, requires_grad=True)
            b = torch.zeros(3, device=DEVICE, requires_grad=True)
            opt = torch.optim.Adam([W, b], lr=0.05)
            for _ in range(SHADOW_STEPS):
                opt.zero_grad()
                loss = F.cross_entropy(fs[sub] @ W + b, ys[sub])
                loss.backward()
                opt.step()
            heads.append((W.detach(), b.detach()))
        return heads

    def _shadow_proxy(
        self, base_feats: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Per-image mean/std of true-label CE under shadow heads (LiRA-style)."""
        fb = self._norm_base(base_feats)
        losses = []
        for W, b in self.shadow_heads:
            logits = fb @ W + b
            losses.append(F.cross_entropy(logits, labels, reduction="none"))
        stack = torch.stack(losses, dim=1)
        return torch.stack([stack.mean(dim=1), stack.std(dim=1)], dim=1)

    def _full_features(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        base_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if base_feats is None:
            base_feats = self._base_features(x)
        return torch.cat([base_feats, self._shadow_proxy(base_feats, labels)], dim=1)

    def _features(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self._full_features(x, labels)

    def logits(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        f = (self._features(x, labels) - self.f_mean) / self.f_std
        return f @ self.W + self.b

    def _train_classifier(self, feats: torch.Tensor, labels: torch.Tensor):
        train_idx = self.train_mask.nonzero(as_tuple=True)[0]
        fs = ((feats[train_idx] - self.f_mean) / self.f_std).detach()
        ys = labels[train_idx]
        self.W = torch.zeros(fs.shape[1], 3, device=DEVICE, requires_grad=True)
        self.b = torch.zeros(3, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([self.W, self.b], lr=0.05)
        for _ in range(CLF_STEPS):
            opt.zero_grad()
            loss = F.cross_entropy(fs @ self.W + self.b, ys)
            loss.backward()
            opt.step()
        self.W = self.W.detach()
        self.b = self.b.detach()

    @torch.no_grad()
    def predict(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.logits(x, labels).argmax(dim=1)


def attack_objective(
    logits: torch.Tensor,
    target: int,
    source: int | None,
    use_margin: bool,
) -> torch.Tensor:
    """Per-sample attack loss. ->M blocks use a source-suppressing margin."""
    if use_margin and source is not None:
        return logits[:, source] - logits[:, target]
    tgt = torch.full((logits.shape[0],), target, device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, tgt, reduction="none")


def attack_block(
    surrogate: Surrogate,
    x0: torch.Tensor,
    target: int,
    source: int,
    cfg: dict,
) -> torch.Tensor:
    """Multi-restart MSE-regularised PGD; keeps lowest-MSE successful perturbation."""
    eps = cfg["eps"]
    steps = cfg["steps"]
    mse_lambda = cfg["mse_lambda"]
    restarts = cfg["restarts"]
    use_margin = cfg["margin"]
    src_labels = torch.full(
        (x0.shape[0],), source, device=DEVICE, dtype=torch.long
    )

    best = x0.clone()
    best_mse = torch.full((x0.shape[0],), float("inf"), device=DEVICE)

    for ri in range(restarts):
        if ri == 0:
            delta = torch.zeros_like(x0, requires_grad=True)
        else:
            delta = (torch.rand_like(x0) * 2.0 - 1.0) * eps
            delta = delta.detach().requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=ATTACK_LR)

        for _ in range(steps):
            opt.zero_grad()
            xadv = torch.clamp(x0 + delta, 0.0, 1.0)
            logits = surrogate.logits(xadv, src_labels)
            atk = attack_objective(logits, target, source, use_margin)
            mse = ((xadv - x0) ** 2).mean(dim=(1, 2, 3))
            (atk + mse_lambda * mse).mean().backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)

        with torch.no_grad():
            xadv = torch.clamp(x0 + delta, 0.0, 1.0)
            hit = surrogate.logits(xadv, src_labels).argmax(dim=1) == target
            cur_mse = ((xadv - x0) ** 2).mean(dim=(1, 2, 3))
            improve = hit & (cur_mse < best_mse)
            best[improve] = xadv[improve]
            best_mse[improve] = cur_mse[improve]

    return best


def attack_block_batched(
    surrogate: Surrogate,
    x0: torch.Tensor,
    target: int,
    source: int,
    cfg: dict,
    batch_size: int,
) -> torch.Tensor:
    """Run attack_block in mini-batches (for ensemble / RAR-scale memory)."""
    n = x0.shape[0]
    chunks = []
    for start in range(0, n, batch_size):
        chunks.append(
            attack_block(
                surrogate,
                x0[start : start + batch_size],
                target,
                source,
                cfg,
            )
        )
    return torch.cat(chunks, dim=0)


def chw_to_u8(x: torch.Tensor) -> np.ndarray:
    arr = (x.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="PGD mini-batch size per block (default 300; use 128 on multi-surrogate)",
    )
    args = ap.parse_args()

    print(f"device: {DEVICE}, batch_size: {args.batch_size}")
    images_u8 = load_reference_images()
    imgs = to_chw(images_u8)
    labels = torch.cat([
        torch.zeros(300), torch.ones(300), torch.full((300,), 2)
    ]).long().to(DEVICE)

    surrogate = Surrogate(imgs, labels)
    preds = surrogate.predict(imgs, labels).cpu().numpy()
    lab = labels.cpu().numpy()
    hold = surrogate.holdout.cpu().numpy()
    train = ~hold
    print("surrogate accuracy on the 900 reference images (clean):")
    print(f"  overall {np.mean(preds == lab):.3f}  "
          f"(train {np.mean(preds[train] == lab[train]):.3f}, "
          f"holdout {np.mean(preds[hold] == lab[hold]):.3f})")
    for ci, cname in enumerate(CLASSES):
        m = lab == ci
        print(f"  {cname}: {np.mean(preds[m] == ci):.3f}  "
              f"(predicted as {[int((preds[m] == j).sum()) for j in range(3)]} M/N/G)")

    src_slices = {"M": slice(0, 300), "N": slice(300, 600), "G": slice(600, 900)}
    out = np.empty((TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    print("\nrunning PGD attack per block (300 images each):")
    for bi, (src, dst) in enumerate(BLOCKS):
        x0 = imgs[src_slices[src]]
        cfg = BLOCK_ATTACK[bi]
        src_idx = CLASSES.index(src)
        adv = attack_block_batched(
            surrogate, x0, CLASSES.index(dst), src_idx, cfg, args.batch_size
        )
        src_lbl = torch.full((300,), src_idx, device=DEVICE, dtype=torch.long)
        pred = surrogate.predict(adv, src_lbl).cpu().numpy()
        succ = float(np.mean(pred == CLASSES.index(dst)))
        mse_u8 = float((((adv - x0) ** 2).mean() * (255.0 ** 2)))
        out[bi * 300:(bi + 1) * 300] = chw_to_u8(adv)
        print(
            f"  block {bi} {src}->{dst}: surrogate-flip {succ:.3f}, "
            f"mean pixel MSE (uint8^2) {mse_u8:.1f}  "
            f"[eps={cfg['eps']}, steps={cfg['steps']}, "
            f"mse_λ={cfg['mse_lambda']}, restarts={cfg['restarts']}, "
            f"margin={cfg['margin']}]"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([f"{i:04d}" for i in range(TOTAL_IMAGES)])
    np.savez_compressed(args.out, images=out, names=names)
    print(f"\nsaved -> {args.out}")

    chk = np.load(args.out)
    assert chk["images"].shape == (TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3)
    assert chk["images"].dtype == np.uint8
    assert list(chk["names"]) == [f"{i:04d}" for i in range(TOTAL_IMAGES)]
    print(f"validation OK: images {chk['images'].shape} {chk['images'].dtype}, "
          f"names {len(chk['names'])} unique={len(set(chk['names'].tolist()))}")


if __name__ == "__main__":
    main()
