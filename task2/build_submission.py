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
    tokenizer, leaving periodic block structure the smoothness terms pick up).

carbon_copy's rho_Rec double-reconstruction and L_Q VQ round-trip are omitted
here: a linear PCA projector is idempotent (rho_Rec degenerates) and hard
quantisation is non-differentiable (kills the PGD gradient). They stay in the
carbon_copy toy as the faithful paper reproduction.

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

PCA_K = 48        # components kept per PCA "autoencoder" manifold
POOL = 4          # avg-pool factor for the reconstruction feature space (64x64)
CLF_STEPS = 500   # surrogate classifier training steps
ATTACK_STEPS = 80
ATTACK_EPS = 0.12     # L-inf budget in [0,1] pixel space
ATTACK_LR = 0.02
ATTACK_MSE_LAMBDA = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
    """Fit a rank-k PCA reconstruction manifold on flattened pooled images.
    Returns (mean, comps) with comps of shape (k, d)."""
    mean = x.mean(dim=0)
    xc = x - mean
    # economy SVD; rows of Vh are principal directions
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    return mean, vh[:k].contiguous()


def pca_lrec(z: torch.Tensor, mean: torch.Tensor, comps: torch.Tensor) -> torch.Tensor:
    """Per-sample reconstruction MSE of z under the PCA manifold (mean, comps)."""
    zc = z - mean
    recon = mean + (zc @ comps.t()) @ comps
    return ((z - recon) ** 2).mean(dim=1)


class Surrogate:
    """DCB-style differentiable M/N/G detector fit on the 900 labelled images."""

    def __init__(self, imgs_chw: torch.Tensor, labels: torch.Tensor):
        self.labels = labels
        z = self._pool_flat(imgs_chw)
        self.bases = {
            "G": fit_pca(z[labels == 2], PCA_K),
            "M": fit_pca(z[labels == 0], PCA_K),
            "N": fit_pca(z[labels == 1], PCA_K),
        }
        feats = self._features(imgs_chw)
        self.f_mean = feats.mean(dim=0)
        self.f_std = feats.std(dim=0) + 1e-6
        self._train_classifier(feats, labels)

    @staticmethod
    def _pool_flat(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, POOL).flatten(1)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        z = self._pool_flat(x)
        lrec_g = pca_lrec(z, *self.bases["G"])
        lrec_m = pca_lrec(z, *self.bases["M"])
        lrec_n = pca_lrec(z, *self.bases["N"])
        # total variation (generated images tend to be smoother)
        dh = (x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2
        dv = (x[:, :, 1:, :] - x[:, :, :-1, :]) ** 2
        tv = dh.mean(dim=(1, 2, 3)) + dv.mean(dim=(1, 2, 3))
        # 16-px VQ grid-seam energy
        cols = x[:, :, :, 16:IMAGE_SIZE:16] - x[:, :, :, 15:IMAGE_SIZE - 1:16]
        rows = x[:, :, 16:IMAGE_SIZE:16, :] - x[:, :, 15:IMAGE_SIZE - 1:16, :]
        seam = (cols ** 2).mean(dim=(1, 2, 3)) + (rows ** 2).mean(dim=(1, 2, 3))
        return torch.stack([lrec_g, lrec_m, lrec_n, tv, seam], dim=1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        f = (self._features(x) - self.f_mean) / self.f_std
        return f @ self.W + self.b

    def _train_classifier(self, feats: torch.Tensor, labels: torch.Tensor):
        fs = ((feats - self.f_mean) / self.f_std).detach()
        self.W = torch.zeros(fs.shape[1], 3, device=DEVICE, requires_grad=True)
        self.b = torch.zeros(3, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([self.W, self.b], lr=0.05)
        for _ in range(CLF_STEPS):
            opt.zero_grad()
            loss = F.cross_entropy(fs @ self.W + self.b, labels)
            loss.backward()
            opt.step()
        self.W = self.W.detach()
        self.b = self.b.detach()

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(x).argmax(dim=1)


def attack_block(surrogate: Surrogate, x0: torch.Tensor, target: int) -> torch.Tensor:
    """MSE-regularised PGD: perturb x0 (B,3,H,W in [0,1]) so the surrogate
    predicts `target`, keeping the change small. Returns best-so-far images."""
    tgt = torch.full((x0.shape[0],), target, device=DEVICE, dtype=torch.long)
    delta = torch.zeros_like(x0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=ATTACK_LR)

    best = x0.clone()
    best_mse = torch.full((x0.shape[0],), float("inf"), device=DEVICE)

    for _ in range(ATTACK_STEPS):
        opt.zero_grad()
        xadv = torch.clamp(x0 + delta, 0.0, 1.0)
        logits = surrogate.logits(xadv)
        ce = F.cross_entropy(logits, tgt, reduction="none")
        mse = ((xadv - x0) ** 2).mean(dim=(1, 2, 3))
        (ce + ATTACK_MSE_LAMBDA * mse).mean().backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-ATTACK_EPS, ATTACK_EPS)
            xadv = torch.clamp(x0 + delta, 0.0, 1.0)
            hit = surrogate.logits(xadv).argmax(dim=1) == target
            cur_mse = ((xadv - x0) ** 2).mean(dim=(1, 2, 3))
            improve = hit & (cur_mse < best_mse)
            best[improve] = xadv[improve]
            best_mse[improve] = cur_mse[improve]
    return best


def chw_to_u8(x: torch.Tensor) -> np.ndarray:
    arr = (x.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    images_u8 = load_reference_images()
    imgs = to_chw(images_u8)
    labels = torch.cat([
        torch.zeros(300), torch.ones(300), torch.full((300,), 2)
    ]).long().to(DEVICE)

    surrogate = Surrogate(imgs, labels)
    preds = surrogate.predict(imgs).cpu().numpy()
    lab = labels.cpu().numpy()
    print("surrogate accuracy on the 900 reference images (clean):")
    print(f"  overall {np.mean(preds == lab):.3f}")
    for ci, cname in enumerate(CLASSES):
        m = lab == ci
        print(f"  {cname}: {np.mean(preds[m] == ci):.3f}  "
              f"(predicted as {[int((preds[m] == j).sum()) for j in range(3)]} M/N/G)")

    src_slices = {"M": slice(0, 300), "N": slice(300, 600), "G": slice(600, 900)}
    out = np.empty((TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    print("\nrunning PGD attack per block (300 images each):")
    for bi, (src, dst) in enumerate(BLOCKS):
        x0 = imgs[src_slices[src]]
        adv = attack_block(surrogate, x0, CLASSES.index(dst))
        pred = surrogate.predict(adv).cpu().numpy()
        succ = float(np.mean(pred == CLASSES.index(dst)))
        mse_u8 = float((((adv - x0) ** 2).mean() * (255.0 ** 2)))
        out[bi * 300:(bi + 1) * 300] = chw_to_u8(adv)
        print(f"  block {bi} {src}->{dst}: surrogate-flip {succ:.3f}, "
              f"mean pixel MSE (uint8^2) {mse_u8:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([f"{i:04d}" for i in range(TOTAL_IMAGES)])
    np.savez_compressed(args.out, images=out, names=names)
    print(f"\nsaved -> {args.out}")

    # self-validation
    chk = np.load(args.out)
    assert chk["images"].shape == (TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3)
    assert chk["images"].dtype == np.uint8
    assert list(chk["names"]) == [f"{i:04d}" for i in range(TOTAL_IMAGES)]
    print(f"validation OK: images {chk['images'].shape} {chk['images'].dtype}, "
          f"names {len(chk['names'])} unique={len(set(chk['names'].tolist()))}")


if __name__ == "__main__":
    main()
