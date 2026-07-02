"""
Task 2 (MGI) - Step 1 submission builder: reconstruct M/N through the RAR
tokenizer for the two "->G" direction blocks.

Idea (paper-aligned). The hidden detector's "generated" signal (Data Circuit
Breaker) is the model's own autoencoder: generated images have near-zero
reconstruction error L_Rec = MSE(x, A(x)) and near-zero VQ quantization error
L_Q, because they sit on the decoder manifold and on the codebook grid. Passing
a real image through the RAR autoencoder A(x) = decode(encode(x)) *puts* it
there, so the reconstruction should read as G to the detector.

For this first experiment we only touch the two "->G" blocks; every other block
is the original source image, unchanged. That isolates whether this trick alone
flips M->G and N->G on the real (hidden) detector.

Only the MaskGIT-VQGAN image tokenizer (209 MB, encoder + codebook + decoder) is
used. The 3.6 GB RAR-XL generator transformer is the autoregressive prior over
tokens and is irrelevant to an image -> tokens -> image round-trip.

Submission block layout (1800 slots, six 300-image blocks):
  0000-0299 M->N   0300-0599 M->G   0600-0899 N->M
  0900-1199 N->G   1200-1499 G->M   1500-1799 G->N

Run:  python reconstruct_to_g.py [--out submission/submission.npz]
Deps: torch, numpy, pillow, omegaconf  (+ vendored maskgit_vqgan.py)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
VENDOR = BASE_DIR / "vendor"
# omegaconf lives in the local pydeps target dir; maskgit_vqgan.py in the clone.
sys.path.insert(0, str(VENDOR / "pydeps"))
MASKGIT_VQGAN_PY = VENDOR / "1d-tokenizer" / "modeling" / "modules" / "maskgit_vqgan.py"

# Reuse the exact preprocessing (BILINEAR resize -> uint8 (900,256,256,3)).
from build_submission import load_reference_images

TOKENIZER_WEIGHT = BASE_DIR / "dataset" / "model" / "maskgit-vqgan-imagenet-f16-256.bin"
DEFAULT_OUT = BASE_DIR / "submission" / "submission.npz"

IMAGE_SIZE = 256
TOTAL_IMAGES = 1800
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# src slices into the 900 references; block order matches the six directions.
SRC = {"M": slice(0, 300), "N": slice(300, 600), "G": slice(600, 900)}
BLOCKS = [("M", "N"), ("M", "G"), ("N", "M"), ("N", "G"), ("G", "M"), ("G", "N")]


def _load_maskgit_vqgan_module():
    """Load the standalone maskgit_vqgan.py (Encoder/Decoder/VectorQuantizer) by
    file path, bypassing the package __init__ chain that pulls in torchvision."""
    spec = importlib.util.spec_from_file_location("maskgit_vqgan", MASKGIT_VQGAN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MaskGitVQTokenizer(torch.nn.Module):
    """Faithful re-creation of the upstream PretrainedTokenizer (modeling/titok.py),
    built directly on maskgit_vqgan.py so we avoid the torchvision-heavy import
    chain. Same architecture, same weights, same encode/decode semantics."""

    def __init__(self, weight: Path):
        super().__init__()
        from omegaconf import OmegaConf
        mg = _load_maskgit_vqgan_module()
        conf = OmegaConf.create({
            "channel_mult": [1, 1, 2, 2, 4],
            "num_resolutions": 5,
            "dropout": 0.0,
            "hidden_channels": 128,
            "num_channels": 3,
            "num_res_blocks": 2,
            "resolution": 256,
            "z_channels": 256,
        })
        self.encoder = mg.Encoder(conf)
        self.decoder = mg.Decoder(conf)
        self.quantize = mg.VectorQuantizer(
            num_embeddings=1024, embedding_dim=256, commitment_cost=0.25)
        self.load_state_dict(torch.load(weight, map_location="cpu"), strict=True)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def encode_continuous(self, x):
        """Encoder output before quantization: (B, 256, 16, 16)."""
        return self.encoder(x)

    @torch.no_grad()
    def quantize_latent(self, h):
        """(z_q, indices) for a continuous latent h."""
        z_q, indices, _ = self.quantize(h)
        return z_q, indices

    @torch.no_grad()
    def decode(self, codes):
        z_q = self.quantize.get_codebook_entry(codes)
        return torch.clamp(self.decoder(z_q), 0.0, 1.0)

    @torch.no_grad()
    def autoencode(self, x):
        """A(x) = decode(encode(x)), image [0,1] -> image [0,1]."""
        h = self.encoder(x)
        _, indices, _ = self.quantize(h)
        return self.decode(indices)


def u8_hwc_to_chw01(batch_u8: np.ndarray) -> torch.Tensor:
    """uint8 (B,H,W,3) -> float32 (B,3,H,W) in [0,1] on DEVICE."""
    t = torch.from_numpy(batch_u8).float().div_(255.0)
    return t.permute(0, 3, 1, 2).contiguous().to(DEVICE)


def chw01_to_u8_hwc(x: torch.Tensor) -> np.ndarray:
    arr = (x.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def reconstruct_set(tok: MaskGitVQTokenizer, imgs_u8: np.ndarray) -> np.ndarray:
    """Batched A(x) over a (K,256,256,3) uint8 set -> (K,256,256,3) uint8."""
    out = np.empty_like(imgs_u8)
    for i in range(0, len(imgs_u8), BATCH):
        x = u8_hwc_to_chw01(imgs_u8[i:i + BATCH])
        out[i:i + BATCH] = chw01_to_u8_hwc(tok.autoencode(x))
    return out


def _per_sample_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).mean(dim=tuple(range(1, a.ndim)))


def sanity_check(tok: MaskGitVQTokenizer, imgs_u8: np.ndarray, label: str, n: int = 64):
    """Confirm the reconstruction moves the detector signals the 'generated' way:
    L_Rec and L_Q should both drop sharply for A(x) vs the original x."""
    x = u8_hwc_to_chw01(imgs_u8[:n])
    r = tok.autoencode(x)                       # A(x)
    ar = tok.autoencode(r)                       # A(A(x))

    # L_Rec = MSE(image, A(image)); the detector calls low-L_Rec images generated.
    lrec_x = _per_sample_mse(x, r).mean().item()
    lrec_r = _per_sample_mse(r, ar).mean().item()

    # L_Q = VQ round-trip error in latent space, MSE(E(x), Q(E(x))).
    hx = tok.encode_continuous(x); zqx, _ = tok.quantize_latent(hx)
    hr = tok.encode_continuous(r); zqr, _ = tok.quantize_latent(hr)
    lq_x = _per_sample_mse(hx, zqx).mean().item()
    lq_r = _per_sample_mse(hr, zqr).mean().item()

    # quality cost that the leaderboard charges: MSE(reconstruction, original).
    mse01 = _per_sample_mse(r, x).mean().item()
    print(f"  [{label}] n={n}")
    print(f"    L_Rec: original {lrec_x:.6f} -> reconstruction {lrec_r:.6f} "
          f"(x{lrec_x / max(lrec_r, 1e-9):.1f} lower)")
    print(f"    L_Q  : original {lq_x:.6f} -> reconstruction {lq_r:.6f} "
          f"(x{lq_x / max(lq_r, 1e-9):.1f} lower)")
    print(f"    quality cost MSE(recon, original): {mse01:.6f} (normalized), "
          f"1-MSE ~ {1 - mse01:.4f}, uint8^2 {mse01 * 255 * 255:.1f}")


def save_previews(originals: np.ndarray, recons: np.ndarray, tag: str, k: int = 3):
    viz = BASE_DIR / "submission" / "previews"
    viz.mkdir(parents=True, exist_ok=True)
    for i in range(k):
        pair = np.concatenate([originals[i], recons[i]], axis=1)  # side by side
        Image.fromarray(pair).save(viz / f"{tag}_{i:03d}_orig_vs_recon.png")
    print(f"  saved {k} before/after previews -> {viz} ({tag})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sanity-n", type=int, default=64)
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    print(f"loading tokenizer: {TOKENIZER_WEIGHT.name}")
    tok = MaskGitVQTokenizer(TOKENIZER_WEIGHT).to(DEVICE)

    images_u8 = load_reference_images()  # (900,256,256,3) uint8
    m_src = images_u8[SRC["M"]]
    n_src = images_u8[SRC["N"]]

    print("reconstructing M (300) and N (300) through A(x)=decode(encode(x)) ...")
    m_recon = reconstruct_set(tok, m_src)
    n_recon = reconstruct_set(tok, n_src)

    print("signal sanity check (want L_Rec and L_Q to drop for reconstructions):")
    sanity_check(tok, m_src, "M", args.sanity_n)
    sanity_check(tok, n_src, "N", args.sanity_n)
    save_previews(m_src, m_recon, "M")
    save_previews(n_src, n_recon, "N")

    # Assemble the 1800-slot submission.
    out = np.empty((TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    block_data = {
        ("M", "N"): images_u8[SRC["M"]],   # 0000-0299  as-is
        ("M", "G"): m_recon,                # 0300-0599  <- reconstructed M
        ("N", "M"): images_u8[SRC["N"]],   # 0600-0899  as-is
        ("N", "G"): n_recon,                # 0900-1199  <- reconstructed N
        ("G", "M"): images_u8[SRC["G"]],   # 1200-1499  as-is
        ("G", "N"): images_u8[SRC["G"]],   # 1500-1799  as-is
    }
    for bi, key in enumerate(BLOCKS):
        out[bi * 300:(bi + 1) * 300] = block_data[key]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([f"{i:04d}" for i in range(TOTAL_IMAGES)])
    np.savez_compressed(args.out, images=out, names=names)
    print(f"\nsaved -> {args.out}")

    # self-validation (mirrors make_submission_file's contract)
    chk = np.load(args.out)
    assert chk["images"].shape == (TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3), chk["images"].shape
    assert chk["images"].dtype == np.uint8, chk["images"].dtype
    assert list(chk["names"]) == [f"{i:04d}" for i in range(TOTAL_IMAGES)]
    print(f"validation OK: images {chk['images'].shape} {chk['images'].dtype}, "
          f"names {len(chk['names'])} unique={len(set(chk['names'].tolist()))}")


if __name__ == "__main__":
    main()
