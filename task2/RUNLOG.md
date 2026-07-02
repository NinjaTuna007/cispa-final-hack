# Task 2 (MGI) — submission run log

Task ID `29-mgi` · team SeeWeedZ · leaderboard `http://35.192.205.84`.
Public-split score shown on submit; the 70% held-out subset sets final ranking.
No submission cooldown/cap documented for task2.

| # | sub_id | date | score (public) | strategy | builder |
|---|--------|------|----------------|----------|---------|
| 1 | 69 | 2026-07-02 | **0.3277** | RAR-tokenizer reconstruction on the two `->G` blocks; all other blocks as-is | `reconstruct_to_g.py` |

## Submission 1 — reconstruct M/N through the RAR tokenizer for `->G` (sub_id 69)

**Strategy.** For the two "become generated" directions — M→G (ids 0300–0599)
and N→G (ids 0900–1199) — replace each source image with its MaskGIT-VQGAN
autoencoder reconstruction `A(x) = decode(encode(x))`. A reconstruction sits on
the decoder manifold and the VQ codebook grid, collapsing the detector's L_Rec
(reconstruction) and L_Q (quantization) "generated" signals. All four other
blocks were submitted **as-is** (original source images) to isolate the effect.

**Local signals** (`reconstruct_to_g.py` sanity check, n=64):
- L_Rec: original 0.0157 → reconstruction 0.0067 (×2.3 lower)
- L_Q:   original ~1.98  → reconstruction ~1.32  (×1.5 lower)
- Quality cost MSE(recon, original) ≈ 0.0157 normalized → **1 − MSE ≈ 0.984** per image.

**Result: public-split score 0.3277.** The two `->G` blocks are 600/1800 images
at ~0.984 quality → theoretical max ≈ 0.328 if every reconstruction flips. Scoring
0.3277 means **~100% of the reconstructed M/N images flipped to G on the real
hidden detector**, and the four as-is blocks contributed ~0 (no flip), exactly as
designed. The paper's autoencoder-signal hypothesis holds against the live detector.

**Reproduce.**
- Weights: `dataset/model/maskgit-vqgan-imagenet-f16-256.bin` (via `download_models.sh`).
- Tokenizer code: `vendor/1d-tokenizer` (clone of `bytedance/1d-tokenizer`) +
  `vendor/pydeps` (`omegaconf`, `einops` via `uv pip install --target`). Both git-ignored.
- Env: owner's MGI venv `/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv` (torch 2.12+cu130).
- Build: `sbatch main.sh` (dc-gpu; ~1 min) → `submission/submission.npz` (272 MB).
- Submit: `python submit.py submission/submission.npz`.

## Next ideas (not yet tried)
- The four remaining blocks still score ~0. Biggest untapped gains: N→M and G→M/G→N.
- If reconstruction MSE ever matters: blend original+reconstruction or small-budget
  PGD toward the reconstruction to push `1 − MSE` above 0.984.
