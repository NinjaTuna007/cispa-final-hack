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

---

## 2026-07-02 — session addendum (Modal G-escape line; leaderboard is AHEAD of this log)

**The team is already at public 0.8357** (submission id 460), built in the
sibling worktree `cispa-worktrees/cispa-task-2` via `attack/modal_attack.py`,
which attacks **all six blocks**. This RUNLOG (0.327) and that worktree's
`Submissions.md` (0.564) are both stale. Snapshot:
`cispa-task-2/task2/attack/snapshots/sub460_0.8357/`.

Block-by-block of the 0.8357 submission (quality 1−MSE): M→N 0.9968, M→G 0.9841,
N→M 0.9969, N→G 0.9835, G→M 0.9990, G→N 0.9978. Backing out flips: →G and M→N
~100%; the ~0.16 of remaining headroom sits in **N→M, G→M, G→N (~70% each)**.

### What this line (Modal `mgi-gescape`) established
- **Submission id 474 = public 0.4887** (this worktree's `submission_v2.npz`:
  sub-69 four blocks + pure Stage-1 escape in G→N, G→M as-is). +0.162 over the
  0.327 base = the G→N block flipping ~100%. **Validated on the live detector:**
  a tiny (ε=8/255, q=0.9993) pure `L_A`-escape flips G→N and routes to **N** at
  ~100%. This is simpler than `modal_attack.py`'s joint G→N attack and may be
  stronger if their G→N is one of the ~70% blocks.
- **Membership signal correction.** Unconditional RAR-NLL does **not** separate
  M/N (AUC 0.514) — a dead end. The working signal is the SOTA's **conditional
  CFG-differenced** `Δ = logP(E(x)|c*) − logP(E(x)|c_null)`, `c*` = RAR-argmax
  class (M median ≈29, N ≈−1.4, ~100%/97% separable). N→M is the weak half
  because `c*` (RAR-argmax) ≠ the detector's ground-truth class on some images →
  fix is top-k `c*` (their `attack_block --topk`, `_delta_multi`).
- Real-tokenizer `L_A` calibration (B200): natural (M/N) median ≈4.4, generated
  ≈2.2 — weakly separated; the escape drives G's `L_A` to ~195 (free) at q≈0.999.
  Frozen (token-preserving) G→M **fails**: any meaningful within-cell `L_A` raise
  crosses Voronoi boundaries and flips all tokens → member-preservation lost.

### Tooling added here (Modal app `mgi-gescape`, B200, uv, weights in `mgi-weights` vol)
`modal_app.py`, `mgi_signals.py`, `attack_g_escape.py`, `offline_stats.py`,
`rar_cpd.py`, `surrogate_cascade.py`, `ATTACK_G.md`. Outputs fetched to
`modal_out/`. Built-but-**unsubmitted**: `modal_out/submission_v4_sotaGN.npz`
(sub460 base + this line's pure G→N) — held because submitting a v4 built on
another worktree's SOTA artifact under the shared team identity needs an explicit
go-ahead / coordination with the active `cispa-task-2` agent.

### Recommended next levers (need coordination — active agent owns `cispa-task-2`)
1. **Swap the pure 100% G→N escape into sub460** and submit → likely + if their
   G→N was sub-100% (safe: best-per-team is kept).
2. **N→M via top-k `c*`** — the biggest known-weak block (~+0.05).
3. **G→M** joint escape with `Δ` held member-high.
