# Task 2 (MGI) — submission run log

Task ID `29-mgi` · team SeeWeedZ · leaderboard `http://35.192.205.84`.
Public-split score shown on submit; the 70% held-out subset sets final ranking.
No submission cooldown/cap documented for task2.

| # | sub_id | date | score (public) | strategy | builder |
|---|--------|------|----------------|----------|---------|
| 1 | 69 | 2026-07-02 | 0.3277 | RAR-tokenizer reconstruction on the two `->G` blocks; all other blocks as-is | `reconstruct_to_g.py` |
| 2 | 197 | 2026-07-02 | 0.3314 | + per-image calibrated blend `x=(1−α)N+αA(N)` on the N→M block (Δ +0.0037) | `nm_blend.py` |
| 3 | 432 | 2026-07-02 | 0.5476 | + STE RAR-Δ attack on M→N (300/300) and N→M (~97/300); +0.216 | `delta_attack.py` |
| 4 | 607 | 2026-07-02 | **0.7805** | + G→M (261/300, Δ-hold) and G→N (300/300, Δ-push) via Stage-1-escape; +0.233 | `g_attack.py` |

> NOTE (2026-07-02): teammate's parallel line reached **team best 0.9076**
> (server-only). Our best independent submission is 0.7805. Per-block decomposition
> (max ~0.167 each): M→G 98% · N→G 98% · M→N 100% · **N→M 32% (weak)** ·
> G→M+G→N 0.233/0.333 (**G→M weak**). Levers: retune N→M + G→M (both the "hard,
> raise/hold-Δ" directions), or merge best-per-block with teammate's 0.9076.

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

## Submission 2 — per-image calibrated blend toward A(N) for N→M (sub_id 197)

**Strategy.** Blend each N image toward its own reconstruction,
`x = (1−α)N + α·A(N)`, to nudge it toward the "member" region without dropping
into the "generated" region. α chosen per-image (grid 0.0–0.9) to maximize a
logistic member_score fit on the real tokenizer signals, subject to a Stage-1
L_A floor. Only the N→M block (ids 0600–0899) changed; everything else identical
to submission 1. Built by `nm_blend.py`, promoted to `submission/submission.npz`.

**Phase A signal recon (real DCB signals on the 900 labelled images) — decisive:**
- `AUC(G vs natural)` on L_A = **0.87** (L_Rec 0.75, ρ_Rec 0.86, L_Q 0.75) — the
  autoencoder signal cleanly separates G (matches submission 1's ~100% →G flips).
- `AUC(M vs N)` = **0.53 / 0.54 / 0.54 / 0.56** (L_Rec / ρ_Rec / L_Q / L_A);
  logistic member direction only **0.556**. **M and N are essentially inseparable
  on tokenizer signals** — as the paper says, the member signal lives in the RAR
  generator's likelihood Δ, not the autoencoder.
- Class means: M/N/G L_A = 4.73 / 5.12 / 2.42 (members slightly lower than
  non-members; generated much lower). G's L_A overlaps heavily with natural
  (P99 of G = 5.07), so there's little room to lower L_A toward "member" without
  entering "generated" territory — the core reason N→M is hard here.

**Result: 0.3314 (Δ +0.0037, new best).** Back-of-envelope
`Δ·1800 / quality(0.9955) ≈ 7` of 300 N→M images flipped to M (~2.3%) — small but
real and free (blend quality 0.9955, best-score-kept). Confirms the tokenizer-only
member signal is weak; the real N→M lever is RAR-Δ.

## RAR-Δ feasibility gate (step 3) — decisive GO

Stood up the white-box RAR-XL generator (`rar_lik.py`; timm `Mlp` shim +
torchvision stub so it loads in the nightly-torch venv, weights match 0/0) and
computed the real membership signal `Δ = logP(E(x)|c*) − logP(E(x)|null)` with
per-image class estimate `c* = argmax_c logP(tokens|c)`. On 60 M / 60 N / 30 G
(`rar_delta_gate.py`, job 15400493):

- **Δ means: M = 31.2±11.0, N = −2.6±9.1, G = 104.5±25.0.**
- **`AUC(M vs N)` on Δ = 0.984** (vs tokenizer's 0.556) — members are almost
  perfectly separable on the generator likelihood. This is the Stage-2 axis.
- `AUC(natural vs G)` on Δ = 0.000 — Δ ranks G *highest*, i.e. Δ is not the G
  filter; that's Stage 1's job. Confirms the two axes are orthogonal: Stage 1
  (autoencoder) removes G, Stage 2 (Δ) splits M/N. `logp_c*` alone only gives
  0.558 — the null-subtraction (CPD) is what makes Δ work.

**Implication:** N→M = raise Δ above the M/N threshold (~+17 nats, N −2.6 → M ~31);
M→N = lower Δ. Small pixel perturbation keeps L_Rec/L_Q natural (survive Stage 1),
Stage 2's Δ decides. Building the STE-differentiable Δ attack next.

## STE RAR-Δ attack (step 3) — sub 432, 0.5476

Per-image PGD on pixels optimizing the real Δ via straight-through VQ (`delta_attack.py`),
sharded across 12 GPUs (`attack_array.sh`, ~8 min total) + `combine`. Decomposition
of 0.5476: →G ~0.328 + M→N ~0.166 + N→M ~0.053.
- **M→N: 300/300 flipped**, Δ ~30 → ~−5, quality **0.999**. Maxed.
- **N→M: ~97/300 real flips**, Δ ~−2 → ~17, quality **0.994**. Undertuned: target
  margin was Δ≥20 (148/300 reached it locally) but the real M/N threshold is ~14,
  and ~150 images never reached 20 → room to ~2× the flips.
- Class scan `c*` cached in `submission/cstar_{M,N}.npy` (reused across reruns).

## Next ideas (ranked)
1. **Retune N→M (quick, ~8 min sharded):** lower target margin to ~14, more steps /
   larger eps; should ~double N→M flips → ~+0.05–0.08, likely past 0.564.
2. **G→M / G→N (big, untapped ~0.33):** harder — G is caught by Stage 1 (low L_A),
   so must *first* escape Stage 1 (raise L_Rec/L_Q toward natural) *then* set Δ.
   Add a Stage-1 floor penalty to the Δ attack; reuse the same STE machinery.
3. Coordinate with teammate at 0.564 (method unknown) to avoid clobbering / to merge.
