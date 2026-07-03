# Task 3 — Learned Reverse-Model (`reverse/`) results log

**Approach.** Keep the exact analytic attack (`x = dW/db`, conv-inversion) as the
front-end; replace the hand-tuned per-model TV denoise with a **learned per-model
refiner** (guidance-anchored U-Net) trained on the synthetic replica, where we
have ground truth and can measure true Hungarian SSIM offline.

**Why it beats TV.** At real noise (inr≈0.51), raw analytic recon ≈ 0 SSIM and
plain smoothing (TV/Gaussian) reaches ~0.30. TV just blurs to a mean-ish face.
The refiner is fed a Gaussian-smoothed *guidance* channel and its residual is
*anchored* to that smoothed base — so it starts at the smoothing baseline and only
adds back detail. Downsampled CNNs (2,7,3) anchor to the upsampled input (SR).

## Offline (held-out CelebA, calibrated to real noise; Modal H100, 28-34 ep)
| model | family | raw | TV* | learned | gain |
|------|--------|-----|-----|---------|------|
| 1 | mlp/sig | 0.058 | 0.328 | 0.500 | +0.172 |
| 4 | mlp/tanh | — | 0.331 | 0.532 | +0.201 |
| 5 | mlp/relu | — | 0.262 | 0.442 | +0.180 |
| 8 | mlp/relu | — | 0.232 | 0.411 | +0.179 |
| 6 | cnn/relu | — | 0.233 | 0.448 | +0.215 |
| 10 | cnn/relu | — | 0.276 | 0.425 | +0.148 |
| 12 | cnn/sig | — | 0.402 | 0.492 | +0.090 |
| 2 | cnn/tanh (16²) | — | 0.365 | 0.427 | +0.062 |
| 7 | cnn/relu (16²) | — | 0.311 | 0.335 | +0.024 |
| 3 | cnn/relu (8²) | — | 0.256 | 0.280 | +0.024 |

Harness OVER-predicts (real ≈ 40-65% of offline gain; noise less white than the
calibrated Gaussian) — but the learned refiner still WINS on real, unlike TV
over-strength (#45/V6) and unlike the harness-inflated SVD (#122/V8 which flopped).

## Oracle submissions (this approach)
| # | date | score | Δ vs prev best | change |
|---|------|-------|----------------|--------|
| 81 | 2026-07-02 | 0.3456 | +0.0089 | V5 base, **model1 only** learned. De-risk: confirms transfer. |
| 135 | 2026-07-02 | 0.3995 | +0.0382 | V7 base + **7 full-res learned** {1,4,5,8,6,10,12}. Big win; breaks the "0.35-0.40 ceiling". |
| 149 | 2026-07-02 | **0.4042** | +0.0047 | + **learned model2,7** (color-fixed front-end). model3-fixed EXCLUDED (over-saturated on real 8×8 — montage-caught). |

Path this session: 0.3367 → 0.3559 (teammate V7) → 0.3995 → **0.4042** (learned refiners).

| 169 | 2026-07-02 | 0.3788 | −0.0255 | **REJECTED.** Full-res **v2 face-noise** augmentation (`_fn`). Real noise is closer to Gaussian than face-difference leakage; v1 (Gaussian) stays best. |
| 178 | 2026-07-02 | 0.4121 | +0.0079 | **ViT diverse floor rebuilt from our CLEANER learned faces** (pool = learned 1,4,6,12) instead of V7's grainy TV pool. ViTs jumped ~+0.047 each. |
| 226 | 2026-07-02 | **0.4150** | +0.0028 | **3-seed ensemble** of the full-res refiners (output-averaged). Small variance-reduction gain. **STOPPED HERE** — remaining levers are all <noise-floor; not worth the oracle calls. |

**BEST: `reverse/submission_ens.pt` = 0.4150 (#226).** = V7 base + 7 full-res
learned (Gaussian v1, 3-seed ensemble) + model2,7 learned (color-fixed) + ViT floor from cleaner
learned pool. model3 = V7.

## Ruled out (with evidence — the discipline that avoided the SVD trap)
- **Face-structured noise** (#169, 0.3788, −0.0255): real noise is Gaussian-ish, not
  face-leakage. White-Gaussian v1 is right.
- **model3 color-fix**: 8×8 full color-matrix inversion over-saturates on the real
  gradient (montage-caught) → kept V7's model3.
- **TTA (h-flip)**: refiner already flip-robust from training aug → images unchanged
  → wash. Not oracle-tested.
- **3-seed ensemble** (#226, **0.4150, +0.0028**): output-averaging 3 independently-
  seeded full-res refiners. Small but real gain — offline +0.003 predicted it
  (transferred cleanly this time; variance reduction is bias-free so it doesn't
  suffer the noise-model gap). Confirms the transfer gap is MOSTLY (not entirely)
  bias. Diminishing returns beyond ~3 seeds (variance ↓ as 1/√N).
- **Classical denoisers** (2026-07-02, `denoiser_bench.py`, offline held-out): the
  learned refiner beats EVERY classical denoiser (TV-chambolle/bregman, gaussian,
  median, bilateral, NL-means, wavelet-Bayes/Visu, each strength-swept) by 0.04
  (clean model12) to 0.20 (models 1/4/5/6/8/10) SSIM. Post-processing the refiner
  with any of them slightly HURTS (over-smooths recovered detail). The refiner is
  the best denoiser available — classical swapping is a dead end.
- **Bigger refiner (2× width, base=96 vs 48)** (2026-07-02): model4 held-out
  base96=0.497 vs deployed base48=0.513 — ~0.015 WORSE (2 batches), best plateaued
  early. Capacity is NOT the bottleneck (confirms the bias ceiling); naive "bigger
  network" doesn't help. base=48 guidance-anchored U-Net is the sweet spot.
- Earlier (teammate): SVD subspace (#122, −0.0739), TV over-strength (#45).

## Why 0.4121 is the ceiling for this approach
Offline refined ≈ 0.47 avg (full-res) but real ≈ 0.40 — a ~0.80x transfer ratio.
The gap is the synthetic replica's gradient being cleaner than the real one (a
BIAS we can't remove without real ground truth). Noise-type (v2), ensembling, and
TTA all fail to close a bias gap. Further gains would need either real client-data
statistics (unknown) or an actual ViT reconstruction (infeasible at B=128).

## Pipeline
- `harness.py` — differentiable SSIM loss (matches grader), replica pair-gen
  (best-analytic-candidate-per-face + noise-severity augmentation), honest
  held-out `eval_pipeline`. `sanitize()` drops non-finite candidates.
- `model.py` — guidance-anchored U-Net refiner.
- `train.py` — one model; `fanout.py` — serial local MPS over all 10 analytic models.
- `modal_train.py` — parallel cloud GPUs (ready; blocked on Modal spend limit).
- `build_hybrid.py` — **production builder**: V5 base + overwrite trained models
  (monotonic, zero-regression). Use this for every submission.
- `facebank/{train,val,test}.pt` — 30k CelebA-64, disjoint splits.

## Status / next
- `fanout.py` training all 10 analytic refiners locally (~4.5 hr serial on MPS).
- When ≥4 done: `build_hybrid.py` → validate → submit. Repeat as more land.
- ViTs (9,11): stay on V5 mean-face floor for now (analytic infeasible at B=128;
  optimization is secondary). Order: [1,4,6,12,5,8,10,2,7,3].

---

## LEARNED FLOOR breakthrough (2026-07-02) — 0.4150 → 0.4312 → 0.4481

**Reframe.** The ViTs (and any model with real Aᵢ < 0.45) are not a reconstruction
problem — they're a **coverage** problem. Under Hungarian 1-1 matching against 128
unknown CelebA-like faces, the optimal fixed prediction is the 128-image set S that
maximizes `E_R[hungarian_ssim(S, R)]` over random batches R. This is FACE→FACE SSIM
with **zero gradient-inversion bias**, so offline predicts real ~1:1 (confirmed:
offline +0.017 → real +0.0162 on the ViTs, ~95% transfer, vs the analytic side's ~0.8x).

**What works / what doesn't (all offline, honest train→test):**
- current diverse-face floor: 0.349/0.357
- random 128 faces: 0.301 · FPS (outliers): **0.219** (worst) · facility-location: 0.323
- k-means MEDOIDS (real faces at modes): 0.333 · blur on current floor: no help
- **k-means CENTROIDS (smooth dense-mode prototypes): 0.390** ← the right object
- **LEARNED floor (128 free imgs, Adam on differentiable grader-SSIM, centroid init,
  fresh random 128-batch/step, Modal H100 sweep): 0.451** ← the win
- FPS fails because outliers match typical targets terribly; facility-location breeds
  redundancy under 1-1 matching; the metric must be the grader's own E[Hungarian-SSIM].

**Pipeline:** `learned_floor.py` (self-contained: differentiable SSIM + on-device
pairwise SSIM cost + Hungarian-matched loss; train_floor()), `modal_floor.py` (H100
sweep over lr/nb/tv/seed; best = centroids_lr0.03_nb4 → 0.4511 test), then
`build_floor_submission.py --floor ckpt/floor_sweep_v2.json --models 2,3,7,9,11`.
Best files: `submission_floor.pt` (0.4312, ViTs only), `submission_floor2.pt` (0.4481,
+{2,3,7}).

**Universal-fallback rule:** floor = ~0.45 real on ANY model's truths (shared 200-ID
CelebA distribution). Swap in the floor for any model with real Aᵢ < 0.45. Applied:
{9,11}=0.35, {3}=0.256, {2,7}≈0.42(≈neutral). HELD: model4=0.52 and {1,5,6,8,10,12}≈0.45
(near ceiling — model4 proves the refiner transfers ~fully, so flooring these would
wash/regress).

**Verified (workflow wf_2939c122):** SSIM==skimage grader <9e-6; degeneracy 0 dup pairs,
diverse face-like; method+multisplit generalize (val 0.4455 ≈ test 0.4438, +0.096, ~14×σ,
NOT test-overfit). Montage = clean smooth diverse prototypes.

**Remaining levers — all closed (workflow wf_2939c122, 9 agents):**
- **Better floor: NONE.** Breadth search (over-param prune 192→128 = 0.416; per-cluster
  adaptive blur = 0.406, blur was a literal no-op — a k-means centroid is already the
  SSIM-optimal smooth representative) does NOT beat the gradient-learned floor (0.451).
  0.451 is the fixed-set ceiling (sweep + breadth both plateau there).
- **Set-predictor for ViTs: PROVEN DEAD.** Faithful ViT-tiny from model9's real weights,
  cleaner-than-real synthetic gradients, gradient→128-image DETR: conditioned=0.30 but
  UNCONDITIONAL(grad zeroed)=0.40 → conditioning on the summed B=128 gradient HURTS ~0.10.
  Batch-aggregate ceiling ~0.31 < floor 0.45. No per-image signal survives the sum.
- **0.45-tier flooring:** #538 showed {2,7} (thought 0.42) were already ≈floor (≈neutral),
  so the refined analytic models are genuinely ~0.44-0.45; flooring {1,5,6,8,10,12} would
  wash/regress. model4=0.52 is locked above the floor.

**=> DELIBERATE STOP at 0.4481.** All remaining levers are below the ~0.007 public-noise
floor or proven infeasible. Everything above is offline-verified + oracle-confirmed.
