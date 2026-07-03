# Task 3 — Hand-off to the next coding agent

You are taking over Task 3 (FL Data Reconstruction). **Read this whole file first.**
It is self-contained: current state, how everything works, what's ruled out, and a
concrete plan for the next experiment (a gradient→image set-prediction model). The
previous agent's context maxed out; this is the continuity doc.

---

## 0. TL;DR

- **Task:** reconstruct 1536 private face images (12 models × 128 images, RGB 64×64)
  from the FL gradient each model produced. Score = **mean SSIM with Hungarian
  (optimal one-to-one) matching** per model. Public leaderboard = 30% of data;
  **final ranking uses the hidden 70%** → prefer methods that GENERALIZE.
- **Current team best: `0.4150`** (submission #226). Best file:
  **`task3/reverse/submission_ens.pt`**. Session path: 0.3367 → 0.3559 → 0.3995 →
  0.4042 → 0.4121 → **0.4150**.
- **Winning method (this `reverse/` track):** keep the exact analytic attack as the
  front-end, replace hand-tuned TV denoise with a **learned per-model U-Net refiner**
  trained on the synthetic replica; ViTs use a diverse-face floor.
- **Your job:** try a **gradient→image set-prediction model**, primarily to beat the
  ViT floor (models 9, 11 — the only remaining headroom). Optionally test it on the
  analytic models, but expect it to tie/lose there (analytic is exact). Cap it at a
  small number of oracle submissions — the rate limit is shared and contended.

---

## 1. Environment & mechanics (verified)

- **Python/torch:** system Python is 3.14 (NO torch wheels). Use the venv:
  `task3/.venv/bin/python` (torch 2.12.1, **MPS** available locally; no CUDA locally).
- **Compute:** **Modal is authenticated** (`~/.modal.toml`), workspace spend limit
  raised. Use **H100** GPUs. The training app is `reverse/modal_train.py` — it bakes
  the code + face bank + gradients into the image and fans out per-model jobs in
  parallel (~6 min for 10 models). Local MPS also works (serial, ~25 min/model).
- **Data (already local):** `dataset/models/model{1..12}.pt` (state_dicts),
  `dataset/gradients/model{1..12}.pt` (dict: `gradients`, `family`, `activation`,
  `feature_shape`, `batch_size`=128, and the model). Face bank for training:
  `reverse/facebank/{train,val,test}.pt` = 30k CelebA-64 uint8, disjoint splits.
- **Submission:** a `.pt` dict with EXACTLY keys `model1..model12`, each tensor
  `(128,3,64,64)` float32 in `[0,1]`, finite, file ≤ 300 MB (~75 MB typical).
  - Validate (never skip): `.venv/bin/python dataset/submission_template.py <file>`
  - Submit: `source cluster/team_config.sh && .venv/bin/python dataset/submission_template.py <file> --submit`
    (reads `CISPA_API_KEY` from the sourced config — never hardcode/guess it).
  - **Rate limit: 1 / 5 min, shared across the whole team key and CONTENDED** (a
    teammate agent submits too). Expect 429s; retry with backoff. Occasional upload
    TimeoutErrors — just retry. Leaderboard keeps your **best public** score, so a
    submission can never LOWER standing.
  - The response JSON gives the public score immediately:
    `{'submission_id', 'score', 'previous_best', 'delta', 'improved'}`.
- **Folder isolation (IMPORTANT):** this learned track lives entirely in
  `task3/reverse/`. Another agent owns `task3/recon/` (analytic + TV + CNN color-fix +
  ViT floor). **Only READ from `recon/`** (`recon/lib.py`, `recon/replica.py`,
  `recon/submission_v7.pt`); never write there. Keep your new work in `reverse/`.
  Log every submission in the shared `task3/SUBMISSIONS.md` (append; re-read first,
  the other agent edits it concurrently) and in `reverse/RESULTS.md`.

---

## 2. The scoring metric (what you optimize)

Canonical MSSIM: 11×11 Gaussian window σ=1.5, `data_range=1.0`, per-channel mean.
Per model: Hungarian assignment maximizing total SSIM between your 128 predictions
and the 128 true images (1-to-1, so **128 DISTINCT good reconstructions matter** —
duplicating one good face is wasted). Then mean over all 1536.

Reuse these (in `recon/lib.py`, on `sys.path` via `reverse/harness.py`):
- `lib.ssim_matrix(pred, truth)` → (P,T) SSIM matrix, fast, matches skimage.
- `reverse/harness.py::hungarian_ssim(pred, truth)` → (mean, matched) using scipy.
- `reverse/harness.py::ssim_per_image(pred, target)` → **differentiable** per-image
  SSIM (use for training losses).

---

## 3. Ground truth on the 12 models (probed from the real files)

Dataset = 64×64 RGB **faces** (CelebA-like, 200-identity head, B=128/client).

| # | family | act | attack layer / feature | tier | current handling |
|---|--------|-----|------------------------|------|------------------|
| 1 | mlp | sigmoid | `net.0` (1024,12288) → 3×64×64 | easy | learned refiner (3-seed ensemble) |
| 4 | mlp | tanh | `net.0` | easy | learned refiner (ensemble) |
| 5 | mlp | relu | `net.0` | med | learned refiner (ensemble) |
| 8 | mlp | relu | `net.0` | med | learned refiner (ensemble) |
| 6 | cnn | relu | `fc1` → (8,64,64) transmit ch → 3×64×64 | med | learned refiner (ensemble) |
| 10 | cnn | relu | `fc1` (8,64,64), sparse | med | learned refiner (ensemble) |
| 12 | cnn | sigmoid | `fc1` (8,64,64) | med | learned refiner (ensemble) |
| 2 | cnn | tanh | `fc1` (8,16,16) → upsample | hard | learned refiner (color-fixed front-end) |
| 7 | cnn | relu | `fc1` (8,16,16) → upsample | hard | learned refiner (color-fixed front-end) |
| 3 | cnn | relu | `fc1` (8,8,8) → upsample | hardest | **V7's color-fix+TV** (learned over-saturates here) |
| 9 | vit | gelu | patch 8×8→dim192, 65 tokens(+cls), 6 blocks | ★ | **diverse-face floor** (~0.36) |
| 11 | vit | gelu | patch 16×16→dim256, 16 tokens(mean-pool), 8 blocks | ★ | **diverse-face floor** (~0.36) |

**Analytic attack (models 1–8,10,12):** for a linear layer `y=Wx+b`,
`x̂_i = dW[i,:]/db[i]` recovers the image dominating neuron i (trap weights make one
image dominate → clean). 1024 neurons for 128 images → over-complete; select 128
distinct. CNNs: attack `fc1`, reshape to feature map, pull the 3 identity "transmit"
conv channels, undo activation+conv, upsample. All in `recon/lib.py::candidates()`.

**Why ViTs are blocked:** `patch_embed.proj` weight is SHARED across all patches of
all images, so its gradient is a **sum over 128×64=8192 patches** (model 9). You
can't isolate a single patch, let alone reassemble patches into 128 ordered images.
Analytic embedding inversion only works at B=1. → optimization or a learned model.

---

## 4. The current winning pipeline (`reverse/`) — how it works

Front-end (exact) → learned refiner (denoise) → assemble.

1. **`reverse/harness.py`** — the core library:
   - `attack_dispatch(i, gdict, fixed)` → analytic candidates (uses `cnn_fix` color
     matrix for downsampled CNNs when `fixed`).
   - `sanitize(cand, conf)` — drop non-finite candidates (relu models divide by ~0
     bias-grad → Inf/NaN). No-op on real gradients.
   - `gen_batch` / pair generation: run REAL fwd/bwd on 128 known faces
     (`replica.synth_gradients`), attack, match each face to its best analytic
     candidate (L2 nearest) → `(noisy_candidate, true_face)` training pair.
   - `ssim_per_image` (differentiable loss), `ssim_loss = (1-SSIM)+0.15·L1`.
   - `eval_pipeline(i, faces_val, refiner, ...)` — HONEST held-out eval: real
     fwd/bwd on held-out faces → attack → **calibrate noise to the real gradient's
     severity** (`replica.match_noise` to `real_inr(i)`) → select 128 → refine →
     Hungarian SSIM. This is what predicts the oracle.
2. **`reverse/model.py`** — `UNetRefiner`: guidance-anchored U-Net. Feeds the net a
   Gaussian-smoothed guidance channel and **anchors the residual to that smoothed
   base** (`out = sigmoid(net([noisy,gauss(noisy)]) + logit(gauss))`). This was THE
   trick: at real noise, raw recon ≈ 0 SSIM and smoothing already gets ~0.30, so
   anchoring to the smooth base means the net starts at the baseline and only ADDS
   detail. Downsampled CNNs use `anchor="input"` (super-resolution, not denoise).
3. **`reverse/train.py`** — trains one model's refiner. Builds the pair pool, calibrates
   the training-noise scale to the real gradient (`find_noise_scale` → `a_star`),
   trains with SSIM+L1 loss + noise-severity augmentation + hflip. Args: `--model
   --epochs --base --anchor --guide_sigma --fixed --noise_type --seed --tag`.
   Saves `ckpt/refiner_model{i}{tag}.pt` + `result_model{i}{tag}.json`.
4. **`reverse/modal_train.py`** — Modal fan-out (H100, parallel). Per-model config
   (`FULL`/`DOWN`). Run: `.venv/bin/python -m modal run reverse/modal_train.py
   --models 1,4,5,8,6,10,12 --seed 0 --tag ""`. Downloads checkpoints to `ckpt/`.
5. **`reverse/build_hybrid.py`** — assembles the submission. Starts from the current
   team best base (`recon/submission_v7.pt` or better) and OVERWRITES a model with
   the learned refiner ONLY IF it beats that model's TV baseline offline (gated on
   `result_model{i}.json`). Supports `--models`, `--base`, `--tag`, `--margin`,
   `--ensemble ,_s1,_s2` (output-average seeds), `--tta`. This is how every submission
   was built.
6. **`reverse/cnn_fix.py`** — color/upsampler-fixed analytic front-end for downsampled
   CNNs (2,3,7): inverts the full 3×3 conv color matrix (fixes magenta cast) + bicubic
   upsample. Ported from the recon-track `cnn_downsample.py` so it also works on
   synthetic gradients (needed for training).
7. **`reverse/build_facebank.py`** — built the 30k CelebA-64 bank (already run).

**The current best (`submission_ens.pt` = 0.4150)** = V7 base + models {1,4,5,8,6,10,12}
learned (Gaussian, 3-seed ensemble) + {2,7} learned (color-fixed) + {3} = V7 +
{9,11} = ViT diverse floor rebuilt from our cleaner learned faces.

---

## 5. Ruled out — DO NOT re-tread (all evidenced on the oracle)

- **Face-structured training noise** (#169, 0.3788, −0.0255): hypothesis was real
  gradient noise = face-leakage from the batch. Oracle says NO — real noise is
  Gaussian-ish. White-Gaussian training is correct.
- **model3 color-fixed learned**: the 8×8 full color-matrix inversion over-saturates
  into garbage on the REAL gradient (montage-caught). Kept V7's model3. → **always
  montage-inspect real reconstructions before submitting.**
- **TTA (h-flip averaging):** refiner already flip-robust from training aug → images
  unchanged → wash.
- **Extra ensemble seeds:** 3-seed gave +0.0028; variance falls as 1/√N, so 5-seed
  ≈ +0.001 more — below the noise floor. Stopped at 3.
- **SVD rank-128 subspace projection** (#122, recon track, −0.0739): looked +0.10 on
  the harness, DESTROYED real signal. **Lesson: don't trust harness-only structural
  tricks.** Our learned refiner is different — it's a face-prior denoiser, de-risked
  by a model1-only oracle test (#81, +0.0089) BEFORE scaling.
- **Optimization/grad-matching refinement** (recon track, earlier): DROPPED — for
  models where analytic works, grad-matching finds other gradient-consistent NOISY
  solutions (cosine↑ but SSIM↓).

**Two hard truths about the offline harness:**
1. It OVER-predicts: real gain ≈ 50–65% of offline gain (the synthetic replica's
   gradient is cleaner than the real one even after inr calibration — a BIAS we can't
   remove without real ground truth). So the offline→real gap on the full-res models
   (offline ~0.47 → real ~0.40) is bias-dominated and largely irreducible.
2. It is RELIABLE for *ranking directions* (it correctly predicted denoise, the
   refiner, the ViT-floor, and the ensemble all help; and correctly is the reason we
   validate offline before every oracle call). Trust relative comparisons, not
   absolute numbers.

**Only publicly-detectable gains matter for the final ranking.** Public-split SE ≈
0.15/√461 ≈ **0.007**. The leaderboard keeps the best *public* submission, and that
submission is what gets hidden-scored. So a sub-0.007 improvement won't become the
leaderboard best and won't reach the final ranking. Don't spend oracle calls on
changes your offline eval says are < ~0.007 real.

---

## 6. YOUR TASK: gradient→image set-prediction model

### 6.1 Goal & realistic expectations
Primary target: **beat the ViT floor (models 9, 11, currently ~0.36 each)** — the
only place with real headroom. Secondary/optional: test it on the analytic models
(expect it to tie or lose vs analytic+refine; keep per-model winner).

**Honest ceiling for the ViTs:** the aggregated gradient is a SUM over 128 images
(and 8192 patches). Summation is lossy — no method can recover what the sum didn't
preserve. A learned model beats the *generic* floor only to the extent the gradient
constrains the batch (its mean, diversity, few distinctive faces). Realistic
outcome per ViT: **~0.36–0.42** (i.e. **+0 to ~+0.015 overall**, most likely low
end); non-trivial chance it just ties the floor; small chance it mode-collapses
below the hand-built diverse floor. This is a research SWING, not a grind. Cap at
one built model + a couple oracle checks.

### 6.2 Data (unlimited — this is the whole point)
For model i, generate `(gradient, 128 faces)` pairs:
```python
import harness as H  # from reverse/, puts recon/ on path
faces = H_load_128_random_faces_from_bank()          # reverse/facebank/train.pt, uint8/255
labels = torch.randint(0, 200, (128,))
gdict = H.replica.synth_gradients(i, faces, labels)  # REAL fwd/bwd through model i
# gdict: {param_name -> grad tensor}, same keys as dataset/gradients/model{i}.pt['gradients']
# target = faces (the 128 known inputs); input = gdict
```
30k faces → ~230 disjoint batches; with random sampling + hflip/jitter augmentation
you have effectively unlimited pairs. Generate on Modal (fast). Keep `val.pt`/`test.pt`
faces STRICTLY held out for eval.

### 6.3 Gradient featurization (input encoder)
The gradient is large & heterogeneous. Don't flatten everything blindly.
- **ViTs:** the most image-informative tensors are `patch_embed.proj.weight` &
  `.bias` grad, `pos_embed` grad, `head.weight`/`.bias` grad, and the first block's
  grads. Per-tensor: normalize (LayerNorm), flatten, project to a common width with a
  small MLP, then treat each as a token → a transformer encoder produces the "memory".
- **Analytic models (if you try them):** DON'T feed the raw gradient — feed the 1024
  analytic candidates (`H.attack_dispatch(i, gdict)`) as a token set (each candidate
  is a noisy image → a small CNN encoder per candidate). The learned model then does
  joint selection+refinement over the candidate set. This is the only way a learned
  model could beat analytic+refine (better joint 128-distinct selection). Still expect
  marginal.

### 6.4 Architecture (DETR-style set predictor)
- Encoder: gradient tokens → transformer encoder → memory.
- **128 learned query embeddings** → transformer decoder (cross-attn to memory) →
  128 latent vectors.
- Shared CNN decoder: latent (1×1) → upsample to 3×64×64, final sigmoid → 128 images.
- Output is a SET (no canonical order).

### 6.5 Loss (this is the crux — get it right)
Permutation-invariant, matching the grader:
1. Compute the (128 pred × 128 true) SSIM cost matrix with `lib.ssim_matrix`
   (detach for matching).
2. Hungarian match (`scipy.optimize.linear_sum_assignment` on `-cost`).
3. Loss on matched pairs: `(1 - ssim_per_image(pred_matched, true_matched)) +
   0.15·L1`. `ssim_per_image` is differentiable (in `harness.py`).
Watch for mode collapse (all queries → same face). Add a diversity regularizer or a
small L2 push apart if it collapses.

### 6.6 Training & eval
- Train per-model on Modal H100 (extend `modal_train.py`, or write `reverse/setpred_*.py`).
- Eval: on HELD-OUT val faces, `hungarian_ssim(pred_128, val_128)`. For ViTs there's
  no analytic noise to calibrate — you invert the raw gradient directly. **Remember
  the offline optimism** (synthetic gradient cleaner than real) → discount offline by
  ~40% when guessing the real number, and montage-inspect the REAL reconstruction
  (invert `lib.grads(i)['gradients']`) before submitting.
- Integration: add a mode to `build_hybrid.py` that, for a model where the set-predictor
  wins offline vs current best, uses the set-predictor's 128 outputs directly. For
  ViTs the input is the ONE real gradient → 128 faces = that model's submission slot.
- Submit via the retry pattern (`reverse/submit_bg.sh <file>` runs a robust
  backoff-retry; or inline). Compare to 0.4150. Keep only if it beats it publicly.

### 6.7 Pitfalls specific to this experiment
- The ViT true faces at inference are model 9/11's actual private images; you train on
  CelebA and apply to the real gradient → relies on CelebA being close to the target
  distribution (it is — "CelebA-like"). Generalization matters (hidden 70%).
- **Distinct WRONG faces score negative on the structure term.** If the set-predictor
  can't recover a face, it should output a BLURRY/generic face (like the floor), not a
  confident wrong one. Consider a per-slot confidence → blend toward the floor for
  low-confidence slots. This protects against regressing below 0.36.
- Keep the current 0.4150 submission untouched as the fallback; only swap a model if
  the set-predictor beats it. Leaderboard keeps best, so you can't lose standing —
  but don't waste contended oracle calls on offline-marginal builds.

---

## 7. Quick command reference
```bash
cd task3
V=.venv/bin/python
# train all analytic refiners in parallel on Modal (existing pipeline):
$V -m modal run reverse/modal_train.py --models 1,4,5,8,6,10,12,2,7,3 --seed 0 --tag ""
# build current-best-style submission (V7 base + learned overwrite, gated):
$V reverse/build_hybrid.py submission_out.pt --base reverse/submission_ens.pt --models 1,4,5,8,6,10,12
# validate + submit:
$V dataset/submission_template.py reverse/submission_out.pt
source cluster/team_config.sh && $V dataset/submission_template.py reverse/submission_out.pt --submit
# probe a model's gradient structure:
$V -c "import torch; g=torch.load('dataset/gradients/model9.pt',weights_only=False); print(g['family'],g['feature_shape']); [print(k,tuple(v.shape)) for k,v in g['gradients'].items()]"
```

## 8. Files map (`task3/reverse/`)
- `harness.py` — attack dispatch, sanitize, pair-gen, differentiable SSIM, held-out eval.
- `model.py` — guidance-anchored U-Net refiner.
- `train.py` — per-model refiner training (args: model/epochs/base/anchor/guide_sigma/fixed/noise_type/seed/tag).
- `modal_train.py` — Modal H100 fan-out (parameterized: models/noise_type/ntrain/epochs/tag/seed).
- `build_hybrid.py` — **submission assembler** (base + gated per-model learned overwrite; ensemble/tta/tag/margin).
- `cnn_fix.py` — color/upsampler-fixed front-end for downsampled CNNs (2,3,7).
- `build_reverse.py` — older assembler (learned-or-TV-fallback); prefer `build_hybrid.py`.
- `build_facebank.py` — built `facebank/{train,val,test}.pt` (done).
- `facebank/` — 30k CelebA-64 uint8, disjoint splits.
- `ckpt/` — `refiner_model{i}{tag}.pt` + `result_model{i}{tag}.json`.
- `submission_ens.pt` — **CURRENT BEST (0.4150)**. `submission_vitfloor.pt` (0.4121),
  `submission_v3.pt` (0.4042) kept for reference.
- `RESULTS.md` — the learned-refiner log (offline table, submissions, ruled-out).
- `submit_bg.sh` — robust backoff-retry submit helper.

Shared (read-only for you except SUBMISSIONS.md): `recon/lib.py`, `recon/replica.py`,
`recon/submission_v7.pt`, `task3/SUBMISSIONS.md`, `cluster/team_config.sh`,
`task3/task.md` (source of truth for the task).

---

*Bottom line: 0.4150 is a strong, well-generalizing result via a learned per-model
refiner on an exact analytic front-end. The gradient→image set-predictor is the one
principled swing left, aimed at the ViTs. Build it once, montage-check it, offline-gate
it, and oracle-test sparingly. Don't chase sub-0.007 gains — the rate limit is shared
and contended.*
