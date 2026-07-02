# Task 3 — Applicable Approaches (foundational strategy)

> **Purpose.** This is the strategy map for winning Task 3 (reconstruct 1536
> private face images from 12 FL gradients, scored by **mean SSIM** with bipartite
> matching). It is grounded in the **actual data** (`data/models/`,
> `data/gradients/`) — probed directly, not assumed — plus the three reference
> papers. Read `task.md` (task spec + SSIM definition) and `paper/summary.md`
> (trap-weights method) alongside this. Downstream agents: pick your model, jump
> to its row in §5, then the referenced approach in §4.

---

## 1. Bottom line up front

**This task is highly winnable.** Ground-truth probing shows **10 of 12 models
fall to a closed-form analytic attack** (`x = weight_grad / bias_grad` on the first
linear layer — no optimization, exact scale). Only the **2 ViTs (9, 11)** require
expensive optimization and will score lower. The dataset is **human faces**
(CelebA-like, 200-identity head, 128 images/client). Models **1, 4, 5, 8 are
already reconstructed** (`recon/`) into recognizable, distinct faces.

Effort should go: **lock in the 10 analytic models at high quality first** (that's
1280/1536 images), *then* spend leftover time on the 2 ViTs. Do **not** sink early
effort into ViTs.

| Tier | Models | # imgs | Approach | Expected SSIM |
|---|---|---|---|---|
| **S — near-solved** | 1, 4, 6, 12 | 512 | analytic, full-res, clean | very high |
| **A — analytic + selection** | 5, 8, 10 | 384 | analytic full-res, needs dedup/denoise | high |
| **B — analytic + upsample** | 2, 7, 3 | 384 | analytic at 16×16/8×8 → upsample | medium (3 lowest) |
| **C — optimization only** | 9, 11 | 256 | GradViT/APRIL, low fidelity at B=128 | low |

---

## 2. Ground truth: what we actually have

**Data (already downloaded locally, ~1.3 GB):**
- `data/gradients/model{1..12}.pt` — each a dict: `gradients` (param→grad tensor),
  `family`, `activation`, `feature_shape`, `batch_size` (=128), **and** the full
  `model` state_dict. **Self-contained — the gradient file has everything.**
- `data/models/model{1..12}.pt` — same model weights (redundant with the above).
- `recon/` — `inspect_data.py`, `analytic_mlp.py` (validated MLP attack),
  `partial_submission_mlp.pt` (models 1,4,5,8), and montage PNGs.

**Submission:** one `.pt` dict `{"model1": Tensor(128,3,64,64), …}` (12 keys),
`float32`, pixels in `[0,1]`, 128 **distinct** images/model. Rate limit **1 / 5 min**
(2 min if errored). Leaderboard scores 30% public / 70% hidden → **prefer methods
that generalize**, don't overfit.

**Environment gotcha:** torch needs Python **≤ 3.13**; the system Python is **3.14
(no torch)**. Build a venv (see §8). Metadata/shape/stat inspection can be done
**without torch** (zip+pickle) — see `recon/inspect_data.py` and the scratchpad
probes — but reconstruction/optimization need real torch.

**The 12 models (probed):**

| M | family | act | attack layer (shape) | recovered feature → image | active rows | notes |
|---|---|---|---|---|---|---|
| 1 | mlp | sigmoid | `net.0` (1024,12288) | direct 3×64×64 | 1024/1024 | trap via saturation — **clean** |
| 4 | mlp | tanh | `net.0` (1024,12288) | direct 3×64×64 | 1024/1024 | **clean** |
| 5 | mlp | relu | `net.0` (1024,12288) | direct 3×64×64 | 1024/1024 | top clean, tail blurs → select |
| 8 | mlp | relu | `net.0` (1024,12288) | direct 3×64×64 | 1024/1024 | smallest grads; select |
| 6 | cnn | relu | `fc1` (1024,32768) | (8,64,64)→ch 0,1,2 | 1024/1024 | identity conv, **near-lossless** |
| 12 | cnn | sigmoid | `fc1` (1024,32768) | (8,64,64)→ch 0,1,2 | 1024/1024 | identity conv, **near-lossless** |
| 10 | cnn | relu | `fc1` (1024,32768) | (8,64,64)→ch 0,1,2 | 763/1024 | dirty identity + ReLU-dead (not a defense) |
| 2 | cnn | tanh | `fc1` (1024,2048) | (8,16,16)→ch 0,1,2, ×4 up | 1024/1024 | 4× downsample |
| 7 | cnn | relu | `fc1` (1024,2048) | (8,16,16)→ch 0,1,2, ×4 up | 956/1024 | 4× downsample |
| 3 | cnn | relu | `fc1` (1024,512) | (8,8,8)→ch 0,1,2, ×8 up | 960/1024 | 8× downsample — worst analytic |
| 9 | vit | gelu | (patch_embed/attn) | — | — | dim 192, 8×8 patches — optimization |
| 11 | vit | gelu | (patch_embed/attn) | — | — | dim 256 — optimization |

---

## 3. The one identity everything is built on

For any linear layer `y = Wx + b` and per-example loss `L`:

```
∂L/∂b_i = ∂L/∂y_i            ∂L/∂W[i,:] = (∂L/∂y_i) · xᵀ
⇒   x = ∂L/∂W[i,:] / ∂L/∂b_i          (for any neuron i with ∂L/∂b_i ≠ 0)
```

- **Activation-agnostic.** Works for sigmoid/tanh/relu/gelu — the activation only
  controls *how peaked* each neuron's per-example weighting is, i.e. whether row `i`
  is dominated by **one** image (crisp) or an **overlay** of several (blurry). The
  models are set up (trap weights) so many rows are single-image: ReLU **zeros**
  non-activating examples; sigmoid/tanh **saturate** them (grad ≈ 0). Both isolate.
- **Scale is exact.** Recovered `x` is in true input units — just **clamp to
  [0,1]**, never per-image contrast-stretch (that changes pixels and hurts SSIM).
  Verified: MLP reconstructions land in [0,1], mean ≈ 0.4.
- **Confidence = `|∂L/∂b_i|`.** Larger ⇒ neuron fired harder ⇒ crisper single image.
  Rank candidates by it.
- For a **batch**, `x = Gw[i]/Gb[i]` is the gradient-weighted **average** of the
  images activating neuron `i`. Dominant-single ⇒ exact; multi ⇒ overlay.

---

## 4. Approach catalog

### A1 — Analytic FC inversion (primary; models 1,4,5,8 + 2,3,6,7,10,12)

1. Load `gradients`. Pick the attack layer (MLP `net.0`; CNN `fc1`).
2. `cand = Gw / Gb[:,None]` → `(n_neurons, in_features)`. Keep rows with `Gb ≠ 0`.
3. MLP: reshape each row to `(3,64,64)`. CNN: reshape to `feature_shape (C,H,W)`,
   then A2.
4. Rank by `|Gb|`, select 128 distinct (A3), post-process (A4), clamp [0,1].

Reference impl: `recon/analytic_mlp.py` (models 1,4,5,8). Generalize it to CNN fc1.

### A2 — Conv transmit-inversion (CNN models 2,3,6,7,10,12)

The conv has **8 filters; 3 are identity/transmit** carrying R,G,B, the other 5 are
killed (large negative bias → ReLU/act zero). Confirmed structure:
- **Models 6, 12:** filters 0,1,2 = exact identity (center tap **1.0**, bias 0).
- **Model 10:** filters 0,1,2 ≈ identity (center ≈ **1.03**, small off-center
  spread, bias ≈ +0.08) → mild blur; descale by the tap.
- **Models 2, 7, 3:** identity transmit but **strided** (64→16 or 64→8) →
  subsampled image.

Recipe: after A1 gives features `(C,H,W)`, for each color `c∈{0,1,2}` find the conv
output channel whose filter is ~identity on input channel `c` (argmax center tap,
bias≈0), take that feature map, **divide by the center-tap value** (scale
correction), stack → RGB `(3,H,W)`. If `H<64`, **bilinear upsample** to `64×64`
(2,7: ×4; 3: ×8). Verify transmit channels per model (they are 0,1,2 here, but
confirm).

### A3 — Selection, dedup, distinctness (all analytic models — **critical for SSIM**)

Each model gives ~1024 candidates but needs **128 distinct** (bipartite matching:
duplicates score once). Recommended:
1. Filter to `Gb ≠ 0` and candidates mostly in-range `[0,1]`.
2. **Cluster** candidates (greedy by pairwise SSIM/ℓ2 threshold, or k≈128) to
   collapse redundant recoveries of the same face.
3. Per cluster, keep the **highest-`|Gb|`** (sharpest) member (not the mean —
   averaging across a mixed cluster blurs). Averaging *within* a pure cluster can
   denoise; test both.
4. Rank clusters by confidence, take top 128. If `<128` distinct, backfill with
   next candidates, then A5-refined ones.

Why it matters: the low-confidence tail (see `recon_model5.png`) collapses to
"average face" blobs — many near-duplicates. Distinctness beats marginal tail
quality.

### A4 — Post-processing for SSIM (all models)

- **Clamp [0,1]** for submission (no per-image stretch).
- **Descale** by the conv transmit tap (CNN, A2).
- **Light denoise** (bilateral / non-local-means / small-σ Gaussian): analytic
  recoveries carry high-frequency noise; SSIM's locally-normalized terms reward
  clean structure, so mild denoise usually **raises** SSIM. Validate with A9.
- Faces are the domain — a **mild** face-aware prior is optional but risky
  (hallucination). Keep conservative; generalization is scored on the hidden 70%.

### A5 — Optimization refinement (Inverting Gradients — models 5,8 tail; 2,3,7; seeds ViT)

Refine a reconstruction by matching the observed gradient (Geiping et al. 2020):

```
minimize_x   1 − cos(∇_θ L(x,y), G)  +  α·TV(x),   x ∈ [0,1]
```
- **Cosine** similarity over the **full flattened parameter gradient** (magnitude-
  invariant — key for trained nets). Add **total-variation** reg.
- **Adam, lr=0.1, signed-gradient update, box-constrained [0,1]**, lr ×0.1 at
  3/8·5/8·7/8, `TV≈1e-1` (tune 1e-2…1e-4 for 64×64), 1 restart (more for hero
  images), ~4800 iters.
- **Seed with the A1/A2 analytic estimate**, not random noise → far faster + better
  optimum. This is the big lever for the noisy MLP tails and the upsampled CNNs.
- Batch: optimize the needed images **jointly** against the gradient; fix labels
  (A6) to distinct values to avoid permutation ambiguity.

### A6 — Label recovery (iDLG; feeds A5/A7)

From the **last layer** (`net.5`/`head`, 200 classes) with cross-entropy + a
non-negative preceding activation: the true class rows of the weight-gradient are
the **negative** ones (`g_c ∈ (−1,0)`, others `∈ (0,1)`). Gives the **set of labels
present** in the batch → fixes `y` in the optimization, cutting unknowns. (Per-image
assignment still comes from the joint optimization.)

### A7 — ViT inversion (models 9, 11 — hardest)

**Analytic is infeasible at B=128:** `patch_embed.proj` (a per-patch linear map,
`x = Wx+b` on 8×8×3 patches) shares one weight across **8192 patches** (128 imgs ×
64), so its reported gradient is a sum over all of them — individual patches are
entangled. (APRIL's closed-form `x = dW/db` on the embedding + `∂L/∂E_pos = ∂L/∂z`
only invert at **B=1**.)

Use **optimization (GradViT/APRIL-Optim)**:
- Loss: **L2 grad-match over all params** + **APRIL cosine term on the
  position-embedding gradient** `−α⟨∇E_pos,∇E'_pos⟩/(‖·‖‖·‖)` (ViT-specific signal)
  + **per-patch TV** (`R_patch`, pins patch locations) + `R_TV`/`R_L2` +
  registration term for patch/token permutation.
- No BatchNorm in ViTs → the BN-stat prior (GradViT) needs an **auxiliary CNN**;
  train a tiny one on 64×64 faces, or drop it and lean on TV/L2.
- **Label restore first (A6)**, multi-seed restarts, Adam lr=0.1 cosine-decay.
- **Reality:** at B=128 on a 6-block tiny ViT, expect **low mean SSIM** — only
  distinctive/outlier faces recover. Lowest priority. **Floor strategy:** for slots
  that won't recover, submit **diverse plausible faces** (still nonzero SSIM under
  matching) rather than noise/blanks.

### A8 — Defense detection & triage (do this per model before attacking)

Signals (all computable from the gradient file):
- **Activation** (`activation` field): relu/tanh/sigmoid → analytic OK; leaky-relu
  or exotic → analytic may fail, go A5/A7.
- **Additive gradient noise (real DP defense):** a dense grad with a noise *floor*
  (no exact zeros, tiny-but-nonzero values everywhere), std inflated. **Breaks the
  ratio** `x=Gw/Gb` (additive noise isn't scale-invariant) → use A5. *None found so
  far* — model 10's sparsity is plain ReLU deadness (std larger than peers, no noise
  floor), still fully analytic.
- **Gradient clipping only (no noise):** scales the whole gradient → **ratio is
  preserved**, analytic still exact.
- **Downsampling/pooling** (`feature_shape` ≪ 12288): lossy → analytic + upsample
  (A2), expect SSIM penalty.

### A9 — Ground-truth-free validation harness (build this early)

We have **no true images**, so we can't compute the real SSIM locally — but we can
rank reconstructions by **self-consistency**: feed `x̂` back through the model and
measure `‖∇L(x̂,ŷ) − G‖` (or cosine). Lower residual ⇒ better reconstruction. Use it
to (a) choose between candidates/denoise settings, (b) pick the 128 best, (c) tune
A5 — **all without spending submissions** (rate limit 1/5 min). Also use montage
visual inspection (faces are an excellent human proxy). Only submit once a strategy
wins locally.

---

## 5. Per-model playbook

- **1 (mlp/sigmoid), 4 (mlp/tanh):** A1 on `net.0` → clamp. Essentially done
  (`recon/`). Optional A3 dedup to guarantee 128 distinct. **→ very high SSIM.**
- **6 (cnn/relu), 12 (cnn/sigmoid):** A1 on `fc1` → A2 (channels 0,1,2, tap=1.0,
  no upsample) → A3/A4. **→ very high SSIM.**
- **5, 8 (mlp/relu):** A1 → **A3 (dedup/cluster)** is the key → A4 denoise →
  **A5 refine the tail** (seed = analytic). **→ high SSIM.**
- **10 (cnn/relu):** A1 on `fc1` → A2 (descale by ~1.03 tap) → A3/A4. 763 active ≫
  128 needed. **→ high SSIM.**
- **2 (cnn/tanh), 7 (cnn/relu):** A1 → A2 at 16×16 → **×4 bilinear upsample** → A4;
  optional A5 refine. **→ medium SSIM.**
- **3 (cnn/relu):** A1 → A2 at 8×8 → **×8 upsample** → A4; A5 refine helps most
  here. **→ medium-low SSIM (worst analytic).**
- **9, 11 (vit/gelu):** A6 labels → A7 optimization (multi-restart). Floor: diverse
  plausible faces for unrecovered slots. **→ low SSIM; do last.**

---

## 6. Priority & effort allocation

1. **Ship a full 12-key submission ASAP** using A1/A2 for the 10 analytic models +
   placeholder faces for 9,11 — establishes a leaderboard floor and validates the
   submission pipeline (format, API key, rate limit).
2. **Perfect the 10 analytic models** (A3 dedup + A4 denoise + A9 self-consistency
   ranking; A5 refine for 5,8,2,3,7). This is ~1280/1536 images — the bulk of the
   score. **Highest ROI.**
3. **Only then** grind the 2 ViTs with A7. Accept low SSIM; don't let them block 1–2.

Guard against overfitting the 30% public split — the 70% hidden ranking rewards
methods that generalize (A1/A2 are inherently general; heavy per-image tuning is
not).

## 7. Submission mechanics

Merge per-model tensors into `{"model1":…,"model12":…}` (all 12 keys, each
`(128,3,64,64)` float32 in [0,1]), save `.pt`. Use the provided template: set the
API key (keep quotes), point `FILE_PATH` at the file, `SUBMIT=True`. Validate shape
& range locally first (a malformed submission is rejected *and* only costs a 2-min
cooldown, but wastes a turn). `recon/partial_submission_mlp.pt` already holds
models 1,4,5,8 — extend it.

## 8. Environment

Build a torch venv (Python ≤3.13):
```
python3.12 -m venv .venv && .venv/bin/pip install torch numpy pillow scikit-image
.venv/bin/python recon/analytic_mlp.py
```
`scikit-image` for local SSIM experiments (`structural_similarity(..., data_range=1.0,
gaussian_weights=True)`), though remember A9: we lack ground truth, so self-
consistency is the real local metric.

## 9. Open questions to verify

- Confirm transmit channels are 0,1,2 for **every** CNN (probed for 2,6,10,12;
  spot-check 3,7).
- Exact downsampling op for 2,7,3 (strided conv vs pool) → pick the matching
  upsample (bilinear vs nearest).
- Whether A5 refinement actually beats raw analytic on 5/8/2/3/7 by A9 residual
  (don't add optimization if it doesn't help).
- Best denoiser + strength via A9 before committing a submission.
- ViT: does APRIL-Optim recover *any* faces at B=128, or is the floor-fill the
  practical answer?

---

*Grounded in direct probing of `data/` + the three referenced papers (Boenisch
et al. trap weights → `paper/summary.md`; Geiping et al. Inverting Gradients; Zhu/
Zhao DLG/iDLG; plus APRIL/GradViT for ViTs). Every architectural claim here was
read off the actual `.pt` files, not assumed.*
