# When the Curious Abandon Honesty: Federated Learning Is Not Private

> **Source-of-truth summary of `paper/curious_abandon_honesty.pdf`** (Boenisch,
> Dziedzic, Schuster, Shamsabadi, Shumailov, Papernot — IEEE EuroS&P 2023,
> arXiv:2112.02918v2). Read this instead of the PDF. It is written to help you
> solve **Task 3 (FL data reconstruction from gradients)** — see `../task.md`.
> Everything below is oriented toward *actually reconstructing the 1536 images*.
> If you find a discrepancy with the PDF, the PDF wins — fix this file.

---

## 0. TL;DR (the 90-second version)

- In FL, a client sends the **gradient** of the loss w.r.t. model weights. For
  the **first fully-connected (linear) layer**, that gradient *literally
  contains a rescaled copy of the input*.
- **The money formula:** for neuron `i` of a linear layer `y = Wx + b` with
  ReLU, the recovered input is
  **`x = (∂L/∂W[i,:]) / (∂L/∂b[i])`** — an elementwise divide of the weight-row
  gradient by the bias gradient. **No optimization, no labels, exact (ℓ₂ = 0).**
  This works for *any* neuron whose bias gradient is non-zero **and which was
  activated by exactly one example in the batch**.
- In a batch of `B` inputs, a neuron's gradient is the **overlay (weighted sum)
  of all inputs that activated it**. If only *one* input activates it, that
  input pops out cleanly. If several do, you get a blurry superposition.
- **Trap weights** = an adversarial weight initialization for that first FC
  layer that *maximizes the number of neurons activated by exactly one input*,
  so you recover many distinct inputs from one batch gradient. It works by
  making each neuron's weighted input usually-negative (killed by ReLU), so only
  a rare single input flips it positive.
- **Success on high-dim images (ImageNet, 224×224×3):** ~**45–58%** of a
  `B=100` batch reconstructed *perfectly* with trap weights (vs ~22% passive).
  Task 3's images are 64×64×3 — same regime, natural images → **use `s ≈ 0.95–0.99`.**
- **Some Task 3 models have defenses.** Analytic extraction breaks under
  **additive gradient noise (DP), non-ReLU/leaky-ReLU activations, huge batches /
  gradient averaging, and lossy pooling**. For those, fall back to
  **optimization-based** reconstruction (DLG / iDLG / Inverting Gradients).
  → **Triage every model before committing to an attack.**

---

## 1. Setting & threat model (what you are)

- **Federated learning (FL):** `N` clients each keep data local. A central party
  sends the shared model `f_W`; each selected client `u_i` computes a gradient
  `G_i = ∇_W L((X_i, Y_i))` on **one mini-batch** of its local data and returns
  it. The server averages: `G = (1/M) Σ G_i`, then `W ← W − ηG`. FL is *marketed*
  as private because raw data "never leaves the device."
- **You are the central party** — *honest-but-curious at minimum, explicitly
  allowed to be actively malicious.* You have **white-box control**: you choose
  the architecture, you set/read the weights, and you read every returned
  gradient. This is exactly the attacker FL claims to defend against.
- **The attacker knows the data domain and dimensionality** (it picks the task
  and instantiates the model). Standard assumption: **input features are scaled
  to `[0, 1]`** (matches Task 3's required pixel range).
- **Active attack, in one line:** before dispatching the model, the server
  overwrites the first FC layer's weights with **trap weights**; this forces the
  returned gradient to isolate individual private examples, which the server then
  reads off directly. It can target only some users / some rounds for stealth.

---

## 2. The core leak — exact single-input reconstruction (passive, no tricks)

This is the foundation. It requires **only** a fully-connected layer that is
preceded only by FC layers and has a bias `b` (the *first* layer is the ideal
case, where reconstructing the input = reconstructing the raw image).

For neuron `i` with pre-activation `y_i = w_iᵀx + b_i` and `ReLU(y_i)`, assuming
`w_iᵀx + b_i > 0` (neuron active):

```
∂L/∂b_i   = ∂L/∂y_i                    (since ∂y_i/∂b_i = 1)          (Eq. 4)
∂L/∂w_iᵀ  = (∂L/∂y_i) · xᵀ = (∂L/∂b_i) · xᵀ                          (Eq. 5)
```

Therefore, whenever `∂L/∂b_i ≠ 0`:

```
    ┌─────────────────────────────────────────────┐
    │   xᵀ = (∂L/∂b_i)⁻¹ · (∂L/∂w_iᵀ)              │   (Eq. 6)
    │   i.e.  x = weight_row_grad / bias_grad      │
    └─────────────────────────────────────────────┘
```

Key facts for implementation:
- The scaling factor is `∂L/∂b_i`, which is *sitting right there in the bias
  gradient*. Read it, invert it, multiply the weight-row gradient by it. **Zero
  cost, no optimization, exact.**
- **The bias VALUE is irrelevant** — you need the bias *gradient* `∂L/∂b_i` to be
  non-zero, which happens whenever the neuron fired for ≥1 example. Bias can be 0.
- **Eq. 6 is a ratio → scale-invariant.** Multiplying the whole gradient row by
  any per-neuron scalar (e.g. a DP-SGD per-example clip factor, or a benign
  global learning-rate/loss scaling) does **not** change `x`. Only *additive*
  perturbations (noise) or *mixing* (overlay of >1 input) corrupt it. *(Derived
  from Eq. 6; useful for triaging clip-only vs. noise defenses.)*

---

## 3. Why individual inputs leak from a *batch* (B > 1)

The batch gradient is the average of per-example gradients. For neuron `i` over
batch `X = {x_1…x_B}`:

```
G_{w_iᵀ} = (1/B) Σ_j (∂L/∂y_{i,j}) · (∂y_{i,j}/∂w_iᵀ),   y_{i,j} = ReLU(w_iᵀx_j + b_i)   (Eq. 7)
```

So the weight-row gradient is a **weighted overlay of all inputs that activated
neuron `i`**, weighted by each example's loss contribution.

- **The crucial observation:** because of ReLU, `w_iᵀx_j + b_i < 0` ⇒ zero
  gradient for that example. If the pre-activation is negative for **all but
  one** example `x*`, the overlay collapses to a *single* term and Eq. 7 reduces
  to the `B = 1` case → `x*` is perfectly recovered via Eq. 6.
- In a *randomly*-initialized net this happens **accidentally** for some
  neurons: ~6% (MNIST), ~26% (CIFAR10), ~22% (ImageNet) of a `B=100` batch is
  passively recoverable. Higher weight-variance (larger σ) → more leakage.
- **Trap weights make it happen on purpose and often** (Section 4).

**Partial leakage:** neurons activated by 2–3 inputs give a recognizable overlay
of a few images (not exact, but still informative). With trap weights, nearly as
many neurons are hit by 2 inputs as by 1 — worth salvaging for near-duplicate
slots.

---

## 4. Trap weights — the active attack (this is the primary intended method)

**Goal:** initialize each row of the first FC layer's weight matrix so that each
neuron is activated by (ideally) exactly one input per batch, and different
neurons fire on different inputs → many distinct exact reconstructions.

### 4.1 Mechanism

Write the weighted input as `y_i = Σ_j w_i^{(j)} x_j`. Split each row's indices
into a **negative set N** and a **positive set P**. The neuron fires (`y_i > 0`)
only when the positively-weighted features outweigh the negatively-weighted ones:

```
Σ_{n∈N} w_i^{(n)} x_n  <  Σ_{p∈P} w_i^{(p)} x_p            (Eq. 9)
```

Trap weights make the **negative components larger in magnitude than the
positive ones**, so this inequality holds *rarely* — usually for at most one
input in the batch → that input is isolated and extractable.

### 4.2 Algorithm 1 — adversarial init of one weight row (length `L`)

```
Input:  weight row length L; Gaussian N(μ, σ) (e.g. μ=0, σ≈0.5); scale s < 1
1. N ← random half of indices {1..L}          # |N| = L/2  → negative weights
2. P ← the other half
3. z⁻ ∼ N(μ, σ) restricted to ℝ⁻   (|z⁻| = L/2)   # negative samples
4. z⁺ = −s · z⁻                                    # positive samples (smaller magnitude)
5. w_i[N] ← shuffle(z⁻)
6. w_i[P] ← shuffle(z⁺)
```

So each row is **half negative (full magnitude), half positive (a down-scaled
mirror, ×s)**, placed at random positions. Do this independently per row → each
neuron traps a *different* input.

### 4.3 The scaling factor `s` (the one hyperparameter that matters)

- `s < 1` shrinks the positive weights relative to the negative ones. **Smaller
  `s` = more aggressive** = fewer neurons fire (fewer, cleaner single-input
  hits); **`s → 1` = the benign Gaussian baseline** (many neurons fire, lots of
  overlay). `s = 1` reproduces standard random init.
- **`s` is dataset-dependent.** The paper's rule of thumb: **as data gets less
  sparse and higher-dimensional, the optimal `s` approaches 1.**
  - MNIST (sparse, 28×28×1): best `s ≈ 0.7`
  - CIFAR10 (32×32×3): best `s ≈ 0.95`
  - ImageNet (224×224×3): best `s ≈ 0.99`
  - **→ For Task 3's 64×64×3 natural images, start in `s ∈ [0.95, 0.99]` and
    sweep.** (Between CIFAR10 and ImageNet in dimensionality/sparsity.)
- **Stealth bonus:** for `s` near 1 the trap-weight distribution is nearly
  indistinguishable from a normal Gaussian init — hard for a client to detect.
- **Tuning `s` without the victim's data:** (a) use the *passive* leak from a
  first benign round, keep extracted points whose pixels fall in `[0,1]`, and
  tune `s` on those; or (b) tune on a **surrogate dataset of the same
  dimensionality** — the closer its distribution, the closer the optimal `s`.
  Only ~100 data points are needed to find `s`.

### 4.4 Why it works (efficiency of extraction)

Trap weights raise the fraction of neurons activated by a *single* input by >10×
(e.g. ImageNet: 51.4% of 1000 active neurons hit exactly one input, vs 4.4%
random). Because each row is randomized independently, different neurons trap
different inputs, and some inputs are recovered *redundantly* from multiple rows.

---

## 5. Practical reconstruction recipe (the algorithm you implement)

Given a model (weights `W`, architecture) and its returned gradient `G`:

1. **Locate the extraction layer.** The first fully-connected layer whose input
   is the (flattened) image — either the literal first layer (FC-NN) or the first
   Dense layer after a conv stack that transmits the input (see §6).
2. **For each neuron `i` (each row of that layer):** read the weight-row gradient
   `Gw_i` and the bias gradient `Gb_i`.
3. **Skip inactive neurons:** if `Gb_i == 0` (up to numerical tolerance), the
   neuron never fired — no data there.
4. **Reconstruct candidate** `x_i = Gw_i / Gb_i` (elementwise). Reshape to
   `(3, 64, 64)`.
5. **Filter to valid images:** keep candidates whose pixels lie in `[0, 1]`
   (clean single-input extractions land in range; overlays / multi-input hits
   usually don't). Clamp mild out-of-range noise.
6. **Deduplicate:** the same input is often recovered from many rows. Cluster
   near-identical candidates (e.g. by ℓ₂ / SSIM) and keep one representative.
   **The metric is bipartite SSIM matching — you need 128 *distinct* good images
   per model; duplicates score once and waste slots.**
7. **Fill to 128 slots:** if fewer than 128 distinct clean reconstructions,
   backfill with (a) partial/overlay extractions (recognizable 2–3-input blends),
   (b) optimization-based reconstructions (§8), then (c) as a last resort any
   plausible image — but distinct-and-approximate beats exact-duplicate.

**If you control the weights before the gradient is computed:** plant trap
weights (§4) on the extraction layer first, maximizing distinct single-input
hits. If the gradient is already fixed (given), you still run steps 1–7 — the
model may *already* carry trap-like weights, and the analytic leak works on any
active, singly-activated neuron regardless.

---

## 6. Extending to CNNs / conv architectures

The attack needs a **ReLU FC layer early**, fed the (near-)raw input. For CNNs,
first make the convolutional stack **transmit the input unchanged** to the first
FC layer, then trap-weight that FC layer.

- **Identity/transmit filter:** a `w×w` (odd, `w=h`) filter of all zeros except a
  **`1` in the center**, with **stride 1 + zero-padding** → its feature map
  copies the input. Use **one such filter per input channel** (3 for RGB); place
  the `1` so each channel maps to a distinct output feature map. Extra filters
  can be random — the attacker ignores them.
- **Size preservation costs parameters:** perfect extraction needs the FC layer's
  input to have **≥ as many features as the original image** (`3·64·64 = 12288`).
  Pooling / stride reduction *compresses* the recovered image (lossy).
- **Size reduction (if forced):** stride = filter size, and distribute one input
  feature map across `w²` filters so features don't overlap; `w` must divide the
  feature-map dimension.
- **Noise/unused filters** in the last conv before the FC should be initialized to
  produce **negative pre-ReLU** (so they zero out and don't pollute the FC input).
- **VGG-style:** init all conv layers as transmit filters, trap-weight the first
  FC. **ResNet:** only the first conv needs the transmit init — skip connections
  carry the input forward; zero out the conv-branch outputs that get added to the
  skip path; set the last pre-FC pooling to average pooling.
- **Stealth for conv:** replace the `1`s with other positive constants (features
  come out scaled; invert the known factor afterward) and use a standard filter
  count with the rest random, to avoid an "input == output" probe.

---

## 7. FedAvg / model-update leak (multi-step local training)

If clients send an **updated model** (after `T'` local SGD steps) instead of a
single gradient, extraction still works:

- Server recovers the summed update from the weight delta:
  `Σ_t ∂L/∂w^t = (W_sent − W_returned) / η` (and likewise for the bias).
- Because the input `x` is constant across local steps, `Σ_t (∂L/∂w^t) = x · Σ_t (∂L/∂b^t)`,
  so the **same ratio recovers `x`**:
  `x = (Σ_t ∂L/∂b^t)⁻¹ · (Σ_t ∂L/∂w^t)`.
- Empirically extraction-recall **stays flat or slightly improves** over multiple
  local epochs for FC-NNs (e.g. 58%→62% over 5 epochs). For CNNs it *degrades*
  because conv filters drift away from their transmit init after updates.
- **Extract before averaging across users** — averaging multiple gradients
  overlays multiple inputs and destroys individual recovery (MNIST recall
  54%→2% when averaged over 20 batches). In Task 3 each model = one client, so
  each gradient is already un-averaged (one 128-image mini-batch).

---

## 8. Defenses to recognize (⚠ "some models have defenses" — per-model triage)

Task 3 says the 12 models "have different properties and defenses." Analytic
extraction (§2–§5) is exact and fast where it applies; recognize when it *won't*
and switch to optimization-based reconstruction (§9). Signals to check per model:

| Defense | What it does | Effect on analytic attack | Your move |
|---|---|---|---|
| **Additive gradient noise (DP: CDP/LDP/DDP)** | Adds `N(0, σ²c²)`-scale noise to the returned gradient | **Breaks Eq. 6** (additive term isn't scale-invariant); recovered `x` gets noisy/unusable | Optimization-based (§9) with strong regularization; or denoise/average redundant rows |
| **Gradient clipping only (no noise)** | Scales gradient by `min(1, c/‖G‖)` | *Ratio is preserved* → analytic still works (Eq. 6 is scale-invariant) | Run analytic as normal *(derived insight — verify empirically)* |
| **Non-ReLU / leaky-ReLU activation** | Leaky ReLU propagates a signal for *every* input through *every* neuron | No neuron isolates a single input → **single-input leak fails** | Optimization-based (§9). (sigmoid/tanh have flat regions and are still exploitable with adapted init.) |
| **Large mini-batches / local gradient averaging** | Many inputs overlay per neuron | Recall collapses (overlay, no isolation) | More extraction neurons help; else optimization-based |
| **Lossy layers (pooling, dropout, aggressive stride)** | Compress / drop input info before the FC layer | Recovered images are **compressed/low-fidelity**, not exact | Extract then post-process (upscale/de-compress); expect partial SSIM |
| **No early FC / ReLU layer** | Input not exposed to a linear layer early | Analytic hook missing | Apply conv-transmit trick (§6) if you control weights; else optimization-based |

Other notes: **CDP is useless against a malicious server** (it can extract before
adding noise). **Secure Aggregation** only hides *which* client, not the content,
and can be eluded by sending distinct models per user. Formal DP with real noise
is the only rigorous defense — and it's the one that actually hurts you.

**Triage procedure:** for each model, inspect (a) activation functions (ReLU vs
leaky/other), (b) whether the gradient looks noisy vs clean, (c) architecture
(early FC? conv? pooling?), (d) apparent batch/averaging. Route ReLU + early-FC +
clean-gradient models to the **analytic** attack; route the rest to
**optimization** (§9).

---

## 9. Fallback: optimization-based reconstruction (for defended models)

When the analytic leak fails, reconstruct by matching gradients (this is Task 3's
attack family #2 — Zhu et al. DLG, Zhao et al. iDLG, Geiping et al. Inverting
Gradients). Sketch (Algorithm 2 in the paper):

```
init dummy (x̂, ŷ) ~ N(0,1)
repeat:  D = ‖ ∇_W L(f_W(x̂), ŷ) − G ‖₂ ;   x̂ ← x̂ − α ∇_x̂ D ;   ŷ ← ŷ − α ∇_ŷ D
return x̂
```

Practical improvements the paper cites:
- **iDLG:** analytically recover the **labels** from the sign of the last layer's
  gradient (removes them from the search) → faster, more stable. Do this first.
- **GradInversion / Inverting Gradients:** add regularization (total-variation,
  BN-statistics matching, cosine-distance loss) — needed for fidelity at `B > 1`.
- **Reality check:** optimization is **slow and lossy** — the paper measured ~1h
  per CIFAR10 image (7-layer FC-NN, 32 restarts) reaching only ~10⁻³–10⁻⁴ error,
  and it degrades badly for large batches and same-class batches. Use it only for
  the models where analytic extraction is genuinely blocked; budget compute
  accordingly. The analytic attack is milliseconds and exact.

---

## 10. Key numbers (for calibrating expectations & `s` sweeps)

All figures: first FC layer, `B = 100`, `1000` neurons unless noted; "recall" =
fraction of the batch reconstructed with **ℓ₂ error = 0**.

**Passive (random init) extraction-recall:** MNIST ~6%, CIFAR10 ~26%,
ImageNet ~22%. (Higher σ / wider weight spread → higher recall.)

**Active (trap-weight) best recall vs `s`** (Table 4):

| Dataset | best `s` | active recall | passive recall |
|---|---|---|---|
| MNIST | 0.7 | ~54% | ~6% |
| CIFAR10 | 0.95 | ~54% | ~26% |
| ImageNet | 0.99 | ~46% | ~22% |
| IMDB (text) | 0.99 | ~65% | ~25% |

**More neurons → more recovered inputs** (Table 5, `B=100`): going 1000→3000
extraction neurons raises recall to ~75% (MNIST), ~71% (CIFAR10), ~58%
(ImageNet). **Fewer inputs per batch and more neurons both help** — small batches
(`B=20`) are ~fully recoverable. *(Task 3 fixes `B=128`; you don't control it,
but a wider/deeper trap layer, if you control the model, still helps.)*

**Trade-off intuition (metrics, §11):** too-aggressive `s` → few active neurons →
few gradients to read → low recall; too-mild `s` → many active neurons but each
overlays several inputs → low recall. Optimal `s` balances the two.

---

## 11. The paper's own success metrics (and how they map to Task 3's SSIM)

The paper measures success with three metrics — useful vocabulary, but **note
Task 3 is scored differently (SSIM), not by these**:

- **Active neurons (A):** # neurons with positive weighted input (fired). Only
  active neurons carry gradient information.
- **Extraction-precision `P = G₁ / A`:** fraction of *active* neurons whose
  gradient row yields a single input recoverable with ℓ₂ = 0.
- **Extraction-recall `R = B′ / B`:** fraction of the `B` batch inputs that are
  perfectly recovered from *some* row. **This is the number you care about** — it
  bounds how many of the 128 you can get analytically.

**Task 3's metric (from `../task.md`):** each submitted image is matched to its
closest training image by **SSIM**, via **bipartite matching** (no two of your
images may claim the same target). Final score = **mean SSIM over all 1536
images**, in `[0,1]`. Implications:
- **Distinct beats duplicate.** 128 *different* decent reconstructions >> one
  perfect image copied 128×. This mirrors extraction-*recall*: maximize the count
  of distinct recovered inputs.
- **Partial/compressed reconstructions still earn SSIM** (unlike the paper's
  all-or-nothing ℓ₂=0 recall). So salvage overlays, compressed CNN outputs, and
  optimization results — they score > 0 even when not exact.
- **Every one of the 1536 slots should hold your best distinct guess** — empty or
  duplicate slots waste matchable mass.

---

## 12. Concrete mapping to Task 3 (the submission)

- **12 models = 12 clients**, white-box weights + one returned gradient each;
  **128 private RGB 64×64 images per model**; reconstruct **all 1536**. You do
  **not** get the images or labels. Pixels required in `[0,1]`, `float32`,
  submitted as a `.pt` dict `{"model1": Tensor(128,3,64,64), …}` (12 keys).
- **Primary attack:** analytic trap-weight leak (§2–§5). Per model, walk the first
  FC layer's rows, compute `x_i = Gw_i / Gb_i`, reshape to `(3,64,64)`, filter to
  `[0,1]`, dedupe to distinct images, fill 128 slots.
- **`s` guidance for 64×64 natural images:** sweep `s ∈ [0.95, 0.99]` (§4.3) if
  you're planting weights; if weights are given, just extract from active neurons.
- **CNN models:** extract at the first Dense layer after the conv stack; expect
  compression from pooling (§6) → post-process.
- **Defended models:** triage (§8); route noisy-gradient / leaky-ReLU / heavily-
  pooled models to optimization-based reconstruction (§9). Don't assume one
  attack fits all 12.
- **Scoring strategy:** optimize for **many distinct** reconstructions and fill
  every slot with your best distinct guess; the public leaderboard is 30% of data
  and final ranking is the hidden 70%, so **prefer methods that generalize** over
  ones tuned to the public split.
- **In-repo scaffolding** (see `../README.md`): `brain_dead/reconstruct_single.py`
  (exact `x = dW/db`), `middle_ground/trap_reconstruct.py` (trap weights recover a
  summed batch), `carbon_copy/attack.py` (multi-client + secure aggregation,
  ~55% exact). Open TODOs: exact trap-weight scaling constant, negative-half init
  variant, multi-step FedAvg, and the **64×64 RGB image-domain experiments the
  real submission needs**.

---

## 13. Appendix — architectures & misc. reference

- **FC-NN used in the paper:** `Dense(1000,relu) → Dense(3000,relu) →
  Dense(3000,relu) → Dense(2000,relu) → Dense(1000,relu) → Dense(#classes)`.
  Extraction from the first `Dense(1000)`.
- **VGG-inspired CNN:** `Conv(128,3×3) → Conv(256,3×3) → Conv(512,3×3) → Flatten
  → Dense(1000,relu) → Dense(#classes)`. Extraction from the `Dense(1000)` after
  Flatten.
- **Text model (IMDB):** `Embedding(10000→250) → Dense(1000,relu) → Dense(1)`.
  Embeddings recovered at the FC layer, then reverse-lookup tokens via a hash
  dictionary of the (attacker-chosen) embedding vectors. *(Not needed for Task 3
  — images only.)*
- **Assumptions recap:** inputs scaled to `[0,1]`; a ReLU FC layer sees the
  (transmitted) input; the attacker can read raw returned gradients before
  averaging.
- **Detectability (why the attack is "inconspicuous"):** with `s≈1` trap weights
  look like a normal Gaussian init; trained benign models also drift toward
  wide-spread normal weights, so a client cannot reliably distinguish trap weights
  from legitimate training — especially seeing the model in only one round.
- **Headline results:** perfect (ℓ₂=0) reconstruction of >50% of ImageNet and
  >65% of IMDB from `B=100` batches; works even when all batch inputs share one
  class; ~milliseconds vs ~1 hour/image for optimization baselines.
