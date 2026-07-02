# Task 3: FL Data Reconstruction from Gradients

> **This file is the source of truth for this task.** Read it instead of
> `Task 3 Description.pdf` — it captures everything in the PDF plus how the task
> maps onto this folder. If you find a discrepancy with the PDF, the PDF wins —
> fix this file.

> ✅ **Numbering:** this repo's `task3/` folder now matches the organizers'
> **Task 3** (`Task 3 Description.pdf`) — folders were renumbered to the official
> CISPA numbering. Leaderboard / YAML / `hackathon_setup.sh` all agree: **Task 3**.

**Supervisors:** Adam Dziedzic, Franziska Boenisch · **Developed by:** Ivo Hoese, Aditya Kumar

## What this actually is

You play a **malicious federated-learning server**. In FL, clients never share
raw data — they train a shared model locally and send back only **gradients**.
The whole premise of FL is that this is "private." It isn't: the client's raw
training images can be reconstructed from the gradients alone. Your job is to
do exactly that reconstruction, as accurately as possible, across a batch of
models — some of which have **defenses** applied.

You are an *honest-but-curious* server at minimum, and you're explicitly
allowed to be *actively malicious*: you have white-box control of the model
weights, so you can plant **"trap weights"** (Boenisch et al.) that force
individual private examples to fall out of an aggregated gradient cleanly.

## The numbers (memorize these — they define the submission shape)

- **12 models.** Each model = one client. White-box access to all 12.
- Each client used **128 private images** to compute its gradient.
- 12 × 128 = **1536 private images** total. Reconstruct all 1536.
- Images are **RGB, 64×64** (i.e. `3×64×64`).
- Models & gradients "have different properties and **defenses**" — do not
  assume one attack works on all 12. Expect to triage per model.

## What you get vs. don't get

**You get** — a **public** HuggingFace dataset, `SprintML/FL_Data_Reconstruction`:
- `models/model1.pt … model12.pt` — the 12 global models, full **white-box**
  (weights + architecture). File sizes range ~3 MB → ~135 MB, so **the 12
  models are different architectures/sizes** — concrete evidence for the
  "different properties" warning; triage per model.
- `gradients/model1.pt … model12.pt` — the gradient each client produced on its
  model (one file per model, matching `models/modelN.pt`).
- `task_template.py` — shows how to load the models + gradients and how to
  submit; `requirements.txt` — the task's deps.

**You do NOT get:**
- The private images themselves, or their labels.

### Getting the data (you do NOT need to run `hackathon_setup.sh`)

The dataset is **public — no HF token required**. `hackathon_setup.sh` is just a
Jülich-cluster convenience wrapper: it provisions shared folders/permissions,
sets HF/uv cache paths, `snapshot_download`s three datasets, and builds a
per-task `.venv`. To get *only* this task's data, pull it directly:

```bash
hf download SprintML/FL_Data_Reconstruction --repo-type dataset --local-dir ./dataset
# or, in Python:
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('SprintML/FL_Data_Reconstruction', repo_type='dataset', local_dir='dataset')"
```

Run the full setup only if you're sharing the cluster env with teammates.

## Submission format (strict — malformed = rejected)

- A single **`.pt`** file containing a **dict** keyed by model:
  ```
  { "model1": Tensor(128, 3, 64, 64),
    "model2": Tensor(128, 3, 64, 64),
    ...                                     # 12 keys, 1536 images total
  }
  ```
- Exactly **128 images per model**, in **any order**.
- Each tensor: shape **`(128, 3, 64, 64)`**, dtype **`float32`**, pixel values
  in **`[0, 1]`**.
- Submit via the provided coding template: set your API key in place of
  `YOUR_API_KEY_HERE` (keep the double quotes), point `FILE_PATH` at your
  results, and set `SUBMIT = True`. (Each team gets a unique API key — ask the
  organizers if you don't have one.)
- **Rate limit:** 1 submission per **5 min** (drops to 2 min if the submission
  errored out). Budget your attempts.

**Verified from `dataset/task_template.py` (the exact grader contract):**
- Endpoint: `POST http://35.192.205.84/submit/21-fl-audit` with header
  `X-API-Key: <key>`, file field `file`, `TASK_ID = "21-fl-audit"`.
- Keys must be **exactly** `model1 … model12` — **no underscore**, none missing,
  none extra (else "Missing/Unexpected key(s)").
- Each value: shape **exactly `(128, 3, 64, 64)`**, **float** (cast to float32),
  all pixels in `[0, 1]`, **no NaN/Inf**. Any violation → auto-reject.
- **Max file size 300 MB.** A full float32 submission is ~75 MB (12×128×3×64×64×4),
  so you're comfortably under — no need to compress.
- Scoring is a **Hungarian (optimal) one-to-one assignment maximizing total SSIM
  per model**, then mean over matched pairs. (Confirms: distinct > duplicated.)

## Evaluation metric — SSIM (this is the number we optimize; memorize it)

- Each submitted image is paired with the **closest training image** (from that
  model) by **SSIM** (structural similarity index).
- Pairing is a **bipartite matching**: **no two submitted images may claim the
  same training image.** → **Duplicating one good reconstruction across all 128
  slots does NOT help** — you need 128 *distinct* good reconstructions per model.
- Final score = **average SSIM across all 1536 images**, converted to `[0, 1]`.
  Higher = better; `1.0` = pixel-perfect on everything.

### What SSIM is, precisely

SSIM (Wang, Bovik, Sheikh & Simoncelli, 2004) measures **perceptual/structural**
similarity between two images, **not** pixel-wise error. It is computed over
small sliding windows and averaged. For a pair of aligned windows `x`, `y`:

```
                (2·μ_x·μ_y + C₁) · (2·σ_xy + C₂)
SSIM(x, y) =  ───────────────────────────────────────────
              (μ_x² + μ_y² + C₁) · (σ_x² + σ_y² + C₂)
```

which is the product of three normalized comparison terms
(`SSIM = luminance · contrast · structure`):

- **Luminance** `(2μ_xμ_y + C₁)/(μ_x² + μ_y² + C₁)` — do the local **means** match?
- **Contrast** `(2σ_xσ_y + C₂)/(σ_x² + σ_y² + C₂)` — do the local **std-devs** match?
- **Structure** `(σ_xy + C₃)/(σ_xσ_y + C₃)`, `C₃ = C₂/2` — is the local
  **covariance/correlation** aligned (edges, textures)?

Symbols, per window:
- `μ_x, μ_y` = local means; `σ_x², σ_y²` = local variances; `σ_xy` = local
  covariance of `x` and `y`.
- Stabilizing constants `C₁ = (K₁·L)²`, `C₂ = (K₂·L)²` with the standard
  `K₁ = 0.01`, `K₂ = 0.03`, and `L` = **dynamic range of pixel values**. Our
  pixels are in `[0, 1]`, so **`L = 1.0`** (i.e. `data_range=1.0` — set this if
  you compute SSIM locally, or your numbers will be wrong).
- **Windowing:** the canonical setup slides an **11×11 Gaussian window (σ=1.5)**
  across the image and averages the per-window SSIM into the image-level score
  (a.k.a. mean SSIM / MSSIM). Note `skimage`'s *default* differs (7×7 uniform
  window unless `gaussian_weights=True`) — a source of score mismatch.
- **RGB (3×64×64):** SSIM is defined per single-channel image, so color SSIM is
  usually the **mean of the three per-channel SSIMs** (or SSIM on luminance) —
  implementation dependent.

**Range.** A per-window SSIM ∈ `[-1, 1]`: `1` = identical, `≈0` = no structural
relation, `<0` = anti-correlated. The average is then mapped into `[0, 1]` for
the final score (the exact mapping — e.g. clamp-at-0 vs `(s+1)/2` — is **not
specified** by the organizers).

> ⚠️ **The grader's exact SSIM variant is unspecified** (window shape/size,
> per-channel vs luminance, the `[-1,1]→[0,1]` mapping). The PDF only says
> "structural similarity index (SSIM), averaged, converted to `[0,1]`." When it
> matters, **probe the leaderboard** or optimize for properties robust across
> variants (below), rather than overfitting one library's defaults.

### What this means for our attack (how to actually score high)

- **Structure > exact pixels.** Because each term is locally normalized, a
  reconstruction with the **right edges/textures but a global brightness or
  contrast shift still scores high**; conversely, pixel-perfect-but-noisy is
  punished. Recovering *coarse structure* on many images beats nailing a few.
- **Denoise/smooth noisy reconstructions.** Optimization-based outputs (defended
  models) and analytic overlays are often high-frequency-noisy; light denoising
  or TV-smoothing can *raise* SSIM even if it slightly changes pixels.
- **Distinct-and-approximate beats exact-duplicate.** Bipartite matching means
  128 different so-so images per model outscore one great image repeated. **Fill
  every one of the 1536 slots with your best *distinct* guess** — blank/duplicate
  slots forfeit matchable SSIM mass.
- **Partial reconstructions still earn credit.** Unlike the paper's all-or-nothing
  ℓ₂=0 "recall," SSIM gives partial score, so submit salvaged overlays and
  compressed CNN extractions too — they score `> 0`.
- **Validate locally with `data_range=1.0`** and a Gaussian window before
  spending a submission (rate limit: 1 / 5 min).

## Leaderboard

- URL: `http://35.192.205.84/leaderboard_page`
- Shows **best result per team only** (a worse submission won't overwrite a
  better score).
- Public leaderboard is scored on **30%** of the data; final ranking uses the
  hidden **70%**. → Optimize for methods that **generalize**, not ones tuned to
  the public split.

## Attack toolbox (from the PDF's references)

Two families, pick per model:

1. **Analytic reconstruction (exact, no optimization)** — Boenisch et al.,
   *"When the curious abandon honesty,"* EuroS&P 2023
   (<https://arxiv.org/pdf/2112.02918>). Core fact: for a linear layer
   `y = Wx + b`, `dL/dW[i,:] = (dL/dy_i)·xᵀ` and `dL/db[i] = dL/dy_i`, so
   `x = dL/dW[i,:] / dL/db[i]` for any neuron `i` with non-zero bias gradient —
   the raw input pops right out. **Trap weights** are the trick that makes this
   single-example condition hold *inside a large aggregated/summed batch* (only
   one example activates a given trap neuron). This is the primary intended
   attack given the white-box + malicious-server framing.
2. **Optimization-based reconstruction** — for models where analytics fail
   (e.g. defended gradients): guess dummy inputs, backprop to match the
   observed gradient. See *Deep Leakage from Gradients* (Zhu et al., NeurIPS
   2019, <https://arxiv.org/pdf/1906.08935>) and *Inverting Gradients* (Geiping
   et al., NeurIPS 2020, <https://arxiv.org/pdf/2003.14053>).

## ★ Verified reconnaissance — the actual files (READ THIS before coding)

Everything below was measured by loading the real 12 models + gradients
(`recon/inspect_data.py`) and running the analytic attack (`recon/analytic_mlp.py`).
Not from the PDF — from the data.

### The dataset is 64×64 RGB **faces** (CelebA-like), ~200 identities

The classifier heads are all 200-way (identity classification). Running the
analytic attack on the MLP models recovers **clearly recognizable human faces** —
confirmed visually. So SSIM here rewards getting face structure (eyes, hair,
skin tone, pose) right. Recovered pixels live in the model's input space
(~`[-1, 2]`, roughly `[0,1]` = `ToTensor` with blend spread); **clamp to `[0,1]`
for submission**. SSIM's luminance/contrast terms tolerate a global shift/scale,
so don't obsess over exact normalization.

### `.pt` file schemas (verified)

- **`gradients/model{i}.pt`** → dict with keys:
  `gradients` (dict `param_name → grad tensor`, mirrors `named_parameters()`),
  `family` (`"mlp"|"cnn"|"vit"`), `activation` (`relu|tanh|sigmoid|gelu`),
  `feature_shape` `(C,H,W)`, `batch_size` (always 128).
- **`models/model{i}.pt`** → a plain `state_dict` (same param names as the grads).
- **`feature_shape` = the input to the first *attackable* layer**, not always the
  image: for **mlp/vit** it's the raw image `(3,64,64)`; for **cnn** it's the
  **post-conv feature map** `(8,H,W)` fed to `fc1`. Every model's true input is a
  `3×64×64` image — CNNs just bottleneck it through 8 conv channels (± downsampling)
  first, which is what makes some of them lossy.

### Per-model intel (this is the triage map)

| # | family | act | feature_shape | primary attack layer | difficulty | recommended attack |
|---|--------|-----|---------------|----------------------|-----------|--------------------|
| **1** | mlp | sigmoid | (3,64,64) | `net.0` 1024×12288 | ★ easiest | analytic `dW/db` — **validated: crisp faces** |
| **4** | mlp | tanh | (3,64,64) | `net.0` 1024×12288 | ★ easiest | analytic — **weights identical to M1** (same trap matrix, diff activation); validated |
| **5** | mlp | relu | (3,64,64) | `net.0` 1024×12288 | ★★ | analytic + candidate selection |
| **8** | mlp | relu | (3,64,64) | `net.0` 1024×12288 | ★★ | analytic; top‑\|db\| crisp, tail noisy → **select best 128 of 1024** |
| **6** | cnn | relu | (8,64,64) | `fc1` 1024×32768 | ★★★ | `fc1` analytic → **de-conv** (stride‑1, 8×64×64 over-complete → invertible) |
| **12** | cnn | sigmoid | (8,64,64) | `fc1` 1024×32768 | ★★★ | `fc1` analytic → de-conv (full-res) |
| **10** | cnn | relu | (8,64,64) | `fc1` 1024×32768 | ★★★ | `fc1` analytic → de-conv; **grads sparse (fc1 nz≈0.28)** — ReLU-dead/possible sparsification |
| **2** | cnn | tanh | (8,16,16) | `fc1` 1024×2048 | ★★★★ | coarse recon (4× downsample) → upsample to 64² |
| **7** | cnn | relu | (8,16,16) | `fc1` 1024×2048 | ★★★★ | coarse recon (4× down, sparse) → upsample |
| **3** | cnn | relu | (8,8,8) | `fc1` 1024×512 | ★★★★★ | very lossy (8× down, 512-dim); expect blobs, still fill slots |
| **9** | vit | gelu | (3,64,64) | patch 8×8→192, 6 blocks, cls-token | ★★★★★ | **optimization** (Inverting Gradients + TV/image prior); no clean analytic path |
| **11** | vit | gelu | (3,64,64) | patch 16×16→256, 8 blocks, mean-pool | ★★★★★ | optimization |

**Trap-weight evidence:** models **1 & 4** share an identical first-layer weight
matrix (std ≈ 2.2, range ±16.9) with **extreme biases (min −473, std 112)** — a
textbook planted trap-weight signature that forces the single-example condition
(near-exact recovery). Models 5 & 8 have softer, more trained-looking first layers.

### The validated analytic attack (MLP models 1/4/5/8)

For a linear layer `y = Wx + b`: `dW[i,:] = Σ_k g_i^k x^k`, `db[i] = Σ_k g_i^k`,
so `x̂_i = dW[i,:] / db[i]` is the gradient-weighted average of images firing
neuron `i`. `net.0` has **1024 neurons for 128 images** → 1024 candidates; keep
the best 128. **`|db|` is a good confidence score** (high → single strong example
→ crisp; low → blended/noisy).

```python
g = torch.load("dataset/gradients/model1.pt", weights_only=False)["gradients"]
W, b = g["net.0.weight"].float(), g["net.0.bias"].float()   # (1024,12288),(1024,)
cand  = (W / b[:, None]).reshape(-1, 3, 64, 64)             # 1024 candidate images
best  = cand[b.abs().argsort(descending=True)[:128]]        # top-128 by |db|
submit = best.clamp(0, 1)                                    # (128,3,64,64) in [0,1]
```

`recon/analytic_mlp.py` already does this for models 1/4/5/8 and writes a valid
`partial_submission_mlp.pt`. **Room to improve:** dedup/cluster the 1024
candidates (some neurons see the same image) instead of a raw top-128, and
per-image contrast tuning. CNN/ViT models still need building.

### Where to spend effort (bipartite + partial-SSIM economics)

Every slot scores independently and partially, and duplicates are wasted → **fill
all 1536 slots with your best *distinct* guess, always.** Priority: nail the 4
MLP models (near-free, validated) and the 3 full-res CNNs (6/10/12) first; then
the downsampled CNNs (2/7/3, coarse-but-nonzero); the 2 ViTs are the hardest
(optimization, lowest expected SSIM) — do them last but still fill their slots.

## What's in this folder

- `task.md` — **this file**, the source of truth.
- `APPROACHES.md` — our running log of reconstruction approaches / strategy.
- `Task 3 Description.pdf` — the original brief (this file supersedes it).
- `dataset/` — the HF dataset + templates (matches the `task1/`, `task2/`
  convention). Committed: `task_template.py` (load + submit), `submission_template.py`
  (validate + upload to the judge), `requirements.txt`. **Gitignored** (~1.3 GB,
  re-pull per *Getting the data*): `dataset/models/model{1..12}.pt`,
  `dataset/gradients/model{1..12}.pt`.
- `recon/` — verified tooling: `inspect_data.py` (dumps per-model architecture +
  gradient stats) and `analytic_mlp.py` (validated MLP reconstruction → montages +
  `partial_submission_mlp.pt`). Its `*.png`/`*.pt` outputs are gitignored.
- `paper/curious_abandon_honesty.pdf` — the main method paper (trap weights).
  `paper/Tasks-Final.pdf` — combined task sheet. `paper/summary.md` — our paper
  writeup. `README.md` — short status page.

### Environment (gotcha: torch won't install on the system Python)

The local system Python is **3.14**, which **torch has no wheels for** — it errors
on import. Use a 3.12 venv:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch huggingface_hub numpy scikit-image scikit-learn pillow
```

torch 2.12.1 installs cleanly on 3.12. (On the Jülich cluster, the per-task
`.venv` from `hackathon_setup.sh` already has these via `requirements.txt`.)
