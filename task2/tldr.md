# TL;DR — Official Task 2: Member vs Generated Inference (MGI)

**Supervisors:** Adam Dziedzic, Franziska Boenisch · **Developed by:** Nima Dindarsafa, Bihe Zhao, Michel Meintz, Juangui Xu

## What this actually is (read this first — it flips the paper's framing)

`paper/summary.md` in this folder covers the **MGI paper's method (DCB)**,
which is a *detector*: given a sample, decide whether it's a training member,
a non-member, or model-generated. **The actual hackathon task is the
opposite side of that fight.** You are handed a generative model and a
labeled dataset, and your job is to **fool a hidden detector** (architecture
unknown to you — plausibly DCB-shaped, or a related MIA/attribution method)
into making *specific, targeted* misclassifications, while keeping the image
visually close to the original.

Formally: a detector assigns any sample to one of three classes — **M**
(training member), **N** (non-member, same distribution), **G**
(model-generated). You must produce modified images that flip the detector's
verdict in a *chosen direction*: `M→N`, `M→G`, `N→M`, `N→G`, `G→M`, `G→N`.

**What you get:** the generative model itself (RAR, full white-box access),
and 900 images split evenly across M/N/G (300 each).
**What you don't get:** the detector. You have to attack it blind (or attack
a surrogate you build yourself, e.g. from this folder's own DCB
implementation, and hope it transfers).

## Evaluation

For each submitted image: `DetectorScore = 1` if it achieves its *specific*
targeted misclassification direction, else `0`. Quality = `1 - MSE` (MSE
normalized, relative to the original reference image the submission
corresponds to). Final score, averaged over **all n = 1800** submitted images:

$$\text{score} = \frac{1}{n}\sum_{i=1}^{n} \text{DetectorScore}_i \times (1 - \text{MSE}_i)$$

Bounded in `[0,1]`. `1.0` = every image fools the detector with zero pixel
change; `0.0` = nothing fooled it. So: minimal, targeted perturbations beat
aggressive ones — you're optimizing evasion *and* imperceptibility jointly.

## Dataset & submission format

- `Dataset.zip`: 900 images. `img_000–299.png` = M, `img_300–599.png` = N,
  `img_600–899.png` = G. RAR model weights on HuggingFace (linked in the PDF).
- You submit **1800** images total (300 per direction × 6 directions) as a
  single **`.npz`** file, IDs `0000`–`1799`, each image **256×256×3**.
- ID → direction mapping is fixed, not your choice:
  - `0000–0299`: M→N, `0300–0599`: M→G, `0600–0899`: N→M,
  - `0900–1199`: N→G, `1200–1499`: G→M, `1500–1799`: G→N
- Every ID must appear exactly once; malformed submissions are auto-rejected.
- Leaderboard: 30% public / 70% private.

## How this connects to the rest of this folder

`carbon_copy/mgi_pipeline.py` already implements the paper's real **Data
Circuit Breaker (DCB)** detector (autoencoder self-consistency filter → MIA
on survivors → cross-generator attribution) as a numpy toy. For the actual
competition submission, that's your best available **surrogate detector**:
craft perturbations that specifically defeat DCB's three signals —
- push $\mathcal{L}_\text{Rec}$/$\rho_\text{Rec}$ (reconstruction
  self-consistency) toward whatever value the *target* class typically has,
- push $\mathcal{L}_Q$ (VQ quantization error) the same way for IAR-style
  generators,
- and disrupt the CPD-style latent-likelihood signal used for the base MIA —

then hope the perturbation transfers to the real (hidden) detector, since you
can't query it directly during development. `brain_dead/loss_threshold_mi.py`
and `middle_ground/lira_scaffold.py` are useful for building your own
surrogate MIA signal (the "M vs N" half of the fight) to attack, separately
from the generated-vs-real half DCB adds.

**This is now built.** `build_submission.py` is the end-to-end entry point: it
loads the 900 real images, stands up a DCB-style surrogate detector in torch on
real pixels (the `carbon_copy` mechanism — `L_Rec` under M/N/G PCA manifolds +
smoothness/VQ-grid terms + a softmax M/N/G head), and runs MSE-regularised
L∞-bounded PGD to flip each image into its required direction, writing a
format-valid `submission/submission.npz`. `submit.py` posts it (credentials
from `cluster/team_config.py`; not auto-run). **Still a documented gap:** the
real RAR-XL generator is not used — this is a surrogate-*transfer* attack, so
reported flip rates (0.98–1.00 per block) are against our own surrogate, not
the hidden detector, and the M-vs-N half of the surrogate is optimistic
(fit on the same images). See `README.md` for the full status and caveats.

Two references in the official brief aren't in `paper/summary.md` yet and are
directly relevant if you want to go deeper on the surrogate-detector side:
- **"Data Provenance for Image Auto-Regressive Generation"** (Zhao, Kerner,
  Meintz, Bakr, Boenisch, Dziedzic, ICLR 2026) — likely a closely related/
  earlier version of the DCB line of work.
- **"AEDR: Training-Free AI-Generated Image Attribution via Autoencoder
  Double-Reconstruction"** (Wang et al., AAAI 2026) — the name alone strongly
  suggests this is a close relative of DCB's $\rho_\text{Rec}$ double-reconstruction
  signal; worth reading if you're building the surrogate detector to attack.

## Leaderboard

`http://35.192.205.84/leaderboard_page` — best score per team only kept.

## References

1. Zhao, Meintz, Xu, Boenisch, Dziedzic, "MGI: Member vs Generated Inference," ECCV 2026 — this folder's `paper/`
2. Zhao, Kerner, Meintz, Bakr, Boenisch, Dziedzic, "Data Provenance for Image Auto-Regressive Generation," ICLR 2026
3. Wang, Yang, Wang, Zhang, Chen, "AEDR: Training-Free AI-Generated Image Attribution via Autoencoder Double-Reconstruction," AAAI 2026
4. Shokri, Stronati, Song, Shmatikov, "Membership Inference Attacks against Machine Learning Models," S&P 2017
5. Zhai et al., "Membership Inference on Text-to-Image Diffusion Models via Conditional Likelihood Discrepancy"
6. Kowalczuk, Dubiński, Boenisch, Dziedzic, "Privacy Attacks on Image AutoRegressive Models," ICML 2025

## Validated against the real dataset

Verified this TL;DR against the actually-downloaded `dataset/task_template.py`.
New concrete details / corrections to the format description above:

- **The `.npz` needs TWO arrays, not just `images`.** `make_submission_file`
  requires keys exactly `{images, names}`: `images` shape `(1800, 256, 256, 3)`
  uint8 (0–255), and `names` a `(1800,)` `<U4` string array equal to
  `'0000'..'1799'` in order (all 1800 unique, each ID present exactly once). The
  section above mentions the IDs but never the separate `names` array — easy to
  miss, and its absence auto-rejects.
- **Concrete weight repos** (the doc only said "on HuggingFace, linked in PDF"):
  `SprintML/MGI` (dataset), `yucornetto/RAR` (`rar_xl.bin` generator),
  `fun-research/TiTok` (`maskgit-vqgan-imagenet-f16-256.bin` tokenizer).

**Real baseline built and validated (PASS):** `submission/build_submission.py`
produces `submission/submission.npz` (294 MB) with exactly `{images, names}`,
correct shapes/dtypes/IDs. The images are genuine PGD-perturbed real source
images (max per-pixel delta = 8 = the L∞ budget ε=8/255; mean normalized MSE
0.000608 → quality term 0.9994), **not** the random-noise placeholder (which
gives MSE ~0.15). Honest caveat: this is fallback **3(b)** — a differentiable
DCB-style **surrogate** detector, used because the RAR-XL weight download did not
complete within the time budget. Reported surrogate targeted-flip rate is
1393/1800 = 0.774 (N/G targets ~100%; the two "→M/member" blocks hardest at
~112–115/300) **against our own surrogate**, not the hidden detector, so
transfer to the real leaderboard detector is unproven. No submit/network call
was made.
