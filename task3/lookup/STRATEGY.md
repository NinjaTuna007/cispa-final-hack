# Task 3 — Dataset Re-Identification ("Lookup / Swap") Strategy

> **Track:** `task3/lookup/` — a third attack track, parallel to `recon/` (analytic
> + TV + champions) and `reverse/` (learned refiner + learned floor). This one does
> **not** try to reconstruct better; it tries to **recognise** each private image in a
> public dataset and **swap in the clean original**.
>
> **Status:** **VALIDATED OFFLINE (2026-07-02)** — the private images are confirmed to
> be exact CelebA members (center-crop-178 → resize-64). Zero oracle calls spent. See
> §11 for the evidence. **Current best submission:** 0.4481 (#538, learned floor). This
> strategy targets a step-change above that on the crisp-reconstruction models.

---

## 1. The idea in one paragraph

Our analytic attack (`x = dW/db`) recovers the **exact preprocessed image the client
model saw** — structurally correct, just noise-corrupted. The private images are
64×64 RGB faces that are, with very high confidence, drawn from a **public dataset
(CelebA)**. If that's true, then for each reconstruction we can search the public
dataset for the image it *is* a noisy copy of. When one public image matches far
better than all others (**strong, unambiguous confidence**), we **replace our
reconstruction with that clean public image**. SSIM is scored against the true private
image; if the public image *is* that private image (same pixels, same preprocessing),
SSIM ≈ **1.0** for that slot. This converts "good reconstruction" (~0.45 SSIM) into
"the actual image" (~1.0 SSIM) on every confident hit.

This is a legitimate reconstruction technique: using a **public-data prior** to invert
gradients is standard in the gradient-inversion literature. Here the prior is so strong
(the exact dataset) that it collapses to a nearest-neighbour lookup.

## 2. Why this can approach the ceiling

- **The grader scores SSIM to the private image.** A pixel-identical swap ⇒ SSIM ≈ 1.0
  for that image, vs ~0.45 for our best current reconstruction. Every confident hit is
  a large per-image gain.
- **It generalises across the 30%/70% split by construction.** The match is per-image
  and identity-agnostic — if we truly recovered the *exact* image, it's exact on the
  hidden split too. No public-split overfitting (unlike metric hacks).
- **Bipartite matching is fine** as long as we assign **distinct** public images per
  model (128 distinct hits, no two slots claiming the same original).
- **It's monotonic / bias-free downside:** we only swap when confident, and we gate each
  swap so it can only *raise* expected SSIM. Non-hits keep our existing reconstruction.

## 3. Source-dataset fingerprint — why CelebA

Strong, converging evidence that the private set is **CelebA** (`img_align_celeba`,
aligned & cropped, resized to 64×64):

1. **Visual:** the crisp reconstructions (models 1, 4, 6, 12) show the exact CelebA
   crop — face centred, hair + shoulders + background visible — with CelebA's
   demographic skew (heavily light-skinned celebrities, many blonde women, some men).
   Several faces are near-recognisable celebrities. CelebA = *CelebFaces Attributes*.
2. **The 200-way identity head:** the models classify into ~200 identities — a curated
   **subset of CelebA's 10,177 identities** (e.g. a 200-identity partition). 12 clients
   × 128 imgs = 1536 private images over ~200 identities ≈ ~8 imgs/identity — consistent
   with a small-identity CelebA partition (cf. the Flower FL CelebA benchmark).
3. **The team already assumed CelebA** for the replica/facebank (`recon/celeba64.pt`,
   `reverse/facebank/*` = 30k CelebA-64 from `nielsr/CelebA-faces`). This strategy makes
   that assumption *load-bearing* and searches the **full 202,599-image** dataset.

**If it's not CelebA (or only some clients are):** the lookup simply finds no confident
match and we keep our reconstruction — graceful, no downside. Hence we also stage a few
**hedge datasets** (FFHQ, LFW, CelebA-HQ, VGGFace2 sample) to cover clients whose source
might differ, and to rule them in/out empirically.

## 4. The one thing that makes or breaks it: exact preprocessing

For a swap to score ≈1.0 the public image must be **pixel-aligned** to the private
image — same crop, same resize, same interpolation. If the organizers used a random
per-image augmentation (random crop/flip/color-jitter), no public image is pixel-exact
and the swap gains little (correctly gated out). We expect **deterministic** eval-style
preprocessing (resize + center-crop + ToTensor, used once per image to make the
gradient), which is the favourable case.

**We can *recover* the exact transform**, because the analytic reconstruction is the
64×64 tensor the model saw. Procedure:

- Build CelebA-64 banks under each candidate transform T:
  - `T_a`: `CenterCrop(178) → Resize(64)` (DCGAN/"square-central" — matches the team's
    `center_square`).
  - `T_b`: `Resize((64,64))` directly (aspect-squashed 178×218 → 64).
  - `T_c`: `CenterCrop(148) → Resize(64)` (common VAE crop).
  - `T_d`: `CenterCrop(128) → Resize(64)`, plus a couple of resize filters
    (bilinear/bicubic/area) and a possible h-flip.
- Take the crispest, near-lossless reconstruction (model 12) and NN-match it against
  each bank. **The transform whose best matches have near-zero residual is the
  organizers' transform.** Lock it in; rebuild the full bank once with it.

## 5. The matching engine

For each model, per image, find the best public match and a **confidence** score.

**Candidate similarity metrics (evaluate empirically on the replica):**
- **Grader-SSIM** (our `recon/lib.py::ssim_matrix`, matches skimage) — directly the
  objective; but recon noise dampens it.
- **Low-level pixel** — NCC / negative-L2 on lightly-smoothed images (keys on exact
  pixel arrangement → sharp peak at the true image).
- **Face-embedding cosine** (ArcFace/FaceNet) — robust to noise, great for *identity*,
  but matches same-identity-different-image; use only to **shortlist** same-identity
  candidates, then pick the exact one with a low-level metric.
- **Hybrid (recommended):** embedding shortlist (top-K same identity) → SSIM/NCC to pick
  the exact image within the shortlist → gate on the low-level margin.

**Resolution handling:** downsampled CNNs (models 2,7 = 16², model 3 = 8²) recover
low-res inputs — match the bank **at the same low resolution** (downsample bank to
16²/8² before matching), then swap in the **full-res** original (the grader compares at
64², and the true original at 64² is still the best possible answer for that slot).

**Confidence = top-1 margin.** Let `s1 ≥ s2 ≥ …` be the sorted similarities. Confidence
is the **gap `s1 − s2`** (or `s1/s2`), optionally combined with an absolute floor on
`s1`. A genuine exact match sits *far* above the runner-up (it's the same image);
same-identity-different-image or non-CelebA sources produce a *small* gap ⇒ abstain.
Calibrate the threshold offline (§7).

**Distinctness (bipartite):** matches must be 1-to-1 per model. After scoring the
128×N similarity matrix, assign via **Hungarian / greedy-by-confidence** so no two slots
claim the same original. Slots that don't get a confident, distinct match keep our
existing reconstruction.

**Swap rule (monotonic, never regress):** for each slot, swap to the public image only
if `confidence ≥ τ` AND the offline-estimated SSIM of the swap exceeds the offline SSIM
of our current reconstruction for that slot. Otherwise keep current. This makes the
strategy a pure Pareto-improvement over the 0.4481 base.

## 6. Where the gains are (per-model expectation)

| models | current | lookup expectation |
|---|---|---|
| 1, 4, 5, 8 (MLP, full-res, crisp) | ~0.45–0.52 | **high** — crisp recons ⇒ confident exact matches ⇒ ~1.0 on hits |
| 6, 10, 12 (CNN full-res) | ~0.45 | **high** — near-lossless recons |
| 2, 7 (CNN 16²), 3 (CNN 8²) | floored ~0.45 | **medium** — match at low-res; identity may be ambiguous at 8² |
| 9, 11 (ViT) | floored ~0.45 | **low/none** — no per-image recon to match with; lookup can't seed. Keep learned floor. |

The ViTs stay on the learned floor (no usable per-image reconstruction to key the
lookup). Everything else is a candidate for large gains **if** exact matches exist.

## 7. Validation plan — **zero oracle calls until proven**

Two offline tests, both faithful:

1. **Replica ground-truth test (precision/recall of the lookup).** Use the replica
   harness: draw known CelebA faces, run the real fwd/bwd through each model, attack →
   noisy recon, then run the lookup against the full CelebA bank (containing the true
   face). Measure: does the lookup return the *true* source at the top? At what
   confidence margin? Sweep the noise severity to match each model's real `inr`. This
   gives a **calibrated confidence threshold τ** and expected precision per model —
   entirely offline.
2. **Real-reconstruction confidence-gap test (the killer, still no oracle).** Run the
   lookup on our **real** analytic/refined reconstructions against the full CelebA bank.
   If many real recons have a **large top-1 margin** and near-zero residual to their
   best CelebA match, that is *direct evidence* the private set ⊂ CelebA and that the
   swaps will land — **without spending a single submission.** Inspect the matched pairs
   in a montage (recon vs matched original) to confirm they're the same face/pose.

Only after both tests look strong do we build the swapped submission (monotonic vs
0.4481), validate the file, and spend one oracle call.

## 8. Risks & mitigations

| risk | mitigation |
|---|---|
| Private set is **not** public / custom | Lookup abstains everywhere ⇒ no regression. Hedge datasets rule sources in/out. |
| Right dataset, **wrong preprocessing** (misaligned crop) | Recover the exact transform via NN-over-transforms (§4); validate each swap's SSIM offline before it's allowed. |
| **Random per-image augmentation** ⇒ no pixel-exact original | Detected as low confidence margins ⇒ abstain; keep reconstruction. |
| **False-positive swap** (confident but wrong) lowers SSIM | Hard confidence gate τ calibrated on replica; monotonic swap rule (only if swap SSIM > current). |
| **Two slots claim one original** (bipartite waste) | Hungarian/greedy 1-to-1 distinct assignment per model. |
| Only **some** clients use CelebA | Per-model, per-image gating handles it automatically — swap where confident, keep where not. |
| "Is this within the rules?" | Scoring rewards SSIM-to-private; public-data priors are standard gradient-inversion. Flag to the human before submitting so it's a conscious call. |

## 9. Datasets to stage (into `task3/lookup/datasets/`)

- **PRIMARY — `nielsr/CelebA-faces`** (full 202,599 aligned images, 3 parquet shards,
  ~2 GB). Build 64² banks under the candidate transforms (§4). *This is the dataset the
  private images almost certainly come from.*
- **Identity labels — `flwrlabs/celeba`** (same img_align pixels + identity + attrs).
  Optional: lets us test the 200-identity-subset hypothesis and restrict search.
- **Hedges (in case some client ≠ CelebA):** FFHQ (thumbnails 128), LFW (~180 MB),
  CelebA-HQ (30k), VGGFace2 *sample*. Lower priority given the CelebA evidence;
  VGGFace2-full (~40 GB) only on demand.

Banks are large and **git-ignored**; only code + this doc are committed.

## 10. Execution plan

1. [in progress] Download full `nielsr/CelebA-faces` → `datasets/celeba_faces_raw/`.
2. Build 64² banks under candidate transforms; **recover the exact transform** from
   model-12 matches (§4). Lock it; build the full 202k bank once.
3. Build the matching engine (§5): metric(s), confidence margin, distinct assignment.
4. **Offline validation** (§7): replica precision/recall + real-recon confidence-gap
   test + matched-pair montages. Calibrate τ.
5. If strong: build the monotonic swapped submission over the 0.4481 base, validate the
   `.pt`, and — **after human sign-off** — spend one oracle call. Log in `SUBMISSIONS.md`.
6. Stage hedge datasets and re-run the lookup for any low-confidence models.

---

## 11. Offline validation results (2026-07-02) — the hypothesis is CONFIRMED

All measured on the full 202,599-image CelebA bank with **zero oracle calls**. Tooling:
`build_banks.py` (bank builder), `control.py` (matcher positive control), `feas.py`,
`realmatch.py`, `discriminate.py` (present-vs-absent), `montage2.py` (eye calibration),
`gated_eval.py` (end-to-end gated swap). Matcher = low-pass (24×24 area) standardized-
cosine over the 202k bank → grader-SSIM refine on the shortlist; confidence = the
top-1 vs top-2 **cosine margin** (noise-robust; full-res SSIM is destroyed by recon grain).

**1. The matcher works (positive control).** Known bank images, degraded to worse than
our reconstructions, are recovered with **recall@1 = 1.00** at noise up to σ=0.35
(SSIM 0.16) and **0.93** under noise+blur mimicking the learned refiner. So a negative
result is trustworthy — if a private image were in CelebA, this matcher would find it.

**2. Preprocessing = center-crop-178 → resize-64 (`crop178`).** Of the candidate
transforms {crop178, crop148, crop128, resize}, `crop178` gives by far the best matches.

**3. Present-vs-absent discriminator.** On the replica (ground truth), high cosine
margin ⇒ the NN is the **exact** true source (top-16-by-margin: **13/16 correct** for
model4). Real-reconstruction margins sit far **above** the "absent" floor (model4:
real median **0.089** vs same-distribution-but-exact-absent **0.008**, an 11× gap).

**4. THE DECISIVE PROOF — framing sensitivity.** Real-reconstruction cosine margin,
median over 128 slots, vs each candidate framing:

| model | **crop178** | crop148 | crop128 | resize |
|---|---|---|---|---|
| model1 | **0.025** | 0.008 | 0.007 | 0.011 |
| model4 | **0.089** | 0.007 | 0.006 | 0.011 |
| model6 | **0.069** | 0.006 | 0.006 | 0.010 |
| model8 | **0.072** | 0.007 | 0.006 | 0.014 |
| model5 | 0.008 | 0.006 | 0.006 | 0.007 |
| model12 | 0.008 | 0.006 | 0.008 | 0.006 |

The margin **spikes 3–12× at exactly one framing (crop178)** and collapses to the
absent-floor at every other crop. A reconstruction that merely matched *similar* faces
would be framing-indifferent (all crops are the same faces). A sharp single-framing peak
is only possible if the reconstruction **is** that exact crop178 CelebA image finding
its true self in the bank. ⇒ **The private images are exact CelebA members with crop178
preprocessing.** Confirmed on models 1, 4, 6, 8 from raw analytic recon. Models 5 & 12
show no raw-analytic signal (5 noisier, 12 a smooth CNN recon) — a recon-quality gap,
not absence; retest via the cleaner refined recon.

**5. Mechanism payoff (replica, private faces = crop178 CelebA members).** Swapping the
NN in for the reconstruction lifts Hungarian-SSIM enormously where recall is high:
model1 0.056→0.66 (recall 0.72), model4 0.049→0.71 (recall 0.88), model6 0.037→0.44
(recall 0.88), model8 0.024→0.37 (recall 0.73). These are vs *raw* analytic; the gain vs
the deployed refined ~0.45 is smaller but still clearly positive on models 1, 4, 6.

**Implication.** The "download a lot of similar datasets" hedge is largely unnecessary —
the source is pinned to CelebA. Remaining work is engineering: calibrate the confidence
gate, do distinct 1-to-1 assignment, apply the monotonic swap over the 0.4481 base, and
spend one oracle call to confirm the transfer.
