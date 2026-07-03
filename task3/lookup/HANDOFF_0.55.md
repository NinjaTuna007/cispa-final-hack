# Task 3 — HANDOFF: face-embedding shortlist → push 0.524 toward ~0.55

> **You are picking up a live effort.** Current team best on the oracle: **0.524**
> (submission #1199, public split; leaderboard shows 0.5239). Best file:
> **`task3/lookup/submission_lookup_v6.pt`**. Your job: implement a **face-embedding
> shortlist** in the lookup matcher to raise match RECALL, which is now the ceiling, and
> get us toward ~0.55. Everything you need is below. Read `lookup/STRATEGY.md` (the full
> method), `SUBMISSIONS.md` (the lab log + submit gotcha), and `reverse/RESULTS.md` (dead
> ends) for depth. This doc is the concentrated version.

---

## 0. Orient fast — reproduce & understand the current best

- **What the task is:** reconstruct 1536 private images = 12 models × 128, RGB 64×64,
  scored by **average Hungarian-matched SSIM** per model. Submission = a `.pt` dict
  `{"model1": (128,3,64,64) float[0,1], … "model12": …}`. See `task.md` for the full spec.
- **The winning idea (lookup swap):** the private images are **exact CelebA members**
  (`img_align_celeba`, **center-crop-178 → resize-64**, ~200 identities). PROVEN offline
  via a framing-sensitivity test (real-recon match confidence spikes 3–12× at the crop178
  bank vs any other crop — a "similar face" match would be framing-indifferent). So instead
  of reconstructing, we **recognize each private image in the full 202,599-image CelebA
  bank and swap in the clean original** → SSIM ≈ the match quality (up to ~1.0 on exact
  hits, ~0.6–0.7 on same-identity-near hits), which beats our ~0.42–0.52 reconstructions.
- **Best file:** `lookup/submission_lookup_v6.pt`. Validate it:
  `.venv/bin/python dataset/submission_template.py lookup/submission_lookup_v6.pt`

## 1. Per-model status (what's in v6, and where the recall lever applies)

| model | family | current treatment in v6 | lookup-eligible? |
|---|---|---|---|
| 1 | mlp | analytic recon → refiner → **lookup swap (~30–41 slots)** | ✅ crisp, more recall → more swaps |
| 4 | mlp | refiner → **lookup swap (~50–62)** — strongest matcher | ✅ |
| 5 | mlp | refiner → **lookup swap (27)** — added in v6, works | ✅ low-refined, beatable bar |
| 6 | cnn | refiner → **lookup swap (~39–49)** | ✅ |
| 8 | mlp | refiner → **lookup swap (~36–47)** | ✅ |
| 10 | cnn | refiner → **lookup swap (8, weak)** | ⚠️ marginal — recall boost may help |
| 12 | cnn | refiner → **lookup swap (25 @0.22 margin)** | ✅ crisp CNN |
| 2 | cnn 16² | **improved floor + lookup swap (54)** — biggest win | ✅ floored base, huge headroom |
| 3 | cnn 8² | **floor only** | ❌ DEAD: matcher recall ~0 at 8² |
| 7 | cnn 16² | **floor only** | ❌ DEAD: relu recon too degraded, recall ~0 |
| 9 | vit | **floor only** | ❌ DEAD: no per-image recon (3 gradient-inversion attempts failed, ~0.05 vs 0.45) |
| 11 | vit | **floor only** | ❌ DEAD |

**Recall lever applies to the 8 ✅/⚠️ models {1,2,4,5,6,8,10,12}.** {3,7,9,11} are settled
(floor is their best; do not waste time on them — confirmed dead).

## 2. THE MATCHER (what exists, and exactly what to change)

Current matcher = `lookup/build_swap.py::match_rerank(q, k=32, topk=32)`:
1. **Shortlist:** low-pass each image (downsample to k×k, area) → standardize → cosine over
   the full 202k crop178 bank → keep top-`topk` candidates per recon. ← **THIS IS THE
   RECALL BOTTLENECK.** Low-pass cosine keys on coarse pixel layout; for a degraded recon it
   often fails to put the *true* CelebA image in the top-32, so no re-rank can recover it.
2. **Re-rank:** grader-SSIM (`recon/lib.ssim_matrix`) on the shortlist → pick the SSIM-best
   as the NN. (This part is TAPPED — it's already optimal given the shortlist.)
3. **Confidence = cos_margin** (top1−top2 low-pass cosine). Gate + distinct-assign downstream.

**Your change — face-embedding shortlist (raise recall):** replace/augment step 1's shortlist
with a **face-recognition embedding** nearest-neighbour, which is robust to reconstruction
noise and keys on *identity* (so it finds the right person even when pixels are degraded):

- **Precompute once:** embed all 202,599 crop178 bank images → `(202599, 512)` embeddings,
  L2-normalized, cached to disk (`lookup/datasets/bank_emb.npy`, ~400 MB). This is the one
  expensive step — do it on **Modal H100** (now unblocked, see §4) or locally in batches.
- **Per recon:** embed it → cosine over the 202k embeddings → top-K (K=64–256) shortlist.
- **Re-rank within the shortlist by grader-SSIM** (keep the existing SSIM re-rank — it picks
  the exact *photo* among the same-identity candidates the embedding surfaced).
- **Gate:** recalibrate the confidence threshold on the replica (the embedding margin and/or
  the SSIM margin). Then distinct-assign + swap exactly as now.

**Recommended model:** `facenet-pytorch` (pure-torch `InceptionResnetV1(pretrained='vggface2')`,
512-d) — simplest to install. Install: `.venv/bin/python -m pip install facenet-pytorch`
(note: use `python -m pip`, there's no `.venv/bin/pip`). Alternative if it underperforms:
`insightface` (ArcFace, stronger, heavier deps). Face images should be fed at the model's
expected size (facenet wants 160×160; upsample the 64² crop) and normalization ((x-0.5)/0.5).

**Why this is the lever:** the parallel-agent analysis and this session's data agree — every
lookup-eligible model's gain is capped by how many of its 128 private images the matcher can
*confidently and correctly* find. The low-pass cosine misses many; identity embeddings will
find far more, especially on the noisier models (5,10,8) and the low-res model2/CNNs.

## 3. Build & validate the new matcher (offline, no oracle calls)

- **Ground-truth harness (USE THIS to prove recall went up before submitting):**
  `lookup/replica_lookup.py` and `lookup/discriminate.py` run the REAL model weights forward/
  backward on KNOWN CelebA faces (via `recon/replica.py`), attack, and measure whether the
  matcher recovers the true source (recall@1) + the actual swap SSIM. Swap the embedding
  shortlist into `discriminate.match` / `build_swap.match_rerank` and re-run
  `lookup/precision.py` (recall@1 per model) — you should see recall@1 rise vs the current
  cos16/24/32 columns. `lookup/gated_eval.py` gives the end-to-end gated-swap gain.
- **Then build a submission:** `lookup/build_swap.py` (`build` subcommand) and the v5/v6
  build scripts show the assembly pattern: for each model, query recon → match → gate
  (cos/emb/ssim margin) → **distinct 1-to-1** → **replace the most-redundant base slots** with
  the chosen CelebA originals. Reuse `build_v6`'s logic: base = current best, per model do the
  union-of-queries + embedding shortlist, write `submission_lookup_v7.pt`.
- **Aggression tuning:** floored/low-refined models (2,5,10,12) have a beatable bar — be
  aggressive (low τ, more swaps). Crisp already-swapped models (1,4,6,8) — the recall boost
  adds correct swaps; keep the monotonic guard (a swap should beat the kept recon).

## 4. Environment (critical specifics)

- **Python/torch:** system Python is 3.14 (NO torch). Use **`task3/.venv`** (3.12, torch +
  MPS). Prefix everything: `.venv/bin/python …`. `torchvision` is NOT installed (don't rely
  on it). MPS is available (`torch.backends.mps`).
- **Modal is UNBLOCKED (as of 2026-07-03)** — the old spend-limit block is gone; verified an
  H100 function ran. Use it for the 202k embedding precompute and any heavy job. Pattern:
  see `reverse/modal_floor.py` / `reverse/modal_floor_one.py` (image =
  `debian_slim.pip_install("torch","numpy","scipy",...).add_local_file(...)`,
  `@app.function(gpu="H100")`, run `.venv/bin/python -m modal run <file>.py`). Add
  `facenet-pytorch` to the pip_install list for the embedding job.
- **Data / banks (all git-ignored, already on disk):**
  - Full CelebA-64 banks: `lookup/datasets/banks/{crop178,crop148,crop128,resize}.npy`
    — each `(202599,3,64,64)` uint8, **parquet order**. **crop178 is the correct
    preprocessing.** Raw parquet: `lookup/datasets/celeba_faces_raw/data/*.parquet`
    (3 shards, `nielsr/CelebA-faces`, 67533 rows each; bank idx j → shard j//67533, row
    j%67533). Rebuild banks: `lookup/build_banks.py`.
  - Facebank (for replica ground truth): `reverse/facebank/{train,val,test}.pt` (uint8 CelebA-64).
  - Models/gradients: `dataset/models/model{1..12}.pt`, `dataset/gradients/model{1..12}.pt`.
- **Submit:** `source ../cluster/team_config.sh` (sets `CISPA_API_KEY`), then either
  `.venv/bin/python dataset/submission_template.py <file>.pt --submit` OR **`curl` (preferred)**.
  **⚠️ SUBMIT GOTCHA:** `/submit` (75 MB upload) frequently **times out on the RESPONSE while
  the submission still lands server-side**. Use `curl -sS -m 300 -X POST
  http://35.192.205.84/submit/21-fl-audit -H "X-API-Key: $CISPA_API_KEY" -F
  "file=@<file>.pt"`. A **429 "submitted too recently (last submission successful)"** means a
  prior attempt LANDED — check the leaderboard, don't re-panic. `/leaderboard_page` GET stays
  fast (parse the `fl_audit`/Task-3 line for our best). **Rate limit: 1 submission / 5 min**
  (shared team key — non-contiguous ids; trust `previous_best`/leaderboard, not id).
  Leaderboard keeps BEST, so a worse submission never lowers standing (safe to test).

## 5. Tooling map (`task3/lookup/`)

- `build_swap.py` — **production matcher + builder.** `match_rerank` (edit this),
  `gate`, `build_model_swap`, `calibrate`, `build` CLI. `_ens(i)` loads the refined recon;
  `D.real_recon(i)` loads the raw analytic recon (the two query sources — union them).
- `discriminate.py` — matcher internals + the framing/present-vs-absent proofs. Has `BANK`
  (mmap of crop178.npy), `match`, `real_recon`, `recon_for` (replica ground truth).
- `replica_lookup.py`, `precision.py`, `gated_eval.py` — **offline validation with ground
  truth** (recall@1, swap gain). Run these to prove the embedding matcher before submitting.
- `build_v5.py` — floor integration (reads `reverse/ckpt/floor_push_best.pt`). `build_banks.py`
  — bank builder. `feas.py`/`control.py`/`realmatch.py`/`montage2.py`/`filter_id.py` — earlier
  probes (matcher positive control, montages, resize-filter id — filter was inconclusive).
- Shared: `recon/lib.py` (`ssim_matrix` grader-faithful SSIM, `candidates_mlp/cnn` = analytic
  attack), `recon/replica.py` (synth gradients + `hungarian_ssim`). `reverse/` = refiner + floor
  tracks (don't need to touch; refiner is optimal, floor is on Modal).

## 6. Dead ends — DO NOT repeat (all evidenced in RESULTS.md / SUBMISSIONS.md)

- **ViT reconstruction {9,11}** — 3 independent gradient-inversion attempts, all ~0.05 vs the
  0.45 floor. Infeasible at B=128. Keep the floor.
- **Different denoisers** — learned refiner beats every classical denoiser by 0.04–0.20; a 2×
  bigger refiner is 0.015 WORSE. Denoiser side is optimal; don't retune it.
- **{3,7}** — matcher recall ~0 at 8²/16² resolution; lookup swaps there would be random-below-
  floor. Floor is their ceiling.
- **SVD subspace, TV over-strength, face-structured noise** — all regressed (see RESULTS.md).

## 7. Concrete first steps (checklist)

1. `.venv/bin/python -m pip install facenet-pytorch` (verify it imports + runs on MPS).
2. Precompute 202k crop178 bank embeddings → `lookup/datasets/bank_emb.npy` (Modal H100
   recommended; ~few min on GPU). L2-normalize.
3. Add an `emb_shortlist(recons)` function to `build_swap.py` (embed recons → cosine over
   bank_emb → top-K indices), and a `match_emb` that = emb shortlist → SSIM re-rank → NN +
   margins. Keep the union-of-queries (raw analytic + refined) pattern.
4. **Prove recall rises:** run `lookup/precision.py` / `lookup/replica_lookup.py` with the new
   matcher; expect recall@1 up on {1,4,5,6,8,10,12,2}. Recalibrate the gate on the replica.
5. Build `submission_lookup_v7.pt` over `submission_lookup_v6.pt` (re-swap the 8 eligible
   models with the higher-recall matcher, distinct, monotonic).
6. Validate the `.pt`, then **submit via curl** (respect the 5-min rate limit; 429 = it landed).
7. Log the result in `SUBMISSIONS.md` (history row + status), update the
   `task3-lookup-swap-lever` memory. Target: 0.524 → ~0.54–0.55.

**Sanity anchors:** old floor ≈ 0.4452 on the 48-batch MPS eval (protocol in `build_v5.verify`);
matcher positive control (`lookup/control.py`) recovers known-present images at recall@1≈1.0
under heavy noise, so a low recall on real data is a real signal, not a matcher bug. Good luck.
