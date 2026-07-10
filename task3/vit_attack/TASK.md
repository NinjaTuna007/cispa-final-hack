# ViT reconstruction attack — models 9 & 11 (delegated agent brief)

You are a delegated Claude Code agent. Your job: reconstruct the private training
images for the **two ViT models (9 and 11)** in Task 3 (FL gradient inversion), well
enough to **beat the current ~0.451 "floor"** those two models sit at. This is the one
lever the main session (working the rest of the task in parallel) left for you.

## Hard coordination rules (READ FIRST — we share one oracle key)

- **DO NOT submit to the oracle yourself unless you are certain and have coordinated.**
  The main session is actively submitting on the SAME API key (rate limit 1 / 5 min,
  shared). Your deliverable is a **file**, not a submission: write your best
  `model9` and `model11` tensors to **`vit_attack/vit_9_11.pt`** (a dict
  `{"model9": Tensor(128,3,64,64) float[0,1], "model11": Tensor(128,3,64,64)}`) plus
  **`vit_attack/RESULT.md`** stating the offline replica SSIM you achieved for each and
  whether it beats 0.451. The main session integrates + submits.
- Work only inside **`task3/vit_attack/`**. Do NOT edit `recon/`, `reverse/`, or
  `lookup/` (other agents own those). You may READ them.
- **Re-read before you edit** any shared status file; multiple agents run in parallel.

## Where we are (context you don't have)

- Current team best: **0.5068** (public split), file `lookup/submission_lookup_v4.pt`.
  Everything except {9,11} is already optimized. Models 9 & 11 are **floored** at ~0.451
  (a fixed generic 128-face set; see `reverse/learned_floor.py`). **You only help if you
  beat 0.451 on {9,11}.** If you can't, say so clearly — that's a valid, useful result.
- The dataset is **CelebA** faces, 64×64 RGB, center-crop-178→resize-64, ~200 identities.
  (The main session proved this and exploited it for the other models via a
  dataset-lookup "swap": reconstruct → match to the full CelebA bank → swap in the clean
  original. **A powerful idea for you: if your ViT optimization produces even roughly
  recognizable faces, look them up in CelebA and swap in the exact originals** — that's
  how the other models jumped. The full 202k CelebA-64 bank is at
  `lookup/datasets/banks/crop178.npy` (uint8, parquet order); matcher code in
  `lookup/build_swap.py` (`match_rerank`) and `lookup/discriminate.py`.)

## The two targets (verified facts)

- `dataset/models/model{9,11}.pt` = state_dict; `dataset/gradients/model{9,11}.pt` =
  dict with `gradients` (param→grad), `family`="vit", `activation`="gelu",
  `feature_shape`, `batch_size`=128.
- **model9**: gelu, dim 192, **8×8 patches** (→ 64 patches/img), 6 blocks, cls-token head.
- **model11**: gelu, dim 256, **16×16 patches** (→ 16 patches/img), 8 blocks, mean-pool.
- Analytic per-image recon is infeasible: `patch_embed` gradient sums over all
  128×(patches) patches, so `x=dW/db` doesn't isolate one image. → **optimization-based**
  reconstruction is the path (Deep Leakage / Inverting Gradients / GradViT / APRIL).

## Suggested approach (use your judgment)

1. **Optimization attack.** Init 128 dummy images; forward through the real ViT; compute
   the gradient; minimize a **gradient-matching loss** (cosine distance à la Inverting
   Gradients, Geiping 2020) between your gradient and the observed one, + **TV / image
   priors**. Backprop to the images. ViT gradients leak strongly through attention
   (GradViT, Hatamizadeh 2022) — this is more feasible than CNNs.
2. **Use a face prior.** Optimizing raw pixels for 128 faces jointly is hard; anchor to a
   face manifold. Cheapest strong prior: initialize from / regularize toward CelebA-64
   faces (`lookup/datasets/banks/crop178.npy`), or optimize in a smoothed space.
3. **Lookup finish (likely your biggest win).** After optimization, match each recovered
   face to the CelebA bank (`lookup/build_swap.match_rerank`) and swap in the confident
   exact originals — same trick that took the other models to ~0.6–0.7. Even a mediocre
   recon can yield a confident identity match.
4. If optimization can't beat the floor, a smarter **per-model floor** (>0.451) is a
   fallback (see `reverse/learned_floor.py::train_floor`), but that's not really "ViT
   reconstruction" — prefer a real recon if you can get one.

## Offline validation (NO oracle calls — you have ground truth)

Use the **replica harness**: `recon/replica.py` runs the REAL model weights forward+
backward on KNOWN CelebA-64 faces, so you can attack those synthetic gradients and
measure TRUE Hungarian-matched SSIM (`recon/lib.py::ssim_matrix`,
`recon/replica.py::hungarian_ssim`) against the known faces — entirely offline.
`reverse/harness.py` has `synth_gradients`, `eval_pipeline`. Build your attack, validate
on the replica, and only trust methods that beat 0.451 offline. The floor transfers ~1:1;
gradient-inversion methods transfer at ~0.8× (synthetic gradient is cleaner than real).

## Environment

- Use **`/Users/michael/Documents/GitHub/cispa-worktrees/cispa-1/task3/.venv`** (Python
  3.12, torch + MPS). The system Python is 3.14 with NO torch. Prefix commands with
  `.venv/bin/python`. Device: MPS available (`torch.backends.mps`).
- The main session is running some MPS jobs (a floor optimization); be mindful of
  contention but proceed.
- Read `task.md` (task spec + verified facts), `reverse/RESULTS.md`, `lookup/STRATEGY.md`
  for deeper context.

## Definition of done

`vit_attack/vit_9_11.pt` (model9 + model11, valid shapes/range) + `vit_attack/RESULT.md`
with per-model offline replica SSIM and an honest verdict: did you beat 0.451? By how
much? What worked / didn't? The main session will integrate and submit. Good luck.
