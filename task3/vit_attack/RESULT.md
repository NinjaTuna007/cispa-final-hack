# ViT reconstruction attack — models 9 & 11 — RESULT

**Verdict: NO. Gradient-inversion reconstruction of the ViT private images does
NOT beat the ~0.451 floor. It is not close.** Best real reconstruction SSIM was
**0.04 (model9) / 0.07 (model11)** vs the **0.445** floor. The floor remains the
right prediction for both slots. This confirms the two prior negative results
(`recon/vit_attack.py::gradmatch_attack` "DROP", and the set-predictor "PROVEN
DEAD" in `reverse/RESULTS.md`) with a fresh, independent implementation.

## Deliverable
- `vit_attack/vit_9_11.pt` = `{"model9": (128,3,64,64), "model11": (128,3,64,64)}`,
  float in `[0,1]`. **Contents = the canonical learned floor** (the best available
  prediction; reconstruction lost to it). Offline replica SSIM = **0.4449 ± 0.008**
  per model — i.e. unchanged from what the main session already deploys. This file
  is a no-regression fallback, **not** an improvement. The main session should keep
  its existing floor for {9,11}; there is nothing here to swap in.

## What I ran (all offline on the replica; no oracle calls)

Harness: `vit_attack/vlib.py` + `vit_attack/attack.py`. Reuses the **verified ViT
forward** from `recon/vit_attack.py` (`vit_forward`, confirmed: finite logits,
std≈1.4/1.3 on real faces) and `recon/lib.py::ssim_matrix` (grader-faithful).
Floor metric = mean Hungarian SSIM of the fixed 128-set vs random held-out
128-face batches from `reverse/facebank/test.pt` (face→face; transfers ~1:1).

### 1. Baseline — the floor
| set | offline SSIM (our test split) |
|---|---|
| deployed floor (`lookup/submission_lookup_v4.pt` model9/11) | 0.4449 ± 0.008 |
| `reverse/floor_best.pt` | 0.4449 ± 0.008 |
| `reverse/ckpt/learned_floor_best.pt` (stored 0.4511 on its own split) | 0.4449 ± 0.008 |

All three are the same object. **No better fixed set exists** — the prior sweep's
0.451 ceiling holds; the 0.451↔0.4449 gap is just a train/test split difference.

### 2. Gradient-inversion attack (Geiping/Inverting-Gradients: cosine
grad-matching + TV prior, Adam + cosine LR). Given every unfair advantage:
**true labels**, a **face-init** (dummy batch initialised from *real CelebA faces*,
so it *starts* recognisable), and the **synthetic gradient is cleaner than the
real one**.

| model | batch | init Hung-SSIM (face-init) | **final Hung-SSIM** | floor |
|---|---|---|---|---|
| 9 | 16 | 0.2458 | **0.0338** | 0.445 |
| 9 | 128 (real) | 0.3041 | **0.0411** | 0.445 |
| 11 | 128 (real) | 0.3041 | **0.0741** | 0.445 |

The cosine grad-matching loss **does** decrease (model9: 0.176→0.122) — the attack
genuinely finds pixels that better reproduce the observed averaged gradient — yet
Hungarian SSIM **collapses from a recognisable face-init toward noise**. That is
the signature of an underdetermined inverse: the summed batch=128 gradient (over
128 imgs × 64/16 patches) is consistent with a huge manifold of pixel
configurations, almost none of which are the true faces. Optimisation actively
**destroys** the face prior it starts from. model11's gradient barely matches at
all (cos-rec stalls at 0.74), and still collapses.

## Why the "lookup swap" idea can't rescue it
The swap (recon → match to the 202k CelebA bank → paste the exact original) needs
the recon to carry **identity signal**. A 0.04–0.07-SSIM output is noise: there is
no face to match, so the matcher would return arbitrary identities. The swap only
works downstream of a recon that is already *roughly recognisable* (as it is for
the analytic MLP/CNN models), and gradient inversion here never gets there. This
is the same wall the prior DETR set-predictor hit: **conditioning on the summed
B=128 gradient HURT** (0.40→0.30) — no per-image content survives the batch sum.

## Bottom line
- ViT per-image reconstruction at batch=128 is **infeasible** — no separable
  layer (patch_embed sums over all 128×patches), and optimisation is hopelessly
  underdetermined even with labels, a face prior, and clean synthetic gradients.
- The floor (~0.445 offline / ~0.451 on the sweep split) is the ceiling for {9,11}
  and is already deployed. **I did not beat it and I could not find a lever that
  would.** Honest negative result — the main session should leave {9,11} on the
  floor and spend oracle budget elsewhere.

## Repro
```
.venv/bin/python vit_attack/attack.py 9  16 150   # small-batch signal
.venv/bin/python vit_attack/attack.py 9 128 120   # real setting, model9
.venv/bin/python vit_attack/attack.py 11 128 120  # real setting, model11
```
