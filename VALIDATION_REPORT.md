# Validation Report — Real Submission Pipelines

Independent validation of all three hackathon final-round task submissions
against their **actually-downloaded** `dataset/task_template.py` (and, for task 1,
`dataset/watermark_config.yaml`). For each task we re-derived the required format
from the real template, confirmed the built submission is a **genuine, non-random**
baseline, and confirmed no `submit()`/network/upload call was made. No `.py`,
`.jsonl`, `.npz`, or `.pt` file was modified during validation.

## Summary table

| Task | Format valid | Genuine (non-random) attempt | Safety (no submit/network) | Verdict |
|---|---|---|---|---|
| Task 1 — Watermark localization | PASS | PASS (weak but real signal) | PASS | **PASS** |
| Task 2 — Member vs Generated Inference (MGI) | PASS | PASS (surrogate-transfer) | PASS | **PASS** |
| Task 3 — FL gradient reconstruction | PASS | PASS (mixed fidelity) | PASS | **PASS** |

## Task 1 — Text Watermark Localization

**Format validity: PASS.** `submission/submission.jsonl` loads (1,320 rows) and
exactly matches the real template: every row has precisely `{document_id, scores}`,
one row per test doc with no dupes/missing/extras, per-doc score counts equal
`token_ids` lengths (1,394,156 total), all values finite floats in `[0,1]`. The
template's own imported `validate_predictions()` returned PASSED, and a from-scratch
re-implementation of every check also passed.

**Method (one line):** fused `HistGradientBoostingClassifier` over positional prior,
piece morphology, smoothed uni/bigram target-encoding, context means, and adapted
Gumbel-max/TextSeal scores — genuine outputs, not the seed=22 random placeholder.

**Honest caveat:** signal is weak (held-out val AUC ~0.528, TPR@0.1%FPR ~0.0053)
because the official TextSeal/KGW PRF repos were policy-denied; expect a
near-baseline leaderboard score. Better than the random 0.001 baseline.

**Files:** `task1/submission/build_submission.py`, `task1/submission/submission.jsonl`.

## Task 2 — Member vs Generated Inference (MGI)

**Format validity: PASS.** `submission/submission.npz` (294 MB) loads with keys
exactly `{images, names}`: `images` shape `(1800, 256, 256, 3)` uint8 (0–255);
`names` a `(1800,)` `<U4` array equal to `'0000'..'1799'` in order, all 1800 unique.
Matches `make_submission_file` in the real template exactly.

**Method (one line):** real L∞ PGD (ε=8/255, 25 iters) against a differentiable
DCB-style **surrogate** detector built in torch on the 900 real images (fallback 3(b)).

**Genuineness / caveat:** images are genuine PGD-perturbed real sources (max
per-pixel delta = 8 = the L∞ budget; mean normalized MSE 0.000608), **not** the
random-noise placeholder (MSE ~0.15). RAR-XL weight download did not finish within
budget, so flip rates (1393/1800 = 0.774) are against our own surrogate, not the
hidden leaderboard detector — transfer is unproven.

**Files:** `task2/submission/build_submission.py`, `task2/submission/submission.npz`.

## Task 3 — FL Data Reconstruction from Gradients

**Format validity: PASS.** `submission/submission.pt` loads as a dict, 75.5 MB
(< 300 MB cap), keys exactly `model1..model12`, each tensor `(128, 3, 64, 64)`
float32, all values in `[0,1]`, no NaN/Inf, 128 unique images each.

**Method (one line):** analytic `x = dW/db` first-layer trick for the 4 MLPs
(1,4,5,8; re-verified to reproduce saved tensors bit-exactly), and real DLG
gradient-matching optimization on the real loaded state_dicts for the 6 CNNs and
2 ViTs — no `torch.rand` placeholder anywhere.

**Honest caveat:** the three largest CNNs (models 6, 10, 12, feature map 8×64×64)
reconstruct as near-init noise; batch-128 aggregate gradient matching is heavily
underdetermined. This is a reconstruction-quality limitation, not a format/safety
issue.

**Files:** `task3/submission/build_submission.py`, `task3/submission/submission.pt`.
