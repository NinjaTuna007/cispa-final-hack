# fusion_meta — supervised meta-model fusion (task1, watermark localization)

**Metric:** TPR @ 0.1% FPR, pooled over all tokens (`common.metric.tpr_at_fpr`).
**Bar to beat:** `textseal_gumbel` raw alone, validation **0.2336**.

## TL;DR / verdict

- **Yes — a learned fusion beats 0.2336 on honest CV.** Best variant
  **`histGB_entropy` = 0.2407 ± 0.0033** (grouped 5-fold CV, 10 seeds),
  i.e. **+0.0071 over baseline (≈ +3.0% relative, ≈ 2.1σ)**.
- Robust runner-up **`histGB` (no entropy) = 0.2390 ± 0.0030** (+0.0054).
- Per-family importance: **`textseal_gumbel` ≫ `kgw` > `unigram`** (see below).
  Exactly as expected, `unigram` is near-noise; the model down-weights it and,
  as a *hard* booster, it is catastrophic (see `additive_boost_kgw_uni`).
- **Submission written** (best CV variant): `submission_meta.jsonl`
  (1320 docs, 1 394 156 scores, validated: exact length, finite, ∈[0,1], every
  test id exactly once).

> **Read this before submitting.** The lift is real on CV but *small*, and the
> historical validation→public gap on this task is large (`textseal_gumbel`
> val 0.2336 → public 0.1474). A +0.007 validation gain is well inside that
> gap and may not move the public number. `histGB_entropy` also leans on an
> entropy *proxy* (Qwen2.5-0.5B, generator is 7B) for its last +0.0017 (< 1σ
> over `histGB`). If you want the conservative bet, submit **`histGB`** instead
> (`python fusion_meta.py --submit --model histGB`). I gate nothing — you pick.

## Method (honest evaluation)

Only `validation` (90 docs) has BOTH labels and family signals. So every
learned variant is scored by **grouped K-fold CV over documents**: fit the
meta-model on k−1 folds' pooled tokens, predict the held-out fold, **pool all
held-out predictions → one pooled TPR@0.1%FPR**. Repeated over 10 seeds
(different doc→fold shuffles); we report mean ± std. This mirrors the real
test path (one model, pooled tokens) and is never in-sample. For the actual
submission we **refit on ALL 90 validation docs** and apply to
`scores_test.jsonl` (+ test entropy cache).

Reproduce: `python fusion_meta.py --cv --seeds 10` (writes `cv_results.json`).

## CV results — validation TPR@0.1%FPR (grouped 5-fold, 10 seeds)

| variant | CV TPR@0.1%FPR | std | Δ vs 0.2336 | note |
|---|---|---|---|---|
| baseline_tg (control) | 0.2336 | 0.0000 | +0.0000 | `textseal_gumbel` raw alone |
| logreg_raw | 0.2335 | 0.0017 | −0.0001 | linear can't express "OR" |
| logreg_raw_balanced | 0.2339 | 0.0015 | +0.0003 | class-weight ≈ no change |
| numpy_logreg | 0.2337 | 0.0013 | +0.0001 | sklearn-free fallback, same |
| logreg_iso_calib | 0.0578 | 0.0027 | −0.1758 | ✗ isotonic plateaus destroy tg's fine ranking |
| iso_softOR_weighted | 0.2326 | 0.0045 | −0.0010 | calibrated soft-OR; per-fold calib variance eats the gain |
| additive_boost_kgw | 0.2371 | 0.0023 | +0.0035 | `tg + λ·relu(kgw_z−c)`, (c,λ) fit per fold |
| additive_boost_kgw_uni | 0.0128 | 0.0003 | −0.2208 | ✗ hard unigram booster overfits → floods FPs |
| ensemble_histGB+boost | 0.2371 | 0.0020 | +0.0035 | rank-avg of histGB + boost |
| **histGB** | **0.2390** | **0.0030** | **+0.0054** | monotone GB on [tg, kgw, unigram] |
| **histGB_entropy** ⭐ | **0.2407** | **0.0033** | **+0.0071** | + entropy feature (best) |

(`baseline_tg` needs no fitting, so its CV is exactly the full-val 0.2336 with
zero variance — the honest control.)

## Per-family importance

**Drop-one-family, grouped-CV (HistGB, 10 seeds)** — the interpretable,
metric-aligned view (how much CV TPR falls when a family is removed):

| features | CV TPR@0.1%FPR |
|---|---|
| tg + kgw + unigram (full) | 0.2390 ± 0.0030 |
| tg + kgw (drop unigram) | 0.2329 ± 0.0026 |
| tg + unigram (drop kgw) | 0.2307 ± 0.0016 |
| tg only | 0.2307 ± 0.0018 |

**Token-level permutation importance (HistGB refit on all val, in-sample base
TPR = 0.2549, drop when a feature is shuffled):**

| feature | ΔTPR when shuffled |
|---|---|
| textseal_gumbel (tg) | +0.2488 ± 0.0004 |
| kgw | +0.0489 ± 0.0002 |
| unigram | +0.0180 ± 0.0036 |

**Reading it:**
- **`textseal_gumbel` is the engine** — remove/shuffle it and everything
  collapses. GB on tg-*alone* (0.2307) is even a touch *below* raw tg (0.2336)
  because GB reshapes tg into a probability with plateaus; the tie-break by raw
  tg recovers most but not all of tg's fine ordering.
- **`kgw` is the useful add-on.** Its green-z is *cleanly* calibrated at the
  top (raw > ~4 ⇒ ~99–100% positive; see EDA below), so it rescues a few
  hundred KGW-family positives that tg is blind to — the source of the lift.
- **`unigram` is near-noise on its own** (adds ~0.000 over tg-only) but gives a
  small *interaction* gain inside GB (drop-unigram 0.2329 → full 0.2390): GB
  uses it as a soft gate alongside kgw, never as a standalone ranker. Handed to
  a *hard* additive booster it is catastrophic (0.0128) — precisely the "let
  the model down-weight it" behaviour the brief asked for.

## Why fusion is hard here, and what actually works

Established in EDA (`common.metric` on pooled validation):
- `textseal_gumbel` raw = 0.2336, `kgw` = 0.0364, `unigram` = 0.0125.
- `max`/`mean` over **raw** channels collapse (0.013) — the raw z-scales differ
  wildly (unigram raw reaches ~17, biased high), so naive pooling is dominated
  by the noisiest family. Even over *calibrated* scores, `max`/`mean` don't beat
  tg (matches the RUNLOG finding).
- The metric operates at a razor-thin operating point: 0.1% FPR over ~51 379
  validation negatives ⇒ only **~51 negative tokens** may sit above threshold.
- `textseal_gumbel` is **blind to ~47% of positives** (raw ≈ 0 — the KGW/Unigram
  families). Among those tg-missed positives, `kgw` scores 15.5% above its
  P99(neg) and 6.5% above P99.9(neg) — a genuine, *clean* complementary signal.

So the winning structure is **not** to re-rank with the weak families, but to
**keep tg's ranking and ADD kgw's high-confidence tail on top** (spending only a
few of the 51-negative budget on kgw's ~99%-pure top). Both the hand-crafted
`additive_boost_kgw` (`tg + λ·relu(kgw_z−c)`) and, better, monotone gradient
boosting learn exactly this. Splitting tg into its two channels (gumbel_z,
textseal_z) or adding positional features *hurt* (over-fit 90 docs) — the
pre-engineered combined `max(zg, zt)` tg channel is the better feature.

## Entropy feature

The GPU entropy cache **is present** — `common/entropy_cache/Qwen2.5-0.5B-Instruct/{validation,test}.npz`
(90 + 1320 docs, per-token, lengths match, 0 missing) — loaded via
`common.entropy.load_entropy(split, "Qwen/Qwen2.5-0.5B-Instruct")`. It is wired
in as one extra (monotonicity-unconstrained) GB feature. It adds a small,
sub-σ lift (`histGB` 0.2390 → `histGB_entropy` 0.2407). If the cache were
absent the code skips it cleanly and runs the no-entropy variants (the
`--model histGB` path is entropy-free).

## Deliverables (this folder)

- `fusion_meta.py` — regenerates everything (data loaders + `channel_zs` +
  entropy hook, grouped-CV harness, all variants, importance, submission).
  - `python fusion_meta.py --cv --seeds 10` → CV table + `cv_results.json`.
  - `python fusion_meta.py --submit --model histGB_entropy` → `submission_meta.jsonl` (best).
  - `python fusion_meta.py --submit --model histGB` → conservative (entropy-free) submission.
- `REPORT.md` — this file.
- `cv_results.json` — machine-readable CV means/std/per-seed for every variant.
- `submission_meta.jsonl` — **test submission from `histGB_entropy`** (best CV),
  contract-validated (1320 docs, exact per-doc length, finite, ∈[0,1], each test
  id once). Scores are the pooled-rank map of the model output (metric is
  rank-based, so this is loss-free and guarantees the [0,1] contract).

## Best result (report-back)

- **Best CV val TPR@0.1%FPR = 0.2407** (`histGB_entropy`; `histGB` = 0.2390 without entropy).
- **Beats baseline 0.2336?** Yes, by +0.0071 (≈ 2.1σ) — but inside the known
  val→public generalization gap, so treat as a modest, uncertain improvement.
- **Per-family importance:** textseal_gumbel ≫ kgw > unigram.
- **Submission:** `task1/solution/strategies/fusion_meta/submission_meta.jsonl`.
