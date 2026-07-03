# Theory.md — an empirical theory of Task-1 watermark localization

Built from ~20 public-board reads + both agents' full experiment logs (2026-07-03
night session). Scope-limited: claims below are only about *this* dataset/metric
(TPR@0.1%FPR pooled, 180 labeled docs, 4 mixed schemes).

---

## Layer 1 — Signal physics: per-token evidence is entropy-bounded

A watermark can only bias a token the generator actually *chose*. Forced tokens
(p≈1) carry zero signal regardless of the detector; KGW/Unigram statistics do
not separate from clean flukes at the extreme tail.

| Evidence | Number | Source |
|---|---|---|
| Watermarked mass at p≈1 (irreducible misses) | ~25% | our p-bin diagnostics **and** their GENID report, independently |
| KGW true-span segment z vs clean-fluke z | 6.3 vs 5.5 — overlap at the 0.1% tail | WISER change-point channel |
| Best KGW-only detector, val TPR@0.1%FPR | 0.036 (standalone), blend Δ bootstrap P(>0)=0.51 | kgw/, wiser_kgw/ |
| Unigram per-token z (RNG-dead) | ≈ +0.13 | diag3 |

**Consequence:** no model, however expressive, exceeds the entropy budget.
Public ceiling for *any* single-family approach ≈ 0.47–0.48.

## Layer 2 — Aggregation: structure priors did the heavy lifting

Every big jump came from *how evidence is pooled across tokens*, not from new
per-token signal. Both teams' best members then **converged** (ρ=0.92) —
different emissions, same information.

| Lever (chronological) | Public score | Δ |
|---|---|---|
| raw PRF detector | 0.1474 | — |
| + entropy weighting (√H) | 0.1694 | **+0.0220** |
| + multiscale window mean | 0.1771 | +0.0077 |
| → HMM (sequence structure) | 0.2585 | **+0.0814** |
| + p_obs bins + EM | 0.3204 | **+0.0619** |
| + 7B conditioner | 0.3811 | **+0.0607** |
| + count prior + ensemble | 0.3914 | +0.0103 |
| + argmax-margin channels + blends | 0.4183 | +0.0269 |
| + exact span-length **menu** (single model) | 0.4195 | +0.0281 vs 0.3914 |
| + member z-blends (blend8) | **0.4678** | +0.0483 |

**Plateau proof:** 7 board reads of within-family reshuffles (trio ratios,
flats, new members, megablend) all land 0.4497–0.4678; members correlate
ρ≥0.998 with each other. Reshuffling one family is worthless.

## Layer 3 — Ensemble geometry: decorrelation × dose

Cross-family rank-mean *manufactures* a consensus tail. Gains scale with
decorrelation and follow a concave dose-response with small optimal weights.

**Tail mechanics (measured, 1.39M pooled test tokens):**

| Pair | Spearman ρ | top-0.1% Jaccard |
|---|---|---|
| v9 ~ blend8 (cross-family) | 0.918 | **0.069** |
| blend8 ~ gap/twin (within-family) | 0.999 | 0.68–0.94 |
| 0.4870-winner's tail in *neither* component's tail | — | **28%** (blend-created) |

**Dose-response on the board:**

| Step | Recipe change | Public | Δ |
|---|---|---|---|
| components alone | v9 = 0.4711, blend8 = 0.4678 | — | — |
| first family-cross | rank-mean 0.6·v9+0.4·b8 | 0.4870 | **+0.0159** vs max component |
| their weight bracket | 0.5 / 0.6 / 0.7 v9 | 0.4856 / 0.4870 / 0.4861 | peak at 0.6, flat top |
| + gap .05 + twin .05 (c2) | | 0.4872 | +0.0002 |
| + v10 .05 (c4) | | 0.4879 | +0.0007 |
| + fable .10 (union-B) | | **0.4893** | **+0.0014** |
| fable dose curve | .05 / .10 / .15 | 0.4887 / 0.4893 / 0.4860 | concave, peak ≈ .10 |
| dose composition test (c7) | v10 .05 **and** fable .10 | 0.4892 | ≈0 — **doses don't stack** |
| doc-level family persistence | 1.14× over independence | — | too weak to model |

**Consequence:** each genuinely-new decorrelated ingredient is worth a
one-time, small, concave gain; ingredients saturate rather than stack.
Residual ensemble headroom from known assets ≈ +0.002–0.005.

---

## Predictions (falsifiable, stated before the remaining shots)

1. Ensemble ceiling from all known assets: **public ≈ 0.492–0.496**.
2. Deltas below ±0.005 cannot be resolved by 180 labeled docs — only board
   reads arbitrate them (val→public transfer failed 3/3 times tonight at that scale).
3. A more expressive sequence model (semi-CRF, neural) **loses** at this label
   budget; the HSMM's inductive bias substitutes for missing labels. The only
   theoretical route past ~0.50 is synthetic supervision (exact keys + GPU),
   est. 3–4h of high-bug-risk work.
4. 0.53 would require a gain 2× larger than the largest ever observed
   (the first family-cross, +0.016) — no measured mechanism provides it.

*Standing best at time of writing: 0.4893 (rank-mean v9 .54 / blend8 .36 / fable .10).*
