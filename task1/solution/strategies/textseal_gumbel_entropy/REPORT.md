# Entropy-weighted TextSeal + Gumbel-Max localizer

**Family:** TextSeal + Gumbel-Max (entropy-weighted variant of `strategies/textseal_gumbel`).
**Baseline (unweighted) val TPR@0.1%FPR:** 0.2336.
**This detector, val TPR@0.1%FPR (shared `harness.evaluate`): 0.2722 — beats baseline by +0.0386 (+16.5% rel).**

Winner: **`w_i = sqrt(H_i)`** (concave), window half-width **H=22**, edge-gate `t0=0.5`,
per-token entropy from the cached **Qwen2.5-0.5B-Instruct** proxy. GPU-free (loads
only `common/entropy_cache`; no model/tokenizer/GPU).

| split | baseline (unweighted) | **entropy-weighted (√H)** | Δ |
|---|---|---|---|
| **validation** (90 docs, 95 704 tok) | **0.2336** | **0.2722** (H=22) | **+0.0386** |
| validation @ baseline's own H=26 | 0.2336 | 0.2601 | +0.0265 |
| train (90 docs) @ H=26 | 0.1354 | 0.1767 | +0.0413 |
| train @ H=22 | 0.1354 | 0.1939 | +0.0585 |

The gain is **not** a validation fluke: holding the window fixed at the baseline's
own **H=26** and changing *only* the weighting lifts **both** splits (val
+0.0265, train +0.0413). Re-tuning the window on validation (→ H=22) reaches
**0.2722**; the whole neighborhood H∈[20,24] is 0.25–0.27 on val.

---

## Why entropy weighting helps (measured, not assumed)

Per-token entropy `H_i` is **not** class-discriminative (H|pos=1.898 ≈ H|neg=1.902):
watermarked and non-watermarked tokens have the same entropy. What entropy
predicts is **signal strength**. Binning *watermarked, novel* Gumbel scores
`s_i` (H0 mean 1.0) by their entropy quartile:

| entropy quartile of watermarked tokens | mean Gumbel `s` |
|---|---|
| Q1 (H ≤ 1.13) | **1.053**  (≈ null — no signal) |
| Q2 (1.13–2.17) | 1.167 |
| Q3 (2.17–3.28) | 1.275 |
| Q4 (H > 3.28) | **1.458**  (strong) |

Low-entropy watermarked tokens are ~indistinguishable from H0, so in the
unweighted windowed mean they only add noise. Weighting each token by an
increasing `f(H)` concentrates the statistic on the high-entropy tokens that
actually carry the mean-shift — this is exactly TextSeal's entropy-weighted
detection.

---

## Method (what changed vs `textseal_gumbel`)

Everything is inherited and **reused** from `strategies/textseal_gumbel/wm_detect.py`
(imported, not reimplemented): the exact verified PRF (`raw_gumbel`,
`raw_textseal`, `s_i=-ln(1-r)`, Exp(1)/θ_R under H0), global `v2` dedup
(`novelty_mask`), and the `max`-combine of the two families. The **only** change
is the windowed statistic inside `_gated_center_z`.

**Weighted, H0-normalized window (derivation).** Give each novel token weight
`w_i = mask_i · f(H_i) ≥ 0`. Under H0 the scores `s_i` are iid (mean 1, variance
`var`; var=1 Gumbel, 0.5 TextSeal), independent of `H_i` (the PRF hash is
independent of the proxy entropy). For a window with `WS=Σw_i s_i`, `W1=Σw_i`,
`W2=Σw_i²`, the weighted mean `wmean=WS/W1` has E=1 and Var=`var·W2/W1²`, so

```
z = (wmean − 1) · sqrt(n_eff / var),   n_eff = W1² / W2   (Kish effective count)
```

is ~N(0,1) under H0 for any fixed weights, and **reduces exactly** to the
original `z=(mean−1)·sqrt(count/var)` when all `w_i∈{0,1}` (regression-tested:
scheme `none` reproduces 0.2336 to the 4th decimal). The edge gate is kept,
built from the two half-window weighted z's: `gate=clip((min(z_L,z_R)−t0)/w,0,1)`.
Note z is invariant to a global rescaling of the weights, so only the *shape* of
`f(H)` matters (per-doc vs global normalization only matters when it shifts H).

---

## Sweep results (validation TPR@0.1%FPR)

**Weighting function, at fixed H=26** (isolates the weighting choice):

| f(H) | val TPR | | f(H) | val TPR |
|---|---|---|---|---|
| none (baseline) | 0.2336 | | H (linear, unshifted) | 0.2426 |
| **√H** | **0.2601** | | H² (super-linear) | 0.2269 |
| √(norm H) `[0,100]` | 0.2601 | | linear `(H−Hmin)/(Hmax−Hmin)` doc | 0.2426 |
| √(norm H) `[1,99]` | 0.2583 | | linear, global | 0.2426 |
| TextSeal `0.1+0.9·norm` doc | 0.2586 | | linear `[1,99]` | 0.2391 |
| TextSeal `0.1+0.9·norm` global | 0.2577 | | low-H gate (best: global p25) | 0.2449 |

**Concave wins**, exactly as TextSeal reports: the **power exponent** sweep (at
H=22) peaks precisely at 0.5 and falls off monotonically toward linear/superlinear:

`H^0.33`→0.2680, `H^0.4`→0.2668, **`H^0.5`→0.2722**, `H^0.6`→0.2665, `H^0.7`→0.2585,
`H^1.0`→0.2427, `H^1.5`→0.2236, `H^2.0`→0.2221.

`√H` and `√(norm H)[0,100]` are identical because Hmin≈0, so normalization is a
pure rescale (z-invariant); shifted normalizations (`[1,99]`, TextSeal floor)
are marginally worse. A hard low-entropy gate on top of √H did **not** help val
(√H already down-weights those tokens smoothly). `t0` is flat over [0.25,0.75];
kept at 0.5.

**Window half-width H** (w=√H):

| H | 18 | 19 | 20 | 21 | **22** | 23 | 24 | 26 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| val | 0.2295 | 0.2437 | 0.2514 | 0.2622 | **0.2722** | 0.2661 | 0.2685 | 0.2601 | 0.2495 |
| train | 0.2156 | 0.2167 | 0.2111 | 0.2137 | 0.1939 | 0.1885 | 0.1856 | 0.1767 | 0.1654 |

Val maximizes at **H=22**; train prefers slightly smaller H (its own best ≈19–20)
but is uniformly far above its 0.1354 baseline everywhere. **H=22 is shipped**
(val-max, as requested); it sits inside a broad strong plateau, so it is not a
lone spike.

---

## Final configuration (shipped)
`scheme=sqrt` (`w=√H`), `norm=doc` (irrelevant for pure √H), window half-width
`H=22`, gate margin `t0=0.5`, gate width 4.0, global `v2` dedup, `max` channel
combine, entropy proxy `Qwen/Qwen2.5-0.5B-Instruct`. Calibration: logistic
`P=sigmoid(2.1835·z − 0.7019)` (IRLS on pooled train+val; monotonic, so it does
not change the rank-based metric — `raw` and `scores` give identical TPR).

## For the fusion step
`raw` = combined weighted z = `max(gumbel_z, textseal_z)`, still ~N(0,1) where the
families are silent (the H0 normalization is preserved under weighting), so it is
on the **same z-scale as the baseline `raw`** and can be fused identically. Do
not `max` over `scores` (P(z=0)≈0.33 floor ≈ base rate). Coverage ceiling is
unchanged (KGW/Unigram-only positive tokens remain invisible to these two
families).

## Files
- `wm_detect_entropy.py` — reuses base PRF/dedup; adds `token_weights`,
  `weighted_gated_center_z` (H0-normalized weighted z), `EntropyWeightedDetector`.
- `run.py` — regenerates everything (`python3 run.py`): calibrates, prints the
  harness metric, writes both score files. GPU-free.
- `scores_validation.jsonl`, `scores_test.jsonl` — `{document_id, scores∈[0,1],
  raw}`, one row/doc, `len==len(token_ids)` (validated by `_validate_out.py`:
  val 90 docs/95 704 tok, test 1320 docs/1 394 156 tok, TPR-from-disk 0.2722).
- `_tune.py`, `_tune2.py` — the sweeps above. `_explore.py` — entropy/alignment
  diagnostics. `_validate_out.py` — re-checks the output contract from disk.

## Bottom line
Entropy weighting **beat** the 0.2336 baseline: **val TPR@0.1%FPR = 0.2722
(+0.0386)** with `w=√H`, H=22. The winning weighting is **√H (concave)**, which
beat linear (0.2426), H² (0.2269), TextSeal's `0.1+0.9·norm` (0.2586), and every
low-entropy gate — reproducing TextSeal's "concave beats linear beats
superlinear" ablation. The effect is robust (both splits improve at the same H).
