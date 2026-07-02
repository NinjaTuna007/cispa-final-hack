# TextSeal + Gumbel-Max per-token watermark localizer

**Family:** TextSeal + Gumbel-Max (2 of the 4 families in task1).
**Best validation TPR@0.1%FPR (combined, pooled over all tokens):** **0.2336**

| split | gumbel-only | textseal-only | **combined (max)** |
|---|---|---|---|
| validation (90 docs, 95 704 tok, 46.3% pos) | 0.1525 | 0.1077 | **0.2336** |
| train (90 docs) | 0.1310 | 0.0824 | 0.1354 |
| train+val pooled (used for tuning) | — | — | 0.1971 |

Gumbel-Max is the stronger channel; combining the two by `max` nearly doubles
val TPR (0.153 → 0.234), i.e. the two families mark **largely disjoint spans**.

---

## Method

Detection needs **no language model, no tokenizer, no GPU** — `token_ids` are
authoritative and the PRF is scored only for the *observed* token (no vocab
enumeration). Everything is vectorized numpy; full run (val + 1.32 M-token test)
takes ~3 s.

1. **Exact PRF (verified).** `wm_detect.py` reimplements the TextSeal/Gumbel-Max
   PRF from `facebookresearch/textseal@788fe8b`
   (`textseal/watermarking/core.py`) in int64 (torch-long) two's-complement
   numpy. `_verify.py` checks the integer hash matches the repo's `prf_uniform`
   **bit-for-bit** on 40 000 random (window, token, key) triples across ngram
   2/3 and all our keys (the only diff is the repo's float32 vs our float64 —
   ≤3e-8, irrelevant). For each position `i`, with the previous `ngram` tokens
   as context `w`: `r = PRF(w, token_i, key) ∈ [0,1)`, and per-token score
   `s_i = -ln(1 - r)` — Exp(1) under H0, elevated where the watermark was active.
   - **Gumbel-Max**: `key=2004683203`, `ngram=2`, `s = -ln(1-r)`.
   - **TextSeal**: dual key `947821031`/`1562881159`, `ngram=3`, `alpha=0.5`,
     early fusion `s = 0.5·(-ln(1-r_a)) + 0.5·(-ln(1-r_b))` (H0 mean 1,
     variance `θ_R = α²+(1-α)² = 0.5`).
   Alignment was confirmed by an offset sweep (offset 0 maximizes pos−neg mean).

2. **Dedup = the single biggest lever (`scoring_method: v1`/`v2`).** Raw
   per-token scores give only ~0.003 TPR — the null had a huge upper tail (z up
   to ~21). Cause: **repeated n-grams**. An identical `(context, token)` yields
   an identical PRF value, so in repetitive/code/formatting regions the *same*
   high score piles up and a windowed mean explodes. Scoring only **novel**
   n-grams (global first-occurrence dedup within the doc, `v2` = context+token)
   removes this: it lifted combined val TPR from 0.011 → 0.135. `v2` beat `v1`;
   global beat local-window dedup. (Vectorized via `np.unique` first-occurrence.)

3. **Localization = edge-aware "gated-centered" windowing.** After dedup the
   remaining false positives were **100% at span boundaries** — a centered
   window on a negative token just outside a span bleeds into it ("halo").
   Fix (`_gated_center_z`): a centered window (half-width **H=26**) gives the
   local mean-shift z (strong on span interiors *and* edges); a **gate** built
   from the two non-overlapping half-windows,
   `gate = clip((min(z_left, z_right) − t0)/w, 0, 1)`, `t0=0.5`, zeroes the halo
   (outside a span the away-side half-window is null → `min ≤ 0` → gate 0) while
   keeping interiors at gate 1. `z = z_centered · gate`. This beat a plain
   centered mean (0.149), pure erosion `min(z_left,z_right)` (0.213), and mean/
   soft blends — final **0.234**. Channels are combined by `max`.

4. **Calibration → `scores`.** Logistic `P = sigmoid(2.1587·z − 0.6758)` fit by
   IRLS on pooled train+val `(z, label)` (`fit_logistic`). Monotonic in z, so it
   does not change the rank-based metric; it just turns z into a probability.

### Hyperparameters (tuned on **train+val pooled** for stability → 1320-doc test)
`H = 26` (both channels), gate margin `t0 = 0.5`, gate width `4.0` (irrelevant at
the operating point), global `v2` dedup, `max` channel combine. The val surface
is a broad plateau (H∈[24,30], t0∈[0,1] all ≈0.22–0.24); train prefers slightly
smaller H, so H=26 is the robust pooled optimum (neighbors within ~0.01).

---

## For the fusion step (please read)

- **Use `raw`, not `scores`, when fusing across families.** `raw` = the combined
  per-token z = `max(gumbel_z, textseal_z)`. It is ~N(0,1) where my families are
  silent and elevated where they fire — on the same z scale for both channels.
  - val `raw`: negatives mean **0.048**, p99.9 **1.95**; positives mean **1.27**;
    strong my-family cores reach z≈8–18.
  - test `raw`: median **0.00**, p99 **8.09**, max **17.65**, ~**9.8%** of tokens > 2.5.
- **Do not `max` over my `scores`.** `scores` is an *honestly calibrated*
  probability, so P(z=0) ≈ **0.337** (≈ the 46% base rate): a token my channels
  don't mark still has real probability of being watermarked by KGW/Unigram.
  That 0.34 floor would swamp a naive `max`-of-scores fusion. Blend on `raw`
  (e.g. per-family `max` of z, or a logistic over `[gumbel_z, textseal_z, kgw_z,
  unigram_z]`), then calibrate once at the end.
- **Coverage ceiling.** ~⅓ of positive tokens are KGW/Unigram (my channels are
  correctly blind to them — 0 leakage: their median combined z is ~0.3), so my
  standalone ceiling is ≈0.71; KGW + Unigram agents cover the rest. Gumbel is my
  stronger channel; TextSeal's per-token variance is lower (θ_R=0.5) but its
  signal is weaker here.
- Remaining within-family misses are unavoidable without the LM: low-entropy
  tokens carry ~no watermark signal, and repeated-context tokens inside a span
  were plain-sampled (null) yet still labeled positive.

---

## Files
- `run.py` — regenerates everything; `python run.py` from this folder or repo
  root (paths are resolved absolutely). Fits calibration, prints the harness
  metric, writes both score files.
- `wm_detect.py` — exact PRF + raw scores + dedup + gated-centered z + `combined_z`.
- `scores_validation.jsonl`, `scores_test.jsonl` — one obj/line:
  `{document_id, scores (calibrated [0,1]), raw (combined z)}`, `len == len(token_ids)`.
- `_verify.py` — PRF bit-for-bit check vs the repo (run: `python _verify.py`).
- `_validate_out.py` — re-checks the output contract + re-derives the metric.
- `repo/` — `facebookresearch/textseal` @ pinned commit `788fe8b` (reference).

## Blockers / workarounds
- **Repo import pulls heavy optional deps** (`sentence_transformers`, etc. via
  `textseal/__init__.py`). Worked around by loading `core.py` in isolation
  (importlib) **only in `_verify.py`**. The runtime (`wm_detect.py`) needs no
  repo import.
- **No HF download / no 7B model needed.** Per-token detection scores only the
  observed token, so vocab size is never required and the tokenizer/model are
  never loaded (12 GB GPU untouched; KGW agent's CUDA left alone).
