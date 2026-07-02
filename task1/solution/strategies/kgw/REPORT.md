# KGW (Kirchenbauer green-list) watermark localizer — REPORT

Family: **KGW**, params from `dataset/watermark_config.yaml` (verified):
`gamma=0.25, delta=1.5, seeding_scheme="ff-anchored_minhash_prf-4-True-1306382177",
select_green_tokens=True, ignore_repeated_ngrams=True`.
Detector reference: `jwkirchenbauer/lm-watermarking@8292251`
(`extended_watermark_processor.WatermarkDetector`), cloned into `./lm-watermarking/`.
Tokenizer `Qwen/Qwen2.5-7B-Instruct` (only to confirm vocab; the 7B LM is never loaded).

## Headline result
**Validation TPR@0.1%FPR = 0.0364** (via `common.harness.evaluate`, 90 docs / 95 704 tokens).
Train TPR@0.1%FPR = 0.0369, pooled(train+val) = 0.0365 (robust, not a val fluke).

Context for the number: the dataset mixes 4 watermark families within each doc; the
ground-truth positive label means "any watermark active", but this detector only fires
on **KGW** spans. KGW is ~1/5–1/4 of watermarked spans here, so a KGW-only detector is
ceiling-limited to roughly that fraction of pooled TPR. With `delta=1.5` (a *weak*
watermark) the per-token green signal is modest, and the 0.1%-FPR operating point is set
by only ~51 clean tokens, so the metric is intrinsically small and noisy. The `raw` z is
emitted per token for the fusion agent, which combines all four families.

## The CUDA greenlist gotcha — how it was handled + proof
The greenlist is `torch.randperm(vocab_size, device=input_ids.device, generator=rng)[:γ·V]`
(`extended_watermark_processor.py:76`). `torch.randperm` returns a **different permutation
on CPU vs CUDA for the same seed**. The dataset's greenlists were built on a CUDA
generator, so detection must run `randperm` on **CUDA**. The PRF *seed* itself
(`anchored_minhash_prf` → `hashint`) uses a CPU fixed table and is device-independent — only
the permutation is device-sensitive.

Handling: `GreenListEngine` builds `torch.Generator(device='cuda')` and runs
`torch.randperm(..., device='cuda')`, exactly the repo's code path. `kgw_detector.selfcheck`
asserts the fast vectorized path matches the official `WatermarkDetector._score_sequence`
green mask **bit-for-bit** (verified on 4494+ scored tokens).

**Green-fraction sanity check** (mean green fraction of scored tokens, 20 validation docs):

| device | labeled-watermarked (POS) | clean (NEG) | verdict |
|---|---|---|---|
| **CUDA** (correct) | **0.293** | **0.241** | POS > γ=0.25, NEG ≈ γ ✅ |
| CPU (wrong RNG path) | 0.253 | 0.304 | signal gone / inverted ❌ |

POS is only mildly above γ because it averages KGW spans with the 3 non-KGW families
(which look ~γ to this detector). Per-span on CUDA: watermarked-span green-fraction
quantiles [10/25/50/75/90] = [0.19, 0.23, 0.28, 0.35, 0.40] vs clean [0.17, 0.21, 0.25,
0.29, 0.33]; ~24% of watermarked spans have green-fraction > 0.35 (the KGW ones, reaching
0.4–0.55). On CPU the watermarked spans do **not** light up — confirming the RNG device is
the deciding factor.

`vocab_size` is robust: {151643 (`tokenizer.vocab_size`), 151665 (`len(tokenizer)`),
151936 (Qwen2.5 logits dim)} give identical green masks on the sample. I use **151936**
(the model's logits dimension, which is what the generator's greenlist partitions).

## Method
1. **Per-token green indicator.** Seeding scheme parses to `anchored_minhash_prf`,
   `context_width=4`, `self_salt=True`, `hash_key=1306382177`. With `self_salt=True` the
   scored n-gram length is `4`; token `i` (i≥3) is GREEN iff it lies in the greenlist seeded
   by the 4-gram `(t[i-3..i])` (minhash anchor = the token itself). Computed on CUDA,
   vectorized, cached by `(seed,target)`; bit-exact vs the repo.
2. **`ignore_repeated_ngrams=True` (biggest single lever).** Within each doc, a repeated
   4-gram context is counted only at its first occurrence. Repetitive clean text otherwise
   produces green *clusters* that dominate the worst false positives at 0.1% FPR. Applying
   dedup **~doubled** the metric (0.0136 → 0.028 at a single window).
3. **Windowed green z-score.** Per token, `z_w = (green − γ·n)/sqrt(n·γ·(1−γ))` over a
   centered window of dedup-kept positions. Final score = **mean of `z_w` over half-widths
   {12,18,25,35,50}** (windows 25…101) **+ 0.4 · (own token green?)**. Multi-scale averaging
   is robust to the noisy operating point and to varying KGW span lengths (31–320 tokens);
   the small own-bit boost breaks ties toward tokens that are themselves green.
   - Rejected alternatives (all worse on train+val): plain (no dedup) best ≈ 0.0136;
     `min(left,right)` anti-bleed window ≈ 0.026 (suppresses boundary bleed but weakens
     in-span signal); own-bit *gating* (zeroing red tokens) hurt; large single windows blur
     spans and bleed across boundaries (top clean FPs are ~50% boundary-bleed, ~50% chance
     clean green-clusters).
4. **Calibration → [0,1].** 1-D logistic regression (Newton) fit on TRAIN maps the detector
   z to a probability. It is monotonic, so it does **not** change TPR@FPR; it only yields
   well-behaved probabilities for the contract. `raw` (the detector z) is the recommended
   input for the fusion stage.

## Window / calibration choices (final)
- `HALVES = [12,18,25,35,50]`, `OWN_BIT_BOOST = 0.4`, dedup within-doc, greenlists on CUDA.
- Logistic calibration `p = sigmoid(a·(z−μ)/σ + b)`; fitted `(a,b,μ,σ) ≈ (0.444, −0.111, 0.468, 1.189)`.
- Sensitivity: single-window dedup peaks ~0.03 around half≈22; Gaussian σ≈20 ≈ 0.033; the
  multi-scale mean is the most robust at ~0.036 (train 0.0369 / val 0.0364).

## Files written (this folder)
- `run.py` — regenerates everything (`python run.py`, or `--val` / `--selfcheck`).
- `kgw_detector.py` — CUDA green-list engine + bit-exact self-check vs the repo.
- `scores_validation.jsonl` (90 docs / 95 704 tokens), `scores_test.jsonl`
  (1320 docs / 1 394 156 tokens) — one JSON/doc: `document_id`, `scores` (calibrated [0,1],
  len==len(token_ids)), `raw` (per-token detector z, same length). Contract validated:
  all ids present exactly once, all lengths exact, all scores finite in [0,1]
  (test scores∈[0.178,0.892], raw z∈[−3.32,6.43]).
- `lm-watermarking/` — official repo @ pinned commit `8292251`.
- `_cache/` — cached green bits per split (fast reruns) + full run log.
- `scratch_*.py` — exploratory scripts (CUDA-vs-CPU proof, window sweeps); not required to
  reproduce (`run.py` is self-contained).

**Runtime:** full `python run.py` = ~60 s on the RTX 4000 Ada (train+val cached; test green
bits 55.8 s for 1.39 M tokens / 369 164 unique `(seed,target)` greenlist evaluations).

## Blockers / workarounds
- **CUDA RNG path** was the core risk; handled + proven bit-exact (above).
- **int64 overflow in the PRF** (`salt_key·hashint·hashint` overflows int64): reproduced the
  repo's exact `torch` int64 wraparound in the vectorized path, then `% (2**64−1)` in Python
  big-int space before `manual_seed` — verified by the bit-exact self-check.
- **First 3 tokens per doc** have no full 4-gram → unscored (assigned low score); negligible.
- **Metric noise:** at 0.1% FPR the threshold rests on ~51 clean tokens, so nearby configs
  vary ±0.005; chose the multi-scale mean for robustness rather than the single best val point.
- No blockers requiring parent action.
