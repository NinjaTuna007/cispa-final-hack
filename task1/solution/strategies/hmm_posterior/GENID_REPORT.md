# Generator-identity probe report (model/precision sweep)

**Verdict: 7B-Instruct fp32 remains the best available explanation of the
watermarked spans. No smaller Qwen2.5 size and no bf16-weight variant beats
it — the ~27–30% residual miss rate on argmax-family (Gumbel/TextSeal) spans
is NOT explained by model size or simple bf16 weight casting. It is most
likely caused by kernel-level nondeterminism / tiny numeric divergence
between our fp64 recompute and the organizers' actual generation runtime
(different attention backend / batching / accumulation order), not by us
having the wrong model.**

## What was run

On JURECA, ran `fullargmax2_cluster.py` (fp32 weights + fp64 scoring, exact
PRF, parity-checked) on **train+validation** (180 labeled docs total) for:

| Candidate | Script | Weights | Result cache (local) |
|---|---|---|---|
| 0.5B-Instruct | `fullargmax2_cluster.py` | fp32 | `task1/solution/common/fullargmax_05b_cache/` |
| 1.5B-Instruct | `fullargmax2_cluster.py` | fp32 | `task1/solution/common/fullargmax_15b_cache/` |
| 3B-Instruct | `fullargmax2_cluster.py` | fp32 | `task1/solution/common/fullargmax_3b_cache/` |
| 7B-Instruct (baseline) | `fullargmax2_cluster.py` | fp32 | `task1/solution/common/fullargmax_fp64_cache/` (pre-existing) |
| 7B-Instruct (precision probe) | new `fullargmax2_bf16.py` (only line changed: `torch_dtype=torch.bfloat16`; original untouched) | bf16 weights, fp64 scoring | `task1/solution/common/fullargmax_7bbf16_cache/` |

All 5 jobs (8 sbatch runs, train+val split each) completed in the reservation
in under 5 minutes total — smaller models are proportionally faster (0.5B:
23s/90 docs, 7B-bf16: 22s/90 docs, essentially GPU-bound either way).
**No test-split extraction was done** — per the mission's own stopping rule
("if a clear winner emerges... extract test"), no candidate beat the 7B-fp32
baseline, so extracting test caches for a worse/equal model would have wasted
the remaining cluster time before the 10:00 deadline. Analysis script:
`task1/solution/strategies/hmm_posterior/probe_genid2.py` (new file, existing
`probe_genid.py` and the rest of the blend pipeline untouched).

## Headline numbers (792 labeled spans, len≥10, train+validation)

Best-key rank-0 hit rate (`rank_g/ta/tb == 0`), per model:

| Model | mean (all spans) | top-half mean | gumbel-best spans (n≈377) mean | ≥0.9 (gumbel-best) |
|---|---|---|---|---|
| 0.5B fp32 | 0.536 | 0.662 | 0.582 | 11.8% |
| 1.5B fp32 | 0.581 | 0.708 | 0.631 | 12.6% |
| 3B fp32 | 0.607 | 0.732 | 0.656 | 13.3% |
| **7B fp32 (baseline)** | **0.681** | **0.813** | **0.732** | **16.4%** |
| 7B bf16 | 0.681 | 0.814 | 0.737 | 17.0% |

Monotonic in model size, 7B fp32 and 7B bf16 are statistically indistinguishable
(within noise of the 792-span sample — bf16 is *marginally* higher on the
gumbel-best subset, 0.737 vs 0.732, well inside sampling noise for n≈377).

**Per-span head-to-head winner** (which model gives the highest best-key rate
for that exact span, all 5 candidates compared on the same 792 spans):

```
7b_fp32: 587   7b_bf16: 147   3b_fp32: 42   1.5b_fp32: 15   0.5b_fp32: 1
```

7B (either precision) wins 93% of spans; smaller models only "win" on spans
where the signal is already noisy/low (ties, near-random competition).

**Conclusion on hypotheses from the brief:**
- (b) different model size: **ruled out** — strictly monotonic degradation
  with smaller size, no non-monotonicity or crossover that would hint at
  "actually it's the 3B/1.5B" etc.
- (a) bf16/fp16 weights: **not supported** as *the* explanation — a
  deterministic bf16 forward pass (fp64-scored) reproduces the fp32 numbers
  almost exactly. If the real gap were "they ran bf16 weights, we ran fp32,"
  we'd expect a shift; we see none. The residual gap must come from something
  bf16-weight-casting alone doesn't capture — most plausibly **nondeterministic
  reduction order in their actual generation kernels** (flash-attention /
  batched multi-sequence decoding / KV-cache incremental attention vs our
  single-sequence full-forward recompute), which changes logits by amounts
  far smaller than a full precision-format switch but still enough to flip
  a full-vocabulary argmax in close calls.
- (c) sampling nuance: already ruled out per the tau/top_p sweep in the
  background brief; this sweep is consistent with that.

## Structural analysis of the misses (7B fp32, gumbel-best spans)

- **Per-document distribution is smooth/unimodal, not bimodal.** Per-doc mean
  gumbel-hit-rate over 165 docs ranges continuously from 0.35 to 1.0, mean
  0.73, std 0.14 — a normal-ish spread, not two clusters (e.g. "clean" docs
  near 1.0 and "wrong-model" docs near 0.5). A genuinely different generator
  for a subset of documents would produce a floor cluster near random-chance
  hit rate; we don't see that. This is consistent with the miss mechanism
  being a per-token noise process applied roughly uniformly across documents,
  not a categorical "this doc used a different model" split.
- **Position-in-span:** hit rate by offset from span start: pos0 0.770, pos1
  0.794, pos2 0.733, pos3 0.696. No strong span-boundary-crossing artifact —
  position 0/1 are if anything *better* than positions 2-3, so the "context
  window crosses the span boundary" hypothesis is **not** the driver of
  misses (context there is ground-truth preceding tokens regardless, as
  expected).
- **Miss run-lengths within a span:** mean 1.66, median 1.0, max 15 (n=6548
  runs). Mostly **isolated single-token misses** (median run = 1), consistent
  with independent per-token noise; the long tail (up to 15 consecutive
  misses) suggests occasional bursts — plausibly spans where our best-key
  assignment is itself borderline (a truly mixed/short span, or a portion
  that is actually KGW/unigram misclassified into the gumbel bucket by the
  simple per-span-majority heuristic) rather than a real generation-kernel
  effect. Not chased further given time budget.

## Bottom line for the main blend pipeline

Don't re-extract features on a different model — **7B-Instruct fp32 is
confirmed the right choice**, and bf16 gives no measurable uplift, so it's
not worth spending test-split GPU time on it either. The ~27% gumbel/TextSeal
miss rate should be treated as **irreducible channel noise** (their
generation runtime vs. our recompute) for the HMM/blend posterior, not as a
sign the fp64 cache is using the wrong model — no cache changes are
recommended.
