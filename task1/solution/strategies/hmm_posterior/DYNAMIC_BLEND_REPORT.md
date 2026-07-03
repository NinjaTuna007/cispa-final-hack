# Dynamic per-family blend routing — local-only experiment

Idea: instead of one fixed z-weight vector for every token, use a
baseline blend to bucket tokens into watermark families (gumbel,
textseal, kgw, unigram, unknown, clean), then let each family route
to its own best member(s) from the healthy pool. Two tagging
approaches tried: (A) span-family from TRAIN labeled spans via
`assign_family` (val/test: predicted spans from the blend8 baseline
thresholded at a TRAIN-only FPR=0.1% operating point -- no label
leakage), (B) per-token channel-argmax with no span aggregation
(usable identically on train/val/test, no label dependency at all).

## Results

| method | train TPR | val TPR |
|---|---|---|
| fixed blend8 | 0.5027 | 0.5110 |
| uniform z-avg | 0.4947 | 0.5079 |
| best single (plain) | 0.5138 | 0.4642 |
| dynamic A (span-family, hard route) | 0.6958 | 0.5106 |
| dynamic B (per-token argmax, hard route) | 0.5141 | 0.4720 |

blend13 val bar: 0.5153. Fixed blend8 val: 0.5110 (train 0.5027).

## Per-family routing chosen (approach A, span-family)

- **gumbel**: {'condfam': 3.0, 'condrank': 2.0}
- **textseal**: {'condfam': 3.0, 'condrank': 2.0}
- **kgw**: {'flat_A': 1.0, 'flat_B': 1.0, 'flat_M2': 1.0}
- **unigram**: kept baseline blend8 (too few train tokens or no gain)
- **unknown**: {'condfam': 3.0, 'condrank': 2.0}

approach A: train 0.6958, val 0.5106

## Per-family routing chosen (approach B, per-token argmax)

- **gumbel**: {'joint': 1.0}
- **textseal**: {'plain': 1.0}
- **kgw**: {'plain': 1.0}
- **unigram**: {'plain': 1.0}
- **unknown**: kept baseline blend8 (too few train tokens or no gain)

approach B: train 0.5141, val 0.4720

## Verdict

Dynamic routing did NOT beat blend8 (+0.005) or blend13's val bar locally. Best dynamic variant: dynamic A (span-family, hard route) val 0.5106 vs blend8 0.5110.

No test file written (bar not cleared).

## Pitfalls observed
- **Label noise / tiny families**: KGW and unigram labeled spans are extremely rare in train (run.py's own comment: 0 assignable unigram spans in train), so any per-family weight fit on those buckets is fit on a handful of tokens -> high variance, gated out here by the `n>=20 token` guard in `greedy_fit`.
- **180-doc overfit**: greedy coordinate ascent selects on TRAIN TPR only; the val column is a genuine holdout check, not part of the objective, but with this few labeled docs a family bucket that looks good on train can still be luck.
- **Family misassignment on test (approach A)**: test spans are *predicted* from a noisy baseline threshold, not known; a wrong predicted span boundary feeds the wrong tokens into `assign_family`, and genuinely-watermarked tokens the baseline misses never get routed at all (they stay on the baseline blend, same as before) -- so approach A's test-time upside is capped by the baseline's own recall.
- **Approach B noise**: single-token channel evidence (no span smoothing) is much noisier than span-level z-tests; the u>=0.75 cutoff is a heuristic, not fit to the null distribution's actual tail, so tagging precision is unverified beyond the TPR check itself.
