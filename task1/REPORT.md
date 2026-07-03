# SeeWeedZ — Task 1: Text Watermark Localization
## Technical report · CISPA European Championship Finals · 2026-07-03

**Standing at time of writing (08:30, 90 min before close):** Task 1 public
**0.4893 — rank 1** (own score, leader). Overall **rank 1**. Trajectory over
~20 hours: **0.1474 → 0.4893** public TPR@0.1%FPR, 88 accepted submissions
from the main pipeline, 4 model generations, 2 humans + a relay of coding
agents + a JURECA A100 reservation.

---

## 1. The task

1,500 Qwen2.5-7B-Instruct token sequences (90 train / 90 val labeled, 1,320
test) mixing human text, clean model text, and spans generated with one of
four watermarks — **TextSeal** (dual-key PRF), **Gumbel-max** (single-key
PRF), **KGW** (context-hashed greenlist, γ=0.25, δ=1.5, CUDA-Philox), and
**Unigram** (fixed greenlist) — with keys and configs disclosed, per-token
family hidden. Output: a confidence in [0,1] for every token. Metric:
**TPR @ 0.1% FPR pooled over all tokens** — the entire game is the extreme
null tail (~50 false-positive tokens of budget per 90-doc split).

## 2. Final architecture — the "menu-HSMM" stack

A count-augmented, **exact-duration semi-Markov model** over per-token,
per-family log-likelihood-ratio emissions. Everything is generative and
hand-derived; the only fitted objects are small empirical tables.

**States** {clean, gumbel, textseal, kgw, unigram}.

**Emissions** (per token, per family, all *conditioned on the 7B generator's
own probability of the observed token*, 7 quantile bins — extracted by
teacher-forcing the real generator on JURECA):
- *Gumbel / TextSeal:* the PRF value of the observed token, transformed
  through its **exact null CDF** (PRF reimplemented bit-exactly vs the
  official repos and verified); watermarked densities are empirical
  histograms with tail-focused bins. TextSeal is scored as a dual-key
  mixture (either key may have generated a token).
- *KGW:* green-bit Bernoulli with **empirical q0/q1 tables over
  (p-bin × greenlist-mass-bin)** — greenlist mass g0 computed per position
  with the full CUDA greenlist and 7B softmax.
- *Unigram:* fixed-greenlist Bernoulli, token-id deduplicated.
- *Argmax-consistency channels:* Gumbel-max generation picks
  `argmax_v R_v^(1/p_v)`. We recompute that argmax **over the entire 152k
  vocabulary** for every token and every key (A100 jobs, PRF parity-checked
  in-kernel). The observed token's exact rank and margin become extra
  emission channels — in the lowest-p bin, watermarked tokens are the exact
  argmax 18.8% vs 4.6% for clean, the sharpest signal found anywhere.

**Durations — the decisive discovery.** Span lengths in the labeled data are
drawn from a **seven-atom menu {24, 31, 47, 63, 95, 159, 320}: 94% of all
792 spans match exactly.** The semi-Markov model scores spans as whole
blocks of exactly these lengths (a matched filter). This single change took
one model from public 0.3914 → 0.4195 and structurally eliminated the
boundary-halo false positives that no post-hoc trimming could touch.

**Doc-level priors.** The generator also fixes the spans-per-doc
distribution ({0:2, 1:2, 2:4, 3:12, 4:22, 5:26, 6:22} per 90 docs,
identical in train and val) — encoded as a count-augmented state space with
a terminal count prior.

**Fitting.** Span families are assigned by per-family span statistics, then
one EM pass re-absorbs low-signal "unknown" spans via the model's own
posterior. Output is per-token **log-odds** (posterior probabilities
saturate and destroy tail ranking), plus a small own-token evidence bonus
for within-span sharpness.

**Ensembling.** z-normalized blends of member variants (emission
parameterizations × transition configs), gated on both labeled splits, with
the public leaderboard as the only arbiter between architecture families.
Final mixes blend our members with teammates' independent models (an
LLR+CNN line and a LightGBM fusion line) through a shared
`friends/<score>.jsonl` folder with an auto-blend-and-submit watcher.

## 3. The discoveries that mattered (in order of impact)

| # | Discovery | Effect |
|---|---|---|
| 1 | **Span-length menu** — 7 exact atoms cover 94% of spans; semi-Markov matched filter | +0.03 solo, compounding through every later member |
| 2 | **Per-family recall audit** — the original window detector had *zero* recall on KGW/Unigram/unknown ≈ 45% of watermarked mass; only a probabilistic sequence model (HMM), not any z-score fusion, could harvest it | 0.1771 → 0.2585 |
| 3 | **Condition on generator probability, not entropy** — p_obs from the true 7B beats entropy proxies; 7B beats the 0.5B proxy by +0.05 public | 0.2605 → 0.3204 → 0.3811 |
| 4 | **Full-vocab argmax rank** — exact Gumbel-max consistency over 152k candidates reaches the low-p "dead zone" | +0.006 via blends |
| 5 | **Validation is architecture-biased** — 90-doc val transfers at 0.62 for window models vs 0.88–0.93 for HSMMs; rank variants on both splits, architectures on public | prevented at least two wrong turns |
| 6 | **Blend decorrelated lines, not variants** — teammate models at public 0.4763 blended with ours (+0.0107 over their solo); config-ensembles of our own family plateaued | 0.4678 → 0.4881 team mixes |

## 4. Negative results (all measured, all documented in RUNLOG)

- **Analytic emissions crater**: the closed-form Gumbel density f(r|p) and
  the exact-g0 KGW form both lose badly to empirical binned tables — proxy
  error explodes through exact formulas; histograms absorb it.
- **KGW through any window statistic**: four public failures (hinge ×2,
  gated-max, quantile-max). Only the HMM harvested KGW.
- **Supervised stacks**: 56-feature GBM (cross-fitted) 0.3985 public;
  LSTM-class models ruled out on the same grounds — 180 labeled docs
  cannot outlearn a generative model of a *known* process.
- **Boundary post-processing** (CUSUM/erosion/Kadane trims): the +0.06
  oracle prize exists but is unreachable post-hoc; the menu-HSMM gets it
  structurally instead.
- **Gap-length atoms** ({12,16} template gaps): real regularity, zero
  metric effect when modeled.
- **Sampling-parameter grid** (τ, top-p): flat — generation was plain
  τ=1 sampling.
- Rank-normalized pooled test calibration; mean-fusion; multi-scale max;
  greedy span extraction; dynamic per-family routing; self-training — all
  documented with numbers in `task1/solution/RUNLOG.md`.

## 5. Compute & operations

- **JURECA (training2625, A100s):** 7B teacher-forced extraction of
  p_obs / greenlist masses / top-K candidate sets / **full-vocab argmax
  ranks (6-way sharded, ~8 min)** / sampling-parameter grids. Everything
  cached under `task1/solution/common/*_cache/` and committed (except two
  >100MB files, regenerable by sbatch scripts in `task1/solution/cluster/`).
- **Local box (22 cores + RTX 4000):** all HSMM fitting/scoring (pure
  numpy), member fleets in parallel, 0.5B proxy passes.
- **Agent relay:** Claude Code and Cursor agents in shifts, with explicit
  RUNLOG handoffs; parallel teammate agents on tasks 2/3 and on independent
  task-1 model lines; shared submission cooldown (~5 min) coordinated
  through submit queues and score-named file drops.
- **Discipline that paid:** every submission logged with its HTTP response;
  zero-downside submission policy (server keeps best-per-team); both-splits
  gating for members; kill-list maintenance so no idea was retried twice.

## 6. Where the remaining headroom is

~25% of watermarked tokens sit at generator probability ≈ 1, where sampling
had no freedom and **no watermark signal was ever embedded** — recall there
is information-theoretically unavailable. Between our 0.4893 and that
ceiling the gap is mostly low-signal short spans; the levers we'd try with
another day: cross-team stacking with proper out-of-fold calibration, and
per-span (rather than per-token) evidence sharing across the four families.

---

*Full chronological detail, every submission id and HTTP response, and every
dead end: `task1/solution/RUNLOG.md` (≈1,600 lines). Architecture code:
`task1/solution/strategies/hmm_posterior/`.*
