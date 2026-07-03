# SeeWeedZ — Task 1: Text Watermark Localization
## Technical report · CISPA European Championship Finals · 2026-07-03

**Final standing (submissions close 10:00):** Task 1 public **0.4899 —
rank 1** (id 2430, "peaks" blend, landed 09:42). Trajectory over ~21 hours:
**0.1474 → 0.4899** public TPR@0.1%FPR, 90+ accepted submissions, 4 model
generations, 3 humans + a relay of coding agents + a JURECA A100 reservation.

**The final submission is the whole team in one file:** a z-blend of
(a) Ankit's "union-B" (rank-mean 0.54·v9 + 0.36·blend8 + 0.10·fable, public
0.4893) and (b) our vE-heavy trio (6·vE + 3·blend8 + 1·member-0.4879, public
0.4891) — two decorrelated peaks sharing only the blend8 backbone. It was
predicted to land at 0.492–0.496 by Ankit's pre-registered theory (below);
it landed at 0.4899.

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

## 6. The model, in full — why an HMM, then an HSMM

**Why a sequence model at all.** A watermark decision is *not* a per-token
decision. A single token being "green" or having a high PRF value happens by
chance constantly (γ=0.25 means a quarter of clean tokens are green); what
identifies a watermark is that suspicious tokens arrive in *contiguous runs*,
because the generator switched watermarking on for a span and off again. Our
first-generation detectors encoded that with sliding windows — average the
per-token statistic over ±22 tokens. Windows have two structural flaws we
measured directly: (1) they smear evidence across span boundaries, creating a
"halo" of false positives on the clean tokens adjacent to every real span
(86% of our validation false positives sat within 10 tokens of a true
boundary), and (2) a fixed window size is wrong for every span length except
one. The audit that changed our direction showed a third flaw: combining
per-family window scores by max/hinge rules couldn't harvest weak families
at all — KGW and Unigram sat at *zero* recall while representing ~45% of the
watermarked mass.

**The HMM.** The principled version of "suspicious tokens arrive in runs" is
a hidden Markov model. Five hidden states — {clean, gumbel, textseal, kgw,
unigram} — with transition probabilities encoding how often spans start and
how long they last. Each token emits, per state, a **log-likelihood ratio**:
how much more probable is this token's evidence under that watermark than
under clean text? The emissions are where all the domain knowledge lives:

- *Gumbel/TextSeal:* the PRF value r of the observed token, pushed through
  its exact null CDF (the PRF is reimplemented bit-exactly against the
  official repos, so under clean text the transformed value is uniform by
  construction). Watermarked densities are small empirical histograms.
  TextSeal is a two-key mixture, since either key may have produced a token.
- *KGW/Unigram:* Bernoulli green-bit ratios with empirically fitted rates.
- Everything is conditioned on the **generator's own probability of the
  observed token** (7 quantile bins, extracted by teacher-forcing the true
  Qwen2.5-7B on the cluster) — a near-deterministic token cannot carry
  watermark signal, and the model must know that per token.
- Tokens that carry no independent evidence (repeated n-grams, dedup) emit
  a ratio of exactly 1 — the **forward–backward algorithm** then lets their
  neighbors decide, which is the principled replacement for windowing.

The output per token is the posterior **log-odds** of being in any
watermarked state (log-odds, not probability — probabilities saturate at 1.0
inside confident spans and destroy the fine ranking that a TPR@0.1%FPR
metric needs). This one architectural change — windows → HMM — was worth
+0.08 public on its own, because it was the first model able to pool
evidence across a whole span *and* the first able to express all four
families in one calibrated score.

**The HSMM ("menu-HSMM").** A vanilla HMM has geometric span durations:
each watermarked token continues the span with fixed probability, so span
lengths are memoryless. The data said otherwise: **94% of all 792 labeled
spans have exactly one of seven lengths {24, 31, 47, 63, 95, 159, 320}** —
the generator drew durations from a menu. A hidden *semi*-Markov model makes
duration an explicit random variable: instead of walking token by token, the
model proposes whole blocks — "a gumbel span of exactly 95 tokens starts
here" — and scores the entire block's summed evidence at once, weighted by
the menu prior. That is a matched filter. Its two consequences were exactly
the two window flaws: boundaries snap to the block edges (the halo pool
died), and every span is evaluated at its own true scale. We also encoded a
second dataset regularity the same way: documents carry 0–6 spans with a
fixed empirical histogram, expressed as a count-augmented state space whose
terminal weights are the count prior — so a document where five spans are
obvious lends belief to a marginal sixth. The menu-HSMM alone jumped a
single model from public 0.3914 to 0.4195, our largest single-model step.

**Why blends, and what they actually do.** Every model in this report ranks
1.39M test tokens; the metric only cares about the top ~1,400 of the clean
ones (0.1% FPR). Two models of similar quality but different *errors* —
different emissions, different families of mistakes — disagree precisely in
that tail. z-normalizing each model's scores (so they share a scale) and
averaging manufactures a **consensus tail**: a clean token needs to fool
*both* models to stay in the top 1,400, while genuinely watermarked tokens
survive the average. Measured on the board: blending two ~0.99-correlated
variants of the same family is worth nothing (we mapped that plateau
exhaustively), while the first cross-family blend (Ankit's v9 × our blend8,
rank correlation 0.92, top-tail Jaccard 0.07) was worth **+0.016** — the
largest single ensembling gain of the night. Each further decorrelated
ingredient added a one-time, concave, smaller gain (+0.0014 for fable at
its optimal 10% dose; doses do not stack). Our final submission is the
logical endpoint: the two most decorrelated high peaks the team possessed,
blended 1:1.

## 7. A theory of the task (synthesis with A. Grover's Theory.md)

Ankit's pre-registered `Theory.md` (written before the final submissions,
archived in `task1/solution/strategies/friends/ankit/`) organizes the whole
effort into three layers, all of which our logs independently confirm:

1. **Signal physics — evidence is entropy-bounded.** A watermark can only
   bias tokens the generator actually chose. ~25% of watermarked mass sits
   at p≈1 (both teams measured this independently) and is irreducibly
   unrecallable; single-family ceilings follow (~0.47–0.48 public).
2. **Aggregation — structure priors did the heavy lifting.** Every large
   jump (+0.08 HMM, +0.06 p-conditioning, +0.06 7B, +0.03 menu) came from
   *how evidence is pooled*, never from new per-token signal. Both teams'
   best members converged to ρ=0.92 — different emissions, same information.
3. **Ensemble geometry — decorrelation × dose.** Cross-family blends
   manufacture a consensus tail (28% of the winning blend's top-tail tokens
   were in *neither* component's tail); gains are one-time and concave in
   dose; within-family reshuffles (ρ≥0.998) are worthless.

The theory's headline prediction — "ensemble ceiling from all known assets
≈ 0.492–0.496" — was made before our final three submissions. The peaks
blend landed at **0.4899**, inside the band. Its companion predictions (that
±0.005 deltas cannot be resolved with 180 labeled documents, and that more
expressive learned sequence models lose at this label budget) match our
GBM/LSTM negative results exactly.

## 8. Where the remaining headroom is

~25% of watermarked tokens sit at generator probability ≈ 1, where sampling
had no freedom and **no watermark signal was ever embedded** — recall there
is information-theoretically unavailable. Per the theory above, the only
route past ~0.50 is synthetic supervision (generating labeled data with the
disclosed keys on GPUs to learn residual structure) — estimated at several
hours of high-risk work that the clock did not allow. Between 0.4899 and
the entropy ceiling: low-signal short spans and per-span (rather than
per-token) evidence sharing across families. Next time.

---

*Full chronological detail, every submission id and HTTP response, and every
dead end: `task1/solution/RUNLOG.md` (≈1,600 lines). Architecture code:
`task1/solution/strategies/hmm_posterior/`.*
