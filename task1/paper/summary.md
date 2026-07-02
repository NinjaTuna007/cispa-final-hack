# Task 1 — TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection

> **Authors** Tom Sander, Hongyan Chang, Sylvestre-Alvise Rebuffi, Tomáš
> Souček, Tuan Tran, Valeriu Lacatusu, Alexandre Mourachko, Surya Parimi,
> Christophe Ropers, Rashel Moritz, Vanessa Stark, Hady Elsahar, Pierre
> Fernandez · FAIR, Meta Superintelligence Labs · **arXiv** 2605.12456 (21 May
> 2026, cs.CR) · **PDF** `paper/textseal.pdf`
>
> **Confidence: HIGH.** Rewritten from the actual paper (pages 1–20: intro,
> method, all main experiments, ablations, and radioactivity/distillation
> section; appendices A–E, pp. 21–41, not yet read in full — the equations and
> results below are all from the verified main text).

---

## One-sentence essence

TextSeal is a **distortion-free, non-deterministic** LLM watermark built on
top of Gumbel-max sampling that fixes its three practical weaknesses at
once — no output diversity, poor detection on low-entropy text, and no way to
tell *which part* of a long/mixed document is watermarked — via **dual-key
routing**, **entropy-weighted detection**, and a **multi-region localization
search**, and shows the resulting signal both survives heavy dilution/editing
and (like prior "radioactive" watermarks) **transfers through model
distillation**, giving model owners a way to detect unauthorized training on
their outputs.

## Background: Gumbel-max watermarking (what TextSeal builds on)

At each generation step, a secret key $K$ and the last $k$ tokens (context
window $\mathbf{w}$) seed a pseudo-random function giving every vocabulary
token $v$ a value $R_v = \text{PRF}(v, \mathbf{w}, K) \in [0,1]$. The next
token is
$$x_t = \arg\max_v R_v^{1/p_v^{(t)}},$$
which is provably **single-token non-distortive**: in expectation over the
random key, the selected token still follows the model's original
distribution $p^{(t)}$ (Proposition 1). Detection re-derives $R_t$ for the
tokens actually emitted and computes
$$S_T = -\sum_{t=1}^T \ln(1-R_t),$$
which is $\Gamma(T,1)$-distributed under $H_0$ (no watermark), giving an
**exact** p-value $\text{p-value}(s) = \Gamma(T,s)/\Gamma(T)$ (upper
incomplete gamma ratio). Detectability under $H_1$ grows with the completion's
entropy $H_T$ (Prop. 3): $\mathbb{E}[S_T] \ge T + (\pi^2/6 - 1)H_T$ — confident
(low-entropy) generations carry almost no watermark signal, which motivates
entropy weighting below. The key drawback: Gumbel-max is **fully
deterministic** given a fixed prompt+key, so repeated generation gives
identical output (no diversity).

## TextSeal's three additions

### 1. Dual-key routing (restores diversity, stays distortion-free)

Maintain two secret keys $k^{(1)}, k^{(2)}$; at each step pick $k^{(1)}$ w.p.
$1-\alpha$ or $k^{(2)}$ w.p. $\alpha$ and Gumbel-max-sample with the chosen
key's PRF. $\alpha \in [0, 0.5]$ trades off diversity vs. detectability
($\alpha=0$: original deterministic scheme; $\alpha=0.5$: maximum diversity).
The detector doesn't know which key produced each token, so it computes both
scores and **fuses them before thresholding** ("early fusion"):
$$s_i = (1-\alpha)\, s_i^{(1)} + \alpha\, s_i^{(2)}, \qquad s_i^{(j)} = -\ln(1-R_i^{(j)}).$$
This early fusion is shown (ablation, §5.1) to strictly beat aggregating two
separate p-values (Fisher/Bonferroni-style late fusion) at matched diversity.
Dual-key routing also composes for free with **speculative decoding / MTP**:
draft-accepted tokens use $k^{(1)}$, resampled/corrected tokens use $k^{(2)}$,
with essentially zero throughput overhead (≤0.3% sampling latency, Table 4)
and unchanged draft-acceptance rates (Fig. 7).

### 2. Entropy-weighted detection

Weight each token's score by its local entropy $H_i$ (estimated from a single
forward pass of a smaller/quantized proxy model), since low-entropy positions
carry near-zero signal:
$$S_{\text{combined}} = \sum_i w_i^{\text{ent}} s_i, \qquad w_i^{\text{ent}} = 0.1 + 0.9\cdot\frac{H_i - H_{\min}}{H_{\max}-H_{\min}}.$$
Because $S_{\text{combined}}$ is now a weighted sum of *non-identical*
exponentials (a hypoexponential, numerically unstable in closed form for
large $n$), they calibrate it by **moment-matching to a Gamma**
$(k_{\text{new}}, \theta_{\text{new}})$ (Eqs. 5–6), giving a well-calibrated
p-value cheaply. Ablation (Fig. 9) shows a **concave** weighting ($\sqrt{H}$)
beats linear/superlinear alternatives by >25 orders of magnitude in p-value on
a radioactivity task — it upweights uncertain tokens without over-amplifying
noisy extreme-entropy ones.

### 3. Multi-region localization (find *which spans* are watermarked)

For documents where the watermark only covers part of the text (e.g., an
AI-written paragraph pasted into a human report), a single global score
suffers from **dilution** (background tokens drown the signal) and
**fragmentation** (scattered watermarked spans, to which a global test is
blind). TextSeal runs a **geometric cover search**: candidate windows at
dyadic lengths $L \in \{L_0, 2L_0, 4L_0, \dots\}$ slid at half-length offsets
(bounding candidates to $M \approx 4n/L_{\min}$, avoiding the $O(n^2)$
naive search), greedily extracts the most significant window, masks it, and
repeats on the residual text (up to $Y_{\max}$ zones, default 5, min zone
length $L_{\min}$ default 50). An **adaptive ensemble** then takes the best of
three strategies — global full-text test, single-best-window, multi-region —
each penalized appropriately (Bonferroni factor $\log_{10}\binom{M}{y} +
\log_{10} Y_{\max}$ for the multi-region case; flat $k=3$ correction overall,
Eq. 7), so an unedited document only pays a negligible $\log_{10}(3)$ tax
while a genuinely localized watermark is still found.

## Radioactivity: detecting distillation

Following prior "radioactive data" work, if a student model is fine-tuned on
a teacher's watermarked generations, the student's own token predictions
become detectably biased toward the watermark's PRF-preferred tokens — even
though the student never sees the key. Detection uses **teacher forcing**:
feed each training trace into the student, record its top-1 prediction at
every position, score each prediction against the watermark's PRF, and
aggregate into a p-value, with careful deduplication (within a trace: score
each context-window only once; across traces: dedupe repeated
(context, predicted-token) tuples) to keep the statistical test valid. In
their DeepSeek-R1-Distill-Qwen-14B → Qwen2.5-3B LoRA-distillation experiment,
**all** of Gumbel-Max, TextSeal, and SynthID transfer through distillation
with detection power far exceeding significance; under matched
trace/token-count controls, Gumbel-Max's deterministic per-token signal
dominates, while TextSeal is competitive and wins when data volume isn't
equalized (because its diversity lets more traces pass quality filtering).

## Key results

- **Detectability–diversity Pareto frontier** (Fig. 1a): TextSeal strictly
  dominates SynthID.
- **Downstream performance** (Table 1, 12 benchmarks incl. AIME, MATH, GSM8K,
  HumanEval, MMLU, GPQA): average accuracy **70.6 with vs. 70.6 without**
  watermarking at T=0.6 — no measurable capability loss (small 1–2pt dip on
  code benchmarks traced to formatting omissions, not reasoning failures).
- **Human imperceptibility** (Table 2, 6,000 A/B pairs, 5 languages): overall
  net win rate **+0.4%**, no language reaches significance vs. 50%; TOST
  equivalence testing confirms $|\Delta| < 5\%$ overall and for 4/5 languages.
- **Localization under dilution** (Fig. 3 left): a 400-token watermark stays
  detectable ($-\log_{10}p > 4$) even diluted 30× to 12,000 tokens (3.3%
  watermarked fraction), while global detection falls below significance
  past ~4,000 tokens.
- **Localization under fragmentation** (Fig. 3 right): detects up to $K=3$
  scattered 400-token fragments in an 8,000-token document; global detectors
  are flat/blind to fragmentation entirely.
- **Overhead**: ≤0.3% sampling latency (vs. 0.2–1.1% for SynthID, Table 4);
  detection with a 4-bit-quantized 0.8B entropy proxy recovers near-parity
  detectability at 35× less GPU memory than the full 27B proxy.
- **False-positive calibration** (Fig. 5): empirical FPR tracks the
  theoretical threshold down to $\tau \approx 10^{-4}$ for both classical and
  entropy-weighted detection.

## Why it matters

- Regulatory pressure (EU AI Act, the EU Commission's 2026 code of practice)
  is pushing toward mandatory machine-detectable marking of AI outputs —
  TextSeal is explicitly positioned as a production-viable answer (near-zero
  overhead, MTP/speculative-decoding compatible, no quality loss).
- **Localization** turns watermarking from a document-level yes/no into a
  practical **provenance** tool for mixed human/AI text (moderation,
  journalism, IP).
- **Radioactivity** repurposes the same watermark as a lightweight audit
  signal for **unauthorized distillation** — a model owner can check whether
  a suspect third-party model was trained on their API outputs.

## Reproduction map (this task's folders)

| Level | File | What it shows | Status |
|---|---|---|---|
| `brain_dead` | `greenlist_watermark.py` | single-key Gumbel-max embed + exact-Gamma detect | ✅ **real Gumbel-max base scheme.** Embeds via `x_t = argmax_v R_v^(1/p_v)` (implemented as the monotone-equivalent `argmax(log R / p)`), detects `S_T = -Σ ln(1-R_t)` recomputed from the same seeded PRF, and reports an **exact** integer-shape-Gamma tail p-value (Poisson-form finite sum, not a z-test). Watermarked p≈0 vs. unwatermarked near E[S_T]=T; FPR calibration tracks alpha. Green/red-list scheme fully removed (only referenced in the docstring explaining the swap + the retained filename) |
| `middle_ground` | `localized_watermark.py` | localization on the Gumbel-max base | ✅ **real geometric cover search.** Per-token `s_i=-ln(1-R_i)` (Gamma(T,1) under $H_0$), exact log-space incomplete-gamma p-value, geometric cover over **dyadic** window lengths {32,64,128,256,512} at half-length offsets with O(1) prefix-sum window scoring, greedy masking + residual repeat up to $Y_{\max}=5$ zones, and the adaptive 3-strategy ensemble `min(p_global·3, p_single·M·3, p_multi·C(M,y)·Y_max·3)` matching the Eq. 7 penalty. Multi-region strategy fires and wins under fragmentation |
| `carbon_copy` | `distillation_radioactivity.py` | dual-key Gumbel-max + entropy-weighted radioactivity | ✅ **faithful TextSeal carbon_copy tier.** (A) Gumbel-max pick + dual-key early fusion `s_i=(1-α)s_i^(1)+α s_i^(2)`, `s_i^(j)=-ln(1-R_i^(j))`; (B) entropy weighting `w_i=0.1+0.9·(H_i−Hmin)/(Hmax−Hmin)`, `θ_R=α²+(1−α)²`, moment-matched Gamma `(k_new, θ_new)` p-value; (C) teacher-forcing with within-trace (context scored once) and across-trace ((context, predicted-token)) dedup. Direct detection well-calibrated; radioactivity p rises monotonically with distillation strength |

**Implementation notes.** All three tiers are numpy-only and offline (synthetic
vocab + synthetic entropy model), no Qwen weights required. Minor disclosed
fidelity caveats only (e.g. Wilson–Hilferty tail approximation for very large
shape $k$, linear rather than the paper's best concave $\sqrt{H}$ weighting
ablation, mild zone over-extraction) — none change the reproduced mechanism.
