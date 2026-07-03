# Task 1 — Speaking points (2 slides, ~90 s each)

## SLIDE 1 — "0.147 → 0.4899 in 21 hours"

**Opening line:**
> "Task 1 asks: for every one of 1.4 million tokens, how confident are you it
> was watermarked — scored at 0.1% false-positive rate. The whole game is the
> extreme tail: about 1,400 clean tokens of budget decide everything."

**The trajectory chart (left):**
- Grey era = window detectors: per-token statistics averaged over sliding
  windows. Got us to 0.177 and plateaued.
- The single biggest jump (+0.08) is the switch to a **generative sequence
  model** — the HMM. Every jump after that is another *structure prior*, not
  new signal: generator-probability conditioning (+0.06), the true 7B as
  conditioner (+0.06), the span-length menu, the count prior, argmax
  consistency, blends.
- Punchline: **we never trained a big model. We wrote the generator's physics
  down.** With 180 labeled documents, a 100-parameter model with the right
  structure beats any learned model — our own GBM/LSTM attempts capped at
  0.40 and proved it.

**Four channels (top right):**
- Four watermark schemes were mixed inside documents; keys were public.
- We reimplemented each detector **bit-exactly** against the official repos —
  so under clean text, each statistic's null distribution is known *by
  construction*, not estimated.
- Everything is conditioned on the true Qwen-7B generator's probability of
  each token (extracted on JURECA A100s): a token the model was going to say
  anyway carries **zero** watermark evidence. ~25% of watermarked tokens are
  like that — provably unrecallable, which sets the ceiling.

**The menu (bottom right) — the "aha" of the day:**
- 94% of all 792 labeled spans are EXACTLY 24, 31, 47, 63, 95, 159 or 320
  tokens long. The generator drew span lengths from a menu.
- That turns detection into a **matched filter**: don't slide windows —
  propose whole spans of exactly menu length.

## SLIDE 2 — "menu-HSMM + the blend endgame"

**Halo diagram (top left):**
- Windows smear evidence across span edges: 86% of our false positives were
  clean tokens right next to a real span. No post-processing could fix it —
  we tried five trimming schemes, all failed.
- The semi-Markov model scores whole blocks, so boundaries **snap**. The halo
  died structurally. Single model: 0.3914 → 0.4195.

**HSMM machine (bottom left):**
- Five states: clean + one per watermark family. Each token emits a
  likelihood ratio per family; tokens with no independent evidence emit
  "neutral" and **inherit belief from neighbors via forward–backward** — the
  principled version of windowing.
- Two dataset regularities baked in as priors: the 7-length duration menu,
  and the spans-per-document histogram (0–6, fixed by the generator).
- Output per token = posterior **log-odds** (probabilities saturate inside
  confident spans and destroy tail ranking).

**Blend simplex (right):**
- Different models make different mistakes. z-normalize and average: a clean
  token must fool BOTH models to survive in the top 0.1% — a "consensus
  tail". 28% of the winning blend's tail tokens were in *neither* component.
- Measured law: blending near-clones (ρ≥0.998) is worthless; the first
  **cross-family** blend (Ankit's v9 × our blend8, tail overlap 7%) gave
  +0.016 — the biggest ensembling gain of the night. Further ingredients
  give one-time, concave gains.
- Final submission = the two most decorrelated peaks the team owned, 1:1:
  Ankit's union (0.4893) × our vE-trio (0.4891) → **0.4899**, four minutes
  before close. Ankit's pre-registered theory predicted the ensemble ceiling
  at 0.492–0.496 — we landed inside it.

**Closing line:**
> "Three humans, a relay of coding agents, one A100 reservation — and the
> final file is literally the whole team z-averaged together. 0.147 to 0.49,
> rank 1."

## Numbers cheat-sheet (if asked)

| Q | A |
|---|---|
| Data | 90 train / 90 val / 1,320 test docs; Qwen2.5-7B tokens |
| Metric | TPR @ 0.1% FPR, pooled over ~1.39M test tokens |
| Families | TextSeal (dual-key PRF), Gumbel-max (PRF), KGW (context greenlist, CUDA), Unigram (fixed list) |
| Why not neural? | 180 labeled docs; GBM (56 feat, cross-fit) = 0.3985 public; theory + experiment both say structure priors substitute for labels |
| Biggest single lever | windows→HMM (+0.08); menu-HSMM biggest single-model step (+0.028) |
| Irreducible misses | ~25% of watermarked mass at p≈1 (both teams measured independently) |
| Final blend recipe | z(union-B) + z(6·vE+3·b8+1·m79) at 1:1; union-B = rank-mean 0.54 v9 + 0.36 blend8 + 0.10 fable |
| Compute | JURECA A100s for all 7B extractions (p_obs, greenlist masses, full-vocab argmax ranks ~8 min on 6 GPUs); everything else pure numpy on a laptop-class box |
| Submissions | 90+ accepted; every one logged with HTTP response in RUNLOG.md |

---

## ORGANIZER Q&A — "How did you handle the edges of watermarked regions?"

**Short answer:** edges were *the* problem of this task, and we solved them
three times, each generation more structural. Use visual
`04_halo_vs_matched_filter.png`.

**The 60-second narrative:**

1. **Why edges dominate.** The metric (TPR @ 0.1% FPR pooled) is decided by
   ~1,400 clean tokens. We measured where our false positives lived:
   **86% sat within 10 tokens of a true span boundary** — clean tokens
   contaminated by evidence bleeding out of an adjacent watermarked span.
   An oracle that deleted just those halo FPs was worth +0.06 — bigger than
   most of our levers. Edges were literally the prize.

2. **Generation 1 — the edge gate (window era).** Our first detector already
   fought this: every token's window z-score was gated by
   `min(z_left-half, z_right-half)` — a token only scores high if BOTH sides
   of its neighborhood look watermarked. Clean tokens just outside a span
   have a dead half-window, so the gate zeroes them. Necessary, but a
   heuristic — and it costs recall for tokens just INSIDE the edge.

3. **What did NOT work — post-hoc boundary repair.** We tried CUSUM
   change-point relocation, morphological erosion, Kadane max-subarray
   re-segmentation, per-segment boundary refinement. All failed — they trim
   real watermarked tokens ~2:1 against halo FPs, because post-processing
   only sees the same smoothed scores that created the halo. Conclusion we
   wrote in the log that night: *the halo needs better boundary structure,
   not better cleanup.*

4. **Generation 2 — probabilistic boundaries (HMM).** Boundaries become
   latent state transitions; forward–backward gives each token the
   posterior of being inside a span. Better — but with geometric durations
   the posterior still decays *slowly* past a real edge (for weak channels
   like KGW, ~0.06 nats/token means a ~50-token halo).

5. **Generation 3 — the matched filter (menu-HSMM), the actual solution.**
   The dataset discovery: 94% of spans have exactly one of 7 lengths.
   The semi-Markov model therefore proposes *whole blocks* — "a span of
   exactly 159 tokens starts HERE" — and a clean token one position past
   the true edge is simply OUTSIDE every high-likelihood block. The
   boundary is not estimated by decay; it **snaps** to the block edge that
   maximizes total span evidence. The halo pool died structurally: that
   single change moved one model 0.3914 → 0.4195, our largest single-model
   step, with zero post-processing.

6. **Edge fine-structure we also handled:** documents that *start*
   mid-span (29% of docs — spans at position 0 are first-class in the DP);
   spans truncated by document end (explicit terminal transitions); the
   within-span ranking at edges (an own-token evidence bonus so tokens just
   inside an edge are ranked by their own likelihood ratio, not only by
   neighborhood belief); and inter-span gap structure ({12,16}-token
   chat-template gaps — measured, modeled, found to add nothing, killed).

**One-liner if short on time:**
> "Everyone's false positives live at span edges — 86% of ours did. Windows
> smear; post-hoc trimming provably fails. We made boundaries *structural*:
> the generator draws span lengths from a 7-value menu, so our semi-Markov
> model scores whole menu-length blocks and the boundary snaps into place.
> The halo didn't get cleaned up — it stopped existing."
