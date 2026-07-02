# Task 1 — `pr0gamer` tier: original research extensions of TextSeal

This folder is **NOT a reproduction**. It contains original research work that
*extends* the ideas in `../paper/summary.md` and `../paper/textseal_for_dummies.md`
beyond what the TextSeal paper does. It builds directly on the faithful
reproduction in `../carbon_copy/distillation_radioactivity.py` (dual-key
routing, entropy-weighted moment-matched Gamma detection) and generalizes it.

## Core idea being extended: N-ary routing and the `theta_R` invariant

TextSeal restores output diversity via **dual-key routing**: two keys, pick key
2 with probability `alpha`, else key 1, then run ordinary single-key Gumbel-max.
Detection uses **early fusion** and the paper shows the null-hypothesis
per-token score variance shrinks to `theta_R = alpha^2 + (1-alpha)^2`, which is
exactly where the statistical power comes from.

We generalize this to **N-ary categorical routing** over keys `k_1..k_N` with
mixing weights `pi_1..pi_N` (`sum pi_j = 1`). Generation draws a key index
`j ~ Categorical(pi)` each step and runs single-key Gumbel-max with `k_j`.
Detection fuses all `N` per-key scores: `s_i = sum_j pi_j * s_i^(j)` with
`s_i^(j) = -ln(1 - R_i^(j))`.

The same race-of-exponentials proof (Prop. 6/7, now N-ary) gives:

```
theta_R := sum_j pi_j^2          (Simpson / Herfindahl index; 1/theta_R = effective # of keys)
E[S_T | H1] >= T + theta_R*(pi^2/6 - 1)*H_T
Var(S_T | H0) = theta_R * T
=> Z = sqrt(theta_R) * Z_base
```

**Exact invariance:** detection power depends on the routing distribution
*only* through `theta_R = sum pi_j^2` — not on `N`, not on the shape of `pi`.
Two totally different `(N, pi)` with matched `theta_R` are statistically
indistinguishable to the detector.

A "continuous prior" is impossible in the strict sense (the PRF hashes
integers, so keys are discrete); it is only ever an honest *fine discretization*
over many keys, and this code says so rather than claiming true continuity.

## The novel synthesis in `entropy_adaptive_routing.py`

The paper only makes entropy-adaptive **skip** decisions (Appendix C.4/C.5: go
fully unwatermarked at high-confidence tokens). It never makes entropy-adaptive
**choices between multiple always-watermarked keys**.

This module makes the routing distribution's `theta_R` **itself a function of
local per-token entropy** rather than a fixed global constant:

- LOW-entropy tokens (confident; little to gain from diversity; per Prop. 3 they
  carry little watermark signal) get `theta_R_i` near `theta_max` — close to
  single-key, near-deterministic, preserves the argmax.
- HIGH-entropy tokens (uncertain; many plausible continuations; per Prop. 3 they
  carry the real signal) get `theta_R_i` near `theta_min` — mass spread across
  many keys, maximizing realized diversity exactly where it's "free."

`theta_R_i` is realized per step via a **"1 dominant + K minor keys"** routing
family, solved numerically so its sum-of-squares equals `theta_R_i`.

Detection generalizes the moment-matching to a **per-token** `theta_R_i`:
`Var(S_combined) = sum_i w_i^2 * theta_R_i` and
`mean = sum_i w_i * [theta_R_i*(H_{1/p_i} - 1) + 1]`, moment-matched to a Gamma
exactly as before. The detector needs the same `theta_R_i` sequence — a shared,
deterministic function of the (public) entropy estimate, exactly analogous to
how existing entropy-weighted detection already needs a proxy entropy estimate.
No extra secret information.

## The honest open question this tier probes

The `theta_R` theorem proves detection power depends only on `theta_R`. It says
**nothing** about actual output-level diversity (how often two independent
regenerations of the same prompt differ). It is *plausible but untested* that at
matched `theta_R` (matched detection power), spreading the minority mass across
many minor keys instead of one changes realized diversity. This tier measures it
empirically and reports the result honestly — including a null result if that's
what the data shows. No diversity "win" is claimed unless it is actually
measured.

## Files

| File | What it is |
|---|---|
| `rich_key_routing.py` | N-ary categorical routing + early-fusion detection + generalized moment-matched Gamma. **Part 4** empirically verifies the exact `theta_R` invariance across matched-`theta_R` configs (`N`=2 vs 5 vs 17). **Part 5** runs the honest diversity experiment (self-agreement rate) across `Bernoulli(alpha)` vs "1 dominant + K minor keys" (K=4/16/256) at matched `theta_R` (0.82 and 0.58), plus a uniform-N family at `theta_R`=0.5. Reports detection + diversity numbers side by side without editorializing. |
| `entropy_adaptive_routing.py` | Entropy-adaptive per-token `theta_R_i` routing + per-token moment-matched detection; compares fixed vs. adaptive at matched average detection budget on both detection power and a self-agreement diversity proxy. |

## Run

```
python3 entropy_adaptive_routing.py
```

Deps: `numpy` only (`scipy.special.gammaincc` used if present for the
non-integer-shape Gamma tail; a pure-numpy Wilson–Hilferty fallback is used when
scipy is absent). Fixed seeding throughout for reproducibility.
