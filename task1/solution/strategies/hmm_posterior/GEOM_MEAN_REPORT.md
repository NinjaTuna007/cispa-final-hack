# Geometric mean / product-of-experts fusion — local experiment

Compare geometric-mean fusion vs arithmetic z-blend on the same tri members
(weights 2:1:1:0 on 4879, 4763, blend8, fable). **Not submitted.**

## Setup

| slot | TEST file | VAL proxy (HSMM pkl) | weight |
|---|---|---|---|
| 4879 | `0_4879.jsonl` | `joint` | 2 |
| 4763 | `0_4763.jsonl` | `cond` | 1 |
| b8 | `scores_test_hsmm_blend8.jsonl` | blend8 composite | 1 |
| fable | `0_4083.jsonl` | `condfam` | 0 |

Geometric mean: map each active member to probability via
`sigmoid(k*z)` (k grid) or min-max to `(ε, 1-ε)`, then
`exp(Σ w_i log p_i / Σ w_i)` (log-domain, numerically stable).
Arithmetic baseline: z-normalize each member, weighted sum (same weights).

blend8-only val sanity: **0.5106** (reference bar 0.5110).
Gate for test file: val ≥ 0.5140.

## Results (val TPR @ 0.1% FPR)

| method | val | Δ vs arith tri | Δ vs b8+0.003 |
|---|---|---|---|
| geom_minmax | 0.4855 | +0.0029 | -0.0285 |
| geom_sigmoid_k1 | 0.4839 | +0.0013 | -0.0301 |
| geom_sigmoid_k2 | 0.4836 | +0.0010 | -0.0304 |
| geom_sigmoid_k0.5 | 0.4831 | +0.0005 | -0.0309 |
| arith_z_tri | 0.4826 | +0.0000 | -0.0314 |
| geom_sigmoid_k4 | 0.4809 | -0.0017 | -0.0331 |

**Arithmetic tri val:** 0.4826
**Best geometric:** geom_minmax val **0.4855** (Δ vs arith +0.0029, Δ vs b8 -0.0251).

## Verdict

Geometric fusion (geom_minmax) **beats** arithmetic tri on val.

No test file written (val gate not cleared).

Runtime: 1.5s.
