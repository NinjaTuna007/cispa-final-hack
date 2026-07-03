# Task 1 solution — watermark localization

Handoff doc for anyone picking this up. **Live detail** is in [`RUNLOG.md`](RUNLOG.md); this file is the distilled “what we tried and what we learned.”

## Best result (keep this)

> **The authoritative running log is now [`submissions.md`](submissions.md).** Read it first.

| | Pooled-180 OOF | Public | Submission |
|---|---|---|---|
| **Team standing best** | — | **0.4711** | submitted OFF-BOX (recipe unknown — reconcile with the other agent/chat!) |
| **Best from this repo** | 0.4989 | **0.4622** (id 1061) | v22b — `scores_test_hsmm_blend6.jsonl` |
| best single model | 0.5008 | pending | condfam — `scores_test_hsmm_condfam.jsonl` |

**Architecture (the full stack, evolved v1→v24):** the model family is a
**count-augmented, exact-duration semi-Markov model (menu-HSMM)** over
per-token per-family log-likelihood-ratio emissions:

1. **5 states** {clean, gumbel, textseal, kgw, unigram}; emissions from exact
   PRF null CDFs (gumbel/textseal), Bernoulli green bits (kgw 2D p×g0 tables,
   unigram fixed list), all conditioned on the **7B-generator observed-token
   probability** (7 quantile bins) — `run_best.py` (v11 emissions).
2. **Exact span-length menu {24,31,47,63,95,159,320}** as the semi-Markov
   duration prior (94% of labeled spans hit the menu exactly) + empirical
   span-count prior (0..6/doc) — `ablate_hsmm_menu.py` (v21). This was the
   single biggest lever: public 0.3914 → 0.4195 for one model, and it killed
   the boundary-halo FP pool that all post-hoc trimming failed on.
3. **Argmax-consistency channels**: top-K margins (`run_argmax2.py`, cond
   mode) and the **full-vocab exact rank-0 bit** (`ablate_famchannel.py`,
   `common/fullargmax_cache/` from cluster) — wm 0.188 vs clean 0.046
   rank-0 rate in the lowest p-bin, the sharpest signal in the dead zone.
4. **z-blends of member variants** (`blend_hsmm.py`, `run_hsmm_member.py`,
   `run_hsmm_variant.py`; members cached in `/tmp/hsmm_cache/`).

**Val is architecture-biased** (window-family transferred 0.62, HSMM family
0.88–0.93): rank variants within a family on both-splits; rank architectures
on the public split.

Regenerate the current best members (caches all committed or regenerable):

```bash
cd task1/solution/strategies/hmm_posterior
python3 run_hsmm_member.py plain     # menu-HSMM on v11 emissions
python3 run_hsmm_member.py cond     # + top-K margin channel
python3 ablate_famchannel.py         # + full-vocab rank-0 channel (best)
python3 blend_hsmm.py                # blend sweep -> submission file
```

Submit (reads API key from `cluster/team_config.sh`, ~5 min cooldown):

```bash
cd task1/solution
python3 -m common.submit strategies/hmm_posterior/scores_test.jsonl "note"

---

## This branch (task1/auto-test) — local fusion pipeline (pre-merge notes)

| **This branch's best** | **0.3261** | **0.2785** | id **418** — `fuse/submission_fusion_v5.jsonl` |
| (superseded) entropy √H detector | 0.2722 (val) | 0.1694 | id 49 — `submission_entropy.jsonl` |

**Config (v5):** a learned multi-family fusion in [`fuse/`](fuse/). Per-token features
(`fuse/build_features.py`): multi-scale PRF gated z (TextSeal+Gumbel, √H-weighted with
0.5B **and** true-7B entropy), 7B-surprisal-weighted KGW z, entropy/surprisal, positional
— **plus the exact Neyman–Pearson LLR** `−log p + (1/p−1)·log u` (true-7B `p`, from
`../fable/llr_features.py`; the single biggest lever). Fused with a **bagged, regularized
LightGBM** and **box5** within-doc contiguity smoothing.

Per-token GPU features (entropy + 7B surprisal, all splits) come from **Modal H100**
(`fuse/../modal_features.py` → `common/feat_cache/`). Everything else is local numpy.

Reproduce the v5 submission end-to-end:

```bash
cd task1/solution
# (one-time) GPU features: modal run modal_features.py   # H100; writes common/feat_cache/
.venv-analysis/bin/python -c "import sys;sys.path.insert(0,'fuse');import build_features as b;o=b.build_split('train');b.build_split('validation',o);b.build_split('test',o)"
.venv-analysis/bin/python fuse/emp_build.py fuse/submission_fusion_v5.jsonl --box 5 --bags 5
.venv-analysis/bin/python -m common.submit fuse/submission_fusion_v5.jsonl "v5"   # ~5 min cooldown
```

**Note:** the team leaderboard best (0.3204) is from a *different teammate* (`task1/fable/`,
separate branch), an LLR+CNN approach. This branch's independent best is 0.2785. Fancier
post-processing (doc-aggregates, bilateral/median, histogram-emp-LLR, CNN-blend) all
overfit the 180-doc CV and *lost* public — see `submissions.md` "Ruled out".

---

## Layout

```
solution/
├── common/           # data, metric, harness, submit, entropy cache loader
├── strategies/
│   ├── textseal_gumbel/          # base PRF detector (no entropy)
│   ├── textseal_gumbel_entropy/  # ★ best detector: run_multiscale.py (shipped) + run.py (single-scale) + diagnostics (_tune*, _diag*)
│   ├── kgw/                      # CUDA-correct greenlist detector
│   ├── unigram/                  # weak (RNG mismatch)
│   ├── fusion_meta/              # supervised multi-family fusion (CV)
│   └── token_stack/              # token-level ML stack + KGW boost experiments
├── cluster/          # entropy + hyperparam sweep scripts for JURECA
├── submission*.jsonl # leaderboard uploads we actually sent (see table below)
├── .last_submit      # unix timestamp of last submit (cooldown helper)
└── RUNLOG.md         # chronological log + submission HTTP responses
```

Each strategy folder has `run.py` → `scores_validation.jsonl` + `scores_test.jsonl` (`scores` in [0,1], `raw` detector z).

---

## Submissions on record

| File | id | Public | Val (approx) | What it was |
|---|---|---|---|---|
| `submission.jsonl` | 8 | 0.1474 | 0.2336 | max-fusion(textseal_gumbel + kgw + unigram) |
| `submission_textseal_gumbel.jsonl` | 11 | 0.1474 | 0.2336 | textseal_gumbel alone (same as max → weak families useless) |
| `submission_entropy.jsonl` | 49 | 0.1694 | 0.2722 | entropy √H, 0.5B, H=22 |
| `submission_entropy7b.jsonl` | 70 | 0.1595 | 0.2856 | 7B entropy, H=24 — higher val, worse public |
| `strategies/token_stack/submission_kgw_boost.jsonl` | 176 | 0.1392 | 0.2793 | zc + KGW tail boost, logistic calib — grid-searched single point, **regressed on public** despite val/train lift |
| **`strategies/textseal_gumbel_entropy/scores_test_multiscale.jsonl`** | **253** | **0.1771** | **0.2805** | **★ BEST — mean(z) over H=[16,22,30]** — not max; see "What worked" #5 |
| `strategies/textseal_gumbel_entropy/scores_test_multiscale_kgw.jsonl` | 275 | 0.1681 | 0.2931 | + entropy-weighted KGW hinge boost — val/train both up, **regressed on public** (2nd KGW-hinge to fail this way, see RUNLOG) |
| `strategies/fusion_meta/submission_meta.jsonl` | — | — | 0.24 CV | histGB fusion — not submitted to board |
| `strategies/token_stack/submission_token_stack.jsonl` | — | — | — | LogReg token stack — not submitted |

---

## What worked

1. **Entropy weighting (√H)** — biggest single lift (val 0.2336 → 0.2722, public 0.1474 → 0.1694). Low-entropy tokens carry almost no watermark signal (TextSeal §3.4); down-weighting them is the main lever the base PRF detector skipped.

2. **TextSeal vs Gumbel implemented correctly** — TextSeal needs **dual-key early fusion** (`s = α·s⁽¹⁾ + (1−α)·s⁽²⁾`, θ_R = 0.5), not single-key Gumbel scoring. Already correct in `wm_detect.py` / `wm_detect_entropy.py`.

3. **KGW on CUDA** — `torch.randperm` on CPU gives a different permutation; ~1/3 of KGW tokens look clean. `kgw/kgw_detector.py` uses CUDA and passes bit-exact selfcheck vs official repo.

4. **Single-scale H=22 + edge gate** — after implementing TextSeal paper §6 (multi-scale dyadic cover, greedy extraction), all variants **regressed badly**. Our metric (pooled per-token TPR@0.1% FPR) is misaligned with the paper’s document-level FWER localization objective.

5. **Multi-scale — but MEAN, not MAX, across nearby scales.** §6's own max-over-scales failed (below), but that only rules out *that* combine rule, not multi-scale itself. Averaging z across `H=[16,22,30]` (correlated windows → the null tail barely inflates, unlike max of near-independent order statistics) lifted **both** val (0.2722→0.2805) and train (0.1939→0.2113). A 3000-resample doc-level bootstrap gave 95% CI `[-0.011, +0.025]` (not decisive alone — matches the team's own val-noise floor), but since the leaderboard only keeps each team's best score, submitting was risk-free and it landed **+0.0077 public, new best (0.1771)**.

---

## What did not work (and why)

| Experiment | Val | Public / note | Lesson |
|---|---|---|---|
| max/mean fusion with kgw/unigram | 0.23 / 0.11 | 0.1474 | Weak families add FPs at 0.1% FPR; entropy alone wins |
| 7B entropy proxy | **0.2856** | **0.1595** | **90-doc val is too small** — sub-0.02 val gains are noise; don’t trust val-only tuning |
| §6 multi-scale dyadic max | 0.09–0.13 | — | max-over-scales inflates null tail → raises FPR threshold |
| §6 greedy span extraction | 0.01 | — | Destroys per-token rank gradient the metric needs |
| HistGB token stack | insample 0.31 | — | Overfits 180 docs; CV ~0.22 |
| LogReg token stack | CV 0.235 | train→val 0.249 | Regresses vs zc alone on val |
| KGW tail boost (rank-norm test) | 0.279 | **0.139** | Val looked good; **rank-normalizing pooled test scores broke calibration** — use logistic calib like `run.py` |
| Unigram detector | 0.012 | — | Greenlist RNG doesn’t match official repo |
| Surprisal “human cut” gate | — | — | Negatives are clean-AI, not human text — gate useless |

**Miss diagnostic (why §6 can’t save us):** at the operating point, missed watermarked tokens are **low-entropy** and **near span boundaries**, not in long-run interiors where bigger windows would help. No window recovers signal the PRF never embedded.

---

## Key hyperparameters (entropy detector)

| Param | Best (public) | Swept alternatives |
|---|---|---|
| Entropy model | Qwen2.5-**0.5B** | 7B (worse public) |
| Weight | **√H** | linear, H², textseal linear norm, power 0.6–0.7 |
| Window half-width H | **22** | 14–34; per-channel decoupling no gain |
| Gate margin t0 | 0.5 | 0–1.5 |

Local sweep: `python3 cluster/sweep_entropy.py` (GPU-free if entropy `.npz` cached under `common/entropy_cache/`).

---

## Evaluation discipline

- **Metric:** TPR @ **0.1% FPR**, pooled over all tokens (rank-based — monotonic calibrations don’t change it).
- **Validate on train + val + grouped doc-CV** before submitting; require **both** splits to move, not val alone.
- **Cooldown:** assume **~5 min** between leaderboard submits (`common/submit.py` enforces 300s; Task 3 docs say 5 min / 2 min on error — Task 1 brief silent but server behaves similarly).
- **Val→public ratio ~0.62** for the entropy detector — expect a persistent generalization gap.

---

## Quick commands

```bash
# Evaluate a strategy on validation
cd task1/solution
python3 -c "
import sys; sys.path.insert(0,'.')
from common import harness, data
import json
# example: load precomputed scores from jsonl
"

# Fusion comparison
python3 fusion.py

# Meta-fusion grouped CV
python3 strategies/fusion_meta/fusion_meta.py --cv

# KGW boost grid (validation)
python3 strategies/token_stack/kgw_boost.py
```

Cluster entropy (7B): see `cluster/entropy_cluster.py`, `entropy_7b.sbatch` — outputs under `entropy_7b/` on scratch; copy to `common/entropy_cache/Qwen2.5-7B-Instruct/`.

---

## Current status / what's next (2026-07-03T00:30+02:00)

**Board: rank 1 on all three tasks, overall rank 1.** Task1 team best
**0.4711** (off-box, recipe unknown — RECONCILE), best from this repo
**0.4622** (v22b blend, id 1061). Deadline 10:00 CEST.

Day trajectory (public): 0.1694 → 0.1771 (window) → 0.2585 (HMM) → 0.3204
(p_obs bins + EM) → 0.3811 (7B conditioner) → 0.3914 (count prior + ens)
→ 0.4183 (argmax margins + blends) → **0.4195 single menu-HSMM** →
**0.4622 blend** — with condfam (val 0.5008) + blend8 auto-submitting now.

Live machinery (all auto-submitting, see RUNLOG tail):
- blend8 pipeline: condfam-weighted sweeps over the 9-member base.
- Cluster: full-vocab argmax caches DONE; samplingid cross-check queued.

**The three biggest remaining leads:**
1. **Reconcile the off-box 0.4711** (the human's other agent/chat) — their
   member is orthogonal; blending it with the HSMM family is instant upside.
2. Full-vocab rank channel is brand new — deeper variants (rank thresholds,
   margins-not-just-rank0, per-key count features) untested.
3. Gap-atom prior ({12,16} chat-template gaps) in the HSMM — unexploited.

## If you only read one other file

- **Mechanism / paper alignment:** `task1/paper/textseal_for_dummies.md` + `strategies/textseal_gumbel_entropy/REPORT.md`
- **KGW CUDA gotcha:** `strategies/kgw/REPORT.md`
- **Full timeline + HTTP responses:** `RUNLOG.md`
