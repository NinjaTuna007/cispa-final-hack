# Task 1 solution — watermark localization

Handoff doc for anyone picking this up. **Live detail** is in [`RUNLOG.md`](RUNLOG.md); this file is the distilled “what we tried and what we learned.”

## Best result (keep this)

| | Val TPR@0.1%FPR | Public score | Submission |
|---|---|---|---|
| **Shipped best** | 0.2624 | **0.2585** | id **352** — `strategies/hmm_posterior/scores_test.jsonl` |
| prior best (window family) | 0.2805 | 0.1771 | id 253 — multiscale mean |

**Config:** `strategies/hmm_posterior/run.py` — **5-state HMM** {clean, gumbel, textseal, kgw, unigram} with per-token log-likelihood-ratio emissions per channel (exact null CDFs for the PRF channels; Bernoulli green-bit LLRs for KGW/unigram; entropy-binned watermarked densities fit from family-assigned labeled spans), forward-backward, output = per-token **log-odds** of watermarked-vs-clean (not the posterior probability — that saturates and destroys the tail ranking).

**Read this before trusting val numbers:** the HMM's val (0.2624) is *below* the window model's (0.2805), but its public is *massively higher* (0.2585 vs 0.1771) — val→public ratio ≈0.99 vs ≈0.62. The 90-doc val split is architecture-biased (the window model's H was tuned on it). Use val only to compare variants *within* one architecture; use the public split for structural decisions.

Regenerate scores (needs GPU only for the cached KGW greenlists / entropy, both already cached):

```bash
cd task1/solution/strategies/hmm_posterior
python3 run.py
```

Submit (reads API key from `cluster/team_config.sh`, ~5 min cooldown):

```bash
cd task1/solution
python3 -m common.submit strategies/hmm_posterior/scores_test.jsonl "note"
```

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

## Current status / what's next (2026-07-02T18:10+02:00)

Public **0.2585** (id 352, `hmm_posterior`) — **rank 4** on task1, overall
rank 3. Leader (`!!1337`) at 0.336 = 1.30x us (was 1.9x this morning).

**How we got here (the audit that mattered):** per-family recall of the old
window detector was gumbel 0.574 / textseal 0.418 / **kgw 0.002 / unigram
0.000 / unknown 0.001** — ~45% of watermarked mass at zero recall. The
signals were there all along (KGW spans: green 0.403 vs 0.25; unigram spans:
0.821 vs 0.5 — the "RNG mismatch" verdict was wrong). Four attempts to add
KGW *through a window statistic* failed on public (hinge ×2, gated-max,
quantile-max); the **HMM posterior** (`strategies/hmm_posterior/`) is what
harvested it — and its val→public ratio is ≈0.99 vs the window model's 0.62.

**A teammate independently submitted 0.216 (~17:30, outside this repo) —
find out what they did and merge ideas; it beat our window-family best.**

**Next levers on the HMM (none tried yet):**
1. **Recover gumbel/textseal sharpness** — HMM val recall dropped vs window
   (0.474 vs 0.574 gumbel). Candidates: add own-token LLR bonus to the
   log-odds; edge-gate the posterior; duration-explicit HSMM transitions.
2. **Unigram channel is currently inert** (q1 fit found 0 train spans →
   LLR 0 everywhere). Hand-set q1≈0.75 from the measured 0.821 (token-id
   dedup) — small mass (~1-3%) but free.
3. **Emission upgrades:** one EM pass (include 'unknown' spans by soft
   assignment); finer entropy bins; per-token q1 for KGW computed from proxy
   logits (P(green|logits+δ) exactly) instead of entropy-binned empirical.
4. **Blend with window model** — rank-blend looked split-inconsistent
   locally, but local splits under-rank the HMM; a posterior-gated window z
   (window score only where HMM agrees) may beat both. Public is the arbiter.

---

## If you only read one other file

- **Mechanism / paper alignment:** `task1/paper/textseal_for_dummies.md` + `strategies/textseal_gumbel_entropy/REPORT.md`
- **KGW CUDA gotcha:** `strategies/kgw/REPORT.md`
- **Full timeline + HTTP responses:** `RUNLOG.md`
