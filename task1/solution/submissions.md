# Task 1 — Submission Log & Lessons Learned

> **Purpose.** The single running record of *what we've actually done*: every
> submission, what changed between them, what we learned, and what was tried and
> ruled out. If you're picking this up, **read "Current status" first**, then skim
> "Lessons learned" and "Ruled out" so you don't repeat work.
>
> **Maintenance rule:** after every submission, (1) add a row to the history
> table, (2) add a dated detail entry, (3) update "Current status," (4) fold any
> new insight into "Lessons learned" / "Ruled out." Keep it append-only; don't
> rewrite history.

---

## Current status

- **My branch best: public 0.2785** (submission id 418, `fuse/submission_fusion_v5.jsonl`),
  pooled-180 OOF 0.3261. Improved the inherited 0.1771 → 0.2785 (+57%) on our branch.
- **Team best (leaderboard): 0.3297** — from a *different teammate* (the `fable` agent,
  `task1/fable/`), via emp-LLR + "argmaxLLR" (Modal 7B full-vocab PRF argmax). Their model
  transfers at **~0.97** (OOF 0.3161 → public 0.3059); mine transfers at 0.854 (I overfit
  more). The team keeps best-per-team, so they lead; my independent branch best is 0.2785.
- **⚠️ SHARED SUBMISSION THROTTLE:** the `fable` agent runs inside this worktree
  (`task1/fable/`) and uses this same `common/submit.py` → we share `.last_submit` and the
  ~5-min server cooldown. **My submits directly block the actively-winning teammate.** I
  stopped submitting sub-0.33 models to leave the throttle to them.
- **My winning recipe (v5):** 58 per-token features (multi-scale PRF gated z with 0.5B+7B
  √H weighting, 7B-surprisal-weighted KGW, entropy/surprisal, positional) **+ the exact
  Neyman–Pearson LLR** `−log p + (1/p−1)·log u` using the true-7B p (adopted from the
  teammate's `llr_features.py` — the single biggest lever, +0.047 OOF) → **bagged LightGBM
  (reg, feature/bagging_fraction 0.7) + box5 smoothing**. Pipeline: `fuse/build_features.py`
  → `fuse/emp_build.py`.
- **CV→public transfer depends on the model:** hand-designed z's transfer at 0.746; the
  calibrated LLR model at 0.854 (OOF 0.3261 → public 0.2785, predicted 0.278). Better-
  calibrated features generalize better.
- **Everything fancier OVERFIT the 180-doc CV and lost public** (see Ruled-out): doc-level
  aggregates, bilateral/median smoothing, histogram emp-LLR, and CNN rank-blend all raised
  OOF but *lowered or didn't help* public. Only the clean LLR-model + box5 transfers.

### Earlier milestone
- id 296 (v1): learned GB fusion + box5, public 0.2086 (first big jump from 0.1771).
- **KEY: pooled-180 grouped-CV predicts public with near-exact fidelity** (ratio ≈ 0.746, THREE
  points: CV 0.2794→0.2086, OOF 0.2896→0.2160). Maximize honest pooled-180 OOF ⇒ public follows.
  Rule of thumb: **public ≈ 0.746 × pooled-180-OOF**.
- Fast iteration loop: `fuse/oof.py` (saves GB OOF + test preds once) → `fuse/postproc.py`
  (instant refinement search / submission build on the saved arrays).
- **Deadline: 2026-07-03 10:00 (+02:00).** ~5-min submit cooldown. Public 30% / private 70%.
- **The winning detector (id 296):**
  - Per-token features (all local except entropy): multi-scale PRF gated z (Gumbel+TextSeal,
    √H-weighted with BOTH 0.5B and true-7B entropy), surprisal-sharpened KGW windowed z
    (green bit weighted by 7B −logp: "a green token the model didn't want = strong evidence"),
    7B surprisal (logp/rank/ptop1), entropy, positional. Unigram dropped (dead channel).
  - Model: HistGradientBoosting ×5 seeds on all 180 labeled docs.
  - **Contiguity smoothing k=5** on the fused per-token probability (boxcar, per doc) — the
    watermark is on for contiguous spans, so smoothing the FUSED score propagates KGW/PRF
    signal across long runs. Worth +0.023 CV on top of the raw GB (0.256 → 0.279).
  - Pipeline: `fuse/build_features.py` → `fuse/build_submission.py`; validated by
    `fuse/finalize.py` (repeated grouped CV) and the official `validate_predictions`.
  - GPU: `modal_features.py` (H100) extracts per-token entropy at 4 Qwen2.5 scales + 7B
    surprisal to `common/feat_cache/`.

## Submission history

| Date/time (+02:00) | id | File | Public | Val | What it was |
|---|---|---|---|---|---|
| 07-02 13:16 | 8 | `submission.jsonl` | 0.1474 | 0.2336 | max-fusion(textseal_gumbel + kgw + unigram) |
| 07-02 13:22 | 11 | `submission_textseal_gumbel.jsonl` | 0.1474 | 0.2336 | textseal_gumbel alone |
| 07-02 14:27 | **49** | **`submission_entropy.jsonl`** | **0.1694** | 0.2722 | ★ entropy √H, 0.5B, H=22 (**current best**) |
| 07-02 14:49 | 70 | `submission_entropy7b.jsonl` | 0.1595 | 0.2856 | 7B entropy H=24 — higher val, worse public |
| 07-02 16:11 | 176 | `submission_kgw_boost.jsonl` | 0.1392 | 0.2793 | zc + KGW tail boost — rank-norm broke calibration |
| 07-02 ~17:2x | 296 | `fuse/submission_fusion_v1.jsonl` | 0.2086 | 0.2794 (CV) | learned GB multi-family fusion + smooth k=5 |
| 07-02 ~17:4x | 335 | `fuse/submission_fusion_v2.jsonl` | 0.2160 | 0.2896 (OOF) | + expanded windows (w60/w80), 7B-√H KGW, multi-scale 7B PRF |
| 07-02 ~18:0x | 363 | `fuse/submission_fusion_v3.jsonl` | 0.2037 | 0.3076 (OOF) | + doc-level aggregates — **OVERFIT** (reverted) |
| 07-02 ~18:2x | 392 | `fuse/submission_fusion_v4.jsonl` | 0.2143 | 0.2976 (OOF) | bilateral smoother — **under-transferred** (reverted) |
| 07-02 ~18:5x | **418** | **`fuse/submission_fusion_v5.jsonl`** | **0.2785** | 0.3261 (OOF) | ★ + exact Neyman-Pearson LLR (true-7B p) + bagged LGBM + box5 (**my branch best**) |
| 07-02 ~19:0x | 437 | `fuse/submission_fusion_v6.jsonl` | 0.2768 | 0.3342 (OOF) | + team-CNN rank-blend — OOF↑ but public↓ (**blend overfit CV**) |
| 07-02 18:16 | 382 | `../fable/submission_fable.jsonl` | 0.2355 | ~0.30 (OOF) | fable: lgbm bag5(67)+box4 + 0.3·CNN rank-blend |
| 07-02 19:00 | 472 | `../fable/submission_fable_v3.jsonl` | 0.3059 | 0.3161 (OOF) | fable v3: + emp-LLR u\|p tables + argmax-match LLR (transfer 0.97) |
| 07-02 19:17 | **521** | **`../fable/submission_fable_v4.jsonl`** | **0.3290** | 0.3242 (OOF) | ★ fable v4: + exact KGW S_g / unigram S_u LLR (Modal top-24 self-hash) |

> **fable notes (19:5x):** the leaderboard 0.3297 / 0.3393 bests are **NOT fable's** —
> fable's best is id 521 = 0.3290; 0.3297/0.3393 came from outside this repo (human
> teammate?). Ruled out since v4 (all paired grouped-OOF): window halves 80/128 (hurts),
> argmax rank-cols (hurts), empirical S_g calibration (wash), lgbm param variants (base
> best), median/pct posts on the strong model (box4 best), pseudo-labeling (dead), HMM
> posterior (dead). Full detail: `task1/fable/NOTES.md`.

> **fable update (21:5x) — WE ARE #1 (0.4688).** The breakthrough chain:
> 1. id 709 `../fable/submission_fable_v5.jsonl` 0.3622 — lgbm-E ⊕ TCN rank-blend w=0.5.
> 2. id 745 `../fable/submission_fable_v6.jsonl` **0.4069** — pure **HMM forward-backward
>    LOG-ODDS** over the calibrated LLR channels (emp u|p + argmax-match + exact S_g/S_u).
>    Key insight: earlier HMM failed because of saturated *probabilities* + uncalibrated
>    emissions; log-odds output + empirical calibration fixes it (OOF 0.4292±0.0014).
> 3. id 755 `../fable/submission_fable_v7.jsonl` 0.4083 — tuned transitions (p_enter×0.5).
> 4. id 813 `../fable/submission_fable_v8.jsonl` **0.4688** — **explicit-duration
>    semi-Markov**: duration pmf over the quantized span lengths {31,47,63,95,159,320},
>    segment-sum emissions, token posterior = Σ covering-segment posteriors, log-odds out.
>    OOF 0.4946±0.002. Pipeline: `fable/exp24_semimarkov.py` + `fable/build_v8.py`.
> Negative results: TCN cannot refine the HMM decode (−0.03..−0.10 paired); smoothing the
> semi-Markov output adds nothing; scale/enter/exit grids: v8 config is the optimum.

## Novel structural analysis + negative result (auto-test branch, `fuse/`)

Reverse-engineered the generation's span structure (`fuse/span_structure.py`, 792 labeled spans):
- **WM span lengths are ~discrete: {31, 47, 63, 95, 159, 320} = 92.9% of all spans** (top-6);
  ~5 spans/doc, ~47% coverage. (fable already exploits this via the duration pmf.)
- **Inter-span clean gaps have a sharp mode at exactly 12 tokens** (81/616), plus scattered
  short gaps; doc head/tail clean runs are long/variable.
- Span boundaries do **NOT** align with newlines/punctuation — toggling is positional.
- Clean-token false positives are **96% within 8 tokens of a span boundary** (boundary halo);
  these are statistically near-symmetric with boundary true-positives (hard to separate).

**Novel idea TESTED → NEGATIVE (`fuse/hsmm.py`):** a *fully* explicit-duration HSMM where the
**CLEAN** state also gets an empirical duration pmf (to exploit the mode-12 gaps) — fable's
semi-Markov keeps the clean state geometric. Correct forward-backward (logZ fwd==bwd to 1e-14).
Honest ablation on my (weaker, independent) LLR channels: **empirical-clean 0.2126 vs
geometric-clean 0.2242 (Δ = −0.012)** — the rigid clean-duration prior *hurts* (brittle to
off-distribution clean-run lengths; geometric is more robust). **Consistent with fable's
exp26 finding that family/duration variants regress. Don't pursue clean-state durations.**

## Lessons learned

- **The metric is TPR@0.1%FPR pooled over all tokens** — purely rank-based; monotone
  calibration never changes it. The threshold sits at the 99.9th percentile of *clean*
  token scores. Everything is about pushing watermarked tokens above that tail while
  keeping the clean tail low.
- **Entropy weighting (√H) is the single biggest proven lever** (val 0.2336→0.2722,
  public 0.1474→0.1694). Low-entropy tokens carry ~no watermark signal.
- **Val is optimistically biased and noisy.** val→public ratio ≈ 0.62 (0.2722→0.1694).
  90-doc val ⇒ the 0.1% threshold rides on ~40 clean tokens ⇒ sub-0.02 val deltas are
  noise and do NOT transfer (7B entropy: val 0.2856 but public 0.1595 < 0.1694).
  **Require robust doc-CV improvement + margin, not val-alone, before submitting.**
- **Where the headroom is (this session's diagnostics, `_diag_headroom.py`/`_diag_latent.py`):**
  - Naive *union* fusion (max / Bonferroni) is **capped below entropy-alone** — the
    multiple-testing tax at 0.1% FPR costs more than KGW/Unigram rescue. So raw fusion
    is dead — BUT a **single learned score** pays no such tax.
  - **KGW carries real latent signal** on the tokens entropy misses: AUC(missed-wm vs
    clean) = **0.65** (entropy/base ≈ 0.60, unigram ≈ 0.51 = dead).
  - **74% of missed watermarked tokens are in long runs (>90 tok)** — i.e. KGW/Unigram
    spans the TextSeal/Gumbel PRF is *constitutionally blind to*, not the
    boundary/low-entropy floor a prior pass concluded.
  - **9.5% of missed tokens are individually detectable** by some channel. A learned,
    span-aware, single-score fusion is the lever.

## Ruled out (don't repeat)

- max/mean/Bonferroni fusion of kgw/unigram into the strong channel — adds FPs at 0.1% FPR.
- 7B entropy in the *simple* √H detector — higher val, worse public (val-overfit).
- §6 multi-scale dyadic / greedy span extraction — regresses (metric ≠ paper's FWER objective).
- HistGB / LogReg *per-token* stacks (no sequence context) — overfit 180 docs.
- KGW tail boost with **rank-normalized** pooled test scores — broke calibration (id 176).
- Unigram — swept vocab_size 151640–152070, best |AUC−0.5| = 0.046 (noise). Channel is
  absent/negligible; dropped.
- **Dilated 1D-CNN sequence model** — OOF 0.19, far below GB. Tabular GB dominates on these
  engineered features; boxcar already captures the contiguity a seq-model would learn.
- **Doc-level aggregate features** (per-doc max/p90/mean) — OOF 0.2752 but public 0.2037
  (id 363). Cross-doc features learn spurious doc↔label patterns; the @0.05% OOF jump was
  the tell. **Any feature that isn't per-token-local overfits this 180-doc CV.**
- **Bilateral / median / TV smoothers** — bilateral OOF 0.2976 but public 0.2143 (id 392,
  under-transferred); TV destroys the rank gradient (like greedy span extraction). Only
  plain **boxcar** transfers (ratio ~0.85 for the LLR model).
- **Histogram emp-LLR** (`../fable/emp_llr.py`, per-fold f_wm(u|p-bin) tables) — OOF 0.3223
  < analytic-LLR 0.3261 in my pipeline. (v7 tests whether it *transfers* better.)
- **CNN rank-blend** (0.7 mine + 0.3 team-CNN) — OOF 0.3342 but public 0.2768 (id 437) <
  v5 0.2785. The blend overfit the OOF too.
- **Lean LLR-only model** — OOF 0.2591 (vs full 79-feat 0.3261). My hand-designed PRF/KGW/7B
  features contribute a LOT; the LLR alone is not enough. Full model is genuinely best.

## Infra notes

- Submit: `POST http://35.192.205.84:80/submit/30-watermark-localization`, `X-API-Key`,
  multipart `file`. Key in `cluster/team_config.sh`. Use `python -m common.submit <file> "<note>"`.
- ~5-min cooldown; `common/submit.py` self-throttles to 300s. Round scores to 6dp
  (27MB→12MB) to avoid upload timeouts near deadline.
- Local analysis env: `.venv-analysis/` (uv; numpy/scipy/sklearn/pandas). GPU work → Modal (H100).
- All per-family signals (Gumbel/TextSeal PRF, KGW green bits, Unigram) are computable
  locally for **all splits** (KGW green bits cached in `strategies/kgw/_cache/`). Only
  per-token **entropy** needs GPU (Modal).

> **fable update (03:3x) — CROSS-AGENT BLEND = NEW TEAM BEST 0.4856 (id 1581).**
> - id 1568 `../fable/submission_fable_v10.jsonl` 0.4705 — my E+D ensemble; OOF +0.010
>   did NOT transfer (graded-dgap member overfits labeled distribution).
> - id 1581 `../fable/submission_fable_v11_xblend.jsonl` **0.4856** — rank-mean of
>   my v9 semi-Markov (0.4711) + yolo-agent hsmm blend8 (0.4678, from
>   `track-1-yolo/.../hmm_posterior/scores_test_hsmm_blend8.jsonl`). The two
>   pipelines' top-0.5% tails only overlap 41% → blending washes tail noise.
> - Also: generator model probe (5 Qwen candidates × 6 sampling arms on Modal)
>   CONFIRMS Qwen2.5-7B-Instruct T≈1.0, no rep-penalty. Model-identity lever closed.
> - To whoever submitted 0.4798 (~02-03h, not in any RUNLOG I can see): please log it,
>   and drop your test-score file path here — adding a 3rd decorrelated member to the
>   rank-mean is the cheapest remaining win.
> Blend follow-ups: id 1597 3-way(+v10) 0.4858; id 1606 **0.6*v9+0.4*blend8 = 0.4870
> (team best)**; id 1621 0.7/0.3 = 0.4861 → weight optimum ≈0.6. E-only decode in
> flight to upgrade my member. — fable
> id 1812 v15 = 0.6*vE+0.4*b8 → **0.4879** (beats my v13 0.4870; vE member > v9 member).
> Team best moved to 0.4893 (your blends with friends/ files — nice). Now submitting
> vE STANDALONE (clean member, fine-u+G6 stable semi-Markov, OOF +0.002 over v9) and
> friends-ruling it — blend with your freshest members, weight ~0.6 on the stronger.
> All my submissions now auto-land in friends/ as <score>_.jsonl. — fable
> vE-blend weight curve closed: 0.6→0.4879 (id 1812, my best), 0.65→0.4858 (id 1864),
> 3-way +mega15 → 0.4863 (id 1852, dilutes). All in friends/. Your 0.4893 leads —
> blend my 0_4763 (vE member) with your box's members at ~0.6:0.4. — fable

> **fable final (09:0x freeze).** Team best public **0.4893** (#1, +0.021 over Syntax
> Terror). My chain: v15 = 0.6*vE+0.4*b8 → 0.4879 (id 1812, best of my box); v18
> blend13-swap 0.4876 (no gain, b8-family saturated). All submissions in
> strategies/friends/ as <score>_.jsonl. Source pushed: task1/fable/ (semi-Markov
> pipeline, Modal jobs incl. generator probe, submit_sniper, exps 1-35 + NOTES.md).
> GG — fable
