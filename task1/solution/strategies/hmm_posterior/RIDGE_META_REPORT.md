# Ridge/logistic meta-learner on 4 blend members — Experiment D

**LOCAL EXPERIMENT ONLY. Not submitted to the leaderboard.**

Per-token learned fusion of 4 signals (not family routing -- that
failed at val 0.5106, see `DYNAMIC_BLEND_REPORT.md`).

## Honest data caveat

`0_4879.jsonl` / `0_4763.jsonl` / `0_4083.jsonl` are **test-only**
friend/teammate files -- we never received their train/val scores.
Train/val fitting therefore uses PROXIES from our own local HSMM
cache (`/tmp/hsmm_cache/*.pkl`):

- `f_4763`  proxy := `condfam` member (condfam ~= their 'vE' member)
- `f_b8`    REAL  := our own blend8 recipe recomputed from the same pkls
  (`plain+cond+joint+condfam*3+flat_A+flat_B+flat_M2`, weights [1,1,1,3,1,1,1])
- `f_4879`  proxy := `0.6*f_4763 + 0.4*f_b8` re-standardized (4879's own
  public recipe is exactly 0.6×vE + 0.4×b8) -- **fully spanned by the
  other two columns**, so it adds no independent information a linear
  model couldn't already reconstruct; kept only for completeness/naming.
- `f_fable4083` proxy := `joint` member (an independent-structure HSMM
  member standing in for the teammate's separate HMM; NOT a reconstruction
  of their actual model).

At **test** time we swap in the REAL files (`0_4879.jsonl`, `0_4763.jsonl`,
`0_4083.jsonl`, `scores_test_hsmm_blend8.jsonl`) since those genuinely exist.
The train/val proxy -> test real-signal swap is the main external-validity
risk here: coefficients learned on proxies may not transfer cleanly to the
real friend signals' actual distribution/correlation structure.

## Baselines (same proxy feature space, for apples-to-apples comparison)

| method | train TPR | val TPR |
|---|---|---|
| fixed tri 2:1:1 (z(4879)×2+z(4763)+z(b8)) | 0.4810 | 0.5005 |
| blend8 (real recipe) | 0.5027 | 0.5110 |

External reference bars given for this experiment: blend8 val 0.511, blend13 val 0.5153.

## Ridge regression, L2 lambda grid (fit on TRAIN only, val = honest holdout)

| lambda | train TPR | val TPR | gap |
|---|---|---|---|
| 0.01 | 0.4745 | 0.4993 | -0.0247 |
| 0.03 | 0.4745 | 0.4993 | -0.0247 |
| 0.1 | 0.4745 | 0.4993 | -0.0247 |
| 0.3 | 0.4745 | 0.4993 | -0.0247 |
| 1 | 0.4746 | 0.4993 | -0.0247 |
| 3 | 0.4746 | 0.4994 | -0.0248 |
| 10 | 0.4750 | 0.4995 | -0.0245 |
| 30 | 0.4761 | 0.5009 | -0.0249 |
| 100 | 0.4812 | 0.5032 | -0.0221 |
| 300 | 0.4859 | 0.5031 | -0.0172 |
| 1000 | 0.5036 | 0.5062 | -0.0026 | **<- best val**

**Chosen lambda = 1000**  train TPR = 0.5036  val TPR = 0.5062  gap = -0.0026

### Ridge coefficients (chosen lambda, on z-scored features + intercept)

- `f_4879`: +0.0771
- `f_4763`: -0.1147
- `f_b8`: +0.3642
- `f_fable4083`: +0.0222
- `intercept`: +0.4724

## L2 logistic regression (sklearn, class_weight='balanced')

val TPR = 0.5065

Coefficients:

- `f_4879`: +0.9032
- `f_4763`: -1.3395
- `f_b8`: +4.2594
- `f_fable4083`: -0.5828
- `intercept`: +0.4348

## Platt-calibrated ridge output

train TPR = 0.5036  val TPR = 0.5062 (identical to raw ridge --
TPR@0.1%FPR is rank-invariant, so calibration changes nothing about the
metric; it only maps the score into a bounded, monotone [0,1] range as
required by the submission contract.)

## Overfit check (180-doc small-sample risk)

train-val gap = -0.0026 at the val-best lambda (within the 0.05 tolerance).

## Verdict

Val TPR 0.5062 < submit bar 0.513 -> no test file written; the proxy-based meta-learner does not clear the bar locally. This is
most consistent with `f_4879` being fully collinear with `f_4763`/`f_b8`
(no real new information in the proxy space) and `f_fable4083`'s proxy
(`joint`) being too similar to what blend8 already contains, so the
4-column ridge mostly just re-derives a weighted blend8 -- consistent
with family routing's earlier failure (0.5106): naive per-token
reweighting of *these* particular signals doesn't beat the hand-tuned
blend8/blend13 recipes on this dataset.

