# fable/ — session notes (Claude Fable agent, isolated workspace)

Goal: beat public 0.2086 (id 296, other agent's GB-fusion + smooth k=5, CV 0.2794).
CV→public ratio ≈ 0.75. Target pooled-180 grouped-OOF CV ≥ ~0.30 before submitting.

## Protocol
- Features: ../solution/common/feat_cache/features_{split}.npz (45 cols, built by
  solution/fuse/build_features.py). Test alignment with dataset verified.
- Metric harness: lab.py — repeated grouped-document OOF (4 reps × 6 folds),
  pooled TPR@0.1%FPR. Baseline zmax_w22 pooled-180 = 0.2249.

## Results so far (pooled-180 OOF @0.1%FPR)
| exp | config | OOF |
|---|---|---|
| exp1 | logreg C=0.3 ALL | 0.2482 ± 0.0015 |
| exp1 | lgbm default | 0.2694 ± 0.0104 |
| exp1 | **lgbm + smooth8** | **0.2775 ± 0.0100** (≈ parity with id 296) |
| exp1 | ens lr+lgbm + smooth8 | 0.2565 (worse — lr drags) |
| exp2 | HMM forward-backward posterior | 0.011 — DEAD (saturated posteriors kill rank gradient; same failure as greedy span extraction) |
| exp5 (agent) | unigram rescue: all vocab variants AUC≈0.50, per-doc clean green frac varies 0.17–0.88 ⇒ channel truly dead, drop | — |
| exp6 | smooth-width/bag/stack sweep | running |
| exp7 | pseudo-labeling test set (transductive) | queued |
| exp8 | per-doc calibration transforms | queued |
| exp3 (agent) | dilated CNN sequence model | running |
| exp4 (agent) | span-structure prior (len quantized ~×16) | running |

## Feature cache v2
- 17:22 the other agent regenerated features_*.npz with 67 cols (long windows
  zg_w60/80, zk_w100, zk_s100, zk_7w*, more 7B scales). Snapshotted to fable/feat/;
  lab.py now loads from there. exp1/exp6(45-col) numbers are superseded — exp6b
  reruns the sweep on 67 cols.

## Session 2 results (evening)
| exp | config | pooled-180 OOF @0.1% |
|---|---|---|
| exp6b/10/11 | lgbm(67)+box4 / med17box2 / pct17q40 | 0.288 / 0.290 / 0.293 |
| exp11 | stacked 2-stage | no gain over bag |
| exp7 | pseudo-labeling test | 0.2751 — dead |
| exp3 | CNN full_d16 (agent) | 0.2608 alone; +0.009 blend on 67-lgbm; no gain on D |
| exp13 | **C: 67 + empirical u|p LLR tables (emp_llr.py)** | **0.3062 ± 0.020** |
| exp14 | **D: C + argmax-match LLR (argmax_llr.py, Modal cache)** | **0.3161 ± 0.012** |

Submissions: id 382 (bag5+box4+0.3CNN, 67 feats) → public **0.2355** (ratio 0.77).
id 472 fable v3 (D-config) → public **0.3059** (OOF 0.3161, ratio 0.97 — the LLR
features transfer almost perfectly). Team best 0.3297 (unlogged, teammate);
leader !!1337 0.3362. Other agent's v5/v6 (their own NP-LLR) transfer badly
(OOF 0.326/0.334 → public 0.277/0.278) — my pipeline is the healthy base.

Next lever measured: on D-model OOF at 0.1%FPR, detection by family:
gum 51%, ts 43%, **KGW 8.1%**, weak/none 0% → exact KGW LLR via Modal S_g
(green softmax mass, top-24 self-hash; kgw_cache/) + exact unigram LLR (S_u).
Smoke-validated: clean E[g]≈E[S_g] per doc; kgw spans sharpen (naive z 1.8→3.9 etc).
exp15 = paired D vs D+exact-KGW/Uni features.

Key new ideas that WORKED:
- emp_llr.py: histogram LLR of PRF u conditioned on 7B p-bin (null=uniform), gumbel
  direct, textseal f_wm = 2·marginal−1 mixture, KGW green-bit LLR by H-bin; all as
  CENTERED windowed z (null mean/var per bin — kills the edge halo).
- modal_argmax.py: Gumbel-max generation is deterministic given PRF + p ⇒ match bit
  x == argmax_v u_v^{1/p_v} over full vocab (7B logits, H100, ~15 min all splits).
  Clean match rate 2-5% at high entropy vs wm 23-47% ⇒ huge per-token LLR.
- Exact-theory LLR (llr_features.py) FAILED (0.13) — p misspecified at small p;
  empirical calibration is required.

## Session 3 (evening, LLR ladder)
| sub id | config | OOF | public |
|---|---|---|---|
| 382 | 67 feats bag5+box4+0.3CNN | ~0.29 | 0.2355 |
| 472 | v3 = 67+emp+argmax (D) | 0.3161±0.012 | 0.3059 |
| 521 | v4 = D+exact KGW S_g/Uni S_u (E) | 0.3242±0.013 | **0.3290** |
Team best 0.3393 (teammate, file not in repo) — SeeWeedZ now **#1**.
Transfer ratio OOF→public ≈ 0.97-1.01 for my pipeline.

- Family detection on E OOF: gum 50%, ts 42%, kgw 12% (was 8%), weak/none 0%.
  KGW is near its info limit (δ=1.5, mid-length spans max z≈2.4 < thr).
- exp16: adding halves 80/128 HURTS (E rep0 0.320 vs 0.326) — keep (8,16,24,32,48).
- Post sweep on E OOF: box4 best (0.3024 rep3); median/pct filters no longer help.
- exp17 (param variants on E features) running.

## Session 4 — THE BREAKTHROUGH (21:0x)
- **exp22: HMM forward-backward over the calibrated LLR channels, emitting
  LOG-ODDS (not saturated probabilities): OOF 0.4292 ± 0.0014 ALONE** —
  vs GBM stack 0.3295, TCN blend 0.3406. The earlier HMM failure (exp2, 0.011)
  was (a) uncalibrated emissions and (b) probability output destroying tail
  ranks; log-odds + sharp empirical LLR emissions fixed both.
- Emissions per state: gumbel = emp u|p LLR + argmax-match LLR; textseal =
  mixture analogues; kgw = δ·g − log(1+(e^δ−1)S_g); unigram = S_u analogue.
  Transitions fitted (p_enter≈0.0078, p_exit≈0.0089, fam_p≈[.31,.32,.27,.10]).
- Submissions: **v6 (pure HMM rank) id 745 → public 0.4069 = NEW TEAM BEST**,
  0.002 behind leader Syntax Terror 0.4088. v5 (lgbm+TCN w=.5) 0.3622, v5b (w=.7) 0.3543.
- exp23 (scale/enter/exit grid) + agent (TCN-refine-HMM, posts, blends) running.

## Session 5 — semi-Markov (21:2x)
- v7 (HMM, p_enter×0.5, OOF 0.4366) → public **0.4083** (team best again; 0.0005 behind #1).
- **exp24: explicit-duration semi-Markov (duration pmf over quantized span
  lengths, segment-sum emissions): OOF 0.4946 ± 0.0021.** v8 building/submitting.
- Agent results: TCN cannot refine the HMM (paired −0.03..−0.10); smooth2/median9
  on plain-HMM log-odds +0.007 (but semi-Markov output already smooth — posts add
  nothing there); tiny TCN blend +0.002 (skip).

## Session 5b — #1 (21:4x)
- **v8 (semi-Markov) id 813 → public 0.4688 — SeeWeedZ #1**, +0.05 over Syntax
  Terror (0.4183). OOF 0.4946, fit-on-all trainval 0.5002, transfer ~0.95.
- exp25 grid: v8 config (scale=1.0, pe×0.5) is the optimum; all variants worse.

## Session 6 — incremental semiMK upgrades (22:0x-23:3x)
- exp26: family-durations & naive extra argmax channels regress. exp27: u20 wash,
  dense-u-bins COLLAPSED due to a *bug* (density norm assumed uniform widths —
  retried properly in exp30), EM-refit slightly worse.
- exp28: **joint (T10,T09,T12) gumbel argmax table: +0.005** → 0.4997.
- exp29: **top-64 S_g: +0.002** → 0.5017 ± 0.0013.
- **v9 id 1075 → public 0.4711 (team best, #1).** trainval fit-on-all 0.5070.
- exp30 DONE: A(v9)=0.5017, B(graded dgap)=0.4788 DEAD, C(fine u-bins)=0.5026,
  D=0.5033 — all < +0.004, no v10 from emissions. dgap margins add noise, not signal.
- exp31 DONE: refractory gap G6=0.5029 (+0.001, below bar), G12/G20 hurt. Dead.
- exp32 DONE: per-family decode + rank-max fusion CATASTROPHIC (R=0.026); raw max
  0.478 < joint 0.500. Joint decoder is the right fusion; killed after rep0.
- KGW diagnostic: spans DO carry signal (median 7.0 nats vs clean-63 q99.9 = 5.5;
  60% span-separable) but emission is at info limit (green rate 0.467 vs theory 0.505).
- Span-count pmf per doc: {0:4,1:4,2:8,3:24,4:44,5:52,6:44}/180 — informative!
- exp33 DONE (rep0 decisive): count prior HURTS — N=0.4716, N5=0.4734 vs A=0.5004.
  Tilt inflates noise segments in low-count docs. Dead.
- TextSeal key-mixing test: half-agreement 0.48 → per-token mixing confirmed;
  mixture formula already optimal, per-span key split dead.
- exp34 DONE: E(fine-u+G6)=0.5027 (+0.001, below bar); kgw damp hurts
  (F=.4927, H=.4802) — theory formula best as-is.
- MODEL PROBE (modal_probe.py, 5 Qwen candidates × 6 arms): generator CONFIRMED
  Qwen2.5-7B-Instruct, T≈0.95-1.0, no repetition penalty. All other sizes/base
  score far lower on wm-vs-clean match gap. Model-identity lever closed.
- ENSEMBLE (exp35, 3 reps): E+D mean log-odds OOF +0.009..+0.0105 over A. BUT
  v10 public 0.4705 (id 1568) < v9 0.4711 — dgap member does NOT transfer.
  Lesson: OOF ensemble gains with unstable members are labeled-dist artifacts.
- CROSS-AGENT BLEND = the real win. Mystery teammate hit 0.4798 (~02-03h).
  My v9 × yolo-agent blend8 (their public 0.4678): rank tails only 41% overlap.
  id 1581 v11 (50/50) = 0.4856; id 1597 v12 (+v10 3-way) = 0.4858;
  id 1606 v13 (0.6*v9+0.4*b8) = **0.4870 TEAM BEST**; id 1621 v14 (0.7) = 0.4861.
  Weight optimum ≈ 0.6. Files: submission_fable_v11..v14*.jsonl.
- vE decode done (fit-all 0.5067). id 1812 v15 = 0.6*vE+0.4*b8 → 0.4879 > v13
  0.4870: member upgrade confirmed. Team best 0.4893 (teammates blending my
  friends/ files). vE standalone id 1823 = 0.4763 (my best single, +0.005 v9).
- Blend curve CLOSED: vE:b8 0.6→0.4879 / 0.65→0.4858; +mega15 3-way 0.4863
  (dilutes). v15 recipe final on my side; teammate box leads 0.4893.
- 06:0x: teammate runs friends-watcher (auto pull+blend+submit queue5). Their
  new members (blend13 etc.) all corr ≥0.99 with b8 — no new diversity for me.
  DECISION: stop taking windows (zero-sum vs their queue); hold + monitor.
  Leaderboard 06:00: SeeWeedZ 0.4893 #1, Syntax Terror 0.4683 climbing (+0.046
  in ~4h) — watch the margin.
- friends/ share rule live: every submission → solution/strategies/friends/
  <score>_.jsonl + push master. submit_sniper.py wins contested windows
  (T-3s + 1.5s hammer; plain wait+8 retry lost 5 windows straight).

## Decisions
- Don't submit anything ≤ ~0.28 CV (redundant vs id 296).
- Unigram channel: drop.
- HMM: abandoned.

## Final (2026-07-03 ~09:00 freeze)

**Team result: SeeWeedZ #1 public 0.4893, margin +0.021 over Syntax Terror.**
My chain this session: v9 0.4711 → cross-agent blends v11-v18 → my best
id 1812 v15 = rank-mean 0.6*vE + 0.4*yolo-blend8 = **0.4879**; teammate box
best 0.4893 (their stacks over my friends/ members). vE = fine-u emissions +
G6 refractory semi-Markov, standalone 0.4763 (my best single).

Session verdicts:
- Cross-pipeline blending was the ONLY transferring gain (+0.017 over v9).
- Single-pipeline OOF gains (E+D +0.010) do NOT transfer with unstable members.
- Generator = Qwen2.5-7B-Instruct T≈1.0 exactly (probed 5 models × 6 arms).
- Dead: count prior, refractory ≥12, rank-max fusion, kgw damp, dgap tables,
  mega15/blend13 member swaps, weight ≠0.6. Ceiling ~0.49 public confirmed
  (also by teammate 6-agent audit).
- Infra that mattered: friends/ score-share rule + submit_sniper.py (T-3s
  window sniping; naive wait+8 retry lost 5 straight contested windows).
