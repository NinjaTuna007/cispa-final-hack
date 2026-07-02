# Task 2 — MGI: Member vs Generated Inference

✅ **Paper read** — `paper/MGI_member_vs_generated_inference.pdf` is the real
PDF and `paper/summary.md` is a verified summary of the actual method (Data
Circuit Breaker). All three tiers now run: `brain_dead/` and `middle_ground/`
are real, working MI baselines the paper shows *fail* at MGI, and
`carbon_copy/` is a faithful numpy-toy of the real 3-stage DCB cascade
(autoencoder filtering → MIA on survivors → cross-generator attribution).

| Tier | Run | Status |
|---|---|---|
| brain_dead | `python brain_dead/loss_threshold_mi.py` | ✅ real MI baseline, AUC ~0.75 — this is one of the baselines the paper shows *fails* at MGI |
| middle_ground | `python middle_ground/lira_scaffold.py` | ✅ LiRA-style shadow-model MI, runs (AUC ~0.64) — matches the paper's "strong MIA" baseline, also shown to fail at MGI |
| carbon_copy | `python carbon_copy/mgi_pipeline.py` | ✅ real DCB numpy-toy — implements `L_Rec`, the double-recon ratio `rho_Rec`, VQ round-trip `L_Q`, combined `L_A`, and the genuine 3-stage cascade (Stage 1 AE filter → Stage 2 MIA on Stage-1 survivors → Stage 3 cross-generator attribution). Runs clean with non-degenerate per-stage AUC/accuracy |

## Submission pipeline (real images, real attack)

`build_submission.py` is the actual competition entry point. It:

1. Loads the 900 real reference images from `dataset/data/img_*.png` (BILINEAR
   resize to 256×256, matching the official `dataset/task_template.py`).
2. Builds a **DCB-style surrogate detector** in torch on real pixels — the same
   mechanism as `carbon_copy/mgi_pipeline.py`, reimplemented so the attack can
   backprop through it. Per-image features: `L_Rec` under PCA "autoencoder"
   manifolds fit on the M / N / G sets, a total-variation term, and a 16-px
   VQ-grid-seam term (RAR's f16 tokenizer leaves periodic block structure).
   A softmax head is trained on the true M/N/G labels.
3. Runs **MSE-regularised PGD** (L∞-bounded, `carbon_copy`-signal target) to
   flip each image into its required direction, keeping the change small, and
   writes a format-valid `submission/submission.npz`
   (`(1800,256,256,3)` uint8 + `names` `0000`…`1799`).

Run: `python build_submission.py` (≈4 min on GPU; slower on CPU). Latest run:
surrogate clean accuracy **0.989** on the 900 images; PGD **flips 0.98–1.00**
of each block against the surrogate at mean per-pixel MSE **~90–170** (uint8²,
i.e. normalised MSE ≈0.0014–0.0026). Self-validates shape/dtype/ID coverage.

`submit.py <file.npz>` posts a built submission to the leaderboard, pulling the
key/URL/task-id from `cluster/team_config.py`. It is **not** wired to run
automatically — invoke it explicitly to submit.

### Honest gaps

- **RAR generator unused.** This is a surrogate-*transfer* attack: the real
  hidden detector is unqueryable and the RAR-XL weights (`yucornetto/RAR`,
  ~3.8GB, see `task_template.py`) are not downloaded. Reported flip rates are
  against *our own* surrogate; real transfer is unmeasured. A stronger next
  step is a RAR-based generation/latent attack per the paper's DCB signals.
- **M-vs-N surrogate signal is optimistic.** The softmax head is fit on the
  same 900 images used to fit the PCA bases, so its ~0.98 M/N separation is
  partly memorisation — MGI's member/non-member half is genuinely hard and
  this number will not transfer as cleanly as the G-vs-natural half.
