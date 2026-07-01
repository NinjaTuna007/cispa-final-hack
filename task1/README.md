# Task 1 — MGI: Member vs Generated Inference

✅ **Paper read** — `paper/MGI_member_vs_generated_inference.pdf` is the real
PDF and `paper/summary.md` is a verified summary of the actual method (Data
Circuit Breaker). `brain_dead/` and `middle_ground/` are real, working MI
baselines; `carbon_copy/` still needs a rewrite to the real 3-stage DCB
cascade (autoencoder filtering → MIA → cross-generator KDE attribution).

| Tier | Run | Status |
|---|---|---|
| brain_dead | `python brain_dead/loss_threshold_mi.py` | ✅ real MI baseline, AUC ~0.75 — this is one of the baselines the paper shows *fails* at MGI |
| middle_ground | `python middle_ground/lira_scaffold.py` | ✅ LiRA-style shadow-model MI, runs — matches the paper's "strong MIA" baseline, also shown to fail at MGI |
| carbon_copy | `python carbon_copy/mgi_pipeline.py` | 🔴 stale skeleton pre-dating the real paper — rewrite as DCB (see `paper/summary.md` reproduction map) |

**First step for whoever owns this:** rewrite `carbon_copy/mgi_pipeline.py` to
implement DCB's three stages against `paper/summary.md`.
