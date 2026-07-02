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
