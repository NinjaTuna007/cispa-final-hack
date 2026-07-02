# Task 1 — TextSeal (localized LLM watermark)

✅ **Paper read** — `paper/textseal.pdf` is the real PDF and `paper/summary.md`
is a verified summary (dual-key Gumbel-max + entropy-weighted detection +
geometric-cover localization + distillation radioactivity). All three tiers now
implement TextSeal's actual **Gumbel-max** base scheme (not green/red-list) and
run clean with non-degenerate, well-separated output.

| Tier | Run | Status |
|---|---|---|
| brain_dead | `python brain_dead/greenlist_watermark.py` | ✅ single-key Gumbel-max embed/detect — select `argmax_v R_v^(1/p_v)`, detect `S_T = -Σ ln(1-R_t)` with an exact integer-shape-Gamma tail p-value; watermarked p≈0 vs. null near E[S_T]=T, FPR tracks alpha (green/red-list fully removed) |
| middle_ground | `python middle_ground/localized_watermark.py` | ✅ real localization on the Gumbel-max base — per-token Gamma(T,1) scores, exact log-space incomplete-gamma p-value, geometric cover search over dyadic windows {32…512} with prefix-sum scoring, greedy multi-zone extraction, and the adaptive 3-strategy Bonferroni ensemble (Eq. 7) |
| carbon_copy | `python carbon_copy/distillation_radioactivity.py` | ✅ dual-key Gumbel-max + entropy-weighted radioactivity — early-key-fusion `s_i=(1-α)s_i^(1)+α s_i^(2)`, entropy weights `w_i=0.1+0.9·(H_i−Hmin)/(Hmax−Hmin)`, moment-matched Gamma p-values, and teacher-forcing with within/across-trace dedup; p rises monotonically with distillation strength |
