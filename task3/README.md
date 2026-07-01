# Task 3 — TextSeal (localized LLM watermark)

✅ **Paper read** — `paper/textseal.pdf` is the real PDF and `paper/summary.md`
is a verified summary (dual-key Gumbel-max + entropy-weighted detection +
geometric-cover localization + distillation radioactivity). All three tiers
currently implement the **wrong base scheme** (green/red-list, not
Gumbel-max) — real statistics, but not TextSeal's actual mechanism. See the
reproduction map in `paper/summary.md` for exactly what to swap in.

| Tier | Run | Status |
|---|---|---|
| brain_dead | `python brain_dead/greenlist_watermark.py` | ⚠️ real green-list stats, but TextSeal is built on Gumbel-max, not green/red-list — rewrite as single-key Gumbel-max embed/detect |
| middle_ground | `python middle_ground/localized_watermark.py` | 🟡 right idea (localization), wrong mechanism — swap in Gumbel-max scores + the real geometric cover search |
| carbon_copy | `python carbon_copy/distillation_radioactivity.py` | 🔴 directionally right design (teacher-forcing + dedup), needs real Gumbel-max/dual-key scoring + entropy-weighted Gamma p-values |

**First step:** rewrite `brain_dead/greenlist_watermark.py` as single-key
Gumbel-max (the paper's actual base scheme), then layer up per the
reproduction map in `paper/summary.md`.
