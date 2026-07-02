# Hackathon — Paper Reproduction Repo

Pre-scaffolded so the team can push in parallel during the hackathon. Structure
follows the agreed spec: one directory per task, each with the paper + summary
and three implementation tiers.

```
.
├── task1/  MGI: Member vs Generated Inference          [✅ paper read]
├── task2/  Curious Abandon Honesty (FL trap weights)   [✅ paper read]
└── task3/  TextSeal (localized LLM watermark)          [✅ paper read]
        ├── paper/
        │     ├── <paper>.pdf        ← the real paper
        │     └── summary.md         ← rich summary + LaTeX, verified against the PDF
        ├── brain_dead/              ← smallest thing that shows the core effect
        ├── middle_ground/           ← reasonable partial implementation
        └── carbon_copy/             ← faithful reproduction (aim)
```

## Fidelity tiers (what each folder means)

- **brain_dead** — the minimal, toy-scale demo that makes the paper's core
  mechanism visible. Runs in seconds, numpy only.
- **middle_ground** — a reasonable implementation of the key method, partial
  fidelity, still lightweight.
- **carbon_copy** — aims to faithfully reproduce the paper's method/experiments.

## Status

All three papers have been read and each `paper/summary.md` is a verified
(not guessed) summary of the actual method, with the core equations and
results transcribed from the PDF.

| Task | Summary | Code fidelity to the real method |
|---|---|---|
| task1 (MGI) | **verified** | all 3 tiers run: `brain_dead`/`middle_ground` are real MI baselines the paper itself shows *fail* at MGI; `carbon_copy` is now a faithful numpy-toy of the real 3-stage Data Circuit Breaker (DCB) cascade (AE filter → MIA on survivors → cross-generator attribution) |
| task2 (FL trap weights) | **verified** | all 3 tiers run and implement the real analytic-reconstruction attack |
| task3 (TextSeal) | **verified** | all 3 tiers now implement TextSeal's real **Gumbel-max** base scheme: single-key embed/detect (`brain_dead`), geometric-cover localization (`middle_ground`), and dual-key + entropy-weighted distillation radioactivity (`carbon_copy`) |

The reproduction gaps flagged 🔴/🟡 in earlier drafts of the task READMEs are
now closed. Check each task's `paper/summary.md` "Reproduction map" for exactly
what each tier implements.

## Running things

Everything is numpy-only and offline (no model/dataset downloads needed to run
the current scaffolding). From any tier folder:

```bash
pip install numpy
python <the_script>.py
```

Verified runnable now: **all tiers of all three tasks**, including task1's
`carbon_copy` (real DCB numpy-toy) and task3's `carbon_copy` (dual-key
Gumbel-max radioactivity). No tier raises `NotImplementedError` anymore — the
previously stubbed `carbon_copy` files for task1/task3 have been rewritten to
the real methods (see each task's README/summary for what each implements).
