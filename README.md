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
| task1 (MGI) | **verified** | `brain_dead`/`middle_ground` are real MI baselines the paper itself shows *fail* at MGI; `carbon_copy` still needs a rewrite as the real 3-stage Data Circuit Breaker (DCB) cascade |
| task2 (FL trap weights) | **verified** | all 3 tiers run and implement the real analytic-reconstruction attack |
| task3 (TextSeal) | **verified** | all 3 tiers currently implement green/red-list watermarking, but TextSeal is built on **Gumbel-max** — mechanism needs swapping in all three tiers (see task's `paper/summary.md` for the exact map) |

Anything marked 🔴/🟡 in a task's README or summary is a known gap between the
current code and the real paper — check that task's `paper/summary.md`
"Reproduction map" section for exactly what to implement next.

## Running things

Everything is numpy-only and offline (no model/dataset downloads needed to run
the current scaffolding). From any tier folder:

```bash
pip install numpy
python <the_script>.py
```

Verified runnable now: all of task2's tiers, task1's `brain_dead` +
`middle_ground`, task3's `brain_dead` + `middle_ground` + the `carbon_copy`
simulation. The `carbon_copy` files for task1/task3 intentionally raise
`NotImplementedError` on parts that need the real method wired in — see each
task's README/summary for the specific TODOs.
