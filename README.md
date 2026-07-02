# Hackathon — Paper Reproduction Repo

Pre-scaffolded so the team can push in parallel during the hackathon. Structure
follows the agreed spec: one directory per task, each with the paper + summary
and three implementation tiers.

Folder numbers match the **official CISPA competition task numbers** (see
each folder's own task-brief PDF + `tldr.md`):

```
.
├── task1/  Text Watermark Localization (TextSeal paper)   [✅ paper read]
├── task2/  Member vs Generated Inference (MGI)             [✅ paper read]
└── task3/  FL Data Reconstruction from Gradients           [✅ paper read]
        ├── Task N Description.pdf   ← the official CISPA task brief (I/O + submission format)
        ├── tldr.md                  ← the brief's essentials + how it maps to this folder's code
        ├── paper/
        │     ├── <paper>.pdf        ← the real research paper
        │     └── summary.md         ← rich summary + LaTeX, verified against the PDF
        ├── brain_dead/              ← smallest thing that shows the core effect
        ├── middle_ground/           ← reasonable partial implementation
        └── carbon_copy/             ← faithful reproduction (aim)
```

**Read `tldr.md` before writing any submission code** — it has the exact
input/output JSON or tensor schema, submission file format, and evaluation
metric the competition actually scores you on, which is not always the same
shape as the research paper's own experiments.

## Compute cluster & submission

Solutions run on JURECA (Jülich Supercomputing Centre), project
`training2625`, and get scored via a shared leaderboard API. See
**[`CLUSTER.md`](CLUSTER.md)** for SSH access, one-time JuDoor/MFA setup, team
roles, SLURM job templates, and per-task submission format — including the
important note that first SSH login each session needs a human present for
MFA. The team's API key and shared config live in `cluster/team_config.sh`.

The shared team repo lives at `/p/scratch/training2625/upadhyay2/SeeWeedZ` (a
git checkout of this repo, with the datasets/venvs/weights in place). Teammates
run `bash cluster/teammate_git.sh` once there to enable git for themselves — it
marks the repo safe (files are owned by the team owner) and stores their own
GitHub token for pull/push. It's a shared working tree, so coordinate to avoid
concurrent `git pull`/`commit` collisions.

## Recreate the cluster env locally

The cluster lays each task out as a `uv` project with its dataset (and, for
task2, the generative model) alongside. That layout is mirrored here under
`task{N}/env/` (the Python env) and `task{N}/dataset/` (the data). Small files
are committed; everything heavy is gitignored and rebuilt by scripts.

| Cluster (`SeeWeedZ/…`) | Local | Committed (small) | Fetched by script (heavy, gitignored) |
|---|---|---|---|
| `watermark_localization/` | `task1/` | `env/{pyproject.toml,uv.lock,.python-version}`, `dataset/*.jsonl` (~31 MB), templates | — (jsonl small enough to commit) |
| `MGI/` | `task2/` | `env/` lockfiles, templates | `dataset/data/` (900 PNGs, ~258 MB) + `dataset/model/` (RAR-XL + tokenizer, ~4.0 GB) |
| `FL_Data_Reconstruction/` | `task3/` | `env/` lockfiles, templates | `dataset/{models,gradients}/` (~1.3 GB) |

The cluster's shared `.uv/`, `.bootstrap/`, and `.cache/` (a JURECA scratch-quota
workaround) are **not** mirrored — locally, default `~/.cache/uv` and
`~/.cache/huggingface` are used.

Drive it from the repo root (`uv` + `huggingface_hub` CLI required):

```bash
./setup_local.sh --all      # venvs + datasets + task2 model (everything)
./setup_local.sh --envs     # build the three uv venvs only
./setup_local.sh --data     # datasets only (skips task2's ~4 GB model)
./setup_local.sh --model    # task2 RAR-XL + tokenizer weights only
./setup_local.sh            # print help + a size guide, do nothing
```

Per-task equivalents: `task{N}/env/setup_local.sh` (build `.venv/` from
`uv.lock`) and `task{N}/dataset/fetch_data.sh` (download from Hugging Face;
task2's supports `--data-only` / `--model-only`).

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
| task1 (TextSeal / watermark localization) | **verified** | all 3 tiers implement TextSeal's real **Gumbel-max** base scheme: single-key embed/detect (`brain_dead`), geometric-cover localization (`middle_ground`), and dual-key + entropy-weighted distillation radioactivity (`carbon_copy`); `pr0gamer/` is a separate, original (non-reproduction) extension — see its own README for status |
| task2 (MGI) | **verified** | all 3 tiers run: `brain_dead`/`middle_ground` are real MI baselines the paper itself shows *fail* at MGI; `carbon_copy` is a faithful numpy-toy of the real 3-stage Data Circuit Breaker (DCB) cascade (AE filter → MIA on survivors → cross-generator attribution) |
| task3 (FL trap weights) | **verified** | all 3 tiers run and implement the real analytic-reconstruction attack |

The reproduction gaps flagged 🔴/🟡 in earlier drafts of the task READMEs are
now closed. Check each task's `paper/summary.md` "Reproduction map" for exactly
what each tier implements. **Note:** the official competition task each folder
implements is not always identical in shape to the paper it reproduces — see
each folder's `tldr.md` for the actual submission task (e.g. task2's real
competition task is evading a hidden detector, not building one).

## Running things

Everything is numpy-only and offline (no model/dataset downloads needed to run
the current scaffolding). From any tier folder:

```bash
pip install numpy
python <the_script>.py
```

Verified runnable now: **all tiers of all three tasks**, including task1's
`carbon_copy` (dual-key Gumbel-max radioactivity) and task2's `carbon_copy`
(real DCB numpy-toy). No tier raises `NotImplementedError` anymore — the
previously stubbed `carbon_copy` files have been rewritten to the real
methods (see each task's README/summary for what each implements).
