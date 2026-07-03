# Task 3 — FL Data Reconstruction from Gradients

Reconstruct 1536 private training images (12 models × 128) from shared FL
gradients. Malicious/curious-server setting; white-box models + gradients.

**→ Read [`task.md`](task.md) first — it is the source of truth** (full spec,
verified per-model reconnaissance, dataset findings, and the validated attack).
Strategy log lives in [`APPROACHES.md`](APPROACHES.md).

| Item | What |
|---|---|
| `task.md` | Definitive task brief + verified model/dataset intel + attack plan |
| `APPROACHES.md` | Strategy playbook — how to attack each model (forward-looking) |
| `SUBMISSIONS.md` | Submission log + lessons learned + current status (**start here to take over**) |
| `recon/inspect_data.py` | Dumps per-model architecture + gradient stats |
| `recon/analytic_mlp.py` | Validated analytic reconstruction for the 4 MLP models → `partial_submission_mlp.pt` |
| `dataset/` | `task_template.py` + `submission_template.py` + `requirements.txt` (committed); models/gradients gitignored (~1.3 GB) — re-pull per `task.md` |
| `paper/` | `curious_abandon_honesty.pdf` (method), `Tasks-Final.pdf`, `summary.md` |

**Status:** MLP models (1, 4, 5, 8) reconstruct to recognizable faces via the
analytic attack. CNN (2, 3, 6, 7, 10, 12) and ViT (9, 11) models still to build —
see the per-model triage table and difficulty tiers in `task.md`.
