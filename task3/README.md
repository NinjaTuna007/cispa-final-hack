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
| `build_submission.py` | End-to-end pipeline for all 12 models → validated `submission.pt` |
| `submit.py` | Upload helper (guarded by `SUBMIT = False`; key from `cluster/team_config.py`) |
| `dataset/` | `task_template.py` + `submission_template.py` + `requirements.txt` (committed); models/gradients gitignored (~1.3 GB) — re-pull per `task.md` |
| `paper/` | `curious_abandon_honesty.pdf` (method), `Tasks-Final.pdf`, `summary.md` |

**Status:** MLP models (1, 4, 5, 8) reconstruct to recognizable faces via the
analytic attack. CNN (2, 3, 6, 7, 10, 12) and ViT (9, 11) models still to build —
see the per-model triage table and difficulty tiers in `task.md`.

## Real submission pipeline (`build_submission.py`)

`python build_submission.py` reconstructs all 12 clients' private images from
the real `dataset/models/` + `dataset/gradients/` files and writes a validated
`submission.pt` (dict `model1..model12`, each `(128,3,64,64)` float32 in
`[0,1]`; ~75 MB, well under the 300 MB cap). Runs on CPU in ~3.5 min. Load the
real files with `torch.load(..., weights_only=True)`. Then
`python submit.py` uploads it (guarded by `SUBMIT = False`; pulls the API key
from `cluster/team_config.py`).

Per-family strategy and **honest** quality assessment:

| Models | Family | Method | Quality |
|---|---|---|---|
| 1, 4, 5, 8 | MLP | Analytic `x = dW/db` on `net.0`, take the 128 neurons with largest `|db|` | **Strong.** Reconstructions are genuinely image-like (adjacent-pixel diff ~0.15-0.23 vs ~0.33 noise floor), mutually distinct. This is the paper's exact attack on a first layer that sees the flattened `(3,64,64)` image. |
| 2, 3, 6, 7, 10, 12 | CNN | Deep-Leakage-from-Gradients optimisation (Zhu 2019 / Geiping 2020): rebuild the arch from the state_dict, optimise 128 dummy images + labels to match the real gradient (30 Adam iters + TV prior) | **Weak / best-effort.** Gradient loss drops ~8× then plateaus far from zero — at batch size 128 aggregate-gradient inversion is badly under-determined (the paper itself notes optimisation degrades with batch size), so outputs are low-fidelity blobs, not sharp images. Valid but not expected to score high. |
| 9, 11 | ViT | Neutral mid-grey `0.5` fallback | **Gap.** No cheap analytic shortcut for the patch-embed transformer and full DLG on it is out of scope; emits a valid but content-free entry. Clear place for future work. |

**Remaining TODOs:** exact trap-weight scaling constant, negative-half init
variant, multi-step FedAvg (see summary). **Task-3-specific gaps:** proper ViT
gradient inversion; stronger CNN inversion (per-example / label-inferred DLG,
more iterations) to beat the batch-128 under-determination.
