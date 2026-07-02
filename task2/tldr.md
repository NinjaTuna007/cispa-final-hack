# TL;DR — Official Task 3: FL Data Reconstruction from Gradients

> ⚠️ **Numbering note:** the organizers call this **Task 3**. It lives in
> this repo's `task2/` folder because that's the order the papers were
> originally handed to us in. The live leaderboard, YAML/config, and
> `hackathon_setup.sh` will all refer to this as **Task 3**.

**Supervisors:** Adam Dziedzic, Franziska Boenisch · **Developed by:** Ivo Hoese, Aditya Kumar

## What this actually is

You're the malicious/honest-but-curious **federated learning server**. You're
given full white-box access to 12 global models plus the gradients each
model's one client generated during a local training step, and your job is
to reconstruct that client's **private training images** — purely from the
model + gradient, no access to the images or labels themselves.

Each of the 12 models was trained by a client on **128 private images**, so
the total reconstruction target is **12 × 128 = 1,536 images**. The brief
explicitly notes gradients come "with different properties and defenses" —
i.e. don't assume every one of the 12 models is set up the same way.

## Evaluation

Each submitted image is matched (no duplicates allowed — one-to-one pairing)
against the real training image from its model that it's structurally
closest to, via **SSIM** (not MSE, unlike the paper's own toy metric or the
regional-round task). Final score = average SSIM across **all 1,536** images,
scaled to `[0,1]`. Higher is better; duplicating a few great reconstructions
does not help since pairing is unique per training image.

## Submission format

A single **`.pt`** file: a dict keyed `"model1"` .. `"model12"`, each value a
`(128, 3, 64, 64)` **float32** tensor with every pixel in **`[0,1]`** — i.e.
**64×64** resolution, exactly 128 images per model, order within a model
doesn't matter. Submit via the provided template (swap in your API key + the
path to your `.pt`). **Submission cooldown: 5 min normally, 2 min if your
last attempt errored** (anti-brute-force) — plan your submission cadence
around this, don't waste cooldowns on malformed files.

## Dataset

All 12 models + their gradients are on HuggingFace (see `hackathon_setup.sh`,
which also provisions your team folder + per-task environment). Leaderboard:
30% public during the competition, final ranking on the other 70% afterward
(explicitly to discourage overfitting to the public subset).

## How this connects to the rest of this folder

`paper/summary.md` covers the **"trap weights" analytic reconstruction**
attack in depth — a *malicious*-server technique where the server crafts the
first-layer weights so gradients reveal training examples *exactly* via
$x = \partial L/\partial W_i \big/ \partial L/\partial b_i$, even under
secure aggregation. `brain_dead/reconstruct_single.py`,
`middle_ground/trap_reconstruct.py`, and `carbon_copy/attack.py` implement
that exact mechanism end-to-end and are directly applicable to **whichever of
the 12 models were actually initialized with trap weights**.

**Real gap to watch for:** the brief's "different properties and defenses"
line, plus its own reference list, strongly implies **not all 12 models are
trap-weighted** — some may be standard honest-but-curious setups where the
analytic trick doesn't apply at all, or may have defenses (larger batches,
gradient clipping/noise, secure aggregation without malicious weights) that
blunt it. The brief's reference list includes two **optimization-based**
reconstruction methods this repo doesn't implement yet:
- **Deep Leakage from Gradients** (Zhu, Liu, Han, NeurIPS 2019) — reconstructs
  by gradient-matching optimization, no malicious weight-crafting needed.
- **Inverting Gradients** (Geiping, Bauermeister, Dröge, Moeller, NeurIPS 2020)
  — a stronger optimization-based attack, the standard baseline for
  "honest-but-curious, no trap weights" gradient inversion.

For a real submission, the team likely needs **both** families covered:
try the analytic trap-weight shortcut first per model (fast, exact, if it
applies), and fall back to a DLG/Inverting-Gradients-style optimization
attack for models where it doesn't.

## Leaderboard

`http://35.192.205.84/leaderboard_page` — best score per team only kept.

## References

1. Boenisch, Dziedzic, Schuster, Shamsabadi, Shumailov, Papernot, "When the Curious Abandon Honesty," EuroS&P 2023 — this folder's `paper/`
2. Zhu, Liu, Han, "Deep Leakage from Gradients," NeurIPS 2019 (not yet implemented in this folder)
3. Geiping, Bauermeister, Dröge, Moeller, "Inverting Gradients," NeurIPS 2020 (not yet implemented in this folder)
