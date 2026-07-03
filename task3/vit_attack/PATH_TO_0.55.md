# Path from 0.5068 → 0.55 (analysis by the vit_attack agent, read-only)

> Scope note: I'm the {9,11} ViT agent. {9,11} are a proven dead end (see
> `RESULT.md`) — they stay on the 0.445 floor. So **every remaining point comes
> from the 10 non-ViT models via the lookup swap** (`lookup/`, main session's
> track). This is a read-only analysis + fresh offline probe; **no oracle calls,
> no edits to `lookup/`/`recon/`/`reverse/`.**

## The arithmetic
Score = mean of 12 per-model Hungarian-SSIMs. 0.5068 × 12 = 6.08.
**0.55 × 12 = 6.60 → need +0.52 total (≈ +0.043 overall).**
{9,11} are pinned at ~0.445 → the +0.52 must come from 10 models, and {3,7} are
also dead (below), so really from **{1,4,5,6,8,10,12,2}**.

## Fresh headroom map (my probe, `build_swap calibrate`, replica-calibrated)
`real_k` = # confident matches on the REAL recon (the reliable signal);
`repl_prec` = replica precision, which **over-predicts real** (real back-solved to
0.66–0.81 in #684). At τ=0.04:

| model | real_k | repl_prec | deployed? | read |
|---|---|---|---|---|
| 4 | 63 | 0.95 | yes (~0.60) | more slots + precision |
| 8 | 50 | 0.93 | yes (~0.52) | precision-limited |
| 6 | 50 | 0.87 | yes (~0.52) | precision-limited |
| 1 | 47 | 0.90 | yes (~0.52) | precision-limited |
| 2 | 31 | 0.75 | yes (~0.70) | near-tapped (deployed used union→54 slots) |
| **5** | **24** | 0.88 | **NO** | **new modest win** |
| **12** | **11** | 1.00 | **NO** | **new small win, clean** |
| **10** | **7** | 1.00 | **NO** | new tiny win |
| 3 | 20 | **0.00** | floored | **DEAD** — wrong photos even on clean grad |
| 7 | 4 | **0.00** | floored | **DEAD** |

## The three levers, ranked by expected overall gain

### Lever 1 — Better lookup SHORTLIST (a face-recognition embedding) — BIGGEST upside
**Precision decomposition (my probe `precision_probe.py`, calibrated replica, exact
source known) — the key finding:** the bottleneck is **shortlist recall**, not the
rerank. For each model, `sl@128` = fraction of slots whose EXACT source is in the
top-128 cosine-lowpass shortlist (the ceiling any rerank can reach), vs `rr_ssim` =
what the current matcher lands:

| model | sl@128 (ceiling) | rr_ssim (current) | capture |
|---|---|---|---|
| 4 | 0.63 | 0.55 | 87% |
| 1 | 0.55 | 0.48 | 87% |
| 12 | 0.36 | 0.30 | 83% |
| 6 | 0.32 | 0.27 | 84% |
| 5 | 0.26 | 0.18 | 69% |
| 8 | 0.22 | 0.21 | 95% |
| 3 | 0.02 | 0.01 | dead |

Two consequences:
1. **The rerank is near-tapped.** SSIM rerank already captures 83–95% of what's in
   the shortlist; dependency-free rerank upgrades I tested (NCC, cos, z-fusion) do
   **not** beat it — fusion even *hurt* model12 (0.20 vs 0.30). Cleaner query /
   filter-ID are second-order at best (filter-ID already ruled out in #684).
2. **The ceiling is the raw-pixel cosine SHORTLIST** — the exact photo simply isn't
   in the top-128 of 202k 45% of the time on model1, 68% on model6. Same-identity
   siblings and similar faces crowd it out on pixel similarity. Recall is also
   noise-insensitive (1.0×→1.5× barely moves it) → it's a **structural embedding
   weakness, not a noise artifact.**

**⇒ The one lever that raises the ceiling is a stronger shortlist embedding: a
face-recognition network (ArcFace / FaceNet).** Identity embeddings are noise-robust
and identity-discriminative, so they'd put the right person's photos in the
shortlist far more often (lifting sl@k), after which the current SSIM rerank picks
the exact photo. Rough upside: if sl-recall on {1,4,6,8} rises ~0.4→~0.75, correct
swaps ~double → order **+0.03–0.05 overall** (real-discounted; uncertain) — enough
to clear 0.55 on its own if it lands.
**Caveat / blocker:** the `.venv` has **no `facenet_pytorch` / `insightface` /
`torchvision`**. This needs a dependency add + pretrained weights (~network, ~100 MB)
— a **main-session / human call**, not something I'll do unilaterally on their venv.
Validate offline (shortlist-recall lift on the calibrated replica) before any oracle
call.

**MEASURED (2026-07-03, `vit_attack/contrastive.py`, model1): naive contrastive
is WORSE than pixel-cosine.** A from-scratch InfoNCE encoder (recon→source, random
in-batch negatives) got shortlist recall @128 = **0.378 vs pixel 0.511** (and 0/128
genuine matches on the real recon). Loss trained fine (5.5→1.14) — it learned the
wrong thing. **Mechanism:** the exact-photo signal *is* the raw-pixel signal (the
recon is a noisy copy of the exact source pixels), so pixel-cosine is already
near-optimal for exact-photo discrimination; a 128-d embedding with easy negatives
abstracts toward *identity/appearance* and throws away the fine pixel detail that
separates the true photo from look-alikes. Two consequences:
- **Beating pixel needs HARD negatives** = the pixel-look-alikes / same-identity
  siblings that currently crowd out the true source. Only then is the encoder forced
  to keep exact-photo detail while adding noise-robustness. Unproven; higher effort.
- **A chunk of the ~0.5 ceiling is the RECON-NOISE floor**, not the embedding: when
  a recon is too corrupted, no embedding uniquely pins its source among 202k. That
  points at *cleaner/multi-variant recon* (raw∪refined∪optim queries) as a parallel
  lever — partly already used (#936 model2 union query).
**Any learned matcher must be measured against the strong pixel baseline on held-out
calibrated recall before belief** — the naive intuition ("contrastive will help") is
empirically false here.

### Lever 2 — Extend the swap to {5,12,10} (FREE, modest)
Never swapped ("no signal" was a raw-analytic-query artifact; the calibrated
rerank finds 24/11/7 real matches). Roll out the same gated swap. Realistic
**+0.008–0.012 overall**. model12 is clean (prec 1.0) → safest; model5 has the
most slots. Gate hard (τ≥0.04, monotonic) so it can't regress.

### Lever 3 — More slots / τ tuning on {1,4,6,8} + model2 tail
Deployed uses τ≈0.05–0.08; the map shows real_k grows to 47–63 at τ=0.04. Pushing
τ down adds lower-margin (lower-precision) swaps — net positive only where the
floor bar (0.45) is low. Worth **+0.005–0.010 overall**, gated per-slot monotonic.

### Dead / not worth it
- **{3,7}** (8²/16²): matcher precision 0.00 even on clean synthetic gradients —
  the exact photo is unrecoverable at that resolution. Stay floored.
- **{9,11}** (ViT): no per-image recon to seed lookup (my `RESULT.md`). Stay floored.
- **Better fixed floor (>0.451):** proven ceiling (extensive sweep, `reverse/RESULTS.md`).

## Verdict: 0.55 is reachable, but only via a face-recognition shortlist
Dependency-free levers (extend {5,12,10} + τ/slot tuning + rerank tweaks) are
**tapped at ≈ 0.53–0.54** — my probes show the rerank is already near its ceiling
and {3,7,9,11} are dead. **The only lever with enough headroom to clear 0.55 is
Lever 1: replacing the raw-pixel cosine shortlist with a face-recognition embedding
(ArcFace/FaceNet).** That's where the structural ceiling is, it has large upside
(+0.03–0.05 if it lands), and it's genuinely uncertain — so validate it offline
(shortlist-recall lift on the calibrated replica) before an oracle call, mindful the
harness has over-predicted before (SVD #122, denoise #45). It also needs a dependency
add (no `facenet_pytorch`/`insightface`/`torchvision` in the venv) — a main-session/
human decision.

Suggested order:
1. **Free & bankable now (~+0.01):** extend the gated swap to {5,12,10} (never
   swapped; calibrated rerank finds 24/11/7 real matches). Monotonic → no regression.
2. **The real push:** add a face-recognition embedding for the lookup shortlist,
   offline-validate the shortlist-recall lift on {1,4,6,8}(+5,12), then roll out +
   one oracle confirmation. This is where 0.55 is won or lost.
3. Do **not** keep grinding rerank metrics / resize-filter / ViT recon / a better
   fixed floor — all measured tapped or dead.

### Evidence (all offline, read-only, no oracle) — reproduce
```
.venv/bin/python -m lookup.build_swap calibrate 1,4,5,6,8,10,12,2,3,7 --taus 0.04,0.08,0.12  # headroom map
.venv/bin/python vit_attack/precision_probe.py 1,4,6,8,5,12,3                                # precision decomposition
```
Raw logs: `vit_attack/_headroom.log`, `vit_attack/_precision.log`.
