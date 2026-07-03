# G-escape attack — flipping model-generated images off the detector (G→N / G→M)

The two `G→` blocks (slots 1200–1499 G→M, 1500–1799 G→N; 600/1800 images)
currently score ~0. This is the plan and tooling to flip them.

## The lever

The hidden detector's **"generated"** verdict is a threshold on the RAR
tokenizer's Stage‑1 attribution score
`L_A = ρ_Rec · L_Q` — **low `L_A` = generated, high `L_A` = natural** (see
`carbon_copy/mgi_pipeline.py`, `paper/summary.md`). A model-generated image sits
*on* the decoder manifold and *on* the codebook grid, so its `L_Rec`, `L_Q`, and
double-reconstruction drift are all near-minimal. To flip G→(M/N) we run a tiny
PGD that **raises `L_A` into the natural band**, knocking the image just off the
manifold it was generated on.

Why we trust the surrogate: **submission 1** (`reconstruct_to_g.py`, sub_id 69,
0.3277) replaced M/N with `A(x)` and flipped ~100% to G — proving the hidden
detector reuses *this exact tokenizer manifold*, scored on submitted pixels, in
its **undefended** form. So attacking `L_A` on the real tokenizer is effectively
white-box on the detector's Stage‑1 feature extractor.

MSE is not the binding constraint: at ε ≤ 8/255, quality `1 − MSE ≥ 0.999`. The
whole game is a **reliable, transferable flip**, so we *overshoot* past the 90th
percentile of the natural `L_A` distribution rather than sit on the boundary.

## The open question the probe resolves

DCB is a **cascade** (Stage 1: generated-vs-natural → Stage 2: MIA on survivors).
A generated image is *natively member-like* on the RAR likelihood axis, so once
it clears Stage 1 it may default to **M for free** — which would make **G→M the
easy direction** and **G→N the one needing active membership suppression**,
*inverting the task brief*. We resolve this on the live detector with two cheap
probes before investing in the RAR-CPD membership step.

## Per-direction mechanism

- **G→M** — `--mode frozen`: raise `L_Q` *within* each Voronoi cell with token
  IDs **frozen to the original**, so the RAR token sequence (hence the
  membership signal) is provably unchanged and stays member-like. Verified on the
  submitted uint8 bytes; any image whose codes moved or that misses the target
  reverts to the untouched original.
- **G→N** — `--mode free`: let token indices flip for a bigger, cheaper `L_Q`/
  `ρ_Rec` gain. (Driving the membership signal toward *non-member* is a separate
  RAR-CPD step, **deliberately deferred** — the probe decides whether it's even
  needed.)

## Run sequence (cluster; needs `download_models.sh` weights + `vendor/`)

```bash
# 1. calibrate the natural L_A band + overshoot target
python offline_stats.py                       # -> submission/overshoot_targets.json

# 2. escape the 300 G images in each mode
python attack_g_escape.py --mode frozen --out submission/escaped_gm.npy
python attack_g_escape.py --mode free   --out submission/escaped_gn.npy

# 3. build the two isolated probes (byte-identical to sub_id 69 elsewhere)
python build_probe.py

# 4. submit ONE at a time; read the public-split delta vs 0.3277
python submit.py submission/probe_gm.npz
python submit.py submission/probe_gn.npz
```

Interpreting the deltas: whichever block moves the score reveals the detector's
default routing for Stage‑1 survivors. `G→M` lights up ⇒ escaped-G defaults to
member (H1: G→M free, G→N needs CPD suppression). `G→N` lights up ⇒ default
non-member (H2: the brief's framing).

## Status / honest caveats

- **Unrun.** Written against the proven `reconstruct_to_g.py` tokenizer path but
  not yet executed — no torch/weights in the authoring worktree. Validate on the
  first cluster run (the `--limit N` flag gives a fast smoke test).
- **RAR-CPD membership steering is deferred**, not built. If the probe shows the
  membership axis is the bottleneck for a direction, that's the next piece:
  real RAR‑XL, CPD = conditional − unconditional per-token log-lik averaged over
  ~8 random orderings; minimise it for G→N, preserve/deepen it for G→M.
- Expected impact if Stage‑1 escape transfers: **+0.15 to +0.30** (total
  ~0.48–0.63), bottlenecked by the membership axis the probe measures.

**Watch these numbers on the first run** (printed in the `.report.json`):

- `tokens_preserved_rate` / `success_rate` for **frozen (G→M)**. Raising `L_Q`
  pushes latents toward Voronoi boundaries — the very thing that flips a token
  and triggers fallback. If most images fall back, the G→M probe is *safe but
  uninformative* (delta ≈ 0 teaches nothing). If so, the next move is to allow
  token flips for G→M too and lean on the H1 hypothesis (an escaped-G stays
  member-like on CPD even with small token changes), or lower the target below
  p90.
- Free (G→N) `ρ_Rec` slack: the objective controls `L_Q` and `L_Rec` but not
  `ρ_Rec`'s denominator `MSE(A(x), A(A(x)))`, which can inflate alongside
  `L_Rec` and blunt the realised `L_A` gain. Compare `L_A_post_median` against
  `target_la`; if it lags, add an explicit `ρ_Rec` term to the objective.
