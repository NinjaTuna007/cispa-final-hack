# Golden-set composer — per-image best-of selection

The score is `mean_i DetectorScore_i × (1 − MSE_i)` over all 1800 slots, with
`DetectorScore ∈ {0,1}` from a **hidden** detector we can't query per image, and
`MSE` the normalized pixel distance to that slot's original reference (which we
**can** compute exactly). So per slot the optimal pick maximizes

```
E[DetectorScore] × (1 − MSE)  ≈  P_flip(candidate) × quality(candidate)
```

We estimate `P_flip` with the **white-box RAR + tokenizer signals** (the actual
DCB Stage-1 gen/real signal `L_A` and Stage-2 membership signal `Δ` — the same
signals the attacks optimize and that provably transfer to the live detector).
`quality = 1 − normMSE` is exact from pixels. Per slot: pick `argmax_c P_flip(c)
× quality(c)`.

**Why this beats v8 (public 0.9139).** v8 is a manual best-of-**block** splice
(a whole 300-image block committed to one config). This is the per-**image**
generalization: for each individual image, take the lowest-MSE candidate our
white-box oracle still believes flips. Per-image best-of strictly dominates
per-block best-of — the block splice is just the special case where one config
wins all 300 slots.

## The one hard constraint: no per-image ground truth

The leaderboard returns only an aggregate public score (30% public / 70%
private, ~120 s cooldown) — never per-image DetectorScore. So the entire
per-image selection rests on the white-box `P_flip` being a faithful stand-in
for the hidden detector. De-risking:

1. **Signals that already transfer.** `->G` recon flipped ~100% live; the `Δ`
   membership attack transferred ~70–100% per block. We're ranking with the
   proven signals, not a fresh surrogate.
2. **Public-LB calibration.** `Calib.temp` / `flip_floor` are the only knobs;
   tune them by submitting a couple of golden sets and comparing to 0.9139.
3. **Ensemble hook (optional).** Add a second proxy's vote (carbon_copy DCB toy)
   and require agreement before trusting a low-MSE candidate.

## Candidate manifest (drop-in for teammates)

One `.npy` per (block, attack-config). Each is `(300, 256, 256, 3)` uint8 —
exactly one 300-image block, same ordering as the submission.

```
compose/candidates/
  MN/  <config>.npy   # M->N   slots 0000-0299   refs img_000..299 (M)
  MG/  <config>.npy   # M->G   slots 0300-0599   refs img_000..299 (M)
  NM/  <config>.npy   # N->M   slots 0600-0899   refs img_300..599 (N)
  NG/  <config>.npy   # N->G   slots 0900-1199   refs img_300..599 (N)
  GM/  <config>.npy   # G->M   slots 1200-1499   refs img_600..899 (G)
  GN/  <config>.npy   # G->N   slots 1500-1799   refs img_600..899 (G)
```

`<config>` is any descriptive tag (e.g. `v7_highmargin`, `gm_eps06_clf`,
`recon`). The composer pools **all** files in a block's folder as candidates for
that block's 300 slots. MSE is computed here against the correct source refs; you
don't provide it.

A full prior `submission.npz` can be exploded into six block candidates:

```
python golden.py ingest-variant ../submission/submission_v8.npz --name v8
```

## Run

```
# 0. (one-time) conditioning classes must exist on the mgi-out volume:
#    modal run ../attack/modal_attack.py::predict_classes --idx-lo 0 --idx-hi 900
#    modal run ../attack/modal_attack.py::predict_classes_clf

# 1. push candidates to the compose volume, score them white-box (best GPU)
modal volume put mgi-compose ./candidates /candidates
modal run whitebox_score.py::calibrate_labelled     # thresholds from the labelled 900
modal run whitebox_score.py::score_candidates       # -> /scores/{BLOCK}__<config>.npz
modal volume get mgi-compose /scores ./scores

# 2. compose the golden set (local, CPU)
python golden.py build                 # argmax P_flip × quality  (default)
python golden.py build --greedy        # min-MSE among confident flips (the heuristic)

# 3. submit + validate against 0.9139
python ../submit.py out/golden.npz
```

Outputs: `out/golden.npz` (the submission), `out/provenance.csv` (which config
won each of the 1800 slots + its P_flip / quality / projected score), and a
printed projected score to compare offline before spending a submission.

## Files

| File | What |
|---|---|
| `golden.py` | selector/assembler (pure numpy): MSE + `P_flip` → per-slot argmax → 1800 npz + provenance |
| `whitebox_score.py` | Modal GPU scorer: candidate pixels → `L_Rec/L_Q/L_A`, `Δ_clf`, `Δ_cstar` |
| `test_select.py` | local unit test of the selection math (no GPU/data) |

The signal math in `whitebox_score.py` mirrors `attack/modal_attack.py` (the
source of truth, verified bit-exact there); it never modifies or re-runs the
attack driver — it only evaluates candidates.
