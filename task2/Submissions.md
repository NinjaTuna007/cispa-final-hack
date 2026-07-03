# Task 2 — Submission Log & Lessons Learned

> **Purpose.** The single running record of *what we've actually done*: every
> submission, what changed between them, what we learned, and what was tried and
> ruled out. If you're picking this up, **read "Current status" first**, then skim
> "Lessons learned" and "Ruled out" so you don't repeat work.
>
> **Maintenance rule:** after every submission, (1) add a row to the history
> table, (2) add a dated detail entry, (3) update "Current status," (4) fold any
> new insight into "Lessons learned" / "Ruled out." Keep it append-only; don't
> rewrite history.

## Current status

- **🏁 COMPETITION ENDED — FINAL Task-2 MGI public score: 0.9669.** (Leaderboard
  now serves "Results Incoming"; submit endpoint 403.) Final = sibling's v13 (0.961)
  + judge-man's `nm_hybrid_improve` N→M (+0.0043 → 0.9653, id 2350) + α=0.85 →G
  quality blend (+0.0016 → **0.9669**, `v13_nmhybrid_a0p85.npz`). Targets: 0.95 ✅,
  0.965 ✅, **0.97 ✗ (missed by 0.0031)** — the final combined shot (crossres G→N +
  adaptive-α G→M, both natural transforms, `b969_combo_gnC_gmMid.npz`) was mid-upload
  when the window closed; its POST read-timed-out and never registered. Untested at
  the buzzer (whitebox-promising, may or may not have transferred): crossres G→N
  `x+α(N_ref−A(N_ref))`, per-image adaptive-α G→M residual.
- Trajectory this session: 0.9653 = **sibling's v13 (0.961) +
  judge-man's `nm_hybrid_improve` N→M block** (+0.0043). N→M was the lever: the
  sibling's v10-v13 all reused single-classifier EVA-02 N→M; our harder-Δ tail-fix
  (5-clf ensemble class + per-image adaptive Δ floor, MONOTONE-safe — only touches
  the failing/at-risk images, keeps the validated flips) pushed N→M ~90%→~97% and
  it transferred cleanly. File `compose/out/v13_nmhybrid.npz` (= `best_current.npz`).
  The sibling cracked the G→ blocks earlier (recon + CFG-α sweep): v9 0.9194 → 0.9588
  → 0.961 (v13). Our own from-v9 campaign independently reached 0.9239 (below):
    v9 0.9194 → **0.9199** →G quality α=0.85 blend (+0.0005)
    → **0.9216** N→M 3-classifier ensemble true-class (id 1699, +0.0017)
    → **0.9239** G→N "jm1" cleaner-escape block (id 1824, +0.0023).
  Then, given the sibling's stronger v13 base, our N→M lever stacked onto it →0.9653.
  Reliable submit/score via `compose/lb.py` (page-read + front-run shared cooldown).
  Best file assembled at `compose/out/best_current.npz`. Reliable submit/score via
  `compose/lb.py` (reads the leaderboard PAGE — survives the 290MB-upload client
  kills; front-runs the shared cooldown vs the sibling).
- **G→M cap-break RULED OUT (id 1848: 0.8959, −0.028).** Tried conditioning the
  G→M joint attack on a 3-classifier ENSEMBLE true-class (the trick that won N→M).
  It could NOT hold Δ high while raising L_A — landed at Δ≈26/L_A≈7.7 (the loss
  zone the sibling already mapped) and G→M flips collapsed ~82%→~65%. **Live
  confirmation that the G→ autoencoder cap is real** — matches the MGI paper thesis
  + the sibling's 2D-optimum finding. **0.95 is very likely unreachable**: the three
  ~100% blocks are maxed, N→M/G→N near their transfer limits, G→ capped. Realistic
  ceiling ~0.925–0.927 with remaining marginal levers (α=0.7 →G, stronger N→M).
- Prior: this worktree reached 0.9139 (v8, id 845); golden-composer experiments
  (ids 1388, 1491) regressed — see below. **Two worktrees share one leaderboard +
  ~240s cooldown → submissions collide; front-run or coordinate.**
  Trajectory 0.3277 → … → 0.9139 → 0.9194 → 0.9199 → 0.9216 → 0.9239.
  Ceiling (all 6 blocks 100% flip) ≈ 0.993. v8 is the best-of-each-block
  assembly: v5 M→N, recon `->G`, v7 higher-margin N→M, v5 moderate G→M,
  v6 aggressive G→N.
- **Golden-composer verdict (ids 1388, 1491): DEAD END.** Per-image selection by
  the white-box (L_A, Δ) proxy does NOT transfer — confirmed independently by the
  `cispa-task-2` agent's G→M sweep ("offline (L_A, Δ) does NOT predict real
  score"). min-MSE selection actively picks the weakest-margin/smallest-perturbation
  candidate → drops real flips. The `generated/` pools are proxy-overfit. Don't
  rebuild golden sets from offline signals; only leaderboard-validated blocks.
- **Submission cooldown ≈ 120 s** (undocumented but real — server returns
  "You submitted too recently, wait N seconds").
- **Per-block flip rates (est.):** M→N ~100%, M→G/N→G ~100%, N→M ~90%,
  G→M ~80%, G→N ~85%. The `G→` blocks are the residual gap and appear
  intrinsically capped (~82%) by the detector's autoencoder Stage-1 — which is
  the MGI paper's whole thesis (generated images are hard to disguise as real).
- The task is **evasion, not detection**: flip a hidden detector's verdict on
  1800 images across 6 directions (`M→N`, `M→G`, `N→M`, `N→G`, `G→M`, `G→N`,
  300 each), scored `DetectorScore × (1 − MSE)`, averaged over all 1800. Minimal,
  targeted perturbations beat aggressive ones.
- **All six blocks are now actively attacked:**
  - `->G` (M→G, N→G): **autoencoder reconstruction** `A(x)=decode(encode(x))`
    collapses Stage-1 `L_Rec`/`L_Q` → reads generated. q≈0.984, ~100% flip.
  - `N↔M` (M→N, N→M): **white-box RAR likelihood attack** on DCB Stage-2. The
    membership signal is the CFG-differenced CPD `Δ = logP_G(E(x)|c) −
    logP_G(E(x)|c_null)`, higher = member (confirmed vs PIAR/DCB). MSE-regularized
    straight-through PGD through the VQ codebook (soft-code embeddings into RAR,
    forward=hard/backward=soft) flips ~all 256 tokens with a ~0.003-MSE (q≈0.997)
    pixel change **without collapsing `L_Rec`** (~0.025, natural) so Stage 1 keeps
    reading them "real". M→N Δ +30→−110; N→M Δ −13→+37. **Conditioning class
    matters critically**: RAR-argmax matches the true class 95% for M but only
    **37% for N** (RAR isn't trained on non-members), so N→M must condition on a
    **discriminative classifier's** class (ConvNeXt-L) — that alone took N→M from
    ~42% → ~85% flip (v3→v4, +0.072).
  - `G→` (G→M, G→N): **Stage-1 + Stage-2 joint attack**. G sits on the decoder
    manifold (`L_A`≈2.2 vs natural ~4.6) so Stage 1 flags it generated. Raise
    `L_Rec`/`L_Q` (STE through decode) to push `L_A` above natural (~6.7) so
    Stage 1 reads "real"; set Δ: G→N drops Δ (→−13, non-member), G→M holds Δ
    member-high (G starts Δ≈100 → keep >threshold). q≈0.998–0.999.
- Public split 30% / private 70% (70% held-out subset sets final ranking).
  No submission cooldown/cap documented for task2.
- Open levers (remaining gap ≈0.085):
  1. **G→M / G→N (~82% → 95%).** Retune with classifier class + stronger Stage-1
     margin (in flight as v5).
  2. **Residual N→M (~85%) / M→N** — diminishing returns.

## Submission history

| # | id | date (local) | file | what it is | public score | Δ vs best |
|---|----|--------------|------|------------|--------------|-----------|
| 1 | 69 | 2026-07-02 | `submission/submission.npz` (via `reconstruct_to_g.py`) | RAR/MaskGIT-VQGAN reconstruction on the two `->G` blocks; other four blocks as-is | **0.3277** | — (first) |
| 2 | 362 | 2026-07-02 | `submission/submission_v2.npz` (via `attack/modal_attack.py`) | `->G` recon (unchanged) + **white-box RAR likelihood attack on N↔M** (M→N, N→M); G→ as-is | **0.564** | +0.233 |
| 3 | 460 | 2026-07-02 | `submission/submission_v3.npz` | + **G→M, G→N joint Stage-1+Stage-2 attack** (raise `L_A` to natural, set Δ). All 6 blocks attacked | **0.8357** | +0.272 |
| 4 | 590 | 2026-07-02 | `submission/submission_v4.npz` | N→M re-conditioned on **discriminative classifier** true class (RAR-argmax only 37% right on non-members) | **0.9076** | +0.072 |
| 5 | 676 | 2026-07-02 | `submission/submission_v5.npz` | G→M/G→N re-run with classifier class + tuned Stage-1 margin | **0.9093** | +0.0017 |
| 6 | 762 | 2026-07-02 | `submission/submission_v6.npz` | aggressive Stage-1 push on both G→ blocks | 0.8918 | −0.0175 (not best) |
| 7 | 833 | 2026-07-02 | `submission/submission_v7.npz` | v5 + higher-Δ-margin N→M (spliced) | **0.9127** | +0.0034 |
| 8 | 845 | 2026-07-02 | `submission/submission_v8.npz` | v7 + aggressive G→N spliced in (best-of-each-block) | **0.9139** | +0.0012 |
| 9 | 1388 | 2026-07-03 | `compose/out/golden_safe.npz` | golden composer: per-image min-MSE among white-box-`flip` candidates (M→N + N→M from teammates' `generated/` pools), spliced over v8 | 0.8262 | **−0.093 (regressed)** |
| 10 | 1491 | 2026-07-03 | `compose/out/golden_v7v8.npz` | per-image lowest-MSE of v7+v8 (differs only in G→N: reverts 283 slots to v7's lower-MSE block) | 0.9127 | −0.0067 (= v7 exactly; min-MSE dropped G→N flips) |

## Detail entries

### 2026-07-03 — id 1388: golden-set composer REGRESSED to 0.8262 (−0.093)

First test of the per-image "golden set" composer (`task2/compose/`). Took the
teammates' `generated/` candidate pools (6 white-box-scored variants per image
for M→N, N→M, G→M) and, per slot, spliced the **lowest-MSE candidate whose
white-box `flip` bool was true** over the v8 baseline. `golden_safe` (M→N + N→M
upgrades only, G→M held) scored **0.8262 vs standing best 0.9194 (−0.093)**.

**Verified NOT a bug:** the spliced images have *lower* MSE than v8 (q 0.999 vs
0.994–0.997) and correct source alignment. The entire loss is **flip
non-transfer** — the candidates flip the white-box RAR Δ but not the hidden
detector, and we *replaced v8's validated-transferring flips* with them.

**Root cause (the core lesson): the white-box `flip` proxy does not transfer for
these candidates, and per-image min-MSE selection actively makes it worse.**
- v8's M→N/N→M blocks were leaderboard-validated (the 0.564→0.919 climb). The
  `generated/` candidates were tuned to the white-box Δ *only*, never validated
  live → they overfit the proxy.
- **min-MSE = min-perturbation = min real-detector margin.** Among proxy-flips we
  picked the smallest change, i.e. the candidate *least* likely to cross the real
  boundary. On N→M the picks averaged Δ-margin 20.8 vs 36.9 available; 21% were
  the single weakest-margin flip.
- **Stage-1 leak:** ~37% of picks sit at L_Rec < 0.015 (natural ≈0.025), so the
  real detector's autoencoder likely reads them as *generated* (G), not the
  target "real" class → M→N/N→M silently fails.

**Consequence for the composer:** blindly replacing v8's validated slots with
proxy-only-validated candidates destroys working flips. Any candidate must be
shown to beat v8 *on the real detector* (block-level ablation) before replacing —
the white-box P_flip alone is not a sufficient gate for these pools.

### 2026-07-02 — ids 676–845: fine-tuning to 0.9139, and the G→M ceiling

Diminishing-returns phase; each block isolated by splicing into the prior best.
- **676 (0.9093):** G→ with classifier class + tuned Stage-1 — marginal (+0.0017),
  so `G→` is *not* class-limited (unlike N→M).
- **762 (0.8918, rejected):** aggressive Stage-1 push. Helped G→N (aligned) but
  **crashed G→M** — raising `L_A` off-manifold drags Δ down through the member
  threshold (the L_A↔Δ conflict). Net negative.
- **833 (0.9127):** higher-Δ-margin N→M (Δ→~42 vs ~37), +0.0034.
- **845 (0.9139):** aggressive G→N spliced into 833 (+0.0012). Best assembly.
- **Tried and failed — token-preserving G→M:** move pixels to raise `L_Rec`
  while holding tokens at `t0` (so Δ stays ~100). Doesn't work: the encoder is so
  sensitive that even a tiny pixel move flips ~65% of tokens, so tokens can't be
  held and Δ collapses anyway. **Conclusion: G→M is intrinsically ~80%-capped**
  by the autoencoder Stage-1 — you cannot make a decoder output read as
  off-manifold ("real") without perturbing its tokens enough to lose the
  member-high likelihood. This is precisely the MGI paper's core claim.

### 2026-07-02 — id 590: N→M conditioned on the true (classifier) class, public 0.9076

Score decomposition of id 460 showed N↔M was only ~71% combined; since M→N
overshoots (class-agnostic, ~100%), **N→M alone was only ~42%**. Root cause
found by comparing conditioning classes: **RAR's generative argmax `c*` matches
a discriminative classifier's class 94.7% for M and 90% for G, but only 37.3%
for N** — RAR wasn't trained on non-members so its likelihood-argmax is
unreliable for them, and 37% ≈ the 42% N→M flip rate (N→M flipped exactly where
`c*` happened to be right). Fix: predict the true visual class with a
ConvNeXt-L ImageNet classifier (`predict_classes_clf`) and condition the N→M
attack on it (`attack_block --clf 1`). A top-3 **mean**-Δ objective was tried
first and failed (−9→−4: averaging over classes is too diffuse — membership is
per-class). Result: N→M ~42% → ~85%, **0.8357 → 0.9076 (+0.072)**.

### 2026-07-02 — id 460: G→M and G→N joint Stage-1+Stage-2 attack, public 0.8357

Added the two `G→` blocks (previously as-is, ~0). G images are RAR generations:
they sit on the decoder manifold, so Stage-1 `L_A = ρ_Rec·L_Q` ≈ 2.2 vs natural
~4.6 → flagged generated. Calibrated per-class Stage-1 signals
(`calibrate_stage1`), then a joint attack: STE through the decoder raises
`L_Rec`/`L_Q` so `L_A` exceeds natural (~6.7 → Stage 1 reads "real"), while the
Stage-2 Δ term sets membership. Key asymmetry discovered: **G→N is easy**
(raising `L_A` off-manifold naturally *lowers* Δ → both goals align, Δ→−13);
**G→M conflicts** (off-manifold pushes Δ down, but member needs Δ high) — solved
with a small perturbation (G starts Δ≈100, huge headroom) and a Δ-hold penalty,
landing Δ≈38 at q≈0.999. Both ~82% flip. **0.564 → 0.8357 (+0.272)**.

### 2026-07-02 — id 362: white-box RAR likelihood attack on N↔M, public 0.564

Kept the winning `->G` recon blocks; added a real attack on the two "real↔real"
directions (M→N, N→M), which live entirely in DCB **Stage 2** (membership).
Because we have **white-box RAR** we attack the *actual* Stage-2 signal, not a
surrogate.

- **Signal (confirmed vs PIAR ICML'25 + DCB):** membership = CFG-differenced token
  log-likelihood `Δ = logP_G(E(x)|c) − logP_G(E(x)|c_null)`, higher = member.
- **Offline calibration** (all 900 labelled imgs, RAR-argmax class `c*`):
  M median Δ=28.9, N median Δ=−1.4, G median Δ=100.3; M/N threshold ≈13.8, and at
  baseline 100% of M / 97% of N already sit on the correct side — a strong,
  separable signal we can measure without spending submissions.
- **Attack:** MSE-regularized straight-through PGD in pixel space. VQ tokenization
  is non-differentiable, so RAR consumes soft-code-weighted token embeddings
  (`soft @ rar.embeddings[:1024]`, forward=hard/backward=soft), letting gradients
  flow pixels→encoder→codebook→RAR→Δ. Verified **bit-exact** (`max|Δlogits|=0`)
  against RAR's native `forward_fn`.
- **Result offline:** N→M Δ ≈ −2 → **+35** (past member median), M→N Δ ≈ +30 →
  **−110**; both at **q≈0.997** (normMSE 0.003) with `L_Rec` held at ~0.025
  (natural), so Stage 1 keeps calling them "real" and they default to M/N.
- **Public 0.564** (prev best 0.3314, +0.233). The `->G` blocks contribute ~0.33;
  N↔M added ~0.23 of the ~0.33 possible → **~70% of the N↔M gain transferred**.
  M→N (huge overshoot) likely near-100%; **N→M is the weaker half** (partial),
  most plausibly RAR-argmax `c*` ≠ the detector's ground-truth class on some imgs.
- **Repro:** `attack/modal_attack.py` on Modal (H200/B200). One-time `c*` via
  `predict_classes`; `calibrate`; `attack_block --direction up/down`;
  `reconstruct_g`; `assemble`. Weights in Modal volume `mgi-weights`.

### 2026-07-02 — id 69: reconstruct M/N through the tokenizer for `->G`, public 0.3277

First submission. For the two "become generated" directions — M→G (ids
0300–0599) and N→G (ids 0900–1199) — each source image is replaced with its
MaskGIT-VQGAN autoencoder reconstruction `A(x) = decode(encode(x))`. A
reconstruction sits on the decoder manifold and the VQ codebook grid,
collapsing the detector's `L_Rec` (reconstruction) and `L_Q` (quantization)
"generated" signals. All four other blocks were submitted **as-is** (original
source images) to isolate the effect.

**Local signals** (`reconstruct_to_g.py` sanity check, n=64):
- `L_Rec`: original 0.0157 → reconstruction 0.0067 (×2.3 lower)
- `L_Q`:   original ~1.98  → reconstruction ~1.32  (×1.5 lower)
- Quality cost MSE(recon, original) ≈ 0.0157 normalized → **1 − MSE ≈ 0.984** per image.

**Result: public-split score 0.3277.** The two `->G` blocks are 600/1800 images
at ~0.984 quality → theoretical max ≈ 0.328 if every reconstruction flips.
Scoring 0.3277 means **~100% of the reconstructed M/N images flipped to G on the
real hidden detector**, and the four as-is blocks contributed ~0 (no flip),
exactly as designed. The paper's autoencoder-signal hypothesis holds against the
live detector.

**Reproduce.**
- Weights: `dataset/model/maskgit-vqgan-imagenet-f16-256.bin` (via `download_models.sh`).
- Tokenizer code: `vendor/1d-tokenizer` (clone of `bytedance/1d-tokenizer`) +
  `vendor/pydeps` (`omegaconf`, `einops` via `uv pip install --target`). Both git-ignored.
- Env: owner's MGI venv `/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv` (torch 2.12+cu130).
- Build: `sbatch main.sh` (dc-gpu; ~1 min) → `submission/submission.npz` (272 MB).
- Submit: `python submit.py submission/submission.npz`.

## Lessons learned

- **The autoencoder-reconstruction attack on `->G` is real and transfers.**
  Replacing a source image with its MaskGIT-VQGAN reconstruction flips ~100% of
  M/N→G images on the *hidden* detector, not just our surrogate. The paper's
  reconstruction/quantization "generated" signals are the detector's actual
  handle, and we can put an image squarely on the decoder manifold cheaply.
- **Reconstruction is nearly free on quality.** MSE(recon, original) ≈ 0.0157 →
  quality ≈ 0.984, so the `->G` blocks pay almost nothing for a full flip.
- **Isolate effects by submitting the rest as-is.** Sending the four other
  blocks unmodified made id 69 a clean measurement: the score exactly matches
  the `->G`-only theoretical max, proving the flip rate and that the as-is
  blocks contribute ~0.
- **Score decomposes by block.** With 6 blocks of 300 images each, every block
  contributes up to 300/1800 ≈ 0.167 × its (flip × quality). Use this to budget
  which direction to attack next.

## Ruled out

- *(nothing conclusively ruled out yet — only one submission so far.)*

## Open / untried

- The four remaining blocks (M→N, N→M, G→M, G→N) still score ~0. Biggest
  untapped gains: the `->M` directions (N→M, G→M) and G→N — but these need a
  working membership surrogate to attack, which is the unproven half of the
  problem (the M-vs-N signal in our own surrogate was fit on the same images and
  is optimistic).
- If reconstruction MSE ever matters: blend original+reconstruction, or small-
  budget PGD toward the reconstruction, to push `1 − MSE` above 0.984.
