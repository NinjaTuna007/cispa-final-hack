# Task 1 — MGI: Member vs Generated Inference

> **Authors** Bihe Zhao, Michel Meintz, Juangui Xu, Franziska Boenisch, Adam
> Dziedzic · CISPA Helmholtz Center for Information Security · **Venue** ECCV
> 2026 · **PDF** `paper/MGI_member_vs_generated_inference.pdf`
>
> **Confidence: HIGH.** Rewritten from the actual paper (pages 1–19, including
> tables/figures/appendix start). Read directly, not inferred from the title.

---

## One-sentence essence

Standard membership inference and image-attribution methods both score a
sample by how strongly the model "remembers" it — but a generative model's
*own outputs* score just as high on that same signal, so once you ask "is this
a training member **or** something the model generated?" (instead of the easy
"member or held-out data?"), every prior method collapses; the fix is to stop
trusting only the latent generator's likelihood and additionally exploit the
**autoencoder's** reconstruction/quantization artifacts, which generated
images reliably carry and natural images don't.

## The new task: MGI

Given a sample **x** and a target generative model $\mathcal{M} = \langle
\mathcal{E}, \mathcal{D}, \mathcal{G}\rangle$ (encoder, decoder, latent
generator), decide whether **x** is:
- a true **training member** $N_M$,
- a natural **non-member** $N_N$ (held-out, same distribution), or
- a **generated** sample $G$ produced by $\mathcal{M}$ itself.

This is strictly harder than classic MIA (member vs. non-member) because $G$
is optimized under the *same* latent distribution as $N_M$, so likelihood-based
scores for members and generations overlap heavily (Fig. 2 in the paper).

**Model-derivative setting.** Because generated images are widely scraped and
reused, MGI is extended to *chains* of models: $\mathcal{M}_1$'s generated
images $G$ may be used to train $\mathcal{M}_2$ as new "members" $G_M \subset
G$ (the rest, $G_N$, stay non-members), and $\mathcal{M}_2$'s own generations
$G'$ create a further generation. The task becomes distinguishing $N_M, N_N,
G_M, G_N, G'$ from each other — i.e., tracing **data circuits** across model
versions, which relates directly to model-collapse risk.

## Why existing methods fail

- **MIA methods** (PIAR for IARs, CLiD for diffusion models, ICAS) score a
  sample via the **conditional probability discrepancy (CPD)**
  $$\Delta(\mathcal{M}, \mathbf{x}, \mathbf{c}) = \log P_\mathcal{M}(\mathbf{x}\mid\mathbf{c}) - \log P_\mathcal{M}(\mathbf{x}) \approx \log P_\mathcal{G}(\mathcal{E}(\mathbf{x})\mid\mathbf{c}) - \log P_\mathcal{G}(\mathcal{E}(\mathbf{x})).$$
  Generated images are, by construction, *also* optimized to score highly
  under this same $\mathcal{G}$, so $\Delta(\cdot)$ is elevated for both real
  members and the model's own outputs — MIAs end up **misclassifying
  generated samples as members**.
- **Attribution methods** (PRADA) assume generated samples get the *highest*
  score, followed by members, then non-members — but this breaks down
  symmetrically, causing true members to be **misclassified as generated**.
- Both failures share one root cause: they only look at the **latent
  generator** $\mathcal{G}$ and treat the **autoencoder** $\mathcal{A} =
  \mathcal{D}\circ\mathcal{E}$ as a transparent pass-through, discarding
  signal it actually encodes.

## The method: Data Circuit Breaker (DCB)

DCB is a **three-stage cascade** that adds autoencoder-based signals on top of
the standard latent-generator MIA:

**Signal 1 — reconstruction self-consistency.**
$$\mathcal{L}_{\text{Rec}}(\mathbf{x}) = \text{MSE}(\mathbf{x}, \mathcal{A}(\mathbf{x})), \qquad \rho_{\text{Rec}}(\mathbf{x}) = \frac{\mathcal{L}_{\text{Rec}}(\mathbf{x})}{\text{MSE}(\mathcal{A}(\mathbf{x}), \mathcal{A}(\mathcal{A}(\mathbf{x})))}$$
(the denominator is a per-image "double reconstruction" baseline that
normalizes how well-aligned an image already is with the autoencoder's
manifold).

**Signal 2 — VQ quantization error** (IARs only, whose autoencoder is a
VQ-VAE):
$$\mathcal{L}_Q(\mathbf{x}) = \text{MSE}\big(\mathcal{E}(\mathbf{x}),\ \mathcal{Q}^{-1}\circ\mathcal{Q}\circ\mathcal{E}(\mathbf{x})\big).$$
Images synthesized by a given IAR incur systematically **smaller** $\mathcal{L}_Q$
under that model's own VQ-VAE than natural images or images from other models,
because they were produced *through* that exact discrete codebook.

**Combined autoencoder attribution score:**
$$\mathcal{L}_\mathcal{A}(\mathbf{x}) = \begin{cases}\rho_{\text{Rec}}(\mathbf{x})\cdot\mathcal{L}_Q(\mathbf{x}) & \text{IAR / VQ-VAE}\\ \rho_{\text{Rec}}(\mathbf{x}) & \text{DM / VAE}\end{cases}$$

**Cascade:**
1. **Stage 1 — Autoencoder filtering (generated vs. non-generated).** Threshold
   $\mathcal{L}_\mathcal{A}(\mathbf{x})$ to split off likely-generated samples,
   *before* touching membership at all.
2. **Stage 2 — Membership inference on the remainder.** On what Stage 1 judged
   non-generated, run a standard MIA-style score ($\Delta(\cdot)$ / ICAS) —
   this now safely operates only on member-vs-non-member data, its actual
   design assumption.
3. **Stage 3 — Cross-generator attribution (data circuits).** For the
   model-derivative setting, form a 2-D feature per sample from **two**
   candidate generators $\mathcal{G}_1, \mathcal{G}_2$:
   $$\phi(\mathbf{x}, \mathbf{c}) = \big(\log P_{\mathcal{G}_1}(\mathcal{E}(\mathbf{x})\mid\mathbf{c}),\ \log P_{\mathcal{G}_2}(\mathcal{E}(\mathbf{x})\mid\mathbf{c})\big),$$
   fit class-conditional KDE densities over $\phi$ from reference sets drawn
   from each generator ($\hat p_G(\phi)$, $\hat p_{G'}(\phi)$, Eqs. 8–9 in the
   paper), and attribute by likelihood comparison. This resolves *which*
   model in a chain actually produced a sample, even when raw CPD values
   overlap.

Optionally, for IARs, the encoder can be fine-tuned post hoc to better invert
the decoder ($\mathcal{L}_{\text{Inv}} = \text{MSE}(\hat{\mathcal{E}}\circ\mathcal{D}(\mathbf{z}), \mathbf{z})$),
improving $\mathcal{L}_\mathcal{A}$'s stability without touching the decoder.

## Key results

- **Direct training setting** (Tables 2–3): DCB reaches **87–99% TPR@1%FPR**
  overall on IARs (VAR, RAR, LlamaGen) and DMs (SD1.4/2.1), vs. 36–78% for the
  best baseline (PRADA/ICAS) — the biggest gap is on $N_M$ vs. $G$, where
  baselines are essentially at chance (e.g., 0.0–9.3% for PIAR/PRADA on
  LlamaGen) while DCB hits **100.0%**.
- **Model-derivative setting** (Table 4): DCB stays ≥94% TPR@1%FPR across all
  five-way comparisons ($N_M/G_M, N_M/G_N, N_M/G', N_N/G_M, N_N/G_N, N_N/G',$
  and attribution *among* generated sets $G_M/G_N, G_M/G', G_N/G'$), where
  baselines collapse on the "among generated" columns (e.g., PRADA 0.1% on
  $G_M/G'$ for VAR vs. DCB's 100.0%).
- **Memorization robustness**: on 169 verbatim-memorized RAR-XXL training
  images vs. their near-duplicate regenerations (SSCD similarity > 0.7), DCB
  gets **97.5 AUC / 93.5% TPR@5%FPR** vs. ≤61.8 AUC / 3.0% for the best
  baseline — it separates images that are visually almost identical because
  the *encode-decode pipeline itself* leaves imperceptible generation
  artifacts.
- **Robust even to strong MIAs** with shadow models (LiRA, RMIA, Table 5) and
  to a strong adaptive attack directly optimizing to fool $\mathcal{L}_Q$
  (Table 6: 68.7% w/o augmentation → 97.4% TPR@1%FPR with augmented encoder
  fine-tuning).
- Generalizes cross-architecture (DM→IAR, different IAR families, Table 7),
  works with BLIP2/LLaVA-estimated prompts instead of ground truth, and works
  in a **gray-box** setting (loss + generator outputs only, no fine-tuning).
- Cost: only **1.16–1.71×** the runtime of a single MIA (Table A12) — DCB is
  an offline-audit tool, not real-time.

## Why it matters

- Modern generative-model audits/attacks implicitly assume "member vs.
  non-member" is the only question; MGI shows the model's *own outputs* are a
  third, adversarially confusable class that both MIA and attribution
  literatures ignore.
- The autoencoder — normally treated as a fixed, uninteresting front-end — is
  actually where the exploitable signal lives for this task.
- This has direct implications for **model-collapse** and **provenance**: as
  more of the internet is AI-generated and reused for training later models,
  being able to reliably trace "was this a real training example, or did some
  ancestor model just generate it" is a prerequisite for auditing recursive
  training pipelines.

## Reproduction map (this task's folders)

| Level | File | What it shows | Status |
|---|---|---|---|
| `brain_dead` | `loss_threshold_mi.py` | classic loss-threshold MI baseline | ✅ runs (AUC ~0.75) — this is exactly the kind of likelihood-only baseline (§4) that the paper shows **breaks** once generated samples are introduced; docstring explains why loss-only MI fails on MGI |
| `middle_ground` | `lira_scaffold.py` | calibrated LiRA-style shadow-model MI | ✅ runs (AUC ~0.64) — matches the paper's §6.4 "strong MIA" baseline (LiRA/RMIA), which they show *also* fails on MGI even with shadow models |
| `carbon_copy` | `mgi_pipeline.py` | real 3-stage DCB cascade (numpy toy) | ✅ **faithful DCB reproduction.** Implements $\mathcal{L}_{\text{Rec}}$, the double-recon ratio $\rho_{\text{Rec}}$, VQ round-trip $\mathcal{L}_Q$, and combined $\mathcal{L}_\mathcal{A}=\rho_{\text{Rec}}\cdot\mathcal{L}_Q$ (all matching the equations above), plus the genuine cascade: (1) Stage 1 $\mathcal{L}_\mathcal{A}$ autoencoder filter (gen-vs-natural), (2) Stage 2 MIA run only on Stage-1 survivors (member-vs-non-member), (3) Stage 3 cross-generator density attribution (G1-vs-G2). Runs clean with non-degenerate per-stage metrics |

**`carbon_copy` implementation notes:** it simulates a small autoencoder
(linear encoder/decoder + a discretization step for the VQ analogue) to show
the DCB *mechanism* without real diffusion/IAR weights. Disclosed proxies
appropriate to a weight-free toy: Gaussian density instead of KDE in Stage 3,
a reconstruction-error proxy instead of latent-generator log-likelihood, and
idealized separable toy data (metrics can hit 1.000). The score direction
matches the paper — generated samples score **low** on $\mathcal{L}_\mathcal{A}$/$\mathcal{L}_Q$
because they sit on the decoder manifold and codebook.
