"""
Task 1 - carbon_copy level   (faithful reproduction of MGI / DCB)
=================================================================
Numpy-toy reproduction of the paper's real method, "Data Circuit Breaker"
(DCB), for the MGI task (Member-vs-Generated Inference). See
../paper/summary.md (confidence HIGH, rewritten from the actual PDF).

The paper's insight: classic MIA and attribution methods only look at the
latent generator's likelihood, on which a model's OWN generated samples score
just as high as true members -> both literatures confuse "generated" with
"member". DCB fixes this by additionally exploiting the AUTOENCODER
A = D o E: generated images carry reconstruction/quantization artifacts that
natural images do not. DCB is a three-stage cascade:

  Stage 1 - autoencoder filter (generated vs non-generated), score
    L_A(x) = rho_Rec(x) * L_Q(x), where
      L_Rec(x)   = MSE(x, A(x))                                  (Eq. recon)
      rho_Rec(x) = L_Rec(x) / MSE(A(x), A(A(x)))                 (double recon)
      L_Q(x)     = MSE(E(x), dequant(quant(E(x))))              (VQ round-trip)
  Stage 2 - standard membership inference on the non-generated remainder
    (loss-threshold / CPD-style score), member vs non-member.
  Stage 3 - cross-generator attribution ("data circuits"): 2-D feature
    phi(x) = (-L_Rec under G1, -L_Rec under G2) as log-likelihood proxies,
    fit a class-conditional Gaussian (cheap KDE stand-in) per generator from a
    reference set, attribute held-out samples by density comparison.

This is a toy-scale numpy simulation that reproduces the paper's MECHANISM and
statistics (Tables 2-4 structure), not a call into real diffusion/IAR weights.
Toy "images" are synthetic vectors; the autoencoder is a random linear
encoder/decoder; GENERATED samples are drawn on the decoder manifold so they
are, by design, easier to reconstruct -- exactly the effect DCB detects.

Run:  python3 mgi_pipeline.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)

DIM = 32       # toy "image" dimension
LATENT = 8     # latent dim of the autoencoder
K = 6          # VQ codebook levels per latent dimension


# --------------------------------------------------------------- autoencoder
def make_autoencoder(dim=DIM, latent=LATENT, rng=RNG):
    """A = D o E. A real autoencoder is *trained* so that A restricted to its
    own manifold is near-identity. We mimic that: pick a random decoder D
    (latent -> image) and set the encoder E = pinv(D) (its left inverse), so
    E o D = I_latent and D o E is the orthogonal projector onto range(D).

    Consequences that reproduce the paper's real effect:
      - natural images have a component OFF range(D): A(x) != x, L_Rec large.
      - a generated x = D(z) lies exactly IN range(D): A(x) = x, L_Rec ~ 0.
    That gap is exactly the reconstruction artifact DCB exploits.
    """
    D = rng.normal(size=(latent, dim)) / np.sqrt(latent)
    E = np.linalg.pinv(D)                      # (dim, latent), E o D = I
    return E, D


# A mild, invertible-ish saturating nonlinearity applied inside the decoder so
# A = D o E is NOT an exact linear idempotent projector (which would make the
# double-recon baseline MSE(A(x), A(A(x))) collapse to 0). This mirrors a real
# trained AE whose double reconstruction is small-but-finite. GAMMA small ->
# generated samples (built on the manifold, below) still reconstruct near-
# perfectly, natural ones do not.
GAMMA = 0.15


def _nl(v):
    return v + GAMMA * np.tanh(v)


def encode(X, E):
    return X @ E


def decode(Z, D):
    return _nl(Z) @ D


def autoenc(X, E, D):
    return decode(encode(X, E), D)


# ------------------------------------------------------------------ VQ layer
def vq_roundtrip(Z, lo, hi, k=K):
    """Quantize each latent coordinate to the nearest of k grid levels in
    [lo, hi], then dequantize. Returns the reconstructed (dequantized) Z."""
    levels = np.linspace(lo, hi, k)                       # (k,) codebook
    # nearest level per entry
    idx = np.abs(Z[..., None] - levels).argmin(axis=-1)  # (..., ) indices
    return levels[idx]


# ------------------------------------------------------------- DCB signals
def l_rec(X, E, D):
    """L_Rec(x) = MSE(x, A(x)) per sample."""
    R = autoenc(X, E, D)
    return ((X - R) ** 2).mean(axis=1)


def rho_rec(X, E, D):
    """Double-reconstruction ratio: L_Rec(x) / MSE(A(x), A(A(x)))."""
    A1 = autoenc(X, E, D)
    A2 = autoenc(A1, E, D)
    num = ((X - A1) ** 2).mean(axis=1)
    den = ((A1 - A2) ** 2).mean(axis=1) + 1e-12
    return num / den


def l_q(X, E, lo, hi, k=K):
    """L_Q(x) = MSE(E(x), dequant(quant(E(x))))."""
    Z = encode(X, E)
    Zq = vq_roundtrip(Z, lo, hi, k)
    return ((Z - Zq) ** 2).mean(axis=1)


def l_a(X, E, D, lo, hi, k=K):
    """Combined autoencoder attribution score L_A = rho_Rec * L_Q.

    HIGH L_A => looks natural (real member/non-member); LOW L_A => generated,
    because generated samples sit on the decoder manifold (small L_Rec) and on
    the codebook grid (small L_Q)."""
    return rho_rec(X, E, D) * l_q(X, E, lo, hi, k)


# ------------------------------------------------------------------- metrics
def auc(scores, labels):
    """Rank-based AUC: P(random positive outranks random negative)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# --------------------------------------------------------------------- data
def sample_natural(n, dim=DIM, rng=RNG):
    """Natural 'images': generic gaussian vectors, off the decoder manifold."""
    return rng.normal(size=(n, dim))


def sample_generated(n, E, D, lo, hi, k=K, rng=RNG):
    """Generated samples: draw a latent z, snap it to the VQ codebook grid,
    then decode x = D(z). By construction x lies exactly on the decoder
    manifold AND its latent lands on the codebook -> small L_Rec and L_Q,
    mirroring the paper's real generation artifact."""
    z = rng.uniform(lo, hi, size=(n, LATENT))
    z = vq_roundtrip(z, lo, hi, k)          # generated latents sit on the grid
    return decode(z, D)


# --------------------------------------------------------- toy target model
def train_target(members, rng=RNG):
    """Toy 'target model': an overparameterized reconstructor fit to MEMBERS
    only. We lift each member into a wide random feature space and least-
    squares-fit reconstruction of the members there; with more features than
    members the fit interpolates the training set (low member loss) but does
    not generalize to unseen non-members (higher loss) -> membership leaks via
    reconstruction loss, a stand-in for the paper's CPD score."""
    n, dim = members.shape
    Wf = rng.normal(size=(dim, 4 * n)) / np.sqrt(dim)   # fixed random features
    Phi = np.tanh(members @ Wf)                         # (n, 4n) overparam
    # ridge (tiny) so members are near-interpolated, non-members are not
    G = Phi.T @ Phi + 1e-3 * np.eye(Phi.shape[1])
    Wout = np.linalg.solve(G, Phi.T @ members)          # (4n, dim)
    return Wf, Wout


def target_loss(X, model):
    Wf, Wout = model
    R = np.tanh(X @ Wf) @ Wout
    return ((X - R) ** 2).mean(axis=1)


# --------------------------------------------------------- Stage 3 densities
def gaussian_fit(F):
    """Fit a diagonal-free full-covariance Gaussian (cheap KDE stand-in)."""
    mu = F.mean(axis=0)
    cov = np.cov(F.T) + 1e-6 * np.eye(F.shape[1])
    return mu, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]


def gaussian_logpdf(F, fit):
    mu, prec, logdet = fit
    d = F - mu
    quad = np.einsum("ij,jk,ik->i", d, prec, d)
    return -0.5 * (quad + logdet + F.shape[1] * np.log(2 * np.pi))


# ============================================================= the cascade
def main():
    n = 600
    E, D = make_autoencoder()

    # calibrate VQ grid from the encoder's natural latent range
    cal = encode(sample_natural(2000, rng=RNG), E)
    lo, hi = np.quantile(cal, 0.02), np.quantile(cal, 0.98)

    members = sample_natural(n)                       # N_M (true training)
    nonmembers = sample_natural(n)                    # N_N (held-out, unseen)
    generated = sample_generated(n, E, D, lo, hi)     # G  (model outputs)

    # ------------------------------------------------ Stage 1: AE filter
    la_mem = l_a(members, E, D, lo, hi)
    la_non = l_a(nonmembers, E, D, lo, hi)
    la_gen = l_a(generated, E, D, lo, hi)

    natural = np.concatenate([la_mem, la_non])
    # generated should score LOW -> use -L_A as the "is generated" score
    s1 = np.concatenate([-la_gen, -natural])
    y1 = np.concatenate([np.ones(n), np.zeros(2 * n)])
    auc1 = auc(s1, y1)

    # threshold at a low-FPR operating point over the natural distribution
    thr = np.quantile(natural, 0.05)
    flagged_gen = la_gen < thr                        # correctly caught
    kept_mem = members[la_mem >= thr]                 # survive to Stage 2
    kept_non = nonmembers[la_non >= thr]
    tpr_gen = flagged_gen.mean()
    kept_natural_frac = (kept_mem.shape[0] + kept_non.shape[0]) / (2 * n)

    # ------------------------------------------ Stage 2: MIA on remainder
    W = train_target(kept_mem)
    loss_mem = target_loss(kept_mem, W)
    loss_non = target_loss(kept_non, W)
    s2 = np.concatenate([-loss_mem, -loss_non])       # members: lower loss
    y2 = np.concatenate([np.ones(len(kept_mem)), np.zeros(len(kept_non))])
    auc2 = auc(s2, y2)

    # -------------------------- Stage 3: cross-generator attribution
    E2, D2 = make_autoencoder(rng=RNG)                # second generator G2
    cal2 = encode(sample_natural(2000, rng=RNG), E2)
    lo2, hi2 = np.quantile(cal2, 0.02), np.quantile(cal2, 0.98)

    def phi(X):
        # 2-D feature: log-likelihood proxy under each generator's own AE
        return np.stack([-l_rec(X, E, D), -l_rec(X, E2, D2)], axis=1)

    ref1 = sample_generated(300, E, D, lo, hi)        # reference from G1
    ref2 = sample_generated(300, E2, D2, lo2, hi2)    # reference from G2
    fit1 = gaussian_fit(phi(ref1))
    fit2 = gaussian_fit(phi(ref2))

    test1 = sample_generated(300, E, D, lo, hi)       # held-out G1
    test2 = sample_generated(300, E2, D2, lo2, hi2)   # held-out G2
    Ftest = phi(np.concatenate([test1, test2]))
    pred_g1 = gaussian_logpdf(Ftest, fit1) > gaussian_logpdf(Ftest, fit2)
    truth_g1 = np.concatenate([np.ones(300, bool), np.zeros(300, bool)])
    attr_acc = (pred_g1 == truth_g1).mean()

    # --------------------------------------------------------- report
    print("=" * 62)
    print(" DCB (Data Circuit Breaker) - toy numpy reproduction of MGI")
    print("=" * 62)
    print(f" toy setup: dim={DIM}, latent={LATENT}, VQ levels K={K}, n={n}/class")
    print()
    print(" Stage 1 - autoencoder filter  (L_A = rho_Rec * L_Q)")
    print(f"   mean L_A  members      : {la_mem.mean():.4f}")
    print(f"   mean L_A  non-members  : {la_non.mean():.4f}")
    print(f"   mean L_A  GENERATED    : {la_gen.mean():.4f}   (<- low: on manifold)")
    print(f"   AUC generated vs natural : {auc1:.3f}")
    print(f"   TPR generated flagged    : {tpr_gen:.3f} @ ~5% FPR on natural")
    print(f"   natural kept for Stage 2 : {kept_natural_frac:.3f}")
    print()
    print(" Stage 2 - MIA on non-generated remainder  (member vs non-member)")
    print(f"   mean loss members      : {loss_mem.mean():.3e}")
    print(f"   mean loss non-members  : {loss_non.mean():.3e}")
    print(f"   membership AUC           : {auc2:.3f}")
    print()
    print(" Stage 3 - cross-generator attribution  (data circuits: G1 vs G2)")
    print(f"   phi = (-L_Rec|G1, -L_Rec|G2), class-cond. Gaussian densities")
    print(f"   attribution accuracy     : {attr_acc:.3f}")
    print("=" * 62)
    print(" Summary (analogous to paper Tables 2-4, toy-scale numbers):")
    print(f"   Table 2/3  Stage1 gen-vs-natural AUC : {auc1:.3f}")
    print(f"   Table 2/3  Stage2 member-vs-nonmem   : {auc2:.3f}")
    print(f"   Table 4    Stage3 G1-vs-G2 attrib acc: {attr_acc:.3f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
