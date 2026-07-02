"""
Task 1 - pr0gamer level   (ORIGINAL RESEARCH EXTENSION -- not a reproduction)
=============================================================================
Rich-key routing: N-ary categorical key routing for TextSeal watermarks.

This is NEW work that GENERALIZES TextSeal's own dual-key routing mechanism
(Sander et al., TextSeal; see ../paper/summary.md and
../paper/textseal_for_dummies.md). It is NOT a reproduction of the paper -- the
paper only ever routes between TWO keys with a Bernoulli(alpha) coin. Here we
route between N keys k_1..k_N with an arbitrary categorical mixing distribution
pi_1..pi_N (sum pi_j = 1), and derive/verify what that does to detection power
and to output diversity. See this folder's README.md for the full writeup and
the honest open question. It builds on the faithful reproduction in
../carbon_copy/distillation_radioactivity.py and reuses its house style
(local Gumbel-max PRF primitives, entropy-weighted moment-matched Gamma
calibration, scipy-with-numpy-fallback).

A note on "continuous priors": the PRF hashes INTEGERS (context + integer key),
so a genuinely continuous key prior is IMPOSSIBLE. Any "continuous" variant here
is HONESTLY just a fine discretization over many integer keys (e.g. K=256). We
do not claim true continuity.

--------------------------------------------------------------------------------
GROUND-TRUTH MATH (derived + verified by hand; transcribed here, not re-derived)
--------------------------------------------------------------------------------
Generation: at each step draw key index j ~ Categorical(pi), then run ordinary
single-key Gumbel-max with key k_j:  x_t = argmax_v R_v^(j)^(1/p_v), where
R_v^(j) = PRF(v, context, k_j).

Detection (early fusion, generalizing the paper's 2-key Eq. 3): the detector
does not know which key won, so it computes ALL N per-key scores and fuses
    s_i = sum_{j=1}^N pi_j * s_i^(j),   s_i^(j) = -ln(1 - R_i^(j)),
with R_i^(j) recomputed under key k_j for the actually-emitted token.

Theorem (generalizes Prop. 6/7 of the paper exactly; same race-of-exponentials
proof technique, N-ary instead of 2-ary). Define the routing Simpson/Herfindahl
index  theta_R := sum_{j=1}^N pi_j^2  (so 1/theta_R = "effective # of keys").
Then
    E[S_T | H1] >= T + theta_R * (pi^2/6 - 1) * H_T       (H_T = completion entropy)
    Var(S_T | H0) = theta_R * T
    ==> Z-score (detection power) = sqrt(theta_R) * Z_base.
Detection power depends on the routing distribution ONLY through theta_R, NOT on
N and NOT on the shape of pi. Two totally different (N, pi) with the same theta_R
are statistically INDISTINGUISHABLE to the detector -- an EXACT invariance. This
file verifies that invariance empirically (Part 4).

Moment-matched Gamma calibration (generalizes carbon_copy's Eqs. 5-6, which does
the 2-key alpha^2+(1-alpha)^2 case; here theta_R = sum(pi_j^2)):
    theta_new = theta_R * sum(w^2)/sum(w),
    k_new     = sum(w)^2 / (theta_R * sum(w^2)),
    p-value   = upper tail of Gamma(k_new, theta_new) at S_combined = sum(w_i s_i).

THE HONEST OPEN QUESTION (NOT proven, must not be overclaimed): the theorem
proves detection power depends ONLY on theta_R. It does NOT say anything about
output-level diversity. It is PLAUSIBLE-BUT-UNTESTED that at MATCHED theta_R
(matched detection power), spreading the minority mass across MANY minor keys
vs. ONE minor key changes how often two independent regenerations disagree,
because more distinct PRF realizations could flip the Gumbel-max argmax more
often at high-entropy positions even though sum(pi_j^2) is identical. We test
this empirically below (Part 5) with a "self-agreement rate" proxy and REPORT
THE NUMBERS HONESTLY (including a null result if that is what we find). A later
verification stage adjudicates whether any effect is real.

PERFORMANCE: the whole script is numpy-vectorized. The PRF is a vectorized
splitmix64 hash of (context, key, token) rather than a per-call RNG, so scoring
batches over (documents x tokens) and loops at most over the N keys (<=257).
Generation is autoregressive but batched across documents. Runs in a few seconds.

Run:  python3 rich_key_routing.py
Deps: numpy   (scipy optional: used for the non-integer-shape Gamma upper tail;
      a pure-numpy Wilson-Hilferty fallback is used when scipy is absent.)
"""
import numpy as np

# scipy is optional -- only needed for the regularized upper incomplete gamma
# (gammaincc) at a NON-integer Gamma shape. Same pattern as carbon_copy.
try:
    from scipy.special import gammaincc as _scipy_gammaincc
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - environment dependent
    _HAVE_SCIPY = False

V = 512          # toy vocabulary size
K_CTX = 3        # context window (k-gram) length for the PRF seed

# ------------------------------------------------------- vectorized keyed PRF
# We replace carbon_copy's per-call `np.random.default_rng(seed).random(V)` PRF
# with a vectorized splitmix64 hash of (context_seed, key, token). This is still
# a bona-fide PRF: deterministic in (context, key, token) and (empirically)
# uniform on [0,1), which is ALL the math needs. The payoff is that we can
# evaluate R for whole arrays of (doc, token, key) at once instead of building
# millions of RNG objects -- essential for the K=256 "continuous" config.
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
_C3 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = (np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11))
_INV53 = 2.0 ** -53


def _splitmix(z):
    """Vectorized splitmix64 finalizer on a uint64 array (wraps mod 2^64)."""
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + _C1
        z = (z ^ (z >> _S30)) * _C2
        z = (z ^ (z >> _S27)) * _C3
        z = z ^ (z >> _S31)
    return z


def _r01(ctx_seed, key, token):
    """PRF R in [0,1): vectorized hash of (context seed, key, token).

    All three args are uint64-castable and broadcast against each other, so a
    single call produces an array of R values of the broadcast shape.
    """
    with np.errstate(over="ignore"):
        a = _splitmix(np.asarray(token, dtype=np.uint64))
        b = _splitmix(np.asarray(key, dtype=np.uint64) ^ a)
        c = _splitmix(np.asarray(ctx_seed, dtype=np.uint64) ^ b)
    return (c >> _S11).astype(np.float64) * _INV53


def _ctx_seed(window):
    """Fold a context window (..., K_CTX) of int tokens into a uint64 seed array."""
    window = np.asarray(window)
    s = np.zeros(window.shape[:-1], dtype=np.uint64)
    with np.errstate(over="ignore"):
        for c in range(K_CTX):
            s = s * np.uint64(1000003) + (window[..., c].astype(np.uint64) + np.uint64(1))
    return _splitmix(s)


# A pool of distinct integer secret keys. An N-ary config uses the first N of
# these. Values are arbitrary but fixed for reproducibility.
KEY_POOL = _splitmix(np.arange(1, 600, dtype=np.uint64) * np.uint64(2654435761)
                     + np.uint64(1234567))


def _entropy_rows(P):
    """Row-wise entropy of a (..., V) probability array."""
    P = np.clip(P, 1e-12, 1.0)
    return -np.sum(P * np.log(P), axis=-1)


# ------------------------------------------------------------- routing utilities
def theta_R(pi):
    """Routing Simpson/Herfindahl index  theta_R = sum_j pi_j^2.

    1/theta_R is the "effective number of keys". This is the ONLY property of the
    routing distribution the detector's power depends on (module theorem).
    """
    pi = np.asarray(pi, dtype=float)
    return float(np.sum(pi * pi))


def dominant_plus_minor_pi(K, target_theta):
    """Solve a '1 dominant key + K equal minor keys' config to hit target theta_R.

    pi = [p0, m, ..., m] with K minor entries each = m, p0 = 1 - K*m, so
    theta_R = (1 - K m)^2 + K m^2 = target. That is a quadratic in m:
        (K + K^2) m^2 - 2K m + (1 - target) = 0.
    Take the smaller root (smaller m => larger dominant mass p0). Returns pi of
    length K+1.
    """
    K = int(K)
    a = K + K * K
    b = -2.0 * K
    c = 1.0 - target_theta
    disc = b * b - 4.0 * a * c
    if disc < 0:
        raise ValueError("no real solution for K=%d, target_theta=%.4f" % (K, target_theta))
    m = (-b - np.sqrt(disc)) / (2.0 * a)
    p0 = 1.0 - K * m
    if not (0.0 <= m <= 1.0 and 0.0 <= p0 <= 1.0):
        raise ValueError("degenerate solution for K=%d, target_theta=%.4f" % (K, target_theta))
    pi = np.concatenate([[p0], np.full(K, m)])
    return pi / pi.sum()  # guard tiny numeric drift


def bernoulli_pi(alpha):
    """The paper's exact 2-key routing distribution: pi = [1-alpha, alpha]."""
    return np.array([1.0 - alpha, alpha], dtype=float)


def uniform_pi(N):
    """Uniform-N routing: pi_j = 1/N  (theta_R = 1/N)."""
    return np.full(int(N), 1.0 / int(N), dtype=float)


def alpha_for_theta(target_theta):
    """alpha of the paper's 2-key routing yielding theta_R = target.

    theta_R = (1-a)^2 + a^2  =>  a = (1 - sqrt(2*theta_R - 1)) / 2.
    """
    return (1.0 - np.sqrt(max(2.0 * target_theta - 1.0, 0.0))) / 2.0


# ----------------------------------------------- batched Gumbel-max generation
def _synth_dists(rng, D):
    """One step of synthetic next-token distributions p^(t) for D docs: (D, V).

    Varying per-doc temperature (0.5..2.5) reproduces carbon_copy's spread of
    per-step entropies.
    """
    sigma = rng.uniform(0.5, 2.5, size=(D, 1))
    logits = rng.normal(0.0, 1.0, size=(D, V)) * sigma
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    return P


def generate_batch(D, T, pi, seed):
    """Generate D watermarked traces (H1) with N-ary categorical key routing.

    At each step, per doc: draw j ~ Categorical(pi), then single-key Gumbel-max
    with key k_j against a fresh synthetic p^(t). Vectorized across the D docs.
    Returns (seq, entropies): seq is (D, K_CTX+T) full token sequences (priming
    context + emitted tokens); entropies is (D, T) per-step H_i.
    """
    pi = np.asarray(pi, dtype=float)
    N = len(pi)
    rng = np.random.default_rng(seed)
    seq = np.empty((D, K_CTX + T), dtype=np.int64)
    seq[:, :K_CTX] = rng.integers(0, V, size=(D, K_CTX))
    ent = np.empty((D, T))
    vocab = np.arange(V, dtype=np.uint64)[None, :]     # (1, V)
    for t in range(T):
        P = _synth_dists(rng, D)                       # (D, V)
        ent[:, t] = _entropy_rows(P)
        cs = _ctx_seed(seq[:, t:t + K_CTX])            # (D,)
        j = rng.choice(N, size=D, p=pi)                # (D,) categorical routing
        key = KEY_POOL[j][:, None]                     # (D, 1)
        R = _r01(cs[:, None], key, vocab)              # (D, V)
        g = np.log(np.clip(R, 1e-300, 1.0)) / np.clip(P, 1e-12, 1.0)
        seq[:, K_CTX + t] = np.argmax(g, axis=1)       # x_t = argmax_v R_v^(1/p_v)
    return seq, ent


def clean_batch(D, T, seed):
    """D unwatermarked (H0) traces: random tokens, near-uniform (high-entropy) p.

    Emitted tokens are independent of the PRF, so each fused s_i is the theoretic
    null (mean 1, variance theta_R). Entropies get tiny noise so entropy weights
    are non-degenerate. Returns (seq, entropies) like generate_batch.
    """
    rng = np.random.default_rng(seed)
    seq = rng.integers(0, V, size=(D, K_CTX + T)).astype(np.int64)
    ent = np.log(V) + rng.normal(0.0, 0.1, size=(D, T))
    return seq, ent


# ----------------------------------------------------------- batched detection
def _entropy_weights_batch(H):
    """w_i = 0.1 + 0.9 (H_i - Hmin)/(Hmax - Hmin) per doc (carbon_copy Part B)."""
    H = np.asarray(H, dtype=float)
    Hmin = H.min(axis=1, keepdims=True)
    Hmax = H.max(axis=1, keepdims=True)
    span = Hmax - Hmin
    safe = np.where(span < 1e-12, 1.0, span)
    w = 0.1 + 0.9 * (H - Hmin) / safe
    return np.where(span < 1e-12, 0.55, w)


def gamma_upper_tail(k, x):
    """Upper tail (survival) of Gamma(shape=k, scale=1) at x, i.e. P(X>=x).

    scipy.special.gammaincc when available (exact, vectorized); otherwise a
    pure-numpy Wilson-Hilferty normal approximation (identical to carbon_copy),
    which is also vectorized.
    """
    k = np.asarray(k, dtype=float)
    x = np.asarray(x, dtype=float)
    if _HAVE_SCIPY:
        return _scipy_gammaincc(k, x)
    c = 2.0 / (9.0 * k)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - c)) / np.sqrt(c)
    return 0.5 * _erfc(z / np.sqrt(2.0))


def _erfc(x):
    """Pure-numpy erfc via Abramowitz & Stegun 7.1.26 (fallback path only)."""
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
             t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - y * np.exp(-z * z)
    erf = np.sign(x) * erf
    return 1.0 - erf


def score_batch(seq, entropies, pi):
    """Early-fusion score a batch of traces under routing pi. Fully vectorized.

    s_i = sum_j pi_j (-ln(1 - R_i^(j))): we loop over the N keys (<=257) and
    vectorize each per-key score over (docs x tokens). Then:
      - S_T   = unweighted sum_i s_i per doc (the theorem quantity),
      - the entropy-weighted moment-matched Gamma p-value per doc.
    Returns (S_T, p_value, S_combined) each shape (D,).
    """
    pi = np.asarray(pi, dtype=float)
    D = seq.shape[0]
    T = entropies.shape[1]
    # context seed for every (doc, step): window seq[:, t:t+K_CTX]
    windows = np.stack([seq[:, t:t + K_CTX] for t in range(T)], axis=1)  # (D,T,K_CTX)
    cs = _ctx_seed(windows)                                              # (D,T)
    tokens = seq[:, K_CTX:K_CTX + T].astype(np.uint64)                   # (D,T)

    s = np.zeros((D, T))
    for j in range(len(pi)):
        if pi[j] == 0.0:
            continue
        R = _r01(cs, KEY_POOL[j], tokens)                # (D,T)
        R = np.clip(R, 0.0, 1.0 - 1e-12)
        s += pi[j] * (-np.log(1.0 - R))
    S_T = s.sum(axis=1)                                  # (D,)

    tR = theta_R(pi)
    w = _entropy_weights_batch(entropies)                # (D,T)
    S_combined = np.sum(w * s, axis=1)                   # (D,)
    sw = np.sum(w, axis=1)
    sw2 = np.sum(w * w, axis=1)
    theta_new = tR * sw2 / sw
    k_new = (sw ** 2) / (tR * sw2)
    p_value = gamma_upper_tail(k_new, S_combined / theta_new)
    return S_T, np.asarray(p_value, dtype=float), S_combined


# ============================================================================
#  PART 4 -- INVARIANCE CHECK  (the rigorous, provable part; must just work)
# ============================================================================
def invariance_check():
    print("=" * 78)
    print("PART 4  INVARIANCE CHECK  --  detection power depends on pi ONLY via")
    print("        theta_R = sum(pi_j^2).  Configs with matched theta_R must give")
    print("        matched S_T mean/variance and p-value distributions.")
    print("=" * 78)

    TARGET = 0.82   # the paper's exact 2-key Bernoulli(alpha=0.1): 0.9^2 + 0.1^2
    configs = [
        ("Bernoulli(0.1)  [paper 2-key]", bernoulli_pi(0.1)),
        ("1 dominant + K=4 minor keys",   dominant_plus_minor_pi(4, TARGET)),
        ("1 dominant + K=16 minor keys",  dominant_plus_minor_pi(16, TARGET)),
    ]
    for name, pi in configs:
        assert abs(theta_R(pi) - TARGET) < 1e-9, (name, theta_R(pi))

    T, D = 300, 200
    # H0 traces do not depend on pi (random tokens); generate once, rescore.
    h0_seq, h0_ent = clean_batch(D, T, seed=90000)

    print("\n  target theta_R = %.4f (matched exactly across all configs)" % TARGET)
    print("  H1 & H0 batches: %d docs each, T=%d\n" % (D, T))
    hdr = ("  %-32s %3s %8s | %10s %10s %10s | %11s"
           % ("config", "N", "theta_R", "mean S_T H1", "var S_T H0",
              "mean S_T H0", "median p H1"))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for name, pi in configs:
        wm_seq, wm_ent = generate_batch(D, T, pi, seed=5000)
        S_T_h1, p_h1, _ = score_batch(wm_seq, wm_ent, pi)
        S_T_h0, _, _ = score_batch(h0_seq, h0_ent, pi)
        print("  %-32s %3d %8.4f | %10.2f %10.2f %10.2f | %11.3e"
              % (name, len(pi), theta_R(pi),
                 np.mean(S_T_h1), np.var(S_T_h0), np.mean(S_T_h0),
                 float(np.median(p_h1))))

    print("\n  Theory: E[S_T|H0] = T = %d,  Var(S_T|H0) = theta_R * T = %.2f." %
          (T, TARGET * T))
    print("  The three rows share theta_R, so their H1 mean, H0 variance, and")
    print("  p-value distributions should agree (up to Monte-Carlo noise) DESPITE")
    print("  N = 2 vs 5 vs 17. That is the exact sqrt(theta_R) invariance.\n")


# ============================================================================
#  PART 5 -- DIVERSITY EXPERIMENT  (the honest, untested part)
# ============================================================================
def _z_and_meanS(pi, h0_seq, h0_ent, D=200, T=300, seed=5000):
    """Empirical H1 mean S_T and Z = (mean S_T H1 - T)/std(S_T H0)."""
    wm_seq, wm_ent = generate_batch(D, T, pi, seed=seed)
    S_T_h1, _, _ = score_batch(wm_seq, wm_ent, pi)
    S_T_h0, _, _ = score_batch(h0_seq, h0_ent, pi)
    mean_h1 = float(np.mean(S_T_h1))
    sd_h0 = float(np.std(S_T_h0)) or 1e-12
    return mean_h1, (mean_h1 - T) / sd_h0


def _pregen_prompts(n_docs, T, seed):
    """Shared synthetic 'prompt' set: fixed per-step dists p^(t) + priming ctx.

    These do NOT depend on pi, so every routing config is compared on the SAME
    prompts. Returns (dists (n_docs,T,V), ctx0 (n_docs,K_CTX)).
    """
    rng = np.random.default_rng(seed)
    ctx0 = rng.integers(0, V, size=(n_docs, K_CTX)).astype(np.int64)
    dists = np.empty((n_docs, T, V))
    for t in range(T):
        dists[:, t, :] = _synth_dists(rng, n_docs)
    return dists, ctx0


def _one_pass(pi, dists, ctx0, seed):
    """Autoregressive generation over fixed per-step dists, batched across docs.

    Only the categorical key draw + Gumbel-max PRF vary run-to-run; p^(t) is
    fixed. Returns emitted tokens (n_docs, T).
    """
    pi = np.asarray(pi, dtype=float)
    N = len(pi)
    n_docs, T, _ = dists.shape
    rng = np.random.default_rng(seed)
    seq = np.empty((n_docs, K_CTX + T), dtype=np.int64)
    seq[:, :K_CTX] = ctx0
    for t in range(T):
        cs = _ctx_seed(seq[:, t:t + K_CTX])
        j = rng.choice(N, size=n_docs, p=pi)
        key = KEY_POOL[j][:, None]
        R = _r01(cs[:, None], key, np.arange(V, dtype=np.uint64)[None, :])
        P = dists[:, t, :]
        g = np.log(np.clip(R, 1e-300, 1.0)) / np.clip(P, 1e-12, 1.0)
        seq[:, K_CTX + t] = np.argmax(g, axis=1)
    return seq[:, K_CTX:]


def self_agreement_rate(pi, dists, ctx0, seed=0):
    """Diversity proxy: generate the SAME prompts TWICE with independent routing
    randomness but identical per-step dists p^(t); return the fraction of
    positions where both picks AGREE. Lower agreement = more diverse output.
    """
    a = _one_pass(pi, dists, ctx0, seed=seed + 100000)
    b = _one_pass(pi, dists, ctx0, seed=seed + 200000)
    return float(np.mean(a == b))


def diversity_experiment(target_theta, label, h0_seq, h0_ent, prompts):
    print("=" * 78)
    print("PART 5  DIVERSITY EXPERIMENT @ theta_R = %.4f  (%s)" % (target_theta, label))
    print("        Honest open question: at MATCHED theta_R (matched detection),")
    print("        does spreading minority mass over MANY minor keys change output")
    print("        diversity?  self-agreement lower = more diverse.")
    print("=" * 78)
    dists, ctx0 = prompts
    a = alpha_for_theta(target_theta)
    configs = [
        ("(a) Bernoulli(%.3f) [paper 2-key]" % a, bernoulli_pi(a)),
        ("(b) 1 dominant + K=4 minor",           dominant_plus_minor_pi(4, target_theta)),
        ("(c) 1 dominant + K=16 minor",          dominant_plus_minor_pi(16, target_theta)),
        ("(d) 1 dominant + K=256 minor ['cont']", dominant_plus_minor_pi(256, target_theta)),
    ]
    for name, pi in configs:
        assert abs(theta_R(pi) - target_theta) < 1e-8, (name, theta_R(pi))

    hdr = "  %-38s %4s %8s %12s %8s %12s" % (
        "config", "N", "theta_R", "mean S_T(H1)", "emp. Z", "self-agree")
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    rows = []
    for name, pi in configs:
        mean_h1, Z = _z_and_meanS(pi, h0_seq, h0_ent)
        sa = self_agreement_rate(pi, dists, ctx0)
        rows.append((name, len(pi), theta_R(pi), mean_h1, Z, sa))
        print("  %-38s %4d %8.4f %12.2f %8.2f %12.4f"
              % (name, len(pi), theta_R(pi), mean_h1, Z, sa))
    print()
    return rows


def uniform_family_experiment(h0_seq, h0_ent, prompts):
    print("=" * 78)
    print("PART 5b UNIFORM-N FAMILY  (pi_j = 1/N; theta_R = 1/N).")
    print("        Uniform-N can't hit 0.82, so we use the clean matched point")
    print("        theta_R = 0.5: uniform N=2 vs dominant+minor configs also")
    print("        solved to theta_R = 0.5.  uniform N=4 (theta_R=0.25) is a")
    print("        DIFFERENT-theta_R reference (expected higher Z).")
    print("=" * 78)
    dists, ctx0 = prompts
    target = 0.5
    configs = [
        ("uniform N=2  (theta_R=1/2)",        uniform_pi(2)),
        ("uniform N=4  (theta_R=1/4) [ref]",  uniform_pi(4)),
        ("1 dominant + K=8 minor  @0.5",      dominant_plus_minor_pi(8, target)),
        ("1 dominant + K=64 minor @0.5",      dominant_plus_minor_pi(64, target)),
    ]
    hdr = "  %-38s %4s %8s %12s %8s %12s" % (
        "config", "N", "theta_R", "mean S_T(H1)", "emp. Z", "self-agree")
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    rows = []
    for name, pi in configs:
        mean_h1, Z = _z_and_meanS(pi, h0_seq, h0_ent)
        sa = self_agreement_rate(pi, dists, ctx0)
        rows.append((name, len(pi), theta_R(pi), mean_h1, Z, sa))
        print("  %-38s %4d %8.4f %12.2f %8.2f %12.4f"
              % (name, len(pi), theta_R(pi), mean_h1, Z, sa))
    print("\n  NOTE: uniform N=2 and the K=8/K=64 configs all sit at theta_R=0.5,")
    print("  so their detection (Z / mean S_T) should match; only self-agreement")
    print("  may differ. uniform N=4 (theta_R=0.25) is the different-theta_R")
    print("  reference and is EXPECTED to show a higher Z.\n")
    return rows


# ============================================================================
#  MAIN
# ============================================================================
def main():
    print("Rich-key routing: N-ary categorical key routing for TextSeal watermarks")
    print("ORIGINAL EXTENSION of the paper's dual-key mechanism (see README.md).")
    print("scipy gammaincc %s\n"
          % ("AVAILABLE" if _HAVE_SCIPY else "ABSENT - Wilson-Hilferty fallback"))

    invariance_check()

    # Shared H0 batch (pi-independent) and shared synthetic prompt set, so every
    # config in Part 5 is compared on identical nulls/prompts.
    h0_seq, h0_ent = clean_batch(200, 300, seed=90000)
    prompts = _pregen_prompts(n_docs=80, T=200, seed=777)

    rows_082 = diversity_experiment(0.82, "matches paper alpha=0.1", h0_seq, h0_ent, prompts)
    rows_058 = diversity_experiment(0.58, "matches paper alpha=0.3", h0_seq, h0_ent, prompts)
    rows_uni = uniform_family_experiment(h0_seq, h0_ent, prompts)

    # --------------------------------------------------- final summary table
    print("=" * 78)
    print("PART 6  FINAL SUMMARY TABLE  (numbers only -- no editorializing)")
    print("=" * 78)
    hdr = "  %-40s %4s %8s %12s %8s %12s" % (
        "configuration", "N", "theta_R", "mean S_T(H1)", "emp. Z", "self-agree")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for tag, rows in (("[tR=0.82] ", rows_082),
                      ("[tR=0.58] ", rows_058),
                      ("[unif-fam] ", rows_uni)):
        for name, N, tR, meanST, Z, sa in rows:
            print("  %-40s %4d %8.4f %12.2f %8.2f %12.4f"
                  % (tag + name, N, tR, meanST, Z, sa))
    print()
    print("READ HONESTLY: within each matched-theta_R block the emp. Z (detection")
    print("power) should be ~constant across N -- that is the PROVEN invariance.")
    print("The self-agreement column is the UNPROVEN diversity question; compare")
    print("it across rows of equal theta_R and judge from the numbers alone. A")
    print("later verification stage adjudicates whether any diversity effect is real.")


if __name__ == "__main__":
    main()
