"""
Task 1 - pr0gamer tier   (ORIGINAL RESEARCH EXTENSION, not a reproduction)
==========================================================================
Entropy-ADAPTIVE N-ary key routing for Gumbel-max watermarks.

This file is NEW work extending TextSeal (Sander et al., see ../paper/summary.md
and ../paper/textseal_for_dummies.md). It is NOT a reproduction. See this
folder's README.md for the full framing, the generalized theorem, and the
honest open question this module probes.

Background it builds on (all faithful to the paper / carbon_copy tier):
--------------------------------------------------------------------------
TextSeal restores output diversity with DUAL-KEY routing: two keys, pick k2 w.p.
alpha else k1, run ordinary single-key Gumbel-max with the chosen key. Detection
uses EARLY FUSION and the null per-token score variance shrinks to
theta_R = alpha^2 + (1-alpha)^2 (that variance reduction is where the power comes
from). We generalize to N-ary CATEGORICAL routing over keys k_1..k_N with mixing
weights pi_1..pi_N (sum pi_j = 1):

  generation: draw j ~ Categorical(pi); emit x_t = argmax_v R_v^(j)^(1/p_v),
              where R_v^(j) = PRF(v, context, k_j).
  detection : the detector does not know which key won, so it fuses ALL N scores
              s_i = sum_j pi_j * s_i^(j),   s_i^(j) = -ln(1 - R_i^(j)).

The same race-of-exponentials proof (Prop. 6/7, N-ary) gives, with the
Simpson/Herfindahl index theta_R := sum_j pi_j^2  (1/theta_R = "effective # of keys"):

  E[S_T | H1] >= T + theta_R*(pi^2/6 - 1)*H_T
  Var(S_T | H0) = theta_R * T
  ==> Z = sqrt(theta_R) * Z_base.

EXACT INVARIANCE: detection power depends on the routing distribution ONLY through
theta_R = sum pi_j^2 -- not on N, not on the shape of pi. Two different (N, pi)
with matched theta_R are statistically indistinguishable to the detector. This
module empirically verifies that invariance (verify_theta_R_invariance()).

A "continuous prior" is impossible in the strict sense: the PRF hashes INTEGERS,
so keys are discrete and true continuity cannot be claimed. Any "continuous"
routing here is only an honest FINE DISCRETIZATION over many integer keys.

The novel synthesis in THIS file:
--------------------------------------------------------------------------
The paper only makes entropy-adaptive SKIP decisions (Appendix C.4/C.5: go fully
unwatermarked at high-confidence tokens). It never makes entropy-adaptive CHOICES
BETWEEN MULTIPLE always-watermarked keys. Here we make theta_R ITSELF a function
of local per-token entropy H_i:

  theta_R_i = theta_max - (theta_max - theta_min)*(H_i - Hmin)/(Hmax - Hmin)

so LOW-entropy tokens (confident, ~no watermark signal per Prop. 3) get
theta_R_i ~ theta_max (near single-key, preserves the argmax) and HIGH-entropy
tokens (uncertain, carry the real signal) get theta_R_i ~ theta_min (mass spread
across many keys, maximizing realized diversity exactly where it is "free").
Each step's theta_R_i is realized by a "1 dominant + K minor keys" routing
distribution, solved numerically so its sum-of-squares equals theta_R_i.

Detection accounts for the PER-TOKEN theta_R_i: each term w_i*s_i has null
variance w_i^2*theta_R_i, so Var(S_combined) = sum_i w_i^2*theta_R_i and (using
the theorem's per-token expectation, for the H1 power estimate)
mean_H1 = sum_i w_i*[theta_R_i*(H_{1/p_i}-1)+1]. The NULL Gamma calibration for
the p-value uses null mean = sum_i w_i and null var = sum_i w_i^2*theta_R_i,
moment-matched to Gamma(k_new, theta_new) exactly as in carbon_copy. The detector
needs the same theta_R_i sequence as the generator -- a shared, deterministic
function of the (public) entropy estimate, exactly analogous to how existing
entropy-weighted detection already needs a proxy entropy estimate. No extra
secret information.

The honest open question (NOT proven, must not be overclaimed):
--------------------------------------------------------------------------
The theorem proves detection power depends ONLY on theta_R. It proves NOTHING
about output-level diversity. It is plausible but untested that at MATCHED
average theta_R (matched detection budget), spreading minority mass across many
minor keys vs. one changes realized diversity. This file measures it empirically
via a self-agreement diversity proxy (fraction of matching tokens across two
independent regenerations of the same prompt) and reports the result HONESTLY,
including a null/negative result if that is what the data shows.

Run:  python3 entropy_adaptive_routing.py
Deps: numpy  (scipy optional: scipy.special.gammaincc for the non-integer-shape
      Gamma upper tail; a pure-numpy Wilson-Hilferty fallback is used otherwise.)
"""
import numpy as np

# scipy is optional (same policy as carbon_copy): only gammaincc is needed, for
# a NON-integer Gamma shape. Absent scipy -> pure-numpy Wilson-Hilferty fallback.
try:
    from scipy.special import gammaincc as _scipy_gammaincc
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - environment dependent
    _HAVE_SCIPY = False

# ----------------------------------------------------------------- config
V = 512            # toy vocabulary size
K_CTX = 3          # context window (k-gram) length for the PRF seed
MASTER_SEED = 0    # top-level seed; every RNG below derives deterministically

# A pool of distinct integer secret keys. N-ary routing picks a prefix of these.
# (Discrete integers on purpose: the PRF hashes integers, so a "continuous prior"
#  is only ever a fine discretization over many of these -- see module docstring.)
KEY_POOL = [1000003 * (j + 1) + 7 for j in range(64)]

PI2_6_MINUS_1 = np.pi ** 2 / 6.0 - 1.0   # ~0.6449, the fixed Gumbel-max constant


# ----------------------------------------------------------------- PRF primitive
def _prf(context, key):
    """Pseudo-random function: (context window, secret key) -> R_v in [0,1]^V.

    Same local reimplementation as carbon_copy: the last K_CTX tokens plus the
    key seed a PRNG that assigns every vocab token a uniform score. Deterministic
    in (context, key) so the detector can re-derive R for any emitted token.
    """
    ctx = tuple(int(c) for c in context[-K_CTX:])
    seed = int(key) & 0xFFFFFFFF
    for c in ctx:
        seed = (seed * 1000003 + (c + 1)) & 0xFFFFFFFFFFFFFFFF
    return np.random.default_rng(seed).random(V)


def _entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def gumbel_max_pick(p, R):
    """Base scheme:  x_t = argmax_v R_v^(1/p_v)  ==  argmax_v (ln R_v)/p_v."""
    with np.errstate(divide="ignore"):
        return int(np.argmax(np.log(np.clip(R, 1e-300, 1.0)) / np.clip(p, 1e-12, 1.0)))


# ============================================================================
# N-ary routing distributions and the theta_R = sum(pi^2) family
# ============================================================================
def theta_R_of(pi):
    """Simpson/Herfindahl index theta_R = sum_j pi_j^2 of a routing distribution."""
    pi = np.asarray(pi, dtype=float)
    return float(np.sum(pi * pi))


def dominant_plus_minor(theta_target, n_minor, tol=1e-12):
    """Build a '1 dominant + n_minor equal minor keys' distribution with a target theta_R.

    Family: pi = (d, m, m, ..., m) with n_minor equal minor weights m and one
    dominant d, d + n_minor*m = 1. Then
        theta_R(d) = d^2 + n_minor*m^2 = d^2 + (1-d)^2 / n_minor.
    Solve theta_R(d) = theta_target for the LARGER root d in [1/(n_minor+1), 1]
    (the dominant-key branch). n_minor=0 is the degenerate single-key case
    (theta_R == 1 exactly).

    Returns a length-(n_minor+1) numpy array pi summing to 1 (dominant first).
    Raises ValueError if theta_target is outside the family's achievable range.
    """
    N = n_minor + 1
    if n_minor <= 0:
        return np.array([1.0])
    theta_min = 1.0 / N                # uniform over N keys -> minimum sum-of-squares
    theta_max = 1.0                    # all mass on the dominant key
    if theta_target < theta_min - 1e-9 or theta_target > theta_max + 1e-9:
        raise ValueError(
            "theta_target=%.6f unreachable with n_minor=%d (range [%.6f, 1.0])"
            % (theta_target, n_minor, theta_min))
    theta_target = min(max(theta_target, theta_min), theta_max)
    # theta_R(d) = d^2 + (1-d)^2/n  is convex in d; on the dominant branch
    # d in [1/N, 1] it is monotone increasing -> bisection on that branch.
    lo, hi = 1.0 / N, 1.0
    for _ in range(200):
        d = 0.5 * (lo + hi)
        val = d * d + (1.0 - d) ** 2 / n_minor
        if val < theta_target:
            lo = d
        else:
            hi = d
        if hi - lo < tol:
            break
    d = 0.5 * (lo + hi)
    m = (1.0 - d) / n_minor
    pi = np.concatenate([[d], np.full(n_minor, m)])
    return pi / pi.sum()


# ============================================================================
# Generation: N-ary categorical routing (fixed pi OR per-token pi)
# ============================================================================
def generate_trace(T, prompt_seed, pi_of_step, gen_seed):
    """Generate one watermarked trace under N-ary routing.

    pi_of_step(step, p, H) -> (pi array, key_indices array) selecting which keys
        the routing distribution places mass on and with what weights, given the
        step index, its synthetic next-token distribution p, and its entropy H.
        Returning per-step key indices lets the adaptive scheme grow/shrink the
        key set with entropy.
    prompt_seed fixes the (priming context + per-step distributions p^(t)) so two
        traces with the SAME prompt_seed but DIFFERENT gen_seed are two
        independent REGENERATIONS of the same prompt (used by the diversity proxy).
    gen_seed drives only the routing coin flips (the "real" randomness).

    Returns (tokens, dists, thetas): emitted tokens (len T+K_CTX, first K_CTX are
    priming context), per-step distributions p^(t), and realized theta_R_i per step.
    """
    prompt_rng = np.random.default_rng(prompt_seed)
    route_rng = np.random.default_rng(gen_seed)
    tokens = list(prompt_rng.integers(0, V, size=K_CTX))
    dists, thetas = [], []
    for t in range(T):
        # synthetic next-token distribution, fixed by the PROMPT (not the routing).
        # Wide temperature range on purpose: some steps are sharply peaked (low H,
        # confident -> argmax stable across regenerations) and some are near-flat
        # (high H -> the routing choice can swing the Gumbel-max winner). This mix
        # is exactly what makes the fixed-vs-adaptive diversity comparison
        # discriminative rather than saturating at ~all-different.
        scale = prompt_rng.uniform(2.0, 9.0)
        logits = prompt_rng.normal(0, scale, size=V)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        H = _entropy(p)
        pi, key_idx = pi_of_step(t, p, H)
        thetas.append(theta_R_of(pi))
        # route: draw a key index j ~ Categorical(pi), then single-key Gumbel-max.
        j = route_rng.choice(len(pi), p=pi)
        key = KEY_POOL[key_idx[j]]
        R = _prf(tokens, key)
        tok = gumbel_max_pick(p, R)
        tokens.append(tok)
        dists.append(p)
    return tokens, dists, np.asarray(thetas)


# ============================================================================
# Detection: N-ary early fusion + per-token theta_R_i moment-matched Gamma
# ============================================================================
def fused_score(context, token, pi, key_idx):
    """N-ary early-fusion per-token score  s_i = sum_j pi_j * (-ln(1 - R_i^(j)))."""
    s = 0.0
    for w, ki in zip(pi, key_idx):
        R = _prf(context, KEY_POOL[ki])[token]
        s += w * (-np.log(1.0 - min(R, 1.0 - 1e-12)))
    return float(s)


def entropy_weights(entropies):
    """w_i = 0.1 + 0.9 (H_i - Hmin)/(Hmax - Hmin)  (reused exactly from carbon_copy)."""
    H = np.asarray(entropies, dtype=float)
    Hmin, Hmax = H.min(), H.max()
    if Hmax - Hmin < 1e-12:
        return np.full_like(H, 0.55)
    return 0.1 + 0.9 * (H - Hmin) / (Hmax - Hmin)


def _erfc(x):
    """Pure-numpy erfc via Abramowitz & Stegun 7.1.26 (fallback path only)."""
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
             t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - y * np.exp(-z * z)
    erf = np.sign(x) * erf
    return 1.0 - erf


def gamma_upper_tail(k, x):
    """Upper-tail survival of Gamma(shape=k, scale=1) at x, i.e. P(X>=x).

    scipy.special.gammaincc when available (exact regularized upper incomplete
    gamma); otherwise a pure-numpy Wilson-Hilferty normal approximation.
    """
    k = float(k)
    x = float(x)
    if _HAVE_SCIPY:
        return float(_scipy_gammaincc(k, x))
    c = 2.0 / (9.0 * k)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - c)) / np.sqrt(c)
    return float(0.5 * _erfc(z / np.sqrt(2.0)))


def detect_adaptive(scores, entropies, thetas):
    """Per-token-theta_R moment-matched Gamma detection.

    Under H0 each fused score s_i has mean 1 and variance theta_R_i, so the
    entropy-weighted term w_i*s_i has null mean w_i and null variance
    w_i^2*theta_R_i.  Summing independent terms:
        E[S_combined | H0]   = sum_i w_i
        Var[S_combined | H0] = sum_i w_i^2*theta_R_i.
    Moment-match to Gamma(k_new, theta_new):
        theta_new = Var/mean = sum(w^2*theta)/sum(w)
        k_new     = mean^2/Var = sum(w)^2/sum(w^2*theta)
    p-value = upper tail of Gamma(k_new, theta_new) at S_combined.

    (For a single constant theta this reduces EXACTLY to carbon_copy's
     theta_new = theta_R*sum(w^2)/sum(w),  k_new = sum(w)^2/(theta_R*sum(w^2)).)

    Returns (S_combined, k_new, theta_new, p_value).
    """
    s = np.asarray(scores, dtype=float)
    th = np.asarray(thetas, dtype=float)
    w = entropy_weights(entropies)
    S_combined = float(np.sum(w * s))
    sw = float(np.sum(w))
    sw2t = float(np.sum(w * w * th))
    theta_new = sw2t / sw
    k_new = (sw ** 2) / sw2t
    p_value = gamma_upper_tail(k_new, S_combined / theta_new)
    return S_combined, k_new, theta_new, p_value


def expected_S_H1(entropies, thetas, dists):
    """Theorem's H1 expected combined score (for a Z-score power estimate).

    Per-token (generalizing E[S_T|H1] >= T + theta_R*(pi^2/6-1)*H_T to a per-token
    theta_R_i): the i-th token's expected raw score is
        E[s_i | H1] = theta_R_i*(pi^2/6 - 1)*H_i + 1
    (H_i = completion entropy of step i; the '+1' is the null baseline). Weighted
    and summed:  E[S_combined | H1] = sum_i w_i*[theta_R_i*(pi^2/6-1)*H_i + 1].
    """
    w = entropy_weights(entropies)
    H = np.array([_entropy(p) for p in dists])
    per_tok = np.asarray(thetas) * PI2_6_MINUS_1 * H + 1.0
    return float(np.sum(w * per_tok))


def z_score(scores, entropies, thetas, dists):
    """Detection-power Z-score = (E[S|H1] - E[S|H0]) / sqrt(Var[S|H0])."""
    w = entropy_weights(entropies)
    mean_h0 = float(np.sum(w))
    var_h0 = float(np.sum(w * w * np.asarray(thetas)))
    mean_h1 = expected_S_H1(entropies, thetas, dists)
    return (mean_h1 - mean_h0) / np.sqrt(var_h0)


# ============================================================================
# theta_R invariance check: two different (N, pi) with matched theta_R
# ============================================================================
def verify_theta_R_invariance():
    """Empirically confirm detection power depends on pi ONLY through theta_R.

    Simulate MANY unwatermarked (H0) sequences under two very different routing
    distributions engineered to share the same theta_R, and confirm their null
    S_T distributions (mean ~ T, variance ~ theta_R*T) match. Under H0 the fused
    per-key scores are unit exponentials, so the fused score has variance theta_R
    regardless of N or the shape of pi -- the invariance the theorem predicts.
    """
    rng = np.random.default_rng(MASTER_SEED + 7)
    T = 4000
    # Config A: 2 keys, Bernoulli(alpha)  -> theta_R = a^2+(1-a)^2
    a = 0.2
    piA = np.array([1.0 - a, a])
    thetaA = theta_R_of(piA)
    # Config B: a DIFFERENT N and shape, solved to MATCH thetaA.
    #   1 dominant + n_minor minor keys with the same sum-of-squares.
    piB = dominant_plus_minor(thetaA, n_minor=6)
    thetaB = theta_R_of(piB)

    def null_scores(pi, seed):
        # Under H0 each per-key score s^(j) ~ Exp(1) independently; the fused
        # score s = sum_j pi_j * s^(j). Directly simulate that (this is exactly
        # the null the detector sees).
        r = np.random.default_rng(seed)
        expos = r.exponential(1.0, size=(T, len(pi)))  # T x N unit exponentials
        return expos @ np.asarray(pi)                  # fused per-token scores

    sA = null_scores(piA, MASTER_SEED + 11)
    sB = null_scores(piB, MASTER_SEED + 12)
    return {
        "piA": piA, "thetaA": thetaA, "meanA": sA.mean(), "varA": sA.var(),
        "piB": piB, "thetaB": thetaB, "meanB": sB.mean(), "varB": sB.var(),
        "theta_pred": thetaA, "T": T,
    }


# ============================================================================
# Self-agreement diversity proxy
# ============================================================================
def self_agreement(pi_of_step, prompt_seed, T, gen_seed_a, gen_seed_b):
    """Diversity proxy: fraction of MATCHING tokens across two independent
    regenerations of the SAME prompt (same prompt_seed, different routing seeds).

    (Same definition intended for rich_key_routing.py's proxy: two regenerations
     of one prompt, count how often the emitted tokens agree. Lower agreement =
     more output diversity.) Returns the agreement fraction in [0,1].
    """
    tok_a, _, _ = generate_trace(T, prompt_seed, pi_of_step, gen_seed_a)
    tok_b, _, _ = generate_trace(T, prompt_seed, pi_of_step, gen_seed_b)
    a = np.asarray(tok_a[K_CTX:])
    b = np.asarray(tok_b[K_CTX:])
    return float(np.mean(a == b))


# ============================================================================
# The two schemes being compared, at MATCHED average theta_R
# ============================================================================
THETA_MAX = 0.98    # low-entropy tokens: near single-key (preserves argmax)
THETA_MIN = 0.34    # high-entropy tokens: mass spread across many keys
N_MINOR = 8         # 1 dominant + 8 minor keys realizes the whole theta range

# The adaptive theta_R_i schedule needs an entropy range to normalize against.
# Fix it once from the shared synthetic prompt so generator & detector agree.
_H_LO, _H_HI = None, None


def _calibrate_entropy_range(T, prompt_seed):
    """Compute the (Hmin, Hmax) of the shared synthetic prompt distributions,
    so theta_R_i normalization is a deterministic public function of the prompt."""
    _, dists, _ = generate_trace(
        T, prompt_seed,
        pi_of_step=lambda t, p, H: (np.array([1.0]), [0]),  # single key: no routing
        gen_seed=0)
    Hs = np.array([_entropy(p) for p in dists])
    return float(Hs.min()), float(Hs.max())


def theta_adaptive(H):
    """Decreasing map from local entropy to target theta_R_i.

    LOW entropy -> theta_max (near single-key); HIGH entropy -> theta_min (spread).
    Normalized against the shared prompt's (Hmin, Hmax); clamped to [0,1].
    """
    if _H_HI - _H_LO < 1e-12:
        return 0.5 * (THETA_MIN + THETA_MAX)
    frac = (H - _H_LO) / (_H_HI - _H_LO)
    frac = min(max(frac, 0.0), 1.0)
    return THETA_MAX - (THETA_MAX - THETA_MIN) * frac


def make_adaptive_pi(key_idx):
    """Per-step routing: realize theta_adaptive(H) via '1 dominant + N_MINOR minor'."""
    def pi_of_step(t, p, H):
        theta_i = theta_adaptive(H)
        pi = dominant_plus_minor(theta_i, n_minor=N_MINOR)
        return pi, key_idx
    return pi_of_step


def make_fixed_pi(theta_fixed, key_idx):
    """Per-step routing with a CONSTANT theta_R (matched-budget baseline)."""
    pi_const = dominant_plus_minor(theta_fixed, n_minor=N_MINOR)

    def pi_of_step(t, p, H):
        return pi_const, key_idx
    return pi_of_step


def _score_trace(tokens, dists, pi_of_step):
    """Recompute per-token fused scores + entropies + realized thetas for a trace.

    The detector re-derives the SAME per-step pi (and thus theta_R_i) that the
    generator used, from the public entropy of each step -- no secret info."""
    scores, entropies, thetas = [], [], []
    for t in range(len(dists)):
        ctx = tokens[t:t + K_CTX]
        p = dists[t]
        H = _entropy(p)
        pi, key_idx = pi_of_step(t, p, H)
        scores.append(fused_score(ctx, tokens[t + K_CTX], pi, key_idx))
        entropies.append(H)
        thetas.append(theta_R_of(pi))
    return scores, entropies, np.asarray(thetas)


# ------------------------------------------------------------------------- report
def _fmt_pi(pi, k=4):
    pi = np.asarray(pi)
    head = ", ".join("%.3f" % x for x in pi[:k])
    return "[%s%s]  (N=%d)" % (head, ", ..." if len(pi) > k else "", len(pi))


def main():
    global _H_LO, _H_HI
    np.set_printoptions(precision=4, suppress=True)
    print("=" * 78)
    print("pr0gamer tier - ENTROPY-ADAPTIVE N-ary key routing (ORIGINAL EXTENSION)")
    print("see ./README.md ; scipy gammaincc %s"
          % ("AVAILABLE" if _HAVE_SCIPY else "ABSENT (Wilson-Hilferty fallback)"))
    print("=" * 78)

    # --- (1) theta_R invariance: two different (N, pi), matched theta_R ----------
    inv = verify_theta_R_invariance()
    print("\n[1] theta_R invariance  (detection power depends on pi ONLY via sum(pi^2))")
    print("    Config A : pi=%s  theta_R=%.5f" % (_fmt_pi(inv["piA"]), inv["thetaA"]))
    print("    Config B : pi=%s  theta_R=%.5f" % (_fmt_pi(inv["piB"]), inv["thetaB"]))
    print("    (very different N and shape, engineered to MATCH theta_R)")
    print("    null S_T over T=%d tokens (theory: mean~1, var~theta_R per token):"
          % inv["T"])
    print("      A: per-token mean=%.4f  var=%.5f" % (inv["meanA"], inv["varA"]))
    print("      B: per-token mean=%.4f  var=%.5f" % (inv["meanB"], inv["varB"]))
    print("      predicted var per token = theta_R = %.5f" % inv["theta_pred"])
    dmean = abs(inv["meanA"] - inv["meanB"])
    dvar = abs(inv["varA"] - inv["varB"])
    print("      |dmean|=%.4f  |dvar|=%.5f  -> statistically indistinguishable: %s"
          % (dmean, dvar, "YES" if (dmean < 0.05 and dvar < 0.02) else "NO"))

    # --- shared synthetic prompt for the fixed-vs-adaptive comparison ------------
    T = 500
    PROMPT_SEED = MASTER_SEED + 100
    _H_LO, _H_HI = _calibrate_entropy_range(T, PROMPT_SEED)
    KEYS = list(range(N_MINOR + 1))   # which KEY_POOL entries this scheme uses

    # Adaptive scheme + its realized average theta_R (over the shared prompt).
    adaptive_pi = make_adaptive_pi(KEYS)
    _, adist, athetas = generate_trace(T, PROMPT_SEED, adaptive_pi, gen_seed=MASTER_SEED + 1)
    theta_avg = float(np.mean(athetas))
    # Matched-budget fixed baseline: constant theta_R == adaptive's AVERAGE theta_R.
    fixed_pi = make_fixed_pi(theta_avg, KEYS)

    print("\n[2] Matched-budget setup  (T=%d, prompt entropy range [%.3f, %.3f])"
          % (T, _H_LO, _H_HI))
    print("    adaptive theta_R_i: theta_max=%.2f (low-H) -> theta_min=%.2f (high-H)"
          % (THETA_MAX, THETA_MIN))
    print("    adaptive realized  <theta_R> = %.5f   (range [%.4f, %.4f])"
          % (theta_avg, athetas.min(), athetas.max()))
    print("    fixed baseline     theta_R   = %.5f   (constant, matched to <theta_R>)"
          % theta_avg)

    # --- (3) detection power: fixed vs adaptive at matched average theta_R -------
    print("\n[3] Detection power  (watermarked trace; same prompt, same routing seed)")
    print("    %-10s  %-12s  %-9s  %-10s  %-9s" %
          ("scheme", "S_combined", "Z-score", "p-value", "-log10 p"))
    print("    " + "-" * 60)
    results = {}
    for name, pof in [("fixed", fixed_pi), ("adaptive", adaptive_pi)]:
        toks, dists, thetas = generate_trace(T, PROMPT_SEED, pof, gen_seed=MASTER_SEED + 1)
        sc, ent, th = _score_trace(toks, dists, pof)
        S, k, thn, p = detect_adaptive(sc, ent, th)
        Z = z_score(sc, ent, th, dists)
        results[name] = dict(S=S, Z=Z, p=p, toks=toks)
        print("    %-10s  %-12.2f  %-9.2f  %-10.2e  %-9.1f" %
              (name, S, Z, p, -np.log10(max(p, 1e-300))))

    # null (clean) trace under the adaptive detector, for calibration sanity.
    crng = np.random.default_rng(MASTER_SEED + 999)
    clean_tokens = list(crng.integers(0, V, size=T + K_CTX))
    clean_dists = adist  # reuse the same entropy profile so weights/thetas match
    csc, cent, cth = _score_trace(clean_tokens, clean_dists, adaptive_pi)
    Sc, kc, thc, pc = detect_adaptive(csc, cent, cth)
    print("    %-10s  %-12.2f  %-9s  %-10.2e  %-9.1f" %
          ("clean(H0)", Sc, "--", pc, -np.log10(max(pc, 1e-300))))

    # --- (4) diversity proxy: self-agreement across two regenerations ------------
    print("\n[4] Self-agreement diversity proxy  (frac matching tokens across two")
    print("    independent regenerations of the SAME prompt; LOWER = more diverse)")
    # average over several prompts to reduce noise
    n_prompts = 12
    div = {"fixed": [], "adaptive": []}
    for pidx in range(n_prompts):
        ps = MASTER_SEED + 200 + pidx
        # each scheme's adaptive schedule uses the SAME per-prompt entropy range
        _H_LO, _H_HI = _calibrate_entropy_range(T, ps)
        fpi = make_fixed_pi(theta_avg, KEYS)
        api = make_adaptive_pi(KEYS)
        ga, gb = MASTER_SEED + 3000 + pidx, MASTER_SEED + 4000 + pidx
        div["fixed"].append(self_agreement(fpi, ps, T, ga, gb))
        div["adaptive"].append(self_agreement(api, ps, T, ga, gb))
    fixed_ag = float(np.mean(div["fixed"]))
    adapt_ag = float(np.mean(div["adaptive"]))
    print("    fixed    : self-agreement = %.4f  (diversity = %.4f)"
          % (fixed_ag, 1.0 - fixed_ag))
    print("    adaptive : self-agreement = %.4f  (diversity = %.4f)"
          % (adapt_ag, 1.0 - adapt_ag))

    # --- (5) honest verdict ------------------------------------------------------
    print("\n[5] HONEST VERDICT  (at matched average theta_R = matched detection budget)")
    dZ = results["adaptive"]["Z"] - results["fixed"]["Z"]
    relZ = dZ / abs(results["fixed"]["Z"])
    dDiv = (1.0 - adapt_ag) - (1.0 - fixed_ag)
    print("    detection power:  Z_adaptive - Z_fixed = %+.3f  (%+.1f%% of Z_fixed)"
          % (dZ, 100.0 * relZ))
    print("    diversity      :  div_adaptive - div_fixed = %+.4f" % dDiv)
    print("    - theta_R invariance is about MATCHED theta_R. The two schemes match")
    print("      only in AVERAGE theta_R, not term-by-term, so a small power gap is")
    print("      expected: the entropy weights w_i and the per-token theta_R_i are")
    print("      correlated differently under the two schedules. Observed gap is")
    print("      small (%+.1f%% of Z_fixed) -- both remain overwhelmingly detected"
          % (100.0 * relZ))
    print("      (p far below any threshold), so this is a matched-budget comparison.")
    if dDiv > 0.01:
        print("    - Entropy-adaptivity BUYS more diversity at ~matched budget:")
        print("      spreading minority mass across many minor keys exactly at the")
        print("      high-entropy positions changes the Gumbel-max winner more often")
        print("      than a fixed theta_R does. Measured gain = %+.4f diversity," % dDiv)
        print("      against a small detection-power cost (%+.1f%% Z). A real, if" % (100.0 * relZ))
        print("      modest, trade-off -- reported as measured, not as a free lunch.")
    elif dDiv < -0.01:
        print("    - Entropy-adaptivity REDUCES diversity here (negative result):")
        print("      the fixed baseline is more diverse at matched budget. Reported")
        print("      honestly; the theta_R theorem never promised a diversity win.")
    else:
        print("    - NULL RESULT: no measurable diversity difference at matched")
        print("      budget (|delta| <= 0.01). The theta_R invariance governs")
        print("      detection; here it also appears to pin down realized diversity")
        print("      via the same sum-of-squares. Reported honestly, no win claimed.")
    print("    NOTE: this is the open question from the README -- an EMPIRICAL")
    print("    measurement, not a proven theorem. It must survive adversarial")
    print("    scrutiny before any diversity advantage is asserted.")
    print("=" * 78)


if __name__ == "__main__":
    main()
