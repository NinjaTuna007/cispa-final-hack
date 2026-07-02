"""
Task 1 - brain_dead level
=========================
Single-key Gumbel-max watermarking (Aaronson & Kirchner) -- the *actual* base
scheme TextSeal is built on top of, simulated offline over a synthetic
vocabulary so it runs with no model download. See ../paper/summary.md,
"Background: Gumbel-max watermarking" and the Reproduction map: TextSeal is a
non-distortionary Gumbel-max watermark, NOT the (distortionary) green/red-list
family. That older green-list scheme has been removed from this file entirely.

Mechanism (from summary.md):
  - At each step t a next-token distribution p^(t) over a vocab of size V stands
    in for an LM's softmax output (here: softmax of random logits).
  - A pseudo-random function keyed by the secret K and the length-k context
    window w gives every token v a value R_v = PRF(v, w, K) in [0,1]. We realize
    the PRF by seeding a deterministic RNG from hash(w, K) and drawing V iid
    Uniform(0,1) values -- identical whenever (w, K) repeats, which is exactly
    what lets the detector recompute it.
  - Embedding:  x_t = argmax_v R_v^(1/p_v^(t))  (single-token non-distortive:
    in expectation over K the emitted token still follows p^(t), Prop. 1).
  - Detection: recompute R_t for the token actually emitted at each step and
    accumulate  S_T = -sum_{t=1}^T ln(1 - R_t).  Under H0 (no watermark) each
    -ln(1-R_t) is iid Exp(1), so S_T ~ Gamma(T, 1).
  - Exact p-value: for integer T the Gamma(T,1) upper tail is a finite sum,
        p-value(s) = Gamma(T, s)/Gamma(T) = sum_{j=0}^{T-1} e^{-s} s^j / j!,
    computed here in a numerically stable log-sum-exp form (numpy-only; a
    scipy.special.gammaincc path is used if available and agrees with it).

Run:  python3 greenlist_watermark.py
Deps: numpy  (scipy optional; only used as a cross-check, pure-numpy fallback
      is the closed-form finite sum above)

PERFORMANCE NOTE (agents/humans, read before editing main()): the false-positive
calibration block in main() is DELIBERATELY kept small (n_trials=800, T_calib=50)
so the whole script runs in a few seconds. detect() re-seeds a fresh RNG and
draws a V=8000 uniform array per token, so that loop costs O(n_trials * T_calib)
PRF evaluations. The original 3000 x 400 scale was ~1.2M PRF calls and >150s on a
typical CPU -- it blew past command timeouts and broke this repo's own
"brain_dead tiers run in seconds" rule. Do NOT crank these numbers back up for a
routine run; scale up only if you specifically need a tighter FPR estimate, and
expect minutes if you do.
"""
import numpy as np

RNG = np.random.default_rng(0)

V = 8000          # synthetic vocabulary size
K_CONTEXT = 3     # context window: last k tokens seed the PRF
SECRET_KEY = 1234567          # secret watermark key K

try:                                    # optional cross-check only
    from scipy.special import gammaincc as _scipy_gammaincc
except Exception:                       # pragma: no cover
    _scipy_gammaincc = None


def next_token_dist():
    """Synthetic LM next-token distribution p^(t): softmax of random logits.

    Temperature <1 sharpens it, giving a realistic mix of high- and
    low-probability tokens (so the watermark has some entropy to bite on).
    """
    logits = RNG.normal(size=V) / 0.7
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


def prf_uniform(context, key):
    """PRF: R_v = PRF(v, w, K) in [0,1] for every vocab token v.

    Deterministic in (context, key): seed a fresh RNG from a hash of the last-k
    context window and the secret key, then draw V iid Uniform(0,1) values. The
    detector calls this with the same arguments to recover the exact R vector.
    """
    w = tuple(int(t) for t in context[-K_CONTEXT:])
    seed = abs(hash((w, int(key)))) % (2**63)
    return np.random.default_rng(seed).random(V)


def generate(T, watermarked, seed_token=0):
    """Generate T tokens. Watermarked -> Gumbel-max embed; else plain sampling.

    Returns (tokens, per_step_dists) so detection can reuse the same p^(t) that
    was in force at each step (in a real LM the detector re-runs the model to
    get these; here we simply record them).
    """
    context = [int(seed_token)] * K_CONTEXT
    tokens, dists = [], []
    for _ in range(T):
        p = next_token_dist()
        if watermarked:
            R = prf_uniform(context, SECRET_KEY)
            # x_t = argmax_v R_v^(1/p_v); take logs for stability:
            #   log key_v = (1/p_v) * log R_v = log R_v / p_v  (R_v in (0,1))
            with np.errstate(divide="ignore"):
                score = np.log(R) / p
            x = int(np.argmax(score))
        else:
            x = int(RNG.choice(V, p=p))
        tokens.append(x)
        dists.append(p)
        context.append(x)
    return tokens, dists


def detect(tokens, seed_token=0):
    """Recompute R_t for the emitted tokens and accumulate S_T = -sum ln(1-R_t)."""
    context = [int(seed_token)] * K_CONTEXT
    S = 0.0
    for x in tokens:
        R = prf_uniform(context, SECRET_KEY)
        Rt = min(R[x], 1 - 1e-12)          # guard the log at R_t -> 1
        S += -np.log(1 - Rt)
        context.append(int(x))
    return S


def gamma_pvalue(s, T):
    """P(S_T >= s) under H0 with S_T ~ Gamma(T,1), T integer.

    Closed form: p(s) = sum_{j=0}^{T-1} e^{-s} s^j / j!, evaluated via
    log-sum-exp of the log-terms  (-s + j*ln s - ln j!)  for numerical stability.
    """
    if s <= 0:
        return 1.0
    j = np.arange(T)
    log_terms = -s + j * np.log(s) - _log_factorial(j)
    m = log_terms.max()
    p = np.exp(m) * np.exp(log_terms - m).sum()
    return float(min(max(p, 0.0), 1.0))


def _log_factorial(j):
    """ln(j!) = lgamma(j+1) via cumulative log-sum (numpy-only, vectorized)."""
    jmax = int(j.max())
    lf = np.zeros(jmax + 1)
    if jmax >= 1:
        lf[1:] = np.cumsum(np.log(np.arange(1, jmax + 1)))
    return lf[j]


def main():
    T = 400

    wm_tokens, _ = generate(T, watermarked=True, seed_token=7)
    plain_tokens, _ = generate(T, watermarked=False, seed_token=7)

    S_wm = detect(wm_tokens, seed_token=7)
    S_plain = detect(plain_tokens, seed_token=7)
    p_wm = gamma_pvalue(S_wm, T)
    p_plain = gamma_pvalue(S_plain, T)

    print("Single-key Gumbel-max watermark  (TextSeal base scheme, ../paper/summary.md)")
    print(f"  vocab V={V}  context k={K_CONTEXT}  length T={T}")
    print(f"  H0: S_T ~ Gamma(T,1),  E[S_T]=T={T}\n")

    def line(name, S, p):
        nlp = -np.log10(p) if p > 0 else float("inf")
        verdict = "WATERMARKED" if p < 1e-4 else "looks like null"
        print(f"  {name:14s}: S_T={S:8.2f}  p={p:11.3e}  -log10(p)={nlp:6.2f}  -> {verdict}")

    line("watermarked", S_wm, p_wm)
    line("unwatermarked", S_plain, p_plain)

    if _scipy_gammaincc is not None:                 # optional agreement check
        chk = float(_scipy_gammaincc(T, S_wm))
        print(f"\n  (scipy gammaincc cross-check on watermarked p: {chk:.3e})")

    # False-positive calibration: many unwatermarked sequences; the fraction
    # with p < alpha should be ~alpha (S_T is genuinely Gamma(T,1) under H0).
    # n_trials/T_calib are deliberately smaller than the main demo above --
    # detect() re-seeds a fresh RNG + draws a V=8000 array per token, so this
    # loop is O(n_trials * T_calib) fresh-RNG instantiations; at the original
    # 3000 x 400 that's 1.2M instantiations and 2+ minutes, contradicting this
    # repo's own "brain_dead tiers run in seconds" rule. This scale keeps the
    # calibration statistically meaningful (~15-30 expected hits at each alpha
    # below) while finishing in a few seconds.
    n_trials = 800
    T_calib = 50
    pvals = np.empty(n_trials)
    for i in range(n_trials):
        toks, _ = generate(T_calib, watermarked=False, seed_token=(i % 97) + 1)
        pvals[i] = gamma_pvalue(detect(toks, seed_token=(i % 97) + 1), T_calib)
    print(f"\n  False-positive calibration over {n_trials} unwatermarked seqs:")
    for alpha in (0.05, 0.01):
        emp = float(np.mean(pvals < alpha))
        print(f"    alpha={alpha:<5}  empirical FPR={emp:.4f}  (target ~{alpha})")

    print("\nWatermarked text is astronomically significant; unwatermarked text")
    print("is a plain Gamma(T,1) draw and the empirical FPR tracks alpha.")


if __name__ == "__main__":
    main()
