"""
Task 3 - middle_ground level
============================
LOCALIZED watermarking (TextSeal, section 3.3): only SOME contiguous spans of a
document are Gumbel-max watermarked and the rest is plain sampling. A single
global test suffers from DILUTION (background tokens drown one span in a long
document) and FRAGMENTATION (scattered spans a global test is blind to). This
file reproduces TextSeal's geometric-cover localization search + adaptive
3-strategy ensemble significance on top of the real single-key Gumbel-max base
scheme, all self-contained in numpy. See ../paper/summary.md (verified, HIGH
confidence) -- this implements the `middle_ground` row of its reproduction map.

Base scheme (Aaronson & Kirchner / TextSeal section 3.1, numpy toy):
  embed    x_t = argmax_v R_v^(1/p_v),  R_v = PRF(v, context, key) in [0,1)
  score    s_i = -ln(1 - R_i)          (per emitted token, from recomputed R_i)
  under H0 S_T = sum s_i ~ Gamma(T, 1); exact p-value = Q(T, s) upper-incomplete
           gamma ratio (integer-shape closed form used here).

Localization (section 3.3):
  - geometric cover search: dyadic window lengths L in {L_min, 2 L_min, ...} <= n,
    slid at half-length offsets; window score sums in O(1) via a prefix-sum array.
  - greedy extraction: repeatedly take the lowest-p-value window, mask it, recurse
    on the residual tokens, up to Y_max zones.
  - adaptive ensemble: best (min) of p_global, p_single (x M), p_multi (x C(M,y) x
    Y_max), all times a flat k=3 multiple-testing correction.

Run:  python3 localized_watermark.py
Deps: numpy
"""
import math

import numpy as np

RNG = np.random.default_rng(0)

V = 4000            # toy vocabulary size
CTX = 4             # context window (last CTX tokens seed the PRF)
KEY = 1234567       # secret watermark key
L_MIN = 32          # smallest dyadic candidate-window length
Y_MAX = 5           # max number of extracted zones


# --------------------------------------------------------------------------- #
# Gumbel-max watermark: PRF, embedding, per-token detection scores
# --------------------------------------------------------------------------- #
def prf(context, key=KEY):
    """R_v = PRF(v, context, key) in [0,1) for every vocab token v.

    Deterministic given (context, key): the detector recomputes the identical
    vector, which is what makes Gumbel-max detection possible without the model.
    """
    h = key & 0xFFFFFFFF
    for tok in context:
        h = (h * 1000003 + int(tok) + 1) & 0xFFFFFFFF
    return np.random.default_rng(h).random(V)


def sample_plain(logits):
    """Unwatermarked next token: ordinary softmax sampling."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(RNG.choice(V, p=p))


def sample_watermarked(logits, context):
    """Gumbel-max next token: x_t = argmax_v R_v^(1/p_v)."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    R = prf(context)
    # argmax_v R_v^(1/p_v) == argmax_v (1/p_v) * ln R_v (both sides ln, R in (0,1))
    return int(np.argmax(np.log(R) / p))


def build_document(n, wm_spans):
    """Generate n tokens; positions inside any [start,end) span are watermarked.

    Returns the token list. Logits are fresh random per step (toy proxy for a
    language model's next-token distribution) so tokens carry real entropy.
    """
    def is_wm(i):
        return any(s <= i < e for s, e in wm_spans)

    toks = [int(RNG.integers(V))]
    for i in range(1, n):
        # peakier logits => lower entropy => a weaker, dilutable per-token
        # watermark signal (Prop. 3: detectability grows with entropy), so the
        # dilution/fragmentation curves separate instead of saturating.
        logits = 4.0 * RNG.normal(size=V)
        ctx = toks[-CTX:]
        if is_wm(i):
            toks.append(sample_watermarked(logits, ctx))
        else:
            toks.append(sample_plain(logits))
    return toks


def token_scores(toks):
    """s_i = -ln(1 - R_i) for each emitted token, recomputing R_i from context.

    s_i is scored for tokens i >= 1 (token 0 has no context). Returns an array of
    length n-1 aligned so index j corresponds to emitted token j+1.
    """
    s = np.empty(len(toks) - 1)
    for i in range(1, len(toks)):
        ctx = toks[max(0, i - CTX):i]
        R_i = prf(ctx)[toks[i]]
        R_i = min(R_i, 1.0 - 1e-12)
        s[i - 1] = -math.log(1.0 - R_i)
    return s


# --------------------------------------------------------------------------- #
# Exact p-value: upper-incomplete Gamma ratio Q(T, x) for integer shape T
# --------------------------------------------------------------------------- #
def gamma_sf_int(x, k):
    """P(Gamma(k,1) > x) for integer k>=1: e^-x * sum_{j=0}^{k-1} x^j / j!.

    Numerically stable via the cumulative-term recurrence. Falls back to a
    Wilson-Hilferty normal approximation if k is large enough that the closed
    form loses precision.
    """
    k = int(k)
    if k < 1:
        return 1.0
    if x <= 0:
        return 1.0
    if k <= 400:
        # accumulate in log space: term_j = x^j / j!, tracked as ln(term_j),
        # so e^-x * sum_j term_j never overflows the intermediate terms.
        ln_term = 0.0                     # ln of j = 0 term (x^0 / 0! = 1)
        ln_terms = [0.0]
        for j in range(1, k):
            ln_term += math.log(x) - math.log(j)
            ln_terms.append(ln_term)
        m = max(ln_terms)
        # ln(sum term_j) = m + ln(sum exp(ln_term - m))
        ln_sum = m + math.log(sum(math.exp(t - m) for t in ln_terms))
        val = math.exp(ln_sum - x)
        if val > 0.0:
            return min(1.0, val)
    # Wilson-Hilferty: (X/k)^(1/3) ~ Normal(1 - 2/(9k), 2/(9k))
    c = 2.0 / (9.0 * k)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - c)) / math.sqrt(c)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def pvalue(score_sum, n_tokens):
    """Exact watermark p-value for a token count and raw score sum."""
    return gamma_sf_int(score_sum, n_tokens)


def neg_log10(p):
    return -math.log10(max(p, 1e-300))


# --------------------------------------------------------------------------- #
# Geometric cover search + greedy multi-zone extraction (section 3.3)
# --------------------------------------------------------------------------- #
def candidate_windows(n, l_min=L_MIN):
    """Dyadic lengths L in {l_min, 2 l_min, ...} <= n, slid at half-L offsets.

    Returns list of (start, end) half-open index ranges into the score array.
    """
    wins = []
    L = l_min
    while L <= n:
        step = max(1, L // 2)
        start = 0
        while start + L <= n:
            wins.append((start, start + L))
            start += step
        # ensure the tail window flush with the end is included
        if wins and wins[-1][1] != n and n - L >= 0:
            wins.append((n - L, n))
        L *= 2
    if not wins:
        wins.append((0, n))
    # dedupe
    return sorted(set(wins))


def window_pvalues(prefix, wins):
    """p-value of every candidate window using the prefix-sum array (O(1) each)."""
    out = []
    for (a, b) in wins:
        ssum = prefix[b] - prefix[a]
        out.append(pvalue(ssum, b - a))
    return out


def greedy_zones(s, wins, y_max=Y_MAX, l_min=L_MIN):
    """Greedily extract up to y_max most-significant, non-overlapping zones.

    Recomputes each surviving window's p-value on the *residual* (unmasked)
    tokens each round -- masked positions are dropped from that window's sum and
    count -- then flags the best window and masks it.
    """
    n = len(s)
    prefix = np.concatenate([[0.0], np.cumsum(s)])
    masked = np.zeros(n, dtype=bool)
    # prefix of the mask lets us count masked tokens in a window in O(1)
    zones = []
    for _ in range(y_max):
        mask_prefix = np.concatenate([[0.0], np.cumsum(masked.astype(float))])
        best = None
        for (a, b) in wins:
            n_masked = mask_prefix[b] - mask_prefix[a]
            m = (b - a) - int(round(n_masked))
            if m < l_min:
                continue
            # residual score sum: subtract masked tokens' scores
            ssum = (prefix[b] - prefix[a])
            if n_masked > 0:
                ssum -= s[a:b][masked[a:b]].sum()
            p = pvalue(ssum, m)
            if best is None or p < best[0]:
                best = (p, a, b, ssum, m)
        if best is None:
            break
        p, a, b, ssum, m = best
        # only keep a zone that is at least mildly significant on its own
        if p >= 0.5:
            break
        zones.append((a, b, ssum, m, p))
        masked[a:b] = True
    return zones


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
def naive_global_neglogp(s):
    """Naive detector: one Gamma test over the whole document's raw score sum."""
    return neg_log10(pvalue(s.sum(), len(s)))


def ensemble_neglogp(s, l_min=L_MIN, y_max=Y_MAX):
    """Adaptive 3-strategy ensemble significance (best corrected p-value).

    p_global : whole-document test.
    p_single : best single candidate window, x M (searched-windows Bonferroni).
    p_multi  : combined test over the y extracted zones, x C(M,y) x Y_max.
    All three x 3 for the flat 3-way multiple-testing correction (Eq. 7).
    Returns -log10 of the smallest corrected p-value, plus a small diagnostic.
    """
    n = len(s)
    prefix = np.concatenate([[0.0], np.cumsum(s)])
    wins = candidate_windows(n, l_min)
    M = len(wins)

    # strategy 1: global
    p_global = pvalue(s.sum(), n)

    # strategy 2: single best window (Bonferroni over M searched windows)
    wp = window_pvalues(prefix, wins)
    p_single_raw = min(wp)
    p_single = min(1.0, p_single_raw * M)

    # strategy 3: multi-zone
    zones = greedy_zones(s, wins, y_max, l_min)
    y = len(zones)
    if y > 0:
        combined_score = sum(z[2] for z in zones)
        combined_tokens = sum(z[3] for z in zones)
        p_multi_raw = pvalue(combined_score, combined_tokens)
        penalty = math.comb(M, y) * y_max
        p_multi = min(1.0, p_multi_raw * penalty)
    else:
        p_multi = 1.0

    # flat k=3 multiple-testing correction across the three strategies
    corrected = min(p_global * 3, p_single * 3, p_multi * 3)
    return neg_log10(corrected), {
        "M": M,
        "zones": y,
        "global": neg_log10(min(1.0, p_global * 3)),
        "single": neg_log10(min(1.0, p_single * 3)),
        "multi": neg_log10(min(1.0, p_multi * 3)),
    }


# --------------------------------------------------------------------------- #
# Demonstrations mirroring paper Figure 3
# --------------------------------------------------------------------------- #
def demo_dilution():
    """Fig. 3 left: fix a watermarked span, grow the surrounding document."""
    span_len = 300
    sizes = [400, 800, 1600, 3200, 6400]
    print("(a) DILUTION -- fixed", span_len, "watermarked tokens, growing document")
    print(f"  {'n_total':>8} {'wm_frac':>8} {'naive -log10p':>15} {'ensemble -log10p':>18}")
    for n in sizes:
        start = (n - span_len) // 2
        toks = build_document(n, [(start, start + span_len)])
        s = token_scores(toks)
        naive = naive_global_neglogp(s)
        ens, _ = ensemble_neglogp(s)
        frac = span_len / n
        print(f"  {n:>8} {frac:>8.3f} {naive:>15.2f} {ens:>18.2f}")


def demo_fragmentation():
    """Fig. 3 right: fix total watermarked tokens, split into K fragments."""
    n = 4000
    total_wm = 600
    print("\n(b) FRAGMENTATION -- fixed", total_wm, "watermarked tokens in",
          n, "-token doc, split into K")
    print(f"  {'K':>3} {'frag_len':>9} {'naive -log10p':>15} {'ensemble -log10p':>18}")
    for K in (1, 2, 3, 5):
        frag = total_wm // K
        # scatter K fragments evenly, each surrounded by unwatermarked buffer
        spans = []
        gap = (n - total_wm) // (K + 1)
        pos = gap
        for _ in range(K):
            spans.append((pos, pos + frag))
            pos += frag + gap
        toks = build_document(n, spans)
        s = token_scores(toks)
        naive = naive_global_neglogp(s)
        ens, _ = ensemble_neglogp(s)
        print(f"  {K:>3} {frag:>9} {naive:>15.2f} {ens:>18.2f}")


def main():
    # sanity: an all-watermarked vs all-plain document should separate cleanly
    wm = token_scores(build_document(400, [(0, 400)]))
    plain = token_scores(build_document(400, []))
    print("sanity check (400-token documents):")
    print(f"  fully watermarked -log10p : {naive_global_neglogp(wm):>8.2f}")
    print(f"  fully unwatermarked -log10p: {naive_global_neglogp(plain):>8.2f}")
    print(f"  mean score wm={wm.mean():.3f}  plain={plain.mean():.3f}  (H0 mean=1.0)\n")

    demo_dilution()
    demo_fragmentation()

    print("\nEnsemble (geometric cover + greedy zones + 3-way Bonferroni) stays "
          "detectable under dilution/fragmentation where the naive global test "
          "collapses -- mirrors TextSeal Fig. 3 (see ../paper/summary.md 3.3).")


if __name__ == "__main__":
    main()
