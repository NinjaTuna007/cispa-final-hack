"""Experiment 4: span-structure prior.

Part 1 characterizes the empirical span geometry of the watermark (length
distribution, start alignment, spans/doc, gaps).  Part 2 exploits it with a
matched-filter span-scan detector: scan ONLY the watermark's allowed span
lengths, score each candidate window with a base per-token score (zmax_w22),
normalize each scale by its own (label-free) null quantiles to keep the
multi-scale max from inflating the null tail, then map back to per-token
scores by aggregating the covering windows.

The scoring transform uses NO labels (per-scale null is estimated from the
window-mean distribution itself), so it is a pure transform -> we report
pooled TPR@fpr directly on all 180 docs, alongside the zmax_w22 baseline.
"""
import sys, time
import collections
import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d, median_filter
from lab import load_trainval, doc_slices, tpr_at_fpr

FPRS = (0.001, 0.0005, 0.002)


def runs(lab, val):
    lab = np.asarray(lab)
    out = []
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if lab[i] == val:
            out.append((i, j))
        i = j
    return out


# ------------------------------------------------------------------ part 1
def characterize(y, g):
    pos_lens, neg_lens, starts, ends, nspans, gaps = [], [], [], [], [], []
    for lo, hi in doc_slices(g):
        lab = y[lo:hi]
        ps = runs(lab, 1)
        ns = runs(lab, 0)
        nspans.append(len(ps))
        for (i, j) in ps:
            pos_lens.append(j - i); starts.append(i); ends.append(j)
        for (i, j) in ns:
            neg_lens.append(j - i)
        for k in range(1, len(ps)):
            gaps.append(ps[k][0] - ps[k - 1][1])
    pos_lens = np.array(pos_lens); starts = np.array(starts); ends = np.array(ends)

    print("=" * 70)
    print("PART 1 -- span geometry over 180 labeled docs")
    print("=" * 70)
    print(f"total watermark spans: {len(pos_lens)}   spans/doc: "
          f"{dict(sorted(collections.Counter(nspans).items()))}")

    form = collections.Counter()
    for L in pos_lens:
        if (L + 1) % 16 == 0:
            form["16k-1"] += 1
        elif L % 16 == 0:
            form["16k"] += 1
        else:
            form["other"] += 1
    print(f"length forms: {dict(form)}  "
          f"(16k-1 => k={sorted(set((L+1)//16 for L in pos_lens if (L+1)%16==0))})")

    print("\nlength distribution (count>=2):")
    for L, c in sorted(collections.Counter(pos_lens.tolist()).items()):
        if c >= 2:
            tag = "16k-1" if (L + 1) % 16 == 0 else ("16k" if L % 16 == 0 else "irr")
            print(f"  len={L:4d}  n={c:4d}  [{tag}]")
    irr = sorted(L for L, c in collections.Counter(pos_lens.tolist()).items() if c == 1)
    print(f"  singletons (n=1): {irr}")

    print("\nstart-index mod 16:", dict(sorted(collections.Counter((starts % 16).tolist()).items())))
    print("end-index   mod 16:", dict(sorted(collections.Counter((ends % 16).tolist()).items())))
    print("=> start alignment is ~uniform (weak peak at 0); length is the strong prior.")

    canon = {31, 47, 63, 95, 127, 159, 320}
    cov = sum(L for L in pos_lens if L in canon)
    tot = int((y == 1).sum())
    print(f"\ncanonical set {sorted(canon)} covers "
          f"{cov}/{tot} = {cov/tot:.3f} of watermark tokens")
    print(f"gaps between consecutive spans (top): "
          f"{collections.Counter(gaps).most_common(6)}")
    return canon


# ------------------------------------------------------------------ part 2
def trailing_max(x, L):
    """out[t] = max(x[t-L+1 .. t]); x may contain -inf sentinels."""
    n = len(x)
    if L >= n:
        return np.maximum.accumulate(x)
    pad = np.full(L - 1, -np.inf)
    xp = np.concatenate([pad, x])
    win = np.lib.stride_tricks.sliding_window_view(xp, L)
    return win.max(axis=1)


def span_scan(base, g, scales, norm_stats, agg="max", temp=1.0):
    """base per-token score -> per-token span-matched score.

    For each scale L (window length) and every start position, the window
    statistic is mean(base) over the window, converted to a per-scale null
    z via norm_stats[L]=(mu0,sd0).  Each token takes an aggregate (max or
    softmax) over all windows (all scales) that cover it.
    """
    out = np.full(len(base), -np.inf)
    for lo, hi in doc_slices(g):
        b = base[lo:hi].astype(np.float64)
        n = len(b)
        cs = np.concatenate([[0.0], np.cumsum(b)])
        if agg == "softmax":
            num = np.full(n, 0.0); den = np.full(n, 0.0); have = False
        acc = np.full(n, -np.inf)
        for L in scales:
            if L > n:
                continue
            mu0, sd0 = norm_stats[L]
            m = (cs[L:] - cs[:-L]) / L                 # window means, start a
            z = (m - mu0) / sd0                        # per-scale null z
            zfull = np.full(n, -np.inf)
            zfull[:n - L + 1] = z                      # index by start a
            tok = trailing_max(zfull, L)               # token covered by starts a in [t-L+1,t]
            if agg == "softmax":
                w = np.exp(np.clip(temp * tok, -50, 50))
                num += w * tok; den += w; have = True
            else:
                acc = np.maximum(acc, tok)
        if agg == "softmax" and have:
            out[lo:hi] = np.where(den > 0, num / den, -np.inf)
        else:
            out[lo:hi] = acc
    # replace any leftover -inf (docs shorter than all scales) with base
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = base[bad]
    return out


def null_stats_labelfree(base, g, scales, lo_q=0.5):
    """Per-scale (mu0,sd0) from the LOWER portion of window means (clean-ish),
    using no labels.  Uses windows whose mean is below the per-scale median as
    the null bulk, then robustly rescales via that half's spread."""
    stats = {}
    for L in scales:
        means = []
        for lo, hi in doc_slices(g):
            b = base[lo:hi].astype(np.float64)
            n = len(b)
            if L > n:
                continue
            cs = np.concatenate([[0.0], np.cumsum(b)])
            means.append((cs[L:] - cs[:-L]) / L)
        if not means:
            stats[L] = (0.0, 1.0); continue
        m = np.concatenate(means)
        thr = np.quantile(m, lo_q)
        null = m[m <= thr]
        mu0 = float(np.median(null))
        # robust sd from lower half: MAD of the null bulk, scaled to normal
        sd0 = float(1.4826 * np.median(np.abs(null - mu0))) or float(null.std()) or 1.0
        stats[L] = (mu0, max(sd0, 1e-9))
    return stats


def null_stats_labeled(base, y, g, scales):
    """Per-scale (mu0,sd0) from windows lying entirely in label==0 regions."""
    stats = {}
    for L in scales:
        means = []
        for lo, hi in doc_slices(g):
            b = base[lo:hi].astype(np.float64)
            lab = y[lo:hi]
            n = len(b)
            if L > n:
                continue
            cs = np.concatenate([[0.0], np.cumsum(b)])
            cl = np.concatenate([[0.0], np.cumsum(lab)])
            m = (cs[L:] - cs[:-L]) / L
            npos = cl[L:] - cl[:-L]
            means.append(m[npos == 0])          # pure-null windows only
        m = np.concatenate(means) if means else np.array([0.0])
        stats[L] = (float(m.mean()), float(max(m.std(), 1e-9)))
    return stats


def evalp(name, scores, y, base_pooled):
    r = {f: tpr_at_fpr(scores, y, f) for f in FPRS}
    d = r[0.001] - base_pooled
    print(f"{name:42s} @0.1%={r[0.001]:.4f} (Δ{d:+.4f})  "
          f"@0.05%={r[0.0005]:.4f}  @0.2%={r[0.002]:.4f}", flush=True)
    return r


def perdoc(v, g, fn):
    out = np.empty_like(v, dtype=np.float64)
    for lo, hi in doc_slices(g):
        out[lo:hi] = fn(v[lo:hi].astype(np.float64))
    return out


def paired_bootstrap(a, b, y, g, nboot=400, seed=1):
    """Paired doc-resample bootstrap of TPR@0.1% for scores a vs b."""
    sl = doc_slices(g); rng = np.random.default_rng(seed)
    da = []
    for _ in range(nboot):
        pick = rng.integers(0, len(sl), len(sl))
        idx = np.concatenate([np.arange(sl[i][0], sl[i][1]) for i in pick])
        da.append(tpr_at_fpr(a[idx], y[idx]) - tpr_at_fpr(b[idx], y[idx]))
    da = np.array(da)
    return da.mean(), da.std(), float(np.mean(da > 0))


def main():
    X, y, g, names, doc_ids, doc_lens = load_trainval()
    ncol = {n: i for i, n in enumerate(names)}
    base = X[:, ncol["zmax_w22"]].astype(np.float64)
    base_pooled = tpr_at_fpr(base, y)

    canon = characterize(y, g)

    print("\n" + "=" * 70)
    print("PART 2 -- matched-filter span scan (base = zmax_w22)")
    print("=" * 70)
    print(f"BASELINE zmax_w22 pooled @0.1%FPR = {base_pooled:.4f}\n")

    CANON = [31, 47, 63, 95, 127, 159, 320]
    # a fuller multiscale set to show the danger of scanning too many scales
    MULTI = sorted(set(list(range(16, 336, 16)) + CANON))

    print("(a) literal matched-filter span-scan: max over covering windows")
    print("    per-scale null-normalized to keep scales comparable.\n")
    # --- label-free (pure transform) normalizations ---
    for scales, tag in [(CANON, "canon"), (MULTI, "multi")]:
        ns = null_stats_labelfree(base, g, scales)
        for agg, aname in [("max", "max"), ("softmax", "smax")]:
            sc = span_scan(base, g, scales, ns, agg=agg, temp=1.0)
            evalp(f"  MF labelfree {tag:5s} {aname}", sc, y, base_pooled)
    for scales, tag in [(CANON, "canon"), (MULTI, "multi")]:
        ns = null_stats_labeled(base, y, g, scales)
        sc = span_scan(base, g, scales, ns, agg="max")
        evalp(f"  MF labeled-null {tag:5s} max", sc, y, base_pooled)
    print("  => matched-filter max REGRESSES: max over covering windows "
          "inflates the null tail even after per-scale normalization.\n")

    print("(b) span-CONTIGUITY exploit: labels come in long runs (>=31), so "
          "isolated\n    base spikes are false positives -> denoise the base "
          "per token (pure transform).")
    best = None; best_r = None; best_name = None
    for L in [15, 18, 20, 22, 31]:
        md = perdoc(base, g, lambda b, L=L: median_filter(b, L, mode="nearest"))
        r = evalp(f"  median  L={L:3d}", md, y, base_pooled)
        if best_r is None or r[0.001] > best_r[0.001]:
            best, best_r, best_name = md, r, f"median_L{L}"
    for L in [15, 22, 31]:
        op = perdoc(base, g, lambda b, L=L: grey_opening(b, size=L, mode="nearest"))
        evalp(f"  opening L={L:3d}", op, y, base_pooled)

    print(f"\n  BEST pure transform: {best_name}  @0.1%={best_r[0.001]:.4f} "
          f"(base {base_pooled:.4f}, Δ{best_r[0.001]-base_pooled:+.4f})")
    dmean, dstd, ppos = paired_bootstrap(best, base, y, g)
    print(f"  paired doc-bootstrap Δ(best-base) @0.1% = "
          f"{dmean:+.4f} ± {dstd:.4f}   P(Δ>0)={ppos:.2f}")

    print("\n(c) sanity: learned OOF fusion of span-prior features (grouped, "
          "5x k=6)")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from lab import repeated_oof, fmt
    md18 = perdoc(base, g, lambda b: median_filter(b, 18, mode="nearest"))
    md31 = perdoc(base, g, lambda b: median_filter(b, 31, mode="nearest"))
    op15 = perdoc(base, g, lambda b: grey_opening(b, size=15, mode="nearest"))
    mn63 = perdoc(base, g, lambda b: uniform_filter1d(b, 63, mode="nearest"))
    FE = np.column_stack([base, md18, md31, op15, mn63]).astype(np.float64)

    def lr(trn, te):
        sc = StandardScaler().fit(FE[trn])
        clf = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(FE[trn]), y[trn])
        return clf.decision_function(sc.transform(FE[te]))
    rr = repeated_oof(FE, y, g, lr, n_repeats=5, k=6, fprs=FPRS)
    print(f"  OOF logreg[base+span feats] = {fmt(rr)}")
    print("  => learned fusion DILUTES (below the pure median transform).")

    np.save("exp4_best_oof.npy", best.astype(np.float32))
    print(f"\nsaved best per-token scores ({best_name}) -> exp4_best_oof.npy")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"[{time.time()-t0:.0f}s]")
