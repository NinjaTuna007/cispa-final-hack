"""
Task 3 - middle_ground level
============================
LOCALIZED watermarking: only SOME spans of a document are watermarked, and the
detector must find WHICH spans — the (inferred) core idea of TextSeal. Uses the
same green-list primitive as brain_dead, plus a sliding-window z-test to
localize the watermark rather than give one global verdict.

STATUS: ✅ runs with real statistics. The green-list scheme is standard; the
mapping to TextSeal's exact localized construction is [TODO] pending the PDF
(../paper/summary.md is UNVERIFIED).

Run:  python localized_watermark.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)
V, GAMMA = 5000, 0.5


def green_set(prev):
    r = np.random.default_rng(prev)
    return set(r.choice(V, size=int(GAMMA * V), replace=False).tolist())


def build_document(T, wm_spans, delta=2.5):
    """Generate T tokens; positions inside any (start,end) in wm_spans are watermarked."""
    def is_wm(i): return any(s <= i < e for s, e in wm_spans)
    toks = [int(RNG.integers(V))]
    for i in range(1, T + 1):
        logits = RNG.normal(size=V)
        if is_wm(i):
            logits[sorted(green_set(toks[-1]))] += delta
        p = np.exp(logits - logits.max()); p /= p.sum()
        toks.append(int(RNG.choice(V, p=p)))
    return toks


def localize(toks, window=40, stride=10, z_thresh=3.0):
    """Slide a window; flag windows whose green-rate z-score exceeds threshold."""
    green_flags = [1 if toks[i] in green_set(toks[i - 1]) else 0
                   for i in range(1, len(toks))]
    flagged = []
    for start in range(0, len(green_flags) - window, stride):
        w = green_flags[start:start + window]
        z = (sum(w) - GAMMA * window) / np.sqrt(GAMMA * (1 - GAMMA) * window)
        if z > z_thresh:
            flagged.append((start + 1, start + window + 1, round(z, 1)))
    return flagged


def main():
    T = 600
    true_spans = [(120, 240), (400, 470)]      # ground-truth watermarked regions
    toks = build_document(T, true_spans)
    flagged = localize(toks)

    print(f"true watermarked spans : {true_spans}")
    print("flagged windows (start, end, z):")
    for f in flagged:
        print(f"   {f}")

    # crude localization score: token-level overlap of flagged vs truth
    def cover(spans):
        s = set()
        for a, b, *_ in spans: s |= set(range(a, b))
        return s
    truth = cover([(a, b) for a, b in true_spans])
    pred = cover(flagged)
    inter = len(truth & pred)
    print(f"\ntoken-level recall     : {inter/len(truth):.2f}")
    print(f"token-level precision  : {inter/max(len(pred),1):.2f}")
    print("[TODO] replace green-list scheme with TextSeal's exact localized "
          "construction once the PDF is read.")


if __name__ == "__main__":
    main()
