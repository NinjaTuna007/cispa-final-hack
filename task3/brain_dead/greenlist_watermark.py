"""
Task 3 - brain_dead level
=========================
The canonical LLM watermark (Kirchenbauer et al.), simulated offline over a
synthetic vocabulary so it runs with no model download. This is the base layer
TextSeal is (almost certainly) built on. VERIFIED statistics; NOT TextSeal's
localized/distillation contributions (see ../paper/summary.md, UNVERIFIED).

Scheme:
  - Each step, hash the previous token to seed a "green list" = a random gamma
    fraction of the vocab.
  - A watermarked generator biases sampling toward green tokens (logit bump delta).
  - Detector counts green tokens; under the null (no watermark) the green rate is
    ~gamma, so  z = (green - gamma*T) / sqrt(gamma*(1-gamma)*T)  is ~N(0,1).
    Large z => watermarked.

Run:  python greenlist_watermark.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)
V, GAMMA = 5000, 0.5


def green_set(prev_token):
    r = np.random.default_rng(prev_token)      # keyed by previous token
    k = int(GAMMA * V)
    return set(r.choice(V, size=k, replace=False).tolist())


def generate(T, delta, watermarked):
    """delta=0 or watermarked=False -> uniform (null) text."""
    toks = [int(RNG.integers(V))]
    for _ in range(T):
        logits = RNG.normal(size=V)            # stand-in for LM logits
        if watermarked:
            g = np.array(sorted(green_set(toks[-1])))
            logits[g] += delta
        p = np.exp(logits - logits.max()); p /= p.sum()
        toks.append(int(RNG.choice(V, p=p)))
    return toks


def detect(toks):
    green = sum(1 for i in range(1, len(toks)) if toks[i] in green_set(toks[i - 1]))
    T = len(toks) - 1
    z = (green - GAMMA * T) / np.sqrt(GAMMA * (1 - GAMMA) * T)
    return green, T, z


def main():
    wm = generate(300, delta=2.5, watermarked=True)
    hu = generate(300, delta=0.0, watermarked=False)
    for name, toks in [("watermarked", wm), ("unwatermarked", hu)]:
        g, T, z = detect(toks)
        print(f"{name:14s}: green {g}/{T}  z={z:6.2f}  "
              f"{'DETECTED' if z > 4 else 'not detected'}")
    print("\nHigh z on watermarked text, ~0 on null. This is the base layer; "
          "TextSeal's localization/distillation parts are the higher tiers.")


if __name__ == "__main__":
    main()
