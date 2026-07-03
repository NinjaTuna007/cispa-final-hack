"""Per-span family composition: for each contiguous watermarked run in
train+val, compute span-level statistics per channel:
  - mean unigram green fraction (null 0.5)
  - mean KGW green fraction over dedup'd tokens (null 0.25)
  - mean gumbel PRF score (null 1.0 for -ln(1-R)? check wm_detect) over novelty mask
  - mean textseal fused score
A span "belongs" to the family whose statistic is elevated. Reveals family mix
and whether unigram channel is live at all.
"""
import sys
from pathlib import Path
import numpy as np

SOL = Path(__file__).resolve().parent.parent / "solution"
sys.path.insert(0, str(SOL))
sys.path.insert(0, str(SOL / "strategies" / "textseal_gumbel"))
from common import data
import wm_detect as prf

FEAT = SOL / "common" / "feat_cache"


def spans(lab):
    lab = np.asarray(lab, int)
    out = []
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if lab[i] == 1:
            out.append((i, j))
        i = j
    return out


def main():
    # unigram masks for candidate vocab sizes
    import hashlib
    def uni_mask(vocab, key=1873092841, frac=0.5):
        def hfn(x):
            return int.from_bytes(hashlib.sha256(np.int64(x)).digest()[:4], "little")
        rng = np.random.default_rng(hfn(key))
        ng = int(frac * vocab)
        m = np.array([True] * ng + [False] * (vocab - ng))
        rng.shuffle(m)
        return m
    masks = {v: uni_mask(v) for v in [152064, 151665, 151643, 151936]}

    rows = data.load("train") + data.load("validation")
    print(f"{len(rows)} labeled docs")

    recs = []
    for r in rows:
        t = np.asarray(r["token_ids"], np.int64)
        lab = np.asarray(r["labels"], int)
        sg = prf.raw_gumbel(t)
        st = prf.raw_textseal(t)
        mg = prf.novelty_mask(t, prf.GUMBEL_NGRAM, "v2")
        mt = prf.novelty_mask(t, prf.TS_NGRAM, "v2")
        for (i, j) in spans(lab):
            n = j - i
            rec = {"doc": r["document_id"], "i": i, "n": n}
            for v, m in masks.items():
                valid = t[i:j] < v
                rec[f"uni{v}"] = float(m[t[i:j][valid]].mean()) if valid.any() else np.nan
            sel_g = mg[i:j].astype(bool)
            sel_t = mt[i:j].astype(bool)
            rec["gum"] = float(sg[i:j][sel_g].mean()) if sel_g.any() else np.nan
            rec["ts"] = float(st[i:j][sel_t].mean()) if sel_t.any() else np.nan
            recs.append(rec)

    # kgw green bits
    for split in ["train", "validation"]:
        gs = list(np.load(SOL / "strategies/kgw/_cache" / f"green_{split}.npz",
                          allow_pickle=True)["gs"])
        rws = data.load(split)
        gmap = {r["document_id"]: np.asarray(g, float) for r, g in zip(rws, gs)}
        for rec in recs:
            if rec["doc"] in gmap:
                g = gmap[rec["doc"]]
                rec["kgw"] = float(g[rec["i"]:rec["i"] + rec["n"]].mean())

    recs = [r for r in recs if r["n"] >= 30]
    print(f"{len(recs)} wm spans (>=30 tok)")
    print(f"{'doc':>10} {'i':>5} {'n':>4} | {'uni152064':>9} {'uni151665':>9} | "
          f"{'kgw':>6} | {'gum':>6} {'ts':>6}")
    for r in sorted(recs, key=lambda r: -r["n"])[:200]:
        print(f"{r['doc']:>10} {r['i']:>5} {r['n']:>4} | "
              f"{r.get('uni152064', np.nan):9.3f} {r.get('uni151665', np.nan):9.3f} | "
              f"{r.get('kgw', np.nan):6.3f} | {r['gum']:6.3f} {r['ts']:6.3f}")

    # summary: classify spans by max elevation (rough z units)
    print("\n=== span classification (crude z of span stat vs null) ===")
    import collections
    cls = collections.Counter()
    for r in recs:
        n = r["n"]
        zs = {
            "unigram": (r.get("uni152064", 0.5) - 0.5) / np.sqrt(0.25 / n),
            "kgw": (r.get("kgw", 0.25) - 0.25) / np.sqrt(0.25 * 0.75 / n),
            "gumbel": (r["gum"] - 1.0) / np.sqrt(1.0 / n) if np.isfinite(r["gum"]) else 0,
            "textseal": (r["ts"] - 1.0) / np.sqrt(0.5 / n) if np.isfinite(r["ts"]) else 0,
        }
        best = max(zs, key=zs.get)
        cls[best if zs[best] > 2 else "NONE"] += 1
        r["zs"] = zs
    for k, v in cls.most_common():
        print(f"  {k:>9}: {v}")

    # for spans classified NONE, print their z vector
    print("\nspans with no channel z>2:")
    for r in recs:
        if max(r["zs"].values()) <= 2:
            print(f"  {r['doc']:>10} i={r['i']:>5} n={r['n']:>4} " +
                  " ".join(f"{k}={v:5.2f}" for k, v in r["zs"].items()))


if __name__ == "__main__":
    main()
