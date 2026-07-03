"""
Phase-1 golden composer (bootstrapped-from-A) over the delivered data.

Per slot, start from the v8 baseline (public 0.9139) and splice in a CONFIRMED
generated flip whenever the delivered 6-variant pool has one — choosing the
lowest-MSE flipping variant. We only ever deviate from v8 toward a candidate the
teammates' own detector-aligned signal marks as a flip (their threshold matches
our calibrated oracle: N->M delta~14 == thr_mn 13.8), so the result dominates v8
by construction on the pooled blocks. Missing/corrupt slots and no-flip slots
keep v8. Blocks without a generated pool (M->G, N->G, G->N) keep v8 (enriched in
phase 2 by scoring the submission-derived candidates on Modal).

Run:  python compose_delivered.py            (writes out/golden.npz + provenance)
"""
import numpy as np, glob, os
import golden as G

V8 = G.TASK_DIR / "submission" / "submission_v8.npz"
GEN = G.TASK_DIR / "generated"
# block -> (generated subdir, dst class, source-ref low idx, submission-slot low idx)
GEN_MAP = {"MN": ("mn", "N", 0, 0), "NM": ("nm", "M", 300, 600), "GM": ("gm", "M", 600, 1200)}
SLOT_LO = {"MN": 0, "MG": 300, "NM": 600, "NG": 900, "GM": 1200, "GN": 1500}
cal = G.Calib()   # tau_g=3.4, thr_mn=13.8 (validated to match teammates' flip)


def load_gen_block(sub, srclo):
    imgs = np.zeros((300, 6, 256, 256, 3), np.uint8)
    la = np.zeros((300, 6), np.float32); delta = np.zeros((300, 6), np.float32)
    mse = np.zeros((300, 6), np.float32); flip = np.zeros((300, 6), bool)
    present = np.zeros(300, bool); bad = []
    for c in sorted(glob.glob(str(GEN / sub / "cand_*.npz")),
                    key=lambda p: int(os.path.basename(p).split("_")[1])):
        try:
            d = np.load(c)
        except Exception:
            b = os.path.basename(c); lo = int(b.split("_")[1]); hi = int(b.split("_")[2][:-4])
            bad.append((lo, hi)); continue
        pos = d["src_ids"] - srclo
        imgs[pos] = d["images"]; la[pos] = d["la"]; delta[pos] = d["delta"]
        mse[pos] = d["mse"]; flip[pos] = d["flip"]; present[pos] = True
    return imgs, la, delta, mse, flip, present, bad


def main():
    v8 = np.load(V8)["images"].copy()
    assert v8.shape == (1800, 256, 256, 3)
    out = v8.copy()          # full: MN+NM+GM upgrades
    out_safe = v8.copy()     # safe: MN+NM upgrades only (GM held to v8)
    prov = np.array(["v8"] * 1800, dtype=object)

    print(f"baseline: v8 (public 0.9139)\n")
    for block, (sub, dst, srclo, _slot) in GEN_MAP.items():
        imgs, la, delta, mse, flip, present, bad = load_gen_block(sub, srclo)
        slot0 = SLOT_LO[block]
        # our P_flip on the pool, for agreement check
        pf = G.p_flip(dst, la.reshape(-1), delta.reshape(-1), cal).reshape(300, 6)
        our_flip = pf >= 0.5
        agree = float((our_flip[present] == flip[present]).mean())

        upgraded = 0; up_q = []; noflip = 0
        for j in range(300):
            if not present[j]:
                continue
            fl = flip[j]
            if fl.any():
                k = np.where(fl, mse[j], np.inf).argmin()
                out[slot0 + j] = imgs[j, k]
                if block != "GM":               # safe variant excludes the risky GM block
                    out_safe[slot0 + j] = imgs[j, k]
                prov[slot0 + j] = f"gen[{k}]"
                upgraded += 1; up_q.append(1 - float(mse[j, k]))
            else:
                noflip += 1
        miss = 300 - present.sum()
        print(f"{block} ({dst}): pool present {present.sum()}/300"
              + (f" (corrupt {bad})" if bad else "")
              + f" | upgraded {upgraded} slots to confirmed flip @ mean q {np.mean(up_q):.4f}"
              + f" | kept v8: {noflip} no-flip + {miss} missing"
              + f" | our-P_flip vs their-flip agreement {agree:.3f}")

    for block in ["MG", "NG", "GN"]:
        print(f"{block}: kept v8 (no generated pool; phase-2 Modal scoring enriches GN)")

    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = np.array([f"{i:04d}" for i in range(1800)])
    import csv
    with open(G.OUT_DIR / "provenance.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["slot", "chosen"])
        for i in range(1800):
            w.writerow([f"{i:04d}", prov[i]])
    for arr, nm in [(out, "golden.npz"), (out_safe, "golden_safe.npz")]:
        outp = G.OUT_DIR / nm
        np.savez_compressed(outp, images=arr, names=names)
        chk = np.load(outp)
        assert chk["images"].shape == (1800, 256, 256, 3) and chk["images"].dtype == np.uint8
        assert list(chk["names"]) == [f"{i:04d}" for i in range(1800)]
        print(f"\n{int((arr != v8).any(axis=(1,2,3)).sum())}/1800 slots differ from v8 "
              f"-> {outp}  (format OK)")
    print(f"provenance -> {G.OUT_DIR/'provenance.csv'}")
    print("  golden.npz      = MN+NM+GM upgrades (full; GM transfer unproven)")
    print("  golden_safe.npz = MN+NM upgrades only (GM held to v8; high-confidence)")


if __name__ == "__main__":
    main()
