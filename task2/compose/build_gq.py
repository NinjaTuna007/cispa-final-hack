"""Splice ->G quality candidates over v9. Slots 300-599 = M->G, 900-1199 = N->G."""
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
V9 = TASK / "submission" / "submission_v9.npz"
CAND = HERE / "candidates_g"
OUT = HERE / "out"


def build(tag, mg_file, ng_file):
    d = np.load(V9)
    base = d["images"].copy()
    names = d["names"]
    assert base.shape == (1800, 256, 256, 3)
    mg = np.load(CAND / mg_file)
    ng = np.load(CAND / ng_file)
    assert mg.shape == (300, 256, 256, 3) and mg.dtype == np.uint8, mg.shape
    assert ng.shape == (300, 256, 256, 3) and ng.dtype == np.uint8, ng.shape
    # sanity: v9's current ->G blocks should be the full recon (a1). Report delta.
    base[300:600] = mg
    base[900:1200] = ng
    fn = OUT / f"v9_gq_{tag}.npz"
    np.savez_compressed(fn, images=base, names=names)
    diff = int((base != d["images"]).any(axis=(1, 2, 3)).sum())
    print(f"{fn.name}: shape {base.shape} dtype {base.dtype} names {len(names)} "
          f"slots-differ-from-v9 {diff} (expect <=600)")
    return fn


if __name__ == "__main__":
    for tag, a in [("a0p5", "a0p5"), ("a0p7", "a0p7"), ("a0p85", "a0p85")]:
        build(tag, f"mg_{a}.npy", f"ng_{a}.npy")
    # verify v9 baseline ->G block vs our a1 (full recon) to confirm identical strategy
    d = np.load(V9)["images"]
    mg1 = np.load(CAND / "mg_a1.npy"); ng1 = np.load(CAND / "ng_a1.npy")
    dm = np.abs(d[300:600].astype(int) - mg1.astype(int)).mean()
    dn = np.abs(d[900:1200].astype(int) - ng1.astype(int)).mean()
    print(f"\nv9 M->G vs our full-recon a1: mean|delta| {dm:.2f} /255")
    print(f"v9 N->G vs our full-recon a1: mean|delta| {dn:.2f} /255")
