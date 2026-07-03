"""
Local unit test for the golden-set selection math (no GPU / no Modal / no data).

Synthesizes three candidate configs per block with controlled white-box signals
and controlled MSE, then asserts the composer:
  (1) rejects a zero-MSE candidate that our oracle says does NOT flip,
  (2) among candidates that DO flip, picks the lowest-MSE (highest-quality) one,
  (3) emits a format-valid 1800-slot npz.

Run:  python compose/test_select.py     (or: uv run compose/test_select.py)
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np

import golden as S

TMP = Path(tempfile.mkdtemp(prefix="golden_test_"))


def _write_scores(block, name, la, delta, n=S.N_PER_BLOCK):
    np.savez(TMP / "scores" / f"{block}__{name}.npz",
             la=np.full(n, la, np.float64),
             delta_clf=np.full(n, delta, np.float64),
             delta_cstar=np.full(n, delta, np.float64))


def main():
    (TMP / "candidates").mkdir(parents=True)
    (TMP / "scores").mkdir(parents=True)
    (TMP / "out").mkdir(parents=True)

    # redirect the composer's I/O at the fixed refs to controlled synthetic data
    S.CAND_DIR, S.SCORE_DIR, S.OUT_DIR = TMP / "candidates", TMP / "scores", TMP / "out"
    R = np.zeros((900, S.IMG, S.IMG, 3), np.uint8)   # fixed "reference" = mid-gray-ish
    R[:] = 100
    S.load_refs = lambda: R

    cal = S.Calib()   # tau_g=3.4, thr_mn=13.8
    LOW_MSE_DELTA, HIGH_MSE_DELTA = 3, 60   # per-pixel uint8 offset -> small vs large MSE

    for block, src, dst, src_lo in S.BLOCKS:
        d = S.CAND_DIR / block
        d.mkdir(parents=True)
        base = R[src_lo:src_lo + S.N_PER_BLOCK].astype(np.int16)

        # signals that FLIP for this direction
        if dst == "G":
            flip_la, flip_delta = 1.5, 0.0            # L_A low => generated
            noflip_la, noflip_delta = 6.0, 0.0        # L_A high => reads real (no flip)
        elif dst == "M":
            flip_la, flip_delta = 6.0, cal.thr_mn + 60   # real + member
            noflip_la, noflip_delta = 6.0, cal.thr_mn - 60  # real but non-member (wrong side)
        else:  # dst == "N"
            flip_la, flip_delta = 6.0, cal.thr_mn - 60   # real + non-member
            noflip_la, noflip_delta = 6.0, cal.thr_mn + 60  # real but member (wrong side)

        # (a) good: flips, LOW mse  -> should win
        np.save(d / "good.npy", np.clip(base + LOW_MSE_DELTA, 0, 255).astype(np.uint8))
        _write_scores(block, "good", flip_la, flip_delta)
        # (b) cheap_nonflip: zero mse but does NOT flip -> must be rejected
        np.save(d / "cheap_nonflip.npy", R[src_lo:src_lo + S.N_PER_BLOCK])
        _write_scores(block, "cheap_nonflip", noflip_la, noflip_delta)
        # (c) expensive_flip: flips but HIGH mse -> should lose to good
        np.save(d / "expensive_flip.npy", np.clip(base + HIGH_MSE_DELTA, 0, 255).astype(np.uint8))
        _write_scores(block, "expensive_flip", flip_la, flip_delta)

    # run both modes
    for greedy in (False, True):
        S.build(greedy=greedy, flip_floor=0.5, calib_path=None, delta_key="delta_clf")
        prov = list(csv_rows(S.OUT_DIR / "provenance.csv"))
        chosen = [r[2] for r in prov]
        assert all(c == "good" for c in chosen), \
            f"[greedy={greedy}] expected all 'good', got {set(chosen)}"
        outp = S.OUT_DIR / ("golden_greedy.npz" if greedy else "golden.npz")
        chk = np.load(outp)
        assert chk["images"].shape == (S.TOTAL, S.IMG, S.IMG, 3)
        assert chk["images"].dtype == np.uint8
        assert list(chk["names"]) == [f"{i:04d}" for i in range(S.TOTAL)]
        print(f"  [greedy={greedy}] PASS: all slots picked the low-MSE flip; format valid\n")

    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL TESTS PASSED")


def csv_rows(path):
    import csv
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        yield from r


if __name__ == "__main__":
    main()
