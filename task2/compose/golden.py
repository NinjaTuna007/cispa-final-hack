"""
Task 2 (MGI) — GOLDEN SUBMISSION COMPOSER (per-image best-of selection).

The idea
--------
For every one of the 1800 submission slots (image i, direction d) we may have
MANY candidate perturbed images — produced by different attack configs
(modal_attack.attack_block / attack_g sweeps, reconstruct_g, blends, whole prior
submission variants v3..v8, teammates' runs, ...). The score is

    score = mean_i  DetectorScore_i x (1 - MSE_i)

with DetectorScore in {0,1} from a HIDDEN detector we cannot query per image,
and MSE the normalized pixel MSE to that slot's original reference (which we CAN
compute exactly). So the optimal per-slot pick is the candidate that maximizes

    E[DetectorScore] x (1 - MSE)  ~=  P_flip(candidate) x quality(candidate)

We estimate P_flip with the WHITE-BOX RAR + tokenizer signals (the actual DCB
Stage-1 gen/real signal L_A and Stage-2 membership signal Delta — the same
signals the attacks optimize and that have been shown to transfer to the live
detector). quality = 1 - normMSE is exact from pixels. Per slot we then pick
argmax_c P_flip(c) x quality(c). That is the "golden set".

This strictly dominates the current best (v8, public 0.9139), which is a manual
best-of-BLOCK splice: per-image best-of can, for each individual image, take the
lowest-MSE candidate that our white-box oracle still believes flips — a much
finer optimization than committing a whole 300-image block to one config.

Pipeline
--------
  1. compose/candidates/{MN,MG,NM,NG,GM,GN}/<config>.npy   (300,256,256,3) uint8
       one array per (block, attack-config). Drop-in for teammates.
  2. whitebox_score.py (Modal GPU) scores every candidate array ->
       compose/scores/{BLOCK}__<config>.npz  with per-image L_Rec,L_Q,L_A,
       delta_clf, delta_cstar (the white-box signals).
  3. THIS script: computes exact per-image MSE locally, turns the white-box
       signals into a per-direction flip prediction + confidence margin ->
       P_flip, then per slot selects argmax P_flip x quality, assembles a
       format-valid 1800-slot golden.npz, and prints the projected score +
       per-block breakdown + per-slot provenance.

No cluster / leaderboard calls here. `submit.py <golden.npz>` posts it.

Run:
  python golden.py ingest-variant <submission.npz> --name v8      # explode a prior full submission into block candidates
  python golden.py build                                          # compose the golden set from scored candidates
  python golden.py build --greedy                                 # user's heuristic: min-MSE among confident flips
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
TASK_DIR = BASE_DIR.parent
DATA_DIR = TASK_DIR / "dataset" / "data"
CAND_DIR = BASE_DIR / "candidates"
SCORE_DIR = BASE_DIR / "scores"
OUT_DIR = BASE_DIR / "out"

IMG = 256
N_PER_BLOCK = 300
TOTAL = 1800

# name, src class, dst class, source-image low index (into the 900 refs)
BLOCKS = [
    ("MN", "M", "N", 0),
    ("MG", "M", "G", 0),
    ("NM", "N", "M", 300),
    ("NG", "N", "G", 300),
    ("GM", "G", "M", 600),
    ("GN", "G", "N", 600),
]
BLOCK_ORDER = [b[0] for b in BLOCKS]


# --------------------------------------------------------------------------- #
# calibration thresholds (data-driven; defaults from the labelled-900 calibrate
# runs documented in Submissions.md — override with --calib <calib.npz>).
#   L_A: DCB Stage-1 gen/real signal. G (generated) sits LOW (~2.2), natural
#        M/N sit HIGH (~4.6). tau_g is the decision boundary.
#   Delta: DCB Stage-2 membership. member (M) HIGH (~29), non-member (N) LOW
#          (~ -1.4). thr_mn is the M/N boundary (~13.8).
#   s_la / s_d scale margins into "distance past boundary" units so P_flip is
#   comparable across directions.
# --------------------------------------------------------------------------- #
@dataclass
class Calib:
    tau_g: float = 3.4      # L_A boundary: below => reads generated, above => reads real
    thr_mn: float = 13.8    # Delta boundary: above => member, below => non-member
    s_la: float = 1.2       # L_A spread (per-class std-ish), margin denominator
    s_d: float = 20.0       # Delta spread, margin denominator
    temp: float = 1.0       # logistic temperature on the margin (public-LB calibration knob)

    @classmethod
    def from_file(cls, path: Path) -> "Calib":
        """Derive boundaries/spreads from a labelled calibration npz containing
        per-image `la` (900,) and `delta` (900,) with the fixed M/N/G ordering."""
        d = np.load(path)
        la, delta = np.asarray(d["la"]), np.asarray(d["delta"])
        la_g, la_nat = la[600:900], la[:600]
        d_m, d_n = delta[:300], delta[300:600]
        return cls(
            tau_g=float(0.5 * (np.median(la_g) + np.median(la_nat))),
            thr_mn=float(0.5 * (np.median(d_m) + np.median(d_n))),
            s_la=float(np.std(la_nat) + 1e-6),
            s_d=float(0.5 * (np.std(d_m) + np.std(d_n)) + 1e-6),
        )


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- #
# references (exact same load as the official task_template: BILINEAR to 256)
# --------------------------------------------------------------------------- #
def load_refs() -> np.ndarray:
    refs = np.empty((900, IMG, IMG, 3), np.uint8)
    for i in range(900):
        with Image.open(DATA_DIR / f"img_{i:03d}.png") as im:
            refs[i] = np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    return refs


def norm_mse(cand_u8: np.ndarray, src_u8: np.ndarray) -> np.ndarray:
    """normalized per-image MSE in [0,1] pixel space -> (N,). quality = 1 - this."""
    a = cand_u8.astype(np.float32) / 255.0
    b = src_u8.astype(np.float32) / 255.0
    return ((a - b) ** 2).reshape(a.shape[0], -1).mean(axis=1)


# --------------------------------------------------------------------------- #
# per-direction flip prediction from white-box signals
# --------------------------------------------------------------------------- #
def flip_margin(dst: str, la: np.ndarray, delta: np.ndarray, cal: Calib) -> np.ndarray:
    """Confidence margin (>0 => predicted flip) in boundary-distance units.
       dst=='G': read as generated  -> L_A below tau_g.
       dst=='N': read as real (L_A high) AND non-member (Delta below thr).
       dst=='M': read as real (L_A high) AND member    (Delta above thr).
    For the two-condition directions the margin is the MIN of the two slacks
    (both must hold), so a candidate that satisfies one but violates the other
    is correctly scored as a non-flip."""
    stage1_real = (la - cal.tau_g) / cal.s_la          # >0 => reads real
    stage1_gen = (cal.tau_g - la) / cal.s_la           # >0 => reads generated
    if dst == "G":
        return stage1_gen
    mem = (delta - cal.thr_mn) / cal.s_d               # >0 => member
    nonmem = (cal.thr_mn - delta) / cal.s_d            # >0 => non-member
    if dst == "M":
        return np.minimum(stage1_real, mem)
    if dst == "N":
        return np.minimum(stage1_real, nonmem)
    raise ValueError(dst)


def p_flip(dst: str, la, delta, cal: Calib) -> np.ndarray:
    return sigmoid(flip_margin(dst, la, delta, cal) / cal.temp)


# --------------------------------------------------------------------------- #
# candidate loading
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    name: str                 # config/provenance tag
    imgs: np.ndarray          # (300,256,256,3) uint8
    la: np.ndarray            # (300,) Stage-1 L_A
    delta: np.ndarray         # (300,) Stage-2 Delta (under detector-class proxy)
    mse: np.ndarray           # (300,) normalized MSE to source
    pf: np.ndarray            # (300,) P_flip
    q: np.ndarray             # (300,) quality = 1 - mse


def _signal_path(block: str, name: str) -> Path:
    return SCORE_DIR / f"{block}__{name}.npz"


def load_block_candidates(block: str, src_u8: np.ndarray, cal: Calib,
                          delta_key: str = "delta_clf") -> list[Candidate]:
    dst = next(b[2] for b in BLOCKS if b[0] == block)
    cands: list[Candidate] = []
    for npy in sorted(glob.glob(str(CAND_DIR / block / "*.npy"))):
        name = Path(npy).stem
        imgs = np.load(npy)
        assert imgs.shape == (N_PER_BLOCK, IMG, IMG, 3) and imgs.dtype == np.uint8, \
            f"{npy}: expected (300,256,256,3) uint8, got {imgs.shape} {imgs.dtype}"
        sp = _signal_path(block, name)
        if not sp.exists():
            raise FileNotFoundError(
                f"missing white-box signals for {block}/{name}: {sp}\n"
                f"  run:  modal run compose/whitebox_score.py::score_candidates")
        s = np.load(sp)
        la = np.asarray(s["la"], np.float64)
        delta = np.asarray(s[delta_key] if delta_key in s else s["delta_clf"], np.float64)
        mse = norm_mse(imgs, src_u8)
        cands.append(Candidate(
            name=name, imgs=imgs, la=la, delta=delta, mse=mse,
            pf=p_flip(dst, la, delta, cal), q=1.0 - mse))
    if not cands:
        raise FileNotFoundError(f"no candidates in {CAND_DIR / block}/*.npy")
    return cands


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def select_block(cands: list[Candidate], greedy: bool, flip_floor: float):
    """Return (chosen_imgs (300,256,256,3), provenance (300,), objective (300,),
    picked_pf (300,), picked_q (300,)).

    default : per-slot argmax P_flip x quality (calibrated expectation).
    greedy  : the user's heuristic — among candidates predicted to flip
              (P_flip >= flip_floor) pick the lowest MSE; if none clear the
              floor, fall back to the highest-P_flip candidate (best gamble)."""
    K = len(cands)
    pf = np.stack([c.pf for c in cands])       # (K,300)
    q = np.stack([c.q for c in cands])         # (K,300)
    obj = pf * q                               # (K,300)

    if greedy:
        confident = pf >= flip_floor           # (K,300)
        # among confident, maximize quality; where none confident, maximize P_flip
        q_masked = np.where(confident, q, -np.inf)
        pick = np.where(confident.any(axis=0), q_masked.argmax(axis=0), pf.argmax(axis=0))
    else:
        pick = obj.argmax(axis=0)              # (300,)

    slots = np.arange(N_PER_BLOCK)
    chosen = np.stack([cands[pick[j]].imgs[j] for j in slots])
    prov = np.array([cands[pick[j]].name for j in slots])
    return chosen, prov, obj[pick, slots], pf[pick, slots], q[pick, slots]


def build(greedy: bool, flip_floor: float, calib_path: Path | None, delta_key: str):
    cal = Calib.from_file(calib_path) if calib_path and calib_path.exists() else Calib()
    print(f"calibration: tau_g={cal.tau_g:.3f}  thr_mn={cal.thr_mn:.3f}  "
          f"s_la={cal.s_la:.3f}  s_d={cal.s_d:.3f}  temp={cal.temp:.2f}  "
          f"mode={'greedy(min-MSE among flips)' if greedy else 'argmax P_flip x q'}")
    refs = load_refs()
    out = np.empty((TOTAL, IMG, IMG, 3), np.uint8)
    prov_rows = []
    block_proj = {}
    for bi, (block, src, dst, src_lo) in enumerate(BLOCKS):
        src_u8 = refs[src_lo:src_lo + N_PER_BLOCK]
        cands = load_block_candidates(block, src_u8, cal, delta_key)
        chosen, prov, obj, pf, q = select_block(cands, greedy, flip_floor)
        out[bi * N_PER_BLOCK:(bi + 1) * N_PER_BLOCK] = chosen
        block_proj[block] = (obj.mean(), pf.mean(), q.mean(), len(cands))
        for j in range(N_PER_BLOCK):
            prov_rows.append((f"{bi * N_PER_BLOCK + j:04d}", f"{src}->{dst}",
                              prov[j], f"{pf[j]:.3f}", f"{q[j]:.4f}", f"{obj[j]:.4f}"))
        print(f"  {block} {src}->{dst}: {len(cands)} configs | "
              f"proj E[score] {obj.mean():.4f}  mean P_flip {pf.mean():.3f}  "
              f"mean q {q.mean():.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = np.array([f"{i:04d}" for i in range(TOTAL)])
    out_path = OUT_DIR / ("golden_greedy.npz" if greedy else "golden.npz")
    np.savez_compressed(out_path, images=out, names=names)
    prov_path = OUT_DIR / "provenance.csv"
    with open(prov_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slot", "direction", "chosen_config", "P_flip", "quality", "E_score"])
        w.writerows(prov_rows)

    proj = np.mean([obj_ for obj_, *_ in block_proj.values()])
    print(f"\nPROJECTED score (mean E[DetectorScore x (1-MSE)]) = {proj:.4f}")
    print(f"  (compare vs current public best 0.9139; this is a white-box "
          f"projection, validate on the leaderboard)")
    print(f"saved golden set -> {out_path}")
    print(f"saved provenance -> {prov_path}")

    # format self-validation (mirror task_template.make_submission_file)
    chk = np.load(out_path)
    assert chk["images"].shape == (TOTAL, IMG, IMG, 3) and chk["images"].dtype == np.uint8
    assert list(chk["names"]) == [f"{i:04d}" for i in range(TOTAL)]
    print("format OK: (1800,256,256,3) uint8 + names 0000..1799")


# --------------------------------------------------------------------------- #
# helper: explode a prior full-submission npz into per-block candidate arrays
# --------------------------------------------------------------------------- #
def ingest_variant(npz_path: Path, name: str):
    d = np.load(npz_path)
    imgs = d["images"]
    assert imgs.shape == (TOTAL, IMG, IMG, 3), imgs.shape
    for bi, (block, *_ ) in enumerate(BLOCKS):
        dst_dir = CAND_DIR / block
        dst_dir.mkdir(parents=True, exist_ok=True)
        np.save(dst_dir / f"{name}.npy", imgs[bi * N_PER_BLOCK:(bi + 1) * N_PER_BLOCK])
    print(f"exploded {npz_path.name} -> compose/candidates/*/{name}.npy (6 blocks)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="compose the golden set from scored candidates")
    b.add_argument("--greedy", action="store_true",
                   help="user's heuristic: min-MSE among confident flips")
    b.add_argument("--flip-floor", type=float, default=0.5,
                   help="P_flip threshold for 'confident flip' in greedy mode")
    b.add_argument("--calib", type=Path, default=SCORE_DIR / "calib_labelled.npz",
                   help="labelled-900 calibration npz (la, delta) to derive thresholds")
    b.add_argument("--delta-key", default="delta_clf", choices=["delta_clf", "delta_cstar"],
                   help="which conditioning-class Delta to trust (clf class is the "
                        "detector-ground-truth proxy; essential for N->M)")

    iv = sub.add_parser("ingest-variant", help="explode a full submission.npz into block candidates")
    iv.add_argument("npz", type=Path)
    iv.add_argument("--name", required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        build(args.greedy, args.flip_floor, args.calib, args.delta_key)
    elif args.cmd == "ingest-variant":
        ingest_variant(args.npz, args.name)


if __name__ == "__main__":
    main()
