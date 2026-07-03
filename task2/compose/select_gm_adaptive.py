"""Per-image adaptive-alpha selection for the G->M natural self-residual.

Reads the sweep produced by modal_gm_adaptive.py::sweep_gm (per-image L_A, Delta,
q at each alpha) plus the per-alpha uint8 blocks, and composes an adaptive G->M
block: per image pick the SMALLEST alpha whose white-box L_A clears a "reads-real"
threshold while the membership Delta stays >= a member floor (minimizing residual
=> max quality AND max Delta, since both improve as alpha shrinks). Two settings:
  cons  - never below alpha=2.0 (the proven uniform): keep 2.0 where it already
          clears, bump undershooters up. Strictly >= uniform on the real axis.
  aggr  - full alpha range 1.4..2.6, lower reads-real bar: overshooters drop to a
          smaller alpha (higher q + higher Delta), undershooters rise.
Writes candidates_gm/gmadapt_<tag>.npy. Prints full diagnostics.
"""
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SW = HERE / "sweep_gmadapt"
OUTC = HERE / "candidates_gm"


def load():
    d = np.load(SW / "gmadapt_sweep.npz")
    al = d["alphas"]
    order = np.argsort(al)
    al = al[order]
    la = d["la"][:, order]
    delta = d["delta"][:, order]
    q = d["q"][:, order]
    nat = np.r_[d["nat_la_M"], d["nat_la_N"]]
    # blocks keyed by alpha
    def blk(a):
        tag = f"{a:g}".replace(".", "p")
        return np.load(SW / f"gmadapt_a{tag}.npy")
    blocks = {float(a): blk(float(a)) for a in al}
    return al, la, delta, q, nat, blocks


def select(al, la, delta, q, cand_alphas, t_real, t_delta, fallback=2.0):
    """Per image: smallest alpha in cand_alphas with L_A>=t_real and Delta>=t_delta.
    If none clears both, prefer the alpha (within cands) that clears L_A with the
    HIGHEST Delta; if none clears L_A, take the max-L_A alpha (best push to real).
    Returns chosen alpha index (into full al) per image + a reason code."""
    n = la.shape[0]
    ai_of = {float(a): i for i, a in enumerate(al)}
    cidx = [ai_of[a] for a in cand_alphas]           # column indices, ascending alpha
    chosen = np.full(n, fallback)
    reason = np.empty(n, object)
    for r in range(n):
        both = [ci for ci in cidx if la[r, ci] >= t_real and delta[r, ci] >= t_delta]
        if both:
            ci = both[0]                              # smallest alpha (cidx ascending)
            chosen[r] = al[ci]; reason[r] = "clear"
            continue
        # no alpha clears both. images that clear L_A but not Delta:
        realok = [ci for ci in cidx if la[r, ci] >= t_real]
        if realok:
            ci = max(realok, key=lambda c: delta[r, c])   # keep Delta as high as we can
            chosen[r] = al[ci]; reason[r] = "real_only"
        else:
            ci = max(cidx, key=lambda c: la[r, c])         # push hardest toward real
            chosen[r] = al[ci]; reason[r] = "undershoot"
    return chosen, reason


def compose(chosen, blocks):
    out = np.empty((300, 256, 256, 3), np.uint8)
    for r in range(300):
        out[r] = blocks[float(chosen[r])][r]
    return out


def gather(chosen, al, arr):
    """per-image value of arr[:,alpha] at the chosen alpha."""
    ai_of = {float(a): i for i, a in enumerate(al)}
    return np.array([arr[r, ai_of[float(chosen[r])]] for r in range(300)])


def report(name, chosen, reason, al, la, delta, q, t_real, t_delta):
    a20 = {float(a): i for i, a in enumerate(al)}[2.0]
    cl = gather(chosen, al, la); cd = gather(chosen, al, delta); cq = gather(chosen, al, q)
    u_la, u_d, u_q = la[:, a20], delta[:, a20], q[:, a20]
    print(f"\n=== {name}  (T_real={t_real:.3f}, T_delta={t_delta}) ===")
    uni, cnts = np.unique(chosen, return_counts=True)
    print("  alpha distribution:", {float(k): int(v) for k, v in zip(uni, cnts)})
    print("  reason:", {k: int((reason == k).sum()) for k in ("clear", "real_only", "undershoot")})
    print(f"  differs from uniform a=2.0 on {(chosen != 2.0).sum()}/300 images")
    print(f"  L_A   adaptive mean {cl.mean():.3f} med {np.median(cl):.3f}  | uniform2.0 mean {u_la.mean():.3f} med {np.median(u_la):.3f}")
    print(f"  Delta adaptive mean {cd.mean():.2f} med {np.median(cd):.2f}  | uniform2.0 mean {u_d.mean():.2f} med {np.median(u_d):.2f}")
    print(f"  q     adaptive mean {cq.mean():.4f}       | uniform2.0 mean {u_q.mean():.4f}")
    print(f"  reads-real (L_A>=T_real):  adaptive {(cl>=t_real).mean():.0%}  vs uniform2.0 {(u_la>=t_real).mean():.0%}")
    print(f"  member (Delta>=T_delta):   adaptive {(cd>=t_delta).mean():.0%}  vs uniform2.0 {(u_d>=t_delta).mean():.0%}")
    print(f"  BOTH clear:                adaptive {((cl>=t_real)&(cd>=t_delta)).mean():.0%}  vs uniform2.0 {((u_la>=t_real)&(u_d>=t_delta)).mean():.0%}")
    # rescued undershooters relative to uniform, and quality gained on overshooters
    resc = ((u_la < t_real) & (cl >= t_real)).sum()
    print(f"  undershooters at a=2.0 (L_A<T_real): {(u_la<t_real).sum()}  -> rescued by adaptive: {resc}")
    return dict(la=cl, delta=cd, q=cq)


def main():
    al, la, delta, q, nat, blocks = load()
    T_med = float(np.median(nat)); T_p25 = float(np.percentile(nat, 25))
    print(f"natural L_A band: med {T_med:.3f}  p25 {T_p25:.3f}  p10 {np.percentile(nat,10):.3f}")

    settings = {
        # conservative: >= 2.0 only, demand natural-median L_A, member floor 30
        "cons": dict(cand=[2.0, 2.2, 2.4, 2.6], t_real=T_med, t_delta=30.0),
        # middle: full range, demand natural-MEDIAN L_A (safer Stage-1 than aggr,
        # still frees overshooters below 2.0), member floor 30
        "mid": dict(cand=[1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6], t_real=T_med, t_delta=30.0),
        # aggressive: full range, lower reads-real bar (natural p25), member floor 30
        "aggr": dict(cand=[1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6], t_real=T_p25, t_delta=30.0),
    }
    for tag, s in settings.items():
        chosen, reason = select(al, la, delta, q, s["cand"], s["t_real"], s["t_delta"])
        report(tag, chosen, reason, al, la, delta, q, s["t_real"], s["t_delta"])
        out = compose(chosen, blocks)
        assert out.shape == (300, 256, 256, 3) and out.dtype == np.uint8
        fn = OUTC / f"gmadapt_{tag}.npy"
        np.save(fn, out)
        np.save(SW / f"chosen_{tag}.npy", chosen)
        print(f"  wrote {fn}")


if __name__ == "__main__":
    main()
