"""Integrate the improved Modal floor into a v5 submission over the 0.5068 best (v4).

1. Read reverse/ckpt/floor_sweep_push.json -> best floor config; load its 128 faces.
2. VERIFY it robustly beats the old 0.4511 (re-eval on many held-out batches, report
   mean±std for old vs new; only proceed if new > old by > ~1 sigma).
3. Build v5: {3,7,9,11} = new floor; model2 = new floor + re-applied aggressive lookup
   (union raw+refined, τ=0.04); all other models = v4 (unchanged).
"""
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D
from lookup.build_swap import match_rerank, gate, bankimg, _ens
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverse"))
import learned_floor as LF

HERE = os.path.dirname(__file__)
REV = os.path.join(HERE, "..", "reverse")


def load_best_floor():
    # prefer the targeted single-config result; else the full sweep's best
    one = os.path.join(REV, "ckpt", "floor_push_best.pt")
    if os.path.isfile(one):
        faces = torch.load(one, weights_only=False)
        if isinstance(faces, dict):
            faces = faces.get("faces", next(iter(faces.values())))
        return "floor_push_best(nb16)", float("nan"), torch.as_tensor(faces).float()
    j = json.load(open(os.path.join(REV, "ckpt", "floor_sweep_push.json")))
    best = j[0]
    faces = torch.load(best["path"], weights_only=False)
    if isinstance(faces, dict):
        faces = faces.get("faces", next(iter(faces.values())))
    return best["tag"], float(best["test_hssim"]), torch.as_tensor(faces).float()


def verify(new_faces, old_path=None, n_batches=48):
    """Re-eval old vs new floor on many held-out batches (mean±std)."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    test = LF.load_bank("test").to(dev)
    kernel = LF._gauss_kernel().to(dev)
    g = torch.Generator().manual_seed(4242)
    bidx = [torch.randperm(test.shape[0], generator=g)[:128] for _ in range(n_batches)]
    old = torch.load(os.path.join(REV, "submission_ens.pt"), weights_only=False)["model9"].float()
    # old deployed floor = v4's model9 (the current floor)
    v4 = torch.load(os.path.join(HERE, "submission_lookup_v4.pt"), weights_only=False)
    old = v4["model9"].float().clamp(1e-3, 1 - 1e-3).to(dev)
    def score(F):
        vals = []
        for bi in bidx:
            C = LF.ssim_cost(F, test[bi], kernel).cpu().numpy()
            r, c = __import__("scipy.optimize", fromlist=["linear_sum_assignment"]).linear_sum_assignment(-C)
            vals.append(C[r, c].mean())
        return float(np.mean(vals)), float(np.std(vals) / np.sqrt(len(vals)))
    om, oe = score(old)
    nm, ne = score(new_faces.clamp(1e-3, 1 - 1e-3).to(dev))
    print(f"  OLD floor: {om:.4f} ± {oe:.4f}   NEW floor: {nm:.4f} ± {ne:.4f}   Δ={nm-om:+.4f}")
    return nm, om, (nm - om)


def build_v5(new_faces):
    v4 = torch.load(os.path.join(HERE, "submission_lookup_v4.pt"), weights_only=False)
    out = {k: v.clone().float() for k, v in v4.items()}
    F = new_faces.clamp(0, 1).float()
    # {3,7,9,11}: full new floor
    for i in (3, 7, 9, 11):
        out[f"model{i}"] = F.clone()
    # model2: new floor + re-apply aggressive lookup (union raw+refined, τ=0.04)
    base_i = F.clone()
    cands = []
    for name, q in (("ens", _ens(2)), ("analytic", D.real_recon(2))):
        nn, mg = match_rerank(q)
        for p, j in gate(nn, mg, 0.04):
            cands.append((float(mg[p]), int(j)))
    best = {}
    for m, jj in cands:
        if jj not in best or m > best[jj]:
            best[jj] = m
    chosen = [jj for jj, _ in sorted(best.items(), key=lambda kv: -kv[1])]
    C = torch.stack([bankimg(jj) for jj in chosen])
    S = lib.ssim_matrix(C, base_i.clamp(0, 1))
    drop = set(S.max(0).values.argsort(descending=True)[:len(chosen)].tolist())
    kept = [s for s in range(128) if s not in drop]
    out["model2"] = torch.cat([base_i[kept], C], 0).clamp(0, 1).float()
    print(f"  model2: {len(chosen)} lookup swaps over the new floor")
    torch.save(out, os.path.join(HERE, "submission_lookup_v5.pt"))
    print("  wrote lookup/submission_lookup_v5.pt")


def main():
    tag, sweep_score, faces = load_best_floor()
    print(f"best floor config: {tag}  (sweep test={sweep_score:.4f})")
    nm, om, delta = verify(faces)
    if delta <= 0.0015:
        print(f"NEW floor does not robustly beat old (Δ={delta:+.4f} ≤ 0.0015). NOT building v5.")
        return
    print(f"NEW floor robustly beats old (Δ={delta:+.4f}). Building v5...")
    build_v5(faces)


if __name__ == "__main__":
    main()
