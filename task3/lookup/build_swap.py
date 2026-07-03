"""Production: confidence-gated dataset-lookup swap over a base submission.

For each target model:
  1. query = raw analytic recon (x=dW/db, top-128 by |db|) — the refiner-UNBIASED signal
     that the framing test validated. (Optionally the base refined recon.)
  2. match each query image to the full crop178 CelebA bank (low-pass cosine) -> (nn, margin).
  3. gate: keep matches with cos_margin > tau, distinct CelebA indices, greedy by margin.
  4. assemble: drop the K most-redundant base slots (those best covered by a chosen
     original) and add the K exact CelebA originals -> 128 distinct images.

'calibrate' reports, per model and tau, the replica precision + projected #real swaps so
we can pick a high-precision tau. 'build' writes the swapped submission.
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib, replica
from lookup import discriminate as D

BANK = D.BANK
BASE_KEPT = {1: 0.45, 4: 0.52, 5: 0.45, 6: 0.45, 8: 0.45, 10: 0.45, 12: 0.45}  # deployed per-model (SUBMISSIONS.md)


def bankimg(j):
    return torch.from_numpy(np.ascontiguousarray(BANK[int(j)])).float().div(255)


def match_rerank(q, k=32, topk=32, chunk=16384):
    """cosine@k shortlist -> re-rank by grader-SSIM -> pick the exact photo.
    Returns nn (SSIM-best bank idx), cos_margin (cosine top1-top2, the gate signal)."""
    import torch.nn.functional as F
    P = q.shape[0]
    rv = F.interpolate(q, size=(k, k), mode="area").reshape(P, -1)
    rv = (rv - rv.mean(1, keepdim=True)) / (rv.std(1, keepdim=True) + 1e-6)
    Dm = rv.shape[1]
    tv = torch.full((P, topk), -1e9); ti = torch.zeros((P, topk), dtype=torch.long)
    for s in range(0, BANK.shape[0], chunk):
        e = min(s + chunk, BANK.shape[0])
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        bv = F.interpolate(bc, size=(k, k), mode="area").reshape(e - s, -1)
        bv = (bv - bv.mean(1, keepdim=True)) / (bv.std(1, keepdim=True) + 1e-6)
        sim = rv @ bv.t()
        cat = torch.cat([tv, sim], 1); cati = torch.cat([ti, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, 1); tv, ti = v, torch.gather(cati, 1, ii)
    cos_sorted, _ = tv.sort(1, descending=True)
    cos_margin = (cos_sorted[:, 0] - cos_sorted[:, 1]) / Dm
    nn = torch.zeros(P, dtype=torch.long)
    for p in range(P):
        cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
        s = lib.ssim_matrix(q[p:p+1], cand)[0]
        nn[p] = ti[p][s.argmax()]
    return nn, cos_margin


def gate(nn, mg, tau):
    """Return list of (slot_p, celeba_idx) with margin>tau, distinct celeba idx, best first."""
    chosen, used = [], set()
    for p in mg.argsort(descending=True).tolist():
        if mg[p] <= tau:
            break
        j = int(nn[p])
        if j in used:
            continue
        used.add(j); chosen.append((p, j))
    return chosen


_ENS = None
def _ens(i):
    global _ENS
    if _ENS is None:
        _ENS = torch.load(os.path.join(os.path.dirname(__file__), "..", "reverse", "submission_ens.pt"),
                          map_location="cpu", weights_only=False)
    return _ENS[f"model{i}"].float().clamp(0, 1)


def build_model_swap(i, base_i, tau, query="analytic", rerank=True):
    if query == "analytic":
        q = D.real_recon(i)
    elif query == "ens":
        q = _ens(i)
    else:
        q = base_i.clamp(0, 1).float()
    if rerank:
        nn, mg = match_rerank(q)
    else:
        nn, t1, mg = D.match(q)
    chosen = gate(nn, mg, tau)
    if not chosen:
        return base_i.clone(), 0
    C = torch.stack([bankimg(j) for _, j in chosen])                  # (K,3,64,64) exact originals
    S = lib.ssim_matrix(C, base_i.clamp(0, 1).float())               # (K,128)
    redund = S.max(0).values                                          # how well each base slot is already covered
    K = len(chosen)
    drop = set(redund.argsort(descending=True)[:K].tolist())
    kept = [s for s in range(128) if s not in drop]
    new = torch.cat([base_i[kept], C], 0).clamp(0, 1).float()         # (128-K)+K = 128 distinct
    return new, K


def calibrate(models, taus):
    print(f"{'model':<7}{'tau':>6}{'repl_prec':>10}{'repl_k':>8}{'s_wrong':>9}{'real_k':>8}{'est_real_score':>15}{'Δbase':>8}")
    for i in models:
        recon, paired_true, faces = D.recon_for(i)
        nn, mg = match_rerank(recon)
        rr = D.real_recon(i)
        nn_r, mg_r = match_rerank(rr)
        bk = BASE_KEPT.get(i, 0.45)
        for tau in taus:
            ch = gate(nn, mg, tau)
            if ch:
                correct = [int(j == paired_true[p].item()) for p, j in ch]
                prec = float(np.mean(correct))
                wrong = [(p, j) for (p, j), c in zip(ch, correct) if not c]
                s_wrong = float(np.mean([lib.ssim_matrix(bankimg(j)[None], bankimg(paired_true[p])[None])[0, 0]
                                         for p, j in wrong])) if wrong else 0.0
            else:
                prec, s_wrong = 0.0, 0.0
            k_real = len(gate(nn_r, mg_r, tau))
            est = (k_real * (prec * 1.0 + (1 - prec) * s_wrong) + (128 - k_real) * bk) / 128
            print(f"model{i:<2}{tau:>6.2f}{prec:>10.2f}{len(ch):>8}{s_wrong:>9.2f}{k_real:>8}{est:>15.3f}{est-bk:>+8.3f}")
        print()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("calibrate"); c.add_argument("models"); c.add_argument("--taus", default="0.03,0.05,0.08,0.12,0.16,0.20")
    b = sub.add_parser("build")
    b.add_argument("--base", required=True); b.add_argument("--out", required=True)
    b.add_argument("--models", required=True); b.add_argument("--tau", type=float, default=0.10)
    b.add_argument("--query", default="analytic")
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate([int(x) for x in a.models.split(",")], [float(x) for x in a.taus.split(",")])
    elif a.cmd == "build":
        base = torch.load(a.base, map_location="cpu", weights_only=False)
        out = {k: v.clone().float() for k, v in base.items()}
        for i in [int(x) for x in a.models.split(",")]:
            new, K = build_model_swap(i, base[f"model{i}"].float(), a.tau, a.query)
            out[f"model{i}"] = new
            print(f"model{i}: swapped {K}/128 -> CelebA originals (tau={a.tau}, query={a.query})")
        torch.save(out, a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
