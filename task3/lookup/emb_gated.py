"""End-to-end gated-swap gain on the replica, using the FaceNet-embedding matcher.

For each model: replica recon (known true faces) -> emb matcher (emb shortlist -> SSIM
re-rank) -> gate on (emb_margin, ssim_top) -> distinct 1-to-1 swap -> Hungarian-SSIM.
Sweeps the emb_margin gate; reports swap score, precision, and projected #real swaps
(how many REAL recon slots clear the same gate). This is the number that decides the build.

Also reports the CURRENT cosine matcher's best gated score for the same model so we can
see the head-to-head Δ.
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import replica, lib
from lookup import discriminate as D, build_swap as B
from lookup.emb_match import EmbMatcher


def distinct(mg, nn, tau, ssim_top=None, smin=0.0):
    keep = {}; used = set()
    for p in mg.argsort(descending=True).tolist():
        if mg[p] <= tau:
            break
        if ssim_top is not None and ssim_top[p] < smin:
            continue
        j = int(nn[p])
        if j in used:
            continue
        used.add(j); keep[p] = j
    return keep


def swap_score(recon, faces, keep):
    sw = recon.clone()
    for p, j in keep.items():
        sw[p] = torch.from_numpy(np.ascontiguousarray(D.BANK[j])).float().div(255)
    return replica.hungarian_ssim(sw, faces)[0]


def eval_model(i, E, query="ens", taus=(0.02, 0.04, 0.06, 0.08, 0.10, 0.14), smin=0.0):
    recon, true, faces = D.recon_for(i)
    cur = replica.hungarian_ssim(recon, faces)[0]
    # embedding matcher: match on the chosen query (ens=refined replica recon, or the recon itself)
    q = recon  # replica recon is what we have as ground-truth query
    nn, emb_mg, ssim_top, _ = E.match(q, topk=128)
    best = None
    for tau in taus:
        keep = distinct(emb_mg, nn, tau, ssim_top, smin)
        sc = swap_score(recon, faces, keep)
        prec = np.mean([int(nn[p].item() == true[p].item()) for p in keep]) if keep else 0.0
        if best is None or sc > best[1]:
            best = (tau, float(sc), len(keep), float(prec))
    # projected real swaps at best tau: run emb matcher on the REAL recon
    rr = D.real_recon(i)
    nn_r, mg_r, st_r, _ = E.match(rr, topk=128)
    real_keep = distinct(mg_r, nn_r, best[0], st_r, smin)
    # cosine baseline best (from build_swap on same replica recon)
    nn_c, mg_c = B.match_rerank(recon)
    cbest = None
    for tau in (0.03, 0.05, 0.08, 0.12, 0.16, 0.20):
        keep = B.gate(nn_c, mg_c, tau)
        keepd = {p: j for p, j in keep}
        sc = swap_score(recon, faces, keepd)
        if cbest is None or sc > cbest[1]:
            cbest = (tau, float(sc))
    return dict(model=i, cur=float(cur), cos_swap=cbest[1], emb_tau=best[0], emb_swap=best[1],
                emb_n=best[2], emb_prec=best[3], real_swaps=len(real_keep))


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    smin = float(os.environ.get("SMIN", "0.0"))
    E = EmbMatcher(device="mps")
    print(f"Replica gated-swap: cosine vs FaceNet-embedding matcher (smin={smin})")
    print(f"{'model':<7}{'current':>9}{'cos_swap':>9}{'emb_swap':>9}{'Δvs_cos':>9}{'tau*':>7}{'#swap':>7}{'prec':>7}{'real#':>7}")
    for i in models:
        r = eval_model(i, E, smin=smin)
        print(f"model{r['model']:<2}{r['cur']:>9.3f}{r['cos_swap']:>9.3f}{r['emb_swap']:>9.3f}"
              f"{r['emb_swap']-r['cos_swap']:>+9.3f}{r['emb_tau']:>7.2f}{r['emb_n']:>7}{r['emb_prec']:>7.2f}{r['real_swaps']:>7}")


if __name__ == "__main__":
    main()
