"""Where is the recall? Probe cheap shortlist upgrades before any big pivot.

Ground truth = discriminate.recon_for (replica; paired_true bank idx per recon slot).
Reports shortlist recall (true idx in shortlist) for:
  cos@24/128     : current low-pass cosine k=24, topk=128           (baseline)
  cosU/128       : UNION of cosine shortlists at k=16,24,32,40 (topk=48 each, dedup)
  cos@24/512     : k=24, topk=512 (does simply taking more candidates help?)
  fnet_raw/128   : FaceNet emb, RAW recon query, topk=128
  fnet_ref/128   : FaceNet emb, REFINED recon query (per-model refiner), topk=128   <-- key test
Plus fnet_ref median rank of true (how far off refinement gets us).
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverse"))
from lookup import discriminate as D
from lookup.emb_match import EmbMatcher
from reverse.denoiser_bench import load_refiner

BANK = D.BANK
M = BANK.shape[0]


def lp(x, k):
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def cos_shortlist(recons, ks, topk, chunk=16384):
    """Union over ks of per-k topk cosine shortlists. Returns list of sets per slot."""
    P = recons.shape[0]
    rvs = {k: lp(recons, k) for k in ks}
    tv = {k: torch.full((P, topk), -1e9) for k in ks}
    ti = {k: torch.zeros((P, topk), dtype=torch.long) for k in ks}
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        for k in ks:
            sim = rvs[k] @ lp(bc, k).t()
            cat = torch.cat([tv[k], sim], 1)
            cati = torch.cat([ti[k], torch.arange(s, e).expand(P, -1)], 1)
            v, ii = cat.topk(topk, 1); tv[k], ti[k] = v, torch.gather(cati, 1, ii)
    return [set().union(*[set(ti[k][p].tolist()) for k in ks]) for p in range(P)]


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    dev = "mps"
    E = EmbMatcher(device=dev)
    print(f"{'model':<7}{'cos@24/128':>12}{'cosU/128':>10}{'cos@24/512':>12}{'fnet_raw':>10}{'fnet_ref':>10}{'ref_medrank':>12}")
    for i in models:
        recon, true, faces = D.recon_for(i)
        # cosine baseline (k=24, topk=128)
        sl_base = cos_shortlist(recon, [24], 128)
        r_base = np.mean([int(true[p].item() in sl_base[p]) for p in range(128)])
        # union multi-scale (topk=48 each)
        sl_u = cos_shortlist(recon, [16, 24, 32, 40], 48)
        r_u = np.mean([int(true[p].item() in sl_u[p]) for p in range(128)])
        # k=24 topk=512
        sl_512 = cos_shortlist(recon, [24], 512)
        r_512 = np.mean([int(true[p].item() in sl_512[p]) for p in range(128)])
        # facenet raw
        ti_raw, _, _ = E.shortlist(recon, topk=128)
        r_fraw = np.mean([int(true[p].item() in set(ti_raw[p].tolist())) for p in range(128)])
        # facenet refined
        ref = load_refiner(i, dev)
        if ref is not None:
            with torch.no_grad():
                refined = ref(recon.to(dev)).cpu().clamp(0, 1)
            ti_ref, _, _ = E.shortlist(refined, topk=128)
            r_fref = np.mean([int(true[p].item() in set(ti_ref[p].tolist())) for p in range(128)])
            qe = E.emb.embed(refined)
            sims = qe @ E.bank_emb.t()
            medrank = np.median([int((sims[p] > sims[p, true[p]]).sum().item()) + 1 for p in range(128)])
        else:
            r_fref, medrank = float("nan"), float("nan")
        print(f"model{i:<2}{r_base:>12.2f}{r_u:>10.2f}{r_512:>12.2f}{r_fraw:>10.2f}{r_fref:>10.2f}{medrank:>12.0f}")


if __name__ == "__main__":
    main()
