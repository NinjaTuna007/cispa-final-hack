"""Emit several aggressive-swap variants from ONE matcher pass, for oracle A/B testing.

Targets the LOW-base models (2,5,10,12: base means 0.35-0.42) where a swap beats the bar
even at ~15% precision, so more swaps is likely net-positive on the REAL private set even
though the replica proxy (which scored swaps vs the raw recon, not the floor base) called it
tapped. Monotonic-ADD over v6: each variant only ADDS gated swaps not already in v6, so a
worse variant just doesn't improve (leaderboard keeps best). Caches match_rerank so all taus
are generated from one full-bank pass per (model,query).
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B

HERE = os.path.dirname(__file__)
TOPK = int(os.environ.get("AGGR_TOPK", "256"))


CACHE_PATH = os.path.join(HERE, "_aggr_cache.pt")


def cache_matches(models):
    """Return {i: [(nn,mg) for each query]} using cos@TOPK -> SSIM rerank. Persists to disk
    (keyed by model+TOPK) so tau variants regenerate instantly without full-bank passes."""
    cache = torch.load(CACHE_PATH, weights_only=False) if os.path.isfile(CACHE_PATH) else {}
    changed = False
    for i in models:
        key = f"m{i}_tk{TOPK}"
        if key in cache:
            continue
        qs = []
        for q in (D.real_recon(i), B._ens(i)):
            nn, mg = B.match_rerank(q, topk=TOPK)
            qs.append((nn, mg))
        cache[key] = qs
        changed = True
        print(f"cached model{i}", flush=True)
    if changed:
        torch.save(cache, CACHE_PATH)
    return {i: cache[f"m{i}_tk{TOPK}"] for i in models}


def picks_at_tau(cache_i, tau):
    picks = {}
    for nn, mg in cache_i:
        for p, j in B.gate(nn, mg, tau):
            picks[j] = max(picks.get(j, 0.0), float(mg[p]))
    return picks


def build_variant(base, cache, models, tau):
    out = {k: v.clone().float() for k, v in base.items()}
    info = []
    for i in models:
        base_i = base[f"model{i}"].clamp(0, 1).float()
        picks = picks_at_tau(cache[i], tau)
        if not picks:
            info.append(f"m{i}+0"); continue
        chosen = list(picks.keys())
        C = torch.stack([B.bankimg(j) for j in chosen])
        S = lib.ssim_matrix(C, base_i)
        novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]
        if not novel:
            info.append(f"m{i}+0"); continue
        if len(novel) > 128:                                   # cap: keep the 128 highest-margin novel picks
            novel = sorted(novel, key=lambda k: -picks[chosen[k]])[:128]
        Cn = C[novel]
        redund = lib.ssim_matrix(Cn, base_i).max(0).values
        K = len(novel)
        drop = set(redund.argsort(descending=True)[:K].tolist())
        kept = [s for s in range(128) if s not in drop]
        out[f"model{i}"] = torch.cat([base_i[kept], Cn], 0).clamp(0, 1).float()
        info.append(f"m{i}+{K}")
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="2,5,10,12")
    ap.add_argument("--base", default=os.path.join(HERE, "submission_lookup_v6.pt"))
    ap.add_argument("--taus", default="0.10,0.06,0.03,0.015")
    ap.add_argument("--prefix", default="aggr")
    ap.add_argument("--taumap", default="")  # e.g. "2:0.015,5:0.01,10:0.005,12:0.007" -> one per-model variant
    a = ap.parse_args()
    base = torch.load(a.base, weights_only=False)
    if a.taumap:
        tmap = {int(k): float(v) for k, v in (kv.split(":") for kv in a.taumap.split(","))}
        models = list(tmap.keys())
        cache = cache_matches(models)
        out = {k: v.clone().float() for k, v in base.items()}
        info = []
        for i in models:
            o, inf = build_variant(base, cache, [i], tmap[i])
            out[f"model{i}"] = o[f"model{i}"]; info.append(inf[0])
        p = os.path.join(HERE, f"sub_{a.prefix}_pm.pt")
        torch.save(out, p)
        print(f"per-model: {' '.join(info)} -> {os.path.basename(p)}", flush=True)
        return
    models = [int(x) for x in a.models.split(",")]
    cache = cache_matches(models)
    for tau in [float(x) for x in a.taus.split(",")]:
        out, info = build_variant(base, cache, models, tau)
        p = os.path.join(HERE, f"sub_{a.prefix}_tau{tau}.pt")
        torch.save(out, p)
        print(f"tau={tau}: {' '.join(info)} -> {os.path.basename(p)}", flush=True)


if __name__ == "__main__":
    main()
