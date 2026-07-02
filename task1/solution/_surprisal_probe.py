"""Diagnostic: does a per-token surprisal (AI-vs-human) signal help TPR@0.1%FPR?

Watermark can only be ON for AI-generated tokens -> every human token is a
guaranteed negative. Surprisal (NLL of the realized token under a Qwen proxy)
is high for human text, low for model-generated text. If our top false
positives are human-like (high surprisal), gating them out lowers the 0.1%-FPR
threshold and raises TPR. This tests that on validation (GPU, 0.5B, ~10s).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "strategies/textseal_gumbel_entropy")
sys.path.insert(0, "strategies/textseal_gumbel")
from common import data, metric  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE = "common/entropy_cache/Qwen2.5-0.5B-Instruct/surprisal_validation.npz"


def compute_surprisal(split):
    import torch
    from transformers import AutoModelForCausalLM
    rows = data.load(split)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    out = {}
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor(r["token_ids"], dtype=torch.long, device="cuda").unsqueeze(0)
            logits = model(ids).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
            tok = ids[0]
            n = len(r["token_ids"])
            nll = np.empty(n, dtype=np.float32)
            if n > 1:
                lp = logp[torch.arange(n - 1, device="cuda"), tok[1:]].cpu().numpy()
                nll[1:] = -lp
                nll[0] = nll[1]
            else:
                nll[0] = 0.0
            out[r["document_id"]] = nll
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def main():
    if os.path.exists(CACHE):
        z = np.load(CACHE); S = {k: z[k] for k in z.files}
        print("loaded cached surprisal")
    else:
        print("computing surprisal (0.5B, val) ..."); S = compute_surprisal("validation")

    rows = data.load("validation")
    det = {}
    with open("strategies/textseal_gumbel_entropy/scores_validation.jsonl") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line); det[r["document_id"]] = np.array(r["raw"], float)

    zc = np.concatenate([det[r["document_id"]] for r in rows])
    sur = np.concatenate([S[r["document_id"]] for r in rows])
    y = np.concatenate([np.array(r["labels"]) for r in rows])
    neg = y == 0

    base = metric.tpr_at_fpr(zc, y, 0.001)
    print(f"\nbaseline val TPR@0.1%FPR = {base:.4f}")
    print(f"surprisal  pos mean={sur[y==1].mean():.2f}  neg mean={sur[neg].mean():.2f}")

    # the ~0.1% highest-scoring negatives are the FPs that set the threshold
    k = max(int(0.001 * neg.sum()), 20)
    thr = np.sort(zc[neg])[::-1][k]
    top_fp = neg & (zc >= thr)
    print(f"top-{k} FP negatives: surprisal mean={sur[top_fp].mean():.2f} "
          f"(vs all-neg {sur[neg].mean():.2f}, pos {sur[y==1].mean():.2f})")
    print("  -> if top-FP surprisal >> pos surprisal, they're human-like and a gate should help\n")

    print("surprisal gate sweep (kill tokens with surprisal above percentile):")
    best = (base, "none")
    for pct in (99.5, 99, 98, 97, 95, 90, 85, 80, 70, 60, 50):
        t = np.percentile(sur, pct)
        gated = zc.copy(); gated[sur > t] = -1e9
        tpr = metric.tpr_at_fpr(gated, y, 0.001)
        frac_pos_killed = (sur[y == 1] > t).mean()
        print(f"  keep<=p{pct:<4} (t={t:.2f}): TPR={tpr:.4f}  (kills {frac_pos_killed:.1%} of positives)")
        if tpr > best[0]:
            best = (tpr, f"p{pct}")
    print(f"\nBEST gate: TPR={best[0]:.4f} at {best[1]}  (baseline {base:.4f}, "
          f"delta {best[0]-base:+.4f})")


if __name__ == "__main__":
    main()
