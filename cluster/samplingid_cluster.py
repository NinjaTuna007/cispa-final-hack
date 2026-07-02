"""Identify the generator's sampling params (temperature tau, top-p) by
maximizing argmax-consistency separation on LABELED wm spans (train+val).

For each (tau, top_p) in a grid: candidate set = nucleus at top_p under
p^(1/tau) (renormalized); criterion score_v = log(max(R_v,eps)) / q_v with
q_v the renormalized nucleus prob; hit = observed token is argmax within
the nucleus. Reports, per config: hit-rate on wm-span tokens (any of the 3
keys) vs clean tokens; separation = wm_rate - clean_rate. The best config
sharpens every margin channel.

GPU node: python samplingid_cluster.py --data_dir .
"""
import argparse, json, time
import numpy as np
import torch

PRIMES = [10000019, 10000247, 10000439, 10000643, 10000747,
          10000867, 10000993, 10001213, 10001357, 10001501]
P2, P3, P4 = 100000007, 500001713, 15485863
M = 2 ** 13 - 1
MIX_P, MIX_S = 40499, 13
KEYS = [("g", 2004683203, 2), ("ta", 947821031, 3), ("tb", 1562881159, 3)]
TAUS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.3]
TOPPS = [0.8, 0.9, 0.95, 1.0]


def prf_rows(windows, sk, vocab, device):
    k = windows.shape[1]
    pr = torch.tensor(PRIMES[:k], dtype=torch.int64, device=device)
    wsum = (windows * pr[None, :]).sum(dim=1)
    v = torch.arange(vocab, dtype=torch.int64, device=device)
    h = (wsum[:, None] + P2 * v[None, :] + P3 * sk) * P4
    h = h * MIX_P
    h = h ^ (h >> MIX_S)
    h = torch.remainder(h, M)
    return h.to(torch.float32) / float(M)


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    ap.add_argument("--chunk", type=int, default=48)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float16).to(dev).eval()
    V = model.config.vocab_size
    EPS = 1e-4

    # counters[cfg][key] = [wm_hits, wm_tot, cl_hits, cl_tot]
    cnt = {(t, p): {kn: [0, 0, 0, 0] for kn, _, _ in KEYS} for t in TAUS for p in TOPPS}
    t0 = time.time()
    with torch.no_grad():
        for split in ("train", "validation"):
            rows = load_jsonl(f"{args.data_dir}/{split}.jsonl")
            for di, r in enumerate(rows):
                ids = torch.tensor(r["token_ids"], dtype=torch.long, device=dev)
                y = torch.tensor(r["labels"], dtype=torch.bool, device=dev)
                n = ids.shape[0]
                logits = model(ids.unsqueeze(0)).logits[0].float()
                for kn, sk, ng in KEYS:
                    pos = torch.arange(ng, n, device=dev)
                    for c0 in range(0, pos.shape[0], args.chunk):
                        ps = pos[c0:c0 + args.chunk]
                        win = torch.stack([ids[ps - ng + j] for j in range(ng)], dim=1)
                        R = prf_rows(win, sk, V, dev).clamp_min(EPS)
                        logR = torch.log(R)
                        lg = logits[ps - 1]                    # (m, V)
                        obs = ids[ps]
                        wm = y[ps]
                        for tau in TAUS:
                            pt = torch.softmax(lg / tau, dim=-1)
                            sp_, si = torch.sort(pt, dim=-1, descending=True)
                            csum = sp_.cumsum(dim=-1)
                            for topp in TOPPS:
                                # nucleus mask in sorted space: keep until csum >= topp
                                keep_sorted = (csum - sp_) < topp
                                # renormalized probs (zero outside nucleus)
                                q_sorted = torch.where(keep_sorted, sp_, torch.zeros_like(sp_))
                                q_sorted = q_sorted / q_sorted.sum(dim=-1, keepdim=True)
                                q = torch.zeros_like(pt).scatter_(1, si, q_sorted)
                                score = torch.where(q > 0, logR / q.clamp_min(1e-8),
                                                    torch.full_like(logR, -1e30))
                                am = score.argmax(dim=-1)
                                hit = (am == obs)
                                c = cnt[(tau, topp)][kn]
                                c[0] += int((hit & wm).sum()); c[1] += int(wm.sum())
                                c[2] += int((hit & ~wm).sum()); c[3] += int((~wm).sum())
                if (di + 1) % 30 == 0:
                    print(f"{split} {di+1}/{len(rows)} {time.time()-t0:.0f}s", flush=True)

    print("\n=== (tau, top_p): per-key wm-hit-rate / clean-hit-rate ===", flush=True)
    best = None
    for cfg, kd in cnt.items():
        # combined: max separation over keys (wm spans belong to one key each)
        seps = []
        line = f"tau={cfg[0]:.1f} topp={cfg[1]:.2f}: "
        for kn, c in kd.items():
            wr = c[0] / max(c[1], 1); cr = c[2] / max(c[3], 1)
            seps.append(wr - cr)
            line += f"{kn} {wr:.3f}/{cr:.3f}  "
        sep = max(seps)
        line += f"sep={sep:.3f}"
        print(line, flush=True)
        if best is None or sep > best[0]:
            best = (sep, cfg)
    print(f"\nBEST: tau={best[1][0]} top_p={best[1][1]} sep={best[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
