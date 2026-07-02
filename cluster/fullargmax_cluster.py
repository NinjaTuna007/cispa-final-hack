"""FULL-VOCAB exact argmax-consistency extraction (K=infinity margins).

For every position i and key (gumbel, ts_a, ts_b): compute the PRF value
R_v for ALL vocab candidates v, score_v = log(max(R_v,eps))/p_v (the exact
Gumbel-max selection criterion), and store for the OBSERVED token:
  rank  = #candidates with strictly higher score (int32; 0 == exact argmax)
  margin= score(obs) - max_{v!=obs} score(v)  (float16)
Under watermarking-with-this-key the observed token IS the argmax (rank 0,
margin >= 0 up to top-p/temperature caveats); under H0 rank ~ p-dependent.
This is the exact version of the top-K margin channel (K=40/100).

Run on a GPU node:
  python fullargmax_cluster.py --data_dir . --out_dir ./fullargmax \
      --model Qwen/Qwen2.5-7B-Instruct --revision a09a35... \
      --split test --shard 0 --nshards 4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

# --- exact PRF constants (wm_detect.py, bit-verified vs textseal repo) ------
PRIMES = [10000019, 10000247, 10000439, 10000643, 10000747,
          10000867, 10000993, 10001213, 10001357, 10001501]
P2, P3, P4 = 100000007, 500001713, 15485863
M = 2 ** 13 - 1
MIX_P, MIX_S = 40499, 13
GUMBEL_KEY, GUMBEL_NGRAM = 2004683203, 2
TS_KEY_A, TS_KEY_B, TS_NGRAM = 947821031, 1562881159, 3


def prf_rows(windows, sk, vocab, device):
    """windows: (m, k) int64 tensor. Returns (m, V) float32 R values."""
    k = windows.shape[1]
    pr = torch.tensor(PRIMES[:k], dtype=torch.int64, device=device)
    wsum = (windows * pr[None, :]).sum(dim=1)                # (m,)
    v = torch.arange(vocab, dtype=torch.int64, device=device)  # (V,)
    h = (wsum[:, None] + P2 * v[None, :] + P3 * sk) * P4
    h = h * MIX_P
    h = h ^ (h >> MIX_S)
    h = torch.remainder(h, M)
    return h.to(torch.float32) / float(M)


def parity_check():
    """Bit-parity vs the exact numpy reference on random samples (CPU)."""
    rng = np.random.default_rng(0)
    win = rng.integers(0, 151936, size=(64, 3)).astype(np.int64)
    tgt = rng.integers(0, 151936, size=64).astype(np.int64)
    for sk in (GUMBEL_KEY, TS_KEY_A, TS_KEY_B):
        w = torch.tensor(win)
        r_all = prf_rows(w, sk, 151936, "cpu")
        r_t = r_all[torch.arange(64), torch.tensor(tgt)].numpy()
        # numpy reference (same formula)
        k = win.shape[1]
        pr = np.array(PRIMES[:k], dtype=np.int64)
        wsum = (win * pr).sum(axis=1)
        h = (wsum + np.int64(P2) * tgt + np.int64(P3) * np.int64(sk)) * np.int64(P4)
        h = h * np.int64(MIX_P)
        h = h ^ (h >> MIX_S)
        h = h % np.int64(M)
        r_np = h.astype(np.float64) / M
        assert np.allclose(r_t, r_np, atol=1e-6), f"PRF PARITY FAIL sk={sk}"
    print("PRF parity OK", flush=True)


def load_jsonl(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="./fullargmax")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()

    parity_check()
    from transformers import AutoModelForCausalLM
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision,
        torch_dtype=torch.float16).to(dev).eval()
    V = model.config.vocab_size

    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    rows = rows[args.shard::args.nshards]
    out = {}
    t0 = time.time()
    KEYS = [("g", GUMBEL_KEY, GUMBEL_NGRAM),
            ("ta", TS_KEY_A, TS_NGRAM),
            ("tb", TS_KEY_B, TS_NGRAM)]
    EPS = 1e-4   # R quantized to 1/8191; eps below one quantum
    with torch.no_grad():
        for di, r in enumerate(rows):
            ids = torch.tensor(r["token_ids"], dtype=torch.long, device=dev)
            n = ids.shape[0]
            logits = model(ids.unsqueeze(0)).logits[0].float()   # (n, V)
            logp = torch.log_softmax(logits, dim=-1)
            p = torch.exp(logp).clamp_(1e-8, 1.0)                # (n, V)
            res = {f"rank_{kn}": np.zeros(n, np.int32) for kn, _, _ in KEYS}
            res.update({f"margin_{kn}": np.zeros(n, np.float16) for kn, _, _ in KEYS})
            for kn, sk, ng in KEYS:
                # positions ng..n-1 have full context
                pos = torch.arange(ng, n, device=dev)
                for c0 in range(0, pos.shape[0], args.chunk):
                    ps = pos[c0:c0 + args.chunk]                  # (m,)
                    win = torch.stack([ids[ps - ng + j] for j in range(ng)], dim=1)
                    R = prf_rows(win, sk, V, dev)                 # (m, V)
                    # p row for the step predicting token at ps: logits at ps-1
                    prow = p[ps - 1]                              # (m, V)
                    score = torch.log(R.clamp_min(EPS)) / prow    # (m, V)
                    obs = ids[ps]
                    s_obs = score[torch.arange(len(ps), device=dev), obs]
                    better = (score > s_obs[:, None]).sum(dim=1)
                    score[torch.arange(len(ps), device=dev), obs] = -1e30
                    s_max = score.max(dim=1).values
                    res[f"rank_{kn}"][ps.cpu().numpy()] = better.cpu().numpy()
                    res[f"margin_{kn}"][ps.cpu().numpy()] = \
                        (s_obs - s_max).cpu().numpy().astype(np.float16)
            for k2, v2 in res.items():
                out[f"{r['document_id']}/{k2}"] = v2
            if (di + 1) % 10 == 0:
                print(f"{args.split} shard {args.shard}: {di+1}/{len(rows)} "
                      f"docs, {time.time()-t0:.0f}s", flush=True)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    fp = od / f"{args.split}_shard{args.shard}of{args.nshards}.npz"
    np.savez_compressed(fp, **out)
    print(f"saved {fp} ({len(rows)} docs, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
