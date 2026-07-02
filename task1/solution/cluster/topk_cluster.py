"""Top-K candidate ids + probabilities per position from the 7B (JURECA).

For every token position i, stores the top-K next-token candidates of the
step that PREDICTED token i (softmax of logits at i-1), aligned to i like
common/pobs.py. Output npz per split: '<doc>/ids' int32 (n,K),
'<doc>/p' float16 (n,K). Position 0 gets the observed token with p=1.

This feeds the exact Gumbel-max argmax-consistency test:
   x_t = argmax_v R_v^{1/p_v}  (R_v = PRF(context, v), reproducible).

Run (task1 venv, GPU node):
  python topk_cluster.py --data_dir . --out_dir ./topk_7b \
      --model Qwen/Qwen2.5-7B-Instruct \
      --revision a09a35458c702b33eeacc393d103063234e8bc28 \
      --splits validation,train,test --k 40
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def compute(model, split, data_dir, out_dir, K, device="cuda"):
    rows = load_jsonl(Path(data_dir) / f"{split}.jsonl")
    out = {}
    t0 = time.time()
    for k, r in enumerate(rows):
        ids = torch.tensor(r["token_ids"], dtype=torch.long,
                           device=device).unsqueeze(0)
        n = ids.shape[1]
        logits = model(ids).logits[0].float()          # (n, V)
        probs = torch.softmax(logits, dim=-1)
        tp, ti = torch.topk(probs[:-1], K, dim=-1)     # steps 0..n-2 -> tokens 1..n-1
        ids_out = np.empty((n, K), dtype=np.int32)
        p_out = np.zeros((n, K), dtype=np.float16)
        ids_out[1:] = ti.cpu().numpy().astype(np.int32)
        p_out[1:] = tp.cpu().numpy().astype(np.float16)
        ids_out[0] = int(r["token_ids"][0])
        p_out[0, 0] = 1.0
        out[f"{r['document_id']}/ids"] = ids_out
        out[f"{r['document_id']}/p"] = p_out
        del logits, probs
        if (k + 1) % 100 == 0:
            print(f"{split}: {k+1}/{len(rows)} docs, {time.time()-t0:.0f}s",
                  flush=True)
    op = Path(out_dir) / f"{split}.npz"
    op.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(op, **out)
    print(f"{split}: saved {op} ({len(rows)} docs, {time.time()-t0:.0f}s)",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--splits", default="validation,train,test")
    ap.add_argument("--k", type=int, default=40)
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision,
        torch_dtype=torch.float16).to("cuda").eval()
    for split in args.splits.split(","):
        compute(model, split.strip(), args.data_dir, args.out_dir, args.k)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
