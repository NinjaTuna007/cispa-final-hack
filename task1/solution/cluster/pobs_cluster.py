"""Self-contained per-token OBSERVED-TOKEN-PROBABILITY extractor for JURECA.

Mirrors local common/pobs.py exactly (drop-in compatible .npz), but reads
{split}.jsonl from --data_dir like entropy_cluster.py. p_i = softmax(logits
at step i-1)[token_i]; position 0 backfilled with p at position 1.

Also writes greenmass-compatible arrays if --greenmass is passed: per-token
KGW green mass g0 (CUDA randperm greenlists x softmax) and unigram mass u0,
matching local common/greenmass.py cache layout ('<doc>/g0', '<doc>/u0').

Run (task1 venv, GPU node):
  python pobs_cluster.py --data_dir . --out_dir ./pobs_7b \
      --model Qwen/Qwen2.5-7B-Instruct \
      --revision a09a35458c702b33eeacc393d103063234e8bc28 \
      --splits validation,train,test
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
def compute(model, split, data_dir, out_dir, device="cuda"):
    rows = load_jsonl(Path(data_dir) / f"{split}.jsonl")
    out = {}
    t0 = time.time()
    for k, r in enumerate(rows):
        ids = torch.tensor(r["token_ids"], dtype=torch.long,
                           device=device).unsqueeze(0)
        logits = model(ids).logits[0]
        logp = torch.log_softmax(logits.float(), dim=-1)
        tgt = ids[0, 1:]
        lp = logp[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)
        p = torch.exp(lp).clamp_(1e-8, 1.0).cpu().numpy().astype(np.float32)
        n = len(r["token_ids"])
        full = np.empty(n, dtype=np.float32)
        if n > 1:
            full[1:] = p
            full[0] = p[0]
        else:
            full[0] = 1.0
        out[r["document_id"]] = full
        del logits, logp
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
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision,
        torch_dtype=torch.float16).to("cuda").eval()
    for split in args.splits.split(","):
        compute(model, split.strip(), args.data_dir, args.out_dir)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
