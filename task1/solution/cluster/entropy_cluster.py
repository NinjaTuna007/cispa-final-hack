"""Self-contained per-token entropy extractor for the CLUSTER (JURECA).

No dependency on the local `common` package. Reads {split}.jsonl from --data_dir,
teacher-forces the authoritative token_ids through --model, and writes per-token
entropy H_i (entropy of the distribution that predicted token i) to
<out_dir>/<split>.npz keyed by document_id. Mirrors the local common/entropy.py
logic exactly so the outputs are drop-in compatible.

Run (inside the task1 venv, on a GPU node):
  python entropy_cluster.py --data_dir . --out_dir ./entropy_7b \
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
        ids = torch.tensor(r["token_ids"], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(ids).logits[0].float()          # (n, vocab)
        logZ = torch.logsumexp(logits, dim=-1)
        p = torch.softmax(logits, dim=-1)
        H = logZ - (p * logits).sum(dim=-1)             # entropy of each position's next-token dist
        Hn = H.detach().cpu().numpy()
        n = len(r["token_ids"])
        Ht = np.empty(n, dtype=np.float32)
        if n > 1:
            Ht[1:] = Hn[:n - 1]                          # H_for_token[i] = entropy predicting token i
            Ht[0] = Hn[0]
        elif n == 1:
            Ht[0] = 0.0
        out[r["document_id"]] = Ht
        del logits, p, H
        if (k + 1) % 200 == 0:
            print(f"{split}: {k+1}/{len(rows)} docs, {time.time()-t0:.0f}s", flush=True)
    op = Path(out_dir) / f"{split}.npz"
    op.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(op, **out)
    tot = sum(len(v) for v in out.values())
    print(f"wrote {op} ({len(out)} docs, {tot} tokens, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="./entropy_7b")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--splits", default="validation,train,test")
    a = ap.parse_args()

    print(f"loading {a.model} @ {a.revision} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.float16).to("cuda").eval()
    print(f"cuda: {torch.cuda.get_device_name(0)}", flush=True)
    for s in a.splits.split(","):
        compute(model, s.strip(), a.data_dir, a.out_dir)
    print("ALL DONE", flush=True)
