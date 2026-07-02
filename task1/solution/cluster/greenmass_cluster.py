"""Self-contained per-token KGW green-mass g0 / unigram mass u0 for JURECA.

Mirrors local common/greenmass.py exactly (drop-in .npz cache layout:
'<doc_id>/g0', '<doc_id>/u0'), but reads {split}.jsonl from --data_dir and
inlines the seed/greenlist construction (verified bit-exact locally in
strategies/kgw/kgw_detector.py) so it has no repo dependencies.

g0_i = P(next token is KGW-green | model logits at step i-1), greenlist =
CUDA randperm seeded by the anchored-minhash PRF of the 4-gram ending at i.
u0_i = same with the fixed unigram partition.

Run (task1 venv, GPU node):
  python greenmass_cluster.py --data_dir . --out_dir ./greenmass_7b \
      --model Qwen/Qwen2.5-7B-Instruct \
      --revision a09a35458c702b33eeacc393d103063234e8bc28 \
      --splits validation,train,test
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

# ---- KGW constants (verified: strategies/kgw/kgw_detector.py) ----
TABLE_SIZE = 1_000_003
SALT_KEY = 1306382177
GAMMA = 0.25
KGW_VOCAB = 151936          # permutation size used at generation time
CONTEXT_WIDTH = 4
_MOD = 2 ** 64 - 1

# repo's global fixed permutation table (CPU, seed 2971215073)
_rng = torch.Generator(device="cpu")
_rng.manual_seed(2971215073)
FIXED_TABLE = torch.randperm(TABLE_SIZE, device="cpu", generator=_rng)

# ---- unigram constants (verified: strategies/unigram/run.py) ----
UNI_KEY = 1873092841
UNI_FRACTION = 0.5
UNI_VOCAB = 152064


def _hash_fn(x: int) -> int:
    x = np.int64(x)
    return int.from_bytes(hashlib.sha256(x).digest()[:4], "little")


def build_uni_mask() -> np.ndarray:
    rng = np.random.default_rng(_hash_fn(UNI_KEY))
    n_green = int(UNI_FRACTION * UNI_VOCAB)
    mask = np.array([True] * n_green + [False] * (UNI_VOCAB - n_green))
    rng.shuffle(mask)
    return mask


def compute_seeds(token_ids):
    """anchored_minhash_prf seeds; seeds[j] governs token index j+3."""
    n = len(token_ids)
    if n < CONTEXT_WIDTH:
        return np.empty(0, np.uint64)
    ids = torch.as_tensor(token_ids, dtype=torch.long)
    H = FIXED_TABLE[ids % TABLE_SIZE] + 1
    k = n - CONTEXT_WIDTH + 1
    win_idx = (torch.arange(k).unsqueeze(1)
               + torch.arange(CONTEXT_WIDTH).unsqueeze(0))
    Hwin = H[win_idx]
    anchorH = H[CONTEXT_WIDTH - 1:].unsqueeze(1)
    prod = (SALT_KEY * Hwin) * anchorH        # int64 wraparound == repo
    prf_key = prod.min(dim=1).values
    pk = prf_key.numpy().astype(object)
    return np.array([(int(x) % _MOD) for x in pk], dtype=np.uint64)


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
    model_vocab = model.config.vocab_size
    gl_size = int(KGW_VOCAB * GAMMA)
    rng = torch.Generator(device=device)
    uni_mask = torch.from_numpy(
        build_uni_mask()[:model_vocab]).to(device)

    out = {}
    t0 = time.time()
    for k, r in enumerate(rows):
        ids = torch.tensor(r["token_ids"], dtype=torch.long,
                           device=device).unsqueeze(0)
        n = ids.shape[1]
        logits = model(ids).logits[0].float()
        probs = torch.softmax(logits, dim=-1)
        g0 = np.full(n, GAMMA, dtype=np.float32)
        seeds = compute_seeds(r["token_ids"])
        for j, seed in enumerate(seeds.tolist()):
            i = j + 3
            if i == 0:
                continue
            rng.manual_seed(int(seed) % _MOD)
            perm = torch.randperm(KGW_VOCAB, device=device, generator=rng)
            green_ids = perm[:gl_size]
            green_ids = green_ids[green_ids < model_vocab]
            g0[i] = float(probs[i - 1, green_ids].sum())
        u0_t = (probs[:-1] * uni_mask[None, :]).sum(dim=1)
        u0 = np.empty(n, dtype=np.float32)
        u0[1:] = u0_t.cpu().numpy()
        u0[0] = 0.5
        out[f"{r['document_id']}/g0"] = g0
        out[f"{r['document_id']}/u0"] = u0
        del logits, probs
        if (k + 1) % 50 == 0:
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
