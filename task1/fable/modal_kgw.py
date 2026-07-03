"""Modal GPU job: exact per-position KGW green-mass S_g (top-K self-hash) and
unigram green-mass S_u from the true 7B distribution.

KGW (ff-anchored_minhash_prf-4-True-1306382177, gamma=.25, delta=1.5,
CUDA randperm): each candidate v at position i has its own greenlist seeded by
min-hash of (H(ctx4) anchored by H(v)). We compute the green bit for the top-K
candidates by 7B prob and approximate S_g = sum_topK p_v g_v + gamma*(1-sum p).
Exact per-token KGW LLR then = delta*g_x - log(1 + (e^delta - 1) S_g).

Unigram (fixed greenlist, numpy RNG, vocab 152064, key 1873092841, strength 1):
S_u = p . mask  -> LLR_uni = 1*g_u(x) - log(1 + (e-1) S_u).

Output npz per split: doc_id -> (n, 3) float16 [S_g, S_u, sumP_topK].

Run: modal run modal_kgw.py --smoke ; modal run modal_kgw.py
"""
import io, json
from pathlib import Path
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.1", "accelerate>=1.0",
                 "numpy", "huggingface_hub", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
app = modal.App("wm-kgw-mass")
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
TABLE_SIZE = 1_000_003
SALT_KEY = 1306382177
GAMMA = 0.25
KGW_VOCAB = 151936
CONTEXT_WIDTH = 4
MOD = 2**64 - 1
UNI_KEY = 1873092841
UNI_VOCAB = 152064
TOPK = 64


@app.function(image=image, gpu="H100", volumes={"/root/.cache/huggingface": hf_vol},
              timeout=7200)
def extract(docs: list) -> bytes:
    import time
    import numpy as np
    import torch

    dev = "cuda"
    t0 = time.time()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16).to(dev).eval()

    # fixed_table from the KGW repo: torch.randperm(1000003, gen seed 2971215073) CPU
    rng = torch.Generator(device="cpu")
    rng.manual_seed(2971215073)
    fixed_table = torch.randperm(TABLE_SIZE, device="cpu", generator=rng)  # int64

    # unigram fixed mask
    import hashlib
    def hfn(x):
        return int.from_bytes(hashlib.sha256(np.int64(x)).digest()[:4], "little")
    nrng = np.random.default_rng(hfn(UNI_KEY))
    umask = np.array([True] * int(0.5 * UNI_VOCAB) + [False] * (UNI_VOCAB - int(0.5 * UNI_VOCAB)))
    nrng.shuffle(umask)
    umask_t = torch.tensor(umask, device=dev)

    grng = torch.Generator(device=dev)
    gl = int(KGW_VOCAB * GAMMA)

    def hashint(ids):
        return fixed_table[ids % TABLE_SIZE] + 1

    perm_cache = {}
    def green_bit(seed_int, v):
        key = (seed_int, v)
        r = perm_cache.get(key)
        if r is None:
            grng.manual_seed(seed_int % MOD)
            perm = torch.randperm(KGW_VOCAB, device=dev, generator=grng)
            r = bool((perm[:gl] == v).any().item())
            perm_cache[key] = r
        return r

    out = {}
    with torch.no_grad():
        for kdoc, (doc_id, tids) in enumerate(docs):
            n = len(tids)
            F = np.zeros((n, 3), dtype=np.float16)
            if n >= CONTEXT_WIDTH:
                ids = torch.tensor(tids, dtype=torch.long, device=dev).unsqueeze(0)
                logits = model(ids).logits[0].float()          # (n, V)
                V = logits.shape[1]
                probs = torch.softmax(logits, dim=-1)
                # unigram mass: predicted dist for token i is probs[i-1]
                pu = probs[:, :UNI_VOCAB] if V >= UNI_VOCAB else probs
                su = (pu * umask_t[:pu.shape[1]]).sum(dim=-1)   # (n,)
                F[1:, 1] = su[:n-1].detach().cpu().numpy().astype(np.float16)
                # KGW top-K green mass for positions i>=3
                idsl = torch.tensor(tids, dtype=torch.long)     # cpu
                H = hashint(idsl)                                # (n,) int64 cpu
                topv = torch.topk(probs, TOPK, dim=-1)           # over V
                top_idx = topv.indices.cpu()                     # (n, K)
                top_p = topv.values.cpu()                        # (n, K)
                for i in range(CONTEXT_WIDTH - 1, n):
                    # context = tokens i-3..i, anchor = candidate v (self-salt)
                    Hctx = H[i-3:i+1].clone()                    # last is anchor slot
                    cand = top_idx[i-1]                          # candidates for position i
                    pc = top_p[i-1]
                    if cand.max() >= KGW_VOCAB:
                        keep = cand < KGW_VOCAB
                        cand = cand[keep]; pc = pc[keep]
                    Hc = hashint(cand)                           # (K,)
                    # prf_key = min over the 4 window positions of SALT*H_w*H_anchor
                    # window tokens = (t[i-3],t[i-2],t[i-1], v) with anchor v
                    Hw = torch.stack([Hctx[0].repeat(len(cand)), Hctx[1].repeat(len(cand)),
                                      Hctx[2].repeat(len(cand)), Hc], dim=1)  # (K,4)
                    prod = (SALT_KEY * Hw) * Hc.unsqueeze(1)
                    prf = prod.min(dim=1).values                 # (K,) int64
                    sg = 0.0; psum = 0.0
                    for cidx in range(len(cand)):
                        v = int(cand[cidx]); pv = float(pc[cidx])
                        seed = int(prf[cidx]) % MOD
                        if green_bit(seed, v):
                            sg += pv
                        psum += pv
                    F[i, 0] = sg + GAMMA * max(0.0, 1.0 - psum)
                    F[i, 2] = psum
                del logits, probs
            out[doc_id] = F
            if (kdoc + 1) % 10 == 0:
                print(f"  {kdoc+1}/{len(docs)} {time.time()-t0:.0f}s "
                      f"cache={len(perm_cache)}", flush=True)
            if len(perm_cache) > 3_000_000:
                perm_cache.clear()
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    print(f"done {len(out)} docs {time.time()-t0:.0f}s", flush=True)
    return buf.getvalue()


def _load_split(split):
    ds = Path(__file__).resolve().parent.parent / "dataset" / f"{split}.jsonl"
    return [[d["document_id"], d["token_ids"]]
            for d in map(json.loads, open(ds)) if d]


@app.local_entrypoint()
def main(smoke: bool = False, workers: int = 24):
    out_dir = Path(__file__).resolve().parent / "kgw_cache"
    out_dir.mkdir(exist_ok=True)
    splits = ["validation"] if smoke else ["train", "validation", "test"]
    for split in splits:
        docs = _load_split(split)
        if smoke:
            docs = docs[:4]
        dst = out_dir / f"{split}.npz"
        if dst.exists():
            print(f"skip {dst}"); continue
        if len(docs) <= 95 and not smoke:
            k = 4
        elif smoke:
            k = 1
        else:
            k = workers
        if k == 1:
            blob = extract.remote(docs)
            with open(dst, "wb") as fh:
                fh.write(blob)
            print(f"wrote {dst}")
        else:
            chunks = [docs[i::k] for i in range(k)]
            for i, blob in enumerate(extract.map(chunks)):
                with open(out_dir / f"{split}_shard{i}.npz", "wb") as fh:
                    fh.write(blob)
            print(f"wrote {k} shards for {split}")
    print("ALL DONE")
