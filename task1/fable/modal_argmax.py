"""Modal GPU job: Gumbel-max / TextSeal argmax-match features from the true 7B.

Gumbel-max generation is DETERMINISTIC given the PRF key and the sampling
distribution p: emitted x = argmax_v u_v^{1/p_v}  (u_v = PRF(ctx, v, key)).
So for every position we compute, over the FULL vocab:
    dgap = (1/p_x) ln u_x  -  max_v (1/p_v) ln u_v   (<= 0; == 0 iff x is the argmax)
and match bits at a temperature grid (p = softmax(logits/T)), for the gumbel
key and both textseal keys. Cheap exact PRF (int64 arithmetic) on GPU; no RNG.

Output: npz per split keyed by doc_id -> float16 array (n, F):
  cols = [dg_T10, dg_T08, mg_T10, mg_T09, mg_T08, mg_T12,
          da_T10, ma_T10, ma_T08, db_T10, mb_T10, mb_T08]
  (dg/da/db = dgap gumbel/tsA/tsB at T=1; m* = match bits at temps)

Run:  modal run modal_argmax.py --smoke
      modal run modal_argmax.py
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
app = modal.App("wm-argmax")
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
GUMBEL_KEY = 2004683203
TS_KEY_A = 947821031
TS_KEY_B = 1562881159


@app.function(image=image, gpu="H100", volumes={"/root/.cache/huggingface": hf_vol},
              timeout=7200)
def extract(docs: list) -> bytes:
    """docs: list of [doc_id, token_ids]. Returns npz bytes doc_id -> (n,12) f16."""
    import time
    import numpy as np
    import torch

    dev = "cuda"
    t0 = time.time()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16).to(dev).eval()
    print(f"loaded {time.time()-t0:.0f}s; {len(docs)} docs", flush=True)

    PRIMES = torch.tensor([10000019, 10000247, 10000439], dtype=torch.int64, device=dev)
    P2 = 100000007; P3 = 500001713; P4 = 15485863
    M = 2**13 - 1; MIXP = 40499; SHIFT = 13

    def prf_all(ctx, key, V):
        """ctx: (k,) int64 tensor context (oldest..newest). Returns (V,) float32 u."""
        k = ctx.shape[0]
        w = (ctx * PRIMES[:k]).sum()
        v = torch.arange(V, dtype=torch.int64, device=dev)
        h = (w + P2 * v + P3 * key) * P4
        h = h * MIXP
        h = h ^ (h >> SHIFT)
        h = h % M
        return h.to(torch.float32) / float(M)

    TEMPS_G = (1.0, 0.9, 0.8, 1.2)
    out = {}
    with torch.no_grad():
        for kdoc, (doc_id, tids) in enumerate(docs):
            n = len(tids)
            F = np.zeros((n, 12), dtype=np.float16)
            if n >= 4:
                ids = torch.tensor(tids, dtype=torch.long, device=dev).unsqueeze(0)
                logits = model(ids).logits[0].float()      # (n, V)
                V = logits.shape[1]
                t = torch.tensor(tids, dtype=torch.int64, device=dev)
                logp_T = {}
                for T in set(TEMPS_G):
                    logp_T[T] = torch.log_softmax(logits / T, dim=-1)  # (n, V)
                for i in range(2, n):
                    x = int(tids[i])
                    if x >= V:
                        continue
                    # gumbel: ctx = tokens[i-2:i]
                    ug = prf_all(t[i-2:i], GUMBEL_KEY, V)
                    lug = torch.log(torch.clamp(ug, min=1.0/(2*M)))
                    for j, T in enumerate(TEMPS_G):
                        lp = logp_T[T][i-1]                 # dist that emitted token i
                        score = lug * torch.exp(-lp)        # (1/p) ln u  (negative)
                        if j == 0:
                            am = int(torch.argmax(score))
                            F[i, 0] = float(score[x] - score[am])
                            F[i, 2] = 1.0 if am == x else 0.0
                            # rank of x in descending score order (0 = argmax)
                            F[i, 1] = float((score > score[x]).sum())
                        else:
                            F[i, 2 + j] = 1.0 if int(torch.argmax(score)) == x else 0.0
                    if i >= 3:
                        lp1 = logp_T[1.0][i-1]; lp8 = logp_T[0.8][i-1]
                        for base, key in ((6, TS_KEY_A), (9, TS_KEY_B)):
                            u = prf_all(t[i-3:i], key, V)
                            lu = torch.log(torch.clamp(u, min=1.0/(2*M)))
                            s1 = lu * torch.exp(-lp1)
                            am1 = int(torch.argmax(s1))
                            F[i, base + 0] = float(s1[x] - s1[am1])
                            F[i, base + 1] = 1.0 if am1 == x else 0.0
                            # reuse the T08 slot for the rank under T=1
                            F[i, base + 2] = float((s1 > s1[x]).sum())
                del logits, logp_T
            out[doc_id] = F
            if (kdoc + 1) % 25 == 0:
                print(f"  {kdoc+1}/{len(docs)} {time.time()-t0:.0f}s", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    print(f"done {len(out)} docs {time.time()-t0:.0f}s {buf.tell()/1e6:.1f}MB", flush=True)
    return buf.getvalue()


def _load_split(split):
    ds = Path(__file__).resolve().parent.parent / "dataset" / f"{split}.jsonl"
    docs = []
    with open(ds) as fh:
        for line in fh:
            line = line.strip()
            if line:
                d = json.loads(line)
                docs.append([d["document_id"], d["token_ids"]])
    return docs


@app.local_entrypoint()
def main(smoke: bool = False, workers: int = 12):
    out_dir = Path(__file__).resolve().parent / "argmax_cache"
    out_dir.mkdir(exist_ok=True)
    splits = ["train", "validation"] if smoke else ["train", "validation", "test"]
    for split in splits:
        docs = _load_split(split)
        if smoke:
            docs = docs[:6]
        dst = out_dir / f"{split}.npz"
        if dst.exists():
            print(f"skip {dst}")
            continue
        if len(docs) <= 120:
            blob = extract.remote(docs)
            with open(dst, "wb") as fh:
                fh.write(blob)
        else:
            # shard across containers; write raw shard files (merge locally later)
            k = workers
            chunks = [docs[i::k] for i in range(k)]
            for i, blob in enumerate(extract.map(chunks)):
                with open(out_dir / f"{split}_shard{i}.npz", "wb") as fh:
                    fh.write(blob)
            print(f"wrote {k} shards for {split}")
            continue
        print(f"wrote {dst}")
    print("ALL DONE")
