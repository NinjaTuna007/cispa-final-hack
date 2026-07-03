"""Modal probe: which generator model/settings explain the gumbel argmax gap?

Gumbel-max is deterministic: emitted x = argmax_v u_v^{1/p_v}. With the true
generator p, the match rate inside gumbel spans should be ~100% (minus edits).
We observe 23-47% with Qwen2.5-7B-Instruct at T=1.0 -> probe candidates:
different Qwen sizes, base vs Instruct, repetition penalties, temperatures.

For each candidate: match bits for gumbel key at several arms, train+val docs.
Arms per model: [T1.0, T1.0+rp1.05, T1.0+rp1.1, T1.0+rp1.2, T0.95, T1.05]

Run:  modal run modal_probe.py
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
app = modal.App("wm-probe")
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

GUMBEL_KEY = 2004683203
ARMS = ("T10", "rp105", "rp110", "rp120", "T095", "T105")


@app.function(image=image, gpu="H100", volumes={"/root/.cache/huggingface": hf_vol},
              timeout=7200)
def probe(model_name: str, docs: list) -> bytes:
    import time
    import numpy as np
    import torch

    dev = "cuda"
    t0 = time.time()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto").eval()
    print(f"[{model_name}] loaded {time.time()-t0:.0f}s", flush=True)

    PRIMES = torch.tensor([10000019, 10000247, 10000439], dtype=torch.int64, device=dev)
    P2 = 100000007; P3 = 500001713; P4 = 15485863
    M = 2**13 - 1; MIXP = 40499; SHIFT = 13

    def prf_all(ctx, key, V):
        k = ctx.shape[0]
        w = (ctx * PRIMES[:k]).sum()
        v = torch.arange(V, dtype=torch.int64, device=dev)
        h = (w + P2 * v + P3 * key) * P4
        h = h * MIXP
        h = h ^ (h >> SHIFT)
        h = h % M
        return h.to(torch.float32) / float(M)

    out = {}
    with torch.no_grad():
        for kdoc, (doc_id, tids) in enumerate(docs):
            n = len(tids)
            F = np.zeros((n, len(ARMS)), dtype=np.float16)
            if n >= 4:
                ids = torch.tensor(tids, dtype=torch.long, device=dev).unsqueeze(0)
                logits = model(ids).logits[0].float().to(dev)   # (n, V)
                V = logits.shape[1]
                t = torch.tensor(tids, dtype=torch.int64, device=dev)
                # repetition-penalty variants: HF style over the full prefix
                seen = torch.zeros((n, V), dtype=torch.bool, device=dev)
                run = torch.zeros(V, dtype=torch.bool, device=dev)
                for i in range(n):
                    seen[i] = run
                    if int(tids[i]) < V:
                        run[int(tids[i])] = True
                for i in range(2, n):
                    x = int(tids[i])
                    if x >= V:
                        continue
                    ug = prf_all(t[i-2:i], GUMBEL_KEY, V)
                    lug = torch.log(torch.clamp(ug, min=1.0/(2*M)))
                    lg = logits[i-1]
                    for a, arm in enumerate(ARMS):
                        if arm.startswith("rp"):
                            pen = float(arm[2:]) / 100.0
                            z = lg.clone()
                            m_ = seen[i]
                            z[m_] = torch.where(z[m_] > 0, z[m_] / pen, z[m_] * pen)
                            lp = torch.log_softmax(z, -1)
                        else:
                            T = float(arm[1:]) / (10.0 if len(arm) == 3 else 100.0)
                            lp = torch.log_softmax(lg / T, -1)
                        score = lug * torch.exp(-lp)
                        F[i, a] = 1.0 if int(torch.argmax(score)) == x else 0.0
                del logits, seen
            out[doc_id] = F
            if (kdoc + 1) % 30 == 0:
                print(f"[{model_name}] {kdoc+1}/{len(docs)} {time.time()-t0:.0f}s",
                      flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    print(f"[{model_name}] done {time.time()-t0:.0f}s", flush=True)
    return buf.getvalue()


MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]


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
def main():
    out_dir = Path(__file__).resolve().parent / "probe_cache"
    out_dir.mkdir(exist_ok=True)
    docs = _load_split("train") + _load_split("validation")
    calls = []
    for m in MODELS:
        tag = m.split("/")[-1]
        dst = out_dir / f"{tag}.npz"
        if dst.exists():
            print(f"skip {tag}")
            continue
        calls.append((tag, dst, probe.spawn(m, docs)))
    for tag, dst, c in calls:
        blob = c.get()
        with open(dst, "wb") as fh:
            fh.write(blob)
        print(f"wrote {dst}")
    print("ALL DONE")
