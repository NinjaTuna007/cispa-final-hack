"""Modal H100 full-bank cosine matcher: fuse full-res + lowpass standardized cosine
over the ENTIRE 202k CelebA bank -> top-K shortlist per query. GPU makes the otherwise
CPU-infeasible full-res full-bank pass trivial. Returns top-K bank indices for local
SSIM rerank.

Run:  modal run lookup/modal_fullbank.py
Writes /matches.pt into the cispa-task3-data volume; download with
  modal volume get cispa-task3-data /matches.pt lookup/_matches.pt --force
"""
import modal

app = modal.App("cispa-fullbank")
vol = modal.Volume.from_name("cispa-task3-data")
img = modal.Image.debian_slim().pip_install("torch", "numpy")


@app.function(image=img, gpu="H100", volumes={"/data": vol}, timeout=1800)
def match():
    import numpy as np, torch, time
    dev = "cuda"
    t0 = time.time()
    bank = np.load("/data/_bank32.npy", mmap_mode="r")   # (M,3,32,32) uint8
    M = bank.shape[0]
    R = bank.shape[-1]
    print("bank", bank.shape, "load", time.time() - t0)

    # Pre-standardize the whole bank on GPU, both views, in chunks -> keep on GPU.
    def std_flat(x):  # x (N,3,64,64) float in [0,1] -> (N,D) standardized
        y = x.reshape(x.shape[0], -1)
        y = y - y.mean(1, keepdim=True)
        return y / (y.std(1, keepdim=True) + 1e-6)

    def lowpass(x, k=24):
        y = torch.nn.functional.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
        y = y - y.mean(1, keepdim=True)
        return y / (y.std(1, keepdim=True) + 1e-6)

    # Standardized bank views on GPU: full (native 32x32) + lowpass 24x24.
    CH = 40000
    Bf = torch.empty((M, 3 * R * R), dtype=torch.float16, device=dev)
    Bl = torch.empty((M, 3 * 24 * 24), dtype=torch.float16, device=dev)
    for s in range(0, M, CH):
        e = min(s + CH, M)
        bc = torch.from_numpy(np.ascontiguousarray(bank[s:e])).to(dev).float().div_(255)
        Bf[s:e] = std_flat(bc).half()
        Bl[s:e] = lowpass(bc, 24).half()
    print("bank std done", time.time() - t0)

    Q = torch.load("/data/_queries.pt", map_location="cpu", weights_only=False)  # {i: (2,128,3,64,64)}
    Df, Dl = 3 * R * R, 3 * 24 * 24
    TOPK = 512
    out = {}
    for i, qs in Q.items():
        out[i] = []
        for v in range(qs.shape[0]):
            q = qs[v].to(dev).float()
            qr = torch.nn.functional.interpolate(q, size=(R, R), mode="area")
            qf = std_flat(qr).half(); ql = lowpass(q, 24).half()
            sim = (qf @ Bf.t()).float() / Df + (ql @ Bl.t()).float() / Dl   # (128, M)
            idx = sim.topk(TOPK, dim=1).indices.cpu()                        # (128, TOPK)
            out[i].append(idx)
        print(f"model{i} matched", time.time() - t0, flush=True)
    torch.save(out, "/data/matches.pt")
    vol.commit()
    print("saved /matches.pt", time.time() - t0)
    return {i: [a.shape for a in v] for i, v in out.items()}


@app.local_entrypoint()
def main():
    print(match.remote())
