"""Train the recon<->bank retrieval encoder on Modal H100 (local MPS hangs under CPU
contention from sibling jobs). Bundle (X recon, Y clean-positive, model) is uploaded to a
Modal Volume once:  .venv/bin/python -m modal volume put cispa-retr lookup/datasets/retr_bundle.pt /retr_bundle.pt
Then:  .venv/bin/python -m modal run lookup/modal_retr.py --epochs 60

Encoder returned as bytes -> lookup/ckpt/retr_enc.pt. Negatives are sampled from the 61k
clean pool images + in-batch (a representative subset of the 202k bank; generalizes).
"""
import os, io, modal

HERE = os.path.dirname(os.path.abspath(__file__))
vol = modal.Volume.from_name("cispa-retr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy")
    .add_local_file(os.path.join(HERE, "retr_model.py"), "/work/lookup/retr_model.py", copy=True)
)
app = modal.App("cispa-retr", image=image)


@app.function(gpu="H100", timeout=3600, memory=32768, volumes={"/data": vol})
def train(epochs=60, bs=512, negs=2048, emb=128, width=48, lr=3e-4, temp=0.05):
    import sys, time
    import numpy as np, torch, torch.nn.functional as F
    sys.path.insert(0, "/work")
    from lookup.retr_model import Encoder
    dev = "cuda"
    d = torch.load("/data/retr_bundle.pt", weights_only=False)
    X, Y, MOD = d["X"].to(dev), d["Y"].to(dev), d["model"]          # uint8 on GPU (each ~1.4GB fits H100 80GB)
    N = X.shape[0]
    logs = [f"pool {N} pairs, models {sorted(set(MOD.tolist()))}"]

    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(N, generator=g)
    ev, tr = perm[:2000], perm[2000:]
    # eval gallery = all pool clean images (unique-ish 61k) — proxy for the 202k bank
    galX = Y.float().div(255)
    ev_pos = ev.to(dev)                                              # positive for ev[i] is galX[ev[i]]

    enc = Encoder(emb=emb, width=width).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    @torch.no_grad()
    def evaluate():
        enc.eval()
        ge = []
        for s in range(0, N, 4096):
            ge.append(enc(galX[s:s + 4096]))
        ge = torch.cat(ge)                                          # (N,d)
        hit = 0
        for s in range(0, ev.shape[0], 1024):
            b = ev[s:s + 1024]
            qe = enc(X[b].float().div(255))
            nn = (qe @ ge.t()).argmax(1)                            # index into pool
            hit += int((nn.cpu() == b).sum())                       # true positive is pool row b
        enc.train()
        return hit / ev.shape[0]

    def aug(x):
        # anti-overfit augmentation applied to BOTH recon and clean identically-per-sample
        if torch.rand(1, device=dev).item() < 0.5:
            x = torch.flip(x, dims=[3])                             # horizontal flip
        return x

    import copy
    best_r1, best_state = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        order = tr[torch.randperm(tr.shape[0], generator=g)]
        tot = 0.0; nb = 0
        for s in range(0, order.shape[0] - bs, bs):
            b = order[s:s + bs]
            flip = torch.rand(1, device=dev).item() < 0.5
            recon = X[b].float().div(255); pos = Y[b].float().div(255)
            if flip:
                recon = torch.flip(recon, dims=[3]); pos = torch.flip(pos, dims=[3])
            neg_idx = torch.randint(0, N, (negs,), generator=g)
            neg = Y[neg_idx].float().div(255)
            za, zp, zn = enc(recon), enc(pos), enc(neg)
            gallery = torch.cat([zp, zn], 0)
            logits = (za @ gallery.t()) / temp
            loss = F.cross_entropy(logits, torch.arange(za.shape[0], device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        if (ep + 1) % 3 == 0 or ep == 0:
            r1 = evaluate()
            if r1 > best_r1:
                best_r1 = r1; best_state = copy.deepcopy({k: v.cpu() for k, v in enc.state_dict().items()})
            logs.append(f"ep{ep+1:03d} loss={tot/nb:.3f} recall@1(61k)={r1:.3f} best={best_r1:.3f} ({time.time()-t0:.0f}s)")
            print(logs[-1], flush=True)
    buf = io.BytesIO()
    torch.save({"state": best_state, "emb": emb, "width": width, "best_r1": best_r1}, buf)
    return buf.getvalue(), "\n".join(logs)


@app.local_entrypoint()
def main(epochs: int = 60, bs: int = 512, negs: int = 2048, width: int = 48, lr: float = 3e-4, temp: float = 0.05):
    data, logs = train.remote(epochs=epochs, bs=bs, negs=negs, width=width, lr=lr, temp=temp)
    print(logs)
    out = os.path.join(HERE, "ckpt", "retr_enc.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(data)
    print("wrote", out)
