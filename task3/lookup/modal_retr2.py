"""Stronger retrieval encoder: full-pool memory-bank InfoNCE (hard negatives for free).

v1 (modal_retr.py) used 2048 random negatives -> too easy, plateaued ~matching cosine. Here
each anchor is scored against ALL 61k clean pool embeddings (a cached memory bank, refreshed
each epoch) — so every coarsely-similar face is a negative, directly training the recall
bottleneck (separating similar faces). Positive = the anchor's own clean image, embedded with
grad and spliced into the logits. Returns encoder bytes -> lookup/ckpt/retr_enc2.pt.
"""
import os, io, modal

HERE = os.path.dirname(os.path.abspath(__file__))
vol = modal.Volume.from_name("cispa-retr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy")
    .add_local_file(os.path.join(HERE, "retr_model.py"), "/work/lookup/retr_model.py", copy=True)
)
app = modal.App("cispa-retr2", image=image)


@app.function(gpu="H100", timeout=3600, memory=32768, volumes={"/data": vol})
def train(epochs=80, bs=512, emb=128, width=64, lr=3e-4, temp=0.05):
    import sys, time
    import numpy as np, torch, torch.nn.functional as F
    sys.path.insert(0, "/work")
    from lookup.retr_model import Encoder
    dev = "cuda"
    d = torch.load("/data/retr_bundle.pt", weights_only=False)
    X, Y = d["X"].to(dev), d["Y"].to(dev)                          # uint8 on GPU
    N = X.shape[0]
    galX = Y.float().div(255)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(N, generator=g); ev, tr = perm[:2000], perm[2000:]

    enc = Encoder(emb=emb, width=width).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    logs = [f"pool {N} pairs, memory-bank InfoNCE, width={width}"]

    @torch.no_grad()
    def embed_pool():
        enc.eval(); e = []
        for s in range(0, N, 8192):
            e.append(enc(galX[s:s + 8192]))
        enc.train(); return torch.cat(e)                          # (N,d)

    @torch.no_grad()
    def evaluate(bankemb):
        enc.eval(); hit = 0
        for s in range(0, ev.shape[0], 2048):
            b = ev[s:s + 2048]
            nn = (enc(X[b].float().div(255)) @ bankemb.t()).argmax(1)
            hit += int((nn == b.to(dev)).sum())
        enc.train(); return hit / ev.shape[0]

    t0 = time.time()
    for ep in range(epochs):
        bank = embed_pool()                                        # memory bank (no grad), refreshed each epoch
        order = tr[torch.randperm(tr.shape[0], generator=g)]
        tot = 0.0; nb = 0
        for s in range(0, order.shape[0] - bs, bs):
            b = order[s:s + bs].to(dev)
            za = enc(X[b].float().div(255))                        # (bs,d) grad
            zp = enc(Y[b].float().div(255))                        # (bs,d) grad positive
            # logits vs full memory bank; replace the columns b with the fresh grad positive
            logits = za @ bank.t()                                 # (bs, N) cached
            logits.scatter_(1, b.view(-1, 1), (za * zp).sum(1, keepdim=True))  # true positive w/ grad
            loss = F.cross_entropy(logits / temp, b)               # target = own pool row
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            r1 = evaluate(bank)
            logs.append(f"ep{ep+1:03d} loss={tot/nb:.3f} recall@1(61k)={r1:.3f} ({time.time()-t0:.0f}s)")
            print(logs[-1], flush=True)
    buf = io.BytesIO(); torch.save({"state": enc.state_dict(), "emb": emb, "width": width}, buf)
    return buf.getvalue(), "\n".join(logs)


@app.local_entrypoint()
def main(epochs: int = 80, bs: int = 512, width: int = 64, lr: float = 3e-4, temp: float = 0.05):
    data, logs = train.remote(epochs=epochs, bs=bs, width=width, lr=lr, temp=temp)
    print(logs)
    out = os.path.join(HERE, "ckpt", "retr_enc2.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(data)
    print("wrote", out)
