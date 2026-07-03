"""Single targeted floor config on Modal H100 (bypass the stuck full sweep).
Runs the winning high-nb config and downloads its 128-face floor directly.

  .venv/bin/python -m modal run reverse/modal_floor_one.py --nb 16 --lr 0.03 --steps 3000
"""
import os, io
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy")
    .add_local_file(os.path.join(HERE, "learned_floor.py"), "/work/reverse/learned_floor.py", copy=True)
    .add_local_file(os.path.join(HERE, "facebank", "train.pt"), "/work/reverse/facebank/train.pt", copy=True)
    .add_local_file(os.path.join(HERE, "facebank", "test.pt"), "/work/reverse/facebank/test.pt", copy=True)
)
app = modal.App("cispa-floor-one", image=image)


@app.function(gpu="H100", timeout=1800, memory=32768)
def train_one(lr, nb, steps, seed):
    import sys, torch, os
    sys.path.insert(0, "/work/reverse"); os.chdir("/work/reverse")
    import learned_floor as LF
    faces, m, hist = LF.train_floor(init="centroids", lr=lr, steps=steps, nb=nb, tv=0.0,
                                    seed=seed, eval_every=250, log=print)
    buf = io.BytesIO(); torch.save(faces, buf)
    return buf.getvalue(), float(m)


@app.local_entrypoint()
def main(lr: float = 0.03, nb: int = 16, steps: int = 3000, seed: int = 0):
    fbytes, m = train_one.remote(lr, nb, steps, seed)
    out = os.path.join(HERE, "ckpt", "floor_push_best.pt")
    open(out, "wb").write(fbytes)
    print(f"DONE nb={nb} lr={lr} steps={steps}: test E[HSSIM]={m:.4f} -> {out}")
