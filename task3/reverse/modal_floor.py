"""Modal H100 sweep: train many learned-floor configs IN PARALLEL, pick the best
by held-out (test) E[Hungarian-SSIM].

Light image: only the facebank + self-contained learned_floor.py (no analytic
machinery / gradients needed — the floor is pure face->face).

  task3/.venv/bin/python -m modal run reverse/modal_floor.py
  task3/.venv/bin/python -m modal run reverse/modal_floor.py --steps 8000 --tag v1

Downloads each config's floor to reverse/ckpt/learned_floor_<tag>.pt and writes
reverse/ckpt/floor_sweep_<tag>.json with the ranked results.
"""
import json, os, io
import modal

HERE = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy")
    .add_local_file(os.path.join(HERE, "learned_floor.py"),
                    "/work/reverse/learned_floor.py", copy=True)
    .add_local_file(os.path.join(HERE, "facebank", "train.pt"),
                    "/work/reverse/facebank/train.pt", copy=True)
    .add_local_file(os.path.join(HERE, "facebank", "test.pt"),
                    "/work/reverse/facebank/test.pt", copy=True)
)

app = modal.App("cispa-task3-learned-floor", image=image)

# (init, lr, nb, tv, seed) — centroids is the strong bet; a few off-configs to be sure
GRID = [
    ("centroids", 0.03, 4, 0.0,  0),
    ("centroids", 0.05, 4, 0.0,  0),
    ("centroids", 0.10, 4, 0.0,  0),
    ("centroids", 0.05, 8, 0.0,  0),
    ("centroids", 0.05, 4, 0.01, 0),
    ("centroids", 0.05, 4, 0.003,0),
    ("centroids", 0.05, 4, 0.0,  1),
    ("centroids", 0.05, 4, 0.0,  2),
    ("centroids", 0.08, 8, 0.0,  0),
    ("centroids", 0.05, 8, 0.003,1),
    ("centroids", 0.05, 8, 0.0,  3),
    ("random",    0.05, 4, 0.0,  0),
    # --- push configs: higher nb (lower-variance gradient) to try to beat 0.4511 ---
    ("centroids", 0.03, 16, 0.0,  0),
    ("centroids", 0.03, 16, 0.0,  4),
    ("centroids", 0.02, 16, 0.0,  0),
    ("centroids", 0.03, 32, 0.0,  0),
    ("centroids", 0.02, 32, 0.0,  1),
    ("centroids", 0.04, 24, 0.0,  2),
    ("centroids", 0.03, 16, 0.001,0),
]


@app.function(gpu="H100", timeout=3600, memory=32768)
def train_cfg(init, lr, nb, tv, seed, steps):
    import sys, torch, traceback
    sys.path.insert(0, "/work/reverse")
    os.chdir("/work/reverse")
    tag = f"{init}_lr{lr}_nb{nb}_tv{tv}_s{seed}"
    try:
        import learned_floor as LF
        faces, m, hist = LF.train_floor(init=init, lr=lr, steps=steps, nb=nb, tv=tv,
                                        seed=seed, eval_every=250, log=print)
        buf = io.BytesIO(); torch.save(faces, buf)
        return tag, buf.getvalue(), float(m), hist
    except Exception:
        traceback.print_exc()
        return tag, b"", -1.0, []   # isolate failure; don't kill the whole app


@app.local_entrypoint()
def main(steps: int = 4000, tag: str = "v1"):
    ckdir = os.path.join(HERE, "ckpt"); os.makedirs(ckdir, exist_ok=True)
    args = [(init, lr, nb, tv, seed, steps) for (init, lr, nb, tv, seed) in GRID]
    results = []
    for name, fbytes, m, hist in train_cfg.starmap(args):
        if m < 0 or not fbytes:
            print(f"{name:38s} FAILED (skipped)"); continue
        path = os.path.join(ckdir, f"learned_floor_{name}.pt")
        open(path, "wb").write(fbytes)
        results.append({"tag": name, "test_hssim": m, "path": path,
                        "final_hist": hist[-3:] if hist else []})
        print(f"{name:38s} test E[HSSIM]={m:.4f}")
    results.sort(key=lambda r: -r["test_hssim"])
    json.dump(results, open(os.path.join(ckdir, f"floor_sweep_{tag}.json"), "w"), indent=2)
    print("\n=== RANKED ===")
    for r in results:
        print(f"  {r['test_hssim']:.4f}  {r['tag']}")
    best = results[0]
    print(f"\nBEST: {best['tag']}  test E[HSSIM]={best['test_hssim']:.4f}  "
          f"(current floor 0.349 -> delta/ViT {best['test_hssim']-0.349:+.4f}, "
          f"overall ~{2*(best['test_hssim']-0.349)/12:+.4f})")
