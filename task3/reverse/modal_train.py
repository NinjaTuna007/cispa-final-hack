"""Modal fan-out: train all 10 per-model refiners in PARALLEL on cloud GPUs.

Reuses the exact local train.py logic inside each container (code + facebank +
gradients baked into the image), so results match the local path. ~10 min wall
for all 10 vs ~4 hrs serial on the local MPS.

  # once the workspace spend limit is raised:
  .venv/bin/python -m modal run reverse/modal_train.py            # all 10
  .venv/bin/python -m modal run reverse/modal_train.py --models 1,4,6,12

Downloads refiner_model{i}.pt + result_model{i}.json into reverse/ckpt/.
"""
import json, os
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FULL = dict(base=48, epochs=28, anchor="guide", guide_sigma=2.0, fixed=0)
DOWN = dict(base=48, epochs=32, anchor="input", guide_sigma=1.5, fixed=1)  # color-fixed front-end
CFG = {1: FULL, 4: FULL, 5: FULL, 8: FULL, 6: FULL, 10: FULL, 12: FULL,
       2: DOWN, 7: DOWN, 3: {**DOWN, "epochs": 34}}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy", "scikit-image", "pillow")
    # code
    .add_local_file(os.path.join(HERE, "train.py"), "/work/reverse/train.py", copy=True)
    .add_local_file(os.path.join(HERE, "harness.py"), "/work/reverse/harness.py", copy=True)
    .add_local_file(os.path.join(HERE, "model.py"), "/work/reverse/model.py", copy=True)
    .add_local_file(os.path.join(HERE, "cnn_fix.py"), "/work/reverse/cnn_fix.py", copy=True)
    .add_local_file(os.path.join(ROOT, "recon", "lib.py"), "/work/recon/lib.py", copy=True)
    .add_local_file(os.path.join(ROOT, "recon", "replica.py"), "/work/recon/replica.py", copy=True)
    # data: facebank (train/val) + real gradients/models (lib reads ../dataset)
    .add_local_file(os.path.join(HERE, "facebank", "train.pt"), "/work/reverse/facebank/train.pt", copy=True)
    .add_local_file(os.path.join(HERE, "facebank", "val.pt"), "/work/reverse/facebank/val.pt", copy=True)
    .add_local_dir(os.path.join(ROOT, "dataset", "gradients"), "/work/dataset/gradients", copy=True)
    .add_local_dir(os.path.join(ROOT, "dataset", "models"), "/work/dataset/models", copy=True)
)

app = modal.App("cispa-task3-refiners", image=image)


@app.function(gpu="H100", timeout=3600, memory=16384)
def train_one(i, cfg, noise_type="gauss", ntrain=16000, tag="", seed=0):
    import subprocess
    cmd = ["python", "-u", "/work/reverse/train.py", "--model", str(i),
           "--ntrain", str(ntrain), "--bs", "128", "--cache_pool", "0",
           "--base", str(cfg["base"]), "--epochs", str(cfg["epochs"]),
           "--anchor", cfg["anchor"], "--guide_sigma", str(cfg["guide_sigma"]),
           "--fixed", str(cfg.get("fixed", 0)), "--seed", str(seed),
           "--noise_type", noise_type, "--tag", tag]
    subprocess.run(cmd, cwd="/work", check=True)
    ck = open(f"/work/reverse/ckpt/refiner_model{i}{tag}.pt", "rb").read()
    res = json.load(open(f"/work/reverse/ckpt/result_model{i}{tag}.json"))
    return i, ck, res


@app.local_entrypoint()
def main(models: str = "", noise_type: str = "gauss", ntrain: int = 16000,
         epochs: int = 0, tag: str = "", seed: int = 0):
    order = [int(x) for x in models.split(",")] if models else \
            [1, 4, 6, 12, 5, 8, 10, 2, 7, 3]
    ckdir = os.path.join(HERE, "ckpt"); os.makedirs(ckdir, exist_ok=True)
    args = []
    for i in order:
        cfg = dict(CFG[i])
        if epochs:
            cfg["epochs"] = epochs
        args.append((i, cfg, noise_type, ntrain, tag, seed))
    summary = {}
    for i, ck, res in train_one.starmap(args):
        open(os.path.join(ckdir, f"refiner_model{i}{tag}.pt"), "wb").write(ck)
        json.dump(res, open(os.path.join(ckdir, f"result_model{i}{tag}.json"), "w"), indent=2)
        summary[i] = res
        print(f"model{i:<2} refined={res['refined_best']:.4f} tv={res['tv_best']:.4f} "
              f"gain={res['gain_vs_tv']:+.4f}")
    json.dump(summary, open(os.path.join(ckdir, f"modal_summary{tag}.json"), "w"), indent=2)
