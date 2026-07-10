"""Modal GPU harness for Task 3 heavy compute (optimization refinement, ViT attack).

Stages the public HF dataset into a persistent Volume once, then runs GPU attacks
that would be infeasible on the local CPU at full scale (128 imgs x 10 models,
many iters/restarts).

Usage:
  .venv/bin/python -m modal run recon/modal_app.py::stage_data      # once
  .venv/bin/python -m modal run recon/modal_app.py::smoke           # verify GPU
"""
import modal

app = modal.App("cispa-task3")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy", "scikit-image", "PyWavelets", "huggingface_hub")
)
vol = modal.Volume.from_name("cispa-task3-data", create_if_missing=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600)
def stage_data():
    """Download gradients + models from the public HF dataset into the volume."""
    import os
    from huggingface_hub import snapshot_download
    snapshot_download("SprintML/FL_Data_Reconstruction", repo_type="dataset",
                      local_dir="/data/ds",
                      allow_patterns=["gradients/*", "models/*"])
    vol.commit()
    tot = 0
    for root, _, files in os.walk("/data/ds"):
        for f in files:
            tot += os.path.getsize(os.path.join(root, f))
    print(f"staged {tot/1e9:.2f} GB into volume")
    print("gradients:", sorted(os.listdir("/data/ds/gradients")))


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=600)
def smoke():
    import torch, os
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    p = "/data/ds/gradients/model1.pt"
    print("data present:", os.path.exists(p))
    if os.path.exists(p):
        g = torch.load(p, weights_only=False)
        W = g["gradients"]["net.0.weight"].cuda()
        b = g["gradients"]["net.0.bias"].cuda()
        cand = (W / b[:, None]).reshape(-1, 3, 64, 64)
        print("attack on GPU ok; cand shape", tuple(cand.shape), "device", cand.device)


@app.local_entrypoint()
def main():
    smoke.remote()
