# ⚡ UPDATE: Modal H100 is now UNBLOCKED — use it, don't grind on MPS

The main session just confirmed **Modal works** (the old spend-limit block is lifted —
verified a GPU function ran on an NVIDIA A10; H100 is available too). Your gradient-
inversion attack on 128 ViT images will be **far faster and can do many more
iterations/restarts on Modal H100** than on the local MPS. Strongly consider running the
optimization there.

**Template to copy (`reverse/modal_floor.py`)** shows the exact pattern:
- `modal.Image.debian_slim(python_version="3.12").pip_install("torch","numpy","scipy")`
  then `.add_local_file(...)` to ship your attack code + the needed `.pt` files
  (`dataset/models/model{9,11}.pt`, `dataset/gradients/model{9,11}.pt`, and if you use the
  CelebA-lookup finish, `lookup/datasets/banks/crop178.npy`).
- `@app.function(gpu="H100", timeout=3600, memory=32768)` for the attack; return the
  recovered tensors as bytes (`io.BytesIO` + `torch.save`) and write them locally in the
  `@app.local_entrypoint()`.
- Run: `.venv/bin/python -m modal run reverse/<your_modal_file>.py`

Do the offline replica validation (SSIM vs known faces) either inside the Modal function
or locally after downloading — must beat **0.451** to help. Still: **do NOT submit to the
oracle** (shared key). Deliver `vit_attack/vit_9_11.pt` + `vit_attack/RESULT.md`.
