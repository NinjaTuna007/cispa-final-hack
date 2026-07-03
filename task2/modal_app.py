"""Modal harness for the MGI G-escape attack — runs the REAL RAR-XL +
MaskGIT-VQGAN on a B200, so we can validate the L_A-escape lever, build the
RAR-CPD membership signal, and measure the full surrogate cascade offline.

Weights (rar_xl.bin 3.8GB + maskgit 218MB) live in a persistent Volume,
downloaded once. Our task2 code + the vendored 1d-tokenizer (RAR + tokenizer
modeling) are mounted at /task2.

Usage:
  modal run modal_app.py::download_weights
  modal run modal_app.py --step stats
  modal run modal_app.py --step attack
  modal run modal_app.py --step cascade
  modal run modal_app.py --step submission     # assemble full submission_v2.npz
  modal run modal_app.py --step fetch          # pull outputs -> ./modal_out/
"""
import io
import os
import runpy
import sys
from pathlib import Path

import modal

APP = modal.App("mgi-gescape")
VOL = modal.Volume.from_name("mgi-weights", create_if_missing=True)
W = "/weights"
OUT = "/weights/out"
MASKGIT = "maskgit-vqgan-imagenet-f16-256.bin"
RAR = "rar_xl.bin"
HERE = Path(__file__).resolve().parent

# Lightweight image for the weight download — NO code mount, so it never
# races with in-flight edits to task2/ (agents may be writing files there).
dl_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install("huggingface_hub")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # Blackwell (B200, sm_100) needs CUDA 12.8 wheels; torch+torchvision must be
    # ABI-matched (timm.layers imports torchvision).
    .uv_pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("numpy", "pillow", "omegaconf", "einops", "huggingface_hub",
                    "requests", "scipy", "timm")
    .add_local_dir(
        str(HERE), remote_path="/task2",
        ignore=["output/**", "submission/**", "modal_out/**", "**/__pycache__/**",
                "*.npy", "*.npz", "*.pdf", "*.log", "paper/**", ".git/**", "*.bin"],
    )
)


def _setup():
    """Wire weight symlinks so reconstruct_to_g finds the tokenizer at its
    expected path, put the vendored repo on sys.path (for RAR), cwd=/task2."""
    os.makedirs("/task2/dataset/model", exist_ok=True)
    for fn in (MASKGIT, RAR):
        link = f"/task2/dataset/model/{fn}"
        if not os.path.exists(link):
            os.symlink(f"{W}/{fn}", link)
    os.makedirs(OUT, exist_ok=True)
    for p in ("/task2", "/task2/vendor/1d-tokenizer"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir("/task2")


def _run_pyfile(pyfile: str, args: list) -> str:
    """Execute one of our argparse scripts as __main__, capturing output."""
    import contextlib
    import traceback
    _setup()
    buf = io.StringIO()
    sys.argv = [pyfile] + [str(a) for a in args]
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            runpy.run_path(f"/task2/{pyfile}", run_name="__main__")
    except SystemExit:
        pass
    except Exception:
        buf.write("\n=== EXCEPTION ===\n" + traceback.format_exc())
    VOL.commit()
    return buf.getvalue()


@APP.function(volumes={W: VOL}, image=dl_image, timeout=3600)
def download_weights():
    import shutil
    from huggingface_hub import hf_hub_download
    os.makedirs(W, exist_ok=True)
    for repo, fn in (("fun-research/TiTok", MASKGIT), ("yucornetto/RAR", RAR)):
        dst = f"{W}/{fn}"
        if os.path.exists(dst):
            print("have", dst, os.path.getsize(dst)); continue
        p = hf_hub_download(repo_id=repo, filename=fn)
        shutil.copy(p, dst)
        print("downloaded", dst, os.path.getsize(dst))
    VOL.commit()
    return sorted(os.listdir(W))


@APP.function(volumes={W: VOL}, image=image, gpu="B200", timeout=3600)
def run_script(pyfile: str, args: list):
    return _run_pyfile(pyfile, args)


@APP.function(volumes={W: VOL}, image=image)
def fetch(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


@APP.function(volumes={W: VOL}, image=image, gpu="B200", timeout=3600)
def build_submission_v2():
    """Assemble a full 1800-slot submission: the four M/N blocks exactly as
    sub_id 69 (M/N -> G reconstructed, M->N & N->M as-is) plus the two G-> blocks
    from the escape attack. Saves /weights/out/submission_v2.npz."""
    _setup()
    import numpy as np
    import reconstruct_to_g as R
    tok = R.MaskGitVQTokenizer(R.TOKENIZER_WEIGHT).to(R.DEVICE)
    imgs = R.load_reference_images()
    m_recon = R.reconstruct_set(tok, imgs[R.SRC["M"]])
    n_recon = R.reconstruct_set(tok, imgs[R.SRC["N"]])
    gm = np.load(f"{OUT}/escaped_gm.npy")
    gn = np.load(f"{OUT}/escaped_gn.npy")
    block = {
        ("M", "N"): imgs[R.SRC["M"]], ("M", "G"): m_recon,
        ("N", "M"): imgs[R.SRC["N"]], ("N", "G"): n_recon,
        ("G", "M"): gm,               ("G", "N"): gn,
    }
    out = np.empty((R.TOTAL_IMAGES, R.IMAGE_SIZE, R.IMAGE_SIZE, 3), dtype=np.uint8)
    for bi, key in enumerate(R.BLOCKS):
        out[bi * 300:(bi + 1) * 300] = block[key]
    names = np.array([f"{i:04d}" for i in range(R.TOTAL_IMAGES)])
    np.savez_compressed(f"{OUT}/submission_v2.npz", images=out, names=names)
    VOL.commit()
    return f"saved submission_v2.npz  shape={out.shape}"


@APP.local_entrypoint()
def main(step: str = "stats"):
    if step == "download":
        print(download_weights.remote())
    elif step == "stats":
        print(run_script.remote("offline_stats.py",
              ["--out", f"{OUT}/overshoot_targets.json"]))
    elif step == "attack":
        for mode in ("frozen", "free"):
            out = "escaped_gm.npy" if mode == "frozen" else "escaped_gn.npy"
            print(f"\n########## attack {mode} ##########")
            print(run_script.remote("attack_g_escape.py",
                  ["--mode", mode, "--out", f"{OUT}/{out}",
                   "--targets", f"{OUT}/overshoot_targets.json"]))
    elif step == "nll":
        print(run_script.remote("rar_cpd.py",
              ["--out", f"{OUT}/rar_nll_report.json", "--batch", "8"]))
    elif step == "cascade":
        print(run_script.remote("surrogate_cascade.py",
              ["--out", f"{OUT}/cascade_report.json",
               "--gm", f"{OUT}/escaped_gm.npy", "--gn", f"{OUT}/escaped_gn.npy"]))
    elif step == "submission":
        print(build_submission_v2.remote())
    elif step == "fetch":
        local = HERE / "modal_out"
        local.mkdir(exist_ok=True)
        for name in ("overshoot_targets.json", "escaped_gm.npy", "escaped_gn.npy",
                     "escaped_gm.report.json", "escaped_gn.report.json",
                     "cascade_report.json", "submission_v2.npz"):
            try:
                data = fetch.remote(f"{OUT}/{name}")
            except Exception as e:
                print("skip", name, e); continue
            (local / name).write_bytes(data)
            print("fetched", name, len(data))
    else:
        raise SystemExit(f"unknown step {step!r}")
