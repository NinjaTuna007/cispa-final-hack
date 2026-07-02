"""
Task 3 (FL Data Reconstruction) — submission helper.

Uploads a .pt file of reconstructed images to the judge. The file must
torch.load() to a dict with EXACTLY the keys model1..model12, each a tensor of
shape (128, 3, 64, 64), float, pixel values in [0, 1], no NaN/Inf. See task.md
→ "Submission format" for the full contract. This script validates locally
before uploading so you don't waste a submission (rate limit: 1 / 5 min).

Set API_KEY + FILE_PATH, then SUBMIT = True.
"""
import os
import sys
import requests
from pathlib import Path

import torch

BASE_URL  = "http://35.192.205.84:80"
API_KEY   = "YOUR_API_KEY_HERE"

TASK_ID   = "21-fl-audit"
FILE_PATH = Path("/PATH/submission.pt")
SUBMIT    = False                       # set True to actually upload FILE_PATH


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def validate(path):
    """Mirror the grader's checks; fail loudly before spending a submission."""
    obj = torch.load(path, weights_only=False)
    if not isinstance(obj, dict):
        die("Submission must be a dict of model1..model12.")
    expected = {f"model{i}" for i in range(1, 13)}
    if set(obj) != expected:
        die(f"Keys must be exactly model1..model12 (no underscore). Got: {sorted(obj)}")
    for k, t in obj.items():
        if tuple(t.shape) != (128, 3, 64, 64):
            die(f"{k}: shape must be (128,3,64,64), got {tuple(t.shape)}.")
        if not torch.is_floating_point(t):
            die(f"{k}: must be a float tensor, got {t.dtype}.")
        if not torch.isfinite(t).all():
            die(f"{k}: contains NaN or Inf.")
        lo, hi = t.min().item(), t.max().item()
        if lo < 0 or hi > 1:
            die(f"{k}: pixels must be in [0,1], got [{lo:.3f}, {hi:.3f}].")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > 300:
        die(f"File too large: {size_mb:.1f} MB (limit 300 MB).")
    print(f"OK: 12 models, all (128,3,64,64) float in [0,1], {size_mb:.1f} MB.")


def main():
    if not os.path.isfile(FILE_PATH):
        die(f"File not found: {FILE_PATH}")
    validate(FILE_PATH)

    if not SUBMIT:
        print("SUBMIT is False -- set SUBMIT = True (and API_KEY/FILE_PATH) to upload.")
        return

    try:
        with open(FILE_PATH, "rb") as f:
            files = {"file": (FILE_PATH.name, f, "application/octet-stream")}
            resp = requests.post(
                f"{BASE_URL}/submit/{TASK_ID}",
                headers={"X-API-Key": API_KEY},
                files=files,
                timeout=(10, 120),
            )
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text}
        if resp.status_code == 413:
            die("Upload rejected: file too large (HTTP 413).")
        resp.raise_for_status()
        print("Successfully submitted.")
        print("Server response:", body)
        if body.get("submission_id"):
            print(f"Submission ID: {body['submission_id']}")
    except requests.exceptions.RequestException as e:
        print(f"Submission error: {e}")
        detail = getattr(e, "response", None)
        if detail is not None:
            try:
                print("Server response:", detail.json())
            except Exception:
                print("Server response (text):", detail.text)
        sys.exit(1)


if __name__ == "__main__":
    main()
