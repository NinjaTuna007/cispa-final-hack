"""Full-fit TCN (4 seeds, tables on all 180) + test inference.

Saves raw per-token test scores (no smoothing) to tcn_test_scores.npy,
aligned to lab.load('test') token order (same as build_v4.py).
NO submission is built here.
"""
import time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from exp20_tcn import fit_full_tcn, predict_test_tcn
from build_v4 import merge_test_shards   # argmax_cache test shards -> test.npz

merge_test_shards()
t0 = time.time()
bundle = fit_full_tcn(n_seeds=4, val_frac=0.15)
print(f"fit_full_tcn done [{time.time()-t0:.0f}s]", flush=True)

scores, yte, gte = predict_test_tcn(bundle, split="test")
np.save("tcn_test_scores.npy", scores)
print(f"predict_test_tcn done [{time.time()-t0:.0f}s]", flush=True)
print(f"len == 1394156 : {len(scores) == 1394156}  (len={len(scores)})")
print(f"all finite     : {bool(np.isfinite(scores).all())}")
print(f"min={scores.min():.6f} max={scores.max():.6f} mean={scores.mean():.6f}")
print("saved tcn_test_scores.npy", flush=True)
