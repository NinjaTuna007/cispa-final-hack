"""Fit the full_d16 CNN ensemble on all 180 labeled docs and score the test set.
Saves cnn_test_scores.npy (rank-avg over seeds, token order) + trainval sanity.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from exp3_cnn import fit_full, predict_test
from lab import load_trainval, load, tpr_at_fpr

t0 = time.time()
X, y, g, names, *_ = load_trainval()
cfg = dict(ch=56, dropout=0.15, lr=2e-3, wd=1e-4, bs=32,
           max_ep=60, patience=10, seed0=0, dil=(1, 2, 4, 8, 16))
bundle = fit_full(names, cfg, n_seeds=4)
print(f"fit_full done [{time.time()-t0:.0f}s]", flush=True)

# in-sample-ish sanity on trainval (fit used internal val subsets; optimistic)
s_tr, y_tr, g_tr = predict_test(bundle, "train")
s_va, y_va, g_va = predict_test(bundle, "validation")
s = np.concatenate([s_tr, s_va]); yy = np.concatenate([y_tr, y_va])
print(f"trainval (optimistic) pooled TPR@0.1% = {tpr_at_fpr(s, yy):.4f}", flush=True)

s_te, _, g_te = predict_test(bundle, "test")
np.save("cnn_test_scores.npy", s_te)
print(f"test scored: {s_te.shape} [{time.time()-t0:.0f}s] -> cnn_test_scores.npy",
      flush=True)
