"""Regenerate the best CNN variant (full_d16) OOF as a rank-average across
repeats -> a stable, representative artifact saved to exp3_cnn_oof.npy.

repeated_oof only keeps the last repeat's OOF (high variance); this averages the
per-repeat OOF rank scores so the saved array matches the reported mean metric."""
import numpy as np
from lab import load_trainval, tpr_at_fpr, fmt
import exp3_cnn as E

X, y, g, names, _, _ = load_trainval()
ncol = {n: i for i, n in enumerate(names)}
base = tpr_at_fpr(X[:, ncol["zmax_w22"]], y)

cfg = dict(ch=56, dropout=0.15, lr=2e-3, wd=1e-4, bs=32, max_ep=60,
           patience=10, seed0=0, dil=(1, 2, 4, 8, 16))
cols = list(range(X.shape[1]))
REPS = 4

acc = np.zeros(len(y), np.float64)
per = []
for rep in range(REPS):
    cfg_r = {**cfg, "seed0": rep}
    fp = E.make_fp(X, y, g, cols, cfg_r, n_seeds=2)
    # one full grouped-OOF pass (k=6) with this repeat's partition
    uniq = np.unique(g)
    rng = np.random.default_rng(rep)
    perm = rng.permutation(uniq)
    fold_of = {gg: i % 6 for i, gg in enumerate(perm)}
    foldid = np.array([fold_of[gg] for gg in g])
    oof = np.zeros(len(y), np.float64)
    for fdx in range(6):
        te = np.where(foldid == fdx)[0]
        trn = np.where(foldid != fdx)[0]
        oof[te] = fp(trn, te)
    per.append(tpr_at_fpr(oof, y))
    acc += E._rankpct(oof)
    print(f"repeat {rep}: TPR@0.1%={per[-1]:.4f}", flush=True)

avg = acc / REPS
print(f"per-repeat mean={np.mean(per):.4f}±{np.std(per):.4f}", flush=True)
print(f"AVG-OF-REPEATS OOF pooled TPR@0.1%={tpr_at_fpr(avg, y):.4f} "
      f"@0.05%={tpr_at_fpr(avg, y, 0.0005):.4f} "
      f"@0.2%={tpr_at_fpr(avg, y, 0.002):.4f}  (base={base:.4f})", flush=True)
np.save("exp3_cnn_oof.npy", avg)
print("saved exp3_cnn_oof.npy (rank-avg of 4 repeats)", flush=True)
