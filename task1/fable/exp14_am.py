"""Experiment 14: paired grouped OOF — C: 67+emp vs D: 67+emp+argmax-match."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr, smooth_doc, doc_slices
import lightgbm as lgb
import emp_llr, argmax_llr

X, y, g, names, doc_ids, doc_lens = load_trainval()
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)

DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
uniq = np.unique(g)
ydocs = np.concatenate([d["y"] for d in DOCS])
assert (ydocs == y).all()

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def bag_predict(Xtr, ytr, Xte, bags=3):
    ps = []
    for s in range(bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


def post(s, gg):
    return smooth_doc(s, gg, 4)


def run(n_repeats=4, k=6):
    accC, accD = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofC = np.zeros(len(y)); oofD = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            XC = np.concatenate([X, Xe], 1)
            XD = np.concatenate([X, Xe, Xm], 1)
            oofC[te] = bag_predict(XC[trn], y[trn], XC[te], bags=3)
            oofD[te] = bag_predict(XD[trn], y[trn], XD[te], bags=3)
        accC.append(tpr_at_fpr(post(oofC, g), y))
        accD.append(tpr_at_fpr(post(oofD, g), y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] C={accC[-1]:.4f} D={accD[-1]:.4f} "
              f"(paired Δ{accD[-1]-accC[-1]:+.4f})", flush=True)
        np.save("expD_oof_last.npy", oofD)
    print(f"\nC 67+emp     : {np.mean(accC):.4f} ± {np.std(accC):.4f}")
    print(f"D 67+emp+am  : {np.mean(accD):.4f} ± {np.std(accD):.4f}")


if __name__ == "__main__":
    run()
