"""Experiment 16: paired E (halves..48 baseline now includes wide 80/128 emp+am windows automatically) — rerun of exp15 arms with widened HALVES; compare E_new vs exp15 E=0.3242."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr, smooth_doc
import lightgbm as lgb
import emp_llr, argmax_llr, kgw_llr

X, y, g, names, *_ = load_trainval()
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)

DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)
assert (np.concatenate([d["y"] for d in DOCS]) == y).all()

Xk, kcols = kgw_llr.build_matrix(DOCS)   # no fitting -> compute once
print("exact-kgw single feats:",
      {c: round(tpr_at_fpr(Xk[:, i], y), 4) for i, c in enumerate(kcols)
       if c.startswith("xkz") or c.startswith("xuz")}, flush=True)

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
    accD, accE = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofD = np.zeros(len(y)); oofE = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            XD = np.concatenate([X, Xe, Xm], 1)
            XE = np.concatenate([X, Xe, Xm, Xk], 1)
            oofD[te] = bag_predict(XD[trn], y[trn], XD[te], bags=3)
            oofE[te] = bag_predict(XE[trn], y[trn], XE[te], bags=3)
        accD.append(tpr_at_fpr(post(oofD, g), y))
        accE.append(tpr_at_fpr(post(oofE, g), y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] D={accD[-1]:.4f} E={accE[-1]:.4f} "
              f"(Δ{accE[-1]-accD[-1]:+.4f})", flush=True)
        np.save("expE_oof_last.npy", oofE)
    print(f"\nD 67+emp+am        : {np.mean(accD):.4f} ± {np.std(accD):.4f}")
    print(f"E D+exactKGW/Uni   : {np.mean(accE):.4f} ± {np.std(accE):.4f}")


if __name__ == "__main__":
    run()
