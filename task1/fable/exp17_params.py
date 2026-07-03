"""Experiment 17: lgbm hyperparameter variants on the E feature set (X+emp+am+kgw),
paired partitions, box4 post."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr, smooth_doc
import lightgbm as lgb
import emp_llr, argmax_llr, kgw_llr

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)
Xk, _ = kgw_llr.build_matrix(DOCS)

BASE = dict(objective="binary", learning_rate=0.05, num_leaves=31,
            min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
            bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
            verbosity=-1, n_jobs=-1)

VARIANTS = {
    "base bag3": (dict(), 3),
    "leaves63 bag3": (dict(num_leaves=63, min_child_samples=300), 3),
    "ff0.5 bag6": (dict(feature_fraction=0.5), 6),
    "trees600 lr.03 bag3": (dict(n_estimators=600, learning_rate=0.03), 3),
}


def run(n_repeats=3, k=6):
    acc = {v: [] for v in VARIANTS}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {v: np.zeros(len(y)) for v in VARIANTS}
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            XE = np.concatenate([X, Xe, Xm, Xk], 1)
            for v, (kw, bags) in VARIANTS.items():
                ps = []
                for s in range(bags):
                    p = dict(BASE); p.update(kw); p["random_state"] = s
                    clf = lgb.LGBMClassifier(**p)
                    clf.fit(XE[trn], y[trn])
                    ps.append(clf.predict_proba(XE[te])[:, 1])
                oofs[v][te] = np.mean(ps, 0)
        for v in VARIANTS:
            acc[v].append(tpr_at_fpr(smooth_doc(oofs[v], g, 4), y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in VARIANTS), flush=True)
    print("\n=== summary ===")
    for v in VARIANTS:
        a = np.array(acc[v])
        print(f"{v:22s}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
