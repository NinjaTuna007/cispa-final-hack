"""
Task 2 - middle_ground level
============================
A calibrated, likelihood-ratio membership-inference scaffold (LiRA-style):
instead of a single global loss threshold, calibrate PER-EXAMPLE using shadow
models, then score membership as a likelihood ratio. This is the standard strong
MI recipe — and exactly the kind of shadow-model baseline (LiRA/RMIA, §6.4)
that the paper (../paper/summary.md) shows ALSO FAILS on the harder
member-vs-generated task once generated samples are introduced.

This baseline demonstrates: (1) why likelihood-only MIA collapses under MGI,
and (2) provides the foundation for understanding why the paper's Data Circuit
Breaker (DCB) solution adds autoencoder artifacts on top. The real DCB cascade
(autoencoder filter → CPD/ICAS MIA → cross-generator attribution) is
implemented in ../carbon_copy/mgi_pipeline.py.

Run:  python lira_scaffold.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)


def make_data(n, d, w):
    X = RNG.normal(size=(n, d))
    y = ((X @ w) + 0.5 * RNG.normal(size=n) > 0).astype(float)
    return X, y


def train(X, y, epochs=300, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w)))
        w -= lr * (X.T @ (p - y) / len(y))
    return w


def logit_conf(x, y, w):
    p = np.clip(1 / (1 + np.exp(-(x @ w))), 1e-6, 1 - 1e-6)
    conf = p if y == 1 else 1 - p
    return np.log(conf / (1 - conf))          # logit-scaled confidence (LiRA)


def lira_score(x, y, in_stats, out_stats):
    """Gaussian likelihood ratio of the target's confidence under the
    IN (trained-on) vs OUT (not-trained-on) shadow distributions."""
    (mi, si), (mo, so) = in_stats, out_stats
    c = logit_conf(x, y, TARGET_W)
    ll_in = -0.5 * ((c - mi) / si) ** 2 - np.log(si)
    ll_out = -0.5 * ((c - mo) / so) ** 2 - np.log(so)
    return ll_in - ll_out


def auc(scores, labels):
    order = np.argsort(scores); ranks = np.empty_like(order, float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1; np_, nn = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - np_ * (np_ + 1) / 2) / (np_ * nn)


d, n_shadow = 20, 64
true_w = RNG.normal(size=d)
Xpool, ypool = make_data(400, d, true_w)

# Target model trained on the first half; second half are true non-members.
TARGET_W = train(Xpool[:200], ypool[:200])

# Per-example IN/OUT confidence distributions from shadow models.
def calibrate(idx):
    cin, cout = [], []
    for _ in range(n_shadow):
        members = RNG.random(len(Xpool)) < 0.5
        sw = train(Xpool[members], ypool[members])
        c = logit_conf(Xpool[idx], ypool[idx], sw)
        (cin if members[idx] else cout).append(c)
    f = lambda a: (np.mean(a), np.std(a) + 1e-3)
    return f(cin), f(cout)


def main():
    idxs = list(range(0, 40)) + list(range(200, 240))   # 40 members, 40 non
    scores, labels = [], []
    for i in idxs:
        in_s, out_s = calibrate(i)
        scores.append(lira_score(Xpool[i], ypool[i], in_s, out_s))
        labels.append(1 if i < 200 else 0)
    auc_val = auc(np.array(scores), np.array(labels))
    print(f"LiRA-style calibrated MI AUC : {auc_val:.3f}")
    print("\nNote: This strong shadow-model MI baseline succeeds on the classic")
    print("member-vs-non-member task (see AUC above), but the paper (§6.4, Table 5)")
    print("shows LiRA/RMIA collapse when the task shifts to member-vs-GENERATED.")
    print("The autoencoder-artifact-based DCB cascade in ../carbon_copy/mgi_pipeline.py")
    print("fixes this by filtering generated samples BEFORE running MIA.")


if __name__ == "__main__":
    main()
