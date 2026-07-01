"""
Task 1 - brain_dead level
=========================
A REAL, runnable membership-inference baseline (the "LOSS attack"): train a
model, then exploit that members (training points) tend to have LOWER loss than
non-members. Threshold the loss -> membership score -> AUC.

This is the standard MI starting point. It is NOT the paper's MGI method (which
we could not read); it gives the team a correct, working baseline to build the
real member-vs-generated signal on top of. See ../paper/summary.md (UNVERIFIED).

Run:  python loss_threshold_mi.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)


def make_data(n, d):
    w = RNG.normal(size=d)
    X = RNG.normal(size=(n, d))
    logits = X @ w
    y = (logits + 0.5 * RNG.normal(size=n) > 0).astype(float)
    return X, y


def train_logreg(X, y, epochs=400, lr=0.5, l2=0.0):
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w)))
        grad = X.T @ (p - y) / n + l2 * w
        w -= lr * grad
    return w


def bce(X, y, w):
    p = np.clip(1 / (1 + np.exp(-(X @ w))), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(scores, labels):
    # Probability a random member outranks a random non-member (rank-based AUC).
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    d = 20
    Xtr, ytr = make_data(200, d)          # members
    Xte, yte = make_data(200, d)          # non-members (same distribution)

    # Overfit a bit (small data, no regularisation) so membership leaks via loss.
    w = train_logreg(Xtr, ytr, l2=0.0)

    loss_members = bce(Xtr, ytr, w)
    loss_nonmembers = bce(Xte, yte, w)

    # Membership score = -loss (members expected to have lower loss).
    scores = np.concatenate([-loss_members, -loss_nonmembers])
    labels = np.concatenate([np.ones(len(Xtr)), np.zeros(len(Xte))])

    print(f"mean loss  members     : {loss_members.mean():.4f}")
    print(f"mean loss  non-members : {loss_nonmembers.mean():.4f}")
    print(f"loss-threshold MI AUC  : {auc(scores, labels):.3f}  (0.5 = no leak)")
    print("\nBaseline only. Replace the score with the paper's member-vs-generated "
          "signal once the PDF is available.")


if __name__ == "__main__":
    main()
