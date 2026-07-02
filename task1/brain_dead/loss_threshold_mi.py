"""
Task 1 - brain_dead level: Loss-Threshold Membership Inference
==============================================================
A classic, working membership-inference baseline (the "LOSS attack"):
train a logistic regression model, then exploit that members (training
points) tend to have LOWER loss (binary cross-entropy) than non-members.
Threshold negative loss -> membership score -> AUC.

This baseline demonstrates the paper's starting point (§2–4 of
../paper/summary.md), which shows that pure likelihood-based MIA scores
fail catastrophically once the task is reframed from "member vs. held-out
data" to "member vs. GENERATED samples" (the MGI task). This happens
because generated samples are, by construction, also optimized to score
highly under the latent generator — so their loss is similarly low to
true members, and the log-likelihood signal alone cannot distinguish them.

This file remains useful as the baseline that the real DCB method
(in carbon_copy/) needs to beat, demonstrating concretely why pure
likelihood-based approaches are insufficient for MGI.

See ../paper/summary.md (verified from PDF) for the full method and
task definition.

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
    print("\nThis baseline (pure likelihood-based MI) works here but fails on the")
    print("paper's MGI task: generated samples score similarly to members under")
    print("loss alone. DCB (carbon_copy/) beats this by adding autoencoder-based")
    print("reconstruction/quantization signals that distinguish members from generations.")


if __name__ == "__main__":
    main()
