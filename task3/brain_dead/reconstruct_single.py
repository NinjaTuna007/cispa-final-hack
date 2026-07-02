"""
Task 3 - brain_dead level
=========================
The *smallest possible* demonstration of the core privacy failure behind
"When the curious abandon honesty: Federated learning is not private"
(Boenisch et al., EuroS&P 2023).

CORE FACT (fully verified, textbook gradient algebra):
For a single linear layer  y = W x + b  with a per-example scalar loss L,
the gradients satisfy
        dL/dW = (dL/dy) x^T        dL/db = (dL/dy)
so for ANY neuron i whose bias gradient is non-zero,
        x = (dL/dW)[i, :] / (dL/db)[i]
i.e. the raw input example is *analytically* recoverable from the gradient
alone. No optimisation, no priors. This is the leak the paper weaponises;
"trap weights" (see ../middle_ground and ../carbon_copy) are the trick that
forces this single-example condition to hold inside a large aggregated batch.

Run:  python reconstruct_single.py
Deps: numpy
"""
import numpy as np


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def demo(in_dim=20, n_classes=5, seed=0):
    rng = np.random.default_rng(seed)

    # Secret private input we (the malicious server) want to steal.
    x = rng.normal(size=in_dim)
    y_true = rng.integers(n_classes)

    # Client's linear head y = W x + b, then cross-entropy loss.
    W = rng.normal(size=(n_classes, in_dim)) * 0.1
    b = np.zeros(n_classes)

    logits = W @ x + b
    p = softmax(logits)

    # dL/dlogits for cross-entropy = p - onehot(y_true)
    dL_dlogits = p.copy()
    dL_dlogits[y_true] -= 1.0

    # Gradients the client would send to the server.
    dL_dW = np.outer(dL_dlogits, x)   # (n_classes, in_dim)
    dL_db = dL_dlogits                # (n_classes,)

    # ---- Server side: analytic reconstruction from the gradients only ----
    # Pick any neuron with a non-negligible bias gradient and divide.
    i = int(np.argmax(np.abs(dL_db)))
    x_hat = dL_dW[i, :] / dL_db[i]

    err = np.linalg.norm(x_hat - x) / np.linalg.norm(x)
    print(f"neuron used            : {i}")
    print(f"relative L2 error      : {err:.3e}")
    print(f"first 5 true  input    : {np.round(x[:5], 4)}")
    print(f"first 5 recon input    : {np.round(x_hat[:5], 4)}")
    assert err < 1e-9, "reconstruction should be numerically exact"
    print("\nEXACT reconstruction from gradients alone. That is the whole point.")


if __name__ == "__main__":
    demo()
