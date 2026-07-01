"""
Task 2 - carbon_copy level  (aim: faithful reproduction)
========================================================
Full attack pipeline for "When the curious abandon honesty: Federated
learning is not private" (Boenisch et al., EuroS&P 2023).

Threat model: an ACTIVELY MALICIOUS server (relaxing honest-but-curious).
The server crafts and pushes "trap weights" as the global model. Clients run
FedSGD and return gradients. Even under SECURE AGGREGATION (the server only
sees the *sum* of client gradients) individual private examples are recovered,
because the reconstruction identity is linear and survives summation.

Pipeline:
  1. build_trap_model      -> craft trap weights for the first linear layer
  2. client_gradient       -> each client returns dL/dW, dL/db for its data
  3. secure_aggregate      -> server sees only the SUM over all clients
  4. analytic_reconstruct  -> pull single-activation neurons -> raw inputs
  5. evaluate              -> match to ground truth, report reconstruction rate

Run:  python attack.py
Deps: numpy

=====================  VERIFICATION STATUS  =====================
VERIFIED (textbook / independently checkable):
  - the dW/db = x single-example identity
  - linearity => secure aggregation does not prevent recovery
  - single-activation trap neurons yield exact reconstruction
INFERRED / TODO (confirm against the PDF once available):
  - [TODO] exact trap-weight scaling constant used in the paper
  - [TODO] the precise "negative-half" weight initialisation variant
  - [TODO] multi-local-step FedAvg variant (this file models single-step FedSGD)
  - [TODO] image-domain preprocessing + the reported CIFAR/ImageNet numbers
=================================================================
"""
import numpy as np

RNG = np.random.default_rng(1)


# ----------------------------------------------------------------------------
def build_trap_model(in_dim, n_neurons, scale=2.0):
    """Craft first-layer trap weights. Inputs assumed in [0,1] (e.g. pixels).

    The bias is set `scale` pre-activation std-devs below the mean so that any
    given neuron is tripped by at most ~one example, making its aggregated
    gradient equal to that single example. See README for the intuition.

    [TODO] Replace `scale` and the weight init with the exact recipe/constant
    from the paper once the PDF is in ../paper/.
    """
    W = RNG.normal(size=(n_neurons, in_dim))
    mean = 0.5 * W.sum(axis=1)
    std = np.sqrt((W ** 2).sum(axis=1) / 12.0)
    b = -(mean + scale * std)
    return W, b


def client_gradient(X, W, b):
    """Gradient a client returns for loss L = sum_i ReLU(W x + b)_i over its X.

    dL/dW[i] = sum_{x active at i} x ,  dL/db[i] = #active. Returns the SUM
    over the client's local batch (what FedSGD sends up)."""
    pre = X @ W.T + b
    active = (pre > 0).astype(float)          # (n_local, n_neurons)
    dW = active.T @ X                          # (n_neurons, in_dim)
    db = active.sum(axis=0)                    # (n_neurons,)
    return dW, db


def secure_aggregate(grads):
    """Server sees ONLY the element-wise sum across clients (secure agg)."""
    dW = sum(g[0] for g in grads)
    db = sum(g[1] for g in grads)
    return dW, db


def analytic_reconstruct(dW, db, atol=1e-6):
    """Recover inputs from neurons that a single example activated."""
    single = np.where(np.isclose(db, 1.0, atol=atol))[0]
    return dW[single] / db[single, None]       # (#recovered, in_dim)


# ----------------------------------------------------------------------------
def evaluate(recovered, truth, thresh=1e-3):
    """Greedy nearest-neighbour match of recovered inputs to ground truth."""
    hits, used = 0, set()
    per_err = []
    for r in recovered:
        d = np.linalg.norm(truth - r, axis=1) / (np.linalg.norm(truth, axis=1) + 1e-12)
        order = np.argsort(d)
        for j in order:
            if j not in used:
                used.add(j)
                per_err.append(d[j])
                if d[j] < thresh:
                    hits += 1
                break
    return hits, (np.mean(per_err) if per_err else float("nan"))


def main():
    in_dim, n_neurons = 100, 6000
    n_clients, per_client = 8, 8               # 64 private examples total

    W, b = build_trap_model(in_dim, n_neurons, scale=2.0)

    truth = RNG.random((n_clients * per_client, in_dim))   # all private inputs
    clients = np.split(truth, n_clients)
    grads = [client_gradient(Xc, W, b) for Xc in clients]

    dW, db = secure_aggregate(grads)           # server only ever sees this sum
    recovered = analytic_reconstruct(dW, db)
    hits, mean_err = evaluate(recovered, truth)

    N = len(truth)
    print(f"private examples across {n_clients} clients : {N}")
    print(f"single-activation neurons found          : {len(recovered)}")
    print(f"exactly reconstructed (rel.err<1e-3)     : {hits}/{N} "
          f"({100*hits/N:.0f}%)")
    print(f"mean rel. error of matched recoveries    : {mean_err:.2e}")
    print("\nRecovered from the AGGREGATED gradient only -> secure aggregation "
          "provides no protection here.")


if __name__ == "__main__":
    main()
