"""
Task 2 - middle_ground level
============================
Reproduces the KEY MECHANISM of the paper on a realistic aggregated batch:
"trap weights" that make individual training examples leak out of a *summed*
gradient, defeating the folk belief that gradient aggregation gives privacy.

Setup (single crafted layer):   h = ReLU(W x + b),   L = sum_i h_i
Then, summed over the batch B:
    dL/dW[i]  = sum_{x in B, active at i}  x
    dL/db[i]  = #{x in B active at i}
If a neuron i is activated by EXACTLY ONE example x_j in the batch,
    x_j = dL/dW[i] / dL/db[i]                      <-- exact recovery
The trap-weight construction tunes W, b so that a large fraction of neurons
sit in this "exactly one activation" regime -> a large fraction of the
private batch is reconstructed analytically, with no optimisation.

Inputs are non-negative (like normalised pixels) which is what the
construction assumes.

Run:  python trap_reconstruct.py
Deps: numpy

NOTE ON FIDELITY: the single-activation identity and the reconstruction are
exact and verified. The specific weight-sign split / scaling heuristic below
is the *general* recipe; the exact constants used in the paper live in
../carbon_copy with TODO markers. Tune SCALE to trade coverage vs collisions.
"""
import numpy as np

RNG = np.random.default_rng(0)


def make_batch(batch_size, in_dim):
    # Non-negative inputs in [0, 1], the regime the trap construction assumes.
    return RNG.random((batch_size, in_dim))


def trap_weights(n_neurons, in_dim, scale):
    """General trap-weight recipe.

    Each neuron gets a random weight vector, then a negative bias large enough
    that the pre-activation is negative for *most* inputs. Only inputs unusually
    well-aligned with the weight vector cross zero and activate the neuron.
    Larger `scale` -> rarer activations -> more single-activation neurons but
    lower total coverage.
    """
    W = RNG.normal(size=(n_neurons, in_dim))
    # For x ~ U[0,1]^d :  mean(W.x) = 0.5*sum(W),  var(W.x) = sum(W^2)/12.
    # Set the bias `scale` std-devs below the mean so activations are rare and
    # a single example tends to trip a given neuron on its own.
    mean = 0.5 * W.sum(axis=1)
    std = np.sqrt((W ** 2).sum(axis=1) / 12.0)
    b = -(mean + scale * std)                 # push activations rare
    return W, b


def reconstruct(batch, W, b, tol=1e-9):
    pre = batch @ W.T + b                      # (B, n_neurons)
    active = pre > 0                           # (B, n_neurons)

    dW = active.T.astype(float) @ batch        # sum of active inputs per neuron
    db = active.sum(axis=0).astype(float)      # activation count per neuron

    recovered, matched_idx = [], []
    single = np.where(np.isclose(db, 1.0))[0]  # neurons hit by exactly one example
    for i in single:
        x_hat = dW[i] / db[i]
        j = int(np.argmax(active[:, i]))       # the one example that fired it
        recovered.append(x_hat)
        matched_idx.append(j)
    return np.array(recovered), matched_idx


def main():
    B, in_dim, n_neurons, scale = 64, 100, 4000, 2.0
    batch = make_batch(B, in_dim)
    W, b = trap_weights(n_neurons, in_dim, scale)
    recovered, matched = reconstruct(batch, W, b)

    unique = sorted(set(matched))
    if len(recovered):
        errs = [np.linalg.norm(recovered[k] - batch[matched[k]]) /
                np.linalg.norm(batch[matched[k]]) for k in range(len(recovered))]
        worst = max(errs)
    else:
        worst = float("nan")

    print(f"batch size                 : {B}")
    print(f"trap neurons               : {n_neurons}  (scale={scale})")
    print(f"single-activation neurons  : {len(matched)}")
    print(f"distinct examples recovered: {len(unique)} / {B} "
          f"({100*len(unique)/B:.0f}% of the private batch)")
    print(f"worst relative L2 error    : {worst:.2e}  (exact up to float noise)")
    print("\nIndividual training examples pulled out of a SUMMED gradient. "
          "Aggregation != privacy.")


if __name__ == "__main__":
    main()
