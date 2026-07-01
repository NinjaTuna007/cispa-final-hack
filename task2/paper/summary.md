# Task 2 — When the Curious Abandon Honesty: Federated Learning Is Not Private

> **Authors** Franziska Boenisch, Adam Dziedzic, Roei Schuster, Ali Shahin
> Shamsabadi, Ilia Shumailov, Nicolas Papernot · **Venue** IEEE EuroS&P 2023 ·
> **arXiv** [2112.02918](https://arxiv.org/abs/2112.02918)
>
> **Confidence: HIGH.** This paper predates the assistant's knowledge cutoff and
> the summary is written from familiarity with its contents. Still verify the
> exact constants/tables against the PDF (drop it in this folder) before quoting
> numbers in the final.

---

## One-sentence essence

Federated Learning's privacy story quietly assumes an *honest* server; drop that
assumption and a server that is allowed to **choose the model weights it sends
out** can craft "trap weights" that make individual clients' training examples
fall out of the returned gradients **analytically and exactly** — even under
secure aggregation and large batches.

## The gap they attack

Prior gradient-leakage work (DLG, iDLG, Geiping et al.) treats the server as
**honest-but-curious**: it must use the *real* training weights and then *solve
an optimisation* to invert gradients back into inputs. That optimisation
degrades badly as the batch size grows, so large batches + aggregation were
believed to be "private enough."

This paper changes the threat model to an **actively malicious server** that
tampers with the *parameters* (not the protocol). That single relaxation breaks
the batch-size defence.

## The mechanism

### 1. Gradients leak single inputs exactly

For a linear layer $y = Wx + b$ with per-example loss $L$,

$$\frac{\partial L}{\partial W_i} = \frac{\partial L}{\partial y_i}\, x^\top,
\qquad \frac{\partial L}{\partial b_i} = \frac{\partial L}{\partial y_i}.$$

Hence for any neuron with non-zero bias gradient,

$$\boxed{\; x = \frac{\partial L / \partial W_i}{\partial L / \partial b_i}\;}$$

No optimisation, no priors — the raw input is a ratio of two gradient entries.

### 2. The problem: aggregation mixes examples

Over a batch $B$, the returned gradient of a ReLU neuron is a **sum**:

$$\frac{\partial L}{\partial W_i} = \sum_{x \in B,\; \text{active}(i)} \frac{\partial L}{\partial y_i}\, x^\top .$$

If many examples activate neuron $i$, the ratio in (1) returns a meaningless
*mixture*, not any single $x$. This is why aggregation was thought to protect
privacy.

### 3. Trap weights force single activations

The server **crafts** the first-layer weights so that, for the expected input
distribution, each neuron's pre-activation is *usually negative* (ReLU $\to 0
\to$ zero gradient) and only a **single, unusually well-aligned example** in the
whole batch pushes it positive. When exactly one example $x_j$ activates neuron
$i$, the sum in (2) collapses to that one term and (1) recovers $x_j$ **exactly**.
With enough trap neurons, a large fraction of the private batch is peeled off
one example at a time.

### 4. Secure aggregation does not help

Because the identity is **linear**, summing gradients across clients (what
secure aggregation reveals) is just another batch. Single-activation neurons
still isolate individual examples, so cryptographic aggregation provides **no
protection** against this attacker.

## Why it matters

- The privacy of vanilla FL rests on trusting the server to be honest; that trust
  is load-bearing and usually unstated.
- Defences framed around *honest-but-curious* servers (incl. secure aggregation)
  are insufficient against a parameter-tampering server.
- Meaningful protection needs guarantees that survive an active adversary — e.g.
  **local / distributed differential privacy**, client-side clipping+noise, or
  verification that the distributed model wasn't maliciously crafted.

## Reproduction map (this task's folders)

| Level | File | What it shows | Status |
|---|---|---|---|
| `brain_dead` | `reconstruct_single.py` | the exact $x = dW/db$ identity, one example | ✅ runs, exact |
| `middle_ground` | `trap_reconstruct.py` | trap weights recover a full batch from a **summed** gradient | ✅ runs, recovers batch |
| `carbon_copy` | `attack.py` | multi-client FedSGD + **secure aggregation**, reconstruction-rate metrics | ✅ runs; exact constants = TODO |

**Open TODOs to reach full fidelity:** exact trap-weight scaling constant, the
precise negative-half weight-init variant, multi-local-step FedAvg (vs the
single-step FedSGD modelled here), and the image-domain experiments/metrics
reported in the paper.
