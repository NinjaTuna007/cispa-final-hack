"""
Task 1 - carbon_copy level   (aim: faithful reproduction of MGI)
================================================================
################################################################
#  🔴  THIS IS A GUESS, NOT A REPRODUCTION.                     #
#  The paper could not be read (host blocked, post-cutoff).     #
#  The structure below is inferred from the TITLE + AUTHORS.    #
#  Do NOT trust it. Drop the PDF in ../paper/ (or paste its     #
#  text into the chat) and rewrite this file against reality.   #
#  See ../paper/summary.md for the full UNVERIFIED reasoning.   #
################################################################

Working hypothesis (see summary): MGI decides whether a sample is a real
training MEMBER vs a model-GENERATED sample, in an image generative-model
setting. The skeleton below sketches how such a pipeline *might* be organised so
the team has hooks to fill in — every paper-specific step raises
NotImplementedError on purpose.

Deps: numpy (real deps depend on the actual method: likely torch + a diffusion
or GAN backbone).
"""
import numpy as np


# ---------------------------------------------------------------- data hooks
def load_generative_model():
    """[TODO] Load the generative model under study (diffusion/GAN)."""
    raise NotImplementedError("Fill in from the paper: which model + weights.")


def sample_members(n):
    """[TODO] Real training examples the model was trained on."""
    raise NotImplementedError("Fill in from the paper: dataset + member split.")


def sample_generated(model, n):
    """[TODO] Fresh generations from the model."""
    raise NotImplementedError("Fill in from the paper: sampling procedure.")


# ------------------------------------------------------- the MGI signal (core)
def mgi_score(x, model):
    """Return a scalar: high => looks like a memorised MEMBER, low => GENERATED.

    [TODO] THE ACTUAL CONTRIBUTION. Candidate signals to test against the paper:
      - reconstruction / denoising error under the model
      - per-example likelihood or its calibration vs generations
      - nearest-generation distance in feature space
      - a learned discriminator member-vs-generated
    """
    raise NotImplementedError("This is the paper's novelty — read it, then implement.")


# ------------------------------------------------------------------- harness
def evaluate():
    model = load_generative_model()
    members = sample_members(500)
    generated = sample_generated(model, 500)

    s_mem = np.array([mgi_score(x, model) for x in members])
    s_gen = np.array([mgi_score(x, model) for x in generated])

    scores = np.concatenate([s_mem, s_gen])
    labels = np.concatenate([np.ones(len(members)), np.zeros(len(generated))])
    # [TODO] report AUC and TPR @ low FPR, matching the paper's tables.
    return scores, labels


if __name__ == "__main__":
    print(__doc__)
    print("Intentionally not runnable end-to-end: fill the [TODO]/NotImplemented "
          "hooks from the real paper.")
