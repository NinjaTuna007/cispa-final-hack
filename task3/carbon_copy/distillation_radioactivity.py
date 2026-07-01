"""
Task 3 - carbon_copy level   (aim: faithful reproduction of TextSeal)
=====================================================================
################################################################
#  🔴  GUESS, NOT A REPRODUCTION.                               #
#  TextSeal post-dates the knowledge cutoff and could not be    #
#  fetched. The distillation-detection design below is inferred #
#  from the authors' "radioactivity" line of work. Rewrite      #
#  against the real PDF in ../paper/. See summary.md (UNVERIFIED)#
################################################################

Goal (hypothesis): show the watermark SURVIVES DISTILLATION — if a student model
is trained on a teacher's watermarked outputs, a detectable trace remains in the
student's own generations ("radioactivity"). This lets an owner detect
unauthorized distillation.

The statistical *test* is sketched and runnable on simulated data; the parts
that need a real teacher/student (model training) raise NotImplementedError.

Run:  python distillation_radioactivity.py
Deps: numpy
"""
import numpy as np

RNG = np.random.default_rng(0)
V, GAMMA = 5000, 0.5


def green_set(prev):
    r = np.random.default_rng(prev)
    return set(r.choice(V, size=int(GAMMA * V), replace=False).tolist())


# ------------------------------------------------------- model hooks (TODO)
def train_teacher():
    """[TODO] the watermarking teacher (keyed green-list generation)."""
    raise NotImplementedError("Provide the teacher model from the paper.")


def distill_student(teacher, watermarked_corpus):
    """[TODO] train a student on the teacher's watermarked text."""
    raise NotImplementedError("Provide the distillation setup from the paper.")


# --------------------------------------------- radioactivity test (sketch)
def radioactivity_z(student_tokens):
    """Residual-watermark z-score in the STUDENT's own generations.

    Same green-list statistic as detection, but applied to text the student
    produced on its own. Significant z => student was trained on watermarked
    text. [TODO] confirm the exact estimator/threshold + open-vs-closed model
    access assumptions from the paper.
    """
    green = sum(1 for i in range(1, len(student_tokens))
                if student_tokens[i] in green_set(student_tokens[i - 1]))
    T = len(student_tokens) - 1
    return (green - GAMMA * T) / np.sqrt(GAMMA * (1 - GAMMA) * T)


def _simulate_student(leak, T=2000):
    """Toy stand-in: `leak` in [0,1] = how much watermark bias the student
    absorbed during distillation. leak=0 -> clean student, leak>0 -> radioactive."""
    toks = [int(RNG.integers(V))]
    for _ in range(T):
        logits = RNG.normal(size=V)
        logits[sorted(green_set(toks[-1]))] += leak
        p = np.exp(logits - logits.max()); p /= p.sum()
        toks.append(int(RNG.choice(V, p=p)))
    return toks


def main():
    print(__doc__)
    print("=== simulated radioactivity test (real training hooks are TODO) ===")
    for label, leak in [("clean student", 0.0), ("distilled-on-watermark", 0.4)]:
        z = radioactivity_z(_simulate_student(leak))
        print(f"{label:26s}: z={z:6.2f}  "
              f"{'RADIOACTIVE (was distilled)' if z > 4 else 'no trace'}")
    print("\n[TODO] wire train_teacher/distill_student to real models and confirm "
          "the estimator against the TextSeal PDF.")


if __name__ == "__main__":
    main()
