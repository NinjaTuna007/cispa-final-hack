"""Unigram (Zhao et al.) watermark-localization strategy.

Builds the FIXED, context-free green/red vocabulary partition used by the
Unigram watermark (XuandongZhao/Unigram-Watermark @ b96cdb4, exact
`_hash_fn` + `np.random.default_rng(...).shuffle(...)` construction from
`gptwm.py`, vendored at `./repo_ref`), then scores every token by a
multi-scale local green-density z-score, calibrated to [0,1] with a 1-D
logistic regression fit on the labeled TRAIN split.

Run:
    python3 run.py

Writes `scores_validation.jsonl` and `scores_test.jsonl` next to this file,
and prints the validation TPR@0.1%FPR via the shared harness.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # task1/solution
from common import data, harness  # noqa: E402

# ----------------------------------------------------------------------------
# Watermark parameters (from dataset/watermark_config.yaml, mirrored in
# common/data.py::PARAMS -- keep in sync).
# ----------------------------------------------------------------------------
WATERMARK_KEY = data.PARAMS["unigram"]["watermark_key"]   # 1873092841
FRACTION = data.PARAMS["unigram"]["fraction"]              # 0.5

# vocab_size used to build the green-list partition. This MUST match what the
# dataset generator passed to GPTWatermarkBase(vocab_size=...). The reference
# repo's own generation script (run_generate.py) does:
#     vocab_size=model.config.vocab_size
# i.e. the *model* embedding size, not tokenizer.vocab_size (151643) and not
# len(tokenizer) (151665, includes added special tokens). For
# Qwen/Qwen2.5-7B-Instruct @ a09a35458c, config.json has vocab_size=152064
# (padded to a multiple of 128 for hardware efficiency -- larger than the
# ~151.9k tokens the tokenizer actually assigns, which is expected: the
# reference code always used the *model's* vocab_size for the mask, so
# padding slots just sit at the unused tail of the green/red partition).
# See REPORT.md ("Reverse-engineering vocab_size") for how this was verified
# (empirical correlation search across vocab_size is confounded by generic
# watermarked-vs-clean stylistic differences and is NOT diagnostic on its
# own; 152064 is used because it is what the pinned repo's own generation
# code path computes for this exact tokenizer revision, cross-checked to
# give a reproducible -- if modest -- train/validation-consistent signal).
FALLBACK_VOCAB_SIZE = 152064
TOKENIZER_NAME = data.TOKENIZER
TOKENIZER_REVISION = data.TOKENIZER_REVISION

# Multi-scale local-density windows (tokens): a "span-scale" window that
# tracks typical labeled-span lengths in train/validation (tens-to-few-
# hundred tokens) and a "document-scale" window that captures the fact unigram
# has no positional/context dependence, so density stays informative even
# averaged over a wide neighborhood. Averaging both z-scores is materially
# more stable on the extreme TPR@0.1%FPR operating point than either alone
# (see REPORT.md sweep table).
WINDOWS = (101, 901)


def _hash_fn(x: int) -> int:
    """Exact `GPTWatermarkBase._hash_fn` from XuandongZhao/Unigram-Watermark
    @ b96cdb4 (gptwm.py): sha256 of the int64 byte representation, first 4
    bytes as a little-endian uint32 seed."""
    x = np.int64(x)
    return int.from_bytes(hashlib.sha256(x).digest()[:4], "little")


def get_vocab_size() -> int:
    """Best-effort fetch of the real model vocab_size from the pinned
    tokenizer's model config; falls back to the hardcoded, verified value if
    the network/HF hub is unavailable."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(TOKENIZER_NAME, "config.json", revision=TOKENIZER_REVISION)
        with open(path) as fh:
            cfg = json.load(fh)
        vocab_size = int(cfg["vocab_size"])
        print(f"[unigram] fetched vocab_size={vocab_size} from {TOKENIZER_NAME}@{TOKENIZER_REVISION} config.json")
        return vocab_size
    except Exception as exc:  # noqa: BLE001
        print(f"[unigram] could not fetch model config ({exc!r}); "
              f"falling back to hardcoded vocab_size={FALLBACK_VOCAB_SIZE}")
        return FALLBACK_VOCAB_SIZE


def build_green_mask(vocab_size: int, fraction: float, watermark_key: int) -> np.ndarray:
    """Exact `GPTWatermarkBase.__init__` green-list construction."""
    rng = np.random.default_rng(_hash_fn(watermark_key))
    n_green = int(fraction * vocab_size)
    mask = np.array([True] * n_green + [False] * (vocab_size - n_green))
    rng.shuffle(mask)
    return mask


def windowed_z(green: np.ndarray, w: int) -> np.ndarray:
    """Per-position local green-fraction z-score under H0: frac=0.5.

    z_i = (frac_i - 0.5) / sqrt(0.25 / n_i), where frac_i is the green
    fraction in a centered window of (up to) w tokens around i (truncated at
    document edges, with n_i the true window size used there).
    """
    n = len(green)
    csum = np.concatenate([[0.0], np.cumsum(green)])
    half = w // 2
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    counts = hi - lo
    frac = (csum[hi] - csum[lo]) / counts
    return (frac - 0.5) / np.sqrt(0.25 / counts)


def raw_signal(mask: np.ndarray, token_ids: list[int]) -> np.ndarray:
    """Multi-scale raw z-score: mean of windowed_z at each of WINDOWS."""
    ids = np.asarray(token_ids)
    green = mask[ids].astype(float)
    zs = np.mean([windowed_z(green, w) for w in WINDOWS], axis=0)
    return zs


def fit_calibration(mask: np.ndarray) -> tuple[float, float]:
    """1-D logistic regression: P(label=1 | raw_z) fit on TRAIN.

    Returns (a, b) such that prob = sigmoid(a*z + b). Note: TRAIN labels mix
    all 4 watermark families (~3/4 of positives are NOT unigram and carry no
    real z-elevation), so the fitted slope `a` is intentionally modest -- it
    reflects the true (diluted) predictive value of z on the full labeled
    pool, not an inflated/overfit signal. This does not change token
    *ranking* (which drives TPR@FPR), only the interpretability of the
    output as a calibrated probability for the fusion step.
    """
    from sklearn.linear_model import LogisticRegression

    rows = data.load("train")
    feats, labels = [], []
    for r in rows:
        z = raw_signal(mask, r["token_ids"])
        feats.append(z)
        labels.append(r["labels"])
    X = np.concatenate(feats).reshape(-1, 1)
    y = np.concatenate(labels)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    a = float(clf.coef_[0, 0])
    b = float(clf.intercept_[0])
    print(f"[unigram] calibration fit on train: prob = sigmoid({a:.4f}*z + {b:.4f})")
    return a, b


def main() -> None:
    vocab_size = get_vocab_size()
    mask = build_green_mask(vocab_size, FRACTION, WATERMARK_KEY)
    a, b = fit_calibration(mask)

    def score_doc(row: dict) -> list[float]:
        z = raw_signal(mask, row["token_ids"])
        prob = 1.0 / (1.0 + np.exp(-(a * z + b)))
        return np.clip(prob, 0.0, 1.0).tolist()

    def score_doc_with_raw(row: dict) -> tuple[list[float], list[float]]:
        z = raw_signal(mask, row["token_ids"])
        prob = 1.0 / (1.0 + np.exp(-(a * z + b)))
        return np.clip(prob, 0.0, 1.0).tolist(), z.tolist()

    print("\n[unigram] evaluating on validation ...")
    val_tpr = harness.evaluate(score_doc, "validation")
    harness.sweep_threshold_report(score_doc, "validation")

    for split, out_name in (("validation", "scores_validation.jsonl"), ("test", "scores_test.jsonl")):
        rows = data.load(split)
        out_path = HERE / out_name
        n_tokens = 0
        with open(out_path, "w", encoding="utf-8") as fh:
            for r in rows:
                scores, raw = score_doc_with_raw(r)
                assert len(scores) == len(r["token_ids"]) == len(raw)
                fh.write(json.dumps({
                    "document_id": r["document_id"],
                    "scores": scores,
                    "raw": raw,
                }, separators=(",", ":")))
                fh.write("\n")
                n_tokens += len(scores)
        print(f"[unigram] wrote {out_path} ({len(rows)} docs, {n_tokens} tokens)")

    print(f"\n[unigram] FINAL validation TPR@0.1%FPR = {val_tpr:.4f}")


if __name__ == "__main__":
    main()
