# TL;DR — Official Task 1: Text Watermark Localization

**Supervisors:** Adam Dziedzic, Franziska Boenisch · **Developed by:** Maitri Shah, Louis Kerner

## What this actually is (read this first)

This is **not** "reproduce TextSeal." It's a standalone **detection/localization
competition**: you're given real tokenized documents that mix human text,
clean model text, and one-or-more watermarked spans (using **TextSeal,
Gumbel-Max, Unigram, or KGW** — mixed within a single document, scheme not
told to you), and for **every single token** you must output a continuous
confidence score in `[0,1]` that it was watermarked. Ground truth is defined
by *when watermarking was switched on during generation*, not by re-running a
detector — so a token can satisfy a detector's rule by pure chance (false
positive) or fail to trigger one despite being genuinely watermarked (false
negative). The job is explicitly to **combine/improve detection signals**,
not just report raw per-scheme detector scores.

You *are* given the real tokenizer, the real watermark keys, and the real
detector parameters (via a YAML config, plus the official repos + exact
commits for each scheme) — so you can compute each scheme's real statistic.
What you're missing is which scheme (if any) is active at which span.

## Evaluation

**Metric:** TPR @ 0.1% FPR, computed after pooling *all* tokens from every
document in a leaderboard subset together.
- Score convention: `≥ 0.5` → treated as watermarked, `< 0.5` → clean (this
  threshold is just the stated convention; the actual metric is threshold-free
  TPR@FPR over the continuous scores).
- Higher is better.

## Input format

**Train/validation record** (labels included):
```json
{
  "document_id": "train_1",
  "text": "Paul's statement",
  "token_ids": [25300, 594, 5114],
  "token_pieces": ["Paul", "'s", " statement"],
  "labels": [0, 0, 1]
}
```
**Test record** (no labels):
```json
{
  "document_id": "1",
  "text": "The complete document text...",
  "token_ids": [25300, 594, 5114],
  "token_pieces": ["Paul", "'s", "Ġstatement"]
}
```
- `token_ids` is **authoritative** — don't retokenize `text` to figure out
  the expected prediction length; decode/retokenize round-trips aren't
  guaranteed exact.
- Tokenizer: `Qwen/Qwen2.5-7B-Instruct`. `Ġ` = token has a leading space,
  `Ċ` = newline; a single word can split into multiple pieces. All tokens
  (including chat-template/role markers) need a prediction.

## Submission format

One JSON object per line (`.jsonl`), exactly two keys per line:
```json
{"document_id": "1", "scores": [0.02, 0.04, 0.91, 0.87]}
{"document_id": "2", "scores": [0.12, 0.16, 0.21]}
```
Hard requirements (violate any of these → automatic rejection):
- Every test `document_id` present exactly once, no extras, no duplicates.
- `scores` is a flat 1-D list, every value numeric + finite + in `[0,1]`.
- `len(scores)` must exactly equal `len(token_ids)` for that document.
- No hard labels, no text, no token IDs/pieces, no watermark-family guesses —
  **only** the continuous scores.

Submit via the provided `submission_template.py` (swap in your API key and
results file path). `task_template.py` gives you dataset loading + a
predict/validate/save skeleton to start from.

## Dataset

- 1,500 documents total: **90 train / 90 val (both labeled) / 1,320 test (unlabeled)**.
- Variable-length documents, possibly several distinct generation regions each.
- Hosted at: `https://huggingface.co/datasets/SprintML/watermark_localization`
- Leaderboard split: 30% public / 70% private, assigned deterministically by
  a hash of `document_id` (a document's tokens never straddle both subsets).

## The KGW gotcha (do not skip this)

KGW greenlists in the dataset were generated with `torch.randperm` on a
**CUDA** generator (Philox). If you recompute greenlists on **CPU**, you get
a *different, effectively random* permutation — not a bug you can code around,
a hardware-RNG mismatch. Expect roughly **1/3 of KGW-watermarked tokens** to
look unwatermarked if you naively recompute on CPU. Plan to either run greenlist
recomputation on CUDA, or otherwise account for this systematically.

## How this connects to the rest of this folder

`paper/summary.md` and `paper/textseal_for_dummies.md` cover **TextSeal's own
mechanism** in depth (Gumbel-max PRF, dual-key routing, entropy-weighted
detection, the geometric-cover localization search) — that's one of *four*
watermark families in this competition's dataset, and the most relevant to
directly reuse. `brain_dead/greenlist_watermark.py`, `middle_ground/localized_watermark.py`,
and `carbon_copy/distillation_radioactivity.py` in this folder implement that
mechanism's real math (Gumbel-max embed/detect, dyadic-window localization,
dual-key/entropy-weighted scoring) from scratch — genuinely useful building
blocks for a TextSeal-detection signal here.

**What's still missing for an actual submission:** detectors for the other
three families (**Gumbel-Max** — the undiluted base scheme our `brain_dead`
tier already implements almost directly; **Unigram**; and **KGW**, mind the
CUDA gotcha above), plus a way to **fuse** all four per-token signals into one
calibrated confidence score per token — the brief is explicit that raw
detector outputs alone aren't good enough, which points toward either a
principled statistical combination (extending the multi-strategy/Bonferroni
ensemble idea from TextSeal's own localization search to a *multi-scheme*
ensemble) or a small supervised model trained on the 180 labeled documents.

## Leaderboard

`http://35.192.205.84/leaderboard_page` — best score per team only kept.

## References

1. Kirchenbauer et al., "A Watermark for Large Language Models" (KGW), ICML 2023
2. Sander et al., "TextSeal" — this folder's `paper/textseal.pdf`
3. Aaronson & Kirchner, "Watermarking GPT Outputs" (Gumbel-Max), 2023
4. Zhao et al., "Provable Robust Watermarking for AI-Generated Text" (Unigram), ICLR 2024

## Validated against the real dataset

Verified this TL;DR against the actually-downloaded `dataset/watermark_config.yaml`
and `dataset/task_template.py`. Keys/ngrams match the brief exactly. New concrete
details the docs above omitted:

- **`watermark_config.yaml` extra fields** not captured prosaically above:
  `schema_version: 1`; tokenizer `revision: a09a35458c702b33eeacc393d103063234e8bc28`;
  `authoritative_sequence: token_ids`; per-scheme `method: uniform` + `scoring_method: v1`
  (textseal & gumbelmax); pinned repo commits (textseal `788fe8b…`, kgw `82922516…`,
  unigram `b96cdb4d…`); and an explicit `disclosure.public/hidden` block (hidden =
  per-token family, test labels, span boundaries, private state arrays).
- **Real `validate_predictions()` format nuances:** each row must have **exactly**
  the two keys `{document_id, scores}` (extra keys are rejected); booleans-as-numeric
  are rejected; values must be finite floats in `[0,1]`; per-doc `len(scores)` must
  exactly equal `len(token_ids)`; no dupes/missing/extras. Default seed is `22`.
  There is **no** `submit()`/upload code in `task_template.py` (local write only);
  the live submit path and any TASK_ID/API string live in `submission_template.py`.

**Real baseline built and validated (PASS):** `submission/build_submission.py`
produces `submission/submission.jsonl` (1,320 docs / 1,394,156 scores, all finite in
`[0,1]`), which passes the template's own imported `validate_predictions()`. The
scores are genuine `HistGradientBoostingClassifier` outputs, **not** the seed=22
random placeholder. Honest caveat: the signal is weak (held-out val AUC ~0.528,
val TPR@0.1%FPR ~0.0053) because the official TextSeal/KGW PRF repos were
policy-denied — the transferable signal is mostly a weak positional prior, so
expect a near-baseline leaderboard score. Better than the random 0.001 baseline,
but not strong. No submit/network call was made.
