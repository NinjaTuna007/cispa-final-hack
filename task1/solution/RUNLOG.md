# Task 1 — Watermark Localization · run log

Live tracker for the ultracode effort. Newest notes appended at the bottom.

## Ground truth (verified from brief + `dataset/`)
- **Metric:** TPR @ 0.1% FPR, pooled over all tokens in a leaderboard subset. Higher = better.
- **Data:** 90 train / 90 val (labeled) / 1320 test (unlabeled). Fields: `document_id, text, token_ids, token_pieces, labels`. `token_ids` authoritative for length.
- **Tokenizer:** `Qwen/Qwen2.5-7B-Instruct` @ rev `a09a35458c…`.
- **Families present (mixed within a doc, family not disclosed per token):** TextSeal, Gumbel-Max, KGW, Unigram.
- **Keys/params (`dataset/watermark_config.yaml`):**
  - textseal: key_a=947821031, key_b=1562881159, ngram=3, alpha=0.5, method=uniform, scoring=v1
  - gumbelmax: secret_key=2004683203, ngram=2, method=uniform, scoring=v1
  - kgw: gamma=0.25, delta=1.5, seeding=`ff-anchored_minhash_prf-4-True-1306382177`, select_green=true, ignore_repeated_ngrams=true
  - unigram: fraction=0.5, strength=1.0, key=1873092841
- **Repos (pinned):** textseal `facebookresearch/textseal@788fe8b` (TextSeal + Gumbel-Max), kgw `jwkirchenbauer/lm-watermarking@8292251` (`extended_watermark_processor.WatermarkDetector`), unigram `XuandongZhao/Unigram-Watermark@b96cdb4`. All reachable.
- **KGW gotcha:** greenlists built with `torch.randperm` on a **CUDA** Philox generator. Recompute on **CUDA** (we have a GPU) or ~1/3 of KGW tokens look clean.

## Environment (this box)
- NVIDIA RTX 4000 Ada, 12GB · torch 2.5.1+cu124 (**cuda available**) · transformers 4.46.1 · numpy/scipy/pandas present.
- Detectors are statistical over `token_ids` + keys; the 7B LM is generally NOT needed (mind 12GB if loading any model).

## Submission
- `POST http://35.192.205.84:80/submit/30-watermark-localization`, header `X-API-Key`, multipart `file`=jsonl. Returns JSON (submission_id + score).
- Key in `cluster/team_config.sh` (`CISPA_API_KEY`) — read via `common/submit.py`, never hardcode.
- Format: one `{"document_id","scores"}` per line, flat floats in [0,1], `len(scores)==len(token_ids)`, every test id exactly once. Malformed → auto-reject.
- **Deadline: 2026-07-03 10:00 (+02:00).** ~5-min cooldown. Public 30% / private 70%.
- **Discipline:** rank strategies on local `validation` first; submit only clear improvements; `common/submit.py` self-throttles to 300s.

## Harness (`common/`)
- `data.load(split)`, `data.PARAMS`, `data.load_config()`
- `metric.tpr_at_fpr(scores, labels, 0.001)` — pure-numpy, matches roc_curve point
- `harness.evaluate(score_doc, "validation")`, `harness.build_submission(score_doc, out)`, `harness.sweep_threshold_report(...)`
- `common/submit.py` — cooldown-guarded submit + appends here.
- Strategy contract: `score_doc(row) -> list[float]` len==len(token_ids). Import via `sys.path.insert(0, ".../task1/solution"); from common import ...`.

## Results (validation TPR@0.1%FPR)
| strategy | val TPR@0.1%FPR | submitted? | public score | notes |
|---|---|---|---|---|
| random baseline | 0.0014 | — | — | sanity floor |
| oracle (score=label) | 1.0000 | — | — | metric ceiling check |
| kgw | 0.0364 | in fusion | — | CUDA greenlists OK; single family vs all-family labels |
| unigram | 0.0125 | in fusion | — | weak — greenlist RNG mismatch; likely a drag on max |
| textseal_gumbel (alone) | 0.2336 | YES (id 11) | 0.1474 | == max-fusion on public too → weak families add nothing; val→public = real generalization gap |
| fusion_meta (histGB+entropy) | 0.2407 (CV) | no | — | best meta-fusion; used OLD detector → below entropy detector alone |
| **textseal_gumbel_entropy (√H, H=22, 0.5B)** | **0.2722** | **YES (id 49)** | **0.1694** | **BEST ON BOARD** — entropy-weighted (Qwen2.5-0.5B proxy) |
| textseal_gumbel_entropy_7b (√H, H=24) | 0.2856 | YES (id 70) | 0.1595 | 7B (cluster A100) entropy — HIGHER val, LOWER public → val-overfit; best stays 0.1694 |
| fuse:mean (all 3) | 0.1142 | no | — | mean dilutes the strong signal |
| **fuse:max (all 3)** | **0.2336** | **YES (id 8)** | **0.1474** | val==textseal_gumbel; public < val → max likely adds test FPs from weak families |

## Log

- **Harness built + verified**: oracle(score=label)→val TPR@0.1%FPR=1.0000, random→0.0014, all-0.5→0.0000. Validation = 90 docs / 95704 tokens / 46.3% watermarked.
- **Ultracode fan-out launched** (3 parallel background agents, each writes only `strategies/<name>/`, emits `scores_{validation,test}.jsonl` with `scores`[0,1]+`raw` float, and a `REPORT.md` with val TPR@0.1%FPR):
  - `strategies/textseal_gumbel/` (opus) — TextSeal+Gumbel-Max via facebookresearch/textseal@788fe8b + keys.
  - `strategies/kgw/` (opus) — KGW via lm-watermarking@8292251, CUDA-Philox greenlists, exact seeding scheme.
  - `strategies/unigram/` (sonnet-5) — Unigram via XuandongZhao/Unigram-Watermark@b96cdb4, fixed greenlist.
- Next: collect the 3 signals → fusion/calibration (+ optional supervised meta-model on 180 labeled docs) → rank on validation → submit best (cooldown-guarded).
- **KGW done**: val 0.0364, CUDA greenlists verified, 1.39M test tokens in 56s (vocab=151936, γ=0.25, multi-window). **Unigram done but weak**: val 0.0125 (greenlist RNG not matching official repo). Fusion verified end-to-end (mean=0.0403). Single-family scores vs all-family labels are low by construction — the lift comes from fusion + the still-running textseal_gumbel (2 of the 4 families). **Gap noted:** strategies emitted validation+test but not train scores, so the supervised meta-model will fit on validation via CV (not train). **No submission yet** — holding for textseal_gumbel; wasting a 5-min cooldown on a 0.04 result is not worth it.
- **textseal_gumbel landed** (val TPR@0.1%FPR = **0.2336**) — the dominant signal. With all 3: fuse:max=0.2336 (==textseal_gumbel; weak families don't lift it at the operating point), fuse:mean=0.1142 (dilution).
- **SUBMITTED (id 8, HTTP 200): public score = 0.1474** with fuse:max(all 3), on user request ("something is better than nothing" — but textseal_gumbel had landed, so this is ~0.23-class not 0.04). **val 0.2336 vs public 0.1474 gap.** Hypothesis: max inflates scores (val mean pred 0.607) so kgw/unigram add false positives on the public subset that weren't in the 90-doc validation. Cooldown now active (~5 min).
- **Next (improve, then resubmit after cooldown):** (a) try **textseal_gumbel ALONE** (drop the weak families that may be adding test FPs); (b) **drop unigram / down-weight** via a calibrated weighted fusion or a meta-model fit on validation with CV. Note: unigram resume FAILED (subagent state gone) — dropping it is likely better than fixing it anyway.
- **SUBMITTED (id 11): textseal_gumbel ALONE = 0.1474 — TIED with id 8 (max-fusion).** Hypothesis (max adds FPs) **rejected**: max == textseal_gumbel on public too, so KGW/Unigram contribute nothing at 0.1% FPR. The 0.2336→0.1474 drop is a **real generalization gap** on the dominant detector. Best on board stays **0.1474**.
- **Levers left:** (a) improve textseal_gumbel robustness/localization (dominant — real ML work, uncertain gain); (b) CV-fit meta-model to extract any KGW contribution (likely marginal); (c) **STRATEGIC: task2 & task3 have NO submission → we are "not ranked overall" until they do.** Overall rank = mean of normalized scores across all 3 tasks; a baseline on each is worth more than squeezing task1.
- **ENTROPY LEVER WORKED.** Added entropy-weighting (the piece the base detector skipped). Per-token entropy from a **Qwen2.5-0.5B** proxy (shares the 7B generator's exact vocab; token_ids fed directly). Winner **`w=√H` (concave, H=22)** — val **0.2722** (+16.5% vs 0.2336), robust (both val+train lift; `none` reproduces 0.2336). **SUBMITTED id 49 → public 0.1694 = NEW BEST** (was 0.1474, +15%).
- **Fusion is a dead end here:** meta-fusion capped at 0.2407 CV (histGB+entropy, on the OLD detector); `max(entropy,kgw)`=0.1953 and `+unigram`=0.0134 — weak families only add FPs at 0.1% FPR. **Entropy detector ALONE is best.**
- val→public ratio ~0.62 (consistent gap, both submissions). **Next highest lever: truer entropy from the actual 7B generator** (Qwen2.5-7B-Instruct) → sharper √H weighting. 7B is impractical to download locally (slow link); the clean play is the **cluster** (fast download + dc-gpu; task1 venv already has transformers/tokenizers).
- **7B ENTROPY = NEGATIVE TRANSFER (key finding).** Cluster pipeline worked flawlessly (7B dl 36s; A100 forward: val/train ~10s, test 124s; job 15399832). 7B √H re-tuned to H=24 → val **0.2856** (highest val yet). But **SUBMITTED id 70 → public 0.1595 < 0.1694** — the better-val model generalized *worse*. Root cause: **90-doc val set is too small** — TPR@0.1%FPR rides on ~40 clean tokens, so sub-0.02 val gains are noise and don't transfer. **Best on board stays 0.1694 (id 49, 0.5B, H=22).** We're at the val-noise ceiling for this detector; more val-tuned tweaks are gambling on noise. Submission infra note: 27MB uploads started timing out near deadline → round scores to 6dp (12MB) + bumped client timeout to (120,300).
- **Task1 status: 0.1694 (best). Diminishing returns here.** Bigger EV likely elsewhere: **task2 & task3 still have NO submission → not ranked overall.**

- **2026-07-02T13:16:16+02:00** submit `submission.jsonl` — fuse:max(textseal_gumbel+kgw+unigram) — val TPR@0.1%FPR=0.2336
  - HTTP 200 · response: `{'submission_id': 8, 'status': 'success', 'score': 0.1474, 'message': 'Submission accepted. Public-split score shown; the held out subset determines the final ranking.', '_status_code': 200}`

- **2026-07-02T13:22:39+02:00** submit `submission_textseal_gumbel.jsonl` — textseal_gumbel ALONE (drop weak families) — val 0.2336; testing max-fusion FP hypothesis vs id8=0.1474
  - HTTP 200 · response: `{'submission_id': 11, 'status': 'success', 'score': 0.1474, 'previous_best': 0.1474, 'delta': 0.0, 'improved': False, 'message': 'Submission accepted. Your previous best on this task still leads. Public-split score; final ranking uses the held out subset.', '_status_code': 200}`

- **2026-07-02T14:27:25+02:00** submit `submission_entropy.jsonl` — entropy-weighted TextSeal+Gumbel w=sqrt(H) H=22 (Qwen2.5-0.5B proxy) — val 0.2722 vs prior 0.2336
  - HTTP 200 · response: `{'submission_id': 49, 'status': 'success', 'score': 0.1694, 'previous_best': 0.1474, 'delta': 0.022, 'improved': True, 'message': 'New best on this task. Score shown is on the public split; the final ranking uses the held out subset, revealed after submissions close.', '_status_code': 200}`

- **2026-07-02T14:49:47+02:00** submit `submission_entropy7b.jsonl` — 7B-entropy sqrt(H) H=24 (Qwen2.5-7B, cluster A100) — val 0.2856; 6dp-rounded 12MB
  - HTTP 200 · response: `{'submission_id': 70, 'status': 'success', 'score': 0.1595, 'previous_best': 0.1694, 'delta': -0.0099, 'improved': False, 'message': 'Submission accepted. Your previous best on this task still leads. Public-split score; final ranking uses the held out subset.', '_status_code': 200}`
