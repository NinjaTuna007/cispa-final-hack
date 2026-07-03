# ankit_submission — task1 (30-watermark-localization) best submission

**Submitted file:** `scores_test_union_v9b8fab_B.jsonl`
**Public score: 0.4893** (submission_id 1746, 2026-07-03 04:35 CEST, team best)

## Recipe (union-B)

Weighted rank-mean over per-token scores of three members:

```
0.54 * rank(v9) + 0.36 * rank(blend8) + 0.10 * rank(fable)
```

where `rank(x)` = global rank-transform of each member's concatenated
token scores, scaled to [0,1]; blended per token, written back per document.

## Component files (copied here)

| file | role | solo public score | origin |
|---|---|---|---|
| `component_v9_0_4711.jsonl` | v9 semi-Markov HMM (joint argmax table + top-64 S_g) | 0.4711 | `task1/solution/strategies/friends/0_4711.jsonl` |
| `component_blend8_scores_test_hsmm_blend8.jsonl` | yolo blend8 (HSMM member blend) | ~0.4678 | `task1/solution/strategies/hmm_posterior/scores_test_hsmm_blend8.jsonl` |
| `component_fable_0_4083.jsonl` | fable v7 (Modal H100 S_g/S_u member) | 0.4083 | `task1/solution/strategies/friends/0_4083.jsonl` |

`submit.py` is the cooldown-guarded leaderboard submitter used
(`python -m common.submit <file> "note"`; API key comes from
`cluster/team_config.sh`, not included here).

Note: the one-off builder script for the blend lived in a session scratchpad
and was not preserved; the recipe above is from RUNLOG.md provenance notes.

Source repo: `/p/project1/training2625/grover4/cispa-final-hack/task1`
(RUNLOG.md has the full submission history.)
