# Residual + max-fusion report (Experiment A)

LOCAL experiment only, not submitted. Real friend jsonls (`0_4879.jsonl`, `0_4763.jsonl`) are TEST-only with no labels, so all train/val gating below uses a **proxy tri** built from labeled HSMM pkls: `proxy_tri = 2*z(condfam) + z(cond) + z(blend8)`, structurally matching the real `tri791 = 2*z(4879)+z(4763)+z(blend8)` recipe (condfam stands in for 4879, cond stands in for 4763, blend8 is the exact real recipe `{plain,cond,joint,condfam*3,flat_A,flat_B,flat_M2}`).


Baseline fixed blend8 (pkl): train 0.5027  val 0.5110. Gate: val >= 0.5140 (+0.003) to write a test file.


blend8 threshold @ train FPR<=0.1% (used for variant 4): 0.6902


## All variants (proxy train/val)

| variant | train TPR@0.1%FPR | val TPR@0.1%FPR | notes |
|---|---|---|---|
| `0_baseline_blend8` | 0.5027 | 0.5110 | fixed blend8, reference |
| `0_proxy_tri (2:1:1)` | 0.4722 | 0.5041 | 2*condfam + cond + blend8 == structural analog of real tri791 |
| `1_residual_a0.25` | 0.4784 | 0.5042 | alpha=0.25 |
| `1_residual_a0.5` | 0.4781 | 0.5031 | alpha=0.5 |
| `1_residual_a1` | 0.4805 | 0.4764 | alpha=1 |
| `1_residual_a2` | 0.0006 | 0.0009 | alpha=2 |
| `1_residual_a3` | 0.0006 | 0.0009 | alpha=3 |
| `2_hardmax_tri_cond_b8_condfam` | 0.4722 | 0.5041 | max(tri, cond, blend8, condfam) |
| `2_softmax_T0.25` | 0.4722 | 0.5041 | logsumexp temp=0.25 |
| `2_softmax_T0.5` | 0.4724 | 0.5041 | logsumexp temp=0.5 |
| `2_softmax_T1.0` | 0.4738 | 0.5028 | logsumexp temp=1.0 |
| `2_softmax_T2.0` | 0.4753 | 0.5027 | logsumexp temp=2.0 |
| `2_softmax_T4.0` | 0.4769 | 0.5033 | logsumexp temp=4.0 |
| `3_condresid_a0.25` | 0.4722 | 0.5041 | alpha=0.25, mask=(4763proxy>tri) |
| `3_condresid_a0.5` | 0.4722 | 0.5041 | alpha=0.5, mask=(4763proxy>tri) |
| `3_condresid_a1` | 0.4722 | 0.5041 | alpha=1, mask=(4763proxy>tri) |
| `3_condresid_a2` | 0.3713 | 0.4060 | alpha=2, mask=(4763proxy>tri) |
| `3_condresid_a3` | 0.0457 | 0.0490 | alpha=3, mask=(4763proxy>tri) |
| `4_span_gated_max` | 0.0822 | 0.0846 | thresh=0.6902, gated tr=22611 va=22540 |

**Best**: `0_baseline_blend8` train 0.5027 val 0.5110 (fixed blend8, reference)


## Verdict

**GATE NOT CLEARED**: best variant `0_baseline_blend8` (val 0.5110) does not beat blend8 val (0.5110) by the required 0.003 margin (needs >= 0.5140). No test file written. Recommendation: keep `tri791`/`mega_tri791.jsonl` (public 0.4881) as the submitted friend-stack blend; these hacky fusion alternatives (residual, max, soft-max, conditional residual, span-gated max) do not out-perform plain fixed z-weight averaging on the (proxy) validation signal.
