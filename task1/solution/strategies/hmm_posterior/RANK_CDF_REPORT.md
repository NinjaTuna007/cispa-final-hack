# Rank / CDF fusion — local experiment B
Val baseline blend8 bar: 0.5110

| method | val TPR@0.1%FPR |
|---|---|
| z_blend8 | 0.5110 |
| z_proxy_tri | 0.4890 |
| cdf_insplit | 0.4865 |
| cdf_trainfit | 0.4856 |
| per_doc_rank | 0.0301 |

Best: **z_blend8** = 0.5110
Proxy stack on val: cond(2)+condfam(1)+plain(1) for friend tri geometry.
No test file (did not clear bar).
