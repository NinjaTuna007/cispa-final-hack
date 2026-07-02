# Task 3 — Curious Abandon Honesty (FL trap weights)

✅ **Highest-confidence task** — paper predates the cutoff. `paper/summary.md` is
substantive; all three implementations run and demonstrate the attack.

| Tier | Run | Status |
|---|---|---|
| brain_dead | `python brain_dead/reconstruct_single.py` | ✅ exact single-example x = dW/db |
| middle_ground | `python middle_ground/trap_reconstruct.py` | ✅ trap weights recover a full summed batch |
| carbon_copy | `python carbon_copy/attack.py` | ✅ multi-client + secure aggregation, ~55% exact recovery |

**Remaining TODOs:** exact trap-weight scaling constant, negative-half init
variant, multi-step FedAvg, image-domain experiments (see summary).
