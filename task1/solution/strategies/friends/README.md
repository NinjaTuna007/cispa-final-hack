It contains everything that produced the 0.4083 submission:
- build_v7.py — the exact build script (fits on all 180 labeled docs, decodes test, rank-normalizes, validates, writes the jsonl)
- Pipeline modules: lab.py, emp_llr.py (empirical LLR tables), argmax_llr.py, kgw_llr.py, exp22_hmm2.py (HMM emissions + transitions), exp23_hmmtune.py (the enter_mult=0.5 tuning that defines v7), llr_features.py
- Feature caches: argmax_cache/ (Modal H100 full-vocab Gumbel/TextSeal argmax features) and kgw_cache/ — importantly the top-24 era copy that v7 actually used, not the current top-64 one
- feat/ — the 67-column feature snapshot (doc ids/lengths/labels the loader needs)
- solution_deps/ — wm_detect.py (PRF detection, found under solution/strategies/textseal_gumbel/) and the common/ data loader
- modal_argmax.py / modal_kgw.py — the Modal jobs that generated the caches, for full provenance
- submission_fable_v7.jsonl — the exact submitted file, plus a README.md explaining how to reproduce (python build_v7.py with the repo's task1/dataset/ present)
