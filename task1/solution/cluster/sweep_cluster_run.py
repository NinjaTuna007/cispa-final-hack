#!/usr/bin/env python3
"""Cluster wrapper: run sweep with data in watermark_localization/, code in wm_sweep/."""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = "/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization"
# symlink dataset files expected by common.data
for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "watermark_config.yaml"):
    src = os.path.join(DATA, name)
    dst = os.path.join(ROOT, name)
    if not os.path.exists(dst) and os.path.exists(src):
        os.symlink(src, dst)
# entropy caches
ent_src = os.path.join(DATA, "entropy_7b")
ent_dst = os.path.join(ROOT, "common", "entropy_cache")
os.makedirs(ent_dst, exist_ok=True)
for model in ("Qwen2.5-0.5B-Instruct", "Qwen2.5-7B-Instruct"):
    s = os.path.join(DATA, "entropy_7b", model.replace("/", "_"))
    # also check local entropy cache path structure
    pass
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "strategies", "textseal_gumbel_entropy"))
# import and patch data paths
os.environ["TASK1_DATA_DIR"] = DATA
exec(open(os.path.join(ROOT, "sweep_entropy.py")).read())
