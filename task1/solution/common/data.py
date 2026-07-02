"""Dataset loading + watermark config for task1 (watermark localization).

Shared by every strategy. Paths are resolved from this file's location so it
works no matter where a strategy script is run from.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# task1/solution/common/data.py -> parents[2] == task1/
TASK_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = TASK_DIR / "dataset"
CONFIG_PATH = DATASET_DIR / "watermark_config.yaml"


def load(split: str) -> list[dict[str, Any]]:
    """Load a split ('train' | 'validation' | 'test') as a list of records.

    Each record has: document_id, text, token_ids, token_pieces, and (train/
    validation only) labels. token_ids is authoritative for length.
    """
    path = DATASET_DIR / f"{split}.jsonl"
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_config() -> dict[str, Any]:
    """Parse watermark_config.yaml (tokenizer, keys, detector params, repos)."""
    import yaml  # pyyaml ships with transformers

    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# Convenience: the verified watermark parameters (mirror of watermark_config.yaml
# so strategies can import constants without re-parsing). KEEP IN SYNC with the
# yaml if it ever changes.
TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"
TOKENIZER_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

PARAMS = {
    "textseal": {"key_a": 947821031, "key_b": 1562881159, "ngram": 3,
                 "mixing_alpha": 0.5, "method": "uniform", "scoring_method": "v1"},
    "gumbelmax": {"secret_key": 2004683203, "ngram": 2,
                  "method": "uniform", "scoring_method": "v1"},
    "kgw": {"gamma": 0.25, "delta": 1.5,
            "seeding_scheme": "ff-anchored_minhash_prf-4-True-1306382177",
            "select_green_tokens": True, "ignore_repeated_ngrams": True},
    "unigram": {"fraction": 0.5, "strength": 1.0, "watermark_key": 1873092841},
}
