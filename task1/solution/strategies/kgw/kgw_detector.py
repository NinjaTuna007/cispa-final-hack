"""KGW (Kirchenbauer et al.) per-token green-list indicator, computed on CUDA.

Family params (watermark_config.yaml, verified):
    gamma=0.25, delta=1.5, select_green_tokens=True, ignore_repeated_ngrams=True
    seeding_scheme = "ff-anchored_minhash_prf-4-True-1306382177"
        -> prf_type=anchored_minhash_prf, context_width=4, self_salt=True, hash_key=1306382177

With self_salt=True the scored ngram length is context_width+1-self_salt = 4.
Token i (i>=3) is GREEN iff it lies in the greenlist seeded by the 4-gram
(t[i-3], t[i-2], t[i-1], t[i]); the anchor of the minhash PRF is the token itself.

*** THE CUDA GOTCHA ***
The greenlist is `torch.randperm(vocab_size, device=..., generator=rng)[:gamma*vocab]`.
`torch.randperm` gives a DIFFERENT permutation on CPU vs CUDA for the same seed
(different RNG path). The dataset was generated on CUDA, so we MUST run randperm on
CUDA. The PRF seed itself (hashint / anchored_minhash_prf) uses a CPU fixed table and
is device-independent -- only the permutation is device-sensitive.

This module reproduces the repo's exact integer arithmetic (int64 wraparound) in a
vectorized way, then runs the device-sensitive randperm on CUDA. `selfcheck()` asserts
bit-exact agreement with the official `extended_watermark_processor.WatermarkDetector`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE / "lm-watermarking"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# The repo's global fixed permutation table (CPU, seed 2971215073). Device-independent.
from alternative_prf_schemes import fixed_table as _FIXED_TABLE  # noqa: E402

TABLE_SIZE = 1_000_003
SALT_KEY = 1306382177
GAMMA = 0.25
VOCAB_SIZE = 151936  # Qwen2.5-7B logits dim; result is robust across 151643/151665/151936
CONTEXT_WIDTH = 4
_MOD = 2 ** 64 - 1


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the KGW greenlists (see module docstring).")
    return torch.device("cuda")


def _hashint(ids_long: torch.Tensor) -> torch.Tensor:
    """Repo hashint: fixed_table[ids % TABLE_SIZE] + 1  (CPU int64)."""
    return _FIXED_TABLE[ids_long % TABLE_SIZE] + 1


def compute_seeds_targets(token_ids):
    """Vectorized reproduction of anchored_minhash_prf seeds for every scored position.

    Returns (seeds_u64: np.uint64[n-3], targets: np.int64[n-3]) where entry k
    corresponds to token index k+CONTEXT_WIDTH-1 (== k+3). Empty if len<4.
    """
    n = len(token_ids)
    if n < CONTEXT_WIDTH:
        return np.empty(0, np.uint64), np.empty(0, np.int64)
    ids = torch.as_tensor(token_ids, dtype=torch.long)  # CPU
    H = _hashint(ids)  # [n] int64, matches repo hashint on the whole vector
    k = n - CONTEXT_WIDTH + 1  # number of 4-grams
    win_idx = torch.arange(k).unsqueeze(1) + torch.arange(CONTEXT_WIDTH).unsqueeze(0)  # [k,4]
    Hwin = H[win_idx]  # [k,4] : H of the 4 context tokens
    anchorH = H[CONTEXT_WIDTH - 1:].unsqueeze(1)  # [k,1] : H of the anchor (token itself, last of ngram)
    # (SALT * H) * H_anchor, int64 with the SAME wraparound as the repo, then min over the 4.
    prod = (SALT_KEY * Hwin) * anchorH  # int64 [k,4], wraps mod 2^64 like torch does in the repo
    prf_key = prod.min(dim=1).values  # int64 [k]  (signed min, matches repo .min())
    # seed = prf_key % (2**64 - 1) with Python big-int semantics (repo does this on a py int)
    pk = prf_key.numpy().astype(object)  # python ints, signed
    seeds = np.array([(int(x) % _MOD) for x in pk], dtype=np.uint64)
    targets = ids[CONTEXT_WIDTH - 1:].numpy().astype(np.int64)  # token itself is the target
    return seeds, targets


class GreenListEngine:
    """Computes per-token green indicators, caching greenlist membership by (seed,target)."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, gamma: float = GAMMA):
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.greenlist_size = int(vocab_size * gamma)
        self.device = _device()
        self.rng = torch.Generator(device=self.device)
        self._cache: dict[tuple[int, int], bool] = {}

    def _membership_for_pairs(self, pairs):
        """Compute is_green for a list of unique (seed,target) not yet cached (GPU)."""
        gl = self.greenlist_size
        for seed, target in pairs:
            self.rng.manual_seed(int(seed) % _MOD)  # seed already in [0,2^64-2]; manual_seed takes it
            perm = torch.randperm(self.vocab_size, device=self.device, generator=self.rng)
            self._cache[(seed, target)] = bool((perm[:gl] == int(target)).any().item())

    def green_bits(self, token_ids) -> tuple[np.ndarray, int]:
        """Return (g, first_scored) where g is int8[n]; g[i] in {0,1} for i>=3 else 0.

        first_scored == CONTEXT_WIDTH-1 == 3 (positions < first_scored are unscored).
        """
        n = len(token_ids)
        g = np.zeros(n, dtype=np.int8)
        if n < CONTEXT_WIDTH:
            return g, CONTEXT_WIDTH - 1
        seeds, targets = compute_seeds_targets(token_ids)
        # dedup pairs not in cache
        seen = set()
        miss = []
        for s, t in zip(seeds.tolist(), targets.tolist()):
            key = (s, t)
            if key not in self._cache and key not in seen:
                seen.add(key)
                miss.append(key)
        if miss:
            self._membership_for_pairs(miss)
        bits = np.fromiter((self._cache[(s, t)] for s, t in zip(seeds.tolist(), targets.tolist())),
                           dtype=np.int8, count=len(seeds))
        g[CONTEXT_WIDTH - 1:] = bits
        return g, CONTEXT_WIDTH - 1


def selfcheck(n_docs: int = 4):
    """Assert the fast path matches the official repo detector bit-for-bit."""
    sys.path.insert(0, str(HERE.parents[1]))  # task1/solution
    from common import data
    from extended_watermark_processor import WatermarkDetector

    det = WatermarkDetector(
        vocab=list(range(VOCAB_SIZE)), gamma=GAMMA, delta=1.5,
        seeding_scheme="ff-anchored_minhash_prf-4-True-1306382177",
        select_green_tokens=True, device=_device(), tokenizer=object(),
        normalizers=[], ignore_repeated_ngrams=True,
    )
    eng = GreenListEngine()
    rows = data.load("validation")[:n_docs]
    total = 0
    for r in rows:
        tid = r["token_ids"]
        sd = det._score_sequence(torch.tensor(tid, dtype=torch.long),
                                 return_green_token_mask=True)
        repo_mask = np.array(sd["green_token_mask"], dtype=np.int8)  # len n-3, idx k -> token k+3
        g, fs = eng.green_bits(tid)
        mine = g[fs:]
        assert len(mine) == len(repo_mask), (len(mine), len(repo_mask))
        if not np.array_equal(mine, repo_mask):
            diff = np.where(mine != repo_mask)[0]
            raise AssertionError(f"{r['document_id']}: {len(diff)} mismatches, e.g. idx {diff[:5]}")
        total += len(mine)
    print(f"selfcheck OK: {n_docs} docs, {total} scored tokens match repo bit-for-bit")


if __name__ == "__main__":
    selfcheck()
