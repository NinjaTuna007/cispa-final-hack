"""Face-embedding shortlist matcher (the recall lever).

Replaces build_swap.match_rerank's low-pass-cosine shortlist (step 1) with a FaceNet
identity-embedding nearest-neighbour, which keys on identity and survives reconstruction
noise. Keeps the grader-SSIM re-rank (step 2) that picks the exact photo among the
same-identity candidates the embedding surfaces.

    from lookup.emb_match import EmbMatcher
    E = EmbMatcher(device="mps")
    nn, emb_margin, ssim_top = E.match(recons, topk=128)     # per-recon best bank idx + confidences
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup.facenet_embed import Embedder

HERE = os.path.dirname(__file__)
BANK_PATH = os.path.join(HERE, "datasets/banks/crop178.npy")
EMB_PATH = os.path.join(HERE, "datasets/bank_emb.npy")


class EmbMatcher:
    def __init__(self, device="mps"):
        self.emb = Embedder(device=device)
        self.bank = np.load(BANK_PATH, mmap_mode="r")
        self.bank_emb = torch.from_numpy(np.load(EMB_PATH))          # (M,512) L2-normalized
        self.M = self.bank.shape[0]

    def bankimg(self, j):
        return torch.from_numpy(np.ascontiguousarray(self.bank[int(j)])).float().div(255)

    def shortlist(self, recons, topk=128):
        """embed recons -> cosine over bank_emb -> top-`topk` bank indices + emb top1-top2 margin.
        Returns ti (P,topk) indices, emb_margin (P,)."""
        q = self.emb.embed(recons)                                  # (P,512) normalized
        sims = q @ self.bank_emb.t()                                # (P,M) cosine
        v, ti = sims.topk(topk, dim=1)
        emb_margin = v[:, 0] - v[:, 1]
        return ti, emb_margin, v[:, 0]

    def match(self, recons, topk=128):
        """emb shortlist -> grader-SSIM re-rank -> NN. Returns nn (P,), emb_margin (P,),
        ssim_top (P,) = SSIM(recon, chosen bank img), emb_top1 (P,)."""
        ti, emb_margin, emb_top1 = self.shortlist(recons, topk)
        P = recons.shape[0]
        nn = torch.zeros(P, dtype=torch.long)
        ssim_top = torch.zeros(P)
        for p in range(P):
            cand = torch.from_numpy(np.ascontiguousarray(self.bank[ti[p].numpy()])).float().div_(255)
            s = lib.ssim_matrix(recons[p:p + 1], cand)[0]
            a = int(s.argmax())
            nn[p] = ti[p][a]
            ssim_top[p] = s[a]
        return nn, emb_margin, ssim_top, emb_top1
