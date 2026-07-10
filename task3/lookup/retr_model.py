"""Compact CNN encoder for learned recon<->bank retrieval.

Shared encoder f: (3,64,64) -> unit L2 embedding. Trained (InfoNCE) so a NOISY analytic
recon of bank image X embeds nearest to the CLEAN X among the 202k bank. This learns which
coarse structure survives OUR specific reconstruction distortion — the thing off-the-shelf
face-recognition nets (FaceNet) can't do (they need fine identity, destroyed by the noise).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), _gn(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 4, stride=2, padding=1), _gn(cout), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, emb=128, width=48):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), _gn(w), nn.SiLU())
        self.d1 = Down(w, w * 2)          # 32
        self.d2 = Down(w * 2, w * 4)      # 16
        self.d3 = Down(w * 4, w * 4)      # 8
        self.d4 = Down(w * 4, w * 4)      # 4
        self.head = nn.Sequential(nn.Linear(w * 4, w * 4), nn.SiLU(), nn.Linear(w * 4, emb))

    def forward(self, x):
        x = self.stem(x)
        x = self.d1(x); x = self.d2(x); x = self.d3(x); x = self.d4(x)
        x = x.mean(dim=(2, 3))            # global avg pool
        z = self.head(x)
        return F.normalize(z, dim=1)
