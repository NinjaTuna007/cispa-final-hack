"""Differentiable DCB Stage-1 attribution signals on the REAL MaskGIT-VQGAN.

L_Rec, rho_Rec, L_Q, L_A defined exactly as in carbon_copy/mgi_pipeline.py and
paper/summary.md:

    L_Rec(x)   = MSE(x, A(x))                       A(x) = decode(quant(encode(x)))
    rho_Rec(x) = L_Rec(x) / MSE(A(x), A(A(x)))      (double-reconstruction ratio)
    L_Q(x)     = MSE(E(x), Q(E(x)))                 (VQ round-trip, latent space)
    L_A(x)     = rho_Rec(x) * L_Q(x)                (Stage-1 attribution score)

HIGH L_A => looks natural (member/non-member).  LOW L_A => generated.
So to flip a model-generated (G) image OFF the detector's 'generated' verdict we
RAISE L_A -- push it off the decoder manifold and off the codebook grid.

Everything here is built on the real f16 tokenizer with a straight-through
estimator (STE) so an attack can backprop pixels -> signals through the hard
nearest-codebook step.

Import-time note: this pulls reconstruct_to_g (hence torch + the vendored
maskgit_vqgan.py + the tokenizer weight). It is CLUSTER-ONLY -- it will not
import on a machine without torch, the weights, and vendor/.
"""
import torch

from reconstruct_to_g import (  # proven, working tokenizer loader + converters
    MaskGitVQTokenizer,
    TOKENIZER_WEIGHT,
    DEVICE,
    u8_hwc_to_chw01,
)

EPS = 1e-8


def load_tokenizer(weight=TOKENIZER_WEIGHT, device=DEVICE) -> MaskGitVQTokenizer:
    return MaskGitVQTokenizer(weight).to(device)


def _mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample MSE over every non-batch dim."""
    return ((a - b) ** 2).mean(dim=tuple(range(1, a.ndim)))


@torch.no_grad()
def hard_codes(tok: MaskGitVQTokenizer, h: torch.Tensor):
    """Nearest-codebook embedding grid e_hard = Q(h) and its integer indices.

    Detached by construction (argmin has no gradient) -- exactly what the STE
    trick below needs. Uses the tokenizer's own quantize/get_codebook_entry so
    the layout matches encode()/decode() (same path reconstruct_to_g round-trips
    through)."""
    _, indices, _ = tok.quantize(h)
    e_hard = tok.quantize.get_codebook_entry(indices)
    assert e_hard.shape == h.shape, (e_hard.shape, h.shape)
    return e_hard, indices


def _ste(h: torch.Tensor, e_hard: torch.Tensor) -> torch.Tensor:
    """Straight-through quantized latent: VALUE = e_hard (the codebook vector),
    GRADIENT = identity back to the continuous latent h."""
    return h + (e_hard - h).detach()


def autoencode(tok: MaskGitVQTokenizer, x: torch.Tensor, e_hard=None):
    """A(x) = decode(quant(encode(x))), differentiable via STE.

    If e_hard is given, the token codes are HELD FIXED to it (frozen-token mode)
    instead of re-assigned from x -- this is what makes the G->M variant preserve
    the RAR token sequence (and hence the membership signal)."""
    h = tok.encoder(x)
    if e_hard is None:
        e_hard, _ = hard_codes(tok, h)
    ax = torch.clamp(tok.decoder(_ste(h, e_hard)), 0.0, 1.0)
    return ax, h, e_hard


def signals(tok: MaskGitVQTokenizer, x: torch.Tensor, frozen_codes=None,
            need_rho: bool = True):
    """Per-sample {L_Rec, rho_Rec, L_Q, L_A}, all differentiable w.r.t. x.

    frozen_codes: optional e_hard to freeze token IDs (G->M member-preserving
    path). When None, codes are re-assigned from x -- the true detector's view.
    need_rho: when False, skip the second autoencode (rho_Rec/L_A left None) --
    the attack objective only uses L_Q and L_Rec, so this halves per-step cost.
    Returns (signal_dict, e_hard_used) so callers can reuse the assignment."""
    ax, h, e_hard = autoencode(tok, x, e_hard=frozen_codes)
    l_rec = _mse(x, ax)
    l_q = _mse(h, e_hard)                       # grad pushes h off its codebook centre
    rho = l_a = None
    if need_rho:
        aax, _, _ = autoencode(tok, ax)         # second round-trip (re-assigned codes)
        denom = _mse(ax, aax) + EPS
        rho = l_rec / denom
        l_a = rho * l_q
    return {"L_Rec": l_rec, "rho_Rec": rho, "L_Q": l_q, "L_A": l_a}, e_hard


@torch.no_grad()
def signals_u8(tok: MaskGitVQTokenizer, imgs_u8, batch: int = 16):
    """Authoritative (detector's-eye) signals on a uint8 (K,256,256,3) array,
    codes always re-assigned. Returns a dict of numpy arrays + the code indices
    per image (for token-preservation checks). No gradient."""
    import numpy as np

    keys = ("L_Rec", "rho_Rec", "L_Q", "L_A")
    out = {k: np.empty(len(imgs_u8), dtype=np.float64) for k in keys}
    idx_out = [None] * len(imgs_u8)
    for i in range(0, len(imgs_u8), batch):
        x = u8_hwc_to_chw01(imgs_u8[i:i + batch])
        sig, _ = signals(tok, x, frozen_codes=None)
        for k in keys:
            out[k][i:i + batch] = sig[k].double().cpu().numpy()
        _, indices = hard_codes(tok, tok.encoder(x))
        for j in range(indices.shape[0]):
            idx_out[i + j] = indices[j].cpu().numpy()
    return out, idx_out
