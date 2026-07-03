"""
Build a FULL, valid 12-model submission.pt for the judge.

Judge requires EXACTLY model1..model12, each (128,3,64,64) float in [0,1],
finite; scored by per-model Hungarian SSIM matching (distinct images matter).

Reconstruction by family (read from each gradient file):

  mlp (1,4,5,8)        analytic x = dL/dW[i] / dL/db[i] on net.0 -> raw 3x64x64
                       image directly. Validated; real color faces.
  cnn (2,3,6,7,10,12)  analytic on fc1 recovers fc1-input = act(conv(image)).
                       The conv has 3 identity "transmit" filters carrying R,G,B
                       into 3 of 8 out-channels (found from conv center taps).
                       Extract those 3 channels, INVERT the activation, undo the
                       conv tap/bias, upsample (C,H,W)->64x64. Real COLOR faces;
                       near-lossless for the full-res models (6,10,12).
  vit (9,11)           analytic infeasible at B=128 -> FLOOR: borrow 128 clean
                       reconstructed faces (valid, face-structured -> nonzero
                       SSIM). Replace later with GradViT-style optimization.

Selection (floor): top-128 candidates by |db| (bias-grad = confidence).
Next quality pass (not here): dedup/clustering, denoise, self-consistency rank.

Run:  .venv/bin/python recon/build_submission.py
Out:  recon/submission.pt  (+ recon/submission_montage_model{i}.png)
"""
import os, math, sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

DATA = os.path.join(os.path.dirname(__file__), "..", "dataset")
OUT = os.path.dirname(__file__)


def _grads(i):
    return torch.load(os.path.join(DATA, "gradients", f"model{i}.pt"), weights_only=False)


def _state(i):
    return torch.load(os.path.join(DATA, "models", f"model{i}.pt"), weights_only=False)


def _inv_act(x, act):
    """Undo the activation between conv and fc1 (elementwise)."""
    if act == "tanh":
        return torch.atanh(x.clamp(-0.999, 0.999))
    if act == "sigmoid":
        return torch.logit(x.clamp(1e-4, 1 - 1e-4))
    return x                                    # relu: identity in active region; gelu: leave


def select_distinct(cand, conf, k=128, thresh=0.95):
    """Greedy: walk candidates by descending confidence, keep one only if it is
    < thresh cosine-similar to everything already kept (bipartite SSIM rewards
    distinct images; near-duplicates waste slots). Backfill by confidence if we
    can't reach k distinct ones."""
    order = conf.argsort(descending=True)
    flat = cand.reshape(cand.shape[0], -1)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    keep, kept_vecs = [], []
    for idx in order.tolist():
        v = flat[idx]
        if kept_vecs and (torch.stack(kept_vecs) @ v).max().item() > thresh:
            continue
        keep.append(idx); kept_vecs.append(v)
        if len(keep) == k:
            break
    if len(keep) < k:                                           # backfill highest-conf leftovers
        ks = set(keep)
        for idx in order.tolist():
            if idx not in ks:
                keep.append(idx)
                if len(keep) == k:
                    break
    return cand[torch.tensor(keep[:k])]


def cluster_average(cand, conf, k=128, thresh=0.93):
    """Denoise via redundancy: many neurons recover the SAME true face, each with
    independent noise. Greedily cluster candidates (cosine >= thresh joins the
    nearest cluster), then return the confidence-weighted AVERAGE per cluster ->
    noise cancels toward the true face. Top-k clusters by aggregate confidence.
    Backfills with highest-conf singletons if fewer than k clusters."""
    order = conf.argsort(descending=True).tolist()
    flat = cand.reshape(cand.shape[0], -1)
    norm = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cents, members, cw = [], [], []
    for idx in order:
        v = norm[idx]
        if cents:
            sims = torch.stack(cents) @ v
            j = int(sims.argmax())
            if sims[j].item() >= thresh:
                members[j].append(idx); cw[j] += conf[idx].item()
                c = norm[members[j]].mean(0)
                cents[j] = c / c.norm().clamp_min(1e-8)
                continue
        cents.append(v.clone()); members.append([idx]); cw.append(conf[idx].item())
    rank = sorted(range(len(members)), key=lambda j: -cw[j])
    out = []
    for j in rank[:k]:
        idxs = torch.tensor(members[j])
        w = conf[idxs].clamp_min(1e-6); w = w / w.sum()
        out.append((cand[idxs] * w.view(-1, 1, 1, 1)).sum(0))
    imgs = torch.stack(out)
    if imgs.shape[0] < k:                                        # pad by confidence
        extra = cand[torch.tensor(order[: k - imgs.shape[0]])]
        imgs = torch.cat([imgs, extra])
    return imgs.clamp(0, 1)


SELECT = select_distinct   # overridden in main() by argv ("ca" -> cluster_average)


def reconstruct_mlp(i):
    g = _grads(i)["gradients"]
    W, b = g["net.0.weight"].float(), g["net.0.bias"].float()
    cand = (W / b[:, None]).reshape(-1, 3, 64, 64).clamp(0, 1)
    return SELECT(cand, b.abs())


def reconstruct_cnn(i):
    gd = _grads(i)
    g = gd["gradients"]
    C, H, Wd = gd["feature_shape"]
    act = gd["activation"]
    W, b = g["fc1.weight"].float(), g["fc1.bias"].float()
    feat = (W / b[:, None]).reshape(-1, C, H, Wd)                 # (n,C,H,W) fc1-input recon
    # identity transmit out-channel per input color, from conv center taps
    m = _state(i)
    cw, cb = m["conv.weight"].float(), m["conv.bias"].float()    # (8,3,3,3),(8,)
    kh, kw = cw.shape[2] // 2, cw.shape[3] // 2
    center = cw[:, :, kh, kw]                                    # (8out,3in)
    tmap = [int(center[:, ic].argmax()) for ic in range(3)]
    taps = torch.tensor([center[tmap[ic], ic] for ic in range(3)]).view(1, 3, 1, 1)
    tbias = torch.tensor([cb[tmap[ic]] for ic in range(3)]).view(1, 3, 1, 1)
    rgb = feat[:, tmap, :, :]                                    # (n,3,H,W)
    rgb = (_inv_act(rgb, act) - tbias) / taps                    # undo activation + conv tap/bias
    if (H, Wd) != (64, 64):
        rgb = F.interpolate(rgb, size=(64, 64), mode="bilinear", align_corners=False)
    return SELECT(rgb.clamp(0, 1), b.abs())


def montage(imgs, path, cols=16):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    canvas = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = np.clip(imgs[k].numpy().transpose(1, 2, 0), 0, 1)
        r, c = divmod(k, cols)
        canvas[r*66:r*66+64, c*66:c*66+64] = (im * 255).astype(np.uint8)
    Image.fromarray(canvas).save(path)


def main():
    global SELECT
    # Default = V3 (our best, 0.2655): select_distinct everywhere.
    # V4 tried cluster_average (redundancy denoise) on the downsampled CNNs {2,3,7}
    # and it REGRESSED to 0.2635 (over-merges cosine-correlated low-res faces).
    # So CA is disabled by default; leave empty unless re-tuning with a tighter
    # threshold. See SUBMISSIONS.md #12.
    CA_MODELS = set()
    fam = {i: _grads(i)["family"] for i in range(1, 13)}
    recon = {}
    for i in range(1, 13):
        SELECT = cluster_average if i in CA_MODELS else select_distinct
        if fam[i] == "mlp":
            recon[i] = reconstruct_mlp(i)
        elif fam[i] == "cnn":
            recon[i] = reconstruct_cnn(i)
    # ViT floor: analytic infeasible at B=128. A borrowed DISTINCT face hurts SSIM
    # (its high-freq structure mismatches the true face -> the structure term goes
    # negative). The SSIM-safe fill for an unknown target is a BLURRY MEAN FACE:
    # it carries only the low-freq structure every face shares, with no mismatching
    # detail. Replicate it across all 128 slots (Hungarian still matches 1-1).
    good = torch.cat([recon[i] for i in (1, 4, 6, 12)], dim=0)   # clean reconstructions
    meanface = good.mean(dim=0, keepdim=True)                    # (1,3,64,64)
    ker = torch.ones(3, 1, 7, 7) / 49.0
    meanface = F.conv2d(meanface, ker, padding=3, groups=3).clamp(0, 1)
    recon[9] = meanface.repeat(128, 1, 1, 1)
    recon[11] = meanface.repeat(128, 1, 1, 1)

    out_name = sys.argv[1] if len(sys.argv) > 1 else "submission.pt"
    mont_pref = "montage2_" if "v2" in out_name else "submission_montage_model"
    submission = {}
    for i in range(1, 13):
        imgs = recon[i].float().clamp(0, 1).contiguous()
        assert imgs.shape == (128, 3, 64, 64) and torch.isfinite(imgs).all()
        submission[f"model{i}"] = imgs
        montage(imgs, os.path.join(OUT, f"{mont_pref}{i}.png"))
        tag = "FLOOR-borrowed" if i in (9, 11) else "analytic"
        print(f"model{i:<2} [{fam[i]:3}] {tag:15} range[{imgs.min():.2f},{imgs.max():.2f}] mean {imgs.mean():.2f}")

    path = os.path.join(OUT, out_name)
    torch.save(submission, path)
    print(f"\nwrote {path}  ({os.path.getsize(path)/1e6:.1f} MB, limit 300)")


if __name__ == "__main__":
    main()
