"""Production submission builder (monotonic, zero-regression) — rebased on V7.

Start from the current team best (recon/submission_v7.pt, 0.3559: TV denoise +
CNN color-fix for 2,3,7 + ViT diverse-face floor) and OVERWRITE a model with our
learned refiner ONLY IF it provably beats that model's TV baseline OFFLINE
(result_model{i}.json: refined_best > tv_best + margin). So each submission can
only match or beat 0.3559.

Default overwrite set = the 7 full-res models {1,4,5,8,6,10,12}, whose analytic
front-end is IDENTICAL to V7's (lib.candidates) so the learned refiner is a clean
drop-in win over TV. The 3 downsampled CNNs {2,3,7} use V7's color-fixed front-end
(better than our refiner's training input) — kept as V7 here; A/B-tested separately.
ViTs {9,11} keep V7's diverse floor.

  python reverse/build_hybrid.py [out_name] [--models 1,4,...] [--base <file>] [--margin 0.01]
"""
import os, sys, math, json
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import harness as H
import model as M

ROOT = os.path.dirname(HERE)
CKPT = os.path.join(HERE, "ckpt")
FULLRES = [1, 4, 5, 8, 6, 10, 12]
DOWN = [2, 7, 3]


def load_refiner(i, dev, tag=""):
    p = os.path.join(CKPT, f"refiner_model{i}{tag}.pt")
    if not os.path.exists(p):
        return None, False
    d = torch.load(p, map_location="cpu")
    net = M.build("unet", base=d["base"], anchor=d["anchor"],
                  guide_sigma=d["guide_sigma"]).to(dev)
    net.load_state_dict(d["state"]); net.eval()
    fixed = bool(d.get("args", {}).get("fixed", 0))
    return net, fixed


def offline_gain(i, tag=""):
    """(refined_best, tv_best) from the training result, or (None, None)."""
    p = os.path.join(CKPT, f"result_model{i}{tag}.json")
    if not os.path.exists(p):
        return None, None
    r = json.load(open(p))
    return r.get("refined_best"), r.get("tv_best")


TTA = False   # set by --tta: average refiner(x) and hflip(refiner(hflip(x)))


@torch.no_grad()
def learned_recon(i, net, dev, fixed=False):
    if fixed:
        cand, conf = H.sanitize(*H.cnn_fix.candidates_fixed(i))
    else:
        cand, conf = H.sanitize(*H.lib.candidates(i))
    sel, _ = H.select_distinct(cand.clamp(0, 1), conf)
    x = sel.to(dev)
    out = net(x)
    if TTA:
        import torch as _t
        out = 0.5 * (out + _t.flip(net(_t.flip(x, dims=[3])), dims=[3]))
    return out.clamp(0, 1).cpu().float().contiguous()


def montage(imgs, path, cols=16):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    cv = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = np.clip(imgs[k].numpy().transpose(1, 2, 0), 0, 1)
        r, c = divmod(k, cols); cv[r*66:r*66+64, c*66:c*66+64] = (im * 255).astype(np.uint8)
    Image.fromarray(cv).save(path)


def parse_args():
    args = sys.argv[1:]
    out = "submission_hybrid.pt"
    allow = FULLRES[:]
    base = os.path.join(ROOT, "recon", "submission_v7.pt")
    margin = 0.01
    tag = ""
    i = 0
    pos = []
    while i < len(args):
        a = args[i]
        if a == "--models":
            i += 1; allow = [int(x) for x in args[i].split(",")]
        elif a == "--base":
            i += 1; base = args[i] if os.path.isabs(args[i]) else os.path.join(ROOT, args[i])
        elif a == "--margin":
            i += 1; margin = float(args[i])
        elif a == "--tag":
            i += 1; tag = args[i]
        elif a == "--tta":
            globals()["TTA"] = True
        elif a == "--ensemble":
            i += 1; globals()["ENSEMBLE"] = args[i].split(",")   # e.g. ",_s1,_s2"
        else:
            pos.append(a)
        i += 1
    if pos:
        out = pos[0]
    return out, allow, base, margin, tag


ENSEMBLE = None   # list of tags to average, e.g. ["", "_s1", "_s2"]


def ensemble_recon(i, dev, tags):
    """Average learned_recon over several seed-tagged checkpoints (same selected
    candidates each time -> valid output averaging; reduces variance/overfitting)."""
    outs = []
    for t in tags:
        net, fixed = load_refiner(i, dev, t)
        if net is not None:
            outs.append(learned_recon(i, net, dev, fixed=fixed))
    if not outs:
        return None
    return torch.stack(outs).mean(0).clamp(0, 1).float().contiguous()


def main():
    out_name, allow, base_path, margin, tag = parse_args()
    dev = H.get_device()
    if not os.path.exists(base_path):
        raise SystemExit(f"base not found: {base_path}")
    sub = torch.load(base_path, weights_only=False)
    print(f"base={os.path.basename(base_path)}  overwrite-allow={allow}  margin={margin}  tag='{tag}'")
    used = []
    for i in allow:
        net, fixed = load_refiner(i, dev, tag)
        rb, tv = offline_gain(i, tag)
        if net is None:
            print(f"model{i:<2}: no refiner yet -> keep base"); continue
        if rb is None or tv is None or rb <= tv + margin:
            print(f"model{i:<2}: learned {rb} !> tv {tv}+{margin} -> keep base"); continue
        if ENSEMBLE:
            imgs = ensemble_recon(i, dev, ENSEMBLE)
        else:
            imgs = learned_recon(i, net, dev, fixed=fixed)
        assert imgs.shape == (128, 3, 64, 64) and torch.isfinite(imgs).all()
        sub[f"model{i}"] = imgs
        used.append(i)
        montage(imgs, os.path.join(HERE, f"hyb_montage_model{i}.png"))
        print(f"model{i:<2} [{H.lib.family(i):3}] LEARNED (off {rb:.3f} vs tv {tv:.3f}) "
              f"mean{imgs.mean():.3f} std{imgs.std():.3f}", flush=True)
    for i in range(1, 13):
        if i not in used:
            t = sub[f"model{i}"]
            print(f"model{i:<2} [{H.lib.family(i):3}] base     mean{t.mean():.3f} std{t.std():.3f}")
    path = os.path.join(HERE, out_name)
    torch.save(sub, path)
    print(f"\noverwrote (learned): {used}  ({len(used)} models)")
    print(f"wrote {path}  ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
