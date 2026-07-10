"""Train a per-model refiner (gradient-inversion denoiser/super-resolver).

  python reverse/train.py --model 1 [--epochs 40 --base 48 --l1 0.15 ...]

Data: real fwd/bwd through model i on the CelebA face bank -> analytic candidates
-> best-per-face (noisy_input, clean_target) pairs. Train-time noise-severity
augmentation calibrates to (and jitters around) the REAL gradient's noise level.
Eval: honest held-out val faces, TRUE Hungarian SSIM, vs the best TV baseline.
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import harness as H
import model as M

BANK = os.path.join(HERE, "facebank")
CKPT = os.path.join(HERE, "ckpt")
os.makedirs(CKPT, exist_ok=True)


def load_bank(name):
    return torch.load(os.path.join(BANK, f"{name}.pt")).float() / 255.0


def find_noise_scale(cand_unclamped, target_inr, iters=26):
    """Noise scale a s.t. frac( clamp-in-[0,1] of cand + a*N(0,1) ) ~= target_inr."""
    base = torch.randn_like(cand_unclamped)
    cur = ((cand_unclamped >= 0) & (cand_unclamped <= 1)).float().mean().item()
    if cur <= target_inr:
        return 0.0
    lo, hi, a = 0.0, 3.0, 1.0
    for _ in range(iters):
        a = (lo + hi) / 2
        n = ((cand_unclamped + a * base >= 0) & (cand_unclamped + a * base <= 1)).float().mean().item()
        lo, hi = (a, hi) if n > target_inr else (lo, a)
    return a


def make_noise(xb, Y, N, noise_type):
    """Per-sample noise base (~unit std). gauss=white; face=face-difference
    (Y[i]-Y[j], face-structured like real batch-collision leakage); mix=both."""
    if noise_type == "gauss":
        return torch.randn_like(xb)
    i1 = torch.randint(0, N, (xb.shape[0],))
    i2 = torch.randint(0, N, (xb.shape[0],))
    fd = Y[i1] - Y[i2]
    fd = fd / fd.reshape(fd.shape[0], -1).std(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1)
    if noise_type == "face":
        return fd
    return (torch.randn_like(xb) + fd) / (2 ** 0.5)   # mix (each ~unit std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--l1", type=float, default=0.15)
    ap.add_argument("--anchor", type=str, default="guide")   # guide | input | none
    ap.add_argument("--guide_sigma", type=float, default=2.0)
    ap.add_argument("--noise_lo", type=float, default=0.6)   # x a_star
    ap.add_argument("--noise_hi", type=float, default=1.25)
    ap.add_argument("--noise_type", type=str, default="gauss")  # gauss | face | mix
    #   face/mix inject FACE-DIFFERENCE noise (mimics real batch-collision leakage,
    #   which is face-structured not white) -> better offline->real transfer
    ap.add_argument("--ntrain", type=int, default=26000)
    ap.add_argument("--fixed", type=int, default=0)   # 1 -> color-fixed front-end (2,3,7)
    ap.add_argument("--cache_pool", type=int, default=1)
    ap.add_argument("--hflip", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    i = args.model
    dev = H.get_device()
    t0 = time.time()
    torch.manual_seed(args.seed)

    train_faces = load_bank("train")[: args.ntrain]
    val_faces = load_bank("val")[:128]
    print(f"model{i} [{H.lib.family(i)}/{H.lib.grads(i)['activation']}] dev={dev} "
          f"train={train_faces.shape[0]} val=128")

    # --- build (or load cached) (unclamped noisy_cand, clean target) pair pool ---
    pool_dir = os.path.join(HERE, "pool"); os.makedirs(pool_dir, exist_ok=True)
    pool_path = os.path.join(pool_dir, f"pool_model{i}_{args.ntrain}.pt")
    if args.cache_pool and os.path.exists(pool_path):
        d = torch.load(pool_path); X, Y = d["X"], d["Y"]
        print(f"  pool (cached)={X.shape[0]} pairs  ({time.time()-t0:.0f}s)")
    else:
        ins, tgts = [], []
        nb = train_faces.shape[0] // 128
        for b in range(nb):
            fb = train_faces[b * 128:(b + 1) * 128]
            labels = torch.randint(0, 200, (128,))
            gdict = H.replica.synth_gradients(i, fb, labels)
            cand, conf = H.sanitize(*H.attack_dispatch(i, gdict, bool(args.fixed)))
            idx = H.best_candidate_per_face(cand, fb)
            ins.append(cand[idx]); tgts.append(fb)      # UNCLAMPED input, clean target
            if (b + 1) % 40 == 0:
                print(f"  pool {(b+1)*128}/{nb*128}  ({time.time()-t0:.0f}s)")
        X = torch.cat(ins); Y = torch.cat(tgts)
        if args.cache_pool:
            torch.save({"X": X, "Y": Y}, pool_path)
        print(f"  pool={X.shape[0]} pairs  ({time.time()-t0:.0f}s)")

    # --- calibrate noise scale to the REAL gradient severity ---
    target_inr = H.real_inr(i)
    a_star = find_noise_scale(X[:2048], target_inr)
    print(f"  real_inr={target_inr:.3f}  a_star={a_star:.3f}")

    net = M.build("unet", base=args.base, anchor=args.anchor,
                  guide_sigma=args.guide_sigma).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    N = X.shape[0]

    # TV baseline on val (best of a small sweep) for a fair comparison
    fx = bool(args.fixed)
    base_metrics = H.eval_pipeline(i, val_faces, refiner=None, tv_weight=None, fixed=fx)
    tv_best = max((H.eval_pipeline(i, val_faces, tv_weight=w, fixed=fx)["tv"]
                   for w in (0.2, 0.35, 0.5, 0.7)))
    print(f"  BASELINE val raw={base_metrics['raw']:.4f}  TV*={tv_best:.4f}")

    best = -1.0
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(N)
        tot = 0.0
        for s in range(0, N, args.bs):
            bidx = perm[s:s + args.bs]
            xb = X[bidx].clone()
            yb = Y[bidx].clone()
            if args.hflip and torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3]); yb = torch.flip(yb, dims=[3])
            a = a_star * (args.noise_lo + (args.noise_hi - args.noise_lo) * torch.rand(1).item())
            xb = (xb + a * make_noise(xb, Y, N, args.noise_type)).clamp(0, 1)
            xb, yb = xb.to(dev), yb.to(dev)
            pred = net(xb)
            loss = H.ssim_loss(pred, yb, l1=args.l1)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * xb.shape[0]
        sched.step()
        if (ep + 1) % 4 == 0 or ep == args.epochs - 1:
            m = H.eval_pipeline(i, val_faces, refiner=net, device=dev, fixed=fx)
            tag = ""
            if m["refined"] > best:
                best = m["refined"]
                torch.save({"state": net.state_dict(), "args": vars(args),
                            "a_star": a_star, "target_inr": target_inr,
                            "base": args.base, "anchor": args.anchor,
                            "guide_sigma": args.guide_sigma},
                           os.path.join(CKPT, f"refiner_model{i}{args.tag}.pt"))
                tag = " *saved"
            print(f"  ep{ep+1:03d} loss={tot/N:.4f} val_refined={m['refined']:.4f} "
                  f"(raw {m['raw']:.4f} / TV* {tv_best:.4f}){tag}  ({time.time()-t0:.0f}s)")

    result = {"model": i, "raw": float(base_metrics["raw"]), "tv_best": float(tv_best),
              "refined_best": float(best), "gain_vs_tv": float(best - tv_best),
              "a_star": float(a_star), "target_inr": float(target_inr)}
    with open(os.path.join(CKPT, f"result_model{i}{args.tag}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"DONE model{i}: refined={best:.4f} vs TV*={tv_best:.4f} "
          f"(gain {best-tv_best:+.4f})  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
