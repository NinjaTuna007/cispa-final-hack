"""
Reconnaissance dump for Task 3 (FL Data Reconstruction).

Loads every gradients/model{i}.pt + models/model{i}.pt and prints, per model:
  - metadata (family / activation / feature_shape / batch_size)
  - each parameter's shape, gradient std/max, and nonzero fraction
    (nonzero fraction reveals sparsity / ReLU-deadness / possible defenses)
  - the first attackable weight layer + how many rows are analytically
    recoverable (= #neurons with nonzero bias-gradient)

Run:
  <venv>/bin/python recon/inspect_data.py            # expects ../dataset next to it
See task.md → "Environment" for how to build <venv> (torch needs Python 3.12,
NOT the system 3.14).
"""
import torch, os, math

DATA = os.path.join(os.path.dirname(__file__), "..", "dataset")


def stats(t):
    t = t.detach().float().flatten()
    return dict(min=t.min().item(), max=t.max().item(), mean=t.mean().item(),
                std=t.std().item(), nonzero_frac=(t != 0).float().mean().item())


def main():
    for i in range(1, 13):
        g = torch.load(os.path.join(DATA, "gradients", f"model{i}.pt"), weights_only=False)
        s = torch.load(os.path.join(DATA, "models", f"model{i}.pt"), weights_only=False)
        grads, fs = g["gradients"], g["feature_shape"]
        print("=" * 88)
        print(f"MODEL {i}: family={g['family']} activation={g['activation']} "
              f"feature_shape={fs} batch_size={g['batch_size']}  "
              f"(feature dims={int(math.prod(fs))}; submit target=3x64x64=12288)")
        print(f"  #grad tensors={len(grads)}  names match model state_dict: {list(grads)==list(s)}")
        for name, gt in grads.items():
            st = stats(gt)
            print(f"    {name:26} {str(tuple(gt.shape)):20} "
                  f"gstd={st['std']:.2e} gmax={st['max']:.2e} nz={st['nonzero_frac']:.3f}")
        # first attackable weight layer (2D linear or 4D conv) + its bias grad
        fw = next((n for n, t in grads.items() if 'weight' in n and t.dim() in (2, 4)), None)
        if fw:
            pref = fw.rsplit('.', 1)[0]
            bname = next((n for n in grads if n.startswith(pref) and 'bias' in n), None)
            nzb = int((grads[bname] != 0).sum()) if bname else 0
            print(f"  FIRST ATTACK LAYER: {fw} {tuple(grads[fw].shape)} | "
                  f"analytically-recoverable rows (nonzero bias-grad) = {nzb}")
    print("=" * 88)


if __name__ == "__main__":
    main()
