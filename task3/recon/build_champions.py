"""Assemble a submission from the champion registry (recon/champions/modelN.pt =
the best-known version of each model, combined across tracks/methods).

Update a single model by overwriting recon/champions/modelN.pt (and the manifest);
every submission then automatically includes the best-known version of every model.
Run:  python build_champions.py [out.pt]   (default recon/submission_champions.pt)
"""
import os, sys, json
import torch

HERE = os.path.dirname(__file__)
CH = os.path.join(HERE, "champions")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "submission_champions.pt")
    sub = {}
    for i in range(1, 13):
        t = torch.load(os.path.join(CH, f"model{i}.pt"), weights_only=False).float().clamp(0, 1).contiguous()
        assert t.shape == (128, 3, 64, 64) and torch.isfinite(t).all(), f"model{i} bad"
        sub[f"model{i}"] = t
    torch.save(sub, out)
    man = json.load(open(os.path.join(CH, "manifest.json"))) if os.path.exists(os.path.join(CH, "manifest.json")) else {}
    print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)")
    locked = [k for k, v in man.items() if v.get("locked")]
    print(f"locked/maxed models: {locked or '(none confirmed yet)'}")


if __name__ == "__main__":
    main()
