"""Sequentially train per-model refiners for all 10 analytic models (MPS is a
single device, so serial). Modal can parallelize this later; this is the reliable
local path. Each model gets a family-appropriate config; results land in
reverse/ckpt/refiner_model{i}.pt + result_model{i}.json."""
import os, sys, subprocess, time, json

HERE = os.path.dirname(__file__)
PY = os.path.join(HERE, "..", ".venv", "bin", "python")

# Full-res denoise: heavy grain -> smooth-guide anchor. Downsampled SR (2,7,3):
# input already smooth from bilinear upsample -> anchor to input, add detail.
FULL = dict(base=48, epochs=28, anchor="guide", guide_sigma=2.0)
DOWN = dict(base=48, epochs=32, anchor="input", guide_sigma=1.5)
CFG = {1: FULL, 4: FULL, 5: FULL, 8: FULL, 6: FULL, 10: FULL, 12: FULL,
       2: DOWN, 7: DOWN, 3: {**DOWN, "epochs": 34}}
NTRAIN = 16000
ORDER = [int(x) for x in sys.argv[1:]] or [1, 4, 6, 12, 5, 8, 10, 2, 7, 3]


def main():
    t0 = time.time()
    summary = {}
    for i in ORDER:
        c = CFG[i]
        cmd = [PY, "-u", os.path.join(HERE, "train.py"), "--model", str(i),
               "--ntrain", str(NTRAIN), "--bs", "128", "--cache_pool", "0",
               "--base", str(c["base"]), "--epochs", str(c["epochs"]),
               "--anchor", c["anchor"], "--guide_sigma", str(c["guide_sigma"])]
        print(f"\n{'='*70}\n[{time.time()-t0:.0f}s] TRAIN model{i}  {c}\n{'='*70}", flush=True)
        subprocess.run(cmd, check=False)
        rp = os.path.join(HERE, "ckpt", f"result_model{i}.json")
        if os.path.exists(rp):
            summary[i] = json.load(open(rp))
            r = summary[i]
            print(f"[{time.time()-t0:.0f}s] model{i} DONE refined={r['refined_best']:.4f} "
                  f"tv={r['tv_best']:.4f} gain={r['gain_vs_tv']:+.4f}", flush=True)
    json.dump(summary, open(os.path.join(HERE, "ckpt", "fanout_summary.json"), "w"), indent=2)
    print(f"\n{'='*70}\nFANOUT DONE [{time.time()-t0:.0f}s]", flush=True)
    for i in ORDER:
        if i in summary:
            r = summary[i]
            print(f"  model{i:<2}: refined={r['refined_best']:.4f}  tv={r['tv_best']:.4f}  "
                  f"gain={r['gain_vs_tv']:+.4f}")


if __name__ == "__main__":
    main()
