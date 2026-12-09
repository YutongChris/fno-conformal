"""Write FAKE predictions (truth + synthetic error) so the evaluation pipeline can be tested
without torch or trained models. Never use these numbers in the report.

    python tests/fake_preds.py --size small && python scripts/run_eval.py --size small --reps 5
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="small")
    p.add_argument("--seeds", type=int, default=2)
    args = p.parse_args()
    files = [f for f in sorted(glob.glob(f"data/{args.size}/*.npz"))
             if not os.path.basename(f).startswith(("clf_", "train"))]
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        out = f"preds/{args.size}/seed{seed}"
        os.makedirs(out, exist_ok=True)
        for f in files:
            u = np.load(f)["u"]
            scale = 0.02 * np.abs(u).max(axis=1, keepdims=True) + 1e-3
            if "shift" in f:
                scale = scale * 2.0  # pretend errors grow under shift
            bias = scale * rng.standard_normal(u.shape)
            ens = u[None] + bias[None] + 0.5 * scale * rng.standard_normal((cfg.N_ENSEMBLE,) + u.shape)
            mcd_std = 0.3 * scale * np.ones_like(u)
            np.savez_compressed(os.path.join(out, os.path.basename(f)), ens=ens.astype(np.float32),
                                mcd_mean=(u + bias).astype(np.float32), mcd_std=mcd_std.astype(np.float32))
    print("fake predictions written")


if __name__ == "__main__":
    main()
