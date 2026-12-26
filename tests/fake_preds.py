"""Write FAKE predictions (truth + synthetic error) so the evaluation pipeline can be tested
without torch or trained models. Never use these numbers in the report.

    python tests/fake_preds.py --pde kdv --model small --size small
    python scripts/run_eval.py --pde kdv --model small --size small --reps 5
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.experiment import Experiment, add_args, parse_name


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--seeds", type=int, default=2)
    args = p.parse_args()
    exp = Experiment(args.pde, args.model, args.size)
    files = [f for f in sorted(glob.glob(os.path.join(exp.data_dir, "*.npz")))
             if not os.path.basename(f).startswith(("clf_", "train"))]
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        out = exp.pred_dir(seed)
        os.makedirs(out, exist_ok=True)
        for f in files:
            u = np.load(f)["u"]
            scale = 0.02 * (16 / exp.fno["modes"]) * np.abs(u).max(axis=1, keepdims=True) + 1e-3
            spread = scale.copy()  # like a real ensemble, the spread ignores concept shift
            st, v = parse_name(os.path.basename(f)[:-4])
            if st != "id":  # pretend the error grows with the relative size of the shift
                scale = scale * (1 + 30 * abs(v / exp.shifts[st][0] - 1))
                if st == "gamma":
                    spread = spread * (1 + 15 * abs(v / exp.shifts[st][0] - 1))
            bias = scale * rng.standard_normal(u.shape)
            ens = u[None] + bias[None] + 0.5 * spread * rng.standard_normal((cfg.N_ENSEMBLE,) + u.shape)
            mcd_std = 0.3 * spread * np.ones_like(u)
            extra = dict(mcd_mean=(u + bias).astype(np.float32), mcd_std=mcd_std.astype(np.float32)) if exp.has_mcd else {}
            np.savez_compressed(os.path.join(out, os.path.basename(f)), ens=ens.astype(np.float32), **extra)
    print("fake predictions written")


if __name__ == "__main__":
    main()
