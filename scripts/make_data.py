"""Generate all datasets.

Usage:
    python scripts/make_data.py --size small   # quick local check (~1 min)
    python scripts/make_data.py --size full    # real experiment

Writes to data/<size>/:
    train.npz, cal.npz, test.npz          in-distribution (a, u)
    shift_<type>_<value>.npz              shifted test sets (a, u)
    clf_id.npz, clf_gamma_<value>.npz     unlabeled inputs a for the density-ratio classifier
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.solver import generate_pairs, sample_grf, sigma_for_gamma


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="small", choices=list(cfg.SIZES))
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default="data")
    args = p.parse_args()

    sz = cfg.SIZES[args.size]
    out = os.path.join(args.out, args.size)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    def save(name, n, nu, gamma, T):
        a, u = generate_pairs(n, nu, gamma, T, cfg, rng)
        np.savez_compressed(os.path.join(out, name + ".npz"), a=a, u=u,
                            nu=nu, gamma=gamma, T=T)
        print(f"  {name:28s} n={n:5d}  nu={nu} gamma={gamma} T={T}  "
              f"[{time.time() - t0:6.1f}s]", flush=True)

    print("In-distribution:")
    for name in ["train", "cal", "test"]:
        save(name, sz[name], cfg.NU0, cfg.GAMMA0, cfg.T0)

    print("Shifted test sets:")
    for stype, values in cfg.SHIFTS.items():
        for v in values[1:]:  # values[0] is the in-distribution setting
            nu, gamma, T = cfg.NU0, cfg.GAMMA0, cfg.T0
            if stype == "nu":
                nu = v
            elif stype == "gamma":
                gamma = v
            else:
                T = v
            save(f"shift_{stype}_{v}", sz["shift_test"], nu, gamma, T)

    print("Unlabeled inputs for the density-ratio classifier:")
    n_modes = cfg.N_GRID // 2 - 1
    for v in cfg.SHIFTS["gamma"]:
        a = sample_grf(sz["clf"], cfg.N_GRID, n_modes, v, sigma_for_gamma(v, cfg), cfg.TAU, rng).astype(np.float32)
        name = "clf_id" if v == cfg.GAMMA0 else f"clf_gamma_{v}"
        np.savez_compressed(os.path.join(out, name + ".npz"), a=a, gamma=v)
        print(f"  {name:28s} n={sz['clf']}")

    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(dict(size=args.size, seed=args.seed, sizes=sz, shifts=cfg.SHIFTS,
                       nu0=cfg.NU0, gamma0=cfg.GAMMA0, T0=cfg.T0,
                       n_grid=cfg.N_GRID, n_fine=cfg.N_FINE), f, indent=2)
    print(f"Done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
