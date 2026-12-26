"""Generate all datasets for one PDE (the data do not depend on the FNO size).

Usage:
    python scripts/make_data.py --pde burgers --size small   # quick local check (~1 min)
    python scripts/make_data.py --pde kdv --size full        # real experiment

Writes to data/<pde>/<size>/:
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
from src.experiment import Experiment, add_args, shift_name
from src.solver import generate_pairs, sample_ics


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    exp = Experiment(args.pde, "base", args.size)

    sz = exp.sizes
    out = exp.data_dir
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    def save(name, n, shift_type=None, value=None):
        par, gamma, T = exp.setting(shift_type, value)
        a, u = generate_pairs(exp, n, par, gamma, T, rng)
        np.savez_compressed(os.path.join(out, name + ".npz"), a=a, u=u,
                            param=par, gamma=gamma, T=T)
        print(f"  {name:30s} n={n:5d}  {exp.param}={par:g} gamma={gamma} T={T}  "
              f"[{time.time() - t0:6.1f}s]", flush=True)

    print(f"{exp.pde}: in-distribution")
    for name in ["train", "cal", "test"]:
        save(name, sz[name])

    print("Shifted test sets:")
    for stype, values in exp.primary_shifts.items():
        for v in values[1:]:  # values[0] is the in-distribution setting
            save(shift_name(stype, v), sz["shift_test"], stype, v)

    print("Unlabeled inputs for the density-ratio classifier:")
    for v in exp.primary_shifts["gamma"]:
        a = sample_ics(exp, sz["clf"], v, rng).astype(np.float32)
        name = "clf_id" if v == exp.gamma0 else shift_name("gamma", v).replace("shift_", "clf_")
        np.savez_compressed(os.path.join(out, name + ".npz"), a=a, gamma=v)
        print(f"  {name:30s} n={sz['clf']}")

    # Fine concept-shift levels: separate random stream, so the files above never change.
    if exp.fine_shifts:
        print("Fine concept-shift levels:")
        rng = np.random.default_rng(args.seed + 1)
        for stype, values in exp.fine_shifts.items():
            for v in values:
                save(shift_name(stype, v), sz["shift_test"], stype, v)

    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(dict(pde=exp.pde, size=args.size, seed=args.seed, sizes=sz, shifts=exp.primary_shifts,
                       fine_shifts=exp.fine_shifts,
                       param=exp.param, gamma0=exp.gamma0, T0=exp.T0, ic_modes=exp.ic_modes,
                       n_grid=exp.n_grid, n_fine=exp.n_fine, solver=exp.solver), f, indent=2)
    print(f"Done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
