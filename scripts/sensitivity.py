"""Model-free sensitivity of the true solution operator to each concept-shift parameter.

Usage:
    python scripts/sensitivity.py --pde burgers
    python scripts/sensitivity.py --pde kdv

For N_IC in-distribution initial conditions, solve at the training setting and at every
concept-shift level, and record
    E(Delta) = mean_i || u_shifted,i - u_0,i || / || u_shifted,i ||,
the relative change of the TRUE solution caused by a relative parameter change Delta.
No FNO is involved. Writes results/<pde>/sensitivity.csv.

summarize.py uses it to predict, before any shifted test set is evaluated, the relative shift
at which conformal coverage breaks:  Delta* solves E(Delta*) = eps_ID  (the FNO's in-distribution
relative error). Rationale: once the solution moves by more than the error the bands were
calibrated on, the bands cannot contain it.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.experiment import Experiment
from src.solver import sample_ics, solve

N_IC = 200


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", default="burgers", choices=["burgers", "kdv"])
    p.add_argument("--n", type=int, default=N_IC)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    exp = Experiment(args.pde, "base", "full")
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    stride = exp.n_fine // exp.n_grid
    a = sample_ics(exp, args.n, exp.gamma0, rng, n_out=exp.n_fine)
    u0 = solve(a, exp.pde, exp.param0, exp.T0, **exp.solver)[:, ::stride]
    rows = []
    for st in exp.concept_shifts:
        x0 = exp.shifts[st][0]
        for v in exp.shifts[st][1:]:
            par, gamma, T = exp.setting(st, v)
            u = solve(a, exp.pde, par, T, **exp.solver)[:, ::stride]
            E = float(np.mean(np.linalg.norm(u - u0, axis=1) / np.linalg.norm(u, axis=1)))
            rows.append(dict(pde=exp.pde, shift_type=st, value=v, rel=abs(v / x0 - 1), E=E))
        print(f"  {exp.pde} {st}: done [{time.time() - t0:.0f}s]", flush=True)
    out = os.path.join("results", exp.pde, "sensitivity.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    df["E_per_rel"] = df.E / df.rel
    print(df.round(5).to_string(index=False))
    print(f"wrote {out}")


def predicted_tolerance(sens, shift_type, eps):
    """Relative shift at which the true solution has moved by eps (linear interpolation, E(0)=0)."""
    d = sens[sens["shift_type"] == shift_type].sort_values("rel")
    return float(np.interp(eps, np.r_[0.0, d["E"].values], np.r_[0.0, d["rel"].values]))


if __name__ == "__main__":
    main()
