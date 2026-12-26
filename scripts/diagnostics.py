"""Per-mechanism diagnostics for every trained seed (the report's Section 7 used seed 0 only).

Usage:
    python scripts/diagnostics.py --pde burgers --model base --size full

For each seed and each test set (ID test file + every shifted set), with the main method
(ensemble mean, sigma = ensemble std, q from the cal file):
    rel_l2          relative L2 error of the ensemble mean
    func_cov        function-level coverage (single calibration set: the cal file)
    rho_sample      Spearman correlation, per function, of max|u - u_hat| and max sigma
    rho_pointwise   Spearman correlation over all (function, x) of |u - u_hat| and sigma
    near_front_raw  share of functions whose largest |u - u_hat| lies within +-W cells of the
                    steepest |u_x| (periodic distance); chance = (2W+1)/N
    near_front_norm the same for the normalized error |u - u_hat| / sigma
Writes results/<pde>/<model>/<size>/diagnostics.csv.

Weighted-conformal diagnostics (model independent, so computed once per PDE):
    for each gamma shift and K in {1, 2, 4, ..., all IC modes}: Kish ESS of the oracle weights on
    N_SUB random calibration sets of size n_cal, and Proposition 1's prediction (log10 E[w^2],
    first mode with r_k^2 >= 2). Writes results/<pde>/ess_<size>.csv (shared by all model sizes).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.conformal import conformal_quantile, effective_sample_size, function_scores
from src.experiment import Experiment, add_args, parse_name, shift_name
from src.solver import grf_log_density_ratio, ic_sigma, weight_second_moment

W = 5          # half-window (grid cells) for "near the steepest gradient"
N_SUB = 50     # random calibration subsets for the ESS curves


def near_front(u, err, w=W):
    worst = np.argmax(err, axis=1)
    front = np.argmax(np.abs(np.gradient(u, axis=1)), axis=1)
    d = np.abs(worst - front)
    d = np.minimum(d, u.shape[1] - d)
    return float(np.mean(d <= w))


def model_diagnostics(exp):
    seeds = sorted(int(d[4:]) for d in os.listdir(exp.pred_root) if d.startswith("seed"))
    sets = ["test"] + [shift_name(st, v) for st, vals in exp.shifts.items() for v in vals[1:]]
    have = [n for n in sets if os.path.exists(os.path.join(exp.pred_dir(seeds[0]), n + ".npz"))]
    if len(have) < len(sets):
        print(f"  note: no predictions yet for {sorted(set(sets) - set(have))}; rerun predict.py to include them")
    sets = have
    D = {n: np.load(os.path.join(exp.data_dir, n + ".npz"))["u"].astype(np.float64) for n in ["cal"] + sets}
    rows = []
    for seed in seeds:
        def load(n):
            ens = np.load(os.path.join(exp.pred_dir(seed), n + ".npz"))["ens"].astype(np.float64)
            return ens.mean(0), np.maximum(ens.std(0, ddof=1), cfg.EPS_FLOOR)
        m, s = load("cal")
        q = conformal_quantile(function_scores(D["cal"], m, s), cfg.ALPHA)
        for n in sets:
            u = D[n]
            m, s = load(n)
            err = np.abs(u - m)
            st, v = parse_name(n)
            rows.append(dict(
                pde=exp.pde, model=exp.model, seed=seed, dataset="id" if n == "test" else n,
                shift_type=st, shift_value=v, q=q,
                rel_l2=float(np.mean(np.linalg.norm(u - m, axis=1) / np.linalg.norm(u, axis=1))),
                func_cov=float(np.mean(function_scores(u, m, s) <= q)),
                rho_sample=float(spearmanr(err.max(1), s.max(1))[0]),
                rho_pointwise=float(spearmanr(err.ravel(), s.ravel())[0]),
                near_front_raw=near_front(u, err),
                near_front_norm=near_front(u, err / s),
                chance=(2 * W + 1) / u.shape[1]))
        print(f"  {exp.name} seed {seed}: q = {q:.3g}", flush=True)
    return pd.DataFrame(rows)


def ess_diagnostics(exp, rng):
    cal = np.load(os.path.join(exp.data_dir, "cal.npz"))["a"]
    test = np.load(os.path.join(exp.data_dir, "test.npz"))["a"]
    pool = np.concatenate([cal, test]).astype(np.float64)
    n_cal = exp.sizes["cal"]
    Ks = sorted({2 ** j for j in range(int(np.log2(exp.ic_modes)) + 1)} | {exp.ic_modes})
    s0 = ic_sigma(exp, exp.gamma0)
    rows = []
    for g in exp.shifts["gamma"][1:]:
        s1 = ic_sigma(exp, g)
        for K in Ks:
            lw = grf_log_density_ratio(pool, exp.gamma0, g, s0, s1, exp.tau, n_modes=K)
            ess = [effective_sample_size(lw[rng.choice(len(pool), n_cal, replace=False)]) for _ in range(N_SUB)]
            log10_m2, first_k = weight_second_moment(exp.gamma0, g, s0, s1, exp.tau, K)
            rows.append(dict(pde=exp.pde, gamma=g, K=K, n_cal=n_cal,
                             ess_mean=float(np.mean(ess)), ess_std=float(np.std(ess)),
                             log10_Ew2=log10_m2, first_k_r2_ge_2=first_k,
                             ess_prop1=float(n_cal / 10 ** log10_m2) if np.isfinite(log10_m2) else 0.0))
    return pd.DataFrame(rows)


def main():
    p = add_args(argparse.ArgumentParser())
    args = p.parse_args()
    exp = Experiment(args.pde, args.model, args.size)
    t0 = time.time()
    os.makedirs(exp.results_dir, exist_ok=True)
    df = model_diagnostics(exp)
    df.to_csv(os.path.join(exp.results_dir, "diagnostics.csv"), index=False)
    print(f"wrote {len(df)} rows -> {exp.results_dir}/diagnostics.csv [{time.time() - t0:.0f}s]")

    ess_path = os.path.join(exp.root, "results", exp.pde, f"ess_{exp.size}.csv")
    if not os.path.exists(ess_path):
        e = ess_diagnostics(exp, np.random.default_rng(0))
        e.to_csv(ess_path, index=False)
        print(f"wrote {len(e)} rows -> {ess_path}")

    cols = ["rel_l2", "func_cov", "rho_pointwise", "near_front_raw", "near_front_norm"]
    summ = df.groupby(["shift_type", "shift_value"], dropna=False)[cols].agg(["mean", "std"])
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
