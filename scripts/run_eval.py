"""Evaluate all UQ methods from saved predictions. CPU only, no torch.

Usage:
    python scripts/run_eval.py --pde burgers --model base --size small              # main results
    python scripts/run_eval.py --pde kdv --model large --size full --ablations       # + ablations

For each trained seed and each of N_REPS random calibration/test splits:
  * calibration set = n_cal points drawn from the in-distribution pool (cal + test files)
  * ID test set     = the remaining pool points
  * shifted sets    = the full shift_<type>_<value> files
Writes results/<pde>/<model>/<size>/metrics.csv (and ablations.csv), one row per
(seed, rep, dataset, method).

Methods (pred +/- halfwidth):
  ens_gauss            ensemble mean +/- z * ensemble std        (heuristic, no calibration)
  mcd_gauss            MC-dropout mean +/- z * MC-dropout std    (heuristic, no calibration)
  cp_single            single FNO, sigma = 1, function-level split CP   (simplest conformal baseline)
  cp_ens_const         ensemble mean, sigma = 1, function-level split CP
  cp_ens_std           ensemble mean, sigma = ensemble std, function-level split CP  (main)
  cp_mcd_std           MC-dropout mean, sigma = MC-dropout std, function-level split CP
  cp_ens_std_pointwise ensemble mean, sigma = ensemble std, one quantile per grid point
  wcp_oracle[_K<k>]    weighted CP with closed-form GRF likelihood ratio (gamma shift only),
                       optionally truncated to the first k Fourier modes
  wcp_clf              weighted CP with a logistic-regression likelihood ratio (gamma shift only)
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.conformal import (band_metrics, conformal_quantile, effective_sample_size,
                           fit_density_ratio, function_scores, gaussian_halfwidth,
                           pointwise_quantiles, weighted_quantiles)
from src.experiment import Experiment, add_args, parse_name, shift_name
from src.solver import grf_log_density_ratio, ic_sigma

WCP_TRUNC = [4, 16]  # mode truncations for the oracle-weight ablation


def make_views(P, n_members=None, eps=cfg.EPS_FLOOR):
    """Return {view_name: (pred, sigma)} for one dataset's predictions."""
    ens = P["ens"] if n_members is None else P["ens"][:n_members]
    mean = ens.mean(0)
    std = np.maximum(ens.std(0, ddof=1), eps)
    ones = np.ones_like(mean)
    views = {
        "single": (ens[0], ones),
        "ens_const": (mean, ones),
        "ens_std": (mean, std),
    }
    if "mcd_mean" in P:
        views["mcd"] = (P["mcd_mean"], np.maximum(P["mcd_std"], eps))
    return views


# (method name, kind, view)
BASE_METHODS = [
    ("ens_gauss", "gauss", "ens_std"),
    ("mcd_gauss", "gauss", "mcd"),
    ("cp_single", "func", "single"),
    ("cp_ens_const", "func", "ens_const"),
    ("cp_ens_std", "func", "ens_std"),
    ("cp_mcd_std", "func", "mcd"),
    ("cp_ens_std_pointwise", "pointwise", "ens_std"),
]


def run_band(kind, u_pool, v_pool, cal, u_t, v_t, alpha):
    pred_p, sig_p = v_pool
    pred_t, sig_t = v_t
    if kind == "gauss":
        hw = gaussian_halfwidth(sig_t, alpha)
    elif kind == "func":
        q = conformal_quantile(function_scores(u_pool[cal], pred_p[cal], sig_p[cal]), alpha)
        hw = q * sig_t
    elif kind == "pointwise":
        hw = pointwise_quantiles(u_pool[cal], pred_p[cal], sig_p[cal], alpha)[None, :] * sig_t
    return band_metrics(u_t, pred_t, hw, alpha)


def run_weighted(u_pool, v_pool, cal, u_t, v_t, logw_pool, logw_t, alpha):
    pred_p, sig_p = v_pool
    pred_t, sig_t = v_t
    s_cal = function_scores(u_pool[cal], pred_p[cal], sig_p[cal])
    q = weighted_quantiles(s_cal, logw_pool[cal], logw_t, alpha)
    m = band_metrics(u_t, pred_t, q[:, None] * sig_t, alpha)
    m["ess"] = float(effective_sample_size(logw_pool[cal]))
    # weight share of the test point itself; the band is infinite whenever p_test > alpha
    # p_test = w_t / (W + w_t) = sigmoid(log w_t - log W), computed stably in log space
    logW = logsumexp(logw_pool[cal])
    m["p_test_median"] = float(np.median(expit(logw_t - logW)))
    return m


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--reps", type=int, default=cfg.N_REPS)
    p.add_argument("--alpha", type=float, default=cfg.ALPHA)
    p.add_argument("--ablations", action="store_true")
    args = p.parse_args()
    exp = Experiment(args.pde, args.model, args.size)

    alpha = args.alpha
    data_dir = exp.data_dir
    pred_root = exp.pred_root
    out_dir = exp.results_dir
    os.makedirs(out_dir, exist_ok=True)
    n_cal = exp.sizes["cal"]

    seeds = sorted(int(d[4:]) for d in os.listdir(pred_root) if d.startswith("seed"))
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(pred_root, f"seed{seeds[0]}", "*.npz")))
    shift_names = [n for n in names if n.startswith("shift_")]
    D = {n: np.load(os.path.join(data_dir, n + ".npz")) for n in ["cal", "test"] + shift_names}
    a_pool = np.concatenate([D["cal"]["a"], D["test"]["a"]]).astype(np.float64)
    u_pool = np.concatenate([D["cal"]["u"], D["test"]["u"]]).astype(np.float64)
    print(f"{exp}: seeds={seeds}  pool={len(u_pool)}  n_cal={n_cal}  shifted sets={len(shift_names)}  reps={args.reps}")

    # ---- likelihood ratios for gamma shift (independent of the trained model) ----
    t0 = time.time()
    logw = {}  # (weight_name, dataset) -> (logw_pool, logw_test)
    clf_id = np.load(os.path.join(data_dir, "clf_id.npz"))["a"].astype(np.float64)
    for n in shift_names:
        st, v = parse_name(n)
        if st != "gamma":
            continue
        a_t = D[n]["a"].astype(np.float64)
        for K in [None] + WCP_TRUNC:
            key = "wcp_oracle" if K is None else f"wcp_oracle_K{K}"
            logw[(key, n)] = tuple(
                grf_log_density_ratio(a, exp.gamma0, v, ic_sigma(exp, exp.gamma0), ic_sigma(exp, v),
                                      exp.tau, n_modes=exp.ic_modes if K is None else min(K, exp.ic_modes))
                for a in (a_pool, a_t))
        clf_tgt = np.load(os.path.join(data_dir, shift_name("gamma", v).replace("shift_", "clf_") + ".npz"))["a"].astype(np.float64)
        f = fit_density_ratio(clf_id, clf_tgt)
        logw[("wcp_clf", n)] = (f(a_pool), f(a_t))
    print(f"density ratios ready [{time.time() - t0:.1f}s]")

    rows, abl = [], []
    for seed in seeds:
        P = {n: dict(np.load(os.path.join(pred_root, f"seed{seed}", n + ".npz"))) for n in ["cal", "test"] + shift_names}
        P_pool = {k: np.concatenate([P["cal"][k], P["test"][k]], axis=-2).astype(np.float64)
                  for k in P["cal"]}
        V_pool = make_views(P_pool)
        V_shift = {n: make_views({k: v.astype(np.float64) for k, v in P[n].items()}) for n in shift_names}
        U_shift = {n: D[n]["u"].astype(np.float64) for n in shift_names}
        rng = np.random.default_rng(10_000 + seed)

        for rep in range(args.reps):
            perm = rng.permutation(len(u_pool))
            cal, te = perm[:n_cal], perm[n_cal:]
            targets = [("id", u_pool[te], {k: (v[0][te], v[1][te]) for k, v in V_pool.items()}, te)]
            targets += [(n, U_shift[n], V_shift[n], None) for n in shift_names]
            for dname, u_t, V_t, te_idx in targets:
                st, sv = parse_name(dname)
                base = dict(seed=seed, rep=rep, dataset=dname, shift_type=st, shift_value=sv)
                for mname, kind, view in BASE_METHODS:
                    if view not in V_pool:
                        continue
                    m = run_band(kind, u_pool, V_pool[view], cal, u_t, V_t[view], alpha)
                    rows.append({**base, "method": mname, **m})
                if st == "gamma":
                    for wname in ["wcp_oracle"] + [f"wcp_oracle_K{K}" for K in WCP_TRUNC] + ["wcp_clf"]:
                        lp, lt = logw[(wname, dname)]
                        m = run_weighted(u_pool, V_pool["ens_std"], cal, u_t, V_t["ens_std"], lp, lt, alpha)
                        rows.append({**base, "method": wname, **m})

            # ---------------- ablations (fewer reps are enough) ----------------
            if args.ablations and rep < max(20, args.reps // 5):
                abl += run_ablations(exp, seed, rep, rng, u_pool, P_pool, V_pool, cal, te,
                                     shift_names, P, U_shift, alpha)
        print(f"seed {seed} done [{time.time() - t0:.1f}s]", flush=True)

    df = pd.DataFrame(rows)
    df.insert(0, "model", exp.model)
    df.insert(0, "pde", exp.pde)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    print(f"wrote {len(df)} rows -> {out_dir}/metrics.csv")
    if abl:
        pd.DataFrame(abl).to_csv(os.path.join(out_dir, "ablations.csv"), index=False)
        print(f"wrote {len(abl)} rows -> {out_dir}/ablations.csv")

    # quick console summary
    summ = (df[df.dataset == "id"].groupby("method")[["func_cov", "point_cov", "width", "rel_l2"]]
            .mean().round(4))
    print(f"\nIn-distribution summary (target function-level coverage {1 - alpha}):\n{summ}")


def run_ablations(exp, seed, rep, rng, u_pool, P_pool, V_pool, cal, te, shift_names, P, U_shift, alpha):
    """Ablations on cp_ens_std: calibration size, ensemble size, sigma floor."""
    out = []
    # concept shift (nu) and covariate shift (gamma): the sigma floor / ensemble size may trade
    # in-distribution width against robustness to rough inputs
    abl_sets = [n for n in shift_names if n.startswith((f"shift_{exp.param}_", "shift_gamma_"))]

    def targets(V_pool_, make_shift_views):
        t = [("id", u_pool[te], {k: (v[0][te], v[1][te]) for k, v in V_pool_.items()})]
        t += [(n, U_shift[n], make_shift_views(n)) for n in abl_sets]
        return t

    def shift_views(n, **kw):
        return make_views({k: v.astype(np.float64) for k, v in P[n].items()}, **kw)

    # 1) calibration-set size (ID only): coverage variance shrinks like 1/n
    for n_c in [25, 50, 100, 200, len(cal)]:
        sub = cal[:n_c]
        m = run_band("func", u_pool, V_pool["ens_std"], sub, u_pool[te], (V_pool["ens_std"][0][te], V_pool["ens_std"][1][te]), alpha)
        out.append(dict(seed=seed, rep=rep, ablation="n_cal", param=n_c, dataset="id", **m))

    # 2) ensemble size used for the mean and the spread
    for M in [2, 3, cfg.N_ENSEMBLE]:
        Vp = make_views(P_pool, n_members=M)
        for dname, u_t, V_t in targets(Vp, lambda n: shift_views(n, n_members=M)):
            m = run_band("func", u_pool, Vp["ens_std"], cal, u_t, V_t["ens_std"], alpha)
            out.append(dict(seed=seed, rep=rep, ablation="n_members", param=M, dataset=dname, **m))

    # 3) floor on sigma, relative to the median ensemble std on the pool
    med = np.median(P_pool["ens"].std(0, ddof=1))
    for c in [0.0, 0.1, 0.5, 1.0]:
        eps = max(c * med, 1e-12)
        Vp = make_views(P_pool, eps=eps)
        for dname, u_t, V_t in targets(Vp, lambda n: shift_views(n, eps=eps)):
            m = run_band("func", u_pool, Vp["ens_std"], cal, u_t, V_t["ens_std"], alpha)
            out.append(dict(seed=seed, rep=rep, ablation="sigma_floor", param=c, dataset=dname, **m))
    return out


if __name__ == "__main__":
    main()
