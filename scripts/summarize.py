"""Cross-experiment summary: one row per (PDE, FNO size) that has results.

Usage:
    python scripts/summarize.py --size full

Reads results/<pde>/<model>/<size>/metrics.csv (and diagnostics.csv if present) and writes
    results/summary_<size>.csv
    results/figs_<size>/tolerance_vs_width.png
    results/figs_<size>/coverage_vs_relative_shift.png

Columns (mean and std across training seeds):
    id_rel_l2, id_width, id_cov       main method (cp_ens_std) in distribution
    tol_<param>, tol_T                relative change of the concept-shift parameter at which the
                                      main method's coverage first falls below 0.5
    amp_<param>, amp_T                error amplification at the smallest concept shift that has
                                      results (rel. L2 there / ID rel. L2); amp_*_at = its relative size
    cov_gamma_min_std, cov_gamma_min_const   coverage at the strongest roughness shift,
                                      ensemble-std vs constant-width band
    wcp_inf_mild, wcp_cov_mild        weighted CP (exact weights) at the mildest roughness shift
    rho_pw_id, rho_pw_param_max, rho_pw_T_max, rho_pw_gamma_max   pointwise Spearman correlation
                                      of spread and error (from diagnostics.csv)

    tol_pred_<param>, tol_pred_T      model-free prediction of the tolerance: the relative shift at
                                      which the TRUE solution moves by id_rel_l2 (from
                                      results/<pde>/sensitivity.csv, written by sensitivity.py)
    tol_ratio_<param>, tol_ratio_T    measured / predicted

The tested claim (report, Conclusion): the more accurate the surrogate, the tighter its bands and
the smaller the concept shift it tolerates. Quantitatively: tolerance ~ E^{-1}(eps_ID).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.analysis import tolerance
from src.experiment import Experiment, shift_name
from scripts.sensitivity import predicted_tolerance

MAIN = "cp_ens_std"


def per_seed(df, method, dataset, col):
    g = df[(df.method == method) & (df.dataset == dataset)]
    return g.groupby("seed")[col].mean()


def summarize_one(exp):
    df = pd.read_csv(os.path.join(exp.results_dir, "metrics.csv"))
    cols = {}
    cols["id_rel_l2"] = per_seed(df, MAIN, "id", "rel_l2")
    cols["id_width"] = per_seed(df, MAIN, "id", "width")
    cols["id_cov"] = per_seed(df, MAIN, "id", "func_cov")
    for st in exp.concept_shifts:
        key = "param" if st == exp.param else st
        cols[f"tol_{key}"] = tolerance(df, exp, st, MAIN)
        present = [v for v in exp.shifts[st][1:] if shift_name(st, v) in set(df.dataset)]
        first = shift_name(st, present[0])  # mildest level that has results
        cols[f"amp_{key}"] = per_seed(df, MAIN, first, "rel_l2") / cols["id_rel_l2"]
        cols[f"amp_{key}_at"] = pd.Series(abs(present[0] / exp.shifts[st][0] - 1), index=cols["id_rel_l2"].index)
    g_min = shift_name("gamma", exp.shifts["gamma"][-1])
    g_mild = shift_name("gamma", exp.shifts["gamma"][1])
    cols["cov_gamma_min_std"] = per_seed(df, MAIN, g_min, "func_cov")
    cols["cov_gamma_min_const"] = per_seed(df, "cp_ens_const", g_min, "func_cov")
    cols["wcp_inf_mild"] = per_seed(df, "wcp_oracle", g_mild, "frac_inf")
    cols["wcp_cov_mild"] = per_seed(df, "wcp_oracle", g_mild, "func_cov")

    dpath = os.path.join(exp.results_dir, "diagnostics.csv")
    if os.path.exists(dpath):
        d = pd.read_csv(dpath)
        cols["rho_pw_id"] = d[d.dataset == "id"].set_index("seed").rho_pointwise
        for st in exp.shifts:
            key = "param" if st == exp.param else st
            strongest = shift_name(st, exp.shifts[st][-1])
            cols[f"rho_pw_{key}_max"] = d[d.dataset == strongest].set_index("seed").rho_pointwise
    spath = os.path.join("results", exp.pde, "sensitivity.csv")
    if os.path.exists(spath):
        sens = pd.read_csv(spath)
        for st in exp.concept_shifts:
            key = "param" if st == exp.param else st
            cols[f"tol_pred_{key}"] = cols["id_rel_l2"].apply(lambda e: predicted_tolerance(sens, st, e))
            cols[f"tol_ratio_{key}"] = cols[f"tol_{key}"] / cols[f"tol_pred_{key}"]
    per = pd.DataFrame(cols)
    row = {"pde": exp.pde, "model": exp.model, "param": exp.param, "n_seeds": len(per),
           "modes": exp.fno["modes"], "width_ch": exp.fno["width"]}
    for c in per.columns:
        row[c] = per[c].mean()
        row[c + "_std"] = per[c].std()
    return row, df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="small", choices=list(cfg.SIZES))
    args = p.parse_args()

    rows, curves = [], {}
    for pde in cfg.PDES:
        for model in cfg.MODELS:
            exp = Experiment(pde, model, args.size)
            if os.path.exists(os.path.join(exp.results_dir, "metrics.csv")):
                row, df = summarize_one(exp)
                rows.append(row)
                curves[(pde, model)] = (exp, df)
    if not rows:
        sys.exit(f"no results/<pde>/<model>/{args.size}/metrics.csv found")
    S = pd.DataFrame(rows)
    out = os.path.join("results", f"summary_{args.size}.csv")
    S.to_csv(out, index=False)
    show = ["pde", "model", "n_seeds", "id_rel_l2", "id_width", "id_cov", "tol_param", "tol_T",
            "amp_param", "amp_T", "cov_gamma_min_std", "cov_gamma_min_const", "wcp_inf_mild"]
    print(S[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if "tol_pred_param" in S:
        print("\nModel-free prediction of the tolerance (true solution moves by eps_ID):")
        print(S[["pde", "model", "tol_param", "tol_pred_param", "tol_ratio_param",
                 "tol_T", "tol_pred_T", "tol_ratio_T"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        meas = np.r_[S.tol_param.values, S.tol_T.values]
        pred = np.r_[S.tol_pred_param.values, S.tol_pred_T.values]
        ok = np.isfinite(meas) & np.isfinite(pred) & (meas > 0) & (pred > 0)
        if ok.sum() >= 3:
            r = np.corrcoef(np.log(pred[ok]), np.log(meas[ok]))[0, 1]
            ratio = meas[ok] / pred[ok]
            print(f"log-log correlation {r:.3f}; measured/predicted geometric mean "
                  f"{np.exp(np.log(ratio).mean()):.2f}, range {ratio.min():.2f}-{ratio.max():.2f}")
    print(f"\nwrote {out}")

    fig_dir = os.path.join("results", f"figs_{args.size}")
    os.makedirs(fig_dir, exist_ok=True)
    markers = {"small": "o", "base": "s", "large": "^"}
    colors = {"burgers": "C0", "kdv": "C3"}

    # 1) tolerance vs in-distribution band width
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ["tol_param", "tol_T"], ["viscosity / dispersion", "final time"]):
        for _, r in S.iterrows():
            ax.errorbar(r.id_width, r[key], xerr=r.id_width_std, yerr=r[key + "_std"],
                        fmt=markers[r.model], color=colors[r.pde], ms=7, capsize=2,
                        label=f"{r.pde}-{r.model}")
        if S[key].notna().any():
            ax.set_xscale("log"); ax.set_yscale("log")
        else:
            ax.text(0.5, 0.5, "coverage never fell below 0.5", ha="center", transform=ax.transAxes)
        ax.set_xlabel("in-distribution band width (main method)")
        ax.set_ylabel("tolerated relative change (coverage > 0.5)")
        ax.set_title(f"concept shift: {title}")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "tolerance_vs_width.png"), dpi=150)
    plt.close()

    # 1b) measured vs model-free predicted tolerance
    if "tol_pred_param" in S:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for _, r in S.iterrows():
            for key, mfc in [("param", None), ("T", "none")]:
                ax.errorbar(r[f"tol_pred_{key}"], r[f"tol_{key}"], yerr=r[f"tol_{key}_std"],
                            fmt=markers[r.model], color=colors[r.pde], mfc=mfc, ms=7, capsize=2,
                            label=f"{r.pde}-{r.model}" if key == "param" else None)
        lim = [min(S[["tol_param", "tol_T", "tol_pred_param", "tol_pred_T"]].min()) / 2,
               max(S[["tol_param", "tol_T", "tol_pred_param", "tol_pred_T"]].max()) * 2]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(r"predicted: relative shift where $E(\Delta) = \epsilon_{ID}$ (no shifted data)")
        ax.set_ylabel("measured: coverage of the main method falls below 0.5")
        ax.set_title("filled: viscosity / dispersion, open: final time", fontsize=9)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "tolerance_measured_vs_predicted.png"), dpi=150)
        plt.close()

    # 2) coverage vs relative shift, all experiments on one axis per shift type
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (pde, model), (exp, df) in curves.items():
        for ax, st in zip(axes, [exp.param, "T", "gamma"]):
            sub = df[(df.method == MAIN) & ((df.shift_type == st) | (df.dataset == "id"))]
            x0 = exp.shifts[st][0]
            c = sub.groupby(["seed", sub.shift_value.fillna(x0)]).func_cov.mean().groupby(level=1).agg(["mean", "std"])
            rel = np.abs(c.index.values / x0 - 1)
            o = np.argsort(rel)
            ax.plot(np.maximum(rel[o], 1e-3), c["mean"].values[o], marker=markers[model],
                    color=colors[pde], ms=4, label=f"{pde}-{model}")
    for ax, t in zip(axes, ["viscosity / dispersion (concept)", "final time (concept)", "roughness (covariate)"]):
        ax.set_xscale("log")
        ax.axhline(1 - cfg.ALPHA, color="k", ls="--", lw=1)
        ax.set_xlabel("relative change of the parameter (ID plotted at 1e-3)")
        ax.set_title(t)
    axes[0].set_ylabel("function-level coverage (main method)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "coverage_vs_relative_shift.png"), dpi=150)
    plt.close()
    print(f"figures -> {fig_dir}/")


if __name__ == "__main__":
    main()
