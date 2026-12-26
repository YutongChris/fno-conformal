"""Aggregation and plotting helpers used by the notebooks."""
import numpy as np
import pandas as pd


METRICS = ["func_cov", "point_cov", "width", "interval_score", "rel_l2", "frac_inf"]


def add_id_to_curves(df, exp):
    """Duplicate the in-distribution rows into every shift type, so each coverage-vs-shift
    curve starts at the training setting."""
    id_rows = df[df.dataset == "id"]
    parts = [df[df.dataset != "id"]]
    for st, values in exp.shifts.items():
        r = id_rows.copy()
        r["shift_type"] = st
        r["shift_value"] = values[0]
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def seed_summary(df, by, metrics=METRICS):
    """Average over the calibration re-splits within each seed, then report
    mean and std ACROSS seeds (the honest between-run variability)."""
    metrics = [m for m in metrics if m in df.columns]
    per_seed = df.groupby(by + ["seed"])[metrics].mean().reset_index()
    agg = per_seed.groupby(by)[metrics].agg(["mean", "std"])
    return agg


def fmt_mean_std(agg, digits=3):
    """Turn a (mean, std) MultiIndex table into 'mean ± std' strings (significant digits,
    so small widths/errors such as 1.2e-3 are not rounded to 0.001 ± 0.000)."""
    out = pd.DataFrame(index=agg.index)
    for m in agg.columns.levels[0]:
        if (m, "mean") in agg.columns:
            mu, sd = agg[(m, "mean")], agg[(m, "std")].fillna(0)
            out[m] = [f"{a:.{digits}g} ± {b:.2g}" if np.isfinite(a) else "inf"
                      for a, b in zip(mu, sd)]
    return out


def plot_vs_shift(ax, df, exp, shift_type, metric, methods, labels=None):
    """One line per method, error band = ±1 std across seeds."""
    sub = df[df.shift_type == shift_type]
    agg = seed_summary(sub, ["method", "shift_value"], [metric])
    for m in methods:
        if m not in agg.index.get_level_values(0):
            continue
        a = agg.loc[m].sort_index()
        x, mu, sd = a.index.values, a[(metric, "mean")].values, a[(metric, "std")].fillna(0).values
        ax.plot(x, mu, marker="o", ms=3, label=(labels or {}).get(m, m))
        ax.fill_between(x, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel(exp.shift_label(shift_type))
    ax.axvline(exp.shifts[shift_type][0], color="gray", ls=":", lw=1)
    if shift_type in ("nu", "gamma"):
        ax.invert_xaxis()  # left = training setting, right = stronger shift


def tolerance(df, exp, shift_type, method="cp_ens_std", level=0.5):
    """Relative change of the shifted parameter at which function-level coverage first falls
    below `level` (linear interpolation of the seed-mean curve), per seed.
    Returns a Series indexed by seed; NaN if coverage never falls below `level`."""
    sub = df[(df.method == method) & ((df.shift_type == shift_type) | (df.dataset == "id"))]
    x0 = exp.shifts[shift_type][0]
    out = {}
    for seed, g in sub.groupby("seed"):
        cov = g.groupby(g.shift_value.fillna(x0)).func_cov.mean()
        rel = np.abs(cov.index.values / x0 - 1)
        order = np.argsort(rel)
        rel, c = rel[order], cov.values[order]
        below = np.nonzero(c < level)[0]
        if len(below) == 0 or below[0] == 0:
            out[seed] = np.nan
            continue
        i = below[0]
        out[seed] = float(np.interp(level, [c[i], c[i - 1]], [rel[i], rel[i - 1]]))
    return pd.Series(out, name=f"tol_{shift_type}")
