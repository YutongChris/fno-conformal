"""Split / pointwise / weighted conformal prediction for function-valued outputs. Pure numpy.

Notation: residual r = u - pred, spread sigma(x) > 0, alpha = miscoverage level.

Function-level (simultaneous) band:
    score s_i = max_x |r_i(x)| / sigma_i(x)
    q = ceil((n+1)(1-alpha))-th smallest calibration score
    band: |v(x) - pred(x)| <= q sigma(x) for all x
    -> P(entire test field inside band) >= 1 - alpha under exchangeability.

Pointwise band: a separate quantile q(x) for each grid point. Each point is covered with
probability >= 1-alpha, but the whole field is covered much less often.

Weighted (covariate-shift) band (Tibshirani et al., 2019): calibration point i gets weight
w(a_i) = d mu_test / d mu_train (a_i); the quantile is taken from the weighted distribution
    sum_i p_i delta_{s_i} + p_test delta_{+inf},   p_i = w_i / (sum_j w_j + w_test).
"""
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Scores and quantiles
# ---------------------------------------------------------------------------
def function_scores(u, pred, sigma):
    """s_i = max_x |u_i(x) - pred_i(x)| / sigma_i(x). Shapes (n, N) -> (n,)."""
    return np.max(np.abs(u - pred) / sigma, axis=-1)


def conformal_quantile(scores, alpha):
    """Finite-sample-corrected split-conformal quantile. Returns +inf if n is too small."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def pointwise_quantiles(u, pred, sigma, alpha):
    """One conformal quantile per grid point. (n, N) -> (N,)."""
    s = np.abs(u - pred) / sigma
    n = s.shape[0]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.full(s.shape[1], np.inf)
    return np.sort(s, axis=0)[k - 1]


def weighted_quantiles(cal_scores, logw_cal, logw_test, alpha):
    """Weighted conformal quantile for each test point. Returns (n_test,), may contain +inf.

    Works in log space: cal weights are normalized by their own max, so they never all
    underflow; a test weight that overflows correctly yields an infinite band.
    """
    order = np.argsort(cal_scores)
    s_sorted = cal_scores[order]
    c = np.max(logw_cal)
    w_sorted = np.exp(logw_cal[order] - c)
    cw = np.cumsum(w_sorted)
    W = cw[-1]
    with np.errstate(over="ignore"):
        w_test = np.exp(logw_test - c)
    thresh = (1 - alpha) * (W + w_test)
    idx = np.searchsorted(cw, thresh, side="left")
    q = np.full(len(logw_test), np.inf)
    ok = idx < len(s_sorted)
    q[ok] = s_sorted[idx[ok]]
    return q


def effective_sample_size(logw):
    """Kish ESS = (sum w)^2 / sum w^2 of the calibration weights."""
    w = np.exp(logw - np.max(logw))
    return w.sum() ** 2 / (w ** 2).sum()


def gaussian_halfwidth(std, alpha):
    """Heuristic pointwise band pred +/- z_{1-alpha/2} std (no calibration)."""
    return norm.ppf(1 - alpha / 2) * std


# ---------------------------------------------------------------------------
# Metrics for a band pred +/- halfwidth
# ---------------------------------------------------------------------------
def band_metrics(u, pred, halfwidth, alpha):
    """halfwidth: (n, N) array (may contain inf for samples with an infinite band)."""
    err = np.abs(u - pred)
    inside = err <= halfwidth
    finite = np.all(np.isfinite(halfwidth), axis=1)
    out = dict(
        func_cov=float(np.all(inside, axis=1).mean()),
        point_cov=float(inside.mean()),
        frac_inf=float(1 - finite.mean()),
        rel_l2=float((np.linalg.norm(u - pred, axis=1) / np.linalg.norm(u, axis=1)).mean()),
    )
    if finite.any():
        hw = halfwidth[finite]
        out["width"] = float((2 * hw).mean())
        out["interval_score"] = float(
            (2 * hw + (2 / alpha) * np.maximum(err[finite] - hw, 0)).mean())
    else:
        out["width"] = np.inf
        out["interval_score"] = np.inf
    return out


# ---------------------------------------------------------------------------
# Density-ratio estimation with a probabilistic classifier
# ---------------------------------------------------------------------------
def spectral_features(a):
    """|z_k|^2 for k = 1..N/2-1. The true GRF log density ratio is linear in these,
    so logistic regression on them is a correctly specified model."""
    N = a.shape[-1]
    z = (2.0 / N) * np.fft.rfft(a, axis=-1)[:, 1:N // 2]
    return np.abs(z) ** 2


def fit_density_ratio(a_src, a_tgt, features="spectral", C=1.0):
    """Train a classifier src (0) vs tgt (1). Returns a function a -> log w(a).

    log w(a) = logit P(tgt | a) + log(n_src / n_tgt)
    features: "spectral" (correctly specified) or "raw" (grid values, misspecified ablation).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feat = spectral_features if features == "spectral" else (lambda a: a)
    X = np.concatenate([feat(a_src), feat(a_tgt)])
    y = np.concatenate([np.zeros(len(a_src)), np.ones(len(a_tgt))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    clf.fit(X, y)
    offset = np.log(len(a_src) / len(a_tgt))

    def logw(a):
        return clf.decision_function(feat(a)) + offset

    return logw
