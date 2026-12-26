"""Sanity checks for the conformal code on synthetic problems with known answers.

Run:  python tests/test_conformal.py      (or: pytest tests/)
If any of these fail, do NOT trust results on the real problem.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.conformal import (band_metrics, conformal_quantile, effective_sample_size,
                           fit_density_ratio, function_scores, pointwise_quantiles,
                           weighted_quantiles)
from src.solver import grf_log_density_ratio, sample_grf

ALPHA = 0.1


def _fields(rng, n, N=64):
    """Heteroscedastic correlated noise fields; sigma is the true pointwise scale."""
    x = np.linspace(0, 1, N, endpoint=False)
    sigma = 0.5 + np.sin(2 * np.pi * x) ** 2
    base = rng.standard_normal((n, N))
    smooth = np.real(np.fft.ifft(np.fft.fft(base) * (np.abs(np.fft.fftfreq(N, 1 / N)) < 6)))
    smooth /= smooth.std()
    return smooth * sigma, np.broadcast_to(sigma, (n, N))


def test_split_function_level_coverage():
    rng = np.random.default_rng(0)
    n_cal, n_test, reps = 200, 500, 300
    covs = []
    for _ in range(reps):
        u, sig = _fields(rng, n_cal + n_test)
        pred = np.zeros_like(u)
        q = conformal_quantile(function_scores(u[:n_cal], pred[:n_cal], sig[:n_cal]), ALPHA)
        m = band_metrics(u[n_cal:], pred[n_cal:], q * sig[n_cal:], ALPHA)
        covs.append(m["func_cov"])
    mean = np.mean(covs)
    # theory: 1-alpha <= E[coverage] <= 1-alpha + 1/(n+1); allow Monte Carlo error
    print(f"split CP function-level coverage: {mean:.4f}  (target [{1-ALPHA:.3f}, {1-ALPHA+1/(n_cal+1):.3f}])")
    assert 1 - ALPHA - 0.01 <= mean <= 1 - ALPHA + 1 / (n_cal + 1) + 0.01


def test_pointwise_vs_function_level():
    rng = np.random.default_rng(1)
    u, sig = _fields(rng, 2000)
    pred = np.zeros_like(u)
    qx = pointwise_quantiles(u[:1000], pred[:1000], sig[:1000], ALPHA)
    m = band_metrics(u[1000:], pred[1000:], qx * sig[1000:], ALPHA)
    print(f"pointwise band: point_cov={m['point_cov']:.3f}  func_cov={m['func_cov']:.3f}")
    assert m["point_cov"] >= 1 - ALPHA - 0.02
    assert m["func_cov"] < 1 - ALPHA - 0.1  # simultaneous coverage is much lower


def test_weighted_cp_covariate_shift():
    """Scalar covariate x, y | x ~ N(0, (0.2 + x^2)). Source x~N(0,1), target x~N(1,1).
    Exact log ratio: log N(x;1,1) - log N(x;0,1) = x - 1/2."""
    rng = np.random.default_rng(2)
    n_cal, n_test, reps = 300, 300, 200
    cov_w, cov_u = [], []
    for _ in range(reps):
        xc = rng.standard_normal(n_cal)
        xt = rng.standard_normal(n_test) + 1
        sc = np.abs(rng.standard_normal(n_cal) * np.sqrt(0.2 + xc ** 2))
        st = np.abs(rng.standard_normal(n_test) * np.sqrt(0.2 + xt ** 2))
        qw = weighted_quantiles(sc, xc - 0.5, xt - 0.5, ALPHA)
        cov_w.append(np.mean(st <= qw))
        cov_u.append(np.mean(st <= conformal_quantile(sc, ALPHA)))
    print(f"covariate shift: weighted CP {np.mean(cov_w):.3f}, unweighted CP {np.mean(cov_u):.3f}")
    assert abs(np.mean(cov_w) - (1 - ALPHA)) < 0.02
    assert np.mean(cov_u) < 1 - ALPHA - 0.03


def test_weighted_equals_split_when_weights_constant():
    rng = np.random.default_rng(3)
    s = rng.exponential(size=199)
    qw = weighted_quantiles(s, np.zeros(199), np.zeros(5), ALPHA)
    assert np.allclose(qw, conformal_quantile(s, ALPHA))


def test_grf_density_ratio():
    """The closed-form GRF log density ratio equals a direct Gaussian log-pdf computation,
    and a fitted classifier recovers it.

    (A Monte Carlo check like E_src[w] = 1 is useless here: when the target is rougher,
    w has infinite variance under the source for high modes, s_tgt^2 > 2 s_src^2.
    This heavy tail is exactly why weighted CP's effective sample size collapses.)
    """
    from scipy.stats import norm
    from src.solver import fourier_coeffs, grf_std
    rng = np.random.default_rng(4)
    from src.solver import sigma_for_gamma
    g0, g1, K = 2.0, 1.7, 8
    sig1 = sigma_for_gamma(g1, 2.0, cfg.SIGMA, cfg.TAU, n_modes=127)
    a_src = sample_grf(20000, 64, K, g0, cfg.SIGMA, cfg.TAU, rng)
    a_tgt = sample_grf(20000, 64, K, g1, sig1, cfg.TAU, rng)
    lw_src = grf_log_density_ratio(a_src, g0, g1, cfg.SIGMA, sig1, cfg.TAU, n_modes=K)

    z = fourier_coeffs(a_src[:50])[:, :K]
    k = np.arange(1, K + 1)
    s0, s1 = grf_std(k, g0, cfg.SIGMA, cfg.TAU), grf_std(k, g1, sig1, cfg.TAU)
    ref = sum(norm.logpdf(part, 0, s1) - norm.logpdf(part, 0, s0) for part in (z.real, z.imag)).sum(1)
    assert np.allclose(ref, lw_src[:50])
    print(f"closed-form log ratio matches scipy; ESS/n of source weights = "
          f"{effective_sample_size(lw_src) / len(lw_src):.4f}")

    logw_hat = fit_density_ratio(a_src[:10000], a_tgt[:10000])
    corr = np.corrcoef(lw_src[10000:], logw_hat(a_src[10000:]))[0, 1]
    print(f"corr(oracle log w, classifier log w) = {corr:.3f}")
    assert corr > 0.9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  PASS {name}\n")
