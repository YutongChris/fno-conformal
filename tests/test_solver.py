"""Solver checks against known answers.

Run:  python tests/test_solver.py      (or: pytest tests/)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg
from src.experiment import Experiment
from src.solver import sample_ics, solve


def test_kdv_soliton():
    """u_t + u u_x + d u_xxx = 0 has the travelling soliton u = 3c sech^2(sqrt(c/d)/2 (x - ct))."""
    d, c, N = 1e-4, 0.5, 512
    x = np.arange(N) / N

    def exact(t):
        xi = ((x - 0.3 - c * t + 0.5) % 1) - 0.5
        return 3 * c / np.cosh(np.sqrt(c / d) / 2 * xi) ** 2

    p = cfg.PDES["kdv"]["solver"]
    u = solve(exact(0)[None], "kdv", d, 0.5, **p)[0]
    err = np.abs(u - exact(0.5)).max() / (3 * c)
    print(f"KdV soliton: max relative error {err:.1e}")
    assert err < 1e-6


def test_kdv_conserves_l2_and_converges():
    exp = Experiment("kdv", "base", "small")
    rng = np.random.default_rng(0)
    a = sample_ics(exp, 4, 1.3, rng, n_out=exp.n_fine)       # roughest IC of the shift grid
    T = max(exp.shifts["T"])                                  # longest horizon
    u = solve(a, "kdv", exp.shifts["delta"][0], T, **exp.solver)
    ratio = np.linalg.norm(u, axis=1) / np.linalg.norm(a, axis=1)
    p = dict(exp.solver, max_dt=exp.solver["max_dt"] / 2)
    u2 = solve(a, "kdv", exp.shifts["delta"][0], T, **p)
    err = np.abs(u - u2).max() / np.abs(u2).max()
    print(f"KdV: L2 ratio {ratio.min():.6f}-{ratio.max():.6f}, step-halving difference {err:.1e}")
    assert np.allclose(ratio, 1, atol=1e-4)
    assert err < 1e-4


def test_burgers_grid_convergence():
    exp = Experiment("burgers", "base", "small")
    nu = exp.shifts["nu"][-1]  # sharpest shock of the shift grid
    rng = np.random.default_rng(0)
    a = sample_ics(exp, 4, exp.gamma0, rng, n_out=exp.n_fine)
    A = np.fft.rfft(a, axis=-1)
    a2 = np.fft.irfft(A * 2, n=2 * exp.n_fine, axis=-1)  # same field on a 2x finer grid
    u = solve(a, "burgers", nu, 1.0, **exp.solver)
    u2 = solve(a2, "burgers", nu, 1.0, **exp.solver)[:, ::2]
    err = np.abs(u - u2).max() / np.abs(u2).max()
    print(f"Burgers nu={nu}: grid-doubling difference {err:.1e}")
    assert err < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  PASS {name}\n")
