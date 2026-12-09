"""Gaussian random field sampling and a pseudo-spectral Burgers solver.

PDE (periodic on [0,1)):  u_t + u u_x = nu u_xx,  u(x,0) = a(x)

Initial conditions:  a ~ N(0, SIGMA^2 (-Lap + TAU^2 I)^(-gamma)), zero mean.
In the Fourier basis this means independent coefficients
    a(x) = sum_{k>=1} s_k (xi_k cos(2 pi k x) + eta_k sin(2 pi k x)),
    s_k = SIGMA * ((2 pi k)^2 + TAU^2)^(-gamma/2),  xi_k, eta_k ~ N(0,1).
Because the covariance is diagonal in this basis, the density ratio between two
values of gamma is available in closed form (used as "oracle" weights for
weighted conformal prediction).
"""
import numpy as np


# ---------------------------------------------------------------------------
# Gaussian random field
# ---------------------------------------------------------------------------
def grf_std(k, gamma, sigma, tau):
    return sigma * ((2 * np.pi * k) ** 2 + tau ** 2) ** (-gamma / 2)


def sigma_for_gamma(gamma, cfg, n_modes=None):
    """Amplitude that gives the same total field variance sum_k s_k^2 as (cfg.SIGMA, cfg.GAMMA0),
    so that changing gamma changes only the roughness, not the amplitude."""
    k = np.arange(1, (n_modes or cfg.N_GRID // 2 - 1) + 1)
    v0 = (grf_std(k, cfg.GAMMA0, cfg.SIGMA, cfg.TAU) ** 2).sum()
    v1 = (grf_std(k, gamma, 1.0, cfg.TAU) ** 2).sum()
    return float(np.sqrt(v0 / v1))


def sample_grf(n, n_out, n_modes, gamma, sigma, tau, rng):
    """Sample n fields on an n_out-point grid using Fourier modes k = 1..n_modes."""
    k = np.arange(1, n_modes + 1)
    s = grf_std(k, gamma, sigma, tau)
    xi = rng.standard_normal((n, n_modes))
    eta = rng.standard_normal((n, n_modes))
    A = np.zeros((n, n_out // 2 + 1), dtype=np.complex128)
    A[:, 1:n_modes + 1] = (n_out / 2) * s * (xi - 1j * eta)
    return np.fft.irfft(A, n=n_out, axis=-1)


def fourier_coeffs(a):
    """Recover z_k = s_k (xi_k - i eta_k), k = 1..N/2-1, from fields a of shape (n, N)."""
    N = a.shape[-1]
    return (2.0 / N) * np.fft.rfft(a, axis=-1)[:, 1:N // 2]


def grf_log_density_ratio(a, gamma_src, gamma_tgt, sigma_src, sigma_tgt, tau, n_modes=None):
    """log( d mu_tgt / d mu_src )(a) for two zero-mean GRFs N(0, sigma^2 (-Lap + tau^2 I)^(-gamma)).

    Each mode k contributes a 2D Gaussian with variance s_k^2 per component:
        log N(z; s_tgt^2) - log N(z; s_src^2)
          = -|z|^2/2 (1/s_tgt^2 - 1/s_src^2) - 2 log(s_tgt / s_src)
    n_modes truncates the sum (ablation: the full sum becomes extreme as the
    resolution grows, because the two infinite-dimensional measures are
    mutually singular).
    """
    z = fourier_coeffs(a)
    if n_modes is not None:
        z = z[:, :n_modes]
    k = np.arange(1, z.shape[1] + 1)
    s_src = grf_std(k, gamma_src, sigma_src, tau)
    s_tgt = grf_std(k, gamma_tgt, sigma_tgt, tau)
    absz2 = np.abs(z) ** 2
    term = -0.5 * absz2 * (1 / s_tgt ** 2 - 1 / s_src ** 2) - 2 * np.log(s_tgt / s_src)
    return term.sum(axis=1)


# ---------------------------------------------------------------------------
# Burgers solver: Fourier pseudo-spectral in space, ETDRK4 in time
# (Kassam & Trefethen, SIAM J. Sci. Comput. 2005)
# ---------------------------------------------------------------------------
def _etdrk4_coeffs(L, dt, M=32):
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L[:, None] + r[None, :]
    E = np.exp(dt * L)
    E2 = np.exp(dt * L / 2)
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))
    return E, E2, Q, f1, f2, f3


def solve_burgers(a, nu, T, cfl=1.0, max_dt=2e-3):
    """Solve Burgers for a batch of initial conditions a (n, N). Returns u(., T) (n, N)."""
    a = np.atleast_2d(a)
    N = a.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(N, d=1.0 / N)
    L = -nu * k ** 2
    dealias = (np.arange(N // 2 + 1) < N / 3).astype(float)  # 2/3 rule

    def nonlin(v):
        u = np.fft.irfft(v, n=N, axis=-1)
        return -0.5j * k * np.fft.rfft(u * u, axis=-1) * dealias

    umax = max(np.abs(a).max(), 1e-8)  # max principle: |u(t)| <= max|a|
    dt = min(max_dt, cfl * (1.0 / N) / umax)
    n_steps = int(np.ceil(T / dt))
    dt = T / n_steps
    E, E2, Q, f1, f2, f3 = _etdrk4_coeffs(L, dt)

    v = np.fft.rfft(a, axis=-1)
    for _ in range(n_steps):
        Nv = nonlin(v)
        a_ = E2 * v + Q * Nv
        Na = nonlin(a_)
        b_ = E2 * v + Q * Na
        Nb = nonlin(b_)
        c_ = E2 * a_ + Q * (2 * Nb - Nv)
        Nc = nonlin(c_)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
    return np.fft.irfft(v, n=N, axis=-1)


def generate_pairs(n, nu, gamma, T, cfg, rng, batch=250):
    """Sample ICs, solve on the fine grid, return (a, u) on the coarse grid, float32."""
    n_grid, n_fine = cfg.N_GRID, cfg.N_FINE
    stride = n_fine // n_grid
    n_modes = n_grid // 2 - 1  # IC is exactly representable on the coarse grid
    A, U = [], []
    for i in range(0, n, batch):
        m = min(batch, n - i)
        a_fine = sample_grf(m, n_fine, n_modes, gamma, sigma_for_gamma(gamma, cfg), cfg.TAU, rng)
        u_fine = solve_burgers(a_fine, nu, T)
        A.append(a_fine[:, ::stride])
        U.append(u_fine[:, ::stride])
    return np.concatenate(A).astype(np.float32), np.concatenate(U).astype(np.float32)
