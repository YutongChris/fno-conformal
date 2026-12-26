"""Gaussian random field sampling and pseudo-spectral solvers for Burgers and KdV.

Burgers (dissipative):  u_t + u u_x = nu u_xx
KdV (dispersive):       u_t + u u_x + delta u_xxx = 0
Both on the periodic domain [0, 1), with u(x, 0) = a(x).

Initial conditions:  a ~ N(0, sigma^2 (-Lap + tau^2 I)^(-gamma)), zero mean.
In the Fourier basis this means independent coefficients
    a(x) = sum_{k=1}^{K} s_k (xi_k cos(2 pi k x) + eta_k sin(2 pi k x)),
    s_k = sigma * ((2 pi k)^2 + tau^2)^(-gamma/2),  xi_k, eta_k ~ N(0,1).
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


def sigma_for_gamma(gamma, gamma0, sigma0, tau, n_modes):
    """Amplitude that gives the same total field variance sum_k s_k^2 (over n_modes modes) as
    (sigma0, gamma0), so that changing gamma changes only the roughness, not the amplitude."""
    k = np.arange(1, n_modes + 1)
    v0 = (grf_std(k, gamma0, sigma0, tau) ** 2).sum()
    v1 = (grf_std(k, gamma, 1.0, tau) ** 2).sum()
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
    n_modes truncates the sum to the first n_modes modes. Pass the number of modes the fields
    actually contain (beyond it both measures put all mass at z = 0).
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


def weight_second_moment(gamma_src, gamma_tgt, sigma_src, sigma_tgt, tau, n_modes):
    """Proposition 1: E_src[w^2] = prod_k 1 / (r_k^2 (2 - r_k^2)), r_k = s_tgt,k / s_src,k;
    infinite as soon as some r_k^2 >= 2. Returns (log10 E[w^2], first k with r_k^2 >= 2 or None)."""
    k = np.arange(1, n_modes + 1)
    r2 = (grf_std(k, gamma_tgt, sigma_tgt, tau) / grf_std(k, gamma_src, sigma_src, tau)) ** 2
    bad = np.nonzero(r2 >= 2)[0]
    if len(bad):
        return np.inf, int(k[bad[0]])
    return float(-np.sum(np.log10(r2 * (2 - r2)))), None


# ---------------------------------------------------------------------------
# ETDRK4 (Kassam & Trefethen, SIAM J. Sci. Comput. 2005)
# ---------------------------------------------------------------------------
def _etdrk4_coeffs(L, dt, M=32):
    """phi-function coefficients by contour integrals around each dt*L.

    For real L (Burgers) the upper half circle plus the real part suffices (Kassam & Trefethen).
    For complex L (KdV: purely imaginary) that symmetry does not hold, and the full circle is used.
    """
    real = np.isrealobj(L)
    if real:
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    else:
        r = np.exp(2j * np.pi * (np.arange(1, 2 * M + 1) - 0.5) / (2 * M))
    LR = dt * L[:, None] + r[None, :]
    E = np.exp(dt * L)
    E2 = np.exp(dt * L / 2)
    mean = (lambda f: np.real(np.mean(f, axis=1))) if real else (lambda f: np.mean(f, axis=1))
    Q = dt * mean((np.exp(LR / 2) - 1) / LR)
    f1 = dt * mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3)
    f2 = dt * mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3)
    f3 = dt * mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3)
    return E, E2, Q, f1, f2, f3


def linear_operator(pde, param, k):
    """Fourier symbol of the linear part (u_t = L u + N(u))."""
    if pde == "burgers":
        return -param * k ** 2                  # nu u_xx
    if pde == "kdv":
        return 1j * param * k ** 3              # -delta u_xxx, since (ik)^3 = -i k^3
    raise ValueError(pde)


def solve(a, pde, param, T, cfl=1.0, max_dt=2e-3, safety=1.0):
    """Solve a batch of initial conditions a (n, N) up to time T; returns u(., T) (n, N).

    Time step: dt = min(max_dt, cfl / (N * safety * max|a|)). For Burgers max|u(t)| <= max|a|
    (maximum principle, safety = 1); KdV solitons grow above max|a|, hence safety > 1.
    """
    a = np.atleast_2d(a)
    N = a.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(N, d=1.0 / N)
    L = linear_operator(pde, param, k)
    dealias = (np.arange(N // 2 + 1) < N / 3).astype(float)  # 2/3 rule

    def nonlin(v):  # -(u^2/2)_x
        u = np.fft.irfft(v, n=N, axis=-1)
        return -0.5j * k * np.fft.rfft(u * u, axis=-1) * dealias

    umax = max(np.abs(a).max(), 1e-8)
    dt = min(max_dt, cfl * (1.0 / N) / (safety * umax))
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


def solve_burgers(a, nu, T, cfl=1.0, max_dt=2e-3):
    """Backward-compatible wrapper."""
    return solve(a, "burgers", nu, T, cfl=cfl, max_dt=max_dt)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def ic_sigma(exp, gamma):
    return sigma_for_gamma(gamma, exp.gamma0, exp.sigma, exp.tau, exp.ic_modes)


def sample_ics(exp, n, gamma, rng, n_out=None):
    return sample_grf(n, n_out or exp.n_grid, exp.ic_modes, gamma, ic_sigma(exp, gamma), exp.tau, rng)


def generate_pairs(exp, n, param, gamma, T, rng, batch=250):
    """Sample ICs, solve on the fine grid, return (a, u) on the coarse grid, float32."""
    stride = exp.n_fine // exp.n_grid
    A, U = [], []
    for i in range(0, n, batch):
        m = min(batch, n - i)
        a_fine = sample_ics(exp, m, gamma, rng, n_out=exp.n_fine)
        u_fine = solve(a_fine, exp.pde, param, T, **exp.solver)
        A.append(a_fine[:, ::stride])
        U.append(u_fine[:, ::stride])
    return np.concatenate(A).astype(np.float32), np.concatenate(U).astype(np.float32)
