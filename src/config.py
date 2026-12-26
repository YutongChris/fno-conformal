"""Central experiment configuration. Change settings here, not inside scripts.

An experiment is a (PDE, model size) pair, selected on the command line with
--pde {burgers, kdv} and --model {small, base, large}. See src/experiment.py.
"""

# ---------- Shared input distribution ----------
# Initial conditions: a ~ N(0, SIGMA^2 (-Lap + TAU^2 I)^(-gamma)) on [0, 1), zero mean.
# For gamma != gamma0, sigma is rescaled so that the field variance is unchanged
# (gamma then changes roughness only, not amplitude): see solver.sigma_for_gamma.
SIGMA = 25.0
TAU = 5.0
N_GRID = 256        # resolution seen by the FNO

# Relative shift grids, shared by both PDEs so that tolerances are comparable.
GAMMA_SHIFTS = [2.0, 1.95, 1.9, 1.8, 1.65, 1.5, 1.3]              # covariate shift
T_SHIFTS = [1.0, 1.005, 1.01, 1.02, 1.05, 1.15, 1.5, 2.0]          # concept shift (x T0)
T_FINE = [1.001, 1.0025]                                            # extra levels below 0.5% (x T0)


def scaled(values, T0):
    """T grid for a PDE with training horizon T0 (rounded so file names stay short)."""
    return [round(T0 * m, 10) for m in values]

# ---------- PDEs ----------
# param: name of the physical coefficient that is NOT an FNO input (concept shift)
# ic_modes: number of Fourier modes in the initial condition
# shifts: the original grids (generated first, in this order, so the original Burgers data are
#         reproduced bit-identically)
# fine_shifts: extra concept-shift levels below 1%, where coverage actually breaks; generated
#         afterwards from a separate random stream, so adding them changes no existing file
PDES = {
    # u_t + u u_x = nu u_xx  (dissipative)
    "burgers": dict(
        param="nu", gamma0=2.0, T0=1.0, ic_modes=N_GRID // 2 - 1, n_fine=512,
        solver=dict(cfl=1.0, max_dt=2e-3, safety=1.0),
        shifts={
            "nu": [0.02, 0.0198, 0.0195, 0.019, 0.018, 0.015, 0.01, 0.005, 0.003],
            "gamma": GAMMA_SHIFTS,
            "T": T_SHIFTS,
        },
        fine_shifts={"nu": [0.01998, 0.01995, 0.0199], "T": T_FINE},
    ),
    # u_t + u u_x + delta u_xxx = 0  (dispersive, conservative)
    # T0 = 0.2: at T = 1 many solitons form and collide, and the map a -> u has no learnable
    # structure left (a per-Fourier-mode linear fit has relative error 0.99; a 20-epoch FNO 0.92).
    # At T = 0.2 the linear fit has error ~0.5, comparable to Burgers at T = 1 (0.40).
    # The ICs are band-limited to 32 modes: with more modes the fastest dispersive modes rotate
    # tens of times per step and ETDRK4 loses its order (checked against an exact soliton and by
    # step halving; with 32 modes the solver error is < 1e-5 for every shift).
    # delta is shifted upward (more dispersion) so that every shifted solution stays resolved.
    "kdv": dict(
        param="delta", gamma0=2.0, T0=0.2, ic_modes=32, n_fine=512,
        solver=dict(cfl=0.3, max_dt=2e-4, safety=3.0),
        shifts={
            "delta": [1e-4, 1.01e-4, 1.025e-4, 1.05e-4, 1.1e-4, 1.25e-4, 1.5e-4, 2e-4, 3e-4],
            "gamma": GAMMA_SHIFTS,
            "T": scaled(T_SHIFTS, 0.2),
        },
        fine_shifts={"delta": [1.001e-4, 1.0025e-4, 1.005e-4], "T": scaled(T_FINE, 0.2)},
    ),
}

# ---------- FNO sizes ----------
# mcd: also train the MC-dropout model (only for the base size, to save GPU time)
MODELS = {
    "small": dict(modes=8, width=32, n_layers=4, mcd=False),
    "base": dict(modes=16, width=64, n_layers=4, mcd=True),
    "large": dict(modes=32, width=96, n_layers=4, mcd=False),
}

# ---------- Dataset sizes ----------
SIZES = {
    "full":  dict(train=1000, cal=500, test=1000, shift_test=500, clf=2000),
    "small": dict(train=200,  cal=200, test=200,  shift_test=100, clf=400),
}

# ---------- Training ----------
TRAIN = {
    "full":  dict(epochs=500, batch_size=20, lr=1e-3, weight_decay=1e-4),
    "small": dict(epochs=20,  batch_size=20, lr=1e-3, weight_decay=1e-4),
}
N_ENSEMBLE = 5
DROPOUT_P = 0.1
MC_SAMPLES = 50
SEEDS = [0, 1, 2]

# ---------- Conformal evaluation ----------
ALPHA = 0.1
N_REPS = 100        # random calibration/test re-splits per trained seed
EPS_FLOOR = 1e-6    # floor on sigma(x) in the normalized score (ablation target)
