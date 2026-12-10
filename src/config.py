"""Central experiment configuration. Change settings here, not inside scripts."""

# ---------- Training distribution (in-distribution) ----------
NU0 = 0.02          # viscosity used for training
GAMMA0 = 2.0        # GRF smoothness exponent for training ICs
T0 = 1.0            # final time used for training
SIGMA = 25.0        # GRF amplitude at GAMMA0: a ~ N(0, SIGMA^2 (-Lap + TAU^2 I)^(-GAMMA))
                    # for other gamma, sigma is rescaled so the field variance stays the same
                    # (gamma then changes roughness only, not amplitude): see solver.sigma_for_gamma
TAU = 5.0

N_GRID = 256        # resolution seen by the FNO
N_FINE = 512        # resolution of the numerical solver (downsampled to N_GRID)

# ---------- Shift levels (first value = in-distribution) ----------
SHIFTS = {
    "nu":    [0.02, 0.0198, 0.0195, 0.019, 0.018, 0.015, 0.01, 0.005, 0.003],       # concept shift (operator changes)
    "gamma": [2.0, 1.95, 1.9, 1.8, 1.65, 1.5, 1.3],          # covariate shift (input dist. changes)
    "T":     [1.0, 1.005, 1.01, 1.02, 1.05, 1.15, 1.5, 2.0],                 # concept shift (operator changes)
}

# ---------- Dataset sizes ----------
SIZES = {
    "full":  dict(train=1000, cal=500, test=1000, shift_test=500, clf=2000),
    "small": dict(train=200,  cal=200, test=200,  shift_test=100, clf=400),
}

# ---------- Model / training ----------
FNO = dict(modes=16, width=64, n_layers=4)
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
