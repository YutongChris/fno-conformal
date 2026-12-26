"""One experiment = one PDE x one FNO size. Holds the settings and every path."""
import os
import re

import numpy as np

from src import config as cfg


def fmt_value(v):
    """Shift value as it appears in file names: Python's str (2.0 -> '2.0', as in the original
    Burgers runs), but never in exponent notation (regex in parse_name)."""
    s = str(float(v))
    return np.format_float_positional(float(v), trim="0") if "e" in s else s


def shift_name(shift_type, value):
    return f"shift_{shift_type}_{fmt_value(value)}"


def parse_name(name):
    """'shift_nu_0.0198' -> ('nu', 0.0198); anything else -> ('id', None)."""
    m = re.match(r"shift_(\w+?)_([\d.]+)$", name)
    return (m.group(1), float(m.group(2))) if m else ("id", None)


class Experiment:
    def __init__(self, pde="burgers", model="base", size="full", root="."):
        if pde not in cfg.PDES:
            raise ValueError(f"unknown pde {pde!r}; choose from {list(cfg.PDES)}")
        if model not in cfg.MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {list(cfg.MODELS)}")
        self.pde, self.model, self.size, self.root = pde, model, size, root
        p = cfg.PDES[pde]
        self.param = p["param"]
        self.primary_shifts = p["shifts"]
        self.fine_shifts = p.get("fine_shifts", {})
        # merged grid: training value first, then by increasing relative distance from it
        self.shifts = {}
        for st, vals in self.primary_shifts.items():
            x0 = vals[0]
            rest = sorted(set(vals[1:]) | set(self.fine_shifts.get(st, [])), key=lambda v: abs(v / x0 - 1))
            self.shifts[st] = [x0] + rest
        self.param0 = self.shifts[self.param][0]
        self.gamma0 = p["gamma0"]
        self.T0 = p["T0"]
        self.ic_modes = p["ic_modes"]
        self.n_fine = p["n_fine"]
        self.solver = p["solver"]
        self.sigma, self.tau, self.n_grid = cfg.SIGMA, cfg.TAU, cfg.N_GRID
        m = dict(cfg.MODELS[model])
        self.has_mcd = m.pop("mcd")
        self.fno = m
        self.sizes = cfg.SIZES[size]

    def __repr__(self):
        return f"Experiment({self.pde}/{self.model}/{self.size})"

    @property
    def name(self):
        return f"{self.pde}-{self.model}"

    @property
    def concept_shifts(self):
        return [self.param, "T"]

    def setting(self, shift_type=None, value=None):
        """(param, gamma, T) for a dataset."""
        par, gamma, T = self.param0, self.gamma0, self.T0
        if shift_type == self.param:
            par = value
        elif shift_type == "gamma":
            gamma = value
        elif shift_type == "T":
            T = value
        return par, gamma, T

    def shift_label(self, shift_type):
        return {"nu": r"viscosity $\nu$", "delta": r"dispersion $\delta$",
                "gamma": r"IC smoothness $\gamma$", "T": "final time $T$"}[shift_type]

    # ---- paths (data do not depend on the model size) ----
    def _p(self, *parts):
        return os.path.join(self.root, *parts)

    @property
    def data_dir(self):
        return self._p("data", self.pde, self.size)

    def ckpt_dir(self, seed):
        return self._p("checkpoints", self.pde, self.model, self.size, f"seed{seed}")

    def pred_dir(self, seed):
        return self._p("preds", self.pde, self.model, self.size, f"seed{seed}")

    @property
    def pred_root(self):
        return self._p("preds", self.pde, self.model, self.size)

    @property
    def results_dir(self):
        return self._p("results", self.pde, self.model, self.size)

    @property
    def fig_dir(self):
        return os.path.join(self.results_dir, "figs")


def add_args(parser, size_default="small"):
    parser.add_argument("--pde", default="burgers", choices=list(cfg.PDES))
    parser.add_argument("--model", default="base", choices=list(cfg.MODELS))
    parser.add_argument("--size", default=size_default, choices=list(cfg.SIZES))
    return parser
