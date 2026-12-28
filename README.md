# Conformal Uncertainty Quantification for Fourier Neural Operators under Distribution Shift

ENM 5310 Final Project. Authors: Shihan Li and Yutong (Chris) Wu.

A Fourier Neural Operator (FNO) can replace a PDE solver, but it gives one predicted field and no
indication of how wrong that prediction might be. This project adds **function-level error bands** to
an FNO surrogate of the 1D viscous Burgers' equation using split conformal prediction. A function-level
band contains the *entire* true solution with probability at least 1 − α. We then test how well these
bands hold up when the test data no longer look like the training data.

**Research question.** How does the function-level coverage of split conformal prediction degrade
under *covariate shift* (rougher initial conditions, γ) compared with *concept shift* (viscosity ν,
final time T)? How much coverage can weighted conformal prediction recover, and at what cost?

## Main findings

Target coverage is 1 − α = 0.9. All numbers are means over 3 training seeds × 100 calibration/test splits.

| Setting | Result |
|---|---|
| In distribution | Every function-level conformal method covers **0.900–0.901**; theory predicts 451/501 = 0.9002. Uncalibrated Gaussian bands from the deep ensemble cover **0.1%** of test functions. |
| Covariate shift (γ: 2 → 1.3) | Coverage falls gradually. At γ = 1.3, scaling the band by the ensemble spread keeps **0.50**, versus **0.22** for a constant-width band. |
| Concept shift (ν, T) | Coverage drops to **0** after a 2.5% change in ν or a 2% change in T. The ensemble spread depends only on the input, so it does not react. |
| Weighted conformal (γ shift) | Even with the exact likelihood ratio, **93–100%** of bands are infinite. Above a critical Fourier mode the weights have infinite variance. Truncating the ratio to a few modes gives finite bands but no better coverage than the unweighted method. |

The full write-up, with derivations, proofs and failure analysis, is in the project report.

## Repository layout

An **experiment** is a (PDE, FNO size) pair, chosen on the command line with
`--pde {burgers, kdv}` and `--model {small, base, large}` (default: `burgers`, `base`).
The original report is `burgers` / `base`.

```
src/
  config.py        All settings: PDEs and their shift grids, FNO sizes, dataset sizes,
                   training hyperparameters, alpha, number of repetitions
  experiment.py    Experiment = PDE x FNO size: settings and every path
  solver.py        Gaussian random fields, pseudo-spectral ETDRK4 solver for Burgers and KdV,
                   closed-form likelihood ratio and Proposition 1 (weight second moment)
  fno.py           1D FNO with optional dropout (for MC dropout)
  conformal.py     Split, pointwise and weighted conformal prediction, band metrics,
                   classifier-based density ratio (NumPy only)
  analysis.py      Summaries (average within each seed, then mean ± std across seeds), plots,
                   tolerance to concept shift
scripts/
  make_data.py     Datasets for one PDE (shared by all FNO sizes)
  train.py         Train one FNO (one ensemble member or the MC-dropout model)
  predict.py       Run every trained model on every dataset and save the predictions
  run_eval.py      Evaluate all uncertainty methods and ablations (CPU only)
  diagnostics.py   Per-mechanism diagnostics for every seed (spread-error correlation, error
                   location, weighted-conformal ESS vs Proposition 1)
  sensitivity.py   Model-free: how far the true solution moves per relative parameter change
  summarize.py     One row per experiment: accuracy, band width, tolerated concept shift,
                   and its model-free prediction
  migrate_layout.sh  One-time move from the original single-experiment folders
tests/
  test_solver.py     KdV soliton, KdV L2 conservation, step/grid convergence
  test_conformal.py  Conformal code on synthetic problems with known answers
  fake_preds.py      Fake predictions for debugging the evaluation step
notebooks/
  00_colab_gpu.ipynb          Train the chosen experiments on a Colab GPU (resumable via Drive)
  01_sanity_checks.ipynb      Solver, data and model checks
  02_main_results.ipynb       Tables and figures for one experiment
  03_failure_analysis.ipynb   Failure analysis for one experiment, all seeds
  04_cross_experiment.ipynb   Comparison across PDEs and FNO sizes
data/<pde>/<size>/                      datasets (not in git)
checkpoints/<pde>/<model>/<size>/seed*/ trained models (not in git)
preds/<pde>/<model>/<size>/seed*/       saved predictions (not in git)
results/<pde>/<model>/<size>/           metrics.csv, ablations.csv, diagnostics.csv, tables, figs/
results/<pde>/ess_<size>.csv            weighted-conformal ESS (model independent)
results/summary_<size>.csv, figs_<size>/  cross-experiment summary
run_all.sh         Run the whole pipeline for one experiment
```

## Quick start (local CPU, a few minutes)

```bash
pip install -r requirements.txt
bash run_all.sh small                  # Burgers, base FNO: tests -> data -> 20-epoch training -> evaluation
bash run_all.sh small kdv small        # any (size, pde, model)
jupyter notebook notebooks/            # 01-03 for one experiment (set PDE, MODEL, SIZE in the first cell), 04 across experiments
```

`small` only checks that the pipeline runs end to end. Its numbers are **not** results.

## Upgrading from the original layout

The first version stored one experiment in `data/full`, `checkpoints/full`, `preds/full`, `results/full`.
Move them once (also on Google Drive if you kept checkpoints there):

```bash
bash scripts/migrate_layout.sh
```

The refactored code regenerates the Burgers datasets **bit-identically** (checked file by file),
so the existing checkpoints, predictions and results remain valid and nothing needs retraining.
To add the new fine concept-shift levels to the existing Burgers base experiment (CPU only, no training):

```bash
python scripts/make_data.py --pde burgers --size full          # rewrites identical files + 5 new ones
for s in 0 1 2; do python scripts/predict.py --pde burgers --model base --size full --seed $s; done
python scripts/run_eval.py    --pde burgers --model base --size full --ablations
python scripts/diagnostics.py --pde burgers --model base --size full
```

## Reproducing the results (GPU)

1. Open `notebooks/00_colab_gpu.ipynb` in Colab with a T4 GPU, choose the experiments in the
   `EXPERIMENTS` cell, and run all cells. Data, checkpoints and predictions are written to Google
   Drive, so after a disconnect you simply rerun the notebook and it continues where it stopped.
2. Copy `data/`, `preds/` and the `checkpoints/**/*.json` training logs from Drive into the local
   repository and run, for each experiment:
   ```bash
   python scripts/run_eval.py    --pde kdv --model large --size full --ablations
   python scripts/diagnostics.py --pde kdv --model large --size full
   ```
   then once:
   ```bash
   python scripts/sensitivity.py --pde burgers    # model-free, ~5 min each (results are in git)
   python scripts/sensitivity.py --pde kdv
   python scripts/summarize.py --size full
   ```
3. Open the notebooks (`SIZE = "full"` is the default).

Only training and prediction need a GPU; evaluation, diagnostics and summaries run on a CPU.

## Experimental design

**Training distribution.**
- Viscosity ν₀ = 0.02, final time T₀ = 1.
- Initial conditions a ~ N(0, σ²(−Δ + τ²I)^(−γ)) with γ₀ = 2, σ = 25, τ = 5.
- The solver runs on a 512-point grid; the FNO sees the solution subsampled to N = 256 points.
- When γ changes, σ is rescaled (`sigma_for_gamma`) so the field variance stays the same.
  This way γ changes only roughness, not amplitude.

**Shifts.** Each shift changes one parameter and keeps the others at their training values.
(The extension adds finer concept-shift levels below 1%; see *Extension experiments*.)

| Shift | Values | What changes | Type | Weighted conformal applicable? |
|---|---|---|---|---|
| γ (roughness) | 1.95, 1.9, 1.8, 1.65, 1.5, 1.3 | Input distribution | Covariate shift | Yes, in principle |
| ν (viscosity) | 0.0198, 0.0195, 0.019, 0.018, 0.015, 0.01, 0.005, 0.003 | The operator itself | Concept shift | No: the input distribution is unchanged, so the true weights are all 1 |
| T (final time) | 1.005, 1.01, 1.02, 1.05, 1.15, 1.5, 2.0 | The operator itself | Concept shift | No, same reason |

ν and T are not inputs to the FNO, so changing them changes the input-to-output map rather than the inputs.

**Models.**
- FNO: 4 Fourier layers, width 64, 16 modes. Inputs are a(x) and the grid coordinate x.
- Training: Adam, learning rate 10⁻³, weight decay 10⁻⁴, cosine schedule, 500 epochs, batch size 20,
  relative L² loss.
- Deep ensemble: 5 independently initialized FNOs.
- MC dropout: one FNO with dropout p = 0.1 and 50 stochastic forward passes.
- Calibration data are never used for training or model selection.

**Uncertainty methods** (see the docstring at the top of `scripts/run_eval.py`).

| Name | Description |
|---|---|
| `ens_gauss`, `mcd_gauss` | Uncalibrated Gaussian bands, mean ± 1.645 σ |
| `cp_single` | Split conformal, one ensemble member, constant width |
| `cp_ens_const` | Split conformal, ensemble mean, constant width |
| `cp_ens_std` | **Main method.** Split conformal, ensemble mean, width scaled by the ensemble standard deviation |
| `cp_mcd_std` | Split conformal, MC-dropout mean and standard deviation |
| `cp_ens_std_pointwise` | Pointwise conformal (one quantile per grid point) |
| `wcp_oracle`, `wcp_oracle_K16`, `wcp_oracle_K4` | Weighted conformal with the exact likelihood ratio, using all modes, the first 16 modes, or the first 4 modes |
| `wcp_clf` | Weighted conformal with a likelihood ratio estimated by logistic regression |

The main nonconformity score is the function-level score max over x of |u(x) − û(x)| / σ(x). A function
is inside the band only if the band contains the whole field.

**Statistics.**
- 3 training seeds.
- Within each seed, 100 random splits of the in-distribution pool into 500 calibration and 1000 test samples.
- Metrics are first averaged within each seed; we report the mean ± std across seeds.

**Ablations** (`--ablations`).
- Calibration-set size n_cal ∈ {25, 50, 100, 200, 500}, compared with the exact Beta(k, n + 1 − k) prediction.
- Number of ensemble members.
- A floor on the ensemble spread, σ ← max(σ, c · median σ).

## Extension experiments (workshop version)

The course report studies one PDE, one FNO size, and runs the per-mechanism diagnostics on one
seed. The extension adds:

| | Purpose |
|---|---|
| **Second PDE: KdV**, u_t + u u_x + δ u_xxx = 0, δ₀ = 10⁻⁴, T₀ = 0.2 | Dispersive and conservative instead of dissipative. The concept shift changes δ (not an FNO input); the γ shifts are the same as for Burgers and the T shifts are the same *relative* steps (T₀ × 1.001, ..., T₀ × 2). δ is shifted upward by the same relative steps as ν (+1%, +2.5%, ... , ×3) so that tolerances are comparable. |
| **Three FNO sizes**: small (8 modes, width 32), base (16, 64), large (32, 96) | Tests the report's claim that a more accurate surrogate has tighter bands and therefore tolerates *less* concept shift (`summarize.py`, notebook 04). MC dropout is trained for the base size only. |
| **Fine concept-shift levels below 1%**: ν × (1 − {0.1, 0.25, 0.5}%), δ × (1 + {0.1, 0.25, 0.5}%), T ∈ {1.001, 1.0025} | In the report the main method had already lost coverage at the first level (0.008 at 1% in ν, 0.019 at 0.5% in T), so its breaking point was only bracketed, not measured. Comparing FNO sizes needs it resolved. These levels are generated from a separate random stream, so all original files stay bit-identical. |
| **Diagnostics for every seed** (`diagnostics.py`) | Spread–error rank correlation, error location relative to the steepest gradient, and q, reported as mean ± std over seeds instead of seed 0 only. |
| **Proposition 1 as a prediction** (`results/<pde>/ess_<size>.csv`) | Measured ESS of the exact weights next to n / E[w²]. |
| **Predicting the breaking point** (`sensitivity.py`, `summarize.py`) | With the solver only, E(Δ) = relative change of the true solution for a relative parameter change Δ. Predicted tolerance: the Δ with E(Δ) = ε_ID. Compared with the measured tolerance in `results/figs_full/tolerance_measured_vs_predicted.png`. |

**Why T₀ = 0.2 for KdV.** At T = 1 many solitons form and collide, and the map a ↦ u has almost no
learnable structure: the best per-Fourier-mode linear map has relative error 0.99 (Burgers at T = 1:
0.40, where the FNO then reaches 7 × 10⁻⁴), and a 20-epoch pilot FNO reached 0.92. The linear-fit
error of KdV is 0.30 at T = 0.1, 0.61 at T = 0.25 and 0.86 at T = 0.5; T₀ = 0.2 (error 0.52) puts it near the
Burgers value. **Before training all KdV models, train one base member and check its ID error**
(`00_colab_gpu.ipynb`, pilot cell).

**Why the KdV initial conditions have 32 modes.** With all 127 modes, the fastest dispersive modes
rotate tens of times per time step and ETDRK4 loses its order (first-order convergence under step
halving, while an exact soliton is reproduced to 10⁻⁹). With 32 modes the solver converges at fourth
order and its error is below 10⁻⁵ for every shift (`tests/test_solver.py`). This also gives a
falsifiable prediction from Proposition 1 (computed by `solver.weight_second_moment`):

| γ | Burgers (127 IC modes) | KdV (32 IC modes) |
|---|---|---|
| 1.95 | E[w²] ≈ 10^12.6 ≫ n | **E[w²] ≈ 11.6, predicted ESS ≈ 500/11.6 ≈ 43** |
| 1.9 | infinite (first r_k² ≥ 2 at k = 46) | finite but ≈ 10^7.9 ≫ n |
| 1.8, 1.65, 1.5, 1.3 | infinite (k = 9, 4, 3, 3) | infinite (k = 9, 4, 3, 3) |

So weighted conformal with exact weights should work for KdV at γ = 1.95 and nowhere else.

**GPU budget** (T4): about 5 h for the five new experiments (Burgers small and large, KdV small,
base and large), spread over several Colab sessions; KdV data generation takes about 10 min on CPU.

## Configuration

All settings are in `src/config.py`. After changing anything that affects data generation, delete
`data/<pde>/<size>/` so the data are regenerated.

## Requirements

Python 3, NumPy, SciPy, pandas, Matplotlib, scikit-learn, PyTorch ≥ 2.1, Jupyter
(see `requirements.txt`).

## References

- Z. Li et al., "Fourier Neural Operator for Parametric Partial Differential Equations," ICLR 2021.
- R. J. Tibshirani, R. F. Barber, E. Candès, A. Ramdas, "Conformal Prediction Under Covariate Shift," NeurIPS 2019.
- A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv:2107.07511, 2021.
- A.-K. Kassam and L. N. Trefethen, "Fourth-Order Time-Stepping for Stiff PDEs," SIAM J. Sci. Comput., 2005.
