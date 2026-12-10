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

```
src/
  config.py        All experiment settings: shift grids, dataset sizes, FNO and training
                   hyperparameters, alpha, number of repetitions
  solver.py        Gaussian random field sampling, Burgers solver (pseudo-spectral + ETDRK4),
                   closed-form likelihood ratio between random fields
  fno.py           1D FNO with optional dropout (for MC dropout)
  conformal.py     Split, pointwise and weighted conformal prediction, band metrics,
                   classifier-based density ratio (NumPy only)
  analysis.py      Summaries (average within each seed, then mean ± std across seeds) and plots
scripts/
  make_data.py     Generate training, calibration, test, shifted-test and classifier datasets
  train.py         Train one FNO (one ensemble member or the MC-dropout model)
  predict.py       Run every trained model on every dataset and save the predictions
  run_eval.py      Evaluate all uncertainty methods and ablations (CPU only)
tests/
  test_conformal.py  Checks the conformal code on synthetic problems with known answers
  fake_preds.py      Generates fake predictions for debugging the evaluation step
notebooks/
  00_colab_gpu.ipynb        Run the full experiment on a Colab GPU
  01_sanity_checks.ipynb    Solver, data and model checks
  02_main_results.ipynb     Main tables and figures
  03_failure_analysis.ipynb Failure cases under concept shift and weighted conformal
results/full/
  metrics.csv      Raw results: one row per seed, split, dataset and method
  ablations.csv    Raw ablation results
  table1_id.csv    In-distribution summary table
  table2_shift.csv Under-shift summary table
  figs/            Figures used in the report
run_all.sh         Run the whole pipeline end to end
```

## Quick start (local CPU, a few minutes)

```bash
pip install -r requirements.txt
bash run_all.sh small        # tests -> data -> training (20 epochs) -> predictions -> evaluation
jupyter notebook notebooks/  # open 01, 02, 03 in order
```

`small` only checks that the pipeline runs end to end. Its numbers are **not** the reported results.

## Reproducing the full results (GPU)

1. Open `notebooks/00_colab_gpu.ipynb` in Google Colab, select a T4 GPU runtime, and run all cells.
   (The repository URL is already set in the second cell; change it only if you use a fork.)
   This generates the `full` data and trains 3 seeds × (5 ensemble members + 1 MC-dropout model) = 18 FNOs.
   It then saves all predictions.
2. Download `preds_full.zip`, unzip it in the repository root, and run:
   ```bash
   python scripts/run_eval.py --size full --ablations
   ```
3. Open the notebooks. `02` and `03` already use `SIZE = "full"`; in `01`, change `SIZE` in the first cell from `"small"` to `"full"` if you want the full-size checks.

Only training needs a GPU. Predictions are saved to disk, so evaluation and new ablations run on a CPU.
The scripts skip checkpoints that already exist. Colab erases its local disk when a session ends, so to be able to
resume after a disconnect, uncomment the two Google Drive lines in the third cell before training: checkpoints are
then saved to Drive, and rerunning the notebook continues where it stopped. Without them, a disconnect means
training starts again from the beginning.

To skip retraining entirely, the raw results used in the report are already in `results/full/`.

## Experimental design

**Training distribution.**
- Viscosity ν₀ = 0.02, final time T₀ = 1.
- Initial conditions a ~ N(0, σ²(−Δ + τ²I)^(−γ)) with γ₀ = 2, σ = 25, τ = 5.
- The solver runs on a 512-point grid; the FNO sees the solution subsampled to N = 256 points.
- When γ changes, σ is rescaled (`sigma_for_gamma`) so the field variance stays the same.
  This way γ changes only roughness, not amplitude.

**Shifts.** Each shift changes one parameter and keeps the others at their training values.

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

## Configuration

All settings are in `src/config.py`. After changing anything that affects data generation, delete
`data/<size>/` so the data are regenerated.

## Requirements

Python 3, NumPy, SciPy, pandas, Matplotlib, scikit-learn, PyTorch ≥ 2.1, Jupyter
(see `requirements.txt`).

## References

- Z. Li et al., "Fourier Neural Operator for Parametric Partial Differential Equations," ICLR 2021.
- R. J. Tibshirani, R. F. Barber, E. Candès, A. Ramdas, "Conformal Prediction Under Covariate Shift," NeurIPS 2019.
- A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv:2107.07511, 2021.
- A.-K. Kassam and L. N. Trefethen, "Fourth-Order Time-Stepping for Stiff PDEs," SIAM J. Sci. Comput., 2005.
