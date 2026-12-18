# Noise-weighted L1 + TV estimation for task fMRI: ADMM and PDHG

Course project code. We estimate a task fMRI effect map by adding L1 and isotropic total variation penalties to the GLM, with each voxel weighted by its inverse noise variance, and solve the resulting convex problem with ADMM and PDHG. We also show why gradient descent and its variants are not suitable for this non-smooth problem. Both methods are stopped by the same duality-gap certificate. The report in `report/` contains the derivations, the convergence proofs and all results.

## Layout

| Path | Content |
|---|---|
| `outputs/math_demo/solvers.py` | Core: problem definition, ADMM, PDHG, primal and dual objectives, duality gap |
| `outputs/math_demo/run_demo.py` | Synthetic 16 x 16 experiment (report Section VII) |
| `outputs/math_demo/verify_proofs.py` | Evaluates the inequalities of the convergence proofs along the iterates |
| `outputs/gradient_baselines/compare.py` | Subgradient, smoothed and proximal gradient methods vs ADMM and PDHG on the synthetic problem (report Section VII-A, Table III, Fig. 2) |
| `outputs/convergence_analysis/` | Local linear rate of ADMM: Jacobian prediction vs observed rate (report Section V-C, Table II) |
| `outputs/real_demo/` | SPM auditory data: download, preprocessing, sparse ADMM and PDHG solvers |
| `outputs/noise_weighted/` | Noise weights, reference GLM, agreement metrics, rho sweep, 3 mm run (report Section VIII) |
| `outputs/quality_audit/` | Audit of the equal-weight map and mask sensitivity (summarized in report Section VIII; details not in the 8-page report) |
| `outputs/figure2_t1/`, `outputs/figure2_updated/` | Registration to the anatomical image and map figures |
| `work/plot_quality_audit.py`, `work/report_combined_figure2.py` | Figure scripts called by the pipeline |
| `tests/` | Unit tests for the weighted solvers, weights and metrics |
| `report/` | LaTeX source of the report (IEEEtran) with figures |

## Running

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest -q                          # unit tests
uv run python run_pipeline.py math        # synthetic experiment and proof checks
uv run python run_pipeline.py all         # everything; downloads the public SPM auditory dataset
uv run python outputs/convergence_analysis/local_rate.py   # local rate prediction (synthetic)
uv run python outputs/gradient_baselines/compare.py        # gradient-type baselines (synthetic)
```

The stages of `run_pipeline.py` depend on each other in the order `math`, `real`, `anatomy`, `audit`, `figures`, `weighted`. Data are downloaded into `work/data/`, and results are written to `results/` folders under `outputs/`. Neither is tracked.

To build the report:

```bash
cd report && latexmk -pdf report.tex
```
