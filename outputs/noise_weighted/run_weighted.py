"""Steps 2-7 on the original 6 mm analysis grid.

1. Rebuild the original problem with run_real.prepare_problem (unchanged).
2. Estimate per-voxel noise and weights alpha_v (weights.py).
3. Solve the noise-weighted L1+TV problem with the original ADMM and PDHG and
   with two small, standard speedups (over-relaxed ADMM, accelerated PDHG).
4. Compare maps against the nilearn reference (metrics.py).
5. Regularization grid and spatial-domain (mask) sensitivity.

Run after reference_glm.py: uv run python outputs/noise_weighted/run_weighted.py
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from common import (
    CACHE,
    ORIGINAL,
    RESULTS,
    ROOT,
    TR,
    BoolArray,
    FloatArray,
    load_array,
    load_events,
    load_nifti,
    save_nifti,
    voxel_to_world,
)
from metrics import VoxelContext, edge_layer, localization, low_tsnr
from run_real import prepare_problem, sparse_admm  # Original code, reused as is.
from solvers import Grid, Problem, pdhg, soft
from weights import NoiseWeights, noise_weights, percent_signal

LOG: Final = logging.getLogger(__name__)
OUT: Final = RESULTS / "weighted_6mm"
TOLERANCE: Final = (1e-6, 1e-5)  # Original common pass rule.
MAX_ITERATIONS: Final = 12000  # Original cap was 6000; ADMM with rho=alpha needs 7367 here.
RELAXATION: Final = 1.6
TUNED_RHO_FACTOR: Final = 8.0  # From efficiency_sweep.py; used only to speed up repeated solves.
GRID_RHO_FACTORS: Final = (8.0, 32.0, 2.0)
TUNED_RATIO_FACTOR: Final = 1 / 16  # PDHG tau/sigma = factor / alpha^2, same sweep.
LAMBDA1_GRID: Final = (0.025, 0.05, 0.1)
LAMBDATV_GRID: Final = (0.075, 0.15, 0.3)

Run = dict[str, object]


@dataclass(frozen=True, slots=True)
class Inputs:
    """Everything later steps need, rebuilt from the original pipeline."""

    problem: Problem
    mask: BoolArray
    affine: FloatArray
    weights: NoiseWeights
    t_values: FloatArray
    context: VoxelContext
    info: dict[str, object]


def load_inputs() -> Inputs:
    """Rebuild the original problem and add noise weights and metric context."""
    archive = np.load(CACHE / "preprocessed_v1.npz")
    prep = {key: archive[key] for key in archive.files}
    events = [{"onset": e.onset, "duration": e.duration} for e in load_events()]
    problem, mask, mean, x, _, c, xt, info = prepare_problem(prep, events, TR)
    y = percent_signal(prep["data"], mask)
    design = np.column_stack([x, c])
    nw = noise_weights(y, design, float(info["common_ar1"]), float(problem.alpha))
    t_values = problem.b / np.sqrt(nw.sigma2 / float(xt @ xt))
    affine = np.asarray(prep["affine"], dtype=np.float64)
    reference = load_array(RESULTS / "reference/reference_fwe_6mm.nii.gz") > 0
    tsnr = (mean / prep["data"].std(axis=3, ddof=1))[mask]
    world = voxel_to_world(affine, np.array(np.nonzero(mask)).T)
    context = VoxelContext(reference[mask], edge_layer(mask, 6.0), low_tsnr(tsnr), world)
    return Inputs(problem, mask, affine, nw, t_values, context, info)


def weighted_problem(
    base: Problem,
    alpha: FloatArray | float,
    keep: BoolArray | None = None,
    l1_scale: float = 1.0,
    tv_scale: float = 1.0,
) -> Problem:
    """Same b, lambda1, lambdaTV as the original, with per-voxel weights."""
    grid, b = base.grid, base.b
    if keep is not None:
        full = np.zeros(grid.shape, bool)
        full[grid.mask] = keep
        grid, b = Grid(grid.shape, grid.spacing, full), b[keep]
        alpha = alpha if np.ndim(alpha) == 0 else np.asarray(alpha)[keep]
    return Problem(grid, b, alpha, base.l1 * l1_scale, base.tv * tv_scale)


def solver_variants(problem: Problem, rho: float) -> dict[str, Callable[[], Run]]:
    """Original solvers and the two speedups, all with the common stopping rule."""
    ratio = 1 / rho**2
    return {
        "ADMM original": lambda: sparse_admm(problem, rho=rho, iterations=MAX_ITERATIONS),
        "ADMM over-relaxed": lambda: sparse_admm(
            problem, rho=rho, iterations=MAX_ITERATIONS, relaxation=RELAXATION
        ),
        "PDHG original": lambda: pdhg(
            problem, ratio=ratio, iterations=MAX_ITERATIONS, tolerance=TOLERANCE
        ),
        "PDHG accelerated": lambda: pdhg(
            problem, ratio=ratio, iterations=MAX_ITERATIONS, accelerate=True, tolerance=TOLERANCE
        ),
    }


def passed(row: Mapping[str, object]) -> bool:
    """Original common pass rule on one history row."""
    gap, kkt = row["relative_gap"], row["kkt_residual"]
    assert isinstance(gap, float) and isinstance(kkt, float)
    return gap <= TOLERANCE[0] and kkt <= TOLERANCE[1]


def run_summary(run: Run) -> dict[str, object]:
    """Iterations and update time at first pass, plus final certificate."""
    history = run["history"]
    assert isinstance(history, list)
    first = next((r for r in history if passed(r)), None)
    final = history[-1]
    return {
        "first_pass_iteration": None if first is None else first["iteration"],
        "update_seconds_to_pass": None if first is None else first["update_seconds"],
        "setup_seconds": run["setup_seconds"],
        "final_iteration": final["iteration"],
        "final_relative_gap": final["relative_gap"],
        "final_kkt_residual": final["kkt_residual"],
        "factor_nonzeros": run.get("factor_nonzeros"),
    }


def save_history(path: Path, run: Run) -> None:
    """History rows as CSV."""
    history = run["history"]
    assert isinstance(history, list)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def efficiency_study(inputs: Inputs) -> tuple[dict[str, object], dict[str, Run]]:
    """Run the four solver variants on the original and the weighted problem, in sequence."""
    rho = float(inputs.problem.alpha)
    problems = {
        "original": inputs.problem,
        "weighted": weighted_problem(inputs.problem, inputs.weights.alpha),
    }
    table: dict[str, object] = {}
    weighted_runs: dict[str, Run] = {}
    for model, problem in problems.items():
        for name, solve in solver_variants(problem, rho).items():
            LOG.info("Solving %s problem with %s", model, name)
            run = solve()
            table[f"{model} | {name}"] = run_summary(run)
            save_history(OUT / f"history_{model}_{name.replace(' ', '_')}.csv", run)
            if model == "weighted":
                weighted_runs[name] = run
    return table, weighted_runs


def check_weighted_solutions(runs: Mapping[str, Run], mu: float) -> dict[str, float]:
    """All weighted runs pass, and agree within the strong-convexity bound."""
    xs = {name: np.asarray(run["x"]) for name, run in runs.items()}
    gaps = {}
    for name, run in runs.items():
        history = run["history"]
        assert isinstance(history, list) and passed(history[-1]), name
        gaps[name] = max(0.0, float(history[-1]["gap"]))
    ref = xs["ADMM original"]
    worst = 0.0
    for name, x in xs.items():
        bound = np.sqrt(2 * gaps[name] / mu) + np.sqrt(2 * gaps["ADMM original"] / mu)
        difference = float(np.linalg.norm(x - ref))
        assert difference <= bound + 1e-7, (name, difference, bound)
        worst = max(worst, difference / max(1.0, float(np.linalg.norm(ref))))
    return {"max_relative_difference_between_solvers": worst, "mu": mu}


def save_map(name: str, values: FloatArray, inputs: Inputs) -> None:
    """Write one flat-mask map as NIfTI on the 6 mm grid."""
    volume = np.zeros(inputs.mask.shape, np.float32)
    volume[inputs.mask] = values
    save_nifti(volume, inputs.affine, OUT / f"{name}.nii.gz")


def map_comparison(inputs: Inputs, weighted_x: FloatArray) -> dict[str, object]:
    """Localization metrics for every map, original and weighted."""
    problem, alpha = inputs.problem, inputs.weights.alpha
    original_l1tv = load_array(ORIGINAL / "l1tv_admm_effect_psc.nii.gz")[inputs.mask]
    maps = {
        "GLM beta (original)": problem.b,
        "GLM t statistic": inputs.t_values,
        "L1 (original)": soft(problem.b, problem.l1 / problem.alpha),
        "L1+TV (original)": np.asarray(original_l1tv, dtype=np.float64),
        "L1 (noise-weighted)": soft(problem.b, problem.l1 / alpha),
        "L1+TV (noise-weighted)": weighted_x,
    }
    for name, values in maps.items():
        save_map(name.lower().replace(" ", "_").replace("(", "").replace(")", ""), values, inputs)
    return {name: localization(values, inputs.context).as_dict() for name, values in maps.items()}


def grid_job(args: tuple[Problem, float, float, float]) -> tuple[float, float, FloatArray, float]:
    """One regularization setting (top level for pickling).

    The best ADMM penalty grows with lambdaTV, so try a few rho values in turn and keep
    the first run that passes the certificate rule; the solution does not depend on rho.
    """
    problem, rho, l1_scale, tv_scale = args
    for factor in GRID_RHO_FACTORS:
        run = sparse_admm(
            problem, rho=factor * rho, iterations=MAX_ITERATIONS, relaxation=RELAXATION
        )
        history = run["history"]
        if passed(history[-1]):
            return l1_scale, tv_scale, np.asarray(run["x"]), factor
    raise RuntimeError(f"No rho passed for lambda multipliers {(l1_scale, tv_scale)}")


def regularization_grid(inputs: Inputs) -> list[dict[str, object]]:
    """3 x 3 grid of lambda multipliers for original and weighted fidelity."""
    rho = float(inputs.problem.alpha)
    jobs = []
    for model, alpha in (("original", None), ("weighted", inputs.weights.alpha)):
        for l1_scale in LAMBDA1_GRID:
            for tv_scale in LAMBDATV_GRID:
                weights = rho if alpha is None else alpha
                problem = weighted_problem(
                    inputs.problem, weights, None, l1_scale / 0.05, tv_scale / 0.15
                )
                jobs.append((model, (problem, rho, l1_scale, tv_scale)))
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(grid_job, [job for _, job in jobs]))
    rows = []
    for (model, _), (l1_scale, tv_scale, x, factor) in zip(jobs, results, strict=True):
        metrics = localization(x, inputs.context).as_dict()
        rows.append(
            {
                "fidelity": model,
                "lambda1_over_alpha": l1_scale,
                "lambdaTV_over_alpha_h": tv_scale,
                "admm_rho_over_alpha": factor,
                **metrics,
            }
        )
    return rows


def mask_variants(inputs: Inputs) -> dict[str, BoolArray]:
    """Alternative spatial domains, as flat selections of the original mask."""
    audit = ROOT / "outputs/quality_audit"
    analysis = load_nifti(ORIGINAL / "analysis_mask.nii.gz")
    from nilearn.image import resample_to_img  # Local import: only this step needs it.

    epi = resample_to_img(
        load_nifti(RESULTS / "reference/reference_mask_3mm.nii.gz"),
        analysis,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    volumes = {
        "T1 coverage": load_array(audit / "T1_coverage_mask.nii.gz") > 0,
        "one-layer erosion": load_array(audit / "eroded_6mm_mask.nii.gz") > 0,
        "nilearn EPI mask": epi.get_fdata() > 0,
    }
    return {name: np.asarray(volume[inputs.mask], dtype=bool) for name, volume in volumes.items()}


def mask_job(args: tuple[Problem, float]) -> FloatArray:
    """Weighted L1+TV on one spatial domain (top level for pickling)."""
    problem, rho = args
    run = sparse_admm(
        problem, rho=TUNED_RHO_FACTOR * rho, iterations=MAX_ITERATIONS, relaxation=RELAXATION
    )
    history = run["history"]
    assert passed(history[-1])
    return np.asarray(run["x"])


def mask_sensitivity(inputs: Inputs, weighted_x: FloatArray) -> dict[str, object]:
    """Re-solve the weighted problem on each domain; compare with the full-domain solution."""
    variants = mask_variants(inputs)
    rho = float(inputs.problem.alpha)
    jobs = [
        (weighted_problem(inputs.problem, inputs.weights.alpha, keep), rho)
        for keep in variants.values()
    ]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        solutions = list(pool.map(mask_job, jobs))
    table: dict[str, object] = {}
    for (name, keep), x in zip(variants.items(), solutions, strict=True):
        c = inputs.context
        context = VoxelContext(c.reference[keep], c.edge[keep], c.low_tsnr[keep], c.world_mm[keep])
        restricted = weighted_x[keep]
        table[name] = {
            "voxels": int(keep.sum()),
            "relative_change_vs_full_domain": float(
                np.linalg.norm(x - restricted) / max(1.0, float(np.linalg.norm(restricted)))
            ),
            **localization(x, context).as_dict(),
        }
    return table


def write_grid(inputs: Inputs) -> None:
    """Solve the regularization grid and write it as CSV."""
    grid = regularization_grid(inputs)
    with (OUT / "regularization_grid.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)


def main() -> None:
    """Run every step on the 6 mm grid and save tables and maps."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    if "--grid-only" in sys.argv:
        write_grid(inputs)
        return
    nw = inputs.weights
    save_map("noise_sigma2", nw.sigma2, inputs)
    save_map("alpha_weights", nw.alpha, inputs)
    efficiency, runs = efficiency_study(inputs)
    agreement = check_weighted_solutions(runs, inputs.weights.alpha.min())
    weighted_x = np.asarray(runs["ADMM original"]["x"])
    summary = {
        "weights": {
            "dof": nw.dof,
            "alpha_original": float(inputs.problem.alpha),
            "alpha_min": float(nw.alpha.min()),
            "alpha_median": float(np.median(nw.alpha)),
            "alpha_max": float(nw.alpha.max()),
            "condition_ratio_max_over_min": float(nw.alpha.max() / nw.alpha.min()),
            "corr_noise_sd_vs_abs_glm": float(
                np.corrcoef(np.sqrt(nw.sigma2), np.abs(inputs.problem.b))[0, 1]
            ),
        },
        "lambda1": inputs.problem.l1,
        "lambdaTV": inputs.problem.tv,
        "efficiency": efficiency,
        "weighted_solver_agreement": agreement,
        "maps": map_comparison(inputs, weighted_x),
        "mask_sensitivity": mask_sensitivity(inputs, weighted_x),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_grid(inputs)
    LOG.info("%s", json.dumps({k: summary[k] for k in ("weights", "efficiency", "maps")}, indent=1))


if __name__ == "__main__":
    main()
