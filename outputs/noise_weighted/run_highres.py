"""Step 7: the same models at the native 3 mm resolution (eight times more voxels).

Uses the original saved rigid transforms and the original 1.5 mm Gaussian filter,
skips the 2x decimation, then calls run_real.prepare_problem unchanged. This
checks that conclusions do not depend on the coarse 6 mm grid and shows how ADMM
(sparse factorization) and PDHG (matrix-free) scale.

Run after reference_glm.py: uv run python outputs/noise_weighted/run_highres.py
"""

from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Final

import numpy as np
from run_weighted import (
    MAX_ITERATIONS,
    RELAXATION,
    TOLERANCE,
    TUNED_RATIO_FACTOR,
    TUNED_RHO_FACTOR,
    run_summary,
)
from scipy import ndimage

from common import (
    RESULTS,
    TR,
    load_array,
    load_events,
    load_motion,
    realigned_native,
    save_nifti,
    voxel_to_world,
)
from metrics import VoxelContext, edge_layer, localization, low_tsnr
from run_real import prepare_problem, sparse_admm
from solvers import Problem, pdhg
from weights import noise_weights, percent_signal

LOG: Final = logging.getLogger(__name__)
OUT: Final = RESULTS / "weighted_3mm"
FILTER_SIGMA_MM: Final = 1.5  # Same common filter as the original preprocessing.
VOXEL_MM: Final = 3.0

Run = dict[str, object]


def native_prep() -> dict[str, np.ndarray]:
    """Realigned 3 mm series with the original Gaussian filter, in run_real's prep format."""
    image = realigned_native()
    data = np.asarray(image.get_fdata(dtype=np.float32))
    sigma = FILTER_SIGMA_MM / VOXEL_MM
    for t in range(data.shape[3]):
        data[..., t] = ndimage.gaussian_filter(data[..., t], sigma=sigma)
    return {"data": data, "affine": np.asarray(image.affine), "motion": load_motion()}


def solve_one(method: str, problem: Problem, alpha: float) -> Run:
    """Tuned settings from efficiency_sweep.py: ADMM rho=8 alpha over-relaxed; PDHG ratio/16."""
    if method == "ADMM":
        return dict(
            sparse_admm(
                problem,
                rho=TUNED_RHO_FACTOR * alpha,
                iterations=MAX_ITERATIONS,
                relaxation=RELAXATION,
            )
        )
    ratio = TUNED_RATIO_FACTOR / alpha**2
    return dict(pdhg(problem, ratio=ratio, iterations=MAX_ITERATIONS, tolerance=TOLERANCE))


def solve_all(problems: dict[str, Problem], alpha: float) -> dict[str, Run]:
    """ADMM and PDHG on both fidelities, one after another so timings are comparable."""
    runs: dict[str, Run] = {}
    for model, problem in problems.items():
        for method in ("ADMM", "PDHG"):
            LOG.info("3 mm: %s fidelity, %s", model, method)
            start = perf_counter()
            run = solve_one(method, problem, alpha)
            run["wall_seconds"] = perf_counter() - start
            runs[f"{model} | {method}"] = run
    return runs


def main() -> None:
    """Build the 3 mm problem, solve, and compare with the 3 mm reference map."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    prep = native_prep()
    events = [{"onset": e.onset, "duration": e.duration} for e in load_events()]
    problem, mask, mean, x, _, c, _, info = prepare_problem(prep, events, TR)
    y = percent_signal(prep["data"], mask)
    nw = noise_weights(y, np.column_stack([x, c]), float(info["common_ar1"]), problem.alpha)
    weighted = Problem(problem.grid, problem.b, nw.alpha, problem.l1, problem.tv)
    runs = solve_all({"original": problem, "weighted": weighted}, float(problem.alpha))
    reference = load_array(RESULTS / "reference/reference_z_bonferroni_3mm.nii.gz") > 0
    tsnr = (mean / prep["data"].std(axis=3, ddof=1))[mask]
    world = voxel_to_world(prep["affine"], np.array(np.nonzero(mask)).T)
    context = VoxelContext(reference[mask], edge_layer(mask, VOXEL_MM), low_tsnr(tsnr), world)
    maps = {"GLM beta (original)": problem.b}
    maps |= {f"L1+TV {k}": np.asarray(r["x"]) for k, r in runs.items() if "ADMM" in k}
    for name, values in maps.items():
        volume = np.zeros(mask.shape, np.float32)
        volume[mask] = values
        filename = name.split(" |")[0].replace(" ", "_").replace("(", "").replace(")", "")
        save_nifti(volume, prep["affine"], OUT / f"{filename.lower()}.nii.gz")
    summary = {
        "voxels": int(mask.sum()),
        "reference_voxels_in_mask": int(context.reference.sum()),
        "alpha": float(problem.alpha),
        "weight_condition_ratio": float(nw.alpha.max() / nw.alpha.min()),
        "solvers": {
            k: run_summary(r) | {"wall_seconds": r["wall_seconds"]} for k, r in runs.items()
        },
        "maps": {k: localization(v, context).as_dict() for k, v in maps.items()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
