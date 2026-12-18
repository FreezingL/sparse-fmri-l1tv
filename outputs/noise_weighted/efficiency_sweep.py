"""Optimization study: how much do step parameters and two standard tweaks matter?

For both the original and the noise-weighted problem we vary
  * ADMM penalty rho in {1, 2, 4, 8, 16} x alpha, with and without over-relaxation (1.6);
  * PDHG step ratio tau/sigma in {1/16, 1/4, 1, 4} / alpha^2, fixed and accelerated.
Every run stops at the original common pass rule (relative gap <= 1e-6 and KKT <= 1e-5).
All runs solve the same convex problem, so they reach the same certificate-verified
solution; only the cost differs. Iteration counts are exact; update times are
indicative because runs share one machine.

Run: uv run python outputs/noise_weighted/efficiency_sweep.py
"""

from __future__ import annotations

import csv
import logging
from concurrent.futures import ProcessPoolExecutor
from typing import Final

from run_weighted import TOLERANCE, load_inputs, run_summary, weighted_problem

from common import RESULTS
from run_real import sparse_admm
from solvers import Problem, pdhg

LOG: Final = logging.getLogger(__name__)
OUT: Final = RESULTS / "weighted_6mm"
CAP: Final = 12000
RHO_FACTORS: Final = (1.0, 2.0, 4.0, 8.0, 16.0)
RATIO_FACTORS: Final = (1 / 16, 1 / 4, 1.0, 4.0)

Spec = tuple[str, str, float, bool]


def solve(spec: Spec, problem: Problem, alpha: float) -> dict[str, object]:
    """One solver run; returns the spec and its cost summary."""
    model, method, factor, tweak = spec
    if method == "ADMM":
        relaxation = 1.6 if tweak else 1.0
        run = sparse_admm(problem, rho=factor * alpha, iterations=CAP, relaxation=relaxation)
    else:
        run = pdhg(
            problem, ratio=factor / alpha**2, iterations=CAP, accelerate=tweak, tolerance=TOLERANCE
        )
    summary = run_summary(run)
    return {
        "problem": model,
        "method": method,
        "parameter_factor": factor,
        "variant": ("over-relaxed" if tweak else "original")
        if method == "ADMM"
        else ("accelerated" if tweak else "fixed step"),
        "first_pass_iteration": summary["first_pass_iteration"],
        "update_seconds_to_pass": summary["update_seconds_to_pass"],
    }


def job(args: tuple[Spec, Problem, float]) -> dict[str, object]:
    """Top-level wrapper for the process pool."""
    return solve(*args)


def main() -> None:
    """Run the sweep and write one CSV row per setting."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    inputs = load_inputs()
    alpha = float(inputs.problem.alpha)
    problems = {
        "original": inputs.problem,
        "weighted": weighted_problem(inputs.problem, inputs.weights.alpha),
    }
    jobs: list[tuple[Spec, Problem, float]] = []
    for model, problem in problems.items():
        for tweak in (False, True):
            jobs += [((model, "ADMM", f, tweak), problem, alpha) for f in RHO_FACTORS]
            jobs += [((model, "PDHG", f, tweak), problem, alpha) for f in RATIO_FACTORS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(job, jobs))
    with (OUT / "efficiency_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        LOG.info("%s", row)


if __name__ == "__main__":
    main()
