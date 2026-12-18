"""Gradient-type baselines vs ADMM and PDHG on the synthetic 16 x 16 problem.

Answers the question why the course's gradient descent is not used directly. All methods
are scored by the relative suboptimality (F(x) - F*) / F*, since the gradient-type methods
have no dual variable and hence no duality gap.

Run from the repository root: uv run python outputs/gradient_baselines/compare.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "math_demo"))
from solvers import Grid, Problem, admm, pdhg, soft

Array = NDArray[np.float64]
Step = Callable[[Array, int], Array]

SEED: Final = 485
NOISE_SD: Final = 0.2
ITERATIONS: Final = 20_000
TOLERANCES: Final = (1e-3, 1e-6)
SUBGRADIENT_C: Final = (0.03, 0.1, 0.3, 1.0)
FIXED_STEP: Final = 1e-2
EPSILONS: Final = (1e-2, 1e-3)
LOG: Final = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Run:
    """One method: its label, objective per iteration and final iterate."""

    label: str
    objective: Array
    x: Array


def synthetic_problem() -> Problem:
    """The 16 x 16 problem of report Section VI (seed 485, alpha 0.7)."""
    grid = Grid((16, 16))
    truth = np.zeros(grid.shape)
    truth[4:12, 5:11] = 1
    rng = np.random.default_rng(SEED)
    return Problem(grid, truth.ravel() + NOISE_SD * rng.normal(size=grid.v))


def subgradient(pr: Problem, x: Array) -> Array:
    """An element of the subdifferential of F, with sign(0) = 0 and 0 for a zero group."""
    q = pr.grid.D(x)
    n = np.linalg.norm(q, axis=0)
    unit = np.where(n > 0, q / np.where(n > 0, n, 1.0), 0.0)
    out: Array = pr.alpha * (x - pr.b) + pr.l1 * np.sign(x) + pr.tv * pr.grid.DT(unit)
    return out


def smooth_tv_gradient(pr: Problem, x: Array, eps: float) -> Array:
    """Gradient of lambda_T sum_v sqrt(||(Dx)_v||^2 + eps^2)."""
    q = pr.grid.D(x)
    out: Array = pr.tv * pr.grid.DT(q / np.sqrt(np.sum(q**2, axis=0) + eps**2))
    return out


def smoothed_gradient(pr: Problem, x: Array, eps: float) -> Array:
    """Gradient of F with |x| and ||q|| replaced by sqrt(x^2 + eps^2) and sqrt(||q||^2 + eps^2)."""
    l1: Array = pr.l1 * x / np.sqrt(x**2 + eps**2)
    out: Array = pr.alpha * (x - pr.b) + l1 + smooth_tv_gradient(pr, x, eps)
    return out


def iterate(pr: Problem, label: str, step: Step, iterations: int) -> Run:
    """Run x_{k+1} = step(x_k, k) from zero and record F at every iterate."""
    x: Array = np.zeros(pr.grid.v)
    objective = np.empty(iterations)
    for k in range(iterations):
        x = step(x, k)
        objective[k] = pr.objective(x)
    return Run(label, objective, x)


def subgradient_step(pr: Problem, c: float | None, eta: float = 0.0, strong: bool = False) -> Step:
    """Step c/sqrt(k+1), or 1/(mu (k+1)) if strong, or the fixed step eta if c is None."""

    def step(x: Array, k: int) -> Array:
        size = eta
        if strong:
            size = 1.0 / (pr.mu * (k + 1))
        elif c is not None:
            size = c / np.sqrt(k + 1)
        out: Array = x - size * subgradient(pr, x)
        return out

    return step


def smoothed_step(pr: Problem, eps: float) -> Step:
    """Gradient step 1/L on the smoothed objective, L = alpha + (lambda_1 + lambda_T L_D^2)/eps."""
    lip = pr.alpha + (pr.l1 + pr.tv * pr.grid.norm_bound**2) / eps

    def step(x: Array, k: int) -> Array:
        out: Array = x - smoothed_gradient(pr, x, eps) / lip
        return out

    return step


def prox_gradient_step(pr: Problem, eps: float) -> Step:
    """Proximal gradient: smoothed TV in the gradient, exact soft-thresholding for L1."""
    lip = pr.alpha + pr.tv * pr.grid.norm_bound**2 / eps

    def step(x: Array, k: int) -> Array:
        grad = pr.alpha * (x - pr.b) + smooth_tv_gradient(pr, x, eps)
        out: Array = soft(x - grad / lip, pr.l1 / lip)
        return out

    return step


def gradient_runs(pr: Problem, iterations: int) -> list[Run]:
    """Subgradient (diminishing and fixed step), smoothed GD and proximal gradient."""
    runs = [
        iterate(pr, f"subgradient, step {c:g}/sqrt(k+1)", subgradient_step(pr, c), iterations)
        for c in SUBGRADIENT_C
    ]
    runs.append(
        iterate(
            pr, "subgradient, step 1/(mu(k+1))", subgradient_step(pr, None, strong=True), iterations
        )
    )
    runs.append(
        iterate(
            pr,
            f"subgradient, fixed step {FIXED_STEP:g}",
            subgradient_step(pr, None, FIXED_STEP),
            iterations,
        )
    )
    runs += [
        iterate(pr, f"smoothed GD, eps={e:g}", smoothed_step(pr, e), iterations) for e in EPSILONS
    ]
    runs.append(
        iterate(
            pr,
            f"proximal gradient, TV eps={EPSILONS[-1]:g}",
            prox_gradient_step(pr, EPSILONS[-1]),
            iterations,
        )
    )
    return runs


def splitting_runs(pr: Problem, iterations: int) -> list[Run]:
    """ADMM (rho = 1) and PDHG (tau/sigma = 1); ADMM reports its exact-zero copy z."""
    last: dict[str, Array] = {}

    def keep_z(state: dict[str, Array]) -> None:
        last["z"] = np.array(state["z"])

    a = admm(pr, rho=1.0, iterations=iterations, observer=keep_z)
    b = pdhg(pr, ratio=1.0, iterations=iterations)
    return [
        Run("ADMM, rho=1", np.array([r["objective"] for r in a["history"]]), last["z"]),
        Run("PDHG, tau/sigma=1", np.array([r["objective"] for r in b["history"]]), b["x"]),
    ]


def first_hit(rel: Array, tol: float) -> int | None:
    """First iteration (1-based) with relative suboptimality at most tol."""
    hits = np.flatnonzero(rel <= tol)
    return int(hits[0]) + 1 if hits.size else None


def summarize(
    runs: list[Run], f_star: float, x_star: Array, zero: NDArray[np.bool_]
) -> list[dict[str, object]]:
    """Iterations to each tolerance, final suboptimality, distance and exact zeros.

    zero marks the entries that are exactly zero in the reference solution.
    """
    rows: list[dict[str, object]] = []
    for r in runs:
        rel = np.maximum(r.objective - f_star, 0.0) / f_star
        rows.append(
            {
                "method": r.label,
                **{f"iterations_to_{t:g}": first_hit(rel, t) for t in TOLERANCES},
                "final_relative_suboptimality": float(rel[-1]),
                "best_relative_suboptimality": float(rel.min()),
                "final_distance": float(np.linalg.norm(r.x - x_star)),
                "exact_zeros": int(np.sum(r.x == 0.0)),
                "max_abs_where_solution_zero": float(np.max(np.abs(r.x[zero]))),
            }
        )
    return rows


def plot(runs: list[Run], f_star: float, path: Path) -> None:
    """Relative suboptimality against iteration, log-log, one curve per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200}
    )
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    style = {
        "ADMM": ("#1f4e79", "-"),
        "PDHG": ("#2e8b57", "-"),
        "subgradient, step 1/(mu": ("#d08a2c", "-."),
        "subgradient, step": ("#b0521e", "-"),
        "subgradient, fixed": ("#b0521e", ":"),
        "smoothed GD": ("#7a7a7a", "-"),
        "proximal": ("#6a3d9a", "--"),
    }
    for r in runs:
        color, ls = next(v for k, v in style.items() if r.label.startswith(k))
        rel = np.maximum(r.objective - f_star, 1e-16) / f_star
        k = np.arange(1, rel.size + 1)
        ax.loglog(
            k,
            rel,
            color=color,
            ls=ls,
            lw=1.1,
            alpha=0.55 if r.label.startswith("smoothed GD, eps=0.01") else 1.0,
            label=r.label,
        )
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$(F(\beta^k)-F^*)/F^*$")
    ax.set_ylim(1e-15, 10)
    ax.grid(alpha=0.2, which="major")
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Run all methods, then write summary.json and the comparison figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pr = synthetic_problem()
    ref_z: dict[str, Array] = {}
    ref = admm(
        pr, rho=10.0, iterations=4000, observer=lambda s: ref_z.__setitem__("z", np.array(s["z"]))
    )
    x_star: Array = ref["x"]
    f_star = pr.objective(x_star)
    LOG.info("F* = %.15g, reference gap %.2e", f_star, ref["history"][-1]["gap"])
    grad = gradient_runs(pr, args.iterations)
    best_sub = min((r for r in grad if "sqrt" in r.label), key=lambda r: float(r.objective[-1]))
    shown = [r for r in grad if "sqrt" not in r.label or r is best_sub]
    runs = splitting_runs(pr, args.iterations) + shown
    rows = summarize(runs + [r for r in grad if r not in shown], f_star, x_star, ref_z["z"] == 0.0)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "f_star": f_star,
        "reference_gap": ref["history"][-1]["gap"],
        "exact_zeros_in_reference": int(np.sum(ref_z["z"] == 0.0)),
        "iterations": args.iterations,
        "rows": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(runs, f_star, args.out / "gd_compare.png")
    for row in rows:
        LOG.info("%s", row)


if __name__ == "__main__":
    main()
