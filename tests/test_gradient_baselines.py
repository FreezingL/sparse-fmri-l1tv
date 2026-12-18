"""Tests for the gradient-type baselines used in report Section VII."""

from __future__ import annotations

import numpy as np
import pytest

from compare import first_hit, smoothed_gradient, subgradient, synthetic_problem
from solvers import Grid, Problem


@pytest.fixture
def problem() -> Problem:
    """Small 2D problem with exact zeros in the test point."""
    rng = np.random.default_rng(3)
    grid = Grid((5, 6), (1.0, 1.5))
    return Problem(grid, rng.normal(size=grid.v), alpha=0.7, l1=0.08, tv=0.12)


def test_subgradient_inequality(problem: Problem) -> None:
    """F(y) >= F(x) + g^T (y - x) for the returned g, also at a point with zeros."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=problem.grid.v)
    x[::3] = 0.0
    g = subgradient(problem, x)
    for _ in range(50):
        y = x + rng.normal(size=x.size)
        assert problem.objective(y) >= problem.objective(x) + g @ (y - x) - 1e-12


@pytest.mark.parametrize("eps", [1e-1, 1e-2])
def test_smoothed_gradient_matches_finite_differences(problem: Problem, eps: float) -> None:
    """The smoothed gradient agrees with central differences of the smoothed objective."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=problem.grid.v)

    def f(z: np.ndarray) -> float:
        q = problem.grid.D(z)
        return float(
            problem.half_weighted_sq(z - problem.b)
            + problem.l1 * np.sum(np.sqrt(z**2 + eps**2))
            + problem.tv * np.sum(np.sqrt(np.sum(q**2, axis=0) + eps**2))
        )

    h = 1e-6
    fd = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(x.size)])
    np.testing.assert_allclose(smoothed_gradient(problem, x, eps), fd, atol=1e-6)


def test_first_hit() -> None:
    """First 1-based index at or below the tolerance, None if never reached."""
    rel = np.array([1.0, 1e-2, 1e-4, 1e-3])
    assert first_hit(rel, 1e-3) == 3
    assert first_hit(rel, 1e-6) is None


def test_synthetic_problem_matches_report() -> None:
    """Same size and parameters as report Section VI."""
    pr = synthetic_problem()
    assert pr.grid.v == 256
    assert (pr.alpha, pr.l1, pr.tv) == (0.7, 0.08, 0.12)
