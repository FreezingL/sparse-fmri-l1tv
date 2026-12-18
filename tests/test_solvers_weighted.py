"""Tests for the small solver extensions: per-voxel weights, relaxation, acceleration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from run_real import sparse_admm
from solvers import Grid, Problem, admm, pdhg, soft

Array = np.ndarray[Any, np.dtype[np.float64]]


@pytest.fixture
def grid() -> Grid:
    """Small 2D grid with an irregular mask and unequal spacing."""
    rng = np.random.default_rng(7)
    return Grid((6, 7), (1.0, 1.5), rng.random((6, 7)) > 0.2)


@pytest.fixture
def b(grid: Grid) -> Array:
    """Noisy blocky target."""
    rng = np.random.default_rng(8)
    return np.asarray(rng.normal(size=grid.v) + (np.arange(grid.v) > grid.v // 2), float)


@pytest.fixture
def weights(grid: Grid) -> Array:
    """Positive weights spanning two orders of magnitude."""
    rng = np.random.default_rng(9)
    return np.asarray(0.7 * 10 ** rng.uniform(-1, 1, size=grid.v), float)


def test_uniform_vector_matches_scalar(grid: Grid, b: Array) -> None:
    scalar = Problem(grid, b, 0.7, 0.08, 0.12)
    vector = Problem(grid, b, np.full(grid.v, 0.7), 0.08, 0.12)
    x = np.linspace(-1, 1, grid.v)
    p = np.ones((grid.ndim, grid.v)) * 0.05
    assert vector.objective(x) == pytest.approx(scalar.objective(x), rel=1e-13)
    c_scalar, c_vector = scalar.certificate(x, p), vector.certificate(x, p)
    assert c_vector["gap"] == pytest.approx(c_scalar["gap"], rel=1e-12)
    x_scalar = admm(scalar, rho=1.0, iterations=300)["x"]
    x_vector = admm(vector, rho=1.0, iterations=300)["x"]
    np.testing.assert_allclose(x_vector, x_scalar, atol=1e-10)


@pytest.mark.parametrize("solver", ["admm", "pdhg", "sparse_admm"])
def test_weighted_l1_closed_form(grid: Grid, b: Array, weights: Array, solver: str) -> None:
    problem = Problem(grid, b, weights, 0.08, 0.0)
    if solver == "admm":
        x = admm(problem, rho=1.0, iterations=800)["x"]
    elif solver == "pdhg":
        x = pdhg(problem, iterations=800)["x"]
    else:
        x = sparse_admm(problem, rho=1.0, iterations=800, tolerance=-1.0)["x"]
    np.testing.assert_allclose(x, soft(b, 0.08 / weights), atol=1e-8)


def test_weighted_gap_nonnegative(grid: Grid, b: Array, weights: Array) -> None:
    problem = Problem(grid, b, weights, 0.08, 0.12)
    rng = np.random.default_rng(10)
    for _ in range(50):
        x = rng.normal(size=grid.v)
        p = rng.normal(size=(grid.ndim, grid.v))
        assert problem.certificate(x, p)["gap"] >= -1e-12


def test_strong_convexity_constant(grid: Grid, b: Array, weights: Array) -> None:
    assert Problem(grid, b, weights).mu == pytest.approx(float(weights.min()))
    assert Problem(grid, b, 0.7).mu == pytest.approx(0.7)


def test_all_weighted_solvers_agree(grid: Grid, b: Array, weights: Array) -> None:
    problem = Problem(grid, b, weights, 0.08, 0.12)
    rho = float(np.median(weights))
    ref_run = sparse_admm(problem, rho=rho, iterations=20000, tolerance=1e-13)
    reference = ref_run["x"]
    ref_gap = max(0.0, ref_run["history"][-1]["gap"])
    runs = {
        "dense": admm(problem, rho=rho, iterations=4000),
        "relaxed": sparse_admm(problem, rho, iterations=4000, tolerance=-1.0, relaxation=1.6),
        "pdhg": pdhg(problem, ratio=1 / rho**2, iterations=6000),
        "accelerated": pdhg(problem, ratio=1 / rho**2, iterations=6000, accelerate=True),
    }
    for name, run in runs.items():
        gap = max(0.0, run["history"][-1]["gap"])
        assert gap < 1e-5, name
        # Strong convexity: ||x - x*|| <= sqrt(2 gap / mu), the report's certificate bound,
        # applied to both this run and the reference run.
        bound = np.sqrt(2 * gap / problem.mu) + np.sqrt(2 * ref_gap / problem.mu) + 1e-7
        assert np.linalg.norm(run["x"] - reference) <= bound, name


def test_relaxation_one_is_original(grid: Grid, b: Array) -> None:
    problem = Problem(grid, b, 0.7, 0.08, 0.12)
    default = sparse_admm(problem, 1.0, iterations=50, tolerance=-1.0)
    explicit = sparse_admm(problem, 1.0, iterations=50, tolerance=-1.0, relaxation=1.0)
    np.testing.assert_array_equal(default["x"], explicit["x"])
    dense_default = admm(problem, rho=1.0, iterations=50)["x"]
    dense_explicit = admm(problem, rho=1.0, iterations=50, relaxation=1.0)["x"]
    np.testing.assert_array_equal(dense_default, dense_explicit)


def test_pdhg_tolerance_stops_at_first_pass(grid: Grid, b: Array) -> None:
    problem = Problem(grid, b, 0.7, 0.08, 0.12)
    full = pdhg(problem, iterations=3000)["history"]
    stopped = pdhg(problem, iterations=3000, tolerance=(1e-6, 1e-5))["history"]
    first = next(
        r["iteration"] for r in full if r["relative_gap"] <= 1e-6 and r["kkt_residual"] <= 1e-5
    )
    assert stopped[-1]["iteration"] == first


@pytest.mark.parametrize(
    "alpha",
    [np.zeros(3), -np.ones(3), np.ones(2), np.ones((3, 1))],
    ids=["zero", "negative", "wrong-size", "wrong-shape"],
)
def test_invalid_weights_rejected(alpha: Array) -> None:
    with pytest.raises(ValueError):
        Problem(Grid((3,)), np.zeros(3), alpha)


@pytest.mark.parametrize("relaxation", [0.0, 2.0])
def test_invalid_relaxation_rejected(relaxation: float) -> None:
    with pytest.raises(ValueError):
        admm(Problem(Grid((3,)), np.zeros(3)), relaxation=relaxation)
