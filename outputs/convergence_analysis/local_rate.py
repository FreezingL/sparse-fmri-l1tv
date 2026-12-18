"""Local linear rate of ADMM on the synthetic 16 x 16 problem.

ADMM is Douglas-Rachford splitting in the variable t = d + rho*omega. One step is
    omega = prox_{g/rho}(t/rho),  d = t - rho*omega,
    beta  = (A + rho K'K)^{-1} (A b + rho K'(omega - d/rho)),
    t+    = d + rho*K beta.
Near a nondegenerate fixed point its Jacobian is J = (I + R_M R_Pi)/2 with
M = rho K (A + rho K'K)^{-1} K' and Pi the Jacobian of the prox. The predicted
local rate is the largest |eigenvalue| of J other than 1. We compare it with the
rate observed along the iterates.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

ROOT: Final = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "math_demo"))
from solvers import Grid, Problem  # noqa: E402  (original code, reused as is)

Array = npt.NDArray[np.float64]
OUT: Final = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True, slots=True)
class Operators:
    """Dense matrices of one ADMM instance."""

    K: Array
    S: Array  # (A + rho K'K)^{-1}
    Ab: Array
    rho: float
    v: int
    ndim: int
    l1: float
    tv: float


def build(problem: Problem, rho: float) -> Operators:
    """Dense K and the inverse of the beta-system for a small problem."""
    g = problem.grid
    d = g.dense_D()
    k = np.vstack([np.eye(g.v), d])
    a = np.broadcast_to(np.asarray(problem.alpha, float), (g.v,))
    s = np.linalg.inv(np.diag(a) + rho * (k.T @ k))
    return Operators(k, s, a * problem.b, rho, g.v, g.ndim, problem.l1, problem.tv)


def prox(op: Operators, y: Array) -> Array:
    """prox of g/rho at y = (z-part, q-part with groups of size ndim)."""
    z = y[: op.v]
    out_z = np.sign(z) * np.maximum(np.abs(z) - op.l1 / op.rho, 0)
    q = y[op.v :].reshape(op.ndim, op.v)
    n = np.linalg.norm(q, axis=0)
    scale = np.maximum(0, 1 - (op.tv / op.rho) / np.maximum(n, 1e-300))
    return np.concatenate([out_z, (q * scale).ravel()])


def step(op: Operators, t: Array) -> tuple[Array, Array, Array]:
    """One ADMM step in the DR variable; returns (t+, beta, omega)."""
    omega = prox(op, t / op.rho)
    d = t - op.rho * omega
    beta = op.S @ (op.Ab + op.rho * (op.K.T @ (omega - d / op.rho)))
    return d + op.rho * (op.K @ beta), beta, omega


def prox_jacobian(op: Operators, y: Array) -> tuple[Array, float]:
    """Jacobian Pi of the prox at y, and the distance of y to the nearest kink."""
    v, m = op.v, op.ndim
    pi = np.zeros((y.size, y.size))
    z = y[:v]
    tz = op.l1 / op.rho
    pi[np.arange(v), np.arange(v)] = (np.abs(z) > tz).astype(float)
    margin = float(np.min(np.abs(np.abs(z) - tz)))
    q = y[v:].reshape(m, v)
    n = np.linalg.norm(q, axis=0)
    tq = op.tv / op.rho
    margin = min(margin, float(np.min(np.abs(n - tq))))
    degenerate = int(np.sum(np.abs(np.abs(z) - tz) < 1e-9 * max(1.0, tz)))
    degenerate += int(np.sum(np.abs(n - tq) < 1e-9 * max(1.0, tq)))
    margin = float(degenerate)  # Number of components at a kink.
    for j in np.flatnonzero(n > tq):
        idx = v + np.arange(m) * v + j
        e = q[:, j] / n[j]
        block = (1 - tq / n[j]) * (np.eye(m) - np.outer(e, e)) + np.outer(e, e)
        pi[np.ix_(idx, idx)] = block
    return pi, margin


@dataclass(frozen=True, slots=True)
class RateResult:
    rho: float
    predicted: float
    observed: float
    eig_one_multiplicity: int
    semisimple: bool
    kinks: int
    iterations_to_1e_10: int


def analyse(problem: Problem, rho: float, max_iter: int = 400_000) -> RateResult:
    """Predicted (Jacobian) and observed local rates for one rho."""
    op = build(problem, rho)
    t = np.zeros(op.K.shape[0])
    path = [t]
    for _ in range(max_iter):
        t_next = step(op, t)[0]
        path.append(t_next)
        if np.linalg.norm(t_next - t) <= 1e-15 * max(1.0, np.linalg.norm(t_next)):
            t = t_next
            break
        t = t_next
    t_star = t
    errors = np.array([np.linalg.norm(x - t_star) for x in path])
    pi, margin = prox_jacobian(op, t_star / rho)
    m_mat = rho * op.K @ op.S @ op.K.T
    n = m_mat.shape[0]
    jac = 0.5 * (np.eye(n) + (2 * m_mat - np.eye(n)) @ (2 * pi - np.eye(n)))
    eig = np.linalg.eigvals(jac)
    near_one = np.abs(eig - 1) < 1e-8
    rest = np.abs(eig[~near_one])
    predicted = float(rest.max()) if rest.size else 0.0
    mult = int(near_one.sum())
    shifted = jac - np.eye(n)
    semisimple = bool(
        np.linalg.matrix_rank(shifted, tol=1e-8)
        == np.linalg.matrix_rank(shifted @ shifted, tol=1e-8)
    )
    rel = errors / errors[0]
    window = np.flatnonzero((rel < 1e-4) & (rel > 1e-11))
    if window.size >= 20:
        k0, k1 = window[0], window[-1]
        observed = float(np.exp((np.log(errors[k1]) - np.log(errors[k0])) / (k1 - k0)))
    else:
        observed = float("nan")
    hit = np.flatnonzero(rel < 1e-10)
    return RateResult(
        rho, predicted, observed, mult, semisimple, int(margin), int(hit[0]) if hit.size else -1
    )


def main() -> None:
    """Synthetic problem of the toy table (equal weight alpha = 0.7); sweep rho."""
    grid = Grid((16, 16))
    truth = np.zeros(grid.shape)
    truth[4:12, 5:11] = 1
    rng = np.random.default_rng(485)
    b = truth.ravel() + 0.2 * rng.normal(size=grid.v)
    problem = Problem(grid, b, alpha=0.7)
    rhos = [0.1, 1.0, 10.0] + [float(r) for r in np.logspace(-1.5, 2, 15)]
    rows = []
    for rho in sorted(set(rhos)):
        r = analyse(problem, rho)
        rows.append(r)
        print(
            f"rho={r.rho:8.4f} predicted={r.predicted:.6f} observed={r.observed:.6f} "
            f"mult1={r.eig_one_multiplicity} semisimple={r.semisimple} "
            f"kinks={r.kinks} iters1e-10={r.iterations_to_1e_10}",
            flush=True,
        )
    OUT.mkdir(exist_ok=True)
    (OUT / "local_rate_synthetic_equal.json").write_text(
        json.dumps([{f: getattr(r, f) for f in r.__slots__} for r in rows], indent=1)
    )


if __name__ == "__main__":
    main()
