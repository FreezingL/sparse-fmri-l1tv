"""Small, auditable solvers for alpha/2 ||x-b||^2 + l1 ||x||_1 + tv ||Dx||_2,1.

alpha may be one number (original model) or one positive weight per voxel
(noise-weighted fidelity sum_v alpha_v/2 (x_v-b_v)^2). A scalar alpha keeps
every original code path and result unchanged.

NumPy only. Arrays are float64. D stores components as (axis, voxel).
The dense spectral solve in ADMM is deliberately limited to small verification cases.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np


class Grid:
    def __init__(self, shape, spacing=None, mask=None):
        self.shape = tuple(shape)
        self.spacing = tuple(spacing or [1.0] * len(shape))
        self.mask = np.ones(shape, bool) if mask is None else np.asarray(mask, bool)
        if self.mask.shape != self.shape or len(self.spacing) != len(shape):
            raise ValueError('Grid dimensions do not match')
        if any(h <= 0 for h in self.spacing) or not self.mask.any():
            raise ValueError('Positive spacing and a nonempty mask are required')
        self.v = int(self.mask.sum())
        self.ndim = len(shape)
        ids = np.full(shape, -1, int)
        ids[self.mask] = np.arange(self.v)
        self.edges = []
        for axis, h in enumerate(self.spacing):
            lo = [slice(None)] * self.ndim
            hi = lo.copy()
            lo[axis] = slice(None, -1)
            hi[axis] = slice(1, None)
            a, c = ids[tuple(lo)], ids[tuple(hi)]
            valid = (a >= 0) & (c >= 0)
            self.edges.append((a[valid], c[valid], h))
        self.norm_bound = float(np.sqrt(4 * sum(h**-2 for h in self.spacing)))

    def D(self, x):
        q = np.zeros((self.ndim, self.v))
        for axis, (a, c, h) in enumerate(self.edges):
            q[axis, a] = (x[c] - x[a]) / h
        return q

    def DT(self, q):
        x = np.zeros(self.v)
        for axis, (a, c, h) in enumerate(self.edges):
            np.add.at(x, a, -q[axis, a] / h)
            np.add.at(x, c, q[axis, a] / h)
        return x

    def dense_D(self):
        d = np.zeros((self.ndim * self.v, self.v))
        for axis, (a, c, h) in enumerate(self.edges):
            row = axis * self.v + a
            d[row, a] = -1 / h
            d[row, c] = 1 / h
        return d


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def shrink(q, t):
    n = np.linalg.norm(q, axis=0)
    scale = np.maximum(0, 1 - t / np.maximum(n, np.finfo(float).tiny))
    return q * scale


@dataclass
class Problem:
    grid: Grid
    b: np.ndarray
    alpha: float | np.ndarray = .7
    l1: float = .08
    tv: float = .12

    def __post_init__(self):
        self.b = np.asarray(self.b, dtype=np.float64).reshape(-1)
        alpha = np.asarray(self.alpha, dtype=np.float64)
        if alpha.ndim == 1:
            self.alpha = alpha  # One weight per voxel.
        if (alpha.ndim > 1 or alpha.size not in (1, self.b.size) or self.b.size != self.grid.v
                or np.any(alpha <= 0) or min(self.l1, self.tv) < 0):
            raise ValueError('Invalid problem parameters')
        self.mu = float(np.min(alpha))  # Strong convexity constant of the objective.

    def half_weighted_sq(self, r):
        """alpha/2 ||r||^2, or sum_v alpha_v/2 r_v^2 for per-voxel weights."""
        if np.ndim(self.alpha) == 0:
            return self.alpha / 2 * np.sum(r**2)
        return np.sum(self.alpha * r**2) / 2

    def half_inverse_weighted_sq(self, h):
        """||h||^2/(2 alpha), or sum_v h_v^2/(2 alpha_v); conjugate of the quadratic."""
        if np.ndim(self.alpha) == 0:
            return h @ h / (2 * self.alpha)
        return np.sum(h * h / self.alpha) / 2

    def project(self, p):
        if self.tv == 0:
            return np.zeros_like(p)
        return p / np.maximum(1, np.linalg.norm(p, axis=0) / self.tv)

    def prox_g(self, a, tau):
        scale = 1 + tau * self.alpha
        return soft((a + tau * self.alpha * self.b) / scale, tau * self.l1 / scale)

    def objective(self, x):
        return float(self.half_weighted_sq(x-self.b) + self.l1 * np.abs(x).sum()
                     + self.tv * np.linalg.norm(self.grid.D(x), axis=0).sum())

    def certificate(self, x, p):
        p = self.project(p)
        dtp = self.grid.DT(p)
        s = np.clip(self.alpha * self.b - dtp, -self.l1, self.l1)
        h = s + dtp
        dual = float(self.b @ h - self.half_inverse_weighted_sq(h))
        primal = self.objective(x)
        gap = primal - dual
        if gap < -1e-10 * max(1, abs(primal), abs(dual)):
            raise ArithmeticError(f'Invalid negative gap: {gap}')
        # Raw gaps are retained in logs, including tiny floating point negatives.
        scale = max(1, abs(primal), abs(dual))
        rb = np.linalg.norm(x - self.prox_g(x - dtp, 1)) / max(1, np.linalg.norm(x))
        rp = np.linalg.norm(p - self.project(p + self.grid.D(x))) / max(1, np.linalg.norm(p))
        return dict(objective=primal, dual=dual, gap=gap, relative_gap=gap / scale,
                    kkt_residual=float(np.hypot(rb, rp)))


def record(problem, k, x, p, ax, ap, best, update_seconds, **extras):
    last = problem.certificate(x, p)
    avg = problem.certificate(ax, ap)
    best = min(best, last['gap'])
    row = dict(iteration=k, **last, average_gap=avg['gap'], best_gap=best,
               update_seconds=update_seconds, **extras)
    return row, best


def admm(problem, rho=1.0, iterations=4000, observer=None, relaxation=1.0):
    """Optional observer receives read-only-by-convention iterate views for proof audits.

    relaxation=1 is the original method; values in (1, 2) give over-relaxed ADMM
    (Boyd et al. 2011, Section 3.4.3; Eckstein and Bertsekas 1992).
    """
    if rho <= 0 or not 0 < relaxation < 2:
        raise ValueError('rho must be positive and relaxation in (0, 2)')
    g, a = problem.grid, problem.alpha
    t0 = perf_counter()
    d = g.dense_D()
    if np.ndim(a) == 0:
        eigenvalues, Q = np.linalg.eigh(d.T @ d)
        denom = a + rho * (1 + eigenvalues)
        def solve(rhs): return Q @ ((Q.T @ rhs) / denom)
    else:  # Per-voxel weights: diag(a) does not commute with D^T D.
        inverse = np.linalg.inv(np.diag(a + rho) + rho * (d.T @ d))
        def solve(rhs): return inverse @ rhs
    setup_seconds = perf_counter() - t0
    x = np.zeros(g.v)
    z, uz = x.copy(), x.copy()
    q = np.zeros((g.ndim, g.v))
    uq = q.copy()
    ax, ap = x.copy(), q.copy()
    rows, best, elapsed = [], np.inf, 0.
    max_linear_residual = 0.
    for k in range(1, iterations + 1):
        t0 = perf_counter()
        zo, qo, uzo, uqo = z, q, uz, uq
        rhs = a * problem.b + rho * (z-uz + g.DT(q-uq))
        x = solve(rhs)
        dx = g.D(x)
        xr = relaxation*x + (1-relaxation)*zo  # Equal to x when relaxation=1.
        dr = relaxation*dx + (1-relaxation)*qo
        z = soft(xr + uz, problem.l1 / rho)
        q = shrink(dr + uq, problem.tv / rho)
        uz = uz + xr-z
        uq = uq + dr-q
        elapsed += perf_counter() - t0
        p = rho * uq
        ax += (x-ax) / k
        ap += (p-ap) / k
        primal_residual = float(np.sqrt(np.sum((x-z)**2) + np.sum((dx-q)**2)))
        dual_residual = float(rho * np.linalg.norm(z-zo + g.DT(q-qo)))
        if k == 1 or k == iterations:
            residual = (a+rho)*x + rho*g.DT(dx) - rhs
            max_linear_residual = max(max_linear_residual, float(np.linalg.norm(residual)/max(1, np.linalg.norm(rhs))))
        row, best = record(problem, k, x, p, ax, ap, best, elapsed,
                           primal_residual=primal_residual, dual_residual=dual_residual)
        rows.append(row)
        if observer is not None:
            observer(dict(iteration=k, x=x, z=z, q=q, uz=uz, uq=uq,
                          z_old=zo, q_old=qo, uz_old=uzo, uq_old=uqo))
    return dict(x=x, p=p, average_x=ax, average_p=ap, history=rows,
                setup_seconds=setup_seconds, max_linear_residual=max_linear_residual,
                label=f'ADMM rho={rho:g}', parameters=dict(rho=rho, relaxation=relaxation))


def pdhg(problem, ratio=1.0, iterations=4000, safety=.95, observer=None, accelerate=False,
         tolerance=None):
    """Fixed-step PDHG (theta=1). accelerate=True uses Chambolle-Pock Algorithm 2,
    which adapts tau, sigma and theta using the strong convexity constant problem.mu.
    tolerance=(relative_gap, kkt_residual) stops at the first iterate meeting both.
    """
    if ratio <= 0 or not 0 < safety < 1:
        raise ValueError('Positive tau/sigma ratio and safety in (0,1) are required')
    g = problem.grid
    tau = safety * np.sqrt(ratio) / g.norm_bound
    sigma = safety / (np.sqrt(ratio) * g.norm_bound)
    tau0, sigma0 = tau, sigma
    x = np.zeros(g.v)
    xhat = x.copy()  # Extrapolation, not an ergodic average.
    p = np.zeros((g.ndim, g.v))
    ax, ap = x.copy(), p.copy()
    rows, best, elapsed = [], np.inf, 0.
    for k in range(1, iterations + 1):
        if observer is not None:
            xo, po, delta_old = x, p, xhat-x
        t0 = perf_counter()
        p = problem.project(p + sigma*g.D(xhat))
        xn = problem.prox_g(x - tau*g.DT(p), tau)
        if accelerate:
            theta = 1 / np.sqrt(1 + 2*problem.mu*tau)
            tau, sigma = theta*tau, sigma/theta
            xhat = xn + theta*(xn - x)
        else:
            xhat = 2*xn - x
        x = xn
        elapsed += perf_counter() - t0
        ax += (x-ax) / k
        ap += (p-ap) / k
        row, best = record(problem, k, x, p, ax, ap, best, elapsed,
                           primal_residual=float('nan'), dual_residual=float('nan'))
        rows.append(row)
        if observer is not None:
            observer(dict(iteration=k, x=x, p=p, x_old=xo, p_old=po,
                          delta_old=delta_old, tau=tau, sigma=sigma, c=safety))
        if tolerance is not None and row['relative_gap'] <= tolerance[0] and row['kkt_residual'] <= tolerance[1]:
            break
    return dict(x=x, p=p, average_x=ax, average_p=ap, history=rows, setup_seconds=0.,
                label=f'PDHG tau/sigma={ratio:g}' + (' accelerated' if accelerate else ''),
                parameters=dict(tau=tau0, sigma=sigma0, theta=1, safety_product=safety**2,
                                accelerated=accelerate))
