"""Step 2: per-voxel noise variance and fidelity weights alpha_v.

With the original design and AR(1) whitening, voxel v has its own residual
variance sigma_v^2. The Gaussian likelihood then gives the fidelity

    sum_v (x~'x~ / sigma_v^2) / 2 * (beta_v - b_v)^2,

so each voxel gets alpha_v proportional to 1/sigma_v^2. We scale so that a voxel
with the median noise keeps the original alpha; lambda1 and lambdaTV keep their
original meaning for a typical voxel. Very small sigma_v are floored at a low
percentile so a handful of nearly constant voxels cannot dominate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
FLOOR_PERCENTILE: Final = 5.0


@dataclass(frozen=True, slots=True)
class NoiseWeights:
    """Residual noise and the resulting fidelity weights, one entry per voxel."""

    sigma2: FloatArray
    sigma2_floored: FloatArray
    alpha: FloatArray
    dof: int


def whitening_matrix(ar1: float, n_times: int) -> FloatArray:
    """Stationary AR(1) whitening, identical to run_real.prepare_problem."""
    w = np.eye(n_times) - ar1 * np.eye(n_times, k=-1)
    w[0, 0] = np.sqrt(1 - ar1**2)
    return w


def residual_variance(y: FloatArray, design: FloatArray, ar1: float) -> tuple[FloatArray, int]:
    """Whitened GLS residual variance per voxel and its degrees of freedom.

    Args:
        y: Signal in percent of the temporal mean, shape (times, voxels).
        design: Task regressor followed by nuisance regressors, shape (times, p).
        ar1: Shared AR(1) coefficient of the original model.

    Returns:
        Residual variance per voxel and the residual degrees of freedom.
    """
    w = whitening_matrix(ar1, y.shape[0])
    wx, wy = w @ design, w @ y
    coefficients = np.linalg.lstsq(wx, wy, rcond=None)[0]
    residual = wy - wx @ coefficients
    dof = y.shape[0] - int(np.linalg.matrix_rank(wx))
    if dof <= 0:
        raise ValueError("Design leaves no residual degrees of freedom")
    return np.sum(residual**2, axis=0) / dof, dof


def noise_weights(y: FloatArray, design: FloatArray, ar1: float, alpha: float) -> NoiseWeights:
    """Per-voxel fidelity weights scaled so the median-noise voxel keeps alpha.

    Args:
        y: Signal in percent of the temporal mean, shape (times, voxels).
        design: Task regressor followed by nuisance regressors.
        ar1: Shared AR(1) coefficient.
        alpha: Original common fidelity weight.

    Returns:
        Noise variances (raw and floored) and weights alpha_v.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    sigma2, dof = residual_variance(y, design, ar1)
    floor = np.percentile(sigma2, FLOOR_PERCENTILE)
    floored = np.maximum(sigma2, floor)
    weights = alpha * np.median(floored) / floored
    return NoiseWeights(sigma2=sigma2, sigma2_floored=floored, alpha=weights, dof=dof)


def percent_signal(data: npt.NDArray[np.floating], mask: npt.NDArray[np.bool_]) -> FloatArray:
    """Masked 4D data as percent change from each voxel's temporal mean, shape (times, voxels)."""
    series = np.asarray(data[mask], dtype=np.float64).T
    return 100.0 * (series / series.mean(axis=0) - 1.0)
