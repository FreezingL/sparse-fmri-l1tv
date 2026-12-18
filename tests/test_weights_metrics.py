"""Tests for noise weights and localization metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from metrics import VoxelContext, edge_layer, localization, low_tsnr, top_positive
from weights import noise_weights, percent_signal, residual_variance, whitening_matrix

Array = np.ndarray[Any, np.dtype[np.float64]]


def synthetic_series(noise_sd: Array, n_times: int = 120) -> tuple[Array, Array]:
    """White-noise voxels with known SD and a block task, plus intercept."""
    rng = np.random.default_rng(3)
    task = (np.arange(n_times) // 6 % 2).astype(float)
    design = np.column_stack([task, np.ones(n_times)])
    y = 2.0 * task[:, None] + rng.normal(size=(n_times, noise_sd.size)) * noise_sd
    return y, design


def test_whitening_matches_original_form() -> None:
    w = whitening_matrix(0.3, 4)
    assert w[0, 0] == pytest.approx(np.sqrt(1 - 0.09))
    assert w[1, 0] == pytest.approx(-0.3)
    assert w[1, 1] == pytest.approx(1.0)


def test_residual_variance_recovers_noise() -> None:
    sd = np.array([0.5, 1.0, 4.0])
    y, design = synthetic_series(sd, n_times=4000)
    sigma2, dof = residual_variance(y, design, 0.0)
    assert dof == 4000 - 2
    np.testing.assert_allclose(np.sqrt(sigma2), sd, rtol=0.05)


def test_weights_inverse_to_variance_and_median_preserved() -> None:
    sd = np.linspace(0.5, 5.0, 41)
    y, design = synthetic_series(sd, n_times=2000)
    nw = noise_weights(y, design, 0.0, alpha=0.2)
    assert np.median(nw.alpha) == pytest.approx(0.2)
    np.testing.assert_allclose(nw.alpha * nw.sigma2_floored, 0.2 * np.median(nw.sigma2_floored))
    expected = 1 / np.maximum(sd**2, nw.sigma2_floored.min())
    assert np.corrcoef(nw.alpha, expected)[0, 1] > 0.95  # Noisier voxels get smaller weights.
    assert nw.sigma2_floored.min() == pytest.approx(np.percentile(nw.sigma2, 5.0))


def test_noise_weights_reject_bad_alpha() -> None:
    y, design = synthetic_series(np.ones(3))
    with pytest.raises(ValueError):
        noise_weights(y, design, 0.0, alpha=0.0)


def test_percent_signal() -> None:
    data = np.array([[[[1.0, 3.0]]], [[[2.0, 2.0]]]])
    mask = np.ones((2, 1, 1), bool)
    np.testing.assert_allclose(percent_signal(data, mask), [[-50.0, 0.0], [50.0, 0.0]])


def test_edge_layer_cube() -> None:
    mask = np.zeros((5, 5, 5), bool)
    mask[1:4, 1:4, 1:4] = True
    edge = edge_layer(mask, 6.0)
    assert edge.sum() == 26  # Only the centre of the 3x3x3 cube is interior.


def test_low_tsnr_percentile() -> None:
    assert low_tsnr(np.arange(10.0), 30.0).sum() == 3


def test_top_positive_skips_nonpositive() -> None:
    np.testing.assert_array_equal(top_positive(np.array([0.0, 3.0, -1.0, 2.0]), 3), [1, 3])


def context(reference: list[bool]) -> VoxelContext:
    n = len(reference)
    world = np.column_stack([np.arange(n) * 6.0, np.zeros(n), np.zeros(n)])
    return VoxelContext(np.array(reference), np.zeros(n, bool), np.zeros(n, bool), world)


def test_localization_perfect_and_miss() -> None:
    ctx = context([False, True, True, False])
    perfect = localization(np.array([0.1, 3.0, 2.0, 0.5]), ctx)
    assert perfect.precision_at_k == 1.0
    assert perfect.peak_distance_to_reference_mm == 0.0
    miss = localization(np.array([5.0, 0.0, 0.0, 4.0]), ctx)
    assert miss.precision_at_k == 0.0
    assert miss.peak_distance_to_reference_mm == pytest.approx(6.0)


def test_localization_requires_reference() -> None:
    with pytest.raises(ValueError):
        localization(np.ones(3), context([False, False, False]))
