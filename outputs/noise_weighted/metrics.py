"""Step 6: localization metrics against the field-standard reference map.

The reference (nilearn, familywise-corrected) is agreement with standard practice,
not ground truth. All metrics use positive effects (listening > rest) only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
from scipy import ndimage

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class VoxelContext:
    """Per-voxel facts used by every metric; arrays are in flat mask order."""

    reference: BoolArray
    edge: BoolArray
    low_tsnr: BoolArray
    world_mm: FloatArray


@dataclass(frozen=True, slots=True)
class LocalizationMetrics:
    """Summary of where a map puts its largest positive effects."""

    k: int
    n_positive: int
    precision_at_k: float
    edge_fraction_at_k: float
    low_tsnr_fraction_at_k: float
    peak_value: float
    peak_mm: tuple[float, float, float]
    peak_distance_to_reference_mm: float
    peak_is_edge: bool
    peak_is_low_tsnr: bool
    max_abs_value: float

    def as_dict(self) -> dict[str, object]:
        """Plain dictionary for JSON or CSV output."""
        return asdict(self)


def edge_layer(mask: npt.NDArray[np.bool_], spacing_mm: float) -> BoolArray:
    """Voxels within one voxel of the mask background (original audit definition)."""
    distance = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing_mm)
    inner = np.asarray(distance, dtype=np.float64)[1:-1, 1:-1, 1:-1][mask]
    return inner <= spacing_mm + 1e-8


def low_tsnr(tsnr: FloatArray, percentile: float = 10.0) -> BoolArray:
    """Voxels whose temporal SNR lies below the given within-mask percentile."""
    return tsnr < np.percentile(tsnr, percentile)


def top_positive(values: FloatArray, k: int) -> npt.NDArray[np.intp]:
    """Indices of the k largest strictly positive values (fewer if not enough)."""
    order = np.argsort(-values, kind="stable")
    positive = order[values[order] > 0]
    return positive[:k]


def localization(values: FloatArray, context: VoxelContext) -> LocalizationMetrics:
    """Compare the strongest positive voxels of one map with the reference set.

    Args:
        values: One map in flat mask order (effects in percent or z values).
        context: Reference set, edge layer, low-tSNR set and coordinates.

    Returns:
        Precision of the top-k positive voxels with k equal to the reference size,
        plus peak location diagnostics.
    """
    k = int(context.reference.sum())
    if k == 0:
        raise ValueError("Reference set is empty")
    top = top_positive(values, k)
    peak = int(np.argmax(values))
    ref_points = context.world_mm[context.reference]
    distance = float(np.min(np.linalg.norm(ref_points - context.world_mm[peak], axis=1)))
    denominator = max(len(top), 1)
    return LocalizationMetrics(
        k=k,
        n_positive=int(np.sum(values > 0)),
        precision_at_k=float(np.sum(context.reference[top]) / k),
        edge_fraction_at_k=float(np.sum(context.edge[top]) / denominator),
        low_tsnr_fraction_at_k=float(np.sum(context.low_tsnr[top]) / denominator),
        peak_value=float(values[peak]),
        peak_mm=(
            float(context.world_mm[peak, 0]),
            float(context.world_mm[peak, 1]),
            float(context.world_mm[peak, 2]),
        ),
        peak_distance_to_reference_mm=distance,
        peak_is_edge=bool(context.edge[peak]),
        peak_is_low_tsnr=bool(context.low_tsnr[peak]),
        max_abs_value=float(np.max(np.abs(values))),
    )
