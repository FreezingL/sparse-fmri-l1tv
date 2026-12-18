"""Shared paths and data loaders for the noise-weighted extension.

Nothing here refits the original model; it only reloads inputs the original
pipeline already produced (preprocessed data, saved rigid transforms, design).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import nibabel as nib
import numpy as np
import numpy.typing as npt
import SimpleITK as sitk

ROOT: Final = Path(os.environ.get("BIOE485_WORKSPACE", str(Path(__file__).resolve().parents[2])))
CACHE: Final = ROOT / "work/data/spm_auditory"
BIDS: Final = CACHE / "MoAEpilot"
ORIGINAL: Final = ROOT / "outputs/real_demo/results"
HERE: Final = Path(__file__).resolve().parent
RESULTS: Final = HERE / "results"
TR: Final = 7.0
N_VOLUMES: Final = 84
REFERENCE_VOLUME: Final = 42
MOTION_NAMES: Final = ("rx_rad", "ry_rad", "rz_rad", "tx_mm", "ty_mm", "tz_mm")

sys.path.insert(0, str(ROOT / "outputs/math_demo"))
sys.path.insert(0, str(ROOT / "outputs/real_demo"))

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Event:
    """One BIDS event row."""

    onset: float
    duration: float
    trial_type: str


def load_events() -> list[Event]:
    """Read the BIDS events file exactly as stored (no time shift)."""
    path = BIDS / "sub-01/func/sub-01_task-auditory_events.tsv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [Event(float(r["onset"]), float(r["duration"]), r["trial_type"]) for r in rows]


def load_motion() -> FloatArray:
    """Rigid parameters estimated by the original realignment, shape (84, 6)."""
    motion = np.asarray(np.load(CACHE / "preprocessed_v1.npz")["motion"], dtype=np.float64)
    if motion.shape != (N_VOLUMES, 6):
        raise ValueError(f"Unexpected motion shape {motion.shape}")
    return motion


def load_original_summary() -> dict[str, object]:
    """The original run's summary.json (read-only)."""
    data = json.loads((ORIGINAL / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("summary.json must hold an object")
    return data


def load_nifti(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI file, narrowing nibabel's generic image type."""
    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image):
        raise TypeError(f"{path} is not a NIfTI-1 image")
    return image


def load_array(path: Path) -> FloatArray:
    """Voxel data of a NIfTI file as float64."""
    return np.asarray(load_nifti(path).get_fdata(), dtype=np.float64)


def affine_of(image: nib.Nifti1Image) -> FloatArray:
    """The image's voxel-to-world affine as a float64 array."""
    return np.asarray(image.affine, dtype=np.float64)


def save_nifti(array: npt.ArrayLike, affine: FloatArray, path: Path) -> nib.Nifti1Image:
    """Write an array with the given affine and return the image."""
    image = nib.Nifti1Image(np.asarray(array), affine)  # type: ignore[no-untyped-call]  # nibabel lacks annotations here
    nib.save(image, path)
    return image


def voxel_to_world(affine: FloatArray, voxels: npt.ArrayLike) -> FloatArray:
    """Apply a 4x4 affine to integer voxel coordinates, shape (n, 3)."""
    points = np.asarray(voxels, dtype=np.float64)
    return np.asarray(points @ affine[:3, :3].T + affine[:3, 3], dtype=np.float64)


def _to_sitk(array: npt.NDArray[np.float32], affine: FloatArray) -> sitk.Image:
    """Same RAS-to-LPS convention as run_real.to_sitk."""
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32).transpose(2, 1, 0))
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    lps = np.diag([-1.0, -1.0, 1.0])
    image.SetSpacing(tuple(float(s) for s in spacing))
    image.SetOrigin(tuple(float(o) for o in lps @ affine[:3, 3]))
    image.SetDirection(tuple(float(d) for d in (lps @ affine[:3, :3] / spacing).ravel()))
    return image


def realigned_native() -> nib.Nifti1Image:
    """Native 3 mm BOLD series realigned with the original saved rigid transforms.

    Cached in the data folder; no new registration is estimated.
    """
    target = CACHE / "realigned_native_3mm.nii.gz"
    if target.exists():
        return load_nifti(target)
    source = load_nifti(BIDS / "sub-01/func/sub-01_task-auditory_bold.nii")
    raw = nib.as_closest_canonical(source)  # type: ignore[no-untyped-call]  # nibabel lacks annotations here
    array = raw.get_fdata(dtype=np.float32)
    affine = np.asarray(raw.affine, dtype=np.float64)
    reference = _to_sitk(array[..., REFERENCE_VOLUME], affine)
    out = np.empty(array.shape, dtype=np.float32)
    for t in range(array.shape[3]):
        transform = sitk.ReadTransform(str(CACHE / "rigid_transforms" / f"volume_{t:03d}.tfm"))
        moving = _to_sitk(array[..., t], affine)
        aligned = sitk.Resample(
            moving, reference, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
        )
        out[..., t] = sitk.GetArrayFromImage(aligned).transpose(2, 1, 0)
    return save_nifti(out, affine, target)
