"""Step 1: field-standard reference analysis with nilearn (SPM-like defaults).

Native 3 mm realigned data, 6 mm FWHM smoothing, SPM canonical HRF, cosine drift
with a 128 s cutoff, six motion confounds, AR(1) noise, t contrast for listening,
and familywise (Bonferroni) and FDR thresholds at 0.05. This map is a reference
for agreement with standard practice, not ground truth.

Run: uv run python outputs/noise_weighted/reference_glm.py
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import asdict
from typing import Final

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm import threshold_stats_img
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import resample_to_img
from nilearn.reporting import get_clusters_table

from common import (
    HERE,
    ORIGINAL,
    RESULTS,
    TR,
    affine_of,
    load_events,
    load_motion,
    load_nifti,
    realigned_native,
    save_nifti,
)

LOG: Final = logging.getLogger(__name__)
SMOOTHING_FWHM_MM: Final = 6.0
ALPHA_LEVEL: Final = 0.05
OUT: Final = RESULTS / "reference"


def fit_reference() -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """Fit the SPM-like first-level model; return (z map, t map)."""
    bold = realigned_native()
    events = pd.DataFrame([asdict(e) for e in load_events()])
    confounds = pd.DataFrame(load_motion(), columns=[f"motion_{j}" for j in range(6)])
    model = FirstLevelModel(
        t_r=TR,
        slice_time_ref=0.0,
        hrf_model="spm",
        drift_model="cosine",
        high_pass=1.0 / 128.0,
        noise_model="ar1",
        smoothing_fwhm=SMOOTHING_FWHM_MM,
        minimize_memory=False,
    )
    model.fit(bold, events=events, confounds=confounds)
    z_map = model.compute_contrast("listening", stat_type="t", output_type="z_score")
    t_map = model.compute_contrast("listening", stat_type="t", output_type="stat")
    nib.save(model.masker_.mask_img_, OUT / "reference_mask_3mm.nii.gz")
    return z_map, t_map


def threshold_maps(z_map: nib.Nifti1Image) -> dict[str, float]:
    """Familywise (Bonferroni) and FDR thresholds on the z scale; save maps and clusters."""
    thresholds: dict[str, float] = {}
    for control in ("bonferroni", "fdr"):
        thresholded, threshold = threshold_stats_img(
            z_map, alpha=ALPHA_LEVEL, height_control=control, two_sided=False
        )
        thresholds[control] = float(threshold)
        nib.save(thresholded, OUT / f"reference_z_{control}_3mm.nii.gz")
        table = get_clusters_table(z_map, stat_threshold=threshold, cluster_threshold=5)
        table.to_csv(OUT / f"clusters_{control}.csv", index=False)
    return thresholds


def reference_on_analysis_grid(z_map: nib.Nifti1Image, threshold: float) -> int:
    """Sample the 3 mm z map at the 6 mm analysis voxel centres; keep voxels above threshold."""
    analysis_mask = load_nifti(ORIGINAL / "analysis_mask.nii.gz")
    sampled = resample_to_img(
        z_map, analysis_mask, interpolation="linear", force_resample=True, copy_header=True
    )
    z6 = np.asarray(sampled.get_fdata(), dtype=np.float64)
    inside = np.asarray(analysis_mask.get_fdata(), dtype=np.float64) > 0
    affine = affine_of(analysis_mask)
    save_nifti(z6.astype(np.float32), affine, OUT / "reference_z_6mm.nii.gz")
    reference = (z6 > threshold) & inside
    save_nifti(reference.astype(np.uint8), affine, OUT / "reference_fwe_6mm.nii.gz")
    return int(reference.sum())


def main() -> None:
    """Fit, threshold, and save the reference analysis."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    z_map, t_map = fit_reference()
    nib.save(z_map, OUT / "reference_z_3mm.nii.gz")
    nib.save(t_map, OUT / "reference_t_3mm.nii.gz")
    thresholds = threshold_maps(z_map)
    n_reference = reference_on_analysis_grid(z_map, thresholds["bonferroni"])
    summary = {
        "software": "nilearn FirstLevelModel",
        "settings": {
            "voxel_mm": 3,
            "smoothing_fwhm_mm": SMOOTHING_FWHM_MM,
            "hrf": "spm",
            "drift": "cosine, 128 s cutoff",
            "confounds": "6 rigid motion parameters from the original realignment",
            "noise_model": "ar1",
            "contrast": "listening > baseline",
        },
        "z_thresholds": thresholds,
        "max_z": float(np.max(z_map.get_fdata())),
        "n_fwe_voxels_3mm": int(np.sum(z_map.get_fdata() > thresholds["bonferroni"])),
        "n_reference_voxels_6mm": n_reference,
    }
    (OUT / "reference_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("%s", json.dumps(summary, indent=2))
    LOG.info("Saved reference analysis to %s", HERE / "results/reference")


if __name__ == "__main__":
    main()
