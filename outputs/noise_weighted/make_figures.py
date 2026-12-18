"""Step 7 (display): figures at the reference peak slices, convergence, noise, lambda grid.

Run after run_weighted.py (and optionally run_highres.py):
uv run python outputs/noise_weighted/make_figures.py
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Final

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import plotting

from common import ORIGINAL, RESULTS, ROOT, affine_of, load_array, load_nifti

LOG: Final = logging.getLogger(__name__)
FIGURES: Final = RESULTS / "figures"
W6: Final = RESULTS / "weighted_6mm"
W3: Final = RESULTS / "weighted_3mm"
T1: Final = ROOT / "outputs/figure2_t1/T1_in_EPI_space.nii.gz"
CUTS: Final = (-30, 18, 27, 36, 42)  # Two original-report slices plus reference peak slices.
VARIANTS: Final = ("ADMM original", "ADMM over-relaxed", "PDHG original", "PDHG accelerated")


def slice_panels() -> None:
    """Reference, original and weighted maps on the aligned T1 at fixed axial slices."""
    rows: list[tuple[str, Path, float, float]] = [
        (
            "Reference: nilearn z, FWE p<0.05 (3 mm)",
            RESULTS / "reference/reference_z_3mm.nii.gz",
            4.8,
            8.0,
        ),
        ("Original L1+TV, beta >= 1% (6 mm)", ORIGINAL / "l1tv_admm_effect_psc.nii.gz", 1.0, 4.0),
        ("Noise-weighted L1+TV, beta >= 1% (6 mm)", W6 / "l1+tv_noise-weighted.nii.gz", 1.0, 4.0),
    ]
    if (W3 / "l1+tv_weighted.nii.gz").exists():
        rows.append(
            ("Noise-weighted L1+TV, beta >= 1% (3 mm)", W3 / "l1+tv_weighted.nii.gz", 1.0, 4.0)
        )
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 3.1 * len(rows)))
    for ax, (title, path, low, high) in zip(axes, rows, strict=True):
        image = load_nifti(path)
        positive = nib.Nifti1Image(  # type: ignore[no-untyped-call]  # nibabel lacks annotations
            np.maximum(image.get_fdata(), 0.0), affine_of(image)
        )  # Positive effects only (listening > rest), so the colour scale is not stretched.
        plotting.plot_stat_map(
            positive,
            bg_img=str(T1),
            display_mode="z",
            cut_coords=list(CUTS),
            axes=ax,
            threshold=low,
            vmax=high,
            cmap="hot",
            symmetric_cbar=False,
            title=title,
            resampling_interpolation="nearest",
            draw_cross=False,
            annotate=True,
        )
    fig.savefig(FIGURES / "maps_on_T1.png", dpi=150)
    plt.close(fig)


def read_history(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iteration, cumulative update seconds and relative gap from one history CSV."""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    columns = ("iteration", "update_seconds", "relative_gap")
    arrays = [np.array([float(r[c]) for r in rows]) for c in columns]
    return arrays[0], arrays[1], arrays[2]


def convergence() -> None:
    """Relative gap against iterations and against update time, both problems."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, model in enumerate(("original", "weighted")):
        for name in VARIANTS:
            path = W6 / f"history_{model}_{name.replace(' ', '_')}.csv"
            iteration, seconds, gap = read_history(path)
            gap = np.maximum(gap, 1e-14)
            axes[row, 0].loglog(iteration, gap, label=name)
            axes[row, 1].loglog(np.maximum(seconds, 1e-4), gap, label=name)
        for col, xlabel in enumerate(("Iteration", "Update time (s, excludes certificates)")):
            ax = axes[row, col]
            ax.axhline(1e-6, color="k", ls="--", lw=0.8)
            ax.set(
                xlabel=xlabel, ylabel="Relative duality gap", title=f"{model.capitalize()} fidelity"
            )
            ax.grid(alpha=0.2, which="both")
            ax.legend(fontsize=8)
    fig.savefig(FIGURES / "convergence.png", dpi=150)
    plt.close(fig)


def noise_scatter() -> None:
    """Why weighting matters: large GLM effects come from noisy voxels."""
    mask = load_array(ORIGINAL / "analysis_mask.nii.gz") > 0
    b = load_array(W6 / "glm_beta_original.nii.gz")[mask]
    sigma = np.sqrt(load_array(W6 / "noise_sigma2.nii.gz")[mask])
    reference = load_array(RESULTS / "reference/reference_fwe_6mm.nii.gz")[mask] > 0
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    ax.scatter(sigma[~reference], b[~reference], s=4, c="0.6", label="Other voxels")
    ax.scatter(sigma[reference], b[reference], s=14, c="tab:red", label="Reference (FWE) voxels")
    ax.set(
        xscale="log",
        xlabel="Residual noise SD (% signal)",
        ylabel="GLM effect beta (%)",
        title="Largest |beta| sit at high noise; reference voxels do not",
    )
    ax.legend()
    fig.savefig(FIGURES / "noise_vs_beta.png", dpi=150)
    plt.close(fig)


def lambda_grid() -> None:
    """Precision of the top-k voxels over the regularization grid."""
    with (W6 / "regularization_grid.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    l1s = sorted({float(r["lambda1_over_alpha"]) for r in rows})
    tvs = sorted({float(r["lambdaTV_over_alpha_h"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, model in zip(axes, ("original", "weighted"), strict=True):
        grid = np.zeros((len(l1s), len(tvs)))
        for r in rows:
            if r["fidelity"] == model:
                i, j = (
                    l1s.index(float(r["lambda1_over_alpha"])),
                    tvs.index(float(r["lambdaTV_over_alpha_h"])),
                )
                grid[i, j] = float(r["precision_at_k"])
        image = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", origin="lower")
        for (i, j), value in np.ndenumerate(grid):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="w")
        ax.set(
            xticks=range(len(tvs)),
            xticklabels=tvs,
            yticks=range(len(l1s)),
            yticklabels=l1s,
            xlabel="lambdaTV / (alpha h)",
            ylabel="lambda1 / alpha",
            title=f"{model.capitalize()} fidelity: precision@k",
        )
    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.savefig(FIGURES / "lambda_grid.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Draw every figure."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    FIGURES.mkdir(parents=True, exist_ok=True)
    slice_panels()
    convergence()
    noise_scatter()
    lambda_grid()
    LOG.info("Figures saved to %s", FIGURES)


if __name__ == "__main__":
    main()
