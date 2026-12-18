"""Figure: ADMM local rate versus rho/alpha (synthetic) and iterations versus rho/alpha (real)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE: Final = Path(__file__).resolve().parent
SWEEP: Final = HERE.parent / "noise_weighted/results/weighted_6mm/efficiency_sweep.csv"
ALPHA_TOY: Final = 0.7


def per_decade(rate: float) -> float:
    """Iterations needed to reduce the error tenfold at a linear rate."""
    return math.log(10) / -math.log(rate)


def main() -> None:
    """Two-panel figure for the report."""
    rows = json.loads((HERE / "results/local_rate_synthetic_equal.json").read_text())
    x = [r["rho"] / ALPHA_TOY for r in rows]
    plt.rcParams.update({"font.size": 8})
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.4), constrained_layout=True)
    a.plot(
        x,
        [per_decade(r["predicted"]) for r in rows],
        "-",
        color="#1F4E79",
        label="predicted (Jacobian)",
    )
    a.plot(
        x,
        [per_decade(r["observed"]) for r in rows],
        "o",
        ms=4,
        mfc="none",
        color="#A84B14",
        label="observed",
    )
    a.set(
        xscale="log",
        yscale="log",
        xlabel=r"$\rho/\alpha$",
        ylabel="iterations per decade",
        title="(a) Synthetic, equal weight",
    )
    a.legend(frameon=False, fontsize=7)
    sweep = [
        r
        for r in csv.DictReader(SWEEP.open())
        if r["method"] == "ADMM" and r["variant"] == "original"
    ]
    for problem, style, label in (
        ("original", "s-", "equal weight"),
        ("weighted", "o-", "noise weighted"),
    ):
        pts = [
            (float(r["parameter_factor"]), int(r["first_pass_iteration"]))
            for r in sweep
            if r["problem"] == problem
        ]
        b.plot(
            *zip(*pts, strict=True),
            style,
            ms=4,
            mfc="none",
            label=label,
            color="#1F4E79" if problem == "original" else "#A84B14",
        )
    b.set(
        xscale="log",
        yscale="log",
        xlabel=r"$\rho/\alpha$",
        ylabel="iterations to pass",
        title="(b) Auditory data, 6 mm",
    )
    b.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    b.legend(frameon=False, fontsize=7)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    out = HERE.parents[1] / "docs/report/figs/fig5_admm_rate.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
