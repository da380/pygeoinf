"""Part E, the evidence: which prior the data favour.

The data of part D (the same truth, the same gauges and tracks, the same
noise) are compared under a grid of isotropic Robin priors in the length
``l`` and the smoothness ``nu``, and, at the truth's ``l`` and ``nu``, under
four priors that differ in anisotropy and coastal treatment: the
coast-following Robin prior (the truth's own family), the isotropic Robin
prior, the isotropic Neumann prior and the extension. Each is the library's
``log_evidence`` of a ``LinearGaussianInversion``, an ``Estimate``: the
misfit, ``<d, S^-1 d>`` with ``S = A Q A* + R`` the data's prior covariance,
and the volume ``log det S``, both from the data-space matrix, which is
small: one covariance application a datum forms it, and it is formed twice,
once by the Cholesky solver for the misfit and once by the dense
log-determinant, the library keeping no matrix it has probed. The two halves
are printed beside the total, since they say different things: whether the
data are surprising under the prior, and how much freedom the prior had to
make them so.

The evidence's mesh is an option of its own (``--evidence-refinements``),
never finer than the working mesh: the truth and the data are always the
working mesh's, and the priors compared live on the evidence's.

``python evidence.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import CholeskySolver, LinearGaussianInversion
from src import data as dt
from src import domain as dm
from src.coast import coast_field
from src.common import parse, save, tidy
from src.experiment import experiment
from src.native import mfemfields as mf
from src.priors import prior_of
from src.scale import FULL, QUICK, Scale
from src.space import space_of


def _evidence(problem: Any, prior: Any, data: Any, /) -> tuple[float, float, float]:
    """The log evidence and its two halves, the misfit and ``log det S``."""
    inversion = LinearGaussianInversion(problem, prior.measure, solver=CholeskySolver())
    misfit, volume = inversion.evidence_terms(data)
    total = inversion.log_evidence(data)
    return float(total.value), float(misfit), float(volume.value)


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part E and return its numbers."""
    started = time.perf_counter()
    print(f"Part E, the evidence ({scale.name} scale)")
    ex = experiment(scale)
    refinements = min(scale.evidence_refinements, scale.refinements)
    if refinements == scale.refinements:
        main, space = ex.main, ex.space
        field = ex.field
    else:
        main = dm.build(dm.main_layout(scale), scale, refinements=refinements)
        space = space_of(main, scale)
        field = coast_field(
            main.hierarchy,
            length=scale.length,
            along=scale.along_length,
            band=scale.coastal_band,
            solver_rtol=scale.solver_rtol,
        )
    observed = dt.observations(space, ex.gauges, ex.tracks, scale)
    problem = observed.problem
    data = problem.data_space.from_components(
        ex.observed.problem.data_space.to_components(ex.data)
    )
    print(
        f"  {observed.count} data; the truth and the data on the mesh of "
        f"{scale.refinements} refinements, the priors compared on "
        f"{refinements} ({space.dim} degrees of freedom)"
    )

    # The grid of isotropic Robin priors.
    grid = np.full(
        (len(scale.evidence_lengths), len(scale.evidence_smoothness)), np.nan
    )
    terms = {}
    for i, length in enumerate(scale.evidence_lengths):
        for j, smoothness in enumerate(scale.evidence_smoothness):
            mf.reset_solves()
            clock = time.perf_counter()
            prior = prior_of(
                space, scale, coast="robin", length=length, smoothness=smoothness
            )
            total, misfit, volume = _evidence(problem, prior, data)
            grid[i, j] = total
            terms[(length, smoothness)] = (total, misfit, volume)
            print(
                f"  isotropic Robin, l = {length:5g} km, nu = {smoothness:4g}: log "
                f"evidence {total:9.2f} (misfit {misfit:8.2f}, log det S {volume:9.2f}); "
                f"{time.perf_counter() - clock:5.1f} s, {mf.solves()} solves"
            )

    # Anisotropy and coastal treatment at the truth's length and smoothness.
    variants = {
        "coast-following Robin": dict(coast="robin", coast_tensor=field.tensor),
        "isotropic Robin": dict(coast="robin"),
        "isotropic Neumann": dict(coast="neumann"),
        "extension": dict(coast="extension"),
    }
    compared = {}
    for name, options in variants.items():
        clock = time.perf_counter()
        prior = prior_of(space, scale, **options)
        total, misfit, volume = _evidence(problem, prior, data)
        compared[name] = (total, misfit, volume)
        print(
            f"  {name:22s} at l = {scale.length:g} km, nu = {scale.smoothness:g}: log "
            f"evidence {total:9.2f} (misfit {misfit:8.2f}, log det S {volume:9.2f}); "
            f"{time.perf_counter() - clock:5.1f} s"
        )

    best = max(np.nanmax(grid), max(value[0] for value in compared.values()))
    print(
        "  the log evidence against the best of all (a difference of 3 is a factor of 20):"
    )
    header = "".join(f"  nu = {nu:<6g}" for nu in scale.evidence_smoothness)
    print(f"    l (km) {header}")
    for i, length in enumerate(scale.evidence_lengths):
        row = "".join(f"  {grid[i, j] - best:10.2f}" for j in range(grid.shape[1]))
        print(f"    {length:6g} {row}")
    for name, (total, _, _) in compared.items():
        print(f"    {name:22s} {total - best:10.2f}")

    _figures(scale, outdir, grid, compared, best)
    print(f"  part E: {time.perf_counter() - started:.1f} s")
    return {
        "grid": grid,
        "terms": terms,
        "compared": compared,
        "best": best,
        "count": observed.count,
    }


def _figures(
    scale: Scale,
    outdir: pathlib.Path,
    grid: np.ndarray,
    compared: dict,
    best: float,
) -> None:
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(15, 5.4),
        gridspec_kw=dict(width_ratios=(1.1, 1.0)),
        layout="constrained",
    )
    relative = grid - best
    floor = min(float(np.nanmin(relative)), -10.0)
    image = left.imshow(
        relative,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=floor,
        vmax=0.0,
    )
    for i in range(relative.shape[0]):
        for j in range(relative.shape[1]):
            value = relative[i, j]
            left.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value < 0.5 * floor else "black",
            )
    left.set_xticks(range(len(scale.evidence_smoothness)))
    left.set_xticklabels([f"{nu:g}" for nu in scale.evidence_smoothness])
    left.set_yticks(range(len(scale.evidence_lengths)))
    left.set_yticklabels([f"{length:g}" for length in scale.evidence_lengths])
    left.set_xlabel("smoothness nu")
    left.set_ylabel("length l (km)")
    left.set_title(
        "isotropic Robin priors: log evidence against the best of all", fontsize=11
    )
    fig.colorbar(image, ax=left, shrink=0.85)

    names = list(compared)
    values = [compared[name][0] - best for name in names]
    positions = np.arange(len(names))[::-1]
    right.barh(positions, values, color="#1f5fa8", height=0.55)
    for position, value in zip(positions, values):
        inside = value < -1.0
        right.text(
            0.5 * value if inside else min(value, 0.0) - 0.1,
            position,
            f"{value:.1f}",
            va="center",
            ha="center" if inside else "right",
            fontsize=10,
            color="white" if inside else "black",
        )
    right.set_yticks(positions)
    right.set_yticklabels(names)
    right.axvline(0.0, color="black", lw=0.8)
    right.set_xlabel("log evidence against the best of all")
    right.set_title(
        f"at the truth's l = {scale.length:g} km, nu = {scale.smoothness:g}",
        fontsize=11,
    )
    tidy(right)
    save(
        fig,
        outdir / "evidence.png",
        title=f"random_fields, part E: the evidence ({scale.name})",
    )


def main() -> None:
    """Run part E from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
