"""Part B, the boundary: what the SPDE's coastal condition does to a prior,
and two remedies.

The four treatments of ``priors.py`` (in ``miniapps/sea``), each a Matérn
prior with the scale's length and smoothness on the main map:

- Neumann, the natural condition: the variance doubles at a straight coast,
  ``sigma^2 (1 + rho(2d))`` at distance ``d`` (an even image), more in a bay
  and less round a headland or an island;
- Dirichlet: ``sigma^2 (1 - rho(2d))``, zero at the coast (an odd image);
- extension: the field of the whole torus, continents filled, restricted to
  the sea, exactly stationary up to the coast, and correlated across land;
- Robin, ``c / l + kappa / 2`` with the library's ``c = 0.7`` and the coast's
  curvature, which keeps the correlation in the water; the library's ``c``
  is set for the operator's first power, and for a covariance
  ``A^-(nu + 1)`` it damps, halving the variance at a straight coast.

Shown three ways: each prior's standard deviation sampled over the map;
exact variance profiles, normal to a straight coast on the channel alone
against the images and radially from the island on the island alone against
the library's annulus (``pygeoinf.disk``, no inner padding, the natural
condition or the same Robin coefficient); and the covariance with a point
beside the west continent's headland under Robin and under extension, which
goes round the headland or straight through it: the extension's drawn over
the whole torus, land included, where its field lives.

``python boundary.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import disk
from src import domain as dm
from src.common import draw_land, frame_map, land_polygons, parse, part_rng, save, tidy
from src.native import mfemfields as mf
from src.priors import COASTS, correlation, prior_of
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid, point_evaluation, space_of

# The distances of the exact profiles from the coast, km.
DISTANCES = np.arange(0.0, 601.0, 25.0)
# The straight coast's profile: north from the south coast at this x.
PROFILE_X = 1600.0
SOUTH_COAST = 200.0
# The headland of the west continent, and the points either side of it.
HEADLAND = -0.35 * math.pi
BESIDE = 0.55
OFFSHORE = 40.0
TITLES = {
    "neumann": "Neumann",
    "robin": "Robin, c = 0.7 with curvature",
    "dirichlet": "Dirichlet",
    "extension": "extension, the whole torus restricted",
}


def _variances(prior: Any, space: Any, points: np.ndarray, /) -> np.ndarray:
    """The exact pointwise variance at each point: one covariance application
    a point, ``(P Q P* e_j)_j``."""
    evaluation = point_evaluation(space, points)
    out = np.empty(len(points))
    for j in range(len(points)):
        unit = np.zeros(len(points))
        unit[j] = 1.0
        out[j] = evaluation(prior.measure.covariance(evaluation.adjoint(unit)))[j]
    return out


def _annulus(
    scale: Scale, coast: str, eta: float, distances: np.ndarray, /
) -> np.ndarray:
    """The variance at distances from the island's coast in the library's
    annulus: inner radius the island's, no inner padding, the natural
    condition there or the Robin coefficient ``c / l - 1 / 2R``."""
    radius = dm.ISLAND_RADIUS
    outer = radius + 1500.0
    length = scale.length
    if coast == "neumann":
        boundary: Any = None
    else:
        boundary = (
            scale.robin_constant / length - 0.5 / radius,
            scale.robin_constant / length + 0.5 / outer,
        )
    # More radial modes than the default truncation keeps: with them the
    # annulus is converged to 1e-5, without them it is off by 2e-4.
    space = disk.Sobolev(
        96,
        2.0,
        length,
        radius=outer,
        inner_radius=radius,
        padding=(0.0, 6.0 * length),
        boundary=boundary,
        max_eigenvalue=400.0,
    )
    # The measure's order is counted from the space's own (two here): an L^2
    # covariance eta^2 A^-(nu + 1) is order nu + 1 - 2 on it.
    measure = space.sobolev_measure(scale.smoothness - 1.0, amplitude=eta)
    points = np.column_stack([radius + distances, np.zeros_like(distances)])
    evaluation = space.point_evaluation_operator(points)
    out = np.empty(len(points))
    for j in range(len(points)):
        unit = np.zeros(len(points))
        unit[j] = 1.0
        out[j] = evaluation(measure.covariance(evaluation.adjoint(unit)))[j]
    return out


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part B and return its numbers."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "b")
    results: dict[str, Any] = {}
    print(f"Part B, the boundary ({scale.name} scale)")
    sigma2 = scale.std**2

    # The exact profile normal to a straight coast, on the channel alone.
    channel = dm.build(dm.channel_layout(scale), scale)
    channel_space = space_of(channel, scale)
    points = np.column_stack(
        [np.full_like(DISTANCES, PROFILE_X), SOUTH_COAST + DISTANCES]
    )
    rho = correlation(2.0 * DISTANCES, length=scale.length, smoothness=scale.smoothness)
    images = {
        "neumann": 1.0 + rho,
        "dirichlet": 1.0 - rho,
        "extension": np.ones_like(rho),
    }
    straight = {}
    print(
        "  the variance normal to a straight coast, against the images (largest difference):"
    )
    for coast in COASTS:
        prior = prior_of(channel_space, scale, coast=coast)
        ratio = _variances(prior, channel_space, points) / sigma2
        straight[coast] = ratio
        reference = images.get(coast)
        note = (
            f"{np.max(np.abs(ratio - reference)):.1e}"
            if reference is not None
            else "no closed form"
        )
        print(
            f"    {TITLES[coast]:40s} at the coast {ratio[0]:.3f}, "
            f"at {DISTANCES[4]:.0f} km {ratio[4]:.3f}; {note}"
        )
    results["straight"] = straight

    # The exact profile from the island, on the island alone, against the annulus.
    island_map = dm.build(dm.island_layout(scale), scale)
    island_space = space_of(island_map, scale)
    cx, cy = dm.block_center(island_map.layout, 0)
    points = np.column_stack(
        [cx + dm.ISLAND_RADIUS + DISTANCES, np.full_like(DISTANCES, cy)]
    )
    island = {}
    print("  the variance radially from the island, against the library's annulus:")
    for coast in ("neumann", "robin"):
        prior = prior_of(island_space, scale, coast=coast)
        ratio = _variances(prior, island_space, points) / sigma2
        reference = _annulus(scale, coast, prior.eta, DISTANCES) / sigma2
        island[coast] = (ratio, reference)
        print(
            f"    {TITLES[coast]:40s} at the coast {ratio[0]:.3f} (annulus "
            f"{reference[0]:.3f}); largest difference {np.max(np.abs(ratio - reference)):.1e}"
        )
    results["island"] = island

    # The main map: sampled standard deviations, and the headland.
    main = dm.build(dm.main_layout(scale), scale)
    space = space_of(main, scale)
    grid = PlotGrid(space, main.lengths, spacing=scale.plot_spacing)
    priors = {coast: prior_of(space, scale, coast=coast) for coast in COASTS}
    maps = {}
    for coast, prior in priors.items():
        if coast == "extension":
            # Stationary but for the discretization: the torus is homogeneous.
            # Its exact variance at random points of the sea says how near,
            # and sampling would draw only the sampling error, at four times
            # the cost of the others on the whole torus.
            scatter = np.random.default_rng(scale.seed)
            candidates = np.column_stack(
                [
                    scatter.uniform(0.0, main.lengths[0], 400),
                    scatter.uniform(200.0, 1800.0, 400),
                ]
            )
            located = mf.PointSet(space.hierarchy, space.domain, candidates)
            sea = candidates[located.found() > 0][:40]
            exact = _variances(prior, space, sea) / sigma2
            maps[coast] = np.where(grid.found, 1.0, np.nan)
            results["extension_variance"] = (float(exact.min()), float(exact.max()))
            print(
                f"  {TITLES[coast]}: sigma to the discretization, not sampled; its exact "
                f"variance over sigma^2 at {len(sea)} random sea points lies in "
                f"[{exact.min():.4f}, {exact.max():.4f}]"
            )
            continue
        clock = time.perf_counter()
        total = np.zeros(grid.found.shape)
        for _ in range(scale.samples):
            total += grid(prior.measure.sample(rng=rng)) ** 2
        maps[coast] = np.sqrt(total / scale.samples) / scale.std
        print(
            f"  {TITLES[coast]}: {scale.samples} draws in {time.perf_counter() - clock:.1f} s; "
            f"standard deviation over sigma from {np.nanmin(maps[coast]):.2f} to "
            f"{np.nanmax(maps[coast]):.2f} (sampling error about "
            f"{1.0 / math.sqrt(2 * scale.samples):.0%})"
        )
    results["maps"] = maps

    beside = dm.coast_point(main.layout, dm.WEST, HEADLAND - BESIDE, offset=OFFSHORE)
    across = dm.coast_point(main.layout, dm.WEST, HEADLAND + BESIDE, offset=OFFSHORE)
    # The extension's field on the whole torus, land included.
    torus = space_of(main, scale, part=mf.Domain.TORUS)
    fields = {
        "robin": (space, priors["robin"], grid),
        "extension": (
            torus,
            prior_of(torus, scale, coast="extension"),
            PlotGrid(torus, main.lengths, spacing=scale.plot_spacing),
        ),
    }
    headland = {}
    across_ratio = {}
    for coast, (field_space, prior, field_grid) in fields.items():
        evaluation = point_evaluation(field_space, [beside, across])
        column = prior.measure.covariance(evaluation.adjoint(np.array([1.0, 0.0])))
        at_points = evaluation(column)
        headland[coast] = field_grid(column) / at_points[0]
        across_ratio[coast] = float(at_points[1] / at_points[0])
        print(
            f"  beside the headland at ({beside[0]:.0f}, {beside[1]:.0f}) km, {TITLES[coast]}: "
            f"covariance with the far side at ({across[0]:.0f}, {across[1]:.0f}) km over the "
            f"variance {at_points[1] / at_points[0]:.3f}"
        )
    results["headland"] = headland
    results["across_headland"] = across_ratio

    _figures(
        scale,
        outdir,
        main,
        grid,
        maps,
        straight,
        island,
        images,
        headland,
        beside,
        across,
    )
    print(f"  part B: {time.perf_counter() - started:.1f} s")
    return results


def _figures(
    scale: Scale,
    outdir: pathlib.Path,
    main: dm.Domain,
    grid: PlotGrid,
    maps: dict,
    straight: dict,
    island: dict,
    images: dict,
    headland: dict,
    beside: tuple,
    across: tuple,
) -> None:
    polygons = land_polygons(main.coarse)
    extent = (0.0, main.lengths[0], 0.0, main.lengths[1])

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.4))
    for ax, coast in zip(axes.flat, COASTS):
        image = ax.imshow(
            maps[coast],
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=0.0,
            vmax=2.0,
            interpolation="nearest",
        )
        draw_land(ax, polygons)
        frame_map(ax, main.lengths)
        ax.set_title(TITLES[coast], fontsize=11)
    fig.colorbar(
        image,
        ax=axes,
        shrink=0.6,
        label="standard deviation over sigma (sampled; the extension's sigma, "
        "to the discretization)",
    )
    save(
        fig,
        outdir / "boundary_std.png",
        title=f"random_fields, part B: the coastal treatments' standard deviation, "
        f"{scale.samples} draws each ({scale.name})",
    )

    colors = {
        "neumann": "#1f5fa8",
        "robin": "#3a8a4a",
        "dirichlet": "#d07a1e",
        "extension": "#8a3a8a",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for coast, ratio in straight.items():
        axes[0].plot(
            DISTANCES,
            ratio,
            "o",
            color=colors[coast],
            ms=4,
            label=f"{TITLES[coast]}, finite elements",
        )
        if coast in images:
            axes[0].plot(
                DISTANCES,
                images[coast],
                color=colors[coast],
                lw=1.5,
                label=f"{coast}, images",
            )
    axes[0].set_title("Normal to a straight coast", fontsize=11)
    for coast, (ratio, reference) in island.items():
        axes[1].plot(
            DISTANCES,
            ratio,
            "o",
            color=colors[coast],
            ms=4,
            label=f"{TITLES[coast]}, finite elements",
        )
        axes[1].plot(
            DISTANCES,
            reference,
            color=colors[coast],
            lw=1.5,
            label=f"{coast}, the library's annulus",
        )
    axes[1].set_title(
        f"Radially from an island of radius {dm.ISLAND_RADIUS:.0f} km", fontsize=11
    )
    for ax in axes:
        ax.axhline(1.0, color="#999999", lw=0.8)
        ax.set_xlabel("distance from the coast (km)")
        ax.set_ylabel("variance over sigma^2")
        ax.legend(frameon=False, fontsize=7)
        tidy(ax)
    save(
        fig,
        outdir / "boundary_profiles.png",
        title=f"random_fields, part B: exact profiles ({scale.name})",
    )

    from matplotlib.collections import PolyCollection

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    box = (150.0, 1350.0, 350.0, 1250.0)
    for ax, coast in zip(axes, ("robin", "extension")):
        image = ax.imshow(
            headland[coast],
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            interpolation="bilinear",
        )
        ax.contour(
            grid.x,
            grid.y,
            headland[coast],
            levels=(0.1, 0.25, 0.5, 0.75),
            colors="#444444",
            linewidths=0.7,
        )
        if coast == "extension":
            # Land outlined only: the field there is the torus's.
            ax.add_collection(
                PolyCollection(
                    polygons,
                    facecolors="none",
                    edgecolors="#8a7a5a",
                    linewidths=0.3,
                    zorder=3,
                )
            )
        else:
            draw_land(ax, polygons)
        ax.plot(*beside, "o", color="black", ms=6, zorder=5)
        ax.plot(*across, "s", color="black", ms=6, mfc="none", zorder=5)
        frame_map(ax, main.lengths, box=box)
        suffix = ", over land too" if coast == "extension" else ""
        ax.set_title(TITLES[coast] + suffix, fontsize=11)
    fig.colorbar(
        image,
        ax=axes,
        shrink=0.7,
        label="covariance with the point (dot) over its variance",
    )
    save(
        fig,
        outdir / "boundary_headland.png",
        title=f"random_fields, part B: round the headland or through it ({scale.name})",
    )


def main() -> None:
    """Run part B from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
