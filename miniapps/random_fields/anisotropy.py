"""Part C, the coast-following prior: correlations longer along the shore
than across it, fading offshore.

The coast potential ``psi`` (``coast.py`` in ``miniapps/sea``) solves ``(1 + L_c^2
Laplacian) psi = 0`` (the Laplacian the positive one, ``-div grad``) in the sea with ``psi = 1`` on every coast, and

    Theta = l^2 I + (l_along^2 - l^2) L_c^2 (grad^perp psi)(grad^perp psi)^T

has the cross-shore length ``l`` everywhere and the along-shore length
``l_along`` at a straight coast; the prior is the Robin prior of part B with
``Theta`` in place of ``l^2 I``, its variance held near ``sigma^2`` by the
weight ``(det Theta)^(1/4) / l`` on its factor.

Shown: ``psi`` and ``Theta``'s ellipses; a draw of the isotropic and of the
coast-following prior from the same white noise; the coast-following
prior's sampled standard deviation, and its exact variance well offshore
against the isotropic prior's (the weight restores the variance exactly
only where ``Theta`` is constant); the range of the along-shore length over
the coasts; and at four places (a straight coast, the island, the headland,
the open sea) the distance at which the covariance with the place falls to
half its variance, along the shore and across it, for the isotropic Robin
prior and for the coast-following one. The coast itself shortens the
along-shore distance and lengthens the cross-shore one of an isotropic
prior, so the stretch the tensor makes is measured against the isotropic
prior at the same place, and compared with the nominal stretch ``l_along /
l`` of ``Theta`` there, which a field that varies is only near. Along the
shore is the level curve of ``psi`` through the place, by arc length (a
straight line parallel to the south coast in the open sea, where ``psi``'s
level curves bend towards coasts far away); across it, straight offshore.
Round the island the coast-following covariance along the shore never falls
to half: it reaches round to the far side.

``python anisotropy.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src import domain as dm
from src.coast import coast_field
from src.common import draw_land, frame_map, land_polygons, parse, part_rng, save
from src.native import mfemfields as mf
from src.priors import half_distance, prior_of
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid, point_evaluation, space_of

# How far out the covariance is followed from each place, km.
REACH = np.arange(0.0, 501.0, 10.0)
# How far offshore each place is, km.
OFFSHORE = 30.0


def _places(main: dm.Domain, /) -> dict[str, tuple[float, float]]:
    """The four places: off the south coast, off the island's east side, off
    the headland's tip, and in the open sea."""
    island = dm.block_center(main.layout, dm.ISLAND)
    return {
        "straight coast": (1600.0, 200.0 + OFFSHORE),
        "island": (island[0] + dm.ISLAND_RADIUS + OFFSHORE, island[1]),
        "headland": dm.coast_point(
            main.layout, dm.WEST, -0.35 * math.pi, offset=OFFSHORE
        ),
        "open sea": (2000.0, 500.0),
    }


def _shoreline(field: Any, place: tuple[float, float], sign: float, /) -> np.ndarray:
    """The level curve of ``psi`` through a place, followed one way: the
    along-shore direction ``grad^perp psi / |grad psi|`` integrated by the
    midpoint rule in steps of ``REACH``'s spacing, as far as ``REACH`` goes or
    until it leaves the sea."""
    step = REACH[1] - REACH[0]

    def direction(x: np.ndarray) -> np.ndarray | None:
        _, gx, gy, found = field.potential.evaluate(np.ascontiguousarray([x]))
        size = math.hypot(gx[0], gy[0])
        if not found[0] or size < 1e-12:
            return None
        return sign * np.array([-gy[0], gx[0]]) / size

    points = [np.asarray(place, dtype=float)]
    for _ in range(len(REACH) - 1):
        start = direction(points[-1])
        if start is None:
            break
        middle = direction(points[-1] + 0.5 * step * start)
        if middle is None:
            break
        points.append(points[-1] + step * middle)
    return np.array(points)


def _variances(prior: Any, space: Any, points: np.ndarray, /) -> np.ndarray:
    """The exact pointwise variance at each point: one covariance application
    a point."""
    evaluation = point_evaluation(space, points)
    out = np.empty(len(points))
    for j in range(len(points)):
        unit = np.zeros(len(points))
        unit[j] = 1.0
        out[j] = evaluation(prior.measure.covariance(evaluation.adjoint(unit)))[j]
    return out


def _coast_samples(main: dm.Domain, /, *, offset: float = 2.0) -> np.ndarray:
    """Points ``offset`` km off every coast of the main map: round each block
    every degree, and along both straight coasts every 10 km."""
    points = [
        dm.coast_point(main.layout, index, theta, offset=offset)
        for index in range(len(main.layout.blocks))
        for theta in np.radians(np.arange(0.0, 360.0, 1.0))
    ]
    xs = np.arange(5.0, main.lengths[0], 10.0)
    points += [(x, 200.0 + offset) for x in xs] + [(x, 1800.0 - offset) for x in xs]
    return np.array(points)


def _crossing(distances: np.ndarray, values: np.ndarray, /) -> float:
    """The first distance at which the values fall to one half, by linear
    interpolation; NaN if they never do."""
    below = np.flatnonzero(values <= 0.5)
    if below.size == 0 or below[0] == 0:
        return float("nan")
    k = below[0]
    d0, d1, v0, v1 = distances[k - 1], distances[k], values[k - 1], values[k]
    return float(d0 + (v0 - 0.5) * (d1 - d0) / (v0 - v1))


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part C and return its numbers."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "c")
    results: dict[str, Any] = {}
    print(f"Part C, the coast-following prior ({scale.name} scale)")
    main = dm.build(dm.main_layout(scale), scale)
    space = space_of(main, scale)
    grid = PlotGrid(space, main.lengths, spacing=scale.plot_spacing)
    field = coast_field(
        main.hierarchy,
        length=scale.length,
        along=scale.along_length,
        band=scale.coastal_band,
        solver_rtol=scale.solver_rtol,
    )
    isotropic = prior_of(space, scale, coast="robin")
    clock = time.perf_counter()
    following = prior_of(space, scale, coast="robin", coast_tensor=field.tensor)
    print(
        f"  coast potential and tensor: L_c = {scale.coastal_band:g} km, along-shore "
        f"{scale.along_length:g} km at a straight coast, across {scale.length:g} km; the "
        f"prior built in {time.perf_counter() - clock:.1f} s, spectrum in [1, "
        f"{following.upper:.4g}], {following.factor_terms} solves a factor and "
        f"{following.covariance_terms} a covariance, L L* with two mass solves"
    )

    # Draws from the same white noise, and the sampled standard deviation.
    seed = int(rng.integers(2**32))
    draws = {
        name: grid(prior.measure.sample(rng=np.random.default_rng(seed)))
        for name, prior in (("isotropic", isotropic), ("coast-following", following))
    }
    clock = time.perf_counter()
    total = np.zeros(grid.found.shape)
    for _ in range(scale.samples):
        total += grid(following.measure.sample(rng=rng)) ** 2
    std = np.sqrt(total / scale.samples) / scale.std
    print(
        f"  {scale.samples} draws in {time.perf_counter() - clock:.1f} s: standard deviation "
        f"over sigma from {np.nanmin(std):.2f} to {np.nanmax(std):.2f}, median "
        f"{np.nanmedian(std):.2f} (sampling error about {1.0 / math.sqrt(2 * scale.samples):.0%})"
    )
    results["std"] = std

    # The four places, each prior measured the same way.
    places = _places(main)
    print(
        "  the distance at which the covariance with a place falls to half its "
        "variance (km), along"
    )
    print(
        "  the shore and across it, for the isotropic and the coast-following Robin "
        "prior; the stretch"
    )
    print(
        "  along the shore is the second over the first, against the nominal l_along / l:"
    )
    print(
        "    place            isotropic along  across   coast-following along  across   "
        "stretch  nominal"
    )
    rows = {}
    maps = {}

    def text(value: float, width: int) -> str:
        if np.isfinite(value):
            return f"{value:{width}.0f}"
        return f"{'over ' + str(int(REACH[-1])):>{width}s}"

    for name, place in places.items():
        point = np.array([place])
        _, gx, gy, _ = field.potential.evaluate(point)
        gradient = np.array([gx[0], gy[0]])
        size = float(np.linalg.norm(gradient))
        if name != "open sea" and size > 1e-9:
            offshore = -gradient / size
            along = np.array([-offshore[1], offshore[0]])
        else:
            offshore, along = np.array([0.0, 1.0]), np.array([1.0, 0.0])
        theta = field.tensor.tensor(point)[0]
        matrix = np.array([[theta[0], theta[1]], [theta[1], theta[2]]])
        stretch_nominal = math.sqrt(float(along @ matrix @ along)) / scale.length
        nominal = (
            half_distance(
                length=scale.length * stretch_nominal, smoothness=scale.smoothness
            ),
            half_distance(
                length=math.sqrt(float(offshore @ matrix @ offshore)),
                smoothness=scale.smoothness,
            ),
        )
        # Along the shore: the level curve of psi both ways, by arc length,
        # near a coast; in the open sea, where psi is small and its level
        # curves bend towards coasts far away, a straight line parallel to
        # the south coast. Across it: straight offshore.
        if name == "open sea":
            shore = [
                np.array([np.asarray(place) + s * d * along for d in REACH])
                for s in (1.0, -1.0)
            ]
        else:
            shore = [_shoreline(field, place, s) for s in (1.0, -1.0)]
        offshore_ray = np.array([np.asarray(place) + d * offshore for d in REACH])
        measured = {}
        for prior_name, prior in (
            ("isotropic", isotropic),
            ("coast-following", following),
        ):
            evaluation = point_evaluation(space, [place])
            column = prior.measure.covariance(evaluation.adjoint(np.array([1.0])))
            values = space.values(column)
            profiles = []
            for curve in shore + [offshore_ray]:
                located = mf.PointSet(
                    space.hierarchy, space.domain, np.ascontiguousarray(curve)
                )
                found = located.found() > 0
                profile = np.where(found, located.evaluate(values), np.nan)
                profiles.append(profile / profile[0])
            plus, minus, across_values = profiles
            crossings = [
                _crossing(REACH[: len(plus)], plus),
                _crossing(REACH[: len(minus)], minus),
            ]
            finite = [c for c in crossings if np.isfinite(c)]
            measured[prior_name] = (
                float(np.mean(finite)) if finite else float("nan"),
                _crossing(REACH, across_values),
                column,
            )
        stretch = measured["coast-following"][0] / measured["isotropic"][0]
        stretch_text = (
            f"{stretch:.2f}"
            if np.isfinite(stretch)
            else f"> {REACH[-1] / measured['isotropic'][0]:.1f}"
        )
        rows[name] = dict(
            isotropic=measured["isotropic"][:2],
            following=measured["coast-following"][:2],
            stretch=stretch,
            nominal=stretch_nominal,
        )
        maps[name] = (
            place,
            grid(measured["coast-following"][2]),
            along,
            nominal,
            shore,
        )
        print(
            f"    {name:15s} {text(measured['isotropic'][0], 16)} "
            f"{text(measured['isotropic'][1], 7)} "
            f"{text(measured['coast-following'][0], 22)} "
            f"{text(measured['coast-following'][1], 7)} "
            f"{stretch_text:>8s} "
            f"{stretch_nominal:8.2f}"
        )
    results["places"] = rows

    # The variance offshore, exactly, and the along-shore length over the coasts.
    scatter = np.random.default_rng(scale.seed)
    candidates = np.column_stack(
        [
            scatter.uniform(0.0, main.lengths[0], 2000),
            scatter.uniform(200.0, 1800.0, 2000),
        ]
    )
    psi, _, _, found = field.potential.evaluate(np.ascontiguousarray(candidates))
    offshore_points = candidates[(found > 0) & (psi < 0.45)][:40]
    variances = {
        name: _variances(prior, space, offshore_points) / scale.std**2
        for name, prior in (("isotropic", isotropic), ("coast-following", following))
    }
    for name, values in variances.items():
        print(
            f"  the {name} prior's exact variance over sigma^2 at {len(values)} points "
            f"well offshore (psi < 0.45): {values.min():.3f} to {values.max():.3f}, "
            f"median {np.median(values):.3f}"
        )
    results["offshore_variance"] = variances
    coast = _coast_samples(main)
    _, gx, gy, found = field.potential.evaluate(np.ascontiguousarray(coast))
    coast, gx, gy = coast[found > 0], gx[found > 0], gy[found > 0]
    tensors = field.tensor.tensor(np.ascontiguousarray(coast))
    size = np.hypot(gx, gy)
    tx, ty = -gy / size, gx / size
    lengths = np.sqrt(
        tx * tx * tensors[:, 0] + 2 * tx * ty * tensors[:, 1] + ty * ty * tensors[:, 2]
    )
    print(
        f"  the along-shore length 2 km off the coasts ranges from {lengths.min():.0f} km "
        f"(at {coast[lengths.argmin()].round().tolist()}) to {lengths.max():.0f} km (at "
        f"{coast[lengths.argmax()].round().tolist()}); {scale.along_length:g} km is its "
        "value at a straight coast"
    )
    results["along_lengths"] = (float(lengths.min()), float(lengths.max()))

    _figures(scale, outdir, main, grid, field, draws, std, maps)
    print(f"  part C: {time.perf_counter() - started:.1f} s")
    return results


def _figures(
    scale: Scale,
    outdir: pathlib.Path,
    main: dm.Domain,
    grid: PlotGrid,
    field: Any,
    draws: dict,
    std: np.ndarray,
    maps: dict,
) -> None:
    from matplotlib.patches import Ellipse

    polygons = land_polygons(main.coarse)
    extent = (0.0, main.lengths[0], 0.0, main.lengths[1])

    # psi and Theta's ellipses.
    fig, ax = plt.subplots(figsize=(11, 6.6))
    image = ax.imshow(
        grid.from_values(field.values),
        origin="lower",
        extent=extent,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )
    draw_land(ax, polygons)
    xs = np.arange(100.0, main.lengths[0], 200.0)
    ys = np.arange(260.0, 1800.0, 200.0)
    centers = np.array([(x, y) for x in xs for y in ys])
    _, _, _, inside = field.potential.evaluate(np.ascontiguousarray(centers))
    centers = centers[inside > 0]
    tensors = field.tensor.tensor(np.ascontiguousarray(centers))
    for center, (xx, xy, yy) in zip(centers, tensors):
        values, vectors = np.linalg.eigh(np.array([[xx, xy], [xy, yy]]))
        half = [
            half_distance(length=math.sqrt(v), smoothness=scale.smoothness)
            for v in values
        ]
        angle = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))
        ax.add_patch(
            Ellipse(
                center,
                width=2 * half[1] * 0.35,
                height=2 * half[0] * 0.35,
                angle=angle,
                facecolor="none",
                edgecolor="#d07a1e",
                lw=1.0,
                zorder=4,
            )
        )
    frame_map(ax, main.lengths)
    fig.colorbar(image, ax=ax, shrink=0.7, label="coast potential psi")
    ax.set_title(
        "psi, and Theta's half-distance ellipses (drawn at 0.35 of their size)",
        fontsize=11,
    )
    save(
        fig,
        outdir / "anisotropy_field.png",
        title=f"random_fields, part C: the coast potential ({scale.name})",
    )

    # Draws and the standard deviation.
    fig, axes = plt.subplots(3, 1, figsize=(10, 15))
    top = max(np.nanmax(np.abs(d)) for d in draws.values())
    for ax, (name, draw) in zip(axes[:2], draws.items()):
        image = ax.imshow(
            draw,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-top,
            vmax=top,
            interpolation="bilinear",
        )
        draw_land(ax, polygons)
        frame_map(ax, main.lengths)
        ax.set_title(
            f"a draw of the {name} Robin prior, the same white noise", fontsize=11
        )
        fig.colorbar(image, ax=ax, shrink=0.8, label="m")
    image = axes[2].imshow(
        std,
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=0.0,
        vmax=2.0,
        interpolation="nearest",
    )
    draw_land(axes[2], polygons)
    frame_map(axes[2], main.lengths)
    axes[2].set_title(
        f"the coast-following prior's standard deviation over sigma, {scale.samples} draws",
        fontsize=11,
    )
    fig.colorbar(image, ax=axes[2], shrink=0.8)
    save(
        fig,
        outdir / "anisotropy_draws.png",
        title=f"random_fields, part C: draws ({scale.name})",
    )

    # The covariance at the four places, with the nominal half-distance ellipse.
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, (name, (place, column, along, nominal, shore)) in zip(
        axes.flat, maps.items()
    ):
        image = ax.imshow(
            column / np.nanmax(column),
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
            column / np.nanmax(column),
            levels=(0.5,),
            colors="black",
            linewidths=1.0,
        )
        draw_land(ax, polygons)
        angle = math.degrees(math.atan2(along[1], along[0]))
        ax.add_patch(
            Ellipse(
                place,
                width=2 * nominal[0],
                height=2 * nominal[1],
                angle=angle,
                facecolor="none",
                edgecolor="#3a8a4a",
                lw=1.5,
                ls="--",
                zorder=5,
            )
        )
        for curve in shore:
            ax.plot(curve[:, 0], curve[:, 1], color="#3a8a4a", lw=1.0, zorder=5)
        ax.plot(*place, "o", color="black", ms=5, zorder=6)
        reach = 600.0
        x0 = min(max(place[0] - reach, 0.0), main.lengths[0] - 2.0 * reach)
        y0 = min(max(place[1] - 0.75 * reach, 0.0), main.lengths[1] - 1.5 * reach)
        frame_map(ax, main.lengths, box=(x0, x0 + 2.0 * reach, y0, y0 + 1.5 * reach))
        ax.set_title(
            f"{name}: half contour (black), nominal (green, dashed)", fontsize=10
        )
    fig.colorbar(
        image, ax=axes, shrink=0.6, label="covariance with the place over its largest"
    )
    save(
        fig,
        outdir / "anisotropy_places.png",
        title=f"random_fields, part C: four places ({scale.name})",
    )


def main() -> None:
    """Run part C from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
