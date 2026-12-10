"""Part A, the ladder: the mesh, the space, the rational functions and the
prior, each checked before anything is built on it.

- The coastal mesh: its blocks' quality and how close its coast keeps to
  the curves it follows.
- ``H^{5/4}`` of the sea: the library's ``check_space``, the Gram product
  against the Riesz map, white noise in its own metric by
  ``check_white_noise``, point evaluation's adjoint by ``check_operator``.
- The norm of a value at a point under refinement: bounded in ``H^{5/4}``,
  rising slowly to the plane's value ``(4 pi l_s^2 (s - 1))^-1/2``, and
  growing like ``1/h`` in ``L^2``.
- The rational approximations: their terms and errors, and a fractional
  power of the prior's operator against the library's Lanczos
  ``operator_power``, a route that shares nothing with them.
- The prior on the bare torus, isotropic and with a constant anisotropy,
  against the library's exact measure on its periodic box, under refinement;
  the factor's adjoint; ``check_measure``.
- What the backend's shortcut saves: one data-space product with and
  without representers held as their loads.

``python ladder.py`` for the full scale, ``--quick`` for the small one; every
field of the scale is an option.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import testing
from pygeoinf.algebra.operators import LinearOperator
from pygeoinf.numerics.functional_calculus import operator_power
from pygeoinf.symmetric_space import torus
from pygeoinf.traits import Traits
from src import domain as dm
from src.common import draw_land, frame_map, land_polygons, parse, part_rng, save, tidy
from src.native import mfemfields as mf
from src.priors import correlation, matern
from src.rational import fractional_power, operator_top
from src.scale import FULL, QUICK, Scale
from src.space import (
    lebesgue_space,
    point_evaluation,
    point_norms,
    sobolev_space,
)

# Open-water points of the main map, for the data-space product.
OPEN_WATER = (
    (1600.0, 600.0),
    (2400.0, 1750.0),
    (400.0, 300.0),
    (900.0, 1700.0),
    (3000.0, 400.0),
)
# The anisotropy of the bare torus's second check: lengths 150 and 70 km,
# the long axis turned 30 degrees from x.
ANISOTROPY = (150.0, 70.0, math.radians(30.0))
# The bare torus: 16 by 16 design cells, the centre the covariances are
# measured from, and how far out.
BARE_CELLS = 16
CENTRE = (800.0, 800.0)
REACH = 400.0


def _tensor(long: float, short: float, angle: float) -> tuple[float, float, float]:
    """``Theta = R diag(long^2, short^2) R^T`` as ``(xx, xy, yy)``."""
    c, s = math.cos(angle), math.sin(angle)
    xx = long**2 * c * c + short**2 * s * s
    yy = long**2 * s * s + short**2 * c * c
    xy = (long**2 - short**2) * c * s
    return (xx, xy, yy)


def _space(domain: dm.Domain, scale: Scale, /, *, lazy: bool | None = None) -> Any:
    return sobolev_space(
        domain.hierarchy,
        order=scale.space_order,
        length=scale.space_length,
        lazy=scale.lazy if lazy is None else lazy,
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )


def _prior(space: Any, scale: Scale, /, **options: Any) -> Any:
    settings = dict(
        length=scale.length,
        smoothness=scale.smoothness,
        std=scale.std,
        robin_constant=scale.robin_constant,
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )
    settings.update(options)
    return matern(space, **settings)


def _rays(centre: tuple[float, float], /) -> tuple[np.ndarray, np.ndarray]:
    """Points along x, along y and along the diagonal from the centre, and
    their distances from it."""
    distances = np.linspace(0.0, REACH, 17)
    directions = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0] / np.sqrt(2.0)])
    points = np.array(
        [np.asarray(centre) + d * u for u in directions for d in distances]
    )
    return points, distances


def _covariance_column(measure: Any, evaluation: Any, /) -> np.ndarray:
    """The covariance of the value at the first point with the value at each."""
    unit = np.zeros(evaluation.codomain.dim)
    unit[0] = 1.0
    return evaluation(measure.covariance(evaluation.adjoint(unit)))


def _exact_torus(
    lengths: tuple[float, float],
    points: np.ndarray,
    /,
    *,
    eta: float,
    smoothness: float,
    tensor: Any,
) -> np.ndarray:
    """The same column for the library's exact measure on the periodic box:
    the symbol ``eta^2 (1 + k.Theta k)^-(nu + 1)`` per Fourier component, as
    eigenvalues in the box's own metric."""
    space = torus.Sobolev((128, 128), 2.0, 10.0, lengths=lengths)
    gram = space.apply_gram(np.ones(space.dim))
    k = 2.0 * np.pi * space.wavevectors / np.asarray(lengths)[:, None]
    xx, xy, yy = tensor
    quadratic = xx * k[0] ** 2 + 2.0 * xy * k[0] * k[1] + yy * k[1] ** 2
    symbol = eta**2 * (1.0 + quadratic) ** -(smoothness + 1.0)
    measure = space.invariant_measure(symbol * gram)
    return _covariance_column(measure, space.point_evaluation_operator(points))


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part A and return its numbers."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "a")
    results: dict[str, Any] = {}
    print(f"Part A, the ladder ({scale.name} scale)")

    # The mesh.
    main = dm.build(dm.main_layout(scale), scale)
    ratio, _, _, block, coast_error, _ = main.coarse.quality()
    finest = main.hierarchy.levels - 1
    print(
        f"  mesh: {main.coarse.elements} coarse elements, worst Jacobian ratio {ratio:.2f} "
        f"(block {block}), coast within {coast_error * 1e3:.0f} m of its curves; "
        f"{main.hierarchy.elements(finest)} elements and "
        f"{main.hierarchy.size(finest, mf.Domain.SEA)} sea degrees of freedom at the working level"
    )
    results["mesh"] = dict(ratio=ratio, coast_error=coast_error)

    # The space and the prior on the main map.
    space = _space(main, scale)
    prior = _prior(space, scale, coast="robin")
    print(
        f"  space: {space.description}; prior: Robin, l = {scale.length:g} km, nu = "
        f"{scale.smoothness:g}, spectrum in [1, {prior.upper:.4g}], {prior.covariance_terms} "
        f"solves a covariance, {prior.factor_terms} a factor"
    )
    x = space.random(rng=rng)
    there = space.from_load(space.native.load(x))
    identity = np.linalg.norm(space.values(there) - space.values(x)) / np.linalg.norm(
        space.values(x)
    )
    checks = {
        "check_space": testing.check_space(
            space, rng=rng, measure=prior.measure, trials=3
        ),
        "point evaluation": testing.check_operator(
            point_evaluation(space, OPEN_WATER),
            rng=rng,
            measure=prior.measure,
            trials=3,
        ),
        "the factor": testing.check_operator(
            prior.measure.covariance_factor,
            rng=rng,
            codomain_measure=prior.measure,
            trials=3,
        ),
    }
    print(f"  Riesz map of the Gram product against the identity: {identity:.1e}")
    for name, report in checks.items():
        print(f"  {name}: worst defect {report.worst:.1e}")
    results["identity"] = identity
    results["checks"] = {name: report.worst for name, report in checks.items()}

    # White noise and the prior's moments, on a small bare torus.
    small = dm.build(dm.bare_layout(scale, cells=8), scale, refinements=0)
    small_space = _space(small, scale)
    small_prior = _prior(small_space, scale, coast="neumann")
    noise = testing.check_white_noise(small_space, rng=rng, samples=4000, rtol=0.15)
    moments = testing.check_measure(
        small_prior.measure, rng=rng, samples=3000, rtol=0.15
    )
    print(
        f"  check_white_noise passes, worst {noise.worst:.2f}; check_measure passes, worst "
        f"{moments.worst:.2f} (the mean's in standard errors); 4000 and 3000 draws on "
        f"{small_space.dim} dofs"
    )
    results["statistical"] = dict(white_noise=noise.worst, measure=moments.worst)

    # The rational approximations, and the Lanczos route.
    functions = [
        ("space: rho, Riesz map", space.order - 1.0, operator_top(space.family)),
        ("space: white noise", space.order / 2.0, operator_top(space.family)),
        ("prior: covariance", (scale.smoothness + 1.0) % 1.0, prior.upper),
        ("prior: factor", ((scale.smoothness + 1.0) / 2.0) % 1.0, prior.upper),
    ]
    powers = []
    print("  rational approximations of x^-beta on [1, upper]:")
    for name, beta, upper in functions:
        if beta < 1e-12:
            print(f"    {name}: integer power, no approximation")
            continue
        power = fractional_power(beta, upper, rtol=scale.rational_rtol)
        powers.append((name, power))
        print(
            f"    {name}: beta {beta:g}, upper {upper:.4g}, {power.rational.terms} terms, "
            f"error {power.error:.1e}"
        )
    family = mf.OperatorFamily(main.hierarchy, mf.Domain.SEA, scale.length)
    white = lebesgue_space(main.hierarchy, family=family)
    half = fractional_power(0.5, operator_top(family), rtol=scale.rational_rtol)
    rational = mf.PowerOperator(
        family, 0, half.rational.native(), rtol=scale.solver_rtol
    )
    rational.set_threads(scale.threads)

    def apply_a(u: Any) -> Any:
        values = white.values(u)
        return white.from_load(family.mass(values) + family.stiffness(values))

    operator = LinearOperator.self_adjoint(
        white, apply_a, traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
    )
    # A smooth probe, a draw from the prior.
    u = white.from_values(space.values(prior.measure.sample(rng=rng)))
    lanczos = white.values(
        operator_power(operator, -0.5, rtol=1e-14, max_iterations=2500)(u)
    )
    route = rational.apply_values(white.values(u))
    second_route = float(np.linalg.norm(route - lanczos) / np.linalg.norm(lanczos))
    print(f"  A^-1/2 by its rational approximation against Lanczos: {second_route:.1e}")
    results["second_route"] = second_route

    # The value at a point under refinement, and the bare torus against the
    # library's exact measure.
    rows = []
    torus_rows = []
    point = np.array([[812.3, 777.7]])
    rays, distances = _rays(CENTRE)
    lengths = (BARE_CELLS * 100.0, BARE_CELLS * 100.0)
    exact = {}
    columns = {}
    for refinements in range(scale.refinements + 2):
        bare = dm.build(
            dm.bare_layout(scale, cells=BARE_CELLS), scale, refinements=refinements
        )
        h = 100.0 / 2**refinements
        sobolev = _space(bare, scale)
        lebesgue = lebesgue_space(bare.hierarchy)
        rows.append(
            (
                h,
                float(point_norms(sobolev, point)[0]),
                float(point_norms(lebesgue, point)[0]),
            )
        )
        evaluation = point_evaluation(sobolev, rays)
        for name, tensor in (
            ("isotropic", None),
            ("anisotropic", _tensor(*ANISOTROPY)),
        ):
            bare_prior = _prior(sobolev, scale, coast="neumann", tensor=tensor)
            column = _covariance_column(bare_prior.measure, evaluation)
            if name not in exact:
                theta = tensor or (scale.length**2, 0.0, scale.length**2)
                exact[name] = _exact_torus(
                    lengths,
                    rays,
                    eta=bare_prior.eta,
                    smoothness=scale.smoothness,
                    tensor=theta,
                )
            error = float(np.max(np.abs(column - exact[name])) / exact[name][0])
            torus_rows.append((name, h, sobolev.dim, error))
            columns[(name, refinements)] = column
    limit = (4.0 * math.pi * scale.space_length**2 * (scale.space_order - 1.0)) ** -0.5
    print(
        "  the value at a point: its norm as a functional against the mesh's size "
        f"(the plane's value in H^{scale.space_order:g} is {limit:.4e})"
    )
    for h, sob, leb in rows:
        print(
            f"    h = {h:5.1f} km: in H^{scale.space_order:g} {sob:.4e}, in L^2 {leb:.4e}"
        )
    results["point_limit"] = limit
    print(
        "  the bare torus against the library's exact measure (largest error along three rays"
    )
    print("  out to 400 km, relative to the variance):")
    for name, h, dim, error in torus_rows:
        print(f"    {name:11s} h = {h:5.1f} km ({dim:6d} dofs): {error:.1e}")
    results["point_norms"] = rows
    results["torus"] = torus_rows

    # What the shortcut saves: one data-space product, both ways.
    costs = {}
    for lazy in (True, False):
        lazy_space = _space(main, scale, lazy=lazy)
        lazy_prior = _prior(lazy_space, scale, coast="robin")
        evaluation = point_evaluation(lazy_space, OPEN_WATER)
        mf.reset_solves()
        clock = time.perf_counter()
        for k in range(len(OPEN_WATER)):
            unit = np.zeros(len(OPEN_WATER))
            unit[k] = 1.0
            evaluation(lazy_prior.measure.covariance(evaluation.adjoint(unit)))
        costs[lazy] = (
            mf.solves() / len(OPEN_WATER),
            (time.perf_counter() - clock) / len(OPEN_WATER),
        )
    print(
        "  one data-space product A Q A* e: "
        f"{costs[True][0]:.0f} solves and {costs[True][1] * 1e3:.0f} ms with representers held "
        f"as loads, {costs[False][0]:.0f} solves and {costs[False][1] * 1e3:.0f} ms with every "
        "Riesz map and Gram product computed"
    )
    results["costs"] = costs

    _figures(scale, outdir, main, rows, limit, columns, exact, distances, powers)
    print(f"  part A: {time.perf_counter() - started:.1f} s")
    return results


def _figures(
    scale: Scale,
    outdir: pathlib.Path,
    main: dm.Domain,
    rows: list,
    limit: float,
    columns: dict,
    exact: dict,
    distances: np.ndarray,
    powers: list,
) -> None:
    polygons = land_polygons(main.coarse)

    # The mesh.
    from matplotlib.collections import LineCollection

    outlines = main.coarse.outlines(12)
    attributes = main.coarse.attributes()
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    for attribute, colour in ((2, "#a8957a"), (1, "#3b6ea5")):
        edges = outlines[attributes == attribute].reshape(-1, 12, 2)
        axes[0].add_collection(LineCollection(edges, colors=colour, linewidths=0.5))
    frame_map(axes[0], main.lengths)
    axes[0].set_title("coarse mesh: sea (blue) and land (brown) elements")
    finest = main.hierarchy.levels - 1
    fine = main.hierarchy.outlines(finest, 6)
    draw_land(axes[1], polygons)
    axes[1].add_collection(
        LineCollection(
            fine.reshape(-1, 6, 2), colors="#3b6ea5", linewidths=0.3, zorder=4
        )
    )
    frame_map(axes[1], main.lengths, box=(1300.0, 2700.0, 700.0, 1850.0))
    axes[1].set_title("the working level near the island and the strait")
    save(
        fig,
        outdir / "ladder_mesh.png",
        title=f"random_fields, part A: the coastal mesh ({scale.name})",
    )

    # The value at a point, and the bare torus.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    h = np.array([r[0] for r in rows])
    axes[0].loglog(h, [r[2] for r in rows], "o-", color="#d07a1e", lw=2, label="in L^2")
    axes[0].loglog(
        h,
        [r[1] for r in rows],
        "o-",
        color="#1f5fa8",
        lw=2,
        label=f"in H^{scale.space_order:g}",
    )
    axes[0].axhline(
        limit, color="#1f5fa8", ls="--", lw=1, label="the plane's value in H^s"
    )
    axes[0].set_xlim(h.max() * 1.3, h.min() / 1.3)
    axes[0].set_xticks(h, [f"{v:g}" for v in h])
    axes[0].set_xlabel("element size h (km), finer to the right")
    axes[0].set_ylabel("norm of the value at a point")
    axes[0].set_title("A value at a point", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    tidy(axes[0])
    finest_refinement = max(r for _, r in columns)
    colours = ("#1f5fa8", "#d07a1e", "#3a8a4a")
    rays = ("along x", "along y", "along the diagonal")
    for ax, name in zip(axes[1:], ("isotropic", "anisotropic")):
        reference = exact[name].reshape(3, -1)
        computed = columns[(name, finest_refinement)].reshape(3, -1)
        for k in range(3):
            ax.plot(
                distances,
                reference[k] / reference[0, 0],
                color=colours[k],
                lw=2,
                label=f"exact, {rays[k]}",
            )
            ax.plot(
                distances, computed[k] / reference[0, 0], "o", color=colours[k], ms=4
            )
        if name == "isotropic":
            ax.plot(
                distances,
                correlation(
                    distances, length=scale.length, smoothness=scale.smoothness
                ),
                "--",
                color="#777777",
                lw=1,
                label="Matérn in the plane",
            )
        ax.set_xlabel("distance (km)")
        ax.set_ylabel("correlation with the centre")
        ax.set_title(
            f"Bare torus, {name}: exact lines, finite element dots", fontsize=11
        )
        ax.legend(frameon=False, fontsize=8)
        tidy(ax)
    save(
        fig,
        outdir / "ladder_torus.png",
        title=f"random_fields, part A: points and the bare torus ({scale.name})",
    )

    # The rational approximations' errors.
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (name, power), colour in zip(
        powers, ("#1f5fa8", "#d07a1e", "#3a8a4a", "#8a3a8a")
    ):
        x = np.geomspace(1.0, power.upper, 4000)
        error = np.abs(power.rational(x) - x**-power.beta) / x**-power.beta
        ax.loglog(
            x,
            np.maximum(error, 1e-17),
            color=colour,
            lw=1.5,
            label=f"{name}, {power.rational.terms} terms",
        )
    ax.set_xlabel("x, over the operator's spectrum")
    ax.set_ylabel("relative error of r(x) against x^-beta")
    ax.legend(frameon=False, fontsize=8)
    tidy(ax)
    save(
        fig,
        outdir / "ladder_rational.png",
        title=f"random_fields, part A: rational approximations ({scale.name})",
    )


def main() -> None:
    """Run part A from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
