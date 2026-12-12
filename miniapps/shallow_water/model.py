"""Part A, the model: shallow water on the coastal sea, and its checks.

Nonlinear shallow water on an f-plane with linear bottom friction, a wind
stress and a shelf along every coast, by discontinuous Galerkin in MFEM; the
coasts are walls; the state is the height, the transports and the wind, each
in the space of the sea the data's point values need. The linear option is
the nonlinear model's derivative at rest. Checked here:

- a lake at rest stays at rest, at rest and at a raised level;
- the app's evaluation loop is MFEM's own nonlinear form, on a torus of sea
  alone, where that form applies;
- the residual's derivative is exact (a Taylor test), and MFEM's own Rusanov
  derivative is not;
- the walls keep the mass, and without wind or friction the energy never
  rises;
- the propagator's derivative by central differences, and the adjoints of
  the linear option and of the derivative in the state's own metric;
- the linear option is the derivative at rest;
- the propagators compose, to within what the projection onto the state
  space drops at each analysis;
- runs on threads are the serial runs bit for bit.

Then the cost of a model hour, by each kind of run; the gap between the two
models as the amplitude of the initial height and the wind grows, over the
window, with the largest height relative to the depth; and a free run from
a bump of water at a straight coast, which leaves as a Kelvin wave with the
coast on its right.

``python model.py`` for the full scale, ``--quick`` for the small one; every
field of the scale is an option.
"""

from __future__ import annotations

import dataclasses
import pathlib
import threading
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sparse

from pygeoinf import testing
from pygeoinf.assimilation import LinearAutonomousSystem
from src import domain as dm
from src.common import draw_land, frame_map, land_polygons, parse, part_rng, save
from src.experiment import physics_of, setup
from src.native import mfemfields as mf
from src.places import SOUTH
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid
from src.water import HOUR

# The bump of water the free run starts from: at the south coast, km, m.
BUMP = (1600.0, SOUTH + 30.0, 80.0, 0.5)
# The free run's snapshots, hours.
SNAPSHOTS = (0, 6, 12, 24)


def _matrix(arrays: tuple, n: int, /) -> sparse.csr_matrix:
    indptr, indices, data = arrays
    return sparse.csr_matrix(
        (data, indices.astype(int), indptr.astype(int)), shape=(n, n)
    )


def _taylor(f: Any, jacobian: Any, u: np.ndarray, v: np.ndarray, /) -> list[float]:
    """The first-order expansion's remainders at u along v, relative to f(u),
    for steps falling by tens."""
    base = f(u)
    return [
        float(
            np.linalg.norm(f(u + eps * v) - base - eps * (jacobian @ v))
            / np.linalg.norm(base)
        )
        for eps in (1e-2, 1e-3, 1e-4)
    ]


def _positions(domain: Any, /) -> np.ndarray:
    top = domain.hierarchy.levels - 1
    return np.asarray(domain.hierarchy.dof_positions(top, mf.Domain.SEA))


def _bump(xy: np.ndarray, center: tuple, radius: float, /) -> np.ndarray:
    squared = (xy[:, 0] - center[0]) ** 2 + (xy[:, 1] - center[1]) ** 2
    return np.exp(-squared / (2.0 * radius**2))


def _native(scale: Scale, hierarchy: Any, psi: np.ndarray, /, **changes: Any) -> Any:
    """The extension's model at the scale's constants, any changed by name."""
    physics = dataclasses.replace(physics_of(scale), **changes)
    return mf.ShallowWater(
        hierarchy,
        np.ascontiguousarray(psi),
        gravity=physics.gravity,
        coriolis=physics.coriolis,
        friction=physics.friction,
        density=physics.density,
        deep=physics.deep,
        coast=physics.coast,
        offset=physics.offset,
    )


def _model_checks(scale: Scale, s: Any, rng: Any, /) -> dict:
    """The checks of the model in the DG space, the extension's own."""
    native, xy = s.water.native, _positions(s.main)
    n = native.sea_size
    level = native.copy_in(np.full(n, 0.3), np.zeros(n), np.zeros(n))
    out = {
        "rest": float(np.abs(native.rate(np.zeros(native.size))).max()),
        "raised": float(np.abs(native.rate(level)).max()),
    }
    print(
        f"  a lake at rest: d(q)/dt {out['rest']:.1e} at rest, "
        f"{out['raised']:.1e} m^2/s^2 at a level 0.3 m up"
    )

    # The loop against MFEM's own nonlinear form, on a torus of sea alone, its
    # depth varying with a made-up coast potential.
    bare = dm.build(dm.bare_layout(scale, cells=8), scale, refinements=0)
    bxy = _positions(bare)
    x, y = (bxy / np.asarray(bare.lengths)).T
    psi = 0.5 + 0.4 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
    torus = _native(scale, bare.hierarchy, psi)
    u = torus.copy_in(
        0.5 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
        30.0 * np.cos(2 * np.pi * y + 0.3),
        20.0 * np.sin(2 * np.pi * x - 0.7),
    )
    theirs = torus.reference_residual(u)
    out["loop"] = float(
        np.linalg.norm(torus.residual(u, sources=False) - theirs)
        / np.linalg.norm(theirs)
    )
    v = 0.01 * np.abs(u).max() * rng.standard_normal(torus.size)
    out["mfem_taylor"] = _taylor(
        lambda w: torus.residual(w, sources=False),
        _matrix(torus.reference_gradient(u, mfem_rusanov=True), torus.size),
        u,
        v,
    )
    print(
        f"  the loop against MFEM's nonlinear form, sea alone: {out['loop']:.1e}; "
        "MFEM's own Rusanov derivative, Taylor remainders "
        + " ".join(f"{t:.1e}" for t in out["mfem_taylor"])
    )
    state = native.copy_in(
        0.4 * _bump(xy, (800.0, 400.0), 80.0),
        3.0 * _bump(xy, (850.0, 420.0), 90.0),
        -2.0 * _bump(xy, (780.0, 390.0), 85.0),
    )
    v = 0.01 * np.abs(state).max() * rng.standard_normal(native.size)
    out["taylor"] = _taylor(
        lambda w: native.residual(w),
        _matrix(native.gradient(state), native.size),
        state,
        v,
    )
    print(
        "  this app's derivative, walls and sources included, Taylor remainders "
        + " ".join(f"{t:.1e}" for t in out["taylor"])
    )

    # The mass over a forced day, and the energy of a free one.
    forced = native.copy_in(
        0.5 * _bump(xy, BUMP[:2], BUMP[2]), np.zeros(n), np.zeros(n)
    )
    tau = np.concatenate(
        [0.2 * np.cos(xy[:, 1] / 300.0), 0.1 * np.sin(xy[:, 0] / 400.0)]
    )
    hour = s.water.steps(HOUR)
    after = native.run(forced, 24 * hour, s.water.dt, tau)
    out["mass"] = abs(native.mass(after) - native.mass(forced)) / abs(
        native.mass(forced)
    )
    free = _native(scale, s.main.hierarchy, s.field.values, friction=0.0)
    energies = [free.energy(forced)]
    u = forced
    for _ in range(24):
        u = free.run(u, hour, s.water.dt)
        energies.append(free.energy(u))
    energies = np.array(energies)
    out["energy"] = float(energies[-1] / energies[0])
    out["energy_rise"] = float(np.diff(energies).max() / energies[0])
    print(
        f"  the walls: mass over a forced day {out['mass']:.1e} relative; "
        f"with no wind or friction the energy after a day {out['energy']:.3f} of its "
        f"start, its largest hourly change {out['energy_rise']:+.1e}"
    )
    return out


def _operator_checks(scale: Scale, s: Any, rng: Any, /) -> dict:
    """The checks of the propagators as library operators, over an hour."""
    water, initial = s.water, s.initial
    nonlinear, linear = water.propagator(HOUR), water.linear_propagator(HOUR)
    x = initial.sample(rng=rng)
    out = {}
    started = time.perf_counter()
    out["derivative"] = testing.check_derivative(
        nonlinear, x, rng=rng, measure=initial, trials=2
    ).worst
    out["adjoint_tangent"] = testing.check_operator(
        nonlinear.derivative(x), rng=rng, measure=initial, trials=2
    ).worst
    out["adjoint_linear"] = testing.check_operator(
        linear, rng=rng, measure=initial, trials=2
    ).worst
    dx = initial.sample(rng=rng)
    at_rest = nonlinear.derivative(water.state.zero())(dx)
    by_matrix = linear(dx)
    out["at_rest"] = max(
        float(np.abs(a - b).max() / np.abs(b).max())
        for a, b in zip(water.arrays(at_rest), water.arrays(by_matrix))
        if np.abs(b).max() > 0
    )
    system = LinearAutonomousSystem(water.state, propagator=water.linear_propagator)
    out["composition"] = testing.check_propagator(
        system, (0.0, HOUR, 2.0 * HOUR), rng=rng, measure=initial, trials=2, rtol=1.0
    ).worst
    print(
        f"  the propagator's derivative by central differences {out['derivative']:.1e}; "
        f"the adjoints in the state's metric: tangent {out['adjoint_tangent']:.1e}, "
        f"linear option {out['adjoint_linear']:.1e}"
    )
    print(
        f"  the linear option against the derivative at rest {out['at_rest']:.1e}; "
        f"the propagators composed over two hours {out['composition']:.1e} "
        "(what the projection drops at the hour)"
    )
    starts = [initial.sample(rng=rng) for _ in range(4)]
    serial = [water.arrays(nonlinear(x)) for x in starts]
    threaded: list[Any] = [None] * len(starts)

    def work(k: int) -> None:
        threaded[k] = water.arrays(nonlinear(starts[k]))

    workers = [threading.Thread(target=work, args=(k,)) for k in range(len(starts))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    out["threads"] = all(
        all(np.array_equal(a, b) for a, b in zip(one, other))
        for one, other in zip(serial, threaded)
    )
    print(
        f"  four runs on four threads, bit for bit the serial runs: {out['threads']} "
        f"({time.perf_counter() - started:.1f} s for the operator checks)"
    )
    return out


def _costs(s: Any, rng: Any, /) -> dict:
    """The seconds of one model hour by each kind of run, on one thread."""
    native, water = s.water.native, s.water
    x = s.initial.sample(rng=rng)
    u, tau = water.dg(x)
    du, dtau = water.dg(s.initial.sample(rng=rng))
    steps, dt = water.steps(HOUR), water.dt
    runs = {
        "nonlinear": lambda: native.run(u, steps, dt, tau),
        "tangent": lambda: native.tangent_run(u, du, steps, dt, tau, dtau),
        "adjoint": lambda: native.adjoint_run(u, du, steps, dt, tau),
        "linear": lambda: native.linear_run(u, steps, dt, tau),
        "linear transpose": lambda: native.linear_run_transpose(du, steps, dt),
    }
    out = {}
    for name, run in runs.items():
        started = time.perf_counter()
        run()
        out[name] = time.perf_counter() - started
    print(
        f"  one model hour ({steps} steps of {dt:.1f} s), one thread: "
        + ", ".join(f"{name} {seconds:.2f} s" for name, seconds in out.items())
    )
    return out


def _gap(scale: Scale, s: Any, rng: Any, /) -> dict:
    """The two models over the window from one draw of the initial state and
    one record of wind, both scaled by each amplitude: the height's
    difference relative to the linear option's, and the largest height
    relative to the depth, at each analysis time."""
    water = s.water
    nonlinear, linear = (
        water.propagator(scale.cadence),
        water.linear_propagator(scale.cadence),
    )
    intervals = round(scale.window / scale.cadence)
    unit = 1.0 / scale.amplitude
    start = water.state.scale(unit, s.initial.sample(rng=rng))
    fresh = water.process_error(s.wind.measure, scale.cadence) if scale.wind else None
    kicks = [
        water.state.scale(unit, fresh.sample(rng=rng)) if fresh else None
        for _ in range(intervals)
    ]
    depth = scale.deep - (scale.deep - scale.coast) * s.field.values

    def trajectory(propagator: Any, amplitude: float) -> list[np.ndarray] | str:
        x = water.state.scale(amplitude, start)
        heights = [water.arrays(x)[0]]
        try:
            for kick in kicks:
                x = propagator(x)
                if kick is not None:
                    x = water.state.add(x, water.state.scale(amplitude, kick))
                heights.append(water.arrays(x)[0])
        except mf.ModelBreak as error:
            return str(error)
        return heights

    results: dict[float, Any] = {}

    def work(amplitude: float) -> None:
        results[amplitude] = (
            trajectory(nonlinear, amplitude),
            trajectory(linear, amplitude),
        )

    workers = [
        threading.Thread(target=work, args=(amplitude,))
        for amplitude in scale.amplitudes
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    out = {}
    for amplitude in scale.amplitudes:
        full, small = results[amplitude]
        if isinstance(full, str):
            out[amplitude] = {"broke": full}
            print(f"  amplitude {amplitude:g}: the nonlinear run broke: {full}")
            continue
        gaps = [
            float(np.linalg.norm(a - b) / np.linalg.norm(b))
            for a, b in zip(full, small)
        ]
        ratios = [float(np.max(np.abs(a) / depth)) for a in full]
        out[amplitude] = {"gaps": gaps, "ratios": ratios}
        print(
            f"  amplitude {amplitude:g}: the height's difference from the linear option "
            f"up to {max(gaps):.1e} of it; the largest height {max(ratios):.3f} of the "
            "depth"
        )
    return out


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part A and write its figures."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "a")
    print(f"Part A, the model ({scale.name} scale)")
    s = setup(scale)
    water = s.water
    native = water.native
    print(
        f"  the main map: {native.sea_elements} sea elements, {native.coast_faces} coast "
        f"faces; DG state {native.size} numbers, the library's state {water.state.dim} "
        f"(five fields of {s.space.dim}); depth at rest {scale.coast:g} to "
        f"{native.largest_depth:.0f} m; time step {water.dt:.1f} s, "
        f"{water.steps(scale.cadence)} to an analysis"
    )
    results: dict[str, Any] = {"dt": water.dt, "state": water.state.dim}
    results.update(_model_checks(scale, s, rng))
    results.update(_operator_checks(scale, s, rng))
    results["costs"] = _costs(s, rng)
    results["gap"] = _gap(scale, s, rng)
    _figures(scale, s, results, outdir)
    print(f"  part A: {time.perf_counter() - started:.1f} s")
    return results


def _free_run(s: Any, /) -> list[np.ndarray]:
    """The height of a free run from the bump, at the snapshots."""
    water = s.water
    native, xy = water.native, _positions(s.main)
    n = native.sea_size
    u = native.copy_in(BUMP[3] * _bump(xy, BUMP[:2], BUMP[2]), np.zeros(n), np.zeros(n))
    heights, hour = [native.project(u)[0]], water.steps(HOUR)
    for start, end in zip(SNAPSHOTS, SNAPSHOTS[1:]):
        u = native.run(u, (end - start) * hour, water.dt)
        heights.append(native.project(u)[0])
    return heights


def _figures(scale: Scale, s: Any, results: dict, outdir: pathlib.Path, /) -> None:
    polygons = land_polygons(s.main.coarse)
    grid = PlotGrid(s.space, s.main.lengths, spacing=scale.plot_spacing)
    extent = (0.0, s.main.lengths[0], 0.0, s.main.lengths[1])

    depth = scale.deep - (scale.deep - scale.coast) * s.field.values
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    image = ax.imshow(
        grid.from_values(depth), origin="lower", extent=extent, cmap="Blues"
    )
    draw_land(ax, polygons)
    frame_map(ax, s.main.lengths)
    fig.colorbar(image, ax=ax, shrink=0.8, label="depth at rest (m)")
    save(
        fig,
        outdir / "model_depth.png",
        title=f"shallow_water, part A: the shelf ({scale.name})",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)
    hours = np.arange(round(scale.window / scale.cadence) + 1) * scale.cadence / HOUR
    for amplitude, entry in results["gap"].items():
        if "gaps" not in entry:
            continue
        axes[0].semilogy(hours[1:], entry["gaps"][1:], label=f"amplitude {amplitude:g}")
        axes[1].plot(hours, entry["ratios"], label=f"amplitude {amplitude:g}")
    axes[0].set_xlabel("hours")
    axes[0].set_ylabel("height: nonlinear less linear, relative")
    axes[1].set_xlabel("hours")
    axes[1].set_ylabel("largest |height| / depth at rest")
    for ax in axes:
        ax.legend(frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    save(
        fig,
        outdir / "model_gap.png",
        title=f"shallow_water, part A: the two models as the amplitude grows ({scale.name})",
    )

    heights = _free_run(s)
    limit = BUMP[3] * 0.5
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), constrained_layout=True)
    for ax, hour, height in zip(axes.ravel(), SNAPSHOTS, heights):
        image = ax.imshow(
            grid.from_values(height),
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        draw_land(ax, polygons)
        frame_map(ax, s.main.lengths)
        ax.set_title(f"{hour} h", loc="left")
    fig.colorbar(image, ax=axes, shrink=0.6, label="height (m)")
    save(
        fig,
        outdir / "model_kelvin.png",
        title=f"shallow_water, part A: a bump at the coast, run free ({scale.name})",
    )


def main() -> None:
    """Run part A from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
