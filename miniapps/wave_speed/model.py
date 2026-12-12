"""Part A, the model: the wave equation with its speed in the state, and its
checks.

``u_tt = (c^2 u_x)_x`` on a circle of circumference one, ``c = exp(theta)``,
by leapfrog on the library's circle space with the library's divergence-form
operator, the speed carried in the state ``(u, v, theta)`` unchanged in time.
Shown and checked here:

- the priors: draws of the wave speed, the log speed's and the initial
  displacement's correlation functions, exact and measured from draws;
- the truth, a draw of the joint prior, as a wave field over the window,
  with the receivers;
- the energy over the window, bounded with no drift;
- leapfrog's dispersion at a constant speed: each mode's frequency, measured
  from a run, against the scheme's own and against ``(omega dt)^2 / 24``,
  and the run against the exact per-mode solution of the scheme;
- the coefficient's map against the library's operator, which a constant
  coefficient makes the Laplacian scaled;
- Taylor tests of the propagator's derivative in the displacement, the
  velocity and the log speed, over the whole window;
- the library's checks of the derivative, of its adjoint in the state's
  metric and of the composition rule, for the field and for a speed constant
  around the circle;
- the cost of each kind of run over the window.

``python model.py`` for the full scale, ``--quick`` for the small one; every
field of the scale is an option.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import DirectSum, EuclideanSpace, GaussianMeasure, testing
from pygeoinf.probability.base import product
from src.common import parse, part_rng, save
from src.experiment import Experiment, setup
from src.model import WaveSpeedSystem, exact_constant_speed
from src.scale import FULL, QUICK, Scale

TITLE = "Wave speed, part A"
# Draws of the wave speed shown beside the truth's.
SHOWN = 5
# The smallest Taylor steps a slope is fitted over.
_FITTED = 4


def _correlation(space: Any, measure: Any, rng: np.random.Generator, draws: int, /):
    """A homogeneous measure's correlation with the point at zero, along the
    grid: exactly from its covariance, and measured from draws over every
    pair of grid points the same distance apart."""
    grid = space.grid_axes[0]
    at_zero = space.point_evaluation_operator([0.0]).adjoint(np.ones(1))
    covariance = measure.covariance(at_zero)
    exact = covariance / covariance[0]
    samples = np.array([measure.sample(rng=rng) for _ in range(draws)])
    samples -= samples.mean(axis=0)
    shifts = [np.mean(samples * np.roll(samples, -k, axis=1)) for k in range(grid.size)]
    measured = np.array(shifts) / shifts[0]
    return grid, exact, measured


def _length(grid: np.ndarray, correlation: np.ndarray, /) -> float:
    """Where the correlation first falls below 1/e, interpolated."""
    below = np.flatnonzero(correlation < np.exp(-1.0))[0]
    x0, x1 = grid[below - 1], grid[below]
    y0, y1 = correlation[below - 1], correlation[below]
    return float(x0 + (np.exp(-1.0) - y0) * (x1 - x0) / (y1 - y0))


def priors_figure(
    experiment: Experiment, truth: Any, rng: np.random.Generator, outdir: pathlib.Path
) -> None:
    """Draws of the speed and of the initial displacement, and the
    correlation functions of their priors."""
    scale = experiment.scale
    displacement_space, _, speed_space = experiment.state_space.subspaces
    grid = experiment.grid
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    for _ in range(SHOWN):
        ax.plot(grid, np.exp(experiment.speed_prior.sample(rng=rng)), lw=0.8)
    ax.plot(grid, np.exp(truth.initial_state[2]), "k", lw=2.0, label="truth")
    ax.set(xlabel="x", ylabel="c(x)", title="wave speed: prior draws and the truth")
    ax.legend()

    ax = axes[1]
    for name, space, measure in (
        ("log speed", speed_space, experiment.speed_prior),
        ("initial displacement", displacement_space, experiment.displacement_prior),
    ):
        shown, exact, measured = _correlation(space, measure, rng, scale.draws)
        half = shown <= 0.5
        length = _length(shown, exact)
        print(f"  {name}: correlation falls to 1/e at {length:.4f}")
        (line,) = ax.plot(
            shown[half], exact[half], label=f"{name} (1/e at {length:.3f})"
        )
        ax.plot(shown[half], measured[half], ".", color=line.get_color(), ms=3)
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set(
        xlabel="separation",
        ylabel="correlation",
        title=f"exact (lines), from {scale.draws} draws (dots)",
    )
    ax.legend()

    ax = axes[2]
    for _ in range(3):
        ax.plot(grid, experiment.displacement_prior.sample(rng=rng), lw=0.8)
    ax.set(xlabel="x", ylabel="u_0(x)", title="initial displacement: prior draws")
    save(fig, outdir / "priors.png", title=f"{TITLE}: the priors")


def field_figure(experiment: Experiment, truth: Any, outdir: pathlib.Path) -> None:
    """The truth's displacement over the window, and its wave speed."""
    grid, times = experiment.grid, experiment.times
    field = np.array([truth.initial_state[0]] + [state[0] for state in truth.states])
    moments = np.concatenate([[0.0], times])
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 9), height_ratios=(1, 4), sharex=True
    )
    top.plot(grid, np.exp(truth.initial_state[2]), "k")
    top.set(ylabel="c(x)", title="the truth's wave speed")
    for place in experiment.scale.receivers:
        top.axvline(place, color="tab:red", lw=0.8)
    limit = float(np.max(np.abs(field)))
    bottom.pcolormesh(
        grid, moments, field, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto"
    )
    for place in experiment.scale.receivers:
        bottom.axvline(place, color="k", lw=0.6, ls="--")
    bottom.set(
        xlabel="x",
        ylabel="t",
        title="the truth's displacement; receivers dashed",
    )
    save(fig, outdir / "field.png", title=f"{TITLE}: the truth")


def energy_check(experiment: Experiment, truth: Any, outdir: pathlib.Path) -> dict:
    """The energy at every step of the truth's run over the window."""
    system = experiment.system
    leapfrog = system.leapfrog
    u, v, theta = truth.initial_state
    coefficient = leapfrog.coefficient_of(theta)
    steps = round(experiment.scale.window / system.step)
    energies = [leapfrog.energy(u, v, coefficient)]
    # One step a run: the stepper the system runs, its state read after each.
    for _ in range(steps):
        u, v, _ = leapfrog.run(u, v, coefficient, 1)
        energies.append(leapfrog.energy(u, v, coefficient))
    energies = np.array(energies)
    relative = energies / energies[0] - 1.0
    moments = system.step * np.arange(steps + 1)
    slope = float(np.polyfit(moments, relative, 1)[0])
    print(
        f"  energy: largest relative change {np.max(np.abs(relative)):.2e}, "
        f"trend {slope:.1e} per unit time"
    )
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(moments, relative, lw=0.6)
    ax.set(
        xlabel="t",
        ylabel="E(t) / E(0) - 1",
        title=f"bounded, no drift: trend {slope:.1e} a unit time",
    )
    save(fig, outdir / "energy.png", title=f"{TITLE}: the energy at every step")
    return {"energy_change": float(np.max(np.abs(relative))), "energy_trend": slope}


def dispersion_check(
    experiment: Experiment, rng: np.random.Generator, outdir: pathlib.Path
) -> dict:
    """Leapfrog's dispersion at a constant speed, mode by mode."""
    scale, system = experiment.scale, experiment.system
    leapfrog, step = system.leapfrog, system.step
    space = leapfrog.space
    speed = scale.dispersion_speed
    steps = round(scale.window / step)
    u0 = experiment.displacement_prior.sample(rng=rng)
    v0 = experiment.velocity_prior.sample(rng=rng)
    coefficient = leapfrog.coefficient_of(np.full(space.shape, np.log(speed)))
    u_end, v_end, trajectory = leapfrog.run(u0, v0, coefficient, steps, keep=True)

    # Each mode of the scheme obeys u_{n+1} + u_{n-1} = 2 cos(phi) u_n, with
    # cos(phi) = 1 - (omega dt)^2 / 2: its frequency phi / dt, measured from
    # the run by least squares over the whole window.
    history = np.array([space.to_components(u) for u in trajectory.displacements])
    middle, outer = history[1:-1], history[2:] + history[:-2]
    cosine = np.sum(middle * outer, axis=0) / (2.0 * np.sum(middle**2, axis=0))
    omega = speed * np.sqrt(space.laplacian_eigenvalues)
    moving = omega > 0.0
    measured = np.arccos(np.clip(cosine[moving], -1.0, 1.0)) / step
    scheme = 2.0 / step * np.arcsin(omega[moving] * step / 2.0)
    error = measured / omega[moving] - 1.0
    leading = (omega[moving] * step) ** 2 / 24.0
    agreement = float(np.max(np.abs(measured - scheme) / scheme))

    # The run against the scheme's exact per-mode solution at the end.
    phi = np.arccos(1.0 - 0.5 * (omega * step) ** 2)
    cu, cv = space.to_components(u0), space.to_components(v0)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_mode = np.where(
            moving,
            cu * np.cos(steps * phi) + step * cv * np.sin(steps * phi) / np.sin(phi),
            cu + cv * steps * step,
        )
    scheme_end = space.from_components(per_mode)
    against_scheme = float(np.linalg.norm(u_end - scheme_end) / np.linalg.norm(u_end))
    exact_end, _ = exact_constant_speed(space, u0, v0, speed, steps * step)
    against_equation = float(
        np.linalg.norm(u_end - exact_end) / np.linalg.norm(exact_end)
    )
    print(
        f"  dispersion at c = {speed:g}: measured frequencies against the "
        f"scheme's {agreement:.1e}; the run against the scheme's per-mode "
        f"solution {against_scheme:.1e}, against the equation's "
        f"{against_equation:.1e} at t = {steps * step:g}"
    )

    # Where the initial state's energy lies, mode by mode.
    energy = 0.5 * (cv**2 + omega**2 * cu**2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = np.argsort(omega[moving])
    ax.loglog(omega[moving][order], leading[order], "k-", label="(omega dt)^2 / 24")
    ax.loglog(omega[moving], np.abs(error), ".", ms=4, label="measured from the run")
    ax.set(
        xlabel="omega",
        ylabel="relative frequency error",
        title=f"leapfrog at c = {speed:g}, dt = {step:.3g}",
    )
    twin = ax.twinx()
    twin.semilogy(omega[moving], energy[moving], ".", color="0.7", ms=3)
    twin.set_ylabel("initial energy in the mode (grey)")
    ax.legend(loc="upper left")
    save(fig, outdir / "dispersion.png", title=f"{TITLE}: dispersion")
    return {
        "dispersion_agreement": agreement,
        "against_scheme": against_scheme,
        "against_equation": against_equation,
    }


def operator_check(experiment: Experiment, rng: np.random.Generator) -> dict:
    """The app's map of the coefficient against the library's operator, and
    the library's operator at a constant against the Laplacian scaled."""
    leapfrog = experiment.system.leapfrog
    space = leapfrog.space
    speed_draw = experiment.speed_prior.sample(rng=rng)
    u = experiment.displacement_prior.sample(rng=rng)
    b = np.exp(2.0 * speed_draw)
    library = space.diffusion_operator(b)(u)
    direct = leapfrog.coefficient_action(b, u)
    against_library = float(np.max(np.abs(library - direct)) / np.max(np.abs(library)))
    w = experiment.displacement_prior.sample(rng=rng)
    transpose = float(
        abs(direct @ w - b @ leapfrog.coefficient_transpose(u, w)) / abs(direct @ w)
    )
    constant = 1.7
    laplacian = space.from_components(
        space.laplacian_eigenvalues * space.to_components(u)
    )
    scaled = float(
        np.max(np.abs(space.diffusion_operator(constant)(u) - constant * laplacian))
        / np.max(np.abs(constant * laplacian))
    )
    print(
        f"  the coefficient's map against the library's operator {against_library:.1e}, "
        f"its transpose {transpose:.1e}; a constant coefficient against the "
        f"Laplacian scaled {scaled:.1e}"
    )
    return {
        "against_library": against_library,
        "transpose": transpose,
        "scaled": scaled,
    }


def taylor_check(
    experiment: Experiment, truth: Any, rng: np.random.Generator, outdir: pathlib.Path
) -> dict:
    """The propagator over the window: the first-order expansion's remainder
    along a prior draw in each summand, and in all three at once."""
    scale = experiment.scale
    space = experiment.state_space
    flow = experiment.system.propagator(scale.window)
    point = truth.initial_state
    linearization = flow.at(point)
    base = linearization.value
    size = space.norm(base)
    draw = experiment.prior.sample(rng=rng)
    directions = {}
    for index, label in enumerate(space.labels):
        direction = space.zero()
        direction = tuple(
            np.array(draw[i]) if i == index else part
            for i, part in enumerate(direction)
        )
        directions[label] = direction
    directions["all three"] = draw
    steps = np.array(scale.taylor_steps)
    slopes = {}
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, direction in directions.items():
        change = linearization.derivative(direction)
        remainders = []
        for eps in steps:
            moved = flow(space.axpy(eps, direction, space.copy(point)))
            remainder = space.subtract(
                space.subtract(moved, base), space.scale(eps, change)
            )
            remainders.append(space.norm(remainder) / size)
        remainders = np.array(remainders)
        # The flow is linear in the displacement and the velocity at a fixed
        # speed, so along those the remainder is rounding and has no slope.
        if np.max(remainders) < 1e-10:
            slopes[label] = None
            ax.loglog(
                steps,
                np.maximum(remainders, 1e-17),
                "x--",
                label=f"{label}: linear, at most {np.max(remainders):.0e}",
            )
            continue
        # The slope over the smallest steps: at the largest the remainder
        # saturates, the linearization already far off over the window.
        small = slice(-_FITTED, None)
        slope = float(np.polyfit(np.log(steps[small]), np.log(remainders[small]), 1)[0])
        slopes[label] = slope
        ax.loglog(
            steps,
            remainders,
            "o-",
            label=f"{label}: slope {slope:.2f} (smallest {_FITTED})",
        )
    top = max(
        np.max(line.get_ydata()) for line in ax.get_lines() if line.get_marker() == "o"
    )
    ax.loglog(steps, top * (steps / steps[0]) ** 2, "k:", label="slope 2")
    ax.set(
        xlabel="step along a prior draw",
        ylabel="|Phi(x + e d) - Phi(x) - e Phi'(x) d| / |Phi(x)|",
        title=f"the propagator over the window, t = {scale.window:g}",
    )
    ax.legend()
    save(fig, outdir / "taylor.png", title=f"{TITLE}: Taylor tests")
    print(
        "  Taylor slopes over the window: "
        + ", ".join(
            f"{label} " + ("linear" if slope is None else f"{slope:.2f}")
            for label, slope in slopes.items()
        )
    )
    return {"taylor_slopes": slopes}


def library_checks(
    experiment: Experiment, truth: Any, rng: np.random.Generator
) -> dict:
    """The library's checks of the derivative, of its adjoint in the state's
    metric, and of the composition rule; for the field over an interval and
    over the window, and for a speed constant around the circle."""
    scale, system = experiment.scale, experiment.system
    prior, point = experiment.prior, truth.initial_state
    found = {}
    for name, duration in (
        ("an interval", scale.cadence),
        ("the window", scale.window),
    ):
        flow = system.propagator(duration)
        derivative = testing.check_derivative(flow, point, measure=prior, rng=rng)
        adjoint = testing.check_operator(
            flow.at(point).derivative, measure=prior, rng=rng
        )
        found[name] = (derivative.worst, adjoint.worst)
        print(
            f"  over {name}: derivative against differences {derivative.worst:.1e}, "
            f"adjoint in the state's metric {adjoint.worst:.1e}"
        )
    times = [0.0, scale.cadence, 2.0 * scale.cadence, 5.0 * scale.cadence]
    composition = testing.check_propagator(
        system, times, measure=prior, rng=rng, rtol=1e-12
    )
    # Exact by construction: a propagator is its steps, and two propagators
    # in turn take the same steps. Checked for the bookkeeping of times.
    print(f"  composition rule {composition.worst:.1e} (the same steps either way)")

    # The same model with one speed around the circle, as part B runs it.
    displacement_space, velocity_space, _ = experiment.state_space.subspaces
    one = DirectSum(
        [displacement_space, velocity_space, EuclideanSpace(1)],
        labels=experiment.state_space.labels,
    )
    one_system = WaveSpeedSystem(one, step=system.step, max_speed=scale.max_speed)
    one_point = (point[0], point[1], np.array([0.05]))
    flow = one_system.propagator(scale.window)
    one_prior = product(
        [
            experiment.displacement_prior,
            experiment.velocity_prior,
            GaussianMeasure.from_standard_deviation(EuclideanSpace(1), scale.speed_std),
        ]
    )
    derivative = testing.check_derivative(flow, one_point, measure=one_prior, rng=rng)
    adjoint = testing.check_operator(
        flow.at(one_point).derivative, measure=one_prior, rng=rng
    )
    found["one speed"] = (derivative.worst, adjoint.worst)
    print(
        f"  one speed, over the window: derivative {derivative.worst:.1e}, "
        f"adjoint {adjoint.worst:.1e}"
    )
    found["composition"] = composition.worst
    return {"checks": found}


def timings(experiment: Experiment, truth: Any, rng: np.random.Generator) -> dict:
    """The cost of a run over the window, of a run that keeps its trajectory,
    and of a tangent and an adjoint on it."""
    scale = experiment.scale
    flow = experiment.system.propagator(scale.window)
    point = truth.initial_state
    direction = experiment.prior.sample(rng=rng)

    def best(action: Any) -> float:
        times = []
        for _ in range(scale.timing_repeats):
            started = time.perf_counter()
            action()
            times.append(time.perf_counter() - started)
        return min(times)

    linearization = flow.at(point)
    cost = {
        "value": best(lambda: flow(point)),
        "value and trajectory": best(lambda: flow.at(point)),
        "tangent": best(lambda: linearization.derivative(direction)),
        "adjoint": best(lambda: linearization.derivative.adjoint(direction)),
    }
    steps = round(scale.window / experiment.system.step)
    print(f"  costs over the window, {steps} steps of {experiment.system.step:.3g}:")
    for name, seconds in cost.items():
        print(f"    {name:22s} {1e3 * seconds:8.1f} ms")
    return {"costs": cost}


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Part A at a scale: every figure and check."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "a")
    experiment = setup(scale)
    system = experiment.system
    print(
        f"{TITLE} at the {scale.name} scale: {scale.points} points, step "
        f"{system.step:.4g} ({round(scale.cadence / system.step)} an analysis), "
        f"{len(experiment.times)} analyses, data error {experiment.noise_std:.3g}"
    )
    truth = experiment.simulate(rng)
    speed = np.exp(truth.initial_state[2])
    print(f"  the truth's wave speed from {speed.min():.3f} to {speed.max():.3f}")
    results: dict = {}
    priors_figure(experiment, truth, rng, outdir)
    field_figure(experiment, truth, outdir)
    results |= energy_check(experiment, truth, outdir)
    results |= dispersion_check(experiment, rng, outdir)
    results |= operator_check(experiment, rng)
    results |= taylor_check(experiment, truth, rng, outdir)
    results |= library_checks(experiment, truth, rng)
    results |= timings(experiment, truth, rng)
    print(f"part A: {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    """Run part A from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
