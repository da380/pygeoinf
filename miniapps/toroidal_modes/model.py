"""Part A, the model: the toroidal modes of PREM's mantle and every piece of
the problem, checked.

The spectrum in the band and the data chosen from it; PREM's published
frequencies recovered once PREM's own transverse isotropy and physical
dispersion are put back; the shear and density kernels of a few modes; the
check ladder on the forward operator (its derivative, second derivative and
adjoint); the concavity of the fundamental modes along the shear modulus
alone, and its loss once the density moves; the mass and moment of inertia
kept; the priors' draws and measured correlations; the truth; the cost of an
evaluation.

Run as ``python model.py [--quick] [options]``; ``--help`` lists them.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import numpy as np

from src import problem as P
from src.common import parse, part_rng, save
from src.plots import plot_field, profile_axes, range_bars
from src.experiment import Experiment, setup
from src.scale import FULL, QUICK, Scale
from src.toroidal import Mantle

import matplotlib.pyplot as plt  # noqa: E402

from pygeoinf.testing import (  # noqa: E402
    check_derivative,
    check_operator,
    check_second_derivative,
)

#: PREM's published frequencies, mHz, and the modes they are of.
PUBLISHED = {(0, 2): 0.37917, (0, 3): 0.58616, (0, 4): 0.76566, (0, 5): 0.92824}


def published_check() -> list[tuple[int, int, float, float]]:
    """PREM's own frequencies of a few modes: its transverse isotropy kept,
    and its moduli moved from their reference period of one second to each
    mode's own by its physical dispersion, ``(2 / (pi Q_mu)) ln(f / 1 Hz)``,
    iterated to the mode's frequency."""
    mantle = Mantle(isotropic=False)
    qmu = mantle.nodal("qmu", missing="nan")
    rows = []
    for (n, ell), published in PUBLISHED.items():
        f = mantle.modes(ell, n + 1)[n].frequency
        for _ in range(4):
            dispersed = 1.0 + (2.0 / (np.pi * qmu)) * np.log(f * 1e-3)
            f = mantle.modes(ell, n + 1, dispersed)[n].frequency
        rows.append((n, ell, f, published))
    return rows


def spectrum_figure(experiment: Experiment, outdir: pathlib.Path) -> None:
    mantle, scale = experiment.spaces.mantle, experiment.scale
    fig, ax = plt.subplots(figsize=(7, 5))
    chosen = set(experiment.modes)
    for ell in scale.degrees:
        modes = mantle.modes(ell, 8)
        for mode in modes:
            inside = (mode.n, ell) in chosen
            ax.plot(
                ell,
                mode.frequency,
                "o",
                ms=4,
                color=f"C{mode.n % 10}",
                mfc=None if inside else "none",
            )
    ax.axhline(scale.band, color="k", lw=0.8, ls="--")
    ax.set_xlabel("degree l")
    ax.set_ylabel("frequency (mHz)")
    ax.set_ylim(0.0, 1.6 * scale.band)
    ax.text(
        scale.degrees[0],
        scale.band * 1.02,
        f"band's top, {scale.band:g} mHz: {len(experiment.modes)} modes (filled)",
        fontsize=8,
    )
    save(
        fig,
        outdir / "a_spectrum.png",
        title="Toroidal modes of the reference, by overtone",
    )


def kernel_figure(experiment: Experiment, outdir: pathlib.Path) -> list:
    """Each chosen mode's ``d ln f / d m`` per km of radius, for the shear
    modulus and the density."""
    mantle = experiment.spaces.mantle
    modes = sorted(experiment.modes, key=lambda m: (m[1], m[0]))
    fundamentals = [m for m in modes if m[0] == 0]
    overtones = [m for m in modes if m[0] > 0]
    picks = [fundamentals[0], fundamentals[-1]] + overtones[:1] + overtones[-1:]
    picks = list(dict.fromkeys(picks))
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    for k, (n, ell) in enumerate(picks):
        mode = mantle.modes(ell, n + 1)[n]
        shear, density = mantle.kernels(mode)
        # Per unit radius in km, of ln f: d ln f = d omega^2 / (2 omega^2).
        per_km = 1e3 / (2.0 * mode.omega2 * mantle.weights)
        for ax, kernel in zip(axes, (shear, density)):
            for e in range(mantle.shape[0]):
                ax.plot(
                    (kernel * per_km)[e],
                    mantle.r[e] / 1e3,
                    color=f"C{k}",
                    label=f"{n}T{ell}" if e == 0 else None,
                )
    for ax, name in zip(axes, ("shear modulus", "density")):
        profile_axes(ax, experiment)
        ax.set_xlabel(f"d ln f / d m, {name} (per km)")
        ax.axvline(0.0, color="k", lw=0.5)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    axes[0].legend(fontsize=8)
    save(fig, outdir / "a_kernels.png", title="Kernels of a few modes")
    return picks


def prior_figure(experiment: Experiment, rng, outdir: pathlib.Path) -> dict:
    """Draws of the two priors, the density's conditioned, their pointwise
    standard deviations, and the measured correlation."""
    spaces, scale = experiment.spaces, experiment.scale
    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    for k in range(scale.draws):
        draw = experiment.conditioning(experiment.prior.sample(rng=rng))
        shear, density = spaces.split(draw)
        plot_field(axes[0], experiment, shear, color=f"C{k}", lw=0.8)
        plot_field(axes[1], experiment, density, color=f"C{k}", lw=0.8)
    covariance = {
        "shear": P._component_covariance(experiment.shear_prior),
        "density": P._component_covariance(experiment.density_prior),
    }
    matrix = experiment.conditioning.matrix(form="components")
    dim = spaces.field.dim
    block = matrix[dim:, dim:]
    covariance["density, conditioned"] = block @ covariance["density"] @ block.T
    stds = {}
    for name, c in covariance.items():
        std = np.sqrt(np.einsum("ij,jk,ik->i", spaces.evaluation, c, spaces.evaluation))
        stds[name] = (float(std.min()), float(std.max()))
        std = std.reshape(spaces.mantle.shape)
        for e in range(std.shape[0]):
            axes[2].plot(
                100.0 * std[e],
                spaces.mantle.r[e] / 1e3,
                color={"shear": "C0", "density": "C1"}.get(name, "C3"),
                ls="--" if "conditioned" in name else "-",
                label=name if e == 0 else None,
            )
    for ax, title in zip(
        axes, ("shear modulus (%)", "density, conditioned (%)", "pointwise std (%)")
    ):
        profile_axes(ax, experiment)
        ax.set_xlabel(title)
    axes[2].legend(fontsize=8)
    save(fig, outdir / "a_priors.png", title="Draws of the priors")

    separations = np.linspace(0.0, 900.0, 91)[1:]
    fig, ax = plt.subplots(figsize=(6, 4))
    measured = {}
    for name, style in (
        ("shear", dict(color="C0")),
        ("density", dict(color="C1", ls="--")),
        ("density, conditioned", dict(color="C3")),
    ):
        ax.plot(
            separations,
            P.correlation_function(spaces, covariance[name], separations),
            label=name,
            **style,
        )
        measured[name] = P.correlation_length(spaces, covariance[name])
    ax.axhline(np.exp(-1.0), color="k", lw=0.5)
    ax.axhline(0.0, color="k", lw=0.3)
    ax.axvline(scale.correlation, color="k", lw=0.5, ls="--")
    ax.set_xlabel("separation from the middle of the lower mantle (km)")
    ax.set_ylabel("correlation")
    ax.legend(fontsize=8)
    save(
        fig,
        outdir / "a_correlation.png",
        title="The priors' measured correlation (shear and density alike before the constraint)",
    )
    return {"std": stds, "correlation_length": measured}


def truth_figure(experiment: Experiment, outdir: pathlib.Path) -> None:
    spaces = experiment.spaces
    shear, density = spaces.split(experiment.truth)
    fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    plot_field(axes[0], experiment, shear, color="k")
    plot_field(axes[1], experiment, density, color="k")
    for k, (ax, name) in enumerate(zip(axes, ("shear modulus", "density"))):
        range_bars(
            ax,
            experiment,
            experiment.true_properties[4 * k : 4 * k + 4],
            color="C3",
            lw=3,
            alpha=0.6,
        )
        profile_axes(ax, experiment)
        ax.set_xlabel(f"{name}, relative to the reference (%)")
        ax.axvline(0.0, color="k", lw=0.5)
    save(fig, outdir / "a_truth.png", title="The truth and its depth averages (red)")


def checks(experiment: Experiment, rng) -> dict:
    """The check ladder on the forward operator, at a draw of the prior,
    with finite-difference steps a hundredth of a draw's size."""
    forward, prior = experiment.forward, experiment.prior
    point = experiment.conditioning(prior.sample(rng=rng))
    step = 1e-2 * experiment.draw_size()
    report = {
        "derivative": check_derivative(
            forward, point, rng=rng, measure=prior, step=step, rtol=1e-6
        ).worst,
        "second derivative": check_second_derivative(
            forward, point, rng=rng, measure=prior, step=step, rtol=1e-5
        ).worst,
        "adjoint": check_operator(
            forward.derivative(point), rng=rng, measure=prior
        ).worst,
        "conditioned derivative": check_derivative(
            experiment.bayesian_forward, point, rng=rng, measure=prior, step=step
        ).worst,
    }
    # A Taylor table: the central difference's error against the step, the
    # direction a draw of the prior and the steps multiples of it.
    space = experiment.model_space
    direction = prior.sample(rng=rng)
    derivative = forward.derivative(point)(direction)
    taylor = []
    for step in experiment.scale.taylor_steps:
        plus = forward(space.axpy(step, direction, space.copy(point)))
        minus = forward(space.axpy(-step, direction, space.copy(point)))
        error = np.linalg.norm((plus - minus) / (2.0 * step) - derivative)
        taylor.append((step, float(error / np.linalg.norm(derivative))))
    report["taylor"] = taylor
    return report


def concavity(experiment: Experiment, rng, *, directions: int = 20) -> dict:
    """``f''[h, h]`` of every datum along directions drawn from the prior,
    the density's conditioned: the shear modulus's alone, the density's
    alone, and both fields'. Along the shear modulus alone a fundamental
    mode's frequency is concave, the stiffness being linear in it and the
    mass fixed; nothing else need be."""
    forward, prior = experiment.forward, experiment.prior
    spaces = experiment.spaces
    point = experiment.truth
    fundamental = np.array([n == 0 for n, _ in experiment.modes])
    found = {}
    zero = np.zeros(spaces.field.dim)
    for kind in ("the shear modulus alone", "the density alone", "both fields"):
        signs = []
        for _ in range(directions):
            draw = experiment.conditioning(prior.sample(rng=rng))
            shear, density = spaces.split(draw)
            if kind == "the shear modulus alone":
                draw = spaces.join(shear, zero)
            elif kind == "the density alone":
                draw = spaces.join(zero, density)
            curvature = forward.second_derivative(point, draw)(draw)
            signs.append(np.asarray(curvature))
        signs = np.array(signs)
        found[kind] = {
            "fundamentals positive": int(np.sum(signs[:, fundamental] > 0.0)),
            "fundamentals": int(signs[:, fundamental].size),
            "overtones positive": int(np.sum(signs[:, ~fundamental] > 0.0)),
            "overtones": int(signs[:, ~fundamental].size),
        }
    return found


def costs(experiment: Experiment, rng) -> dict:
    forward, prior = experiment.forward, experiment.prior
    point = experiment.truth
    direction = prior.sample(rng=rng)
    repeats = experiment.scale.timing_repeats

    def best(function) -> float:
        times = []
        for _ in range(repeats):
            started = time.perf_counter()
            function()
            times.append(time.perf_counter() - started)
        return min(times)

    solver = experiment.solver
    other = prior.sample(rng=rng)

    def fresh(function) -> Any:
        # Every call at a model none of the operator's caches holds.
        def call() -> None:
            solver._jacobian = solver._spectra = None
            function()

        return call

    return {
        "value": best(fresh(lambda: forward(point))),
        "linearization": best(fresh(lambda: forward.at(point))),
        "second derivative": best(
            fresh(lambda: forward.second_derivative(point, direction))
        ),
        "further direction": best(lambda: forward.second_derivative(point, other)),
    }


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    started = time.perf_counter()
    print(f"\n=== A. The model ({scale.name} scale) ===")
    experiment = setup(scale)
    rng = part_rng(scale.seed, "a")
    results: dict = {"modes": len(experiment.modes)}

    rows = published_check()
    print("PREM's published frequencies, its anisotropy and dispersion put back:")
    worst = 0.0
    for n, ell, f, published in rows:
        worst = max(worst, abs(f - published) / published)
        print(f"  {n}T{ell}: {f:.5f} mHz against {published:.5f}")
    results["published"] = worst

    spectrum_figure(experiment, outdir)
    picks = kernel_figure(experiment, outdir)
    print(f"kernels of {', '.join(f'{n}T{ell}' for n, ell in picks)}")

    found = checks(experiment, rng)
    results["checks"] = found
    print(
        "checks, worst relative disagreement: derivative "
        f"{found['derivative']:.1e}, second derivative "
        f"{found['second derivative']:.1e}, adjoint {found['adjoint']:.1e}, "
        f"conditioned derivative {found['conditioned derivative']:.1e}"
    )
    print(
        "Taylor table, the central difference's relative error: "
        + ", ".join(f"{step:g}: {error:.1e}" for step, error in found["taylor"])
    )

    curvature = concavity(experiment, rng)
    results["concavity"] = curvature
    for kind, counts in curvature.items():
        print(
            f"curvature along {kind}: {counts['fundamentals positive']} of "
            f"{counts['fundamentals']} fundamental values upward, "
            f"{counts['overtones positive']} of {counts['overtones']} overtone "
            "values upward"
        )

    print(
        "the data's frequencies on the fixed mesh against one with nearly "
        "eight times its elements: "
        f"within {experiment.mesh_error:.1e}"
    )
    results["mesh"] = experiment.mesh_error
    effective = {
        name: P.effective_parameters(experiment.spaces, measure)
        for name, measure in (
            ("shear", experiment.shear_prior),
            ("density", experiment.density_prior),
        )
    }
    results["effective"] = effective
    layers = (
        "independent layers"
        if scale.jump_fraction is None
        else f"jumps within {scale.jump_fraction:g} of the pointwise std"
    )
    print(
        f"the priors' effective numbers of parameters ({layers}): "
        + ", ".join(f"{k} {v:.1f}" for k, v in effective.items())
        + f", of {experiment.spaces.field.dim} components each"
    )

    _, density = experiment.spaces.split(experiment.truth)
    kept = experiment.constraint @ density
    results["kept"] = float(np.max(np.abs(kept)))
    print(
        f"the truth's change of mass {kept[0]:.1e} and of moment of inertia "
        f"{kept[1]:.1e}, as fractions of the mantle's"
    )

    priors = prior_figure(experiment, rng, outdir)
    results["priors"] = priors
    for name, (low, high) in priors["std"].items():
        print(f"pointwise std, {name}: {100 * low:.2f}% to {100 * high:.2f}%")
    print(
        "measured 1/e correlation in the lower mantle: "
        + ", ".join(f"{k} {v:.0f} km" for k, v in priors["correlation_length"].items())
    )
    truth_figure(experiment, outdir)
    print("the truth's depth averages (%):")
    for name, value in zip(experiment.property_names, experiment.true_properties):
        print(f"  {name:<28s} {100 * value:+.3f}")

    cost = costs(experiment, rng)
    results["costs"] = cost
    print(
        f"costs: frequencies {1e3 * cost['value']:.1f} ms, frequencies and "
        f"derivative {1e3 * cost['linearization']:.1f} ms, second derivative "
        f"in a direction {1e3 * cost['second derivative']:.1f} ms at a new model "
        f"and {1e3 * cost['further direction']:.1f} ms in each further one"
    )
    print(f"part A took {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
