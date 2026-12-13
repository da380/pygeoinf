"""Part B, point: the MAP model, the same problem linearized about the
reference, and the Backus-Gilbert averaging kernels.

- **The MAP model**, by Gauss-Newton with conjugate gradients preconditioned
  by the prior's covariance, from the reference. The forward operator is
  composed with the projection that keeps the mantle's mass and moment of
  inertia with respect to the density prior's covariance, so that the
  unconditioned prior on the model space gives the posterior of the prior
  conditioned on them, and the MAP model keeps them.
- **The linearized problem's MAP**, the posterior mean of the problem
  linearized about the reference: how far the nonlinearity moves the answer
  at these amplitudes.
- **The averaging kernels** of the Backus-Gilbert estimator for the eight
  depth averages on the linearized problem, with the prior's covariance as
  the weight on the models: what each estimate averages, of each field,
  against the depth range it is meant to.

Printed: the search, the misfits, the eight averages of each answer against
the truth's, the cost.

Run as ``python point.py [--quick] [options]``; ``--help`` lists them.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np

from pygeoinf import (
    BackusGilbert,
    LinearForwardProblem,
    LinearGaussianInversion,
    MaximumAPosteriori,
)
from pygeoinf.numerics.optimization import NewtonCG
from src import problem as P
from src.common import parse, plt, save
from src.experiment import Experiment, setup
from src.plots import nodal_density, plot_band, plot_field, profile_axes, range_bars
from src.scale import FULL, QUICK, Scale


def nodal_jacobian(experiment: Experiment, model, /) -> np.ndarray:
    """The frequencies' derivative with respect to the two fields' values
    at the nodes, one row per datum, shear's nodes then density's."""
    spaces = experiment.spaces
    mantle = spaces.mantle
    mu, rho = experiment.solver.scales(model)
    rows = []
    for n, ell in experiment.modes:
        mode = mantle.modes(ell, n + 1, mu, rho)[n]
        shear, density = mantle.kernels(mode)
        factor = mode.frequency / (2.0 * mode.omega2)
        rows.append(factor * np.concatenate([shear.reshape(-1), density.reshape(-1)]))
    return np.array(rows)


def pointwise_std(experiment: Experiment, /) -> tuple[np.ndarray, np.ndarray]:
    """The priors' pointwise standard deviations at the nodes, the density's
    conditioned on the constraint."""
    spaces = experiment.spaces
    dim = spaces.field.dim
    shear = P._component_covariance(experiment.shear_prior)
    block = experiment.conditioning.matrix(form="components")[dim:, dim:]
    density = block @ P._component_covariance(experiment.density_prior) @ block.T
    out = []
    for covariance in (shear, density):
        variance = np.einsum(
            "ij,jk,ik->i", spaces.evaluation, covariance, spaces.evaluation
        )
        out.append(np.sqrt(variance).reshape(spaces.mantle.shape))
    return out[0], out[1]


def find_map(experiment: Experiment, /) -> dict:
    """The MAP model by preconditioned Gauss-Newton from the reference."""
    scale, prior = experiment.scale, experiment.prior
    optimizer = NewtonCG(
        max_iterations=scale.map_iterations,
        max_cg_iterations=scale.map_cg_iterations,
        ftol=scale.map_ftol,
        preconditioner=prior.covariance,
    )
    estimator = MaximumAPosteriori(
        experiment.problem, prior, optimizer=optimizer, gauss_newton=True
    )
    started = time.perf_counter()
    result = estimator.solve(experiment.data, start=prior.expectation)
    seconds = time.perf_counter() - started
    model = experiment.conditioning(result.minimizer)
    return {"model": model, "result": result, "seconds": seconds}


def linearized(experiment: Experiment, /) -> dict:
    """The problem linearized about the reference: its posterior mean and
    the Backus-Gilbert estimator's averaging kernels."""
    scale, prior = experiment.scale, experiment.prior
    space = experiment.model_space
    zero = space.zero()
    forward = experiment.bayesian_forward
    derivative = forward.derivative(zero)
    shifted = experiment.data - forward(zero)
    problem = LinearForwardProblem(derivative, error=experiment.error)
    started = time.perf_counter()
    posterior = LinearGaussianInversion(problem, prior)(shifted)
    mean = experiment.conditioning(posterior.expectation)
    properties = experiment.bayesian_properties
    estimator = BackusGilbert(
        problem, properties, covariance=prior.covariance, alpha=scale.bg_alpha
    )
    estimate = np.asarray(estimator(shifted))
    seconds = time.perf_counter() - started
    weights = estimator.operator.matrix(form="components")
    # What each estimate averages of a model that keeps the mass and the
    # moment, through the frequencies' derivative at the nodes.
    kernels = weights @ nodal_jacobian(experiment, zero)
    return {
        "mean": mean,
        "estimate": estimate,
        "kernels": kernels,
        "seconds": seconds,
    }


def misfit(experiment: Experiment, model, /) -> float:
    """chi-squared per datum of a model's frequencies."""
    residual = experiment.forward(model) - experiment.data
    sigma = experiment.scale.noise_fraction * experiment.reference_frequencies
    return float(np.mean((residual / sigma) ** 2))


def models_figure(experiment: Experiment, found: dict, outdir: pathlib.Path) -> None:
    spaces = experiment.spaces
    shear_std, density_std = pointwise_std(experiment)
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    pieces = {
        "truth": (experiment.truth, dict(color="k", lw=1.2)),
        "MAP": (found["map"]["model"], dict(color="C0", lw=1.2)),
        "linearized MAP": (found["linear"]["mean"], dict(color="C1", lw=1.0, ls="--")),
    }
    for k, (ax, std) in enumerate(zip(axes, (shear_std, density_std))):
        plot_band(
            ax,
            experiment,
            np.zeros_like(std),
            2.0 * std,
            color="0.9",
            label="prior, two std",
        )
        for name, (model, style) in pieces.items():
            plot_field(ax, experiment, spaces.split(model)[k], label=name, **style)
        range_bars(
            ax,
            experiment,
            np.asarray(experiment.properties(found["map"]["model"]))[4 * k : 4 * k + 4],
            color="C0",
            lw=3,
            alpha=0.5,
            label="MAP's averages",
        )
        profile_axes(ax, experiment, label=k == 0)
        ax.axvline(0.0, color="k", lw=0.5)
        ax.set_xlabel(
            ("shear modulus", "density")[k] + ", relative to the reference (%)"
        )
    axes[0].legend(fontsize=8, loc="lower left")
    save(
        fig,
        outdir / "b_models.png",
        title="Point answers: the MAP model and the linearized problem's",
    )


def averages_figure(experiment: Experiment, found: dict, outdir: pathlib.Path) -> None:
    names = experiment.property_names
    prior_std = np.sqrt(
        np.diag(
            experiment.bayesian_properties.matrix(form="components")
            @ np.linalg.inv(experiment.model_space.gram_matrix())
            @ experiment.prior.covariance.matrix(form="galerkin")
            @ np.linalg.inv(experiment.model_space.gram_matrix())
            @ (experiment.bayesian_properties).matrix(form="components").T
        )
    )
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(
        y,
        400.0 * prior_std,
        left=-200.0 * prior_std,
        color="0.9",
        label="prior, two std",
    )
    series = {
        "truth": (experiment.true_properties, dict(marker="o", color="k", ls="")),
        "MAP": (
            np.asarray(experiment.properties(found["map"]["model"])),
            dict(marker="s", color="C0", ls="", mfc="none"),
        ),
        "linearized MAP": (
            np.asarray(experiment.properties(found["linear"]["mean"])),
            dict(marker="^", color="C1", ls="", mfc="none"),
        ),
        "Backus-Gilbert": (
            found["linear"]["estimate"],
            dict(marker="x", color="C2", ls=""),
        ),
    }
    for name, (values, style) in series.items():
        ax.plot(100.0 * values, y, label=name, **style)
    ax.set_yticks(y, names)
    ax.axvline(0.0, color="k", lw=0.5)
    ax.set_xlabel("depth average, relative to the reference (%)")
    ax.legend(fontsize=8)
    save(fig, outdir / "b_averages.png", title="Point answers: the eight averages")
    return prior_std


def closest_kernels(experiment: Experiment, kernels: np.ndarray, /) -> np.ndarray:
    """Each averaging kernel in the form closest to its target among those
    equivalent on the models that keep the mantle's mass and moment.

    On those models a kernel's density part may have any combination of the
    two constraint kernels, ``rho0`` and ``rho0 r^2``, added without changing
    what it averages; the combination taken is the one that brings it
    nearest, in the volume's ``L^2``, to its target's density part, the box
    for a density average and zero for a shear one."""
    mantle = experiment.spaces.mantle
    volume = (4.0 * np.pi * mantle.r**2 * mantle.weights).reshape(-1)
    constraint = np.vstack(
        [
            (mantle.rho0 * mantle.r**2 * mantle.weights * 4.0 * np.pi).reshape(-1),
            (mantle.rho0 * mantle.r**4 * mantle.weights * 4.0 * np.pi).reshape(-1),
        ]
    )
    nodes = volume.size
    targets = nodal_targets(experiment)
    out = kernels.copy()
    root = np.sqrt(volume)
    for i in range(len(kernels)):
        density = kernels[i, nodes:]
        wanted = targets[i, nodes:]
        # Densities per unit volume, measured in the volume's L^2.
        matrix = (constraint / volume).T * root[:, None]
        residual = (wanted - density / volume) * root
        coefficients = np.linalg.lstsq(matrix, residual, rcond=None)[0]
        out[i, nodes:] = density + coefficients @ constraint
    return out


def nodal_targets(experiment: Experiment, /) -> np.ndarray:
    """Each average's target per unit volume at the nodes: one over the
    range's volume inside it, zero outside; shear's nodes then density's."""
    mantle = experiment.spaces.mantle
    radii = experiment.scale.property_radii
    centers = 0.5 * (mantle.r[:, 0] + mantle.r[:, -1]) / 1e3
    nodes = mantle.r.size
    count = len(experiment.property_names)
    regions = count // 2
    out = np.zeros((count, 2 * nodes))
    for i in range(count):
        field, k = divmod(i, regions)
        bottom, top = radii[k], radii[k + 1]
        inside = ((centers > bottom) & (centers < top))[:, None]
        box = np.broadcast_to(inside, mantle.shape).astype(float).reshape(-1)
        volume = 4.0 * np.pi / 3.0 * ((top * 1e3) ** 3 - (bottom * 1e3) ** 3)
        out[i, field * nodes : (field + 1) * nodes] = box / volume
    return out


def kernels_figure(experiment: Experiment, found: dict, outdir: pathlib.Path) -> None:
    """The averaging kernels per unit volume, each property's shear and
    density parts, against the box it is meant to be; each density part in
    the form closest to its target among those equivalent on models that
    keep the mass and moment."""
    kernels = closest_kernels(experiment, found["linear"]["kernels"])
    names = experiment.property_names
    nodes = experiment.spaces.mantle.r.size
    rows = P.property_rows(experiment.spaces, experiment.scale)
    radii = experiment.scale.property_radii
    ranges = list(zip(radii[:-1], radii[1:]))
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), sharey=True)
    mantle = experiment.spaces.mantle
    for i, name in enumerate(names):
        ax = axes[i // 4, i % 4]
        field = i // 4
        bottom, top = ranges[i % 4]
        target_volume = 4.0 * np.pi / 3.0 * ((top * 1e3) ** 3 - (bottom * 1e3) ** 3)
        for k, (label, color) in enumerate(
            (("shear part", "C0"), ("density part", "C1"))
        ):
            density = nodal_density(experiment, kernels[i, k * nodes : (k + 1) * nodes])
            scaled = density * target_volume
            for e in range(scaled.shape[0]):
                ax.plot(
                    scaled[e],
                    mantle.r[e] / 1e3,
                    color=color,
                    label=label if e == 0 else None,
                )
        ax.plot(
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [bottom, top, top, bottom, bottom],
            color="k" if field == 0 else "0.4",
            lw=0.8,
            ls=":",
            label="target, its own field",
        )
        profile_axes(ax, experiment, label=i % 4 == 0)
        ax.axvline(0.0, color="k", lw=0.4)
        ax.set_title(name, fontsize=9)
    del rows
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("kernel, times the range's volume")
    save(
        fig,
        outdir / "b_kernels.png",
        title="Backus-Gilbert averaging kernels on the linearized problem",
    )


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    started = time.perf_counter()
    print(f"\n=== B. Point ({scale.name} scale) ===")
    experiment = setup(scale)
    found = {"map": find_map(experiment), "linear": linearized(experiment)}
    search = found["map"]["result"]
    print(
        f"the MAP: {search.iterations} Gauss-Newton iterations, "
        f"{search.evaluations} evaluations, {search.message}; "
        f"{found['map']['seconds']:.1f} s"
    )
    results = {
        "chi2 map": misfit(experiment, found["map"]["model"]),
        "chi2 truth": misfit(experiment, experiment.truth),
        "chi2 reference": misfit(experiment, experiment.model_space.zero()),
        "chi2 linear": misfit(experiment, found["linear"]["mean"]),
    }
    print(
        "chi-squared per datum: reference "
        f"{results['chi2 reference']:.1f}, MAP {results['chi2 map']:.3f}, "
        f"linearized MAP {results['chi2 linear']:.3f}, truth "
        f"{results['chi2 truth']:.3f}"
    )
    _, density = experiment.spaces.split(found["map"]["model"])
    kept = experiment.constraint @ density
    results["kept"] = float(np.max(np.abs(kept)))
    print(f"the MAP's change of mass {kept[0]:.1e} and of moment {kept[1]:.1e}")

    models_figure(experiment, found, outdir)
    prior_std = averages_figure(experiment, found, outdir)
    kernels_figure(experiment, found, outdir)

    map_values = np.asarray(experiment.properties(found["map"]["model"]))
    linear_values = np.asarray(experiment.properties(found["linear"]["mean"]))
    bg_values = found["linear"]["estimate"]
    print(
        "the eight averages (%), truth, MAP, linearized MAP, Backus-Gilbert, "
        "and the prior's std:"
    )
    for k, name in enumerate(experiment.property_names):
        print(
            f"  {name:<28s} {100 * experiment.true_properties[k]:+7.3f} "
            f"{100 * map_values[k]:+7.3f} {100 * linear_values[k]:+7.3f} "
            f"{100 * bg_values[k]:+7.3f}   {100 * prior_std[k]:.3f}"
        )
    results["map error"] = (map_values - experiment.true_properties) / prior_std
    results["linear shift"] = (linear_values - map_values) / prior_std
    results["bg against linear"] = float(np.max(np.abs(bg_values - linear_values)))
    print(
        "the MAP's errors in prior stds: "
        + ", ".join(f"{v:+.2f}" for v in results["map error"])
    )
    print(
        "the linearized MAP from the MAP, in prior stds: "
        + ", ".join(f"{v:+.2f}" for v in results["linear shift"])
    )
    print(
        "Backus-Gilbert against the linearized MAP's averages, at alpha "
        f"{scale.bg_alpha:g}: {results['bg against linear']:.1e}"
    )
    print(f"part B took {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
