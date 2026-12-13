"""Part C, measure: the Laplace Gaussian at the MAP model and Hamiltonian
Monte Carlo about it.

- **The Laplace approximation** at the MAP model: the Gaussian whose
  precision is the Gauss-Newton curvature there, the prior's precision plus
  the data's, which the data inform in at most as many directions as there
  are modes.
- **Sampling** by Hamiltonian Monte Carlo with that Gaussian as its
  reference, chains in processes of their own, so that a trajectory's
  rotation does most of the work and the Metropolis test keeps the answer
  the exact posterior. The chains start from draws of the Laplace Gaussian.

The forward operator is composed with the projection that keeps the
mantle's mass and moment of inertia, with respect to the density prior's
covariance, so that the posterior is that of the prior conditioned on them;
every model reported is the projection's image.

Shown: the two fields, the prior's and the posterior's two standard
deviations about their means, the truth; the eight averages' marginals,
prior, Laplace and sampled; per depth range, the shear average against the
density average, where the trade-off between the two fields shows.
Printed: the curvature's spectrum, the chains' acceptance, effective sample
sizes and R-hat, the averages' means and standard deviations, the
correlation of each region's two averages, the cost.

Run as ``python bayesian.py [--quick] [options]``; ``--help`` lists them.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np

from pygeoinf import LaplaceApproximation, MonteCarloEstimator
from pygeoinf.numerics.optimization import NewtonCG
from pygeoinf.sampling import HMC, Chains
from src.common import parse, part_rng, plt, save
from src.experiment import Experiment, setup
from src.plots import plot_band, plot_field, profile_axes
from src.scale import FULL, QUICK, Scale


def _components_covariance(measure, /) -> np.ndarray:
    """The covariance matrix of a measure's components."""
    space = measure.domain
    inverse = np.linalg.inv(space.gram_matrix())
    return inverse @ measure.covariance.matrix(form="galerkin") @ inverse


def laplace(experiment: Experiment, rng, /) -> dict:
    """The MAP model and the Laplace Gaussian at it."""
    scale, prior = experiment.scale, experiment.prior
    optimizer = NewtonCG(
        max_iterations=scale.map_iterations,
        max_cg_iterations=scale.map_cg_iterations,
        ftol=scale.map_ftol,
        preconditioner=prior.covariance,
    )
    estimator = LaplaceApproximation.from_problem(
        experiment.problem,
        prior,
        optimizer=optimizer,
        gauss_newton=True,
        rng=rng,
    )
    started = time.perf_counter()
    result = estimator.solve(experiment.data, start=prior.expectation)
    seconds = time.perf_counter() - started
    return {
        "estimator": estimator,
        "mode": result.model,
        "measure": result.measure,
        "search": result.optimization,
        "seconds": seconds,
    }


def sample(experiment: Experiment, found: dict, rng, /) -> dict:
    """Hamiltonian chains about the Laplace Gaussian, recording the eight
    averages."""
    scale = experiment.scale
    started = time.perf_counter()
    reference = found["estimator"].reference(experiment.data, at=found["mode"])
    reference_seconds = time.perf_counter() - started
    sampler = Chains(
        HMC(step=scale.hmc_step, length=scale.hmc_length),
        steps=scale.samples,
        burn_in=scale.burn_in,
        chains=scale.chains,
        rng=rng,
        n_jobs=scale.chains,
    )
    estimator = MonteCarloEstimator(
        experiment.problem,
        experiment.prior,
        sampler=sampler,
        reference=reference,
        record=experiment.bayesian_properties,
        record_names=experiment.property_names,
    )
    started = time.perf_counter()
    posterior = estimator(experiment.data, start=found["measure"])
    seconds = time.perf_counter() - started
    values = posterior.scalars()[1:]
    flat = values.reshape(values.shape[0], -1)
    diagnostics = posterior.diagnostics()
    return {
        "values": flat,
        "mean": flat.mean(axis=1),
        "sd": flat.std(axis=1, ddof=1),
        "effective": np.asarray(diagnostics.effective_sample_size[1:]),
        "rhat": np.asarray(diagnostics.rhat[1:]),
        "acceptance": float(posterior.acceptance_rate),
        "steps": [float(chain.step_size) for chain in posterior.chains],
        "seconds": seconds,
        "reference seconds": reference_seconds,
    }


def property_gaussians(experiment: Experiment, found: dict, /) -> dict:
    """The prior's and the Laplace Gaussian's laws of the eight averages."""
    reading = experiment.bayesian_properties
    out = {}
    for name, measure in (("prior", experiment.prior), ("laplace", found["measure"])):
        pushed = measure.push_forward(reading)
        out[name] = (
            np.asarray(pushed.expectation),
            pushed.covariance.matrix(form="galerkin"),
        )
    return out


def fields_figure(experiment: Experiment, found: dict, outdir: pathlib.Path) -> None:
    """Each field's prior and Laplace two standard deviations, the MAP
    model and the truth."""
    spaces = experiment.spaces
    dim = spaces.field.dim
    projection = experiment.conditioning.matrix(form="components")
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    for name, measure, color in (
        ("prior", experiment.prior, "0.88"),
        ("Laplace", found["measure"], "C0"),
    ):
        covariance = projection @ _components_covariance(measure) @ projection.T
        mean = projection @ spaces.model.to_components(measure.expectation)
        for k, ax in enumerate(axes):
            block = slice(k * dim, (k + 1) * dim)
            variance = np.einsum(
                "ij,jk,ik->i",
                spaces.evaluation,
                covariance[block, block],
                spaces.evaluation,
            )
            plot_band(
                ax,
                experiment,
                spaces.nodal(mean[block]),
                2.0 * np.sqrt(variance).reshape(spaces.mantle.shape),
                color=color,
                alpha=1.0 if name == "prior" else 0.35,
                label=f"{name}, mean and two std",
            )
    for k, ax in enumerate(axes):
        plot_field(
            ax, experiment, spaces.split(experiment.truth)[k], color="k", label="truth"
        )
        profile_axes(ax, experiment, label=k == 0)
        ax.axvline(0.0, color="k", lw=0.5)
        ax.set_xlabel(
            ("shear modulus", "density")[k] + ", relative to the reference (%)"
        )
    axes[0].legend(fontsize=8, loc="lower left")
    save(
        fig,
        outdir / "c_fields.png",
        title="Measure: the prior and the Laplace Gaussian",
    )


def marginals_figure(
    experiment: Experiment, laws: dict, sampled: dict, outdir: pathlib.Path
) -> None:
    names = experiment.property_names
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), layout="constrained")
    for i, name in enumerate(names):
        ax = axes[i // 4, i % 4]
        prior_sd = np.sqrt(laws["prior"][1][i, i])
        grid = 100.0 * np.linspace(-4.0 * prior_sd, 4.0 * prior_sd, 400)
        for key, label, color in (
            ("prior", "prior", "0.5"),
            ("laplace", "Laplace", "C0"),
        ):
            mean, covariance = laws[key]
            sd = 100.0 * np.sqrt(covariance[i, i])
            ax.plot(
                grid,
                np.exp(-0.5 * ((grid - 100.0 * mean[i]) / sd) ** 2)
                / (sd * np.sqrt(2.0 * np.pi)),
                color=color,
                label=label,
            )
        ax.hist(
            100.0 * sampled["values"][i],
            bins=40,
            density=True,
            color="C1",
            alpha=0.4,
            label="HMC",
        )
        ax.axvline(
            100.0 * experiment.true_properties[i], color="k", lw=1.2, label="truth"
        )
        ax.set_title(name, fontsize=9)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("average (%)")
    save(
        fig, outdir / "c_marginals.png", title="Measure: the eight averages' marginals"
    )


def pairs_figure(
    experiment: Experiment, laws: dict, sampled: dict, outdir: pathlib.Path
) -> list:
    """Per depth range, shear's average against density's: the prior's and
    the Laplace Gaussian's two-standard-deviation ellipses and the chains'
    samples."""
    names = experiment.property_names
    regions = len(names) // 2
    fig, axes = plt.subplots(
        1, regions, figsize=(4 * regions, 4.2), layout="constrained"
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 200)
    circle = np.vstack([np.cos(angles), np.sin(angles)])
    correlations = []
    for k, ax in enumerate(np.atleast_1d(axes)):
        pair = [k, k + regions]
        samples = 100.0 * sampled["values"][pair]
        ax.plot(samples[0], samples[1], ".", ms=1.5, color="C1", alpha=0.3, label="HMC")
        for key, label, color in (
            ("prior", "prior", "0.5"),
            ("laplace", "Laplace", "C0"),
        ):
            mean, covariance = laws[key]
            block = 1e4 * covariance[np.ix_(pair, pair)]
            root = np.linalg.cholesky(block)
            ellipse = 100.0 * mean[pair][:, None] + 2.0 * root @ circle
            ax.plot(ellipse[0], ellipse[1], color=color, label=f"{label}, two std")
        ax.plot(
            100.0 * experiment.true_properties[pair[0]],
            100.0 * experiment.true_properties[pair[1]],
            "k*",
            ms=10,
            label="truth",
        )
        region = names[k].split(" ", 1)[1]
        ax.set_title(region, fontsize=10)
        ax.set_xlabel("shear modulus average (%)")
        ax.set_ylabel("density average (%)")
        correlations.append(
            float(
                np.corrcoef(sampled["values"][pair[0]], sampled["values"][pair[1]])[
                    0, 1
                ]
            )
        )
    np.atleast_1d(axes)[0].legend(fontsize=7)
    save(
        fig,
        outdir / "c_pairs.png",
        title="Measure: shear against density, region by region",
    )
    return correlations


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    started = time.perf_counter()
    print(f"\n=== C. Measure ({scale.name} scale) ===")
    experiment = setup(scale)
    rng = part_rng(scale.seed, "c")
    found = laplace(experiment, rng)
    measure = found["measure"]
    print(
        f"the MAP: {found['search'].iterations} Gauss-Newton iterations, "
        f"{found['search'].message}; the Laplace Gaussian {found['seconds']:.1f} s "
        "with the search"
    )
    eigenvalues = getattr(measure, "eigenvalues", None)
    if eigenvalues is not None:
        eigenvalues = np.sort(np.asarray(eigenvalues))[::-1]
        print(
            f"the data's curvature through the prior: {eigenvalues.size} "
            f"directions, from {eigenvalues[0]:.3g} to {eigenvalues[-1]:.3g}; "
            f"{int(np.sum(eigenvalues > 1.0))} above one"
        )
    sampled = sample(experiment, found, rng)
    print(
        f"{scale.chains} chains of {scale.samples} steps after {scale.burn_in}, "
        f"{scale.hmc_length} leapfrog steps each, the step adapted to "
        f"{np.mean(sampled['steps']):.3g}: acceptance {sampled['acceptance']:.2f}; "
        f"{sampled['seconds']:.1f} s, the reference "
        f"{sampled['reference seconds']:.1f} s"
    )
    print(
        "effective sample sizes of the averages from "
        f"{sampled['effective'].min():.0f} to {sampled['effective'].max():.0f}; "
        f"R-hat at most {sampled['rhat'].max():.3f}"
    )
    laws = property_gaussians(experiment, found)
    fields_figure(experiment, found, outdir)
    marginals_figure(experiment, laws, sampled, outdir)
    correlations = pairs_figure(experiment, laws, sampled, outdir)

    prior_sd = np.sqrt(np.diag(laws["prior"][1]))
    laplace_mean, laplace_cov = laws["laplace"]
    laplace_sd = np.sqrt(np.diag(laplace_cov))
    print(
        "the eight averages (%): truth, Laplace mean and std, sampled mean and "
        "std, prior std"
    )
    for k, name in enumerate(experiment.property_names):
        print(
            f"  {name:<28s} {100 * experiment.true_properties[k]:+7.3f}  "
            f"{100 * laplace_mean[k]:+7.3f} {100 * laplace_sd[k]:6.3f}  "
            f"{100 * sampled['mean'][k]:+7.3f} {100 * sampled['sd'][k]:6.3f}  "
            f"{100 * prior_sd[k]:6.3f}"
        )
    regions = len(experiment.property_names) // 2
    laplace_corr = [
        laplace_cov[k, k + regions] / (laplace_sd[k] * laplace_sd[k + regions])
        for k in range(regions)
    ]
    print(
        "correlation of each region's shear and density averages, Laplace and "
        "sampled: "
        + ", ".join(
            f"{experiment.property_names[k].split(' ', 1)[1]} {a:+.2f}/{b:+.2f}"
            for k, (a, b) in enumerate(zip(laplace_corr, correlations))
        )
    )
    z = (sampled["mean"] - experiment.true_properties) / sampled["sd"]
    print(
        "the truth from the sampled mean, in sampled stds: "
        + ", ".join(f"{v:+.2f}" for v in z)
    )
    print(f"part C took {time.perf_counter() - started:.1f} s")
    return {
        "laplace sd": laplace_sd,
        "sampled sd": sampled["sd"],
        "sampled mean": sampled["mean"],
        "laplace mean": laplace_mean,
        "prior sd": prior_sd,
        "rhat": float(sampled["rhat"].max()),
        "effective": float(sampled["effective"].min()),
        "acceptance": sampled["acceptance"],
        "correlations": correlations,
        "laplace correlations": laplace_corr,
        "z": z,
    }


def main() -> None:
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
