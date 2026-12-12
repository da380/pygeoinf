"""Part C, the speed field as a nonlinear inverse problem.

The whole record at once: the strong-constraint batch problem of the same
assimilation problem, its unknown the augmented initial state
``(u_0, v_0, theta)`` and its forward map the trajectory read at the
receivers, run over the window in one sweep, with the derivative's adjoint
one backward sweep through the leapfrog steps. Three answers, each from the
one before:

- **the MAP**, by Gauss-Newton with conjugate gradients preconditioned by
  the prior's covariance, from the prior's mean. The data spread the
  curvature seen through the prior over six orders of magnitude; without
  the preconditioner the inner solves stall in that spread, and the search
  ends in a wrong basin;
- **the Laplace approximation** at it, the Gaussian whose precision is the
  Gauss-Newton curvature there, kept to its leading directions;
- **sampling** by Hamiltonian Monte Carlo with that Gaussian as its
  reference, so that a trajectory's rotation does most of the work and the
  Metropolis test keeps the answer the exact posterior, whatever the
  reference. The chains start from draws of the Laplace Gaussian.

Shown: the wave speed, the truth against the MAP and the Laplace
Gaussian's and the sampled two standard deviations; the initial
displacement's error, the MAP's and the sampled mean's against the truth,
with their two standard deviations; the sampled against the Laplace
standard deviation, the chains' effective sample sizes and their potential.
Printed: R-hat, and the cost of each answer.

``python batch.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import (
    EuclideanSpace,
    LaplaceApproximation,
    LinearOperator,
    MonteCarloEstimator,
)
from pygeoinf.numerics.optimization import NewtonCG
from pygeoinf.sampling import HMC, Chains
from src.common import parse, part_rng, save
from src.experiment import Experiment, batch_problem, setup
from src.scale import FULL, QUICK, Scale

TITLE = "Wave speed, part C"


def _record(experiment: Experiment, /) -> LinearOperator:
    """The log speed and the initial displacement at the grid's points, from
    the batch unknown: the state's vectors are their grid values."""
    space = experiment.state_space
    n = experiment.scale.points

    def value(x: tuple) -> np.ndarray:
        return np.concatenate([np.asarray(x[2]), np.asarray(x[0])])

    return LinearOperator.from_callables(space, EuclideanSpace(2 * n), value)


def _pointwise_sd(experiment: Experiment, measure: Any, /) -> np.ndarray:
    """The standard deviation of the log speed and of the initial
    displacement at each grid point under a Gaussian, from its covariance."""
    space = experiment.state_space
    grid = experiment.grid
    deviations = []
    for label in ("log_speed", "displacement"):
        summand = space.subspace(label)
        read = summand.point_evaluation_operator(list(grid)) @ space.projection(label)
        deviations.append(
            np.sqrt((read @ measure.covariance @ read.adjoint).diagonals()[0])
        )
    return np.concatenate(deviations)


def find_mode(experiment: Experiment, problem: Any, data: Any, rng: Any, /) -> dict:
    """The MAP and the low-rank Laplace Gaussian at it."""
    scale = experiment.scale
    prior = experiment.prior
    optimizer = NewtonCG(
        max_iterations=scale.map_iterations,
        max_cg_iterations=scale.map_cg_iterations,
        ftol=scale.map_ftol,
        preconditioner=prior.covariance,
    )
    laplace = LaplaceApproximation.from_problem(
        problem,
        prior,
        optimizer=optimizer,
        gauss_newton=True,
        rank=scale.laplace_rank,
        rng=rng,
        n_jobs=scale.n_jobs,
    )
    started = time.perf_counter()
    result = laplace.solve(data)
    seconds = time.perf_counter() - started
    search = result.optimization
    mode = result.model
    residual = problem.data_space.subtract(problem.forward_operator(mode), data)
    count = problem.data_space.dim
    chi2 = problem.data_space.squared_norm(residual) / experiment.noise_std**2 / count
    eigenvalues = result.measure.eigenvalues
    print(
        f"  the MAP: {search.iterations} Newton iterations, "
        f"{search.evaluations} evaluations, {search.message}; chi^2 per datum "
        f"{chi2:.3f}"
    )
    print(
        f"  the Laplace Gaussian: {eigenvalues.size} directions, curvature "
        f"through the prior from {eigenvalues[0]:.3g} to {eigenvalues[-1]:.3g}; "
        f"{seconds:.1f} s with the search"
    )
    return {
        "laplace": laplace,
        "mode": mode,
        "measure": result.measure,
        "chi2": chi2,
        "seconds": seconds,
        "eigenvalues": eigenvalues,
    }


def sample(
    experiment: Experiment, problem: Any, data: Any, found: dict, rng: Any, /
) -> dict:
    """Hamiltonian chains about the Laplace Gaussian."""
    scale = experiment.scale
    n = scale.points
    started = time.perf_counter()
    reference = found["laplace"].reference(data, at=found["mode"])
    print(
        f"  the Laplace Gaussian as a reference: {time.perf_counter() - started:.1f} s"
    )
    sampler = Chains(
        HMC(step=scale.hmc_step, length=scale.hmc_length),
        steps=scale.samples,
        burn_in=scale.burn_in,
        chains=scale.chains,
        thin=scale.thin,
        rng=rng,
        n_jobs=scale.chains,
    )
    names = [f"log speed {k}" for k in range(n)] + [f"u_0 {k}" for k in range(n)]
    estimator = MonteCarloEstimator(
        problem,
        experiment.prior,
        sampler=sampler,
        reference=reference,
        record=_record(experiment),
        record_names=names,
    )
    started = time.perf_counter()
    posterior = estimator(data, start=found["measure"])
    seconds = time.perf_counter() - started
    values = posterior.scalars()[1:]
    flat = values.reshape(values.shape[0], -1)
    diagnostics = posterior.diagnostics()
    steps = [chain.step_size for chain in posterior.chains]
    print(
        f"  {scale.chains} chains of {scale.samples} steps after {scale.burn_in}, "
        f"{scale.hmc_length} leapfrog steps each, the step adapted to "
        f"{np.mean(steps):.3g}: acceptance {posterior.acceptance_rate:.2f}, "
        f"{seconds:.1f} s"
    )
    effective = diagnostics.effective_sample_size[1:]
    rhat = diagnostics.rhat[1:]
    print(
        f"  effective sample sizes of the log speed from {effective[:n].min():.0f} "
        f"to {effective[:n].max():.0f}; R-hat at most {rhat.max():.3f}"
    )
    return {
        "mean": flat.mean(axis=1),
        "sd": flat.std(axis=1, ddof=1),
        "effective": effective,
        "rhat": rhat,
        "acceptance": posterior.acceptance_rate,
        "potential": posterior.scalars()[0],
        "seconds": seconds,
    }


def fields_figure(
    experiment: Experiment,
    truth: Any,
    found: dict,
    laplace_sd: np.ndarray,
    sampled: dict,
    outdir: pathlib.Path,
) -> None:
    """The wave speed, the truth against the MAP and the Laplace and sampled
    two standard deviations; and the initial displacement's error, whose
    bands the whole field would hide."""
    n, grid = experiment.scale.points, experiment.grid
    prior_sd = _pointwise_sd(experiment, experiment.prior)
    mode = np.concatenate([np.asarray(found["mode"][2]), np.asarray(found["mode"][0])])
    true = np.concatenate([truth.initial_state[2], truth.initial_state[0]])
    mean, sd = sampled["mean"], sampled["sd"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    speed = slice(0, n)
    top.fill_between(
        grid,
        -2 * prior_sd[speed],
        2 * prior_sd[speed],
        color="0.92",
        label="prior, 2 sd",
    )
    top.fill_between(
        grid,
        mode[speed] - 2 * laplace_sd[speed],
        mode[speed] + 2 * laplace_sd[speed],
        color="tab:blue",
        alpha=0.3,
        lw=0,
        label="Laplace, 2 sd",
    )
    top.plot(grid, mean[speed] - 2 * sd[speed], color="tab:orange", lw=0.8)
    top.plot(
        grid,
        mean[speed] + 2 * sd[speed],
        color="tab:orange",
        lw=0.8,
        label="sampled, 2 sd",
    )
    top.plot(grid, true[speed], "k", lw=1.5, label="truth")
    top.plot(grid, mode[speed], "tab:blue", lw=1.0, ls="--", label="MAP")
    top.plot(
        grid, mean[speed], color="tab:orange", lw=1.0, ls=":", label="sampled mean"
    )
    top.set(ylabel="log speed", title="the wave speed; receivers in red")
    top.legend(fontsize=8, ncol=3)

    wave = slice(n, 2 * n)
    for estimate, spread, color, label in (
        (mode[wave], laplace_sd[wave], "tab:blue", "MAP, Laplace 2 sd"),
        (mean[wave], sd[wave], "tab:orange", "sampled mean, 2 sd"),
    ):
        error = estimate - true[wave]
        bottom.plot(grid, error, color=color, lw=1.0, label=label)
        bottom.fill_between(
            grid, error - 2 * spread, error + 2 * spread, color=color, alpha=0.2, lw=0
        )
    bottom.axhline(0.0, color="k", lw=0.8)
    bottom.set(
        xlabel="x",
        ylabel="u_0 - truth",
        title=f"the initial displacement's error; its prior sd is {prior_sd[wave].mean():.2g}",
    )
    bottom.legend(fontsize=8)
    for place in experiment.scale.receivers:
        for ax in (top, bottom):
            ax.axvline(place, color="tab:red", lw=0.6, alpha=0.6)
    save(fig, outdir / "batch_fields.png", title=f"{TITLE}: the initial state")


def spread_figure(
    experiment: Experiment, laplace_sd: np.ndarray, sampled: dict, outdir: pathlib.Path
) -> None:
    """The sampled standard deviation against the Laplace one, and the
    chains' diagnostics."""
    n, grid = experiment.scale.points, experiment.grid
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    for part, label in ((slice(0, n), "log speed"), (slice(n, 2 * n), "u_0")):
        ax.plot(grid, sampled["sd"][part] / laplace_sd[part], label=label)
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set(xlabel="x", ylabel="sampled sd / Laplace sd", title="the Laplace spread")
    ax.legend()
    ax = axes[1]
    ax.plot(grid, sampled["effective"][:n], label="log speed")
    ax.plot(grid, sampled["effective"][n:], label="u_0")
    ax.set(xlabel="x", ylabel="effective sample size", title="the chains")
    ax.legend()
    ax = axes[2]
    for chain in sampled["potential"]:
        ax.plot(chain, lw=0.6)
    ax.set(xlabel="kept step", ylabel="potential", title="each chain's potential")
    save(fig, outdir / "batch_chains.png", title=f"{TITLE}: sampling")


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Part C at a scale."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "c")
    experiment = setup(scale)
    truth = experiment.simulate(rng)
    problem = batch_problem(experiment)
    data = truth.data
    n = scale.points
    print(
        f"{TITLE} at the {scale.name} scale: an unknown of {experiment.state_space.dim}, "
        f"{problem.data_space.dim} data"
    )
    print("the mode and the Laplace Gaussian:")
    found = find_mode(experiment, problem, data, rng)
    laplace_sd = _pointwise_sd(experiment, found["measure"])
    true = np.concatenate([truth.initial_state[2], truth.initial_state[0]])
    mode = np.concatenate([np.asarray(found["mode"][2]), np.asarray(found["mode"][0])])
    error = mode - true
    print(
        f"  the MAP's log speed off the truth by {np.sqrt(np.mean(error[:n] ** 2)):.4f} "
        f"rms; the Laplace sd {np.mean(laplace_sd[:n]):.4f} on average, the "
        f"prior's {scale.speed_std:g}"
    )
    print("sampling:")
    sampled = sample(experiment, problem, data, found, rng)
    ratio = sampled["sd"] / laplace_sd
    shift = (sampled["mean"] - mode) / laplace_sd
    print(
        f"  the sampled sd over the Laplace sd from {ratio[:n].min():.2f} to "
        f"{ratio[:n].max():.2f} for the log speed; the sampled mean off the MAP "
        f"by at most {np.abs(shift[:n]).max():.2f} Laplace sd"
    )
    fields_figure(experiment, truth, found, laplace_sd, sampled, outdir)
    spread_figure(experiment, laplace_sd, sampled, outdir)
    print(f"part C: {time.perf_counter() - started:.1f} s")
    return {
        "chi2": found["chi2"],
        "map_seconds": found["seconds"],
        "sampling_seconds": sampled["seconds"],
        "ratio": (float(ratio[:n].min()), float(ratio[:n].max())),
        "rhat": float(sampled["rhat"].max()),
        "acceptance": float(sampled["acceptance"]),
    }


def main() -> None:
    """Run part C from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
