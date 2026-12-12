"""What parts C, D and E share: one truth, and the batch answer to compare
the sequential ones with.

The truth is a draw of the joint prior from a generator of its own, so the
three parts see the same record whatever order they run in. The batch
answer is part C's: the MAP of the strong-constraint batch problem and the
low-rank Laplace Gaussian at it. Part C saves the MAP and the Laplace
standard deviations of the log speed and the initial displacement at the
grid points under ``results/``, keyed by the scale and the record; parts D
and E read them from there, and compute them where they are not.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import time
from typing import Any

import numpy as np

from pygeoinf import LaplaceApproximation
from pygeoinf.assimilation import SimulatedTrajectory
from pygeoinf.numerics.optimization import NewtonCG

from .common import part_rng
from .experiment import Experiment, batch_problem

#: The scale's fields part C's MAP and Laplace Gaussian do not depend on,
#: blanked in the cache's key.
_IRRELEVANT = dict(
    name="",
    n_jobs=0,
    timing_repeats=0,
    draws=0,
    grid_points=0,
    zoom_points=0,
    zoom_resolution=0.0,
    members=0,
    large_members=0,
    inflation=0.0,
    snapshot_times=(),
    chains=0,
    samples=0,
    burn_in=0,
    hmc_step=0.0,
    hmc_length=0,
    thin=0,
    speed_inflation=0.0,
    walk_std=0.0,
    cadences=(),
    mda_steps=0,
)

__all__ = [
    "truth_of",
    "pointwise_sd",
    "find_mode",
    "save_reference",
    "batch_reference",
]


def truth_of(experiment: Experiment, /) -> SimulatedTrajectory:
    """The truth and its record: a draw of the joint prior and of the data,
    from the generator the parts share."""
    return experiment.simulate(part_rng(experiment.scale.seed, "t"))


def pointwise_sd(
    experiment: Experiment,
    measure: Any,
    /,
    *,
    labels: tuple[str, ...] = ("log_speed", "displacement"),
) -> np.ndarray:
    """The standard deviation of summands of the state, the log speed and
    the initial displacement by default, at each grid point under a
    Gaussian, from its covariance; one summand after another."""
    space = experiment.state_space
    grid = experiment.grid
    deviations = []
    for label in labels:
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


def _path(experiment: Experiment, data: Any, outdir: pathlib.Path, /) -> pathlib.Path:
    """Where the reference of a scale and a record is kept: named by a
    digest of the scale's fields that part C's answer depends on, and of the
    data. The digest does not see the code: part C rewrites the file at
    every run, and ``run_all.py`` runs it first."""
    relevant = dataclasses.replace(experiment.scale, **_IRRELEVANT)
    digest = hashlib.sha1(repr(relevant).encode())
    for datum in data:
        digest.update(np.ascontiguousarray(datum, dtype=float).tobytes())
    return outdir / f"batch_reference_{digest.hexdigest()[:12]}.npz"


def save_reference(
    experiment: Experiment,
    data: Any,
    found: dict,
    laplace_sd: np.ndarray,
    outdir: pathlib.Path,
    /,
) -> None:
    """Keep the MAP's log speed and initial displacement, and their Laplace
    standard deviations, at the grid points."""
    mode = found["mode"]
    np.savez(
        _path(experiment, data, outdir),
        mode=np.concatenate([np.asarray(mode[2]), np.asarray(mode[0])]),
        sd=laplace_sd,
    )


def batch_reference(
    experiment: Experiment, truth: SimulatedTrajectory, outdir: pathlib.Path, /
) -> dict:
    """The MAP's log speed and its Laplace standard deviation at the grid
    points: part C's, read from ``results/`` where it saved them, computed
    otherwise.

    Returns:
        ``mode`` and ``sd``, each the log speed's at the grid's points.
    """
    path = _path(experiment, truth.data, outdir)
    n = experiment.scale.points
    if not path.exists():
        print("  computing the batch answer, the MAP and the Laplace Gaussian:")
        found = find_mode(
            experiment,
            batch_problem(experiment),
            truth.data,
            part_rng(experiment.scale.seed, "c"),
        )
        laplace_sd = pointwise_sd(experiment, found["measure"])
        save_reference(experiment, truth.data, found, laplace_sd, outdir)
    with np.load(path) as kept:
        return {"mode": kept["mode"][:n], "sd": kept["sd"][:n]}
