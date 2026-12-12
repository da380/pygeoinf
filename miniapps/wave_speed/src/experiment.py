"""The experiment: the spaces, the priors, the receivers, the truth and the
assimilation problem, built from a scale.

A circle of circumference one with a mean wave speed of one, so that a
circuit takes a unit of time. The state is ``(u, v, theta)``: the
displacement in ``H^1``, the energy space, where point values are bounded;
the velocity in ``L^2``; the log wave speed in ``H^s`` with ``s > 1/2``, so
that the speed is continuous. Each Sobolev space has the scale's short
length, a floor on roughness.

The priors are measures on those spaces, in each space's own metric:

- the log speed's a Sobolev (Matérn) measure, mean zero, so ``c = 1``, with
  the scale's pointwise standard deviation and smoothness;
- the initial displacement's another, with unit pointwise standard deviation
  and a short correlation: wavelets;
- the initial velocity's the one that puts the kinetic energy equal to the
  potential, mode by mode, in expectation at ``c = 1``: its spectrum the
  displacement's times the Laplacian's eigenvalues. Its constant mode, a
  uniform drift the equation keeps, has the slowest wave's variance.

The first two are set by where their correlation falls to 1/e, measured from
the covariance, and not by the nominal length in the spectrum, whose
relation to the correlation depends on the smoothness and on the space's
metric.

The three are independent. Six receivers read the displacement at every
analysis, with errors a fraction of its prior standard deviation; the truth
is a draw of the joint prior, and its data a draw of the problem's.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from scipy.optimize import brentq

from pygeoinf import (
    CholeskySolver,
    DirectSum,
    EuclideanSpace,
    ForwardProblem,
    GaussianMeasure,
    LinearForwardProblem,
)
from pygeoinf.assimilation import AssimilationProblem, SimulatedTrajectory
from pygeoinf.probability.base import product
from pygeoinf.symmetric_space import circle

from .model import FixedSpeedSystem, RecordOperator, WaveSpeedSystem, stable_step
from .scale import Scale

__all__ = [
    "LABELS",
    "Experiment",
    "spaces",
    "correlation_length",
    "matched_spectrum",
    "priors",
    "observations",
    "setup",
    "OneSpeed",
    "one_speed",
    "batch_problem",
    "readings_matrix",
    "record_operator",
]

#: The state's summands, in order.
LABELS = ("displacement", "velocity", "log_speed")
#: The separations a correlation function is evaluated at, over half the circle.
_FINE = 2001


@dataclasses.dataclass(frozen=True)
class Experiment:
    """Everything a part needs, built once from a scale.

    Attributes:
        scale: the scale.
        state_space: the direct sum of the three spaces.
        system: the augmented wave equation.
        prior: the joint prior on the initial state.
        speed_prior: its log speed's marginal.
        displacement_prior: its initial displacement's.
        velocity_prior: its initial velocity's.
        receivers: the displacement at the receivers, from the state,
            assembled.
        noise_std: the data's error standard deviation.
        times: the analyses' times.
        problem: the assimilation problem.
    """

    scale: Scale
    state_space: DirectSum
    system: WaveSpeedSystem
    prior: GaussianMeasure
    speed_prior: GaussianMeasure
    displacement_prior: GaussianMeasure
    velocity_prior: GaussianMeasure
    receivers: Any
    noise_std: float
    times: np.ndarray
    problem: AssimilationProblem

    @property
    def grid(self) -> np.ndarray:
        """The grid's points around the circle."""
        return self.state_space.subspace(0).grid_axes[0]

    def simulate(self, rng: np.random.Generator, /) -> SimulatedTrajectory:
        """A draw of the truth from the joint prior, and its data."""
        return self.problem.simulate(self.prior, rng=rng)


def spaces(scale: Scale, /) -> DirectSum:
    """The state space: ``H^1`` for the displacement, ``L^2`` for the
    velocity, ``H^s`` for the log speed, on one circle of the scale's grid."""
    points, floor = scale.points, scale.space_length
    return DirectSum(
        [
            circle.Sobolev(points, 1.0, floor, length=1.0),
            circle.Lebesgue(points, length=1.0),
            circle.Sobolev(points, scale.speed_space_order, floor, length=1.0),
        ],
        labels=LABELS,
    )


def correlation_length(space: Any, spectrum: np.ndarray, /) -> float:
    """Where the correlation of an invariant measure with the spectrum
    *spectrum* (its covariance's eigenvalues in the space's metric) first
    falls to 1/e, found between the points of a fine grid of separations."""
    separations = np.linspace(0.0, 0.5 * space.lengths[0], _FINE)
    covariance = space.point_evaluation_operator(separations)(
        space.from_components(spectrum / space.metric_values * space.basis_at(0.0))
    )
    correlation = covariance / covariance[0]
    below = np.flatnonzero(correlation < np.exp(-1.0))
    if below.size == 0:
        return float("inf")
    k = below[0]
    x0, x1 = separations[k - 1], separations[k]
    y0, y1 = correlation[k - 1], correlation[k]
    return float(x0 + (np.exp(-1.0) - y0) * (x1 - x0) / (y1 - y0))


def matched_spectrum(
    space: Any, smoothness: float, correlation: float, /
) -> np.ndarray:
    """The Sobolev spectrum of order ``smoothness + 1/2`` in the space's
    metric whose correlation falls to 1/e at *correlation*, with unit
    pointwise variance: the nominal length is whatever gives that."""
    order = smoothness + 0.5

    def spectrum(length: float) -> np.ndarray:
        return space.sobolev_symbol(-order, length)

    def mismatch(log_length: float) -> float:
        return correlation_length(space, spectrum(np.exp(log_length))) - correlation

    half = 0.5 * space.lengths[0]
    if not 0.0 < correlation < half:
        raise ValueError(
            f"A correlation length of {correlation:g} is not between zero and "
            f"half the circle, {half:g}."
        )
    low, high = np.log(1e-4 * space.lengths[0]), np.log(space.lengths[0])
    shortest = correlation_length(space, spectrum(np.exp(low)))
    if correlation <= shortest:
        raise ValueError(
            f"A correlation length of {correlation:g} is shorter than any "
            f"this space's measures reach, {shortest:.3g}: the space's own "
            "length scale is a floor on roughness. Shorten the space's "
            "length or lengthen the correlation."
        )
    if correlation >= correlation_length(space, spectrum(np.exp(high))):
        raise ValueError(
            f"A correlation length of {correlation:g} is longer than the "
            "longest this order reaches on the circle."
        )
    log_length = brentq(mismatch, low, high, xtol=1e-10)
    shape = spectrum(np.exp(log_length))
    return shape / space.pointwise_variance(shape)


def priors(
    state_space: DirectSum, scale: Scale, /
) -> tuple[GaussianMeasure, GaussianMeasure, GaussianMeasure]:
    """The log speed's, the initial displacement's and the initial
    velocity's priors, each on its summand of the state space."""
    displacement_space, velocity_space, speed_space = state_space.subspaces
    speed = speed_space.invariant_measure(
        scale.speed_std**2
        * matched_spectrum(speed_space, scale.speed_smoothness, scale.speed_correlation)
    )
    spectrum = matched_spectrum(
        displacement_space, scale.wave_smoothness, scale.wave_correlation
    )
    displacement = displacement_space.invariant_measure(spectrum)
    # The displacement's field variance in each mode is its covariance's
    # eigenvalue over the metric's; the velocity's, at c = 1, is that times
    # the mode's squared frequency, the Laplacian's eigenvalue. Equipartition
    # says nothing of the constant mode, a uniform drift, which it would
    # leave without variance and the prior without a precision: it is given
    # the variance of the slowest wave's velocity.
    eigenvalues = displacement_space.laplacian_eigenvalues
    variances = eigenvalues * spectrum / displacement_space.metric_values
    resting = eigenvalues == 0.0
    slowest = eigenvalues == np.min(eigenvalues[~resting])
    variances[resting] = variances[slowest][0]
    velocity = velocity_space.invariant_measure(variances)
    return speed, displacement, velocity


def observations(
    state_space: DirectSum, scale: Scale, noise_std: float, /
) -> tuple[Any, list]:
    """The receivers' reading of the displacement summand of *state_space*,
    and the record: a reading at every analysis time, each with a Cholesky
    factorization of its six-by-six data-space system as its solver.

    The reading is assembled into a matrix, six rows: applied at every
    analysis to every column of a dense covariance, it is a matrix product
    and not six point evaluations through the Fourier series."""
    displacement_space = state_space.subspace(0)
    receivers = (
        displacement_space.point_evaluation_operator(list(scale.receivers))
        @ state_space.projection("displacement")
    ).assembled()
    error = GaussianMeasure.from_standard_deviation(
        EuclideanSpace(len(scale.receivers)), noise_std
    )
    reading = LinearForwardProblem(receivers, error=error)
    count = round(scale.window / scale.cadence)
    times = scale.cadence * np.arange(1, count + 1)
    return receivers, [(t, reading, CholeskySolver()) for t in times]


def setup(scale: Scale, /) -> Experiment:
    """The experiment at a scale."""
    state_space = spaces(scale)
    displacement_space = state_space.subspace(0)
    speed, displacement, velocity = priors(state_space, scale)
    prior = product([displacement, velocity, speed], labels=LABELS)
    step = stable_step(displacement_space, scale.max_speed, scale.cfl, scale.cadence)
    system = WaveSpeedSystem(state_space, step=step, max_speed=scale.max_speed)
    noise_std = scale.noise_fraction * float(
        np.sqrt(displacement_space.pointwise_variance_at(displacement, [0.0])[0])
    )
    receivers, record = observations(state_space, scale, noise_std)
    problem = AssimilationProblem(system, record)
    return Experiment(
        scale=scale,
        state_space=state_space,
        system=system,
        prior=prior,
        speed_prior=speed,
        displacement_prior=displacement,
        velocity_prior=velocity,
        receivers=receivers,
        noise_std=noise_std,
        times=np.array([entry[0] for entry in record]),
        problem=problem,
    )


@dataclasses.dataclass(frozen=True)
class OneSpeed:
    """The experiment with the wave speed constant around the circle.

    The augmented state is ``(u, v, s)``, ``s`` the log speed, one number,
    with a Gaussian prior of the field's pointwise standard deviation. Given
    ``s`` the problem is linear and Gaussian in ``(u, v)``:
    :meth:`fixed` is that problem, whose Kalman filter's evidence is
    ``p(data | s)`` exactly.

    Attributes:
        experiment: the field's experiment, whose priors on the initial
            displacement and velocity are kept.
        state_space: the direct sum of the displacement's, the velocity's
            and the log speed's spaces, the last one-dimensional.
        system: the augmented wave equation at one speed.
        speed_prior: the log speed's prior.
        prior: the joint prior on the initial state.
        problem: the assimilation problem.
        wave_space: the direct sum of the displacement's and the velocity's
            spaces, the state of :meth:`fixed`.
        wave_prior: the prior on the initial ``(u, v)``.
    """

    experiment: Experiment
    state_space: DirectSum
    system: WaveSpeedSystem
    speed_prior: GaussianMeasure
    prior: GaussianMeasure
    problem: AssimilationProblem
    wave_space: DirectSum
    wave_prior: GaussianMeasure

    def fixed(self, log_speed: float, /) -> AssimilationProblem:
        """The problem in ``(u, v)`` at a known log speed: the same steps
        and the same record."""
        experiment = self.experiment
        scale = experiment.scale
        system = FixedSpeedSystem(
            self.wave_space,
            log_speed=log_speed,
            step=experiment.system.step,
            max_speed=scale.max_speed,
        )
        _, record = observations(self.wave_space, scale, experiment.noise_std)
        return AssimilationProblem(system, record)

    def simulate(self, rng: np.random.Generator, /) -> SimulatedTrajectory:
        """A draw of the truth from the joint prior, and its data."""
        return self.problem.simulate(self.prior, rng=rng)


def one_speed(experiment: Experiment, /) -> OneSpeed:
    """The experiment with one wave speed around the circle."""
    scale = experiment.scale
    displacement_space, velocity_space, _ = experiment.state_space.subspaces
    state_space = DirectSum(
        [displacement_space, velocity_space, EuclideanSpace(1)], labels=LABELS
    )
    wave_space = DirectSum([displacement_space, velocity_space], labels=LABELS[:2])
    speed_prior = GaussianMeasure.from_standard_deviation(
        EuclideanSpace(1), scale.speed_std
    )
    waves = [experiment.displacement_prior, experiment.velocity_prior]
    system = WaveSpeedSystem(
        state_space, step=experiment.system.step, max_speed=scale.max_speed
    )
    _, record = observations(state_space, scale, experiment.noise_std)
    return OneSpeed(
        experiment=experiment,
        state_space=state_space,
        system=system,
        speed_prior=speed_prior,
        prior=product([*waves, speed_prior], labels=LABELS),
        problem=AssimilationProblem(system, record),
        wave_space=wave_space,
        wave_prior=product(waves, labels=LABELS[:2]),
    )


def batch_problem(experiment: Experiment, /) -> ForwardProblem:
    """The strong-constraint batch problem, its forward map the whole record
    in one run.

    The library's batch problem of the experiment's assimilation problem
    gives the data space and the error, the product of the analyses'; the
    forward map is the app's :class:`~src.model.RecordOperator`, the same
    map with its derivative's adjoint one backward run lifted to the
    state's metric once, where the library's lifts each interval's."""
    composed = experiment.problem.batch_problem(constraint="strong")
    forward = record_operator(experiment, composed.data_space, experiment.times.size)
    return ForwardProblem(forward, error=composed.error_measure)


def readings_matrix(experiment: Experiment, /) -> np.ndarray:
    """The receivers' reading as a matrix on the displacement's grid
    values: one row a receiver."""
    displacement_space = experiment.state_space.subspace(0)
    evaluate = displacement_space.point_evaluation_operator(
        list(experiment.scale.receivers)
    )
    return np.column_stack(
        [evaluate(column) for column in np.eye(displacement_space.dim)]
    )


def record_operator(
    experiment: Experiment, data_space: Any, count: int, /
) -> RecordOperator:
    """The readings of *count* analyses from the state at the start of the
    first: the record of a stretch of the window, one run from its start."""
    system = experiment.system
    return RecordOperator(
        experiment.state_space,
        data_space,
        system.leapfrog,
        round(experiment.scale.cadence / system.step),
        count,
        readings_matrix(experiment),
    )
