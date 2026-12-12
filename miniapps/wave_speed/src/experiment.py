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

from pygeoinf import DirectSum, EuclideanSpace, GaussianMeasure, LinearForwardProblem
from pygeoinf.assimilation import AssimilationProblem, SimulatedTrajectory
from pygeoinf.probability.base import product
from pygeoinf.symmetric_space import circle

from .model import WaveSpeedSystem, stable_step
from .scale import Scale

__all__ = [
    "LABELS",
    "Experiment",
    "spaces",
    "correlation_length",
    "matched_spectrum",
    "priors",
    "setup",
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
        receivers: the displacement at the receivers, from the state.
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


def setup(scale: Scale, /) -> Experiment:
    """The experiment at a scale."""
    state_space = spaces(scale)
    displacement_space = state_space.subspace(0)
    speed, displacement, velocity = priors(state_space, scale)
    prior = product([displacement, velocity, speed], labels=LABELS)
    step = stable_step(displacement_space, scale.max_speed, scale.cfl, scale.cadence)
    system = WaveSpeedSystem(state_space, step=step, max_speed=scale.max_speed)
    receivers = displacement_space.point_evaluation_operator(
        list(scale.receivers)
    ) @ state_space.projection("displacement")
    noise_std = scale.noise_fraction * float(
        np.sqrt(displacement_space.pointwise_variance_at(displacement, [0.0])[0])
    )
    error = GaussianMeasure.from_standard_deviation(
        EuclideanSpace(len(scale.receivers)), noise_std
    )
    reading = LinearForwardProblem(receivers, error=error)
    count = round(scale.window / scale.cadence)
    times = scale.cadence * np.arange(1, count + 1)
    problem = AssimilationProblem(system, [(t, reading) for t in times])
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
        times=times,
        problem=problem,
    )
