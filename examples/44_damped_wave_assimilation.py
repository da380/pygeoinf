"""
44. A wave observed as it evolves: the whole record as one inverse problem.

A damped wave on a circle is driven by noise and watched at a few points,
all on one side, at a sequence of times. What can be said of the whole field,
at every time, from that record?

``pygeoinf.assimilation`` poses the problem and leaves the answer to the
library's estimators. A system says how the state is carried
between two times; here it is ``DampedWave``, which on any symmetric space
gives the propagator, the law of what the forcing adds over an interval and
the stationary measure, all exactly. An ``AssimilationProblem`` joins the
system to observations, each an ordinary forward problem at a time. Its
*weak-constraint batch problem* takes as unknowns the initial state and the
noise of every interval, on a direct sum; the data are every observation at
once; and the prior is the product of the prior on the initial state and the
law of each interval's noise. That is a linear forward problem with a
Gaussian prior, so ``LinearGaussianInversion`` gives its posterior exactly:
the law of the whole trajectory given the whole record.

The state is the pair (displacement, velocity) in the wave equation's energy
space, the displacement one Sobolev order above the velocity. The forcing is
white in time and smooth in space: white in space too it would have the
identity covariance, which is not trace class, and the state would not stay
in the space. That is for whoever builds the model to see to; nothing checks
it.

At the instruments the displacement is known to within the data's error at
every time after the first. Away from them less is known, and still more than
the prior knew: the long waves span the circle and are seen from anywhere.
Taking the model as exact instead, the *strong constraint*, leaves the initial
state as the only unknown; it fits the same data and claims far more than it
knows.

Needs matplotlib.
"""

import matplotlib.pyplot as pyplot
import numpy as np

from pygeoinf import (
    BlockDiagonalLinearOperator,
    CholeskySolver,
    GaussianMeasure,
    LinearForwardProblem,
    LinearGaussianInversion,
    plotting,
)
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import DampedWave
from pygeoinf.symmetric_space import circle
from pygeoinf.testing import check_propagator, check_stationary_measure

rng = np.random.default_rng(44)

# ---------------------------------------------------------------------------
# The system. u_tt + damping u_t + (mass + speed^2 Laplacian) u = forcing,
# the Laplacian being the positive one, whose eigenvalues the space holds,
# with the displacement in H^1 and the velocity in L^2: the energy space,
# when the Sobolev length scale is speed / sqrt(mass).
# ---------------------------------------------------------------------------

POINTS = 48
DAMPING, SPEED, MASS = 0.3, 1.0, 1.0

displacement_space = circle.Sobolev(POINTS, 1.0, SPEED / np.sqrt(MASS))
velocity_space = displacement_space.with_order(0.0)


def shape(eigenvalues):
    """The forcing's spectrum, up to its size: smooth in space, with a
    correlation length of about 0.3."""
    return (1.0 + 0.3**2 * eigenvalues) ** -2.0


# In the energy space the stationary covariance of the displacement is the
# forcing's over 2 * damping * mass, mode for mode. The forcing is sized so
# that the displacement has unit standard deviation at a point.
size = 1.0 / displacement_space.pointwise_variance(
    lambda eigenvalues: shape(eigenvalues) / (2.0 * DAMPING * MASS)
)

wave = DampedWave(
    displacement_space,
    velocity_space=velocity_space,
    damping=DAMPING,
    wave_speed=SPEED,
    mass=MASS,
    noise=lambda eigenvalues: size * shape(eigenvalues),
)
state_space = wave.state_space
stationary = wave.stationary_measure
print(wave)
print("state space:", state_space)

# The two claims the rest leans on: the propagators compose, and the
# stationary measure is left unchanged by a forecast over any interval.
print(
    "   composition defect:",
    f"{check_propagator(wave, [0.0, 0.4, 1.0], rng=rng, measure=stationary).worst:.1e}",
)

# ---------------------------------------------------------------------------
# The observations: the displacement at five points on one side of the
# circle, at ten unevenly spaced times. Nothing is special about uneven
# times, since a propagator runs between any two.
# ---------------------------------------------------------------------------

stations = [0.6, 1.0, 1.4, 1.8, 2.2]
times = np.cumsum([0.4, 0.6] * 5)
SIGMA = 0.05

evaluate = displacement_space.point_evaluation_operator(stations)
observe = evaluate @ state_space.projection("displacement")
error = GaussianMeasure.from_standard_deviation(EuclideanSpace(len(stations)), SIGMA)
problem = wave.assimilation_problem(
    [(time, LinearForwardProblem(observe, error=error)) for time in times]
)
print(problem)
print(
    "   stationarity defect:",
    f"{check_stationary_measure(problem, stationary, 0.4, 0.0, rng=rng).worst:.1e}",
)

# The system has been running for a long time, so the prior on the initial
# state is the stationary measure. A truth and its data are one draw of the
# joint law: an initial state, the noise of each interval, the errors.
prior = stationary
truth = problem.simulate(prior, rng=rng)

# ---------------------------------------------------------------------------
# The weak-constraint batch problem, and its exact posterior.
# ---------------------------------------------------------------------------

batch = problem.batch_problem(constraint="weak")
batch_prior = problem.batch_prior(prior, constraint="weak")
print()
print(
    "weak constraint:", batch.model_space.dim, "unknowns,", batch.data_space.dim, "data"
)
print("   unknowns:", ", ".join(batch.model_space.labels[:3]), "...")

inversion = LinearGaussianInversion(batch, batch_prior, solver=CholeskySolver())
posterior = inversion(truth.data)
print(f"   log evidence of the record: {inversion.log_evidence(truth.data).value:.2f}")

# The displacement on the grid at the start and at every observation time,
# read from the batch unknown: the trajectory operator gives the states in
# one sweep, and on a circle a field is its own grid values.
trajectory = problem.trajectory_operator(constraint="weak", include_start=True)
grid = displacement_space.grid_axes[0]
on_grid = displacement_space.point_evaluation_operator(grid)
read_displacement = on_grid @ state_space.projection("displacement")
readings = (
    BlockDiagonalLinearOperator([read_displacement] * (len(times) + 1)) @ trajectory
)
all_times = np.concatenate([[0.0], times])
seen = posterior.push_forward(readings)
mean = np.array(seen.expectation)
spread = np.sqrt(np.diag(seen.covariance.matrix(form="components"))).reshape(mean.shape)
actual = np.array(
    [read_displacement(truth.initial_state)]
    + [read_displacement(state) for state in truth.states]
)

inside = np.mean(np.abs(mean - actual) < 2.0 * spread)
print(f"   prior standard deviation of the displacement: {1.0:.2f}")
print(
    f"   posterior standard deviation: {spread.min():.3f} at best, "
    f"{spread.max():.3f} at worst"
)
print(f"   truth within two standard deviations at {100 * inside:.0f}% of the grid")

# ---------------------------------------------------------------------------
# The strong constraint: the same data, the model taken as exact.
# ---------------------------------------------------------------------------

strong = problem.batch_problem(constraint="strong")
strong_posterior = LinearGaussianInversion(strong, prior, solver=CholeskySolver())(
    truth.data
)
strong_trajectory = problem.trajectory_operator(constraint="strong")
last = len(times) - 1
strong_last = strong_posterior.push_forward(
    read_displacement @ strong_trajectory.codomain.projection(last) @ strong_trajectory
)
strong_spread = np.sqrt(np.diag(strong_last.covariance.matrix(form="components")))
strong_error = np.abs(strong_last.expectation - actual[-1])
weak_error = np.abs(mean[-1] - actual[-1])
print()
print("at the last time, the error in units of the claimed standard deviation:")
print(f"   weak constraint:   {np.sqrt(np.mean((weak_error / spread[-1]) ** 2)):6.2f}")
print(
    f"   strong constraint: {np.sqrt(np.mean((strong_error / strong_spread) ** 2)):6.2f}"
    "   (the process noise ignored)"
)

# ---------------------------------------------------------------------------
# The figure: the truth, the posterior mean and the posterior standard
# deviation over space and time, and the last time as a section.
# ---------------------------------------------------------------------------

figure, axes = pyplot.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
limit = np.abs(actual).max()
panels = [
    (axes[0, 0], actual, "the truth", "RdBu_r", (-limit, limit)),
    (axes[0, 1], mean, "the posterior mean", "RdBu_r", (-limit, limit)),
    (
        axes[1, 0],
        spread,
        "the posterior standard deviation (prior: 1)",
        "magma",
        (0, 1),
    ),
]
for axis, values, title, colors, (low, high) in panels:
    image = axis.pcolormesh(
        grid, all_times, values, cmap=colors, vmin=low, vmax=high, shading="nearest"
    )
    figure.colorbar(image, ax=axis)
    for time in times:
        axis.plot(stations, np.full(len(stations), time), "k.", markersize=2.5)
    axis.set_xlabel("position on the circle")
    axis.set_ylabel("time")
    axis.set_title(title)

axis = axes[1, 1]
axis.fill_between(
    grid,
    mean[-1] - 2.0 * spread[-1],
    mean[-1] + 2.0 * spread[-1],
    color="C0",
    alpha=0.25,
    label="posterior, two standard deviations",
)
axis.plot(grid, mean[-1], color="C0", label="posterior mean")
axis.plot(grid, actual[-1], color="black", linewidth=1, label="the truth")
axis.plot(
    grid,
    strong_last.expectation,
    color="C3",
    linewidth=1,
    linestyle="--",
    label="strong constraint",
)
axis.errorbar(
    stations,
    truth.data[-1],
    yerr=2.0 * SIGMA,
    fmt="k.",
    markersize=5,
    label="the data",
)
axis.set_xlabel("position on the circle")
axis.set_ylabel("displacement")
axis.set_title(f"the last time, t = {times[-1]:g}")
axis.legend(fontsize=8, loc="best")
figure.suptitle(
    "A damped wave observed at five points (dots): the weak-constraint posterior"
)

print()
print("one figure drawn")

plotting.show()
