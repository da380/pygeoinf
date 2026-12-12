"""
45. The same record taken one observation at a time: the Kalman filter and
smoother, and three ways to hold a covariance.

The damped wave of example 44 again, driven by noise and watched at five
points on one side of a circle. There the whole record was one inverse
problem. Here it is taken in time order. A ``KalmanFilter`` alternates a
forecast, which carries the law of the state to the next observation time,
with an analysis, which conditions it on the data there; its answer at each
time knows the data so far and no later. A ``KalmanSmoother`` then runs back
through the record and returns the law of the whole trajectory given all of
it, which is the batch posterior of example 44, reached step by step and with
nothing inverted but a five-by-five matrix at each observation.

Each analysis is the library's ``LinearGaussianInversion``, with the forecast
as its prior and the observation as its forward problem. The observations
are given to the problem as a list, and each carries the solver of its own
analysis: here a Cholesky factorization, the natural choice for five data.
An observation given no solver is solved by conjugate gradients on a normal
operator that is applied and never assembled, which is the choice when the
data at one time are many.

A filter has to be told how to hold its covariance between steps, and has no
default for it:

* ``ExactCovariance`` keeps the history of the steps and applies it when
  asked. Nothing is paid at a forecast, and every later use pays for the
  whole history again: an analysis covariance applies the forecast behind
  it twice, so the cost doubles with each observation. It is for a record
  of a few observations, and is run here on the first few alone.
* ``DenseCovariance`` assembles a matrix at every step.
* ``LowRankCovariance`` keeps a fixed background, here the stationary
  covariance of the wave, and a departure from it of bounded rank.

The first two are exact. The third gives something up, and what matters is
which way: with a stationary background a truncation drops part of a
*reduction* of variance, so the uncertainty it reports is never smaller than
the true one. Truncating the covariance itself, with no background, drops the
noise of the short scales instead and reports far too little, most of all
where the data are weakest.

The log evidence is another matter. A filter computes it only when asked,
with ``evidence=True``, since each term needs a determinant the analysis
does not. Each term is the density of an observation's data under the
filter's own forecast of them, and a filter that holds a truncated
covariance forecasts with it. The number it reports is then the evidence of
a model with the covariances held: neither the evidence of the record nor a
bound on it, and equal to it only at a rank that drops nothing.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as pyplot
import numpy as np

from pygeoinf import (
    BlockDiagonalLinearOperator,
    CholeskySolver,
    GaussianMeasure,
    LinearForwardProblem,
    LinearGaussianInversion,
    LinearOperator,
    plotting,
)
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AssimilationProblem,
    DampedWave,
    DenseCovariance,
    ExactCovariance,
    KalmanFilter,
    KalmanSmoother,
    LinearAutonomousSystem,
    LowRankCovariance,
)
from pygeoinf.symmetric_space import circle

rng = np.random.default_rng(44)

# ---------------------------------------------------------------------------
# The wave and its record, as in example 44.
# ---------------------------------------------------------------------------

POINTS = 48
DAMPING, SPEED, MASS = 0.3, 1.0, 1.0

displacement_space = circle.Sobolev(POINTS, 1.0, SPEED / np.sqrt(MASS))
velocity_space = displacement_space.with_order(0.0)


def shape(eigenvalues):
    return (1.0 + 0.3**2 * eigenvalues) ** -2.0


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
prior = wave.stationary_measure

stations = [0.6, 1.0, 1.4, 1.8, 2.2]
times = np.cumsum([0.4, 0.6] * 5)
SIGMA = 0.05

evaluate = displacement_space.point_evaluation_operator(stations)
observe = evaluate @ state_space.projection("displacement")
error = GaussianMeasure.from_standard_deviation(EuclideanSpace(len(stations)), SIGMA)
# The observations, as a list: a time, a forward problem, and the solver of
# that observation's analysis.
forward_problem = LinearForwardProblem(observe, error=error)
observations = [(time, forward_problem, CholeskySolver()) for time in times]
problem = wave.assimilation_problem(observations)
truth = problem.simulate(prior, rng=rng)
data = truth.data
print(problem)


class Counted(LinearAutonomousSystem):
    """The wave, counting every application of a propagator or its adjoint:
    the unit a filter's cost is measured in."""

    def __init__(self):
        super().__init__(state_space)
        self.count = 0

    def _propagator(self, duration):
        inner = wave.propagator(duration)

        def forward(state):
            self.count += 1
            return inner(state)

        def backward(state):
            self.count += 1
            return inner.adjoint(state)

        return LinearOperator.from_callables(
            state_space, state_space, forward, adjoint=backward
        )


counted = Counted()
counted_problem = AssimilationProblem(
    counted, observations, process_error=wave.process_error
)

# The displacement on the grid, and its standard deviation under a law.
grid = displacement_space.grid_axes[0]
on_grid = displacement_space.point_evaluation_operator(grid)
read = on_grid @ state_space.projection("displacement")
all_times = np.concatenate([[0.0], times])


def deviation(measure):
    covariance = measure.push_forward(read).covariance
    return np.sqrt(np.diag(covariance.matrix(form="components")))


# ---------------------------------------------------------------------------
# The reference: the weak-constraint batch posterior of example 44.
# ---------------------------------------------------------------------------

inversion = LinearGaussianInversion(
    problem.batch_problem(constraint="weak"),
    problem.batch_prior(prior, constraint="weak"),
    solver=CholeskySolver(),
)
trajectory = problem.trajectory_operator(constraint="weak", include_start=True)
readings = BlockDiagonalLinearOperator([read] * len(all_times)) @ trajectory
seen = inversion(data).push_forward(readings)
batch_mean = np.array(seen.expectation)
batch_deviation = np.sqrt(np.diag(seen.covariance.matrix(form="components"))).reshape(
    batch_mean.shape
)
batch_evidence = inversion.log_evidence(data).value
print(f"\nthe batch posterior: log evidence {batch_evidence:.4f}")

# ---------------------------------------------------------------------------
# The filter and the smoother, the covariance held three ways.
# ---------------------------------------------------------------------------

RANK = 10
representations = {
    "dense": DenseCovariance(),
    f"low rank {RANK}": LowRankCovariance(
        prior, rank=RANK, stationary=True, rng=np.random.default_rng(2)
    ),
}

print(
    f"\n{state_space.dim} numbers in the state, {len(times)} observation times, "
    f"{len(stations)} data at each"
)
print("                  filter               filter and smoother")
print("                  propagations  time   propagations  time   log evidence")
smoothed = {}
for name, representation in representations.items():
    counted.count = 0
    started = time.perf_counter()
    filtered = KalmanFilter(
        counted_problem, prior, covariance=representation, evidence=True
    )(data)
    filter_cost, filter_time = counted.count, time.perf_counter() - started

    counted.count = 0
    started = time.perf_counter()
    smoothed[name] = KalmanSmoother(
        counted_problem,
        prior,
        covariance=representation,
        evidence=True,
        include_start=True,
    )(data)
    cost, elapsed = counted.count, time.perf_counter() - started
    # Under the low rank the last column is the evidence of the covariances
    # held, which is not the record's: see the table of ranks below.
    print(
        f"   {name:14s} {filter_cost:8d}  {filter_time:8.3f} s {cost:8d}  "
        f"{elapsed:8.3f} s   {filtered.log_evidence.value:.4f}"
    )

# The exact representation assembles nothing and keeps the history instead.
# Applying the covariance of an analysis applies the forecast before it
# twice, so each observation doubles the cost of every later use: the count
# below is of the propagations one application of each analysis covariance
# makes, over the first few observations.
SHORT = 5
counted.count = 0
exact_filter = KalmanFilter(counted_problem, prior, covariance=ExactCovariance())
history = exact_filter(data[:SHORT])
made = counted.count
probe = prior.sample(rng=rng)
applications = []
for law in history.analyses:
    counted.count = 0
    law.covariance(probe)
    applications.append(counted.count)
dense_short = KalmanFilter(problem, prior, covariance=DenseCovariance())(data[:SHORT])
print(
    f"\nthe exact representation on the first {SHORT} observations: "
    f"{made} propagations to filter them;"
)
print(
    "   one application of each analysis covariance: "
    + ", ".join(str(count) for count in applications)
    + " propagations"
)
print(
    "   its last analysis against the dense one's: standard deviation "
    f"{np.abs(deviation(history.analyses[-1]) - deviation(dense_short.analyses[-1])).max():.1e}"
)

exact = smoothed["dense"]
filtered = exact.filter_result
smooth_mean = np.array([read(marginal.expectation) for marginal in exact.marginals])
smooth_deviation = np.array([deviation(marginal) for marginal in exact.marginals])
filter_mean = np.array(
    [read(prior.expectation)] + [read(law.expectation) for law in filtered.analyses]
)
filter_deviation = np.array(
    [deviation(prior)] + [deviation(law) for law in filtered.analyses]
)

print("\nthe smoother against the batch posterior, over the grid and every time:")
print(
    f"   expectation {np.abs(smooth_mean - batch_mean).max():.1e}, "
    f"standard deviation {np.abs(smooth_deviation - batch_deviation).max():.1e}, "
    f"log evidence {abs(exact.log_evidence.value - batch_evidence):.1e}"
)
print("what the later data add to an earlier time (mean standard deviation):")
for index in (0, 4, 10):
    print(
        f"   t = {all_times[index]:3.1f}: filtered {filter_deviation[index].mean():.3f}, "
        f"smoothed {smooth_deviation[index].mean():.3f}"
    )

# ---------------------------------------------------------------------------
# The low-rank representation at a few ranks, and a plain truncation.
# ---------------------------------------------------------------------------

last_exact = filter_deviation[-1]
print("\nthe last analysis held to a rank (50 data in all):")
print("   rank   standard deviation against the exact one      log evidence")
ranks = (5, 10, 20, 50)
last_low = {}
for rank in ranks:
    low = LowRankCovariance(
        prior, rank=rank, stationary=True, rng=np.random.default_rng(2)
    )
    result = KalmanFilter(problem, prior, covariance=low, evidence=True)(data)
    last_low[rank] = deviation(result.analyses[-1])
    excess = last_low[rank] - last_exact
    print(
        f"   {rank:4d}   never below by more than {max(-excess.min(), 0.0):.0e}, "
        f"above by up to {excess.max():.3f}   {result.log_evidence.value:10.4f}"
    )
print(
    "   the log evidence is that of the covariances held: below the rank that\n"
    f"   drops nothing it is not the record's, {batch_evidence:.4f}, and not a "
    "bound on it"
)

# No background: the covariance itself held to a rank, which is what the
# same class does with a background of zero.
plain = LowRankCovariance(
    LinearOperator.zero(state_space), rank=RANK, rng=np.random.default_rng(1)
)
last_plain = deviation(
    KalmanFilter(problem, prior, covariance=plain)(data).analyses[-1]
)
print(
    f"   with no background, rank {RANK}: as little as "
    f"{(last_plain / last_exact).min():.2f} of the exact standard deviation"
)

# ---------------------------------------------------------------------------
# The figure.
# ---------------------------------------------------------------------------

figure, axes = pyplot.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
for axis, values, title in (
    (axes[0, 0], filter_deviation, "filtered: given the data so far"),
    (axes[0, 1], smooth_deviation, "smoothed: given all the data"),
):
    image = axis.pcolormesh(
        grid, all_times, values, cmap="magma", vmin=0, vmax=1, shading="nearest"
    )
    figure.colorbar(image, ax=axis, label="standard deviation (prior: 1)")
    for moment in times:
        axis.plot(stations, np.full(len(stations), moment), "k.", markersize=2.5)
    axis.set_xlabel("position on the circle")
    axis.set_ylabel("time")
    axis.set_title(title)

EARLY = 4
actual = read(truth.states[EARLY - 1])
axis = axes[1, 0]
for mean, spread, color, label in (
    (filter_mean[EARLY], filter_deviation[EARLY], "C1", "filtered"),
    (smooth_mean[EARLY], smooth_deviation[EARLY], "C0", "smoothed"),
):
    axis.fill_between(
        grid, mean - 2.0 * spread, mean + 2.0 * spread, color=color, alpha=0.25
    )
    axis.plot(grid, mean, color=color, label=f"{label}, two standard deviations")
axis.plot(
    grid[::2],
    batch_mean[EARLY][::2],
    "o",
    color="C0",
    markersize=3.5,
    markerfacecolor="white",
    label="the batch posterior's expectation",
)
axis.plot(grid, actual, color="black", linewidth=1, label="the truth")
axis.set_xlabel("position on the circle")
axis.set_ylabel("displacement")
axis.set_title(f"an early time, t = {all_times[EARLY]:g}")
axis.legend(fontsize=8, loc="best")

axis = axes[1, 1]
shades = pyplot.get_cmap("Blues")(np.linspace(0.4, 0.9, 3))
for rank, shade in zip(ranks[:3], shades):
    axis.plot(grid, last_low[rank], color=shade, label=f"background and rank {rank}")
axis.plot(grid, last_exact, color="black", linewidth=1.2, label="exact")
axis.plot(
    grid,
    last_plain,
    color="C3",
    linestyle="--",
    label=f"no background, rank {RANK}",
)
axis.plot(stations, np.zeros(len(stations)), "k^", markersize=5, clip_on=False)
axis.set_ylim(0.0, None)
axis.set_xlabel("position on the circle")
axis.set_ylabel("standard deviation")
axis.set_title(f"the last analysis, t = {times[-1]:g}, held to a rank")
axis.legend(fontsize=8, loc="best")
figure.suptitle(
    "A damped wave observed at five points (marks): the Kalman filter and smoother"
)

print()
print("one figure drawn")

plotting.show()
