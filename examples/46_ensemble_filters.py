"""
46. Filters that carry an ensemble, and a filter that linearizes: what each
gets right, and what a small ensemble needs.

The Kalman filter of example 45 is exact for a linear system, and holds a
covariance, which on a large state is the expensive thing to hold. Two
filters give that up in different ways.

An ``EnsembleKalmanFilter`` carries a set of states. Each is evolved on its
own, with its own draw of the forcing, and an analysis moves them toward the
data with the Kalman operator of their own sample mean and covariance. It
asks nothing of the system but that, given a state, it give the next, and
its one knob is the number of members. An ``ExtendedKalmanFilter`` keeps the
Kalman filter's expectation and covariance and carries them through a system
that is not linear, the expectation through the system itself and the
covariance through its derivative.

Two experiments.

**A field carried around a circle** (``DampedAdvection``): linear, so the
Kalman filter is exact and is the reference. The ensemble filters converge
to it as the ensemble grows, with an error that falls like one over the root
of its size. A small ensemble does worse than that. Its covariance has a
rank below its size, and its entries between distant points are noise of
the same size as the entries that matter, so an observation moves the field
far from where it was made, and with ten members the filter loses the field
altogether. A ``Localization`` multiplies the ensemble's covariance by a
correlation function, here one of the circle's own, which leaves the
variances alone and cuts what the ensemble claims at a distance. It applies
to the stochastic form of the filter, in which each member is moved toward
its own perturbed data; the square-root form recombines the forecast
members among themselves, which no tapered covariance of full rank can be
reached by, and refuses a localization.

**The Lorenz-96 system**: forty variables, chaotic, with every other one
observed at each step. Here nothing is exact. The measure of a filter is
the error of its analysis against the truth, which should sit well below
the error of the observations, and whether the spread it reports is the
size of that error. The extended filter is good while the errors are small
enough for the linearization to hold, and as the observations get worse it
reports a spread below its error. The ensemble filters' forecasts are
inflated by a tenth, the usual remedy for the spread that a finite ensemble
loses at every analysis.

Every analysis here is that of a linear Gaussian inversion, of the forecast
and one observation's data, with nothing assembled unless a solver asks for
it; an ensemble filter forms the operator it solves with from the data its
members predict, and takes the adjoint of an observation only under a taper.
The observations are given to a problem as a list, and each may carry the
solver of its own analysis: on the circle none does, and each analysis is
solved by conjugate gradients, the default, or by the solver the filter was
given; the Lorenz-96 observations carry a Cholesky factorization, the
natural choice for twenty data.

A filter computes the evidence only when asked, with ``evidence=True``. An
ensemble filter's is an estimate from the Gaussian with each forecast
ensemble's moments; it is printed beside the exact one.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as pyplot
import numpy as np

from pygeoinf import (
    CholeskySolver,
    GaussianMeasure,
    LinearForwardProblem,
    LinearOperator,
    plotting,
)
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AssimilationProblem,
    DampedAdvection,
    DenseCovariance,
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    KalmanFilter,
    Localization,
    Lorenz96,
)
from pygeoinf.symmetric_space import circle

started = time.perf_counter()

# ---------------------------------------------------------------------------
# A field carried around a circle, forced and damped, watched at eight points.
# ---------------------------------------------------------------------------

POINTS = 65
VELOCITY, DAMPING = 1.0, 0.2
space = circle.Sobolev(POINTS, 1.0, 0.1)


def shape(eigenvalues):
    return (1.0 + 0.15**2 * eigenvalues) ** -2.0


# The forcing is scaled so that the stationary field has unit variance at
# every point.
size = 1.0 / space.pointwise_variance(
    lambda eigenvalues: shape(eigenvalues) / (2.0 * DAMPING)
)
advection = DampedAdvection(
    space,
    velocity=VELOCITY,
    damping=DAMPING,
    noise=lambda eigenvalues: size * shape(eigenvalues),
)
prior = advection.stationary_measure

stations = np.linspace(0.0, space.lengths[0], 8, endpoint=False) + 0.1
times = 0.5 * np.arange(1, 21)
SIGMA = 0.1
observe = space.point_evaluation_operator(stations)
error = GaussianMeasure.from_standard_deviation(EuclideanSpace(len(stations)), SIGMA)
problem = advection.assimilation_problem(
    [(moment, LinearForwardProblem(observe, error=error)) for moment in times]
)
truth = problem.simulate(prior, rng=np.random.default_rng(0))
print(problem)

grid = space.grid_axes[0]
on_grid = space.point_evaluation_operator(grid)
SPIN_UP = 5


def root_mean_square(values):
    return float(np.sqrt(np.mean(np.square(values))))


kalman = KalmanFilter(problem, prior, covariance=DenseCovariance(), evidence=True)(
    truth.data
)
exact_means = np.array([on_grid(law.expectation) for law in kalman.analyses[SPIN_UP:]])
exact_deviation = root_mean_square(
    [
        np.sqrt(np.diag(law.push_forward(on_grid).covariance.matrix(form="components")))
        for law in kalman.analyses[SPIN_UP:]
    ]
)
actual = np.array([on_grid(state) for state in truth.states[SPIN_UP:]])
exact_error = root_mean_square(exact_means - actual)
print(
    f"\nthe Kalman filter, exact: error against the truth {exact_error:.3f}, "
    f"standard deviation {exact_deviation:.3f}, log evidence "
    f"{kalman.log_evidence.value:.1f}"
)

# The taper: a correlation function of the circle, of unit value at no
# distance and a length a little above the field's own.
TAPER = 0.3
taper = Localization(space.heat_measure(TAPER, pointwise_std=1.0))
distances = np.array([0.0, 0.3, 0.6, 1.0])
print(
    "the field's correlation at distances 0, 0.3, 0.6, 1:  "
    + "  ".join(f"{c:.2f}" for c in space.covariance_function(prior, distances))
)
print(
    "the taper's:                                          "
    + "  ".join(
        f"{c:.2f}"
        for c in space.covariance_function(
            space.heat_measure(TAPER, pointwise_std=1.0), distances
        )
    )
)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
# A solver given to a filter is the one for every observation that carries
# none. The tapered filter is given a factorization: its covariance costs an
# application of the correlation for each member, and conjugate gradients
# apply it once for each iteration of each solve, where a factorization
# applies it once for each of the eight data.
kinds = {
    "stochastic": dict(form="stochastic", color=BLUE, marker="o", linestyle="-"),
    "square root": dict(form="square_root", color=ORANGE, marker="s", linestyle="--"),
    "stochastic, tapered": dict(
        form="stochastic",
        localization=taper,
        solver=CholeskySolver(),
        color=AQUA,
        marker="^",
        linestyle="-.",
    ),
}
SIZES = (10, 20, 40, 80)
SEEDS = (1, 2)

print(
    f"\n{space.dim} numbers in the field, {len(times)} observation times, "
    f"{len(stations)} data at each; mean over {len(SEEDS)} seeds"
)
print("                              error against the Kalman filter's expectation")
print("                       " + "".join(f"{count:>10d}" for count in SIZES))
gaps = {name: [] for name in kinds}
spreads = {name: [] for name in kinds}
evidence = {}
for name, kind in kinds.items():
    for count in SIZES:
        gap, spread = [], []
        for seed in SEEDS:
            result = EnsembleKalmanFilter(
                problem,
                prior,
                form=kind["form"],
                size=count,
                localization=kind.get("localization"),
                solver=kind.get("solver"),
                evidence=True,
                rng=np.random.default_rng(seed),
            )(truth.data)
            means = np.array(
                [on_grid(law.expectation) for law in result.analyses[SPIN_UP:]]
            )
            gap.append(root_mean_square(means - exact_means))
            spread.append(
                root_mean_square(
                    [
                        np.array([on_grid(anomaly) for anomaly in law.anomalies])
                        * np.sqrt(count / (count - 1.0))
                        for law in result.analyses[SPIN_UP:]
                    ]
                )
            )
        gaps[name].append(np.mean(gap))
        spreads[name].append(np.mean(spread))
        evidence[name, count] = result.log_evidence.value
    print(f"   {name:20s}" + "".join(f"{gap:10.3f}" for gap in gaps[name]))
print(
    "                              spread (the Kalman filter's: "
    f"{exact_deviation:.3f})"
)
for name in kinds:
    print(f"   {name:20s}" + "".join(f"{spread:10.3f}" for spread in spreads[name]))
print(
    f"the estimate of the log evidence at {SIZES[-1]} members: "
    + ", ".join(f"{name} {evidence[name, SIZES[-1]]:.1f}" for name in kinds)
    + f"; exact {kalman.log_evidence.value:.1f}"
)

# ---------------------------------------------------------------------------
# Lorenz-96: forty variables, every other one observed at each step.
# ---------------------------------------------------------------------------

VARIABLES, CYCLES, MEMBERS, INFLATION = 40, 150, 40, 1.1
MODEL_ERROR = 0.05
lorenz = Lorenz96(VARIABLES)
state_space = lorenz.state_space
data_space = EuclideanSpace(VARIABLES // 2)
every_other = LinearOperator.from_matrix(
    state_space, data_space, np.identity(VARIABLES)[::2], form="components"
)
# A state on the attractor: a spin-up from a perturbed fixed point.
spun_up = lorenz.propagator(10.0)(
    lorenz.forcing + 0.01 * np.random.default_rng(0).standard_normal(VARIABLES)
)
# A Euclidean space of forty numbers is not a space of functions, and a
# covariance that is a multiple of the identity is a legitimate one on it.
first_guess = GaussianMeasure.from_standard_deviation(
    state_space, 1.0, expectation=spun_up
)
model_error = GaussianMeasure.from_standard_deviation(state_space, MODEL_ERROR)
steps = lorenz.step * np.arange(1, CYCLES + 1)
BURN = CYCLES // 4

filters = {
    "extended": dict(color=VIOLET, marker="D", linestyle=":"),
    "stochastic": dict(color=BLUE, marker="o", linestyle="-"),
    "square root": dict(color=ORANGE, marker="s", linestyle="--"),
}
LEVELS = (0.25, 0.5, 1.0, 2.0)
scores = {name: [] for name in filters}

print(
    f"\nLorenz-96: {VARIABLES} variables, {VARIABLES // 2} observed at each of "
    f"{CYCLES} steps of {lorenz.step:g}, model error {MODEL_ERROR:g} a step;\n"
    f"{MEMBERS} members, forecasts inflated by {INFLATION:g}"
)
print("   observation error      " + "".join(f"{level:>14g}" for level in LEVELS))
for level in LEVELS:
    noisy = GaussianMeasure.from_standard_deviation(data_space, level)
    # Each observation with the solver of its analysis: twenty data, and a
    # factorization of the twenty-by-twenty system they give.
    reading = LinearForwardProblem(every_other, error=noisy)
    experiment = AssimilationProblem(
        lorenz,
        [(moment, reading, CholeskySolver()) for moment in steps],
        process_error=model_error,
    )
    record = experiment.simulate(first_guess, rng=np.random.default_rng(1))
    states = np.array(record.states[BURN:])
    for name in filters:
        if name == "extended":
            result = ExtendedKalmanFilter(
                experiment, first_guess, covariance=DenseCovariance()
            )(record.data)
            variances = [
                np.trace(law.covariance.matrix(form="components"))
                for law in result.analyses[BURN:]
            ]
        else:
            result = EnsembleKalmanFilter(
                experiment,
                first_guess,
                form=name.replace(" ", "_"),
                size=MEMBERS,
                inflation=INFLATION,
                rng=np.random.default_rng(2),
            )(record.data)
            variances = [law.total_variance for law in result.analyses[BURN:]]
        means = np.array([law.expectation for law in result.analyses[BURN:]])
        miss = np.mean(np.sqrt(np.mean((means - states) ** 2, axis=1)))
        claimed = np.mean(np.sqrt(np.array(variances) / VARIABLES))
        scores[name].append((miss, claimed))
for name in filters:
    print(
        f"   {name:12s} error, spread"
        + "".join(f"  {miss:5.2f}, {claimed:5.2f}" for miss, claimed in scores[name])
    )

# ---------------------------------------------------------------------------
# The figure.
# ---------------------------------------------------------------------------

figure, axes = pyplot.subplots(2, 2, figsize=(11, 8), constrained_layout=True)


def plain_ticks(axis, which, values):
    """Ticks at the given values of a logarithmic axis, written out, and no
    others."""
    setter = axis.set_xticks if which == "x" else axis.set_yticks
    setter(values, [f"{value:g}" for value in values])
    setter([], minor=True)


def draw(axis, x, y, style, label):
    axis.plot(
        x,
        y,
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=2,
        markersize=7,
        label=label,
    )


axis = axes[0, 0]
for name, kind in kinds.items():
    draw(axis, SIZES, gaps[name], kind, name)
guide = gaps["stochastic, tapered"][-1] * np.sqrt(SIZES[-1] / np.array(SIZES))
axis.plot(SIZES, guide, color="0.6", linewidth=1, label="one over the root of the size")
axis.axhline(exact_error, color="black", linewidth=1, linestyle=(0, (1, 2)))
axis.annotate(
    "the Kalman filter's own error",
    (SIZES[0], exact_error),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=8,
)
axis.set_xscale("log")
axis.set_yscale("log")
plain_ticks(axis, "x", SIZES)
plain_ticks(axis, "y", (0.1, 0.3, 1.0, 3.0))
axis.set_xlabel("members")
axis.set_ylabel("error against the Kalman filter's expectation")
axis.set_title("advection: the expectation")
axis.legend(fontsize=8)

axis = axes[0, 1]
for name, kind in kinds.items():
    draw(axis, SIZES, spreads[name], kind, name)
axis.axhline(exact_deviation, color="black", linewidth=1, linestyle=(0, (1, 2)))
axis.annotate(
    "the Kalman filter's standard deviation",
    (SIZES[0], exact_deviation),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=8,
)
axis.set_xscale("log")
plain_ticks(axis, "x", SIZES)
axis.set_ylim(0.0, 1.25 * exact_deviation)
axis.set_xlabel("members")
axis.set_ylabel("spread")
axis.set_title("advection: the spread a small ensemble claims")
axis.legend(fontsize=8, loc="lower right")

axis = axes[1, 0]
for name, style in filters.items():
    draw(axis, LEVELS, [miss for miss, _ in scores[name]], style, name)
axis.plot(LEVELS, LEVELS, color="0.6", linewidth=1, label="the observation error")
axis.set_xscale("log")
axis.set_yscale("log")
plain_ticks(axis, "x", LEVELS)
plain_ticks(axis, "y", (0.2, 0.5, 1.0, 2.0))
axis.set_xlabel("observation error")
axis.set_ylabel("time-averaged error of the analysis")
axis.set_title("Lorenz-96: error against the observation error")
axis.legend(fontsize=8)

axis = axes[1, 1]
for name, style in filters.items():
    misses, claims = zip(*scores[name])
    draw(axis, misses, claims, style, name)
limits = (0.1, 2.5)
axis.plot(limits, limits, color="0.6", linewidth=1, label="spread equal to error")
axis.set_xscale("log")
axis.set_yscale("log")
plain_ticks(axis, "x", (0.1, 0.2, 0.5, 1.0, 2.0))
plain_ticks(axis, "y", (0.1, 0.2, 0.5, 1.0, 2.0))
axis.set_xlim(limits)
axis.set_ylim(limits)
axis.set_xlabel("time-averaged error of the analysis")
axis.set_ylabel("time-averaged spread")
axis.set_title("Lorenz-96: below the line a filter claims too little")
axis.legend(fontsize=8)
figure.suptitle(
    "Ensemble Kalman filters against the exact filter on advection, and with the "
    "extended filter on Lorenz-96"
)

print(f"\none figure drawn, in {time.perf_counter() - started:.0f} s")

plotting.show()
