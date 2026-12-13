"""
47. Particle filters: a law with two modes held right, and the number of
data that undoes them.

The filters of examples 45 and 46 hold the law of the state as a Gaussian,
or move an ensemble as if it were one. A ``ParticleFilter`` assumes nothing
of the kind. It carries a set of states, evolves each on its own as an
ensemble Kalman filter does, and at an observation leaves them where they
are and gives each a weight: the likelihood of the data given that state.
The weighted states stand for the law of the state given the data, whatever
its shape.

Two experiments, one for what that buys and one for what it costs.

**A number seen through its square.** The state is one number, carried by a
damped map with noise, and the data are its square, with an error. The data
cannot tell the sign of the state, the prior leans toward the positive, and
the truth here is negative: the law of the state given the data has a mode
on each side of zero, the larger on the side the truth is not. With one
number the exact answer can be computed on a grid, and is. The particle
filter has both modes. What it gives varies from one seed to another, and
the spread over twenty seeds is printed: the mass it puts on the positive
side at the end is the grid's to within that spread, less than a tenth, and
its estimate of the log evidence is the grid's to within a few tenths. With a
hundred members in place of two thousand the shape is still there in most
runs, and about a third of them end with one mode only, the other lost
after a pair of accurate data: the shaded band is the tenth to the
ninetieth percentile of twenty runs. An ensemble Kalman filter moves its
members by a Kalman operator fitted to their covariance with the square,
and an extended Kalman filter linearizes the square about one point: each
ends with a single hump, the first spread over where the exact law has no
mass, the second narrow and on the side the truth is not.

**The Lorenz-96 system**, with one of its forty variables observed, then
more, over five records, each with its own truth, data and draws. A weight
is a product of one factor for each datum, so with many data the weights of
one analysis differ by many orders of magnitude and nearly all of the
weight falls on one member. The effective sample size, which counts the
members that share the weight, is measured here against the number of
variables observed, at four hundred members: for the bootstrap filter it
falls from over half of them to about two. Keeping the weights would take a
number of members that grows exponentially with the number of data. The
optimal proposal moves each member toward the data before weighing it, and
is available here because the model error is Gaussian and added to the
state and the observation is linear: it keeps about a tenth of the members
where the bootstrap filter keeps two. An ensemble Kalman filter is beside
them with forty members, a tenth as many, and with no inflation and no
localization. With one or two variables observed the three have errors of
one size, about five times the observation error: the data are too few to
hold the state, whatever the filter. From ten variables observed up, the
ensemble Kalman filter, with its tenth of the members, is as good as the
optimal proposal or better in every record, and the bootstrap filter has
the largest error of the three. The lines are means over the five records
and the bars the range among them, which is as wide as some of the
differences between the filters; only what holds across the records is
said here.

The first experiment is what particles are for: a law that is not Gaussian,
and a few data. The second is where they stop, and where an ensemble Kalman
filter, with its remedies, takes over.

The weights need only the misfit of each member, and no filter computes the
evidence unless it is asked to, with ``evidence=True``: the first experiment
asks, to set the estimates beside the grid's. The observations of the
second are given with the solver of their analyses, a Cholesky
factorization: the optimal proposal and the ensemble Kalman filter solve
with it, and the bootstrap filter solves nothing.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as pyplot
import numpy as np

from pygeoinf import (
    CholeskySolver,
    ForwardProblem,
    GaussianMeasure,
    LinearForwardProblem,
    LinearOperator,
    Operator,
    plotting,
)
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AssimilationProblem,
    DenseCovariance,
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    LinearAutonomousSystem,
    Lorenz96,
    ParticleFilter,
)

started = time.perf_counter()

# ---------------------------------------------------------------------------
# One number, seen through its square.
# ---------------------------------------------------------------------------

DECAY, NOISE, ERROR = 0.95, 0.3, 0.5
PRIOR_MEAN, PRIOR_DEVIATION = 0.5, 1.2
line = EuclideanSpace(1)


def scaling(factor):
    return LinearOperator.from_matrix(
        line, line, np.array([[factor]]), form="components"
    )


system = LinearAutonomousSystem(
    line, propagator=lambda duration: scaling(DECAY**duration)
)
square = Operator.from_callables(
    line, line, lambda x: x**2, derivative=lambda x: scaling(2.0 * float(x[0]))
)
# One number is not a function, and a variance is all the covariance it has.
error = GaussianMeasure.from_standard_deviation(line, ERROR)
prior = GaussianMeasure.from_standard_deviation(
    line, PRIOR_DEVIATION, expectation=np.array([PRIOR_MEAN])
)
times = np.arange(6.0)
problem = AssimilationProblem(
    system,
    [(moment, ForwardProblem(square, error=error)) for moment in times],
    process_error=GaussianMeasure.from_standard_deviation(line, NOISE),
)
# A record whose state starts on the negative side, where the prior has a
# third of its mass.
truth = problem.simulate(
    GaussianMeasure.from_standard_deviation(line, 0.05, expectation=np.array([-1.4])),
    rng=np.random.default_rng(3),
)
print(problem)
print("the state:  " + "  ".join(f"{float(state[0]):6.2f}" for state in truth.states))
print("the data:   " + "  ".join(f"{float(datum[0]):6.2f}" for datum in truth.data))


def normal(x, mean, deviation):
    return np.exp(-0.5 * ((x - mean) / deviation) ** 2) / (
        deviation * np.sqrt(2.0 * np.pi)
    )


# The exact filter, on a grid: the density carried through the transition
# density of the map and multiplied by the likelihood. One number has a
# transition density; a field does not, and nothing in the library asks for
# one.
grid = np.linspace(-6.0, 6.0, 2401)
cell = grid[1] - grid[0]
density = normal(grid, PRIOR_MEAN, PRIOR_DEVIATION)
transition = normal(grid[:, None], DECAY * grid[None, :], NOISE) * cell
exact_densities, exact_evidence = [], 0.0
for index, datum in enumerate(truth.data):
    if index > 0:
        density = transition @ density
    density = density * normal(float(datum[0]), grid**2, ERROR)
    mass = density.sum() * cell
    density = density / mass
    exact_evidence += np.log(mass)
    exact_densities.append(density)
exact_positive = [d[grid > 0.0].sum() * cell for d in exact_densities]

MEMBERS = 2000
particle = ParticleFilter(
    problem, prior, size=MEMBERS, evidence=True, rng=np.random.default_rng(1)
)(truth.data)
ensemble = EnsembleKalmanFilter(
    problem,
    prior,
    form="stochastic",
    size=MEMBERS,
    evidence=True,
    rng=np.random.default_rng(1),
)(truth.data)
extended = ExtendedKalmanFilter(
    problem, prior, covariance=DenseCovariance(), evidence=True
)(truth.data)


def values(law):
    return np.array(law.members)[:, 0]


particle_positive = [law.weights @ (values(law) > 0.0) for law in particle.analyses]
small_positive = [
    [
        law.weights @ (values(law) > 0.0)
        for law in ParticleFilter(
            problem, prior, size=100, rng=np.random.default_rng(seed)
        )(truth.data).analyses
    ]
    for seed in range(20)
]
# The same filter from other seeds: what one run gives is one draw.
REPEATS = 20
repeats = [
    ParticleFilter(
        problem,
        prior,
        size=MEMBERS,
        evidence=True,
        rng=np.random.default_rng(100 + seed),
    )(truth.data)
    for seed in range(REPEATS)
]
repeat_evidence = np.array([run.log_evidence.value for run in repeats])
repeat_positive = np.array(
    [run.analyses[-1].weights @ (values(run.analyses[-1]) > 0.0) for run in repeats]
)
one_mode = sum(run[-1] < 0.02 or run[-1] > 0.98 for run in small_positive)
last = particle.analyses[-1]
print(
    f"\n{MEMBERS} members; the mass of the law on the positive side, after each "
    "observation"
)
print("   exact, on a grid   " + "  ".join(f"{p:5.3f}" for p in exact_positive))
print("   particle filter    " + "  ".join(f"{p:5.3f}" for p in particle_positive))
print(
    "   its effective sample size   "
    + "  ".join(f"{size:5.0f}" for size in particle.effective_sample_sizes)
)
final = exact_densities[-1]
exact_mean = (grid * final).sum() * cell
exact_deviation = np.sqrt(((grid - exact_mean) ** 2 * final).sum() * cell)
near_zero = np.abs(grid) < 0.5
print(
    "\nafter the last observation:   expectation   deviation   mass within 0.5 of zero"
)
print(
    f"   exact                       {exact_mean:8.3f}   {exact_deviation:8.3f}"
    f"   {final[near_zero].sum() * cell:8.3f}"
)
print(
    f"   particle filter             {float(last.expectation[0]):8.3f}"
    f"   {np.sqrt(last.total_variance):8.3f}"
    f"   {last.weights @ (np.abs(values(last)) < 0.5):8.3f}"
)
kalman_laws = {
    "ensemble Kalman filter": (
        float(ensemble.analyses[-1].expectation[0]),
        float(np.sqrt(ensemble.analyses[-1].total_variance)),
    ),
    "extended Kalman filter": (
        float(extended.analyses[-1].expectation[0]),
        float(
            np.sqrt(extended.analyses[-1].covariance.matrix(form="components")[0, 0])
        ),
    ),
}
for name, (mean, deviation) in kalman_laws.items():
    inside = np.sum(normal(grid, mean, deviation)[near_zero]) * cell
    print(f"   {name:26s}  {mean:8.3f}   {deviation:8.3f}   {inside:8.3f}")
print(
    f"log evidence: exact {exact_evidence:.3f}; particle filter, an estimate, "
    f"{particle.log_evidence.value:.3f}; ensemble Kalman filter "
    f"{ensemble.log_evidence.value:.3f}; extended {extended.log_evidence.value:.3f}"
)
print(
    f"the particle filter from {REPEATS} other seeds, mean and deviation: log "
    f"evidence {repeat_evidence.mean():.3f}, {repeat_evidence.std(ddof=1):.3f}; "
    f"mass on the positive side at the end {repeat_positive.mean():.3f}, "
    f"{repeat_positive.std(ddof=1):.3f} (exact {exact_positive[-1]:.3f})"
)
print(
    f"with 100 members, {one_mode} of {len(small_positive)} runs end with one "
    "mode only"
)

# ---------------------------------------------------------------------------
# Lorenz-96: the same number of members, and more and more data.
# ---------------------------------------------------------------------------

VARIABLES, CYCLES, PARTICLES, ENSEMBLE = 40, 20, 400, 40
OBSERVATION_ERROR, MODEL_ERROR = 0.5, 0.2
OBSERVED = (1, 2, 5, 10, 20, 40)
RECORDS = 5
BURN = CYCLES // 4
lorenz = Lorenz96(VARIABLES)
state_space = lorenz.state_space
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

kinds = ("bootstrap", "optimal proposal", "ensemble Kalman")
# One row for each record, one column for each number of variables observed.
kept = {name: np.zeros((RECORDS, len(OBSERVED))) for name in kinds[:2]}
misses = {name: np.zeros((RECORDS, len(OBSERVED))) for name in kinds}

for column, count in enumerate(OBSERVED):
    data_space = EuclideanSpace(count)
    watched = LinearOperator.from_matrix(
        state_space,
        data_space,
        np.identity(VARIABLES)[:: VARIABLES // count][:count],
        form="components",
    )
    noisy = GaussianMeasure.from_standard_deviation(data_space, OBSERVATION_ERROR)
    # The observations as a list, each with the solver of its analysis: the
    # data at one time are at most forty, and a factorization suits them.
    reading = LinearForwardProblem(watched, error=noisy)
    experiment = AssimilationProblem(
        lorenz,
        [(moment, reading, CholeskySolver()) for moment in steps],
        process_error=model_error,
    )
    for row in range(RECORDS):
        record = experiment.simulate(first_guess, rng=np.random.default_rng(10 + row))
        states = np.array(record.states[BURN:])
        for name in kinds:
            if name == "ensemble Kalman":
                result = EnsembleKalmanFilter(
                    experiment,
                    first_guess,
                    form="stochastic",
                    size=ENSEMBLE,
                    rng=np.random.default_rng(20 + row),
                )(record.data)
            else:
                # Resampled after every analysis, so that each starts from
                # equal weights and its effective sample size is that
                # analysis's own.
                result = ParticleFilter(
                    experiment,
                    first_guess,
                    size=PARTICLES,
                    proposal="bootstrap" if name == "bootstrap" else "optimal",
                    ess_fraction=1.0,
                    rng=np.random.default_rng(20 + row),
                )(record.data)
                kept[name][row, column] = np.mean(result.effective_sample_sizes[BURN:])
            means = np.array([law.expectation for law in result.analyses[BURN:]])
            misses[name][row, column] = np.sqrt(np.mean((means - states) ** 2))


def table(label, rows):
    print(f"   {label:24s}  " + "".join(f"{value:8.2f}" for value in rows))


print(
    f"\nLorenz-96: {VARIABLES} variables, {CYCLES} steps of {lorenz.step:g}, "
    f"observation error {OBSERVATION_ERROR:g}, model error {MODEL_ERROR:g} a step;\n"
    f"{PARTICLES} members in the particle filters, {ENSEMBLE} in the ensemble "
    f"Kalman filter; {RECORDS} records"
)
print("   variables observed        " + "".join(f"{count:>8d}" for count in OBSERVED))
print("                              effective sample size of an analysis: the mean")
for name in kinds[:2]:
    table(name, kept[name].mean(axis=0))
print(
    "                              error of the analysis against the truth: the mean,"
)
print("                              then the least and the greatest of the records")
for name in kinds:
    table(name, misses[name].mean(axis=0))
    table("", misses[name].min(axis=0))
    table("", misses[name].max(axis=0))

# ---------------------------------------------------------------------------
# The figure.
# ---------------------------------------------------------------------------

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
figure, axes = pyplot.subplots(2, 2, figsize=(11, 8), constrained_layout=True)


def plain_ticks(axis, which, marks):
    """Ticks at the given values of a logarithmic axis, written out, and no
    others."""
    setter = axis.set_xticks if which == "x" else axis.set_yticks
    setter(marks, [f"{mark:g}" for mark in marks])
    setter([], minor=True)


def spread(axis, runs, color, marker, style, label):
    """The mean over the records against the number of variables observed,
    with a bar from the least of them to the greatest."""
    center = runs.mean(axis=0)
    axis.errorbar(
        OBSERVED,
        center,
        yerr=(center - runs.min(axis=0), runs.max(axis=0) - center),
        color=color,
        marker=marker,
        linestyle=style,
        linewidth=2,
        markersize=7,
        elinewidth=1,
        capsize=3,
        label=label,
    )


axis = axes[0, 0]
edges = np.linspace(-3.0, 3.0, 61)
axis.hist(
    values(last),
    bins=edges,
    weights=last.weights,
    density=True,
    color=BLUE,
    alpha=0.35,
    label=f"particle filter, {MEMBERS} members",
)
axis.plot(grid, final, color="black", linewidth=1.5, label="exact, on a grid")
for (name, (mean, deviation)), color, style in zip(
    kalman_laws.items(), (ORANGE, VIOLET), ("--", ":")
):
    axis.plot(
        grid,
        normal(grid, mean, deviation),
        color=color,
        linewidth=2,
        linestyle=style,
        label=name,
    )
axis.axvline(float(truth.states[-1][0]), color="0.5", linewidth=1)
axis.annotate(
    "the truth",
    (float(truth.states[-1][0]), 0.5),
    xycoords=("data", "axes fraction"),
    xytext=(4, 0),
    textcoords="offset points",
    fontsize=8,
)
axis.set_xlim(-3.0, 3.0)
axis.set_xlabel("the state after the last observation")
axis.set_ylabel("density")
axis.set_title("a number seen through its square: the law has two modes")
axis.legend(fontsize=8, loc="upper center")

axis = axes[0, 1]
small = np.array(small_positive)
axis.fill_between(
    times,
    np.quantile(small, 0.1, axis=0),
    np.quantile(small, 0.9, axis=0),
    color=BLUE,
    alpha=0.2,
    linewidth=0,
    label="100 members: tenth to ninetieth percentile of 20 runs",
)
axis.plot(times, exact_positive, color="black", linewidth=1.5, label="exact, on a grid")
axis.plot(
    times,
    particle_positive,
    color=BLUE,
    marker="o",
    linestyle="none",
    markersize=7,
    label=f"particle filter, {MEMBERS} members",
)
axis.set_ylim(0.0, 1.0)
axis.set_xlabel("time of the observation")
axis.set_ylabel("mass of the law on the positive side")
axis.set_title("the mass on each side of zero, through the record")
axis.legend(fontsize=8, loc="lower left")

axis = axes[1, 0]
for name, color, marker, style in zip(kinds[:2], (BLUE, AQUA), ("o", "^"), ("-", "-.")):
    spread(axis, kept[name], color, marker, style, name)
axis.axhline(1.0, color="black", linewidth=1, linestyle=(0, (1, 2)))
axis.annotate(
    "all of the weight on one member",
    (OBSERVED[0], 1.0),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=8,
)
axis.set_xscale("log")
axis.set_yscale("log")
plain_ticks(axis, "x", OBSERVED)
plain_ticks(axis, "y", (1, 3, 10, 30, 100, PARTICLES))
axis.set_xlabel("variables observed, of forty")
axis.set_ylabel("effective sample size of an analysis")
axis.set_title(
    f"Lorenz-96: what is left of {PARTICLES} members, over {RECORDS} records"
)
axis.legend(fontsize=8, loc="upper right")

axis = axes[1, 1]
for name, color, marker, style in zip(
    kinds, (BLUE, AQUA, ORANGE), ("o", "^", "s"), ("-", "-.", "--")
):
    count = ENSEMBLE if name == "ensemble Kalman" else PARTICLES
    spread(axis, misses[name], color, marker, style, f"{name}, {count} members")
axis.axhline(OBSERVATION_ERROR, color="black", linewidth=1, linestyle=(0, (1, 2)))
axis.annotate(
    "the observation error",
    (OBSERVED[0], OBSERVATION_ERROR),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=8,
)
axis.set_xscale("log")
plain_ticks(axis, "x", OBSERVED)
axis.set_ylim(bottom=0.0)
axis.set_xlabel("variables observed, of forty")
axis.set_ylabel("error of the analysis against the truth")
axis.set_title("Lorenz-96: the error, mean and range over the records")
axis.legend(fontsize=8)
figure.suptitle("Particle filters: exact in shape with a few data, undone by many")

print(f"\none figure drawn, in {time.perf_counter() - started:.0f} s")

plotting.show()
