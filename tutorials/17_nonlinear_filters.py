# %% [markdown]
# # Tutorial 17: filters for a nonlinear system
#
# The Kalman filter of tutorial 16 is exact because everything in it is
# linear: the forecast of a Gaussian through a linear propagator is a
# Gaussian, and a linear observation conditions it in closed form. Take
# the evolution nonlinear and neither holds. The law of the state is no
# longer Gaussian, and there is no propagator to carry a covariance
# through. The library has three filters for that case, none of them
# exact:
#
# * the **extended Kalman filter** runs the Kalman filter's steps with
#   every operator replaced by its linearization about the expectation.
#   It needs the derivative of every evolution and observation, and holds
#   a covariance as the Kalman filter does;
# * the **ensemble Kalman filter** carries a set of states, the members,
#   evolves each on its own, and moves them toward the data with the
#   Kalman operator of their own sample moments;
# * the **particle filter** carries a set of states too, and leaves them
#   where the system took them: an analysis gives each a weight instead.
#
# This tutorial is about the last two. Neither asks anything of the
# system but that, given a state, it give the next: no derivative and no
# adjoint. They fail in different ways, and the remedies for each, and
# where those stop, are the subject.

# %%
import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import (
    CholeskySolver,
    EuclideanSpace,
    GaussianMeasure,
    LinearForwardProblem,
    LinearOperator,
    plotting,
)
from pygeoinf.assimilation import (
    AssimilationProblem,
    EnsembleKalmanFilter,
    Localization,
    Lorenz96,
    ParticleFilter,
)
from pygeoinf.symmetric_space import circle

rng = np.random.default_rng(17)

# %% [markdown]
# ## Lorenz-96
#
# Forty variables on a ring, each pushed by its neighbors, damped, and
# forced:
#
# $$\frac{dx_i}{dt} = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F ,$$
#
# the indices taken around the ring. The quadratic term moves energy
# between variables without changing its total, the linear term removes
# it and the forcing supplies it. At $F = 8$ the motion is chaotic, and
# that is the point of it: it is the standard first test of a filter for
# a nonlinear system. `Lorenz96` integrates it by a fourth-order
# Runge-Kutta scheme with a fixed step of 0.05, and its propagator over
# a whole number of steps is an operator on the state space, with a
# derivative and an adjoint that this tutorial never uses.
#
# Two states a millionth apart separate until they are as far apart as
# any two states of the system. The time over which a small difference
# doubles is what a filter races against: between observations the
# forecast's errors grow, and the analyses have to remove them faster.

# %%
lorenz = Lorenz96(40)
state_space = lorenz.state_space
step = lorenz.step
# A state on the attractor: a perturbed fixed point, run for a while.
start = lorenz.propagator(10.0)(
    lorenz.forcing + 0.01 * rng.standard_normal(state_space.dim)
)
nearby = start + 1.0e-6 * rng.standard_normal(state_space.dim)
moments = step * np.arange(0, 201)
apart = np.array(
    [
        np.sqrt(np.mean((a - b) ** 2))
        for a, b in zip(
            lorenz.trajectory(start, moments), lorenz.trajectory(nearby, moments)
        )
    ]
)
growth = np.polyfit(moments[20:100], np.log(apart[20:100]), 1)[0]
print(lorenz)
print(f"a small difference doubles in about {np.log(2.0) / growth:.2f} time units")

# %% [markdown]
# The state space is `EuclideanSpace(40)`: forty numbers, which are not
# the values of a field on a grid. A covariance that is a multiple of the
# identity is then a legitimate one, as it never is on a function space,
# and both the prior and the process error below are of that kind.
#
# The record: the model is wrong by a small Gaussian amount at every step,
# standard deviation 0.05 per variable, which is the process error; every
# other variable is observed at every step with an error of one, for two
# hundred steps, ten units of time. Each observation carries a Cholesky
# factorization as its solver: twenty data make a system small enough to
# factorize once, after which every solve of an analysis is a
# back-substitution. The first
# guess is a state on the attractor, known to within one per variable;
# the truth is drawn from it, and wanders off on its own.

# %%
STEPS, SIGMA, MODEL_ERROR = 200, 1.0, 0.05
first_guess = GaussianMeasure.from_standard_deviation(
    state_space, 1.0, expectation=start
)
process_error = GaussianMeasure.from_standard_deviation(state_space, MODEL_ERROR)


def observing(count):
    """Every (40 / count)-th variable, with errors of size SIGMA."""
    data_space = EuclideanSpace(count)
    rows = np.identity(state_space.dim)[:: state_space.dim // count][:count]
    operator = LinearOperator.from_matrix(
        state_space, data_space, rows, form="components"
    )
    error = GaussianMeasure.from_standard_deviation(data_space, SIGMA)
    return LinearForwardProblem(operator, error=error)


def record_of(count, steps):
    """A problem with count variables observed at each of the first steps."""
    reading = observing(count)
    return AssimilationProblem(
        lorenz,
        [(k * step, reading, CholeskySolver()) for k in range(1, steps + 1)],
        process_error=process_error,
    )


problem = record_of(20, STEPS)
truth = problem.simulate(first_guess, rng=rng)
states = np.array(truth.states)
spread_of_the_system = states.std()
print(problem)
print(f"the system's own spread, over the record: {spread_of_the_system:.2f}")

# %%
figure, (left, right) = plt.subplots(
    1, 2, figsize=(11.0, 4.0), layout="constrained", width_ratios=[3, 2]
)
image = left.pcolormesh(
    np.arange(state_space.dim),
    step * np.arange(1, STEPS + 1),
    states,
    cmap="RdBu_r",
    shading="nearest",
)
figure.colorbar(image, ax=left)
left.set_xlabel("variable")
left.set_ylabel("time")
left.set_title("the truth")
right.semilogy(moments, apart, color="black")
right.set_xlabel("time")
right.set_ylabel("rms distance")
right.set_title("two states a millionth apart")
figure.suptitle("Lorenz-96: forty variables on a ring, chaotic")

# %% [markdown]
# ## The ensemble Kalman filter
#
# The members are draws of the first guess. A forecast evolves each with
# its own draw of the process error, so that members drawn from the law
# before it are draws of the forecast law after it, whatever its shape.
# An analysis forms the ensemble's sample mean and covariance, builds the
# Kalman operator $K$ from them as tutorial 16's filter did from its
# covariance, and moves the members toward the data. It does that in one
# of two ways, and the filter has no default for which:
#
# * `form="stochastic"` gives every member its own perturbed data, the
#   data plus a draw of their error, and moves each by $K$ toward its
#   own: each member is then a draw of the analysis that $K$ defines;
# * `form="square_root"` moves the mean by $K$ and recombines the
#   anomalies among themselves so that the ensemble has the Kalman
#   analysis covariance exactly, drawing nothing.
#
# The filter is judged against the truth, as a nonlinear filter has to be:
# the error of its mean, and whether the spread it reports, the root of
# its mean variance, is the size of that error. A filter whose spread is
# smaller than its error trusts its forecast more than it should, and
# weighs the data too little. Both are averaged over the record after the
# first fifty steps, by which time the first guess is forgotten.

# %%
BURN = 50


def score(result):
    """The time-averaged error and spread of a filter's analyses."""
    analyses = result.analyses[BURN:]
    means = np.array([law.expectation for law in analyses])
    error = np.sqrt(np.mean((means - states[BURN:]) ** 2, axis=1))
    spread = np.sqrt(
        np.array([law.total_variance for law in analyses]) / state_space.dim
    )
    return error, spread


def ensemble(form, size, *, inflation=1.0, localization=None, seed=1):
    """The ensemble Kalman filter's error and spread through the record."""
    run = EnsembleKalmanFilter(
        problem,
        first_guess,
        form=form,
        size=size,
        inflation=inflation,
        localization=localization,
        rng=np.random.default_rng(seed),
    )
    return score(run(truth.data))


print("forty members, error and spread averaged over the record:")
print("   form          inflation   error   spread")
runs = {}
for form in ("stochastic", "square_root"):
    for inflation in (1.0, 1.05, 1.1):
        runs[form, inflation] = ensemble(form, 40, inflation=inflation)
        error, spread = runs[form, inflation]
        print(
            f"   {form:12s}  {inflation:9.2f}  {error.mean():6.3f}  {spread.mean():7.3f}"
        )

# %% [markdown]
# Without inflation the stochastic form reports a spread well below its
# error, less than half of it. A finite ensemble loses spread at every
# analysis, because the Kalman operator is fitted to the very members it
# then moves, and the sampling error of their covariance makes the
# analysis too sure of itself; the next forecast starts too narrow, and
# the data are weighed too lightly against it. The stochastic form adds
# a sampling error of its own, in the perturbed data. The square-root
# form, which draws nothing at the analysis, loses much less: without
# inflation its spread is nearly its error.
#
# **Inflation** is the usual remedy: before each analysis the anomalies of
# the forecast, the members' departures from their mean, are multiplied
# by a factor a little above one, so the spread by that factor and the
# covariance by its square. Inflated by a tenth, the stochastic form's
# spread is its error, and its error falls by nearly half. The
# square-root form needs little or none, and inflated by a tenth it
# reports more spread than its error and loses some accuracy. The factor
# is a knob with no value right for every problem. The default, one,
# applies none, which on this problem is a poor choice for the
# stochastic form, and below the inflation is set wherever it is used.

# %%
figure, ax = plt.subplots(figsize=(10.0, 3.5), layout="constrained")
later = step * np.arange(BURN + 1, STEPS + 1)
for inflation, color in ((1.0, "C3"), (1.1, "C0")):
    error, spread = runs["stochastic", inflation]
    ax.plot(later, error, color=color, lw=1.2, label=f"error, inflation {inflation:g}")
    ax.plot(
        later,
        spread,
        color=color,
        lw=1.2,
        ls="--",
        label=f"spread, inflation {inflation:g}",
    )
ax.axhline(SIGMA, color="0.5", lw=0.8, ls=":", label="observation error")
ax.set_xlabel("time")
ax.set_ylabel("rms over the variables")
ax.legend(fontsize=8, ncols=2)
ax.set_title("The stochastic form with forty members: error and reported spread")

# %% [markdown]
# ## A small ensemble, and localization
#
# Forty members for forty variables is a luxury. With ten, the sample
# covariance has rank nine at most, and its entries carry a sampling error
# of relative size about a third. The trouble is at a distance. Two
# variables far apart on the ring are nearly independent, and their
# covariance should be nearly zero, but ten members give it a value of
# the same size as the error of every other entry; an observation then
# moves variables it has nothing to do with. No inflation mends that.

# %%
small = {
    f"ten members, {form}": ensemble(form, 10, inflation=1.05)
    for form in ("stochastic", "square_root")
}
for name, (error, spread) in small.items():
    print(f"   {name:34s} error {error.mean():5.2f}, spread {spread.mean():5.2f}")
print(
    f"   {'a guess drawn at random':34s} error {np.sqrt(2) * spread_of_the_system:5.2f}"
)

# %% [markdown]
# Both forms have lost the state: their errors are nearly those of a
# guess drawn at random from the system's motion, while the spread they
# report is a few tenths.
#
# **Localization** multiplies the ensemble's covariance, entry by entry,
# by a correlation that is one at no distance and falls to zero with
# distance: the Schur product of the two. It keeps every variance and
# cuts what the ensemble claims at a distance. The variables sit on a
# ring, so a correlation function of a circle will do: that of the heat
# measure of tutorial 5 on a circle, read at forty points around it, with
# a length of 0.3, about two variables' spacing. On a space of functions
# the measure would be given to `Localization` directly. These forty
# numbers are not a function, so the correlation is given as a matrix,
# and `multiplication="componentwise"` says that a vector multiplies
# another component by component.
#
# The figure shows why. The law of the state one step after the first
# guess is known well from two thousand members. Ten members of it see
# its covariance at a distance as noise, and the taper removes the noise
# with little loss near.

# %%
# A correlation function needs point values, and so a Sobolev order above
# one half on a circle.
ring = circle.Sobolev(state_space.dim, 1.0, 0.05)
angles = 2.0 * np.pi * np.arange(state_space.dim) / state_space.dim
distance = np.abs(angles[:, None] - angles[None, :])
distance = np.minimum(distance, 2.0 * np.pi - distance)
correlation = ring.covariance_function(
    ring.heat_measure(0.3, pointwise_std=1.0), distance.ravel()
).reshape(distance.shape)
taper = Localization(
    LinearOperator.from_matrix(
        state_space, state_space, correlation, form="components"
    ),
    multiplication="componentwise",
)
print("the taper at 0 to 6 variables apart:", np.round(correlation[0, :7], 2))

kernel = problem.kernel(step, 0.0)
many = np.array(kernel.samples(first_guess.samples(2000, rng=rng), rng=rng))
few = many[:10]
reference = np.cov(many.T)[0]
estimate = np.cov(few.T)[0]

# %%
small["ten members, localized"] = ensemble(
    "stochastic", 10, inflation=1.05, localization=taper
)
small["forty members"] = runs["stochastic", 1.1]
for name in ("ten members, localized", "forty members"):
    error, spread = small[name]
    print(f"   {name:34s} error {error.mean():5.2f}, spread {spread.mean():5.2f}")

try:
    EnsembleKalmanFilter(
        problem, first_guess, form="square_root", size=10, localization=taper
    )
except TypeError as refusal:
    print("the square-root form:", str(refusal).split(". ")[0] + ".")

# %%
figure, (left, right) = plt.subplots(
    1, 2, figsize=(12.0, 3.8), layout="constrained", width_ratios=[2, 3]
)
offset = np.arange(-20, 20)
order = offset % state_space.dim
left.plot(offset, reference[order], color="black", lw=1.5, label="two thousand members")
left.plot(offset, estimate[order], color="C3", marker="o", ms=3, label="ten members")
left.plot(
    offset,
    (estimate * correlation[0])[order],
    color="C0",
    marker="o",
    ms=3,
    label="ten members, tapered",
)
left.axhline(0.0, color="0.6", lw=0.6)
left.set_xlabel("variables apart")
left.set_ylabel("covariance with variable 0")
left.set_title("the forecast one step after the first guess")
left.legend(fontsize=8)
for name, color in (
    ("ten members, stochastic", "C3"),
    ("ten members, localized", "C0"),
    ("forty members", "0.4"),
):
    right.plot(later, small[name][0], color=color, lw=1.2, label=name)
right.set_yscale("log")
right.set_xlabel("time")
right.set_ylabel("error of the analysis")
right.set_title("the error through the record")
right.legend(fontsize=8)
figure.suptitle("A small ensemble sees noise at a distance; a taper removes it")

# %% [markdown]
# Localized, ten members hold the state as well as forty inflated ones
# do without it, and report a spread the size of their error. The
# square-root form refuses a localization, by name: its analysis
# recombines the forecast members among themselves, and they span at
# most nine directions, where the tapered covariance has full
# rank, so no recombination can have the covariance it would report. A
# square-root filter is localized instead by a separate analysis for each
# region, each with the data near it, which the library does not build.
#
# ## The particle filter
#
# A particle filter evolves its members as the ensemble Kalman filter
# does, and at an analysis does not move them. It gives each a weight,
# the likelihood of the data given that member, which for a Gaussian error
# is $\exp(-\chi^2/2)$ of the member's misfit; the weighted members stand
# for the law of the state given the data, whatever its shape, with no
# Gaussian assumed anywhere. That is what it is for. Example 47 has a
# number observed through its square, whose law given the data has two
# modes: a particle filter holds both, and the Kalman filters, extended
# or ensemble, cannot.
#
# Over a record the weights concentrate on fewer members. The **effective
# sample size**, $1 / \sum_i w_i^2$, counts the members that share the
# weight: all of them for equal weights, one when a single member holds
# it all. When it falls below half the size, `ess_fraction`'s default,
# the members carried on to the next forecast are resampled, drawn from
# the weighted ones by their weights, so that a member of large weight
# continues as several and one of small weight is dropped.
#
# The price is in the weights. A weight is a product of one factor for
# each datum, so with many data the weights of one analysis differ by
# many orders of magnitude, and nearly all of the weight falls on one
# member. The plainest test is a single analysis: the first guess, one
# step of the system, and an observation of a growing number of
# variables, weighed by ensembles of growing size.

# %%
COUNTS = (1, 5, 10, 20, 40)
SIZES = (100, 1000, 10000)
effective = np.zeros((len(SIZES), len(COUNTS)))
first_state = truth.states[0]
for column, count in enumerate(COUNTS):
    one_step = record_of(count, 1)
    datum = one_step.forward_problems[0].synthetic_data(first_state, rng=rng)
    for row, size in enumerate(SIZES):
        weighed = ParticleFilter(
            one_step, first_guess, size=size, rng=np.random.default_rng(row)
        )([datum])
        effective[row, column] = weighed.effective_sample_sizes[0]
print("one analysis: the effective sample size")
print("   members    " + "".join(f"{count:>8d}" for count in COUNTS) + "   data")
for size, row in zip(SIZES, effective):
    print(f"   {size:7d}    " + "".join(f"{value:8.1f}" for value in row))

# %% [markdown]
# With one datum a little under half of the members share the weight,
# whatever their number. With ten, a hundredfold more members keeps
# about ten times as many, and with every variable observed a hundred
# members and ten thousand alike leave the weight on one or two. The
# number of members needed to keep the weights from collapsing grows
# exponentially with the number of data an analysis takes, or more
# precisely with how many of them the forecast is uncertain about; that
# is the whole of the particle filter's limit.
#
# ## The record
#
# Over a record the same thing happens at the first analysis, and then
# hides. Here the particle filter runs on the record the ensemble Kalman
# filters ran on, twenty variables observed at every step, with four
# hundred members, ten times as many as the ensemble Kalman filter
# needed. It runs once in its bootstrap form, in which a member reaches
# the next observation by the system's own noise, and once with the
# **optimal proposal**, `proposal="optimal"`, which moves each member
# toward the data before weighing it by conditioning the step's process
# error on them. That is available here because the process error is
# Gaussian and added to the state and the observations are linear.

# %%
particles = {}
for proposal in ("bootstrap", "optimal"):
    run = ParticleFilter(
        problem,
        first_guess,
        size=400,
        proposal=proposal,
        rng=np.random.default_rng(3),
    )(truth.data)
    particles[proposal] = (run, score(run))
for proposal, (run, (error, spread)) in particles.items():
    sizes = np.array(run.effective_sample_sizes)
    print(
        f"{proposal:9s}: effective sample size {sizes[0]:.1f} at the first analysis,"
        f" {np.median(sizes[BURN:]):.0f} at the median later;"
        f" error {error.mean():.2f}, spread {spread.mean():.2f}"
    )
error, spread = runs["stochastic", 1.1]
print(
    f"the ensemble Kalman filter, forty members: error {error.mean():.2f}, spread {spread.mean():.2f}"
)

# %% [markdown]
# At the first analysis the weight falls on about one member of the four
# hundred, as the single analysis said it would. Resampling copies it, and
# the copies, spread only by a process error of 0.05 a step, stay
# together: the filter follows one trajectory, which is not the truth's,
# and its error is nearly that of a guess drawn at random. The effective
# sample sizes of later analyses are tens of members, and mean little:
# they count near-copies of one state. The sign of the failure is the
# spread, a fiftieth of the error. The optimal proposal can move a member
# only within one step's process error, which here is small, and it
# changes nothing. The ensemble Kalman filter, with a tenth of the
# members, holds the state.
#
# On Lorenz-96 with half its variables observed, the data that hold the
# state are the data that undo the weights, and no number of members in
# reach would keep them.
#
# The library has one more remedy, `TemperedAnalysis`, which takes each
# analysis through a ladder of powers of the likelihood, with moves of the
# sampling package between the rungs to part the copies that resampling
# makes. It trades the collapse for a number of rungs that grows with
# what the data say, and its moves are exact only where the forecast is
# Gaussian, so it gives up, where it is needed most, the shape a particle
# filter is for.

# %%
figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.0), layout="constrained")
for size, row, marker in zip(SIZES, effective, ("o", "s", "^")):
    left.plot(COUNTS, row, marker=marker, label=f"{size} members")
left.axhline(1.0, color="0.5", lw=0.8, ls=":", label="all the weight on one")
left.set_xscale("log")
left.set_yscale("log")
left.set_xticks(COUNTS, [str(count) for count in COUNTS])
left.set_xticks([], minor=True)
left.set_xlabel("variables observed, of forty")
left.set_ylabel("effective sample size")
left.set_title("one analysis: the weights collapse")
left.legend(fontsize=8)
traces = {
    "particle filter, 400": (particles["bootstrap"][1], "C3"),
    "optimal proposal, 400": (particles["optimal"][1], "C1"),
    "ensemble Kalman filter, 40": (runs["stochastic", 1.1], "C0"),
}
for name, ((error, spread), color) in traces.items():
    right.plot(later, error, color=color, lw=1.2, label=name)
    right.plot(later, spread, color=color, lw=1.0, ls="--")
right.axhline(SIGMA, color="0.5", lw=0.8, ls=":", label="observation error")
right.set_yscale("log")
right.set_ylim(0.04, 40.0)
right.set_xlabel("time")
right.set_ylabel("error (solid) and spread (dashed)")
right.set_title("the record: twenty variables observed")
right.legend(fontsize=8, ncols=2, loc="upper center")
figure.suptitle("Particle filters: the number of data that undoes the weights")

# %% [markdown]
# ## Which filter
#
# For a linear system with Gaussian laws the Kalman filter is exact and
# nothing else is needed (tutorial 16). For a nonlinear one the ensemble
# Kalman filter is the workhorse: it asks only for draws of the next
# state, it holds the state with a few tens of members where the data are
# many, and its two remedies, inflation for the spread it loses and
# localization for the noise it sees at a distance, are knobs to be set
# for the problem, since the defaults apply neither. What it cannot do is
# represent a law far from Gaussian: its analysis moves the members as
# though the law were one. The particle filter can, and holds such a law
# exactly in the limit of many members, but only while each analysis
# takes a few data, or data the forecast is already sure of; past that
# the number of members it needs grows exponentially, and it stops.

# %%
plotting.show()
