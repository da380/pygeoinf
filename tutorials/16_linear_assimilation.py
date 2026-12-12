# %% [markdown]
# # Tutorial 16: a field observed as it evolves
#
# Tutorial 15 asked for the parameters of a system from a record of its
# state. Here the parameters are known and the state is not. A field
# evolves under a known equation, pushed about by a forcing that nobody
# records, and it is observed at a sequence of times. What is wanted is
# the field itself, at every time, with its uncertainty.
#
# `pygeoinf.assimilation` poses that problem in the library's own terms.
# A **system** says how the state is carried from one time to a later
# one. The **process error** is the law of what the unrecorded forcing
# adds to the state over an interval, the uncertainty of the evolution as
# the error of a forward problem is the uncertainty of its data. Each
# **observation** is an ordinary forward problem, at a time. The answers
# come from estimators the course already has, and from two it has not
# met:
#
# * posed as a whole, the record is one linear inverse problem with a
#   Gaussian prior, whose posterior `LinearGaussianInversion` gives
#   exactly (tutorial 7);
# * taken in time order, the **Kalman filter** gives the law of the state
#   at each time given the data up to that time, and the **Kalman
#   smoother** the law of the whole trajectory given all of the data.
#
# On a linear problem with Gaussian measures all three are exact, and they
# agree. The batch posterior is the reference the other two are held to,
# and the interest is in what each costs and what each can say when.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import (
    BlockDiagonalLinearOperator,
    CholeskySolver,
    GaussianMeasure,
    LinearForwardProblem,
    LinearGaussianInversion,
    plotting,
)
from pygeoinf.assimilation import (
    AssimilationProblem,
    DampedWave,
    DenseCovariance,
    KalmanFilter,
    KalmanSmoother,
    LowRankCovariance,
)
from pygeoinf.symmetric_space import sphere
from pygeoinf.testing import check_stationary_measure

rng = np.random.default_rng(16)

# %% [markdown]
# ## The system
#
# A damped wave on the unit sphere, forced by noise that is white in time
# and smooth in space:
#
# $$u_{tt} + \gamma\, u_t + (m + c^2 \Delta)\, u = f ,$$
#
# with $\Delta$ the Laplacian in the library's convention, the positive
# one, whose eigenvalues on the unit sphere are $\ell(\ell + 1)$. The
# state is the pair $(u, u_t)$ of displacement and velocity, on a direct
# sum of a space for each. In the spectral basis the equation falls apart
# into one damped oscillator for each harmonic, of squared frequency
# $\omega_\ell^2 = m + c^2 \ell(\ell+1)$, and `DampedWave` solves each
# exactly: the propagator over any interval, the law of what the forcing
# adds over it, and the stationary law the state settles into.
#
# **The spaces come from the observations.** The wave's natural pair is
# its energy space, $H^1$ for the displacement and $L^2$ for the velocity.
# The data here are values of the displacement at points, and a point
# value on a sphere needs a Sobolev order above one, half the dimension
# (tutorial 5). So the displacement is put in $H^2$ and the velocity in
# $H^1$, one order above the energy space for both, and the wave
# preserves that pair as it does the energy space. Their length scale is
# kept short, 0.2: it is a floor on roughness, and the laws below carry
# lengths of their own.
#
# With the mass $m$ a quarter and the speed one, the frequency of every
# mode is $\omega_\ell = \ell + \tfrac{1}{2}$, less the small shift the
# damping makes: the waves hardly disperse, and a pulse released from rest
# spreads as a ring, a front whose angular radius is the time elapsed with
# a wake behind it.
#
# **The forcing must leave the state in the space.** A Gaussian measure on
# a function space has a trace-class covariance, so the forcing's
# spectrum has to fall off fast enough for the stationary law to have
# one. On a sphere that means faster than the eigenvalue to the power
# $-1$, and $(1 + \ell_f^2 \lambda)^{-2}$ does, the eigenvalues of the
# forcing's covariance in the velocity space, with $\ell_f = 0.2$ setting
# its length. Nothing checks this: no truncation can tell a spectrum that
# falls off from one that does not, and it is the modeler's to see to.
#
# The forcing is also taken to leave the mean displacement alone, raising
# the field in one place as it lowers it in another: its spectrum is zero
# on the constant mode. Forced, that mode would dominate the field, since
# its restoring force, the mass, is the weakest of all. The size of the
# forcing is set from its effect, measured: the displacement settles to a
# standard deviation of one at a point.

# %%
LMAX = 12
DAMPING, SPEED, MASS = 0.3, 1.0, 0.25
displacement_space = sphere.Sobolev(LMAX, 2.0, 0.2)
velocity_space = displacement_space.with_order(1.0)


def shape(eigenvalues):
    """The forcing's spectrum, up to its size: none on the constant mode."""
    return np.where(eigenvalues > 0.0, (1.0 + 0.2**2 * eigenvalues) ** -2.0, 0.0)


def damped_wave(noise):
    """The wave with a given forcing spectrum."""
    return DampedWave(
        displacement_space,
        velocity_space=velocity_space,
        damping=DAMPING,
        wave_speed=SPEED,
        mass=MASS,
        noise=noise,
    )


somewhere = [(0.0, 0.0)]
unit = damped_wave(shape).stationary_measure.marginal("displacement")
size = 1.0 / displacement_space.pointwise_variance_at(unit, somewhere)[0]
wave = damped_wave(lambda eigenvalues: size * shape(eigenvalues))
state_space = wave.state_space
stationary = wave.stationary_measure

settled = stationary.marginal("displacement")
distances = np.array([0.0, 0.25, 0.5, 1.0])
print(wave)
print(f"{state_space.dim} numbers in the state, {displacement_space.dim} per field")
print(
    "the settled displacement's correlation at distances 0, 0.25, 0.5, 1:",
    np.round(
        displacement_space.covariance_function(settled, distances)
        / displacement_space.covariance_function(settled, distances[:1]),
        2,
    ),
)

# %% [markdown]
# ## The process error
#
# Between two times the state evolves as $x_t = \Phi(t - s)\, x_s + w$,
# with $\Phi$ the propagator and $w$ what the forcing added in between.
# `wave.process_error(t, s)` is the law of $w$, a Gaussian measure on the
# state space. Over a short interval the forcing pushes the velocity
# directly and the displacement only follows, so the displacement's
# variance grows like the cube of the interval, its standard deviation by
# nearly $2^{3/2} \approx 2.8$ for every doubling of a short interval.
# Over a long one the law of $w$ is the stationary law itself, since by
# then nothing of the start is left.

# %%
print("what the forcing adds to the displacement over an interval:")
for duration in (0.05, 0.1, 0.2, 1.0, 4.0, 16.0):
    added = wave.process_error(duration, 0.0).marginal("displacement")
    deviation = np.sqrt(displacement_space.pointwise_variance_at(added, somewhere)[0])
    print(f"   {duration:5.2f}: standard deviation {deviation:.4f}")

# %% [markdown]
# ## The observations
#
# Twelve stations, all in the northern hemisphere, read the displacement
# every half unit of time for six units, with errors of 0.05. Once, at
# $t = 3.25$, a survey reads it at three hundred points over the whole
# sphere, with errors of 0.1. Each is a `LinearForwardProblem` on the
# state space: the displacement read off the state, evaluated at the
# points, with the error of the data.
#
# The problem takes them as a list, one entry for each observation:
# `(time, forward_problem)`, or `(time, forward_problem, solver)`. The
# solver is how a filter solves the linear system of that observation's
# analysis, and an entry that carries none uses the filter's own. Here
# the readings carry none and the survey carries its own, a Cholesky
# factorization. Why a factorization is the filter's business, below;
# what matters here is where the choice lives. How an analysis is best
# solved depends on the observation, on how many data it has and what
# they are, and so the choice is given with it.
#
# The problem joins the system, its process error and the list.
# `problem.with_observation(time, forward_problem, solver=...)` adds one
# more observation and returns a new problem; the list is the form to
# read.

# %%
SIGMA, SURVEY_SIGMA, SURVEY_TIME = 0.05, 0.1, 3.25
displacement = state_space.projection("displacement")


def observing(points, sigma):
    """The displacement at the points, with independent errors of size sigma."""
    operator = displacement_space.point_evaluation_operator(points) @ displacement
    error = GaussianMeasure.from_standard_deviation(operator.codomain, sigma)
    return LinearForwardProblem(operator, error=error)


northern = [p for p in displacement_space.random_points(80, rng=rng) if p[0] > 15.0]
stations = northern[:12]
survey_points = displacement_space.random_points(300, rng=rng)
readings = observing(stations, SIGMA)
survey = observing(survey_points, SURVEY_SIGMA)

reading_times = 0.5 * np.arange(1, 13)
observations = [(moment, readings) for moment in reading_times]
observations.append((SURVEY_TIME, survey, CholeskySolver()))
observations.sort(key=lambda entry: entry[0])

problem = AssimilationProblem(wave, observations, process_error=wave.process_error)
times = problem.times
print(problem)
print("observation times:", ", ".join(f"{moment:g}" for moment in times))

# %% [markdown]
# ## The prior, and the forecast of a measure
#
# The prior is on the state at the start time, and, as for every
# estimator in the library, it is given to whatever answers the problem
# rather than being part of it. Here the field starts nearly at rest: its
# expectation is a pulse of displacement at a known place, and about that
# it is the stationary law scaled down to 0.3 of its standard deviation.
#
# `problem.forecast(measure, t, s)` carries a measure on the state from
# time $s$ to time $t$: the law of $\Phi x + w$ when $x$ has the given law
# and $w$ the process error's. For a linear system and Gaussian measures
# that is a Gaussian in closed form, applied and not assembled. Its
# expectation is the pulse, carried by the wave alone; its spread grows
# as the forcing acts, toward that of the stationary law, which the
# forecast leaves where it is. The forecast's standard deviation is the
# same at every point, since nothing in the prior or the system singles
# one out.

# %%
center = np.radians([30.0, -30.0])
colatitudes = displacement_space.colatitudes[:, None]
longitudes = displacement_space.longitudes[None, :]
cosine = np.sin(center[0]) * np.cos(colatitudes) + np.cos(center[0]) * np.sin(
    colatitudes
) * np.cos(longitudes - center[1])
distance = np.arccos(np.clip(cosine, -1.0, 1.0))
pulse = displacement_space.truncate(
    displacement_space.from_grid_values(2.0 * np.exp(-0.5 * (distance / 0.25) ** 2))
)
prior = (0.3 * stationary).translate((pulse, velocity_space.zero()))


def deviation_at(measure, points):
    """The standard deviation of the displacement at the points."""
    variances = displacement_space.pointwise_variance_at(
        measure.marginal("displacement"), points
    )
    return np.sqrt(variances)


moments = (0.0, 1.0, 2.0, 3.0)
forecasts = [problem.forecast(prior, moment, 0.0) for moment in moments]
_, axes = plotting.subplots(displacement_space, columns=4, figsize=(15.0, 3.0))
for ax, moment, law in zip(axes, moments, forecasts):
    plotting.plot(
        displacement_space,
        law.expectation[0],
        ax=ax,
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        shading="gouraud",
        colorbar=moment == moments[-1],
        title=f"t = {moment:g}: standard deviation {deviation_at(law, somewhere)[0]:.2f}",
    )
plt.gcf().suptitle(
    "The forecast of the prior: its expectation (the pulse, at t = 0, peaks at 2)"
)

# %% [markdown]
# The pulse spreads as a ring of angular radius $t$, which passes the
# equator and closes again on the far side of the sphere, about the
# point opposite the pulse, at $(30°\mathrm{S}, 150°\mathrm{E})$. Damping and
# the spreading of the ring weaken it on the way, and the forecast's
# spread, 0.78 by $t = 3$, soon hides it in any one trajectory.

# %% [markdown]
# ## A simulated record
#
# `problem.simulate(prior, rng=rng)` draws one trajectory and its data
# from their joint law: an initial state from the prior, the forcing's
# contribution over each interval from the process error, and each
# observation's errors from its own measure. It is the truth the answers
# below are marked against, drawn from the same laws they assume, so that
# each is asked a fair question.

# %%
truth = problem.simulate(prior, rng=rng)
data = truth.data
print(truth)
print(
    "data at each time:",
    ", ".join(
        str(problem.forward_problems[k].data_space.dim) for k in range(len(times))
    ),
)

# %% [markdown]
# ## The record as one inverse problem
#
# `problem.batch_problem(constraint="weak")` poses the whole record as one
# forward problem. The unknowns are the initial state and what the
# forcing added over every interval, $(x_0, w_1, \dots, w_n)$, on a direct
# sum; the forward operator runs the trajectory, $x_k = \Phi x_{k-1} +
# w_k$, and observes each state; and the data are every observation's at
# once. `problem.batch_prior(prior, constraint="weak")` is the prior on
# that unknown, the product of the prior on the initial state and the
# process error of each interval. That is a linear forward problem with a
# Gaussian prior, and `LinearGaussianInversion` gives its posterior
# exactly: the law of the whole trajectory given the whole record.
#
# The strong constraint, `constraint="strong"`, takes the system as exact:
# the unknown is the initial state alone, and the forcing is ignored.
# It is cheaper, and where the forcing matters it claims far more
# certainty than the data give; example 44 measures by how much.
#
# The batch problem has some four hundred data, and its normal equations
# are solved by a factorization rather than by conjugate gradients, the
# default. Every use of the posterior covariance below is a solve, and a
# factorization makes each of them a back-substitution. The trajectory
# operator reads the batch unknown as the state at the start and at each
# observation time.

# %%
started = time.perf_counter()
inversion = LinearGaussianInversion(
    problem.batch_problem(constraint="weak"),
    problem.batch_prior(prior, constraint="weak"),
    solver=CholeskySolver(),
)
batch = inversion(data)
trajectory = problem.trajectory_operator(constraint="weak", include_start=True)
print(
    f"the batch problem: {inversion.forward_problem.model_space.dim} unknowns, "
    f"{inversion.forward_problem.data_space.dim} data, solved in "
    f"{time.perf_counter() - started:.1f} s"
)

# %% [markdown]
# ## The Kalman filter
#
# The filter takes the record in time order. It alternates a forecast,
# which carries the law of the state to the next observation time, with
# an analysis, which conditions it on the data there:
#
# $$P_f = \Phi P_a \Phi^* + Q, \qquad
#   m_a = m_f + K (d - H m_f), \quad P_a = (I - K H) P_f, \quad
#   K = P_f H^* S^{-1}, \quad S = H P_f H^* + R .$$
#
# Every analysis is the library's linear Gaussian inversion: the forecast
# is the prior, the observation the forward problem, and the analysis the
# posterior. $S$ is its normal operator, on the data space, and $K$ its
# Kalman operator.
#
# **The covariance representation has no default.** Written out lazily the
# two steps nest: applying $P_a$ applies $P_f$, which applies the $P_a$
# before it between a propagator and its adjoint, and so on back to the
# prior. How the covariance is held between steps trades cost against
# exactness in a way that depends on the problem, so the filter asks:
#
# * `ExactCovariance()` keeps the history of the steps and applies it when
#   asked. Nothing is paid at a forecast, and every later use pays for the
#   whole history again, the cost at least doubling with each observation
#   (doubling with a factorization, multiplying by more with an iterative
#   solver): it is for a record of a few observations;
# * `DenseCovariance()` assembles a matrix after every step, at $2n$
#   propagations for a forecast and $n$ solves for an analysis, with $n$
#   the dimension of the state: exact, and for a state small enough to
#   hold $n^2$ numbers;
# * `LowRankCovariance(background, rank=r)` holds a fixed background plus a
#   departure of rank $r$, at $r$ propagations for a forecast when the
#   background is stationary; it gives up exactness, and in a known
#   direction (below).
#
# This state has 338 numbers, a matrix of them is nothing, and the dense
# representation is exact, so it is the one to choose.
#
# **The solver is set here too, because the default is a poor choice for
# this problem.** The default solves each analysis by conjugate gradients
# with nothing assembled, which is what scales to many data. But the
# dense representation makes 338 solves with each analysis's $S$, one for
# each direction of the state. A factorization assembles $S$ once, at one
# application for each datum, and turns every one of those solves into a
# back-substitution: on this problem the filter runs about four times
# faster with it. So the filter is given `CholeskySolver()`, which is the
# solver of every observation that carries none, the readings.
#
# The survey carries a factorization of its own, and at three hundred data
# that is right for it too: assembling its $S$ costs three hundred
# applications, and solving 338 times by conjugate gradients would cost
# several times that. A survey of a hundred thousand points could not
# have its $S$ assembled at all. It would carry conjugate gradients
# instead, perhaps with a preconditioner, and its entry is the only thing
# that would change: the readings would keep the filter's factorization.

# %%
started = time.perf_counter()
kalman = KalmanFilter(
    problem, prior, covariance=DenseCovariance(), solver=CholeskySolver()
)
filtered = kalman(data)
print(f"filtered in {time.perf_counter() - started:.1f} s: {filtered}")
print("its log evidence, not asked for:", filtered.log_evidence)

# %% [markdown]
# The result holds the forecast and the analysis at every observation
# time. Called with `output_times=`, a filter also gives the law at other
# times, each a forecast from the last analysis before it, made and held
# as the representation holds every law. The last analysis is conditioned
# on the whole record, and so is the batch posterior's state at the last
# time: the two are one law.

# %%
# Covariances are compared along directions drawn from the stationary law,
# which are smooth: a variance along each, relative to the reference's.
probes = [stationary.sample(rng=rng) for _ in range(10)]


def gaps(law, reference):
    """How far a law on the state is from a reference law: the expectation,
    relative to the reference's norm, and the variance along each probe,
    relative to the reference's, at worst."""
    mean = state_space.norm(
        state_space.subtract(law.expectation, reference.expectation)
    ) / state_space.norm(reference.expectation)
    variance = max(
        abs(law.directional_variance(u) / reference.directional_variance(u) - 1.0)
        for u in probes
    )
    return mean, variance


def at_time(index):
    """The batch posterior's law of the state at one time of the trajectory."""
    return batch.push_forward(trajectory.codomain.projection(index) @ trajectory)


mean_gap, covariance_gap = gaps(filtered.analyses[-1], at_time(len(times)))
print(
    "the filter's last analysis against the batch posterior at t = 6:\n"
    f"   expectation {mean_gap:.1e} of its norm, variances {covariance_gap:.1e}"
    " of their size"
)

# %% [markdown]
# ## The Kalman smoother
#
# The filter's answer at a time knows the data up to that time and no
# later. The smoother runs the filter forward and then back through the
# record, and returns the law of the whole trajectory given all of it.
# It runs back in the adjoint form of Bryson and Frazier, which inverts
# nothing but the $S$ of each analysis the filter already solved with: the
# better-known form of Rauch, Tung and Striebel needs the inverse of each
# forecast covariance, and a trace-class covariance on a function space
# has no bounded inverse.
#
# The answer is a `SmoothedTrajectory`, a Gaussian measure on one copy of
# the state space for each time, held as its marginals. It is the batch
# posterior pushed to the trajectory, reached one observation at a time.
#
# **The evidence is asked for here, and only here.** The log evidence of
# the record, $\log p(d)$, is a sum of one term for each observation, each
# needing the log-determinant of its $S$, which costs more than the
# analysis itself where nothing is assembled. So no filter computes it
# unless given `evidence=`, as the filter above was not. Given it, the
# value is an `Estimate`, since a log-determinant may be estimated by
# sampling. On data spaces as small as these each is computed from the
# matrix of $S$, whatever the solver, and its standard error is zero.

# %%
started = time.perf_counter()
smoothed = KalmanSmoother(
    problem,
    prior,
    covariance=DenseCovariance(),
    solver=CholeskySolver(),
    evidence=True,
    include_start=True,
)(data)
print(f"smoothed in {time.perf_counter() - started:.1f} s: {smoothed}")

states = batch.push_forward(trajectory).expectation
worst_mean = max(
    state_space.norm(state_space.subtract(marginal.expectation, state))
    / state_space.norm(state)
    for marginal, state in zip(smoothed.marginals, states)
)
_, start_gap = gaps(smoothed.marginals[0], at_time(0))
batch_evidence = inversion.log_evidence(data)
print("the smoother against the batch posterior:")
print(f"   expectation at every time, at worst {worst_mean:.1e} of its norm")
print(f"   variances at the start {start_gap:.1e} of their size")
print(
    f"   log evidence {smoothed.log_evidence.value:.6f} "
    f"(standard error {smoothed.log_evidence.standard_error:g}), "
    f"batch {batch_evidence.value:.6f}"
)

# %% [markdown]
# ## Three answers at two places
#
# The figure follows the displacement at a station and at a point in the
# southern hemisphere, far from every station. The dashed lines bound the
# forecast of the prior, with no data at all; the orange band is the
# filter, its forecast widening between observations and narrowing at
# each; the blue bars are the smoother, at the start and at each
# observation time, and the open circles about them are the batch
# posterior's expectation. Bands and bars are two standard deviations
# either side.

# %%
places = [stations[0], (-50.0, 120.0)]
at_places = displacement_space.point_evaluation_operator(places) @ displacement


def summary(law):
    """Expectation and standard deviation of the displacement at the places."""
    seen = law.push_forward(at_places)
    return np.array(seen.expectation), np.sqrt(
        np.diag(seen.covariance.matrix(form="components"))
    )


# The filter's laws in time order. Between observations, the forecast from
# the analysis before, made by the problem and left as an operator, since
# only two of its values are read; at each observation, the filter's own
# forecast and then its analysis.
fine = np.linspace(0.0, 6.5, 66)
analyses = [prior, *filtered.analyses]
starts = [0.0, *times]
sequence = []
for index, moment in enumerate([*times, np.inf]):
    law, earlier = analyses[index], starts[index]
    sequence += [(earlier, law)] if index == 0 else []
    sequence += [
        (t, problem.forecast(law, t, earlier)) for t in fine if earlier < t < moment
    ]
    if index < len(times):
        sequence += [
            (moment, filtered.forecasts[index]),
            (moment, filtered.analyses[index]),
        ]
filter_times = np.array([moment for moment, _ in sequence])
filter_means, filter_sds = map(np.array, zip(*(summary(law) for _, law in sequence)))
prior_means, prior_sds = map(
    np.array, zip(*(summary(problem.forecast(prior, t, 0.0)) for t in fine))
)
all_times = np.array(smoothed.times)
smooth_means, smooth_sds = map(
    np.array, zip(*(summary(marginal) for marginal in smoothed.marginals))
)
read = BlockDiagonalLinearOperator([at_places] * len(all_times)) @ trajectory
seen = batch.push_forward(read)
batch_means = np.array(seen.expectation)
batch_sds = np.sqrt(np.diag(seen.covariance.matrix(form="components"))).reshape(
    batch_means.shape
)
actual = np.array(
    [at_places(truth.initial_state)] + [at_places(state) for state in truth.states]
)
station_times = np.array([moment for moment in times if moment != SURVEY_TIME])
station_data = np.array(
    [datum[0] for moment, datum in zip(times, data) if moment != SURVEY_TIME]
)

figure, axes = plt.subplots(
    2, 1, figsize=(10.0, 6.5), sharex=True, layout="constrained"
)
titles = ("at a station", "far from every station")
for place, (ax, title) in enumerate(zip(axes, titles)):
    for sign in (-1.0, 1.0):
        ax.plot(
            fine,
            prior_means[:, place] + sign * 2 * prior_sds[:, place],
            color="0.45",
            lw=1.0,
            ls="--",
            label="forecast of the prior, no data" if sign > 0 else None,
        )
    ax.fill_between(
        filter_times,
        filter_means[:, place] - 2 * filter_sds[:, place],
        filter_means[:, place] + 2 * filter_sds[:, place],
        color="C1",
        alpha=0.3,
        lw=0,
        label="filter",
    )
    ax.errorbar(
        all_times,
        smooth_means[:, place],
        yerr=2 * smooth_sds[:, place],
        fmt="s",
        color="C0",
        ms=3,
        elinewidth=2.5,
        capsize=3,
        label="smoother",
    )
    ax.plot(
        all_times,
        batch_means[:, place],
        "o",
        color="C0",
        mfc="none",
        ms=9,
        label="batch posterior",
    )
    ax.plot(all_times, actual[:, place], "k_", ms=12, mew=2, label="truth")
    ax.axvline(SURVEY_TIME, color="0.4", lw=0.8, ls=":")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("displacement")
axes[0].errorbar(
    station_times,
    station_data,
    yerr=2 * SIGMA,
    fmt="x",
    color="C3",
    ms=5,
    label="data",
)
figure.legend(
    *axes[0].get_legend_handles_labels(),
    fontsize=8,
    ncols=6,
    loc="outside lower center",
)
axes[1].annotate(
    "the survey",
    (SURVEY_TIME, 0.0),
    xycoords=("data", "axes fraction"),
    xytext=(4, 4),
    textcoords="offset points",
    fontsize=8,
)
axes[1].set_xlabel("time")
figure.suptitle("The displacement at two places: forecast, filter, smoother and batch")

print(
    "the batch posterior against the smoother at both places and every time:"
    f" expectation {np.abs(batch_means - smooth_means).max():.1e},"
    f" standard deviation {np.abs(batch_sds - smooth_sds).max():.1e}"
)
print("the standard deviation far from every station:")
print("   time   filtered   smoothed")
for index, moment in enumerate(all_times):
    law = prior if index == 0 else filtered.analyses[index - 1]
    print(f"   {moment:4.2f}   {summary(law)[1][1]:8.3f}   {smooth_sds[index, 1]:8.3f}")

# %% [markdown]
# At the station the filter's band pinches to the size of the data's
# error at every reading and opens between them. Far away it still
# grows, from 0.30 to 0.53 by $t = 3$, as the forcing acts, but the
# readings keep it much narrower than the forecast with no data, whose
# standard deviation is 0.78 by then: the waves that pass the stations
# have passed there too. The survey brings it to 0.07;
# then the forcing widens it again, and after the last reading it goes on
# widening toward the forecast's. The smoother narrows both, and at the
# far point most in the time before the survey, to 0.29 at $t = 3$ where
# the filter has 0.53: the survey's data constrain the field at
# $t = 3.25$, and the wave equation carries that knowledge back to earlier
# times, the waves the survey saw having been elsewhere before. At the
# last time the two agree, since the filter's last analysis already has
# every datum. At every time the smoother and the batch posterior are one
# answer.
#
# The maps show the same over the whole sphere at $t = 2$, a unit and a
# quarter of time before the survey.

# %%
MOMENT = 4
moment = all_times[MOMENT]
grid = [
    (90.0 - np.degrees(theta), np.degrees(phi))
    for theta in displacement_space.colatitudes
    for phi in displacement_space.longitudes
]


def deviation_map(law):
    """The standard deviation of the displacement on the grid, as a field."""
    values = deviation_at(law, grid).reshape(displacement_space.grid_shape)
    return displacement_space.from_grid_values(values)


_, axes = plotting.subplots(displacement_space, rows=2, columns=2, figsize=(12.0, 6.5))
limit = 2.5
panels = [
    (axes[0, 0], truth.states[MOMENT - 1][0], "the truth", True),
    (
        axes[0, 1],
        smoothed.marginals[MOMENT].expectation[0],
        "smoothed expectation",
        True,
    ),
    (axes[1, 0], deviation_map(filtered.analyses[MOMENT - 1]), "filtered sd", False),
    (axes[1, 1], deviation_map(smoothed.marginals[MOMENT]), "smoothed sd", False),
]
for ax, field, title, signed in panels:
    _, image = plotting.plot(
        displacement_space,
        field,
        ax=ax,
        symmetric=signed,
        cmap="RdBu_r" if signed else "magma",
        vmin=-limit if signed else 0.0,
        vmax=limit if signed else 1.0,
        shading="gouraud",
        colorbar=True,
        title=title,
    )
    plotting.plot_points(displacement_space, stations, ax=ax, size=18, color="white")
plt.gcf().suptitle(f"The displacement at t = {moment:g}, before the survey")

# %% [markdown]
# The filter knows the north, where the stations are, and little of the
# south. The smoother has the survey as well, carried back a unit and a
# quarter of time, and its expectation follows the truth over most of the
# sphere.

# %% [markdown]
# ## Holding the covariance to a rank
#
# The dense representation is exact and holds $n^2$ numbers. A field on a
# realistic grid has millions, and its covariance cannot be held. The
# low-rank representation holds instead a fixed background $B$ and a
# departure of rank at most $r$, $P = B + U S U^*$, which costs $r$
# propagations a forecast.
#
# Truncating the covariance itself fails on a function space. Every
# forecast adds the process error's covariance $Q$, which is trace class
# and of infinite rank, and cutting it to a rank removes the noise of the
# short scales: the filter becomes certain of exactly what the data say
# least about. With the stationary covariance as the background,
# $\Phi B \Phi^* + Q = B$ over every interval, so a forecast carries $B$
# exactly and only the departure moves. The departure is then a reduction
# of variance throughout, provided the prior's covariance is no larger
# than the background, as $0.09\,B$ is; and what a truncation drops is part
# of a reduction, so the uncertainty held is never smaller than the exact
# one. The claim that the background is stationary is the caller's, made
# with `stationary=True`, and `testing.check_stationary_measure` checks
# it. Without the claim a forecast costs several times more, and nothing
# is guaranteed.

# %%
report = check_stationary_measure(problem, stationary, 0.5, 0.0, rng=rng)
print(f"stationarity of the background over half a unit: defect {report.worst:.1e}")
exact = deviation_at(filtered.analyses[-1], grid)
print("the last analysis, its standard deviation against the exact one:")
for rank in (10, 40):
    started = time.perf_counter()
    held = KalmanFilter(
        problem,
        prior,
        covariance=LowRankCovariance(
            stationary, rank=rank, stationary=True, rng=np.random.default_rng(2)
        ),
        solver=CholeskySolver(),
    )(data)
    elapsed = time.perf_counter() - started
    deviation = deviation_at(held.analyses[-1], grid)
    excess = deviation - exact
    print(
        f"   rank {rank:3d}: above it by {excess.min():.3f} to {excess.max():.3f},"
        f" at most {(deviation / exact).max():.1f} times it, in {elapsed:.1f} s"
    )
print(f"   (the exact one is between {exact.min():.3f} and {exact.max():.3f})")

# %% [markdown]
# Neither rank understates the uncertainty anywhere. Ten directions are
# few for what the readings and the survey have said about the state,
# and at rank 10 the excess is large everywhere; at rank 40 it is 0.03 to
# 0.14. Measured against the exact value, both overstate most beside the
# stations, where the data have made the exact standard deviation small:
# there rank 10 holds twelve times it and rank 40 nearly four, since what
# a truncation drops is part of what the data took away. Each runs in a
# fraction of the dense filter's time. That is the trade the low-rank
# representation offers: exactness given up for cost, with the error on
# the side of caution. On a state of millions, over a record of more than
# a few observations, it is the one of the three that can run at all.

# %% [markdown]
# ## What the record says
#
# A system, its process error and a list of observations make an
# assimilation problem; a prior on the initial state makes it answerable.
# The batch posterior answers it whole, and on a linear problem with
# Gaussian measures it is the reference. The Kalman filter gives at each
# time the law of the state given the data so far, which at the last time
# is the batch posterior's; the smoother reaches the whole of the batch
# posterior; and neither inverts anything but the system of an analysis.
# The covariance representation is the filter's cost knob and has no
# default, because the choice is between exactness, memory and
# propagations, and only the problem can decide it. The solver of an
# analysis belongs to its observation. The evidence is computed when it
# is asked for.
#
# Everything here leaned on linearity: the forecast of a Gaussian is a
# Gaussian, and the Kalman operator conditions it exactly. Tutorial 17
# takes the evolution nonlinear, where neither holds, and the state is
# carried by an ensemble instead.

# %%
plotting.show()
