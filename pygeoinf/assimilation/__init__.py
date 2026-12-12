"""
Sequential inference on dynamical systems: a state that evolves in time,
observed at a sequence of times.

The package poses the problem; what answers it is built from the rest of the
library. A system says how a state is carried from one time to a later one
(:mod:`.systems`): a :class:`DynamicalSystem` by its propagator alone, a
:class:`DrivenSystem` by an evolution that also takes an input, which is how
whatever is not known about the evolution enters. An
:class:`AssimilationProblem` (:mod:`.problem`) joins a system to the
uncertainty of its inputs and to observations of its state, given as a list:
each a time and an ordinary forward problem, and with them, where one is
wanted, the solver of that observation's analysis::

    system = DampedWave(space, damping=0.3, wave_speed=1.0, mass=1.0, noise=q)
    problem = system.assimilation_problem(
        [(0.5, stations), (1.0, stations), (1.5, survey, survey_solver)]
    )
    problem = problem.with_observation(2.0, stations)   # a new problem

    forecast = problem.forecast(prior, t, 0.0)       # the law of the state at t
    truth = problem.simulate(prior, rng=rng)         # a trajectory and its data

    batch = problem.batch_problem(constraint="weak")
    prior_on_all = problem.batch_prior(prior, constraint="weak")
    posterior = LinearGaussianInversion(batch, prior_on_all)(truth.data)

Time is continuous and the observations are at discrete times, which need
not be evenly spaced: a propagator runs between any two times. The batch
problem poses the whole record as one inverse problem, for the estimators in
:mod:`pygeoinf.inference`; in the linear case with Gaussian measures its
posterior is exact, and it is the answer any sequential method on the same
problem is held to.

For a linear problem with Gaussian measures the sequential answer is exact
too (:mod:`.kalman`). A :class:`KalmanFilter` gives the law of the state at
each observation time given the data up to it; a :class:`KalmanSmoother`
gives the law of the whole trajectory given all of the data, which is the
batch posterior reached step by step::

    kalman = KalmanFilter(problem, prior, covariance=DenseCovariance())
    result = kalman(truth.data)                  # forecasts and analyses
    smoothed = KalmanSmoother(problem, prior, covariance=DenseCovariance())(
        truth.data
    )

**Every analysis is a linear Gaussian inversion.** The forecast is the
prior, the observation the forward problem, and the analysis the posterior
of :class:`~pygeoinf.inference.gaussian.LinearGaussianInversion`, matrix-free
as it is there: the normal operator ``S = H P_f H* + R`` on the data space
is applied and never assembled, and solved by conjugate gradients unless a
solver is given. The solver is the observation's own where the problem's
list gives it one, and otherwise the filter's ``solver=``: a direct solver
for a few data, a preconditioned one for many, a callable that is handed
the operator to be solved with and returns either. ``ModelSpace(...)``
around one solves on the state space instead, for a small state under many
data, and is taken where the forecast covariance has an inverse to give: by
the Kalman and extended filters under a :class:`DenseCovariance`, and by the
particle filter's optimal proposal where its noise and the error carry
precisions. The extended filter makes its analysis this way with the
observation linearized, and the particle filter's optimal proposal with the
noise in place of the forecast. An ensemble filter solves with the same
``S``, formed from the data its members predict with no adjoint of the
observation taken, and under a localization its analysis is the inversion
with the tapered covariance.

**What the default solve gives.** Conjugate gradients stop at a relative
tolerance on each solve, ``1e-8`` unless the solver given says otherwise,
and what an analysis then agrees with, the batch posterior for one, it
agrees with to that tolerance times a factor the conditioning of ``S``
sets: some hundreds in an ordinary problem. A factorization agrees to
rounding. Data in units many orders of magnitude apart, or errors that span
many orders, condition ``S`` badly in the data space's inner product, and
conjugate gradients then stop at their cap of iterations with a
``ConvergenceError``: such a problem calls for a preconditioner or a
factorization.

**A singular ``S`` is not looked for.** Nothing is assembled that would
show one, and what it does depends on the solver. A factorization raises
its own error, or returns without one. Conjugate gradients solve a system
that is consistent, and on one that is not may return a wrong answer or
fail to converge. The filter cannot tell which has happened. ``S`` is
singular, or nearly, where exact data repeat one another, where the
forecast already holds a datum certain, and where an error is many orders
smaller than the forecast's spread of the data: these are the caller's to
avoid.

**The evidence is computed when it is asked for.** It needs a
log-determinant at every analysis, the expensive part where nothing is
assembled, so a filter computes none unless given ``evidence=``: ``True``,
or the keyword arguments of the inversion's ``log_evidence``. The result's
``log_evidence`` is then an :class:`~pygeoinf.numerics.randomized.Estimate`,
and otherwise None::

    kalman = KalmanFilter(
        problem, prior, covariance=DenseCovariance(), evidence=True
    )
    kalman(truth.data).log_evidence              # an Estimate

How the covariance is held between steps is asked of the caller and has no
default (:mod:`.covariance`): as the history of the steps that made it
(:class:`ExactCovariance`), as a matrix (:class:`DenseCovariance`), or as a
background plus a departure of low rank (:class:`LowRankCovariance`),
which never understates the uncertainty when the background is a stationary
measure of the system, or the free forecast of the prior
(:meth:`LowRankCovariance.free_forecast`), carried with the filter.

For a problem that is not linear there are two filters, and neither is
exact. An :class:`ExtendedKalmanFilter` (:mod:`.extended`) runs the Kalman
filter's two steps with each operator replaced by its linearization about
the expectation, so it needs the derivative of every evolution and
observation, and takes a covariance representation as the Kalman filter
does. An :class:`EnsembleKalmanFilter` (:mod:`.ensemble`) carries a set of
states, evolves each on its own, and moves them toward the data with the
Kalman operator of their own sample moments; it needs no derivative, and its
knob is the number of members::

    extended = ExtendedKalmanFilter(problem, prior, covariance=DenseCovariance())
    ensemble = EnsembleKalmanFilter(
        problem, prior, form="square_root", size=40, inflation=1.05, rng=rng
    )
    result = ensemble(data)                      # its laws are ensembles
    result.analyses[-1].members

Its two forms are the stochastic one, with perturbed observations, and the
square-root one, the ensemble transform; a small ensemble is helped by
inflation, and by a :class:`Localization`, which tapers the ensemble's
covariance with a correlation function. The laws it returns are
:class:`EnsembleMeasure` objects, and the evidence it reports, when asked,
is an estimate from the Gaussian approximation of each forecast.

A :class:`ParticleFilter` (:mod:`.particle`) carries a set of states too,
and leaves them where the system took them: an analysis gives each a weight,
the likelihood of the data given that state, and the weighted states stand
for the law of the state given the data whatever its shape, with several
modes if it has them::

    particle = ParticleFilter(problem, prior, size=1000, rng=rng)
    result = particle(data)                      # its laws are weighted ensembles
    analysis = result.analyses[-1]
    analysis.members, analysis.weights, analysis.effective_sample_size

It resamples when the weights have concentrated, and its evidence, when
asked for, is an estimate, unbiased for the evidence itself unless an
analysis is taken through a ladder. Its limit is the number
of data: the weights of one analysis collapse onto a single state unless the
number of states grows exponentially with the effective dimension of the
data, so it is a method for a few data at a time, and the ensemble Kalman
filter is the one for many. Where the noise is Gaussian and added to the
state and the observation linear, ``proposal="optimal"`` moves each state
toward the data before it is weighed; and a :class:`TemperedAnalysis` takes
an analysis through a ladder of powers of the likelihood, with the moves of
:mod:`pygeoinf.sampling` between its rungs, which is exact for a Gaussian
forecast and an approximation, in the analysis and in the evidence, for any
other.

Where the unknowns are bounded and have no probabilities, the answer is a
set. A :class:`SetMembershipFilter` (:mod:`.set_membership`) takes a linear
problem whose initial state, inputs and observation errors each lie in a
ball or an ellipsoid, and gives at each time an ellipsoid that contains the
state whenever those bounds hold::

    problem = AssimilationProblem(system, observations, process_error=input_ball)
    membership = SetMembershipFilter(problem, initial_ball, criterion="trace")
    result = membership(data)                    # its answers are ellipsoids
    result.analyses[-1].contains(state), result.levels

A forecast is the image of the set under the propagator, and the smallest
ellipsoid of a family about its sum with the input's; an analysis is the
smallest ellipsoid of a family about the states of the forecast set that fit
the data, from :class:`~pygeoinf.geometry.feasible.FeasiblePropertySet`.
Each is an outer bound, so the sets are conservative, and they are not
credible sets: there is no evidence, and data that no state within the
bounds can have produced are refused with an :class:`InconsistentDataError`.
It holds matrices on the state space, and is for small ones.

An ensemble asks of a system only that, given a state, it give the next
(:mod:`.kernels`). ``problem.kernel(t, s)`` is that view of any system, a
:class:`MarkovKernel`, and a :class:`StochasticSystem` is a system that
offers nothing else: a simulator that draws its own noise.

:mod:`.models` has stochastic systems solved exactly on symmetric spaces:
:class:`DampedDiffusion` and :class:`DampedWave` on any of them, and
:class:`DampedAdvection`, a field carried around a circle; each with its
propagator, the law of its noise over an interval, and its stationary
measure. :class:`Lorenz96` (:mod:`.lorenz`) is the standard nonlinear test
bed, on a Euclidean space, with its tangent-linear and adjoint models.
:func:`pygeoinf.testing.check_propagator` and
:func:`pygeoinf.testing.check_stationary_measure` verify a system's
composition rule and a measure's invariance under the forecast.
"""

from .covariance import (
    BackgroundPlusLowRank,
    CovarianceRepresentation,
    DenseCovariance,
    ExactCovariance,
    LowRankCovariance,
)
from .ensemble import (
    EnsembleFilterResult,
    EnsembleKalmanFilter,
    EnsembleMeasure,
    Localization,
)
from .extended import ExtendedKalmanFilter
from .kalman import (
    Filter,
    FilterResult,
    FilterState,
    KalmanFilter,
    KalmanSmoother,
    SmoothedTrajectory,
)
from .kernels import MarkovKernel, StochasticSystem
from .lorenz import Lorenz96
from .models import DampedAdvection, DampedDiffusion, DampedWave
from .particle import ParticleFilter, ParticleFilterResult, TemperedAnalysis
from .problem import AssimilationProblem, SimulatedTrajectory
from .set_membership import (
    InconsistentDataError,
    SetMembershipFilter,
    SetMembershipResult,
    SetMembershipState,
)
from .systems import (
    AdditiveDrivenSystem,
    AutonomousSystem,
    DrivenSystem,
    DynamicalSystem,
    LinearAutonomousSystem,
    LinearDynamicalSystem,
)

__all__ = [
    "AdditiveDrivenSystem",
    "AssimilationProblem",
    "AutonomousSystem",
    "BackgroundPlusLowRank",
    "CovarianceRepresentation",
    "DampedAdvection",
    "DampedDiffusion",
    "DampedWave",
    "DenseCovariance",
    "DrivenSystem",
    "DynamicalSystem",
    "EnsembleFilterResult",
    "EnsembleKalmanFilter",
    "EnsembleMeasure",
    "ExactCovariance",
    "ExtendedKalmanFilter",
    "Filter",
    "FilterResult",
    "FilterState",
    "InconsistentDataError",
    "KalmanFilter",
    "KalmanSmoother",
    "LinearAutonomousSystem",
    "LinearDynamicalSystem",
    "Localization",
    "Lorenz96",
    "LowRankCovariance",
    "MarkovKernel",
    "ParticleFilter",
    "ParticleFilterResult",
    "SetMembershipFilter",
    "SetMembershipResult",
    "SetMembershipState",
    "SimulatedTrajectory",
    "SmoothedTrajectory",
    "StochasticSystem",
    "TemperedAnalysis",
]
