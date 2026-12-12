"""The Kalman filter and smoother, against the batch posterior they must equal.

A linear problem with Gaussian measures has one answer, and three routes to
it here that share no code: the weak-constraint batch posterior from the
library's estimator, the Kalman recursion written out on matrices, and the
filter and smoother under test. The small system lives on a state space with
a dense Gram matrix, where an adjoint is not a transpose and a recursion
written with transposes gets a different answer; the damped wave and the
damped diffusion put the same code on function spaces.

Each covariance representation is held to what its docstring says of it:
exactness where it claims it, its cost counted in propagator applications,
and for the low-rank one that the covariance it holds is never smaller than
the exact one, with a plain truncation as the control that is.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import eigh, expm, solve_continuous_lyapunov
from scipy.stats import norm

import pygeoinf as gi
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    BackgroundPlusLowRank,
    DampedDiffusion,
    DenseCovariance,
    DrivenSystem,
    DynamicalSystem,
    ExactCovariance,
    Filter,
    FilterResult,
    FilterState,
    KalmanFilter,
    KalmanSmoother,
    LinearAutonomousSystem,
    LowRankCovariance,
    SmoothedTrajectory,
)
from pygeoinf.geometry import Ball
from pygeoinf.inference import ForwardProblem, LinearForwardProblem, MeasureEstimator
from pygeoinf.numerics.normal import NormalOperator
from pygeoinf.numerics.randomized import Estimate
from pygeoinf.symmetric_space import circle
from pygeoinf.testing import check_measure, check_operator, check_traits
from pygeoinf.traits import Traits

from .conftest import make_dense_metric_space, spd_matrix
from .doubles import Opaque, OpaqueSpace
from .test_assimilation import (
    ManyData,
    Setting,
    component_covariance,
    filter_reference,
    gaussian,
    gram_of,
)
from .test_assimilation_models import coefficient, coefficient_covariance, make_wave

#: Every analysis solved by a factorization of its normal operator, so that
#: a filter agrees with a reference to rounding and not to the tolerance of
#: an iterative solver. The default, which assembles nothing, is held to its
#: own tolerance in ``TestTheMatrixFreeDefault``.
DIRECT = {"solver": gi.CholeskySolver()}
#: The same, with the evidence asked for.
EXACT = {**DIRECT, "evidence": True}


class Record(Setting):
    """The small system of the first test module, observed five times at
    uneven intervals, each time by another pair of readings with another
    error covariance."""

    times = (0.5, 1.3, 1.6, 2.4, 2.5)

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(12)
        space, data_space = self.space, self.data_space
        self.observe = [rng.standard_normal((2, 3)) for _ in self.times]
        self.error_covariances = [
            0.03 * spd_matrix(rng, 2, shift=1.0) for _ in self.times
        ]
        self.errors = [
            gi.GaussianMeasure.from_covariance_matrix(
                data_space, matrix, form="galerkin"
            )
            for matrix in self.error_covariances
        ]
        self.operators = [
            LinearOperator.from_matrix(space, data_space, matrix, form="components")
            for matrix in self.observe
        ]
        self.observations = [
            (time, LinearForwardProblem(operator, error=error))
            for time, operator, error in zip(self.times, self.operators, self.errors)
        ]
        self.problem = AssimilationProblem(
            self.system,
            self.observations,
            process_error=self.process_error,
            start=self.start,
        )
        self.truth = self.problem.simulate(self.prior, rng=rng)


def galerkin(measure):
    """The Galerkin matrix of a covariance: symmetric, and the form in which
    one operator being no smaller than another is read from eigenvalues."""
    matrix = measure.covariance.matrix(form="galerkin")
    return 0.5 * (matrix + matrix.T)


def relative(first, second):
    """The size of the difference of two arrays, relative to the larger."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    scale = max(np.linalg.norm(first), np.linalg.norm(second))
    return 0.0 if scale == 0.0 else np.linalg.norm(first - second) / scale


def smallest(first, second):
    """The smallest eigenvalue of the difference of two covariances."""
    return np.linalg.eigvalsh(galerkin(first) - galerkin(second)).min()


def batch(problem, prior, data, *, include_start=False):
    """The weak-constraint batch posterior, and the same pushed to the
    trajectory: the answer every sequential method is held to."""
    inversion = gi.LinearGaussianInversion(
        problem.batch_problem(constraint="weak"),
        problem.batch_prior(prior, constraint="weak"),
        solver=gi.CholeskySolver(),
    )
    trajectory = problem.trajectory_operator(
        constraint="weak", include_start=include_start
    )
    return inversion, inversion(data).push_forward(trajectory)


def block(matrix, first, second, size):
    return matrix[
        first * size : (first + 1) * size, second * size : (second + 1) * size
    ]


class CountingSystem(LinearAutonomousSystem):
    """A system that counts every application of a propagator or of its
    adjoint."""

    def __init__(self, model):
        super().__init__(model.state_space)
        self.model = model
        self.count = 0

    def _propagator(self, duration):
        inner, space = self.model.propagator(duration), self.state_space

        def value(x):
            self.count += 1
            return inner(x)

        def adjoint(y):
            self.count += 1
            return inner.adjoint(y)

        return LinearOperator.from_callables(space, space, value, adjoint=adjoint)


REPRESENTATIONS = {
    "exact": lambda setting: ExactCovariance(),
    "dense": lambda setting: DenseCovariance(),
    # At the state's own dimension nothing is truncated.
    "low rank, stationary": lambda setting: LowRankCovariance(
        setting.stationary, rank=setting.space.dim, stationary=True
    ),
    "low rank, fixed": lambda setting: LowRankCovariance(
        setting.stationary,
        rank=setting.space.dim,
        rng=np.random.default_rng(5),
    ),
}


@pytest.fixture(scope="module")
def record():
    return Record()


@pytest.fixture(scope="module", params=list(REPRESENTATIONS))
def representation(request, record):
    return REPRESENTATIONS[request.param](record)


# --------------------------------------------------------------------------- #
#                 The small system on a dense metric: the filter              #
# --------------------------------------------------------------------------- #


class TestTheFilterAgainstTheBatchPosterior:
    def test_the_last_analysis_is_the_batch_posterior_at_the_last_state(
        self, record, representation
    ):
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=representation, **EXACT)(data)
        _, reference = batch(problem, prior, data)
        last = reference.marginal(len(data) - 1)
        analysis = result.analyses[-1]
        assert np.allclose(analysis.expectation, last.expectation, atol=1e-11)
        assert np.allclose(
            component_covariance(analysis), component_covariance(last), atol=1e-11
        )

    def test_the_evidence_is_the_batch_evidence(self, record, representation):
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=representation, **EXACT)(data)
        inversion, _ = batch(problem, prior, data)
        assert result.log_evidence.value == pytest.approx(
            inversion.log_evidence(data).value, abs=1e-10
        )
        # With a factorization each increment is exact, and so is the total.
        increments = result.log_evidence_increments
        assert all(isinstance(increment, Estimate) for increment in increments)
        assert all(increment.standard_error == 0.0 for increment in increments)
        assert sum(increment.value for increment in increments) == pytest.approx(
            result.log_evidence.value, abs=1e-12
        )
        assert result.log_evidence.standard_error == 0.0

    def test_every_step_is_the_recursion_on_matrices(self, record, representation):
        """Forecast and analysis at each time, and each term of the
        evidence, against the recursion written with plain linear algebra on
        the covariances of the components."""
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=representation, **EXACT)(data)
        cycles = record.cycles(data)
        mean, covariance, evidence = record.prior_mean, record.prior_covariance, 0.0
        for index, cycle in enumerate(cycles):
            flow, noise = cycle[0], cycle[1]
            forecast = result.forecasts[index]
            assert np.allclose(forecast.expectation, flow @ mean, atol=1e-11)
            assert np.allclose(
                component_covariance(forecast),
                flow @ covariance @ flow.T + noise,
                atol=1e-11,
            )
            mean, covariance, step = filter_reference(mean, covariance, [cycle])
            analysis = result.analyses[index]
            assert np.allclose(analysis.expectation, mean, atol=1e-11)
            assert np.allclose(component_covariance(analysis), covariance, atol=1e-11)
            assert result.log_evidence_increments[index].value == pytest.approx(
                step, abs=1e-10
            )
            evidence += step
        assert result.log_evidence.value == pytest.approx(evidence, abs=1e-10)
        assert result.times == problem.times

    def test_a_recursion_with_transposes_is_another_answer(self, record):
        """The control for the metric. Read the operators' component
        matrices as if the basis were orthonormal, adjoints as transposes
        and a covariance operator as the covariance of the components, and
        the recursion lands somewhere else."""
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)(
            data
        )
        naive, _, _ = filter_reference(
            record.prior_mean,
            prior.covariance.matrix(form="components"),
            [
                (
                    flow,
                    record.process_error(1.0, 1.0 - duration).covariance.matrix(
                        form="components"
                    ),
                    observe,
                    error,
                    datum,
                )
                for (flow, _, observe, error, datum), duration in zip(
                    record.cycles(data), record.durations
                )
            ],
        )
        assert not np.allclose(result.analyses[-1].expectation, naive, atol=1e-3)

    def test_the_result_says_what_it_holds(self, record):
        kalman = KalmanFilter(
            record.problem, record.prior, covariance=DenseCovariance()
        )
        assert isinstance(kalman, Filter)
        assert kalman.problem is record.problem and kalman.prior is record.prior
        assert isinstance(kalman.covariance, DenseCovariance)
        assert kalman.solver is None and kalman.evidence is None
        result = kalman(record.truth.data)
        assert isinstance(result, FilterResult)
        assert len(result.forecasts) == len(result.analyses) == 5
        assert result.output_times == () and result.outputs == ()
        assert "5 observation times" in repr(result)
        assert "DenseCovariance" in repr(kalman)
        # No evidence unless it is asked for.
        assert result.log_evidence is None
        assert result.log_evidence_increments is None
        assert "no log evidence" in repr(result)
        asked = KalmanFilter(
            record.problem, record.prior, covariance=DenseCovariance(), evidence=True
        )
        assert asked.evidence == {}
        assert "log evidence -" in repr(asked(record.truth.data))
        options = {"method": "dense"}
        told = KalmanFilter(
            record.problem,
            record.prior,
            covariance=DenseCovariance(),
            evidence=options,
        )
        assert told.evidence == options and told.evidence is not options

    def test_another_solver_gives_the_same_answer(self, record):
        """Any solver a linear Gaussian inversion takes inverts the normal
        operator: an eigendecomposition here, a factory of one, and
        conjugate gradients to their tolerance."""
        problem, prior, data = record.problem, record.prior, record.truth.data
        reference = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        for solver, atol in (
            (gi.EigenSolver(), 1e-10),
            (gi.CGSolver(rtol=1e-12), 1e-8),
            (lambda normal: gi.LUSolver(), 1e-10),
        ):
            result = KalmanFilter(
                problem,
                prior,
                covariance=DenseCovariance(),
                solver=solver,
                evidence=True,
            )(data)
            assert np.allclose(
                result.analyses[-1].expectation,
                reference.analyses[-1].expectation,
                atol=atol,
            )
            assert result.log_evidence.value == pytest.approx(
                reference.log_evidence.value, abs=atol
            )
            smoothed = KalmanSmoother(
                problem, prior, covariance=ExactCovariance(), solver=solver
            )(data)
            assert np.allclose(
                component_covariance(smoothed.marginal(0)),
                component_covariance(
                    KalmanSmoother(
                        problem, prior, covariance=DenseCovariance(), **EXACT
                    )(data).marginal(0)
                ),
                atol=atol,
            )

    def test_a_data_space_with_a_dense_metric(self, record, rng):
        """The innovation's covariance, its inverse and its determinant are
        all taken in the data space's own inner product."""
        data_space = make_dense_metric_space(2)
        observations = []
        for index, time in enumerate(record.times):
            operator = LinearOperator.from_matrix(
                record.space,
                data_space,
                rng.standard_normal((2, 3)),
                form="components",
            )
            error = gaussian(data_space, 0.05 * (1 + index) * np.identity(2))
            observations.append((time, LinearForwardProblem(operator, error=error)))
        problem = AssimilationProblem(
            record.system,
            observations,
            process_error=record.process_error,
            start=record.start,
        )
        prior = record.prior
        data = problem.simulate(prior, rng=rng).data
        inversion, reference = batch(problem, prior, data)
        for build in (ExactCovariance, DenseCovariance):
            smoothed = KalmanSmoother(problem, prior, covariance=build(), **EXACT)(data)
            assert smoothed.log_evidence.value == pytest.approx(
                inversion.log_evidence(data).value, abs=1e-10
            )
            assert np.allclose(
                component_covariance(smoothed),
                component_covariance(reference),
                atol=1e-11,
            )
            for mine, theirs in zip(smoothed.expectation, reference.expectation):
                assert np.allclose(mine, theirs, atol=1e-11)

    def test_exact_data_condition_the_forecast(self, record):
        """An observation with no error is an exact constraint on the state
        at its time: to rounding with a factorization, and to the solver's
        tolerance without one."""
        observe = record.operators[0]
        problem = AssimilationProblem(
            record.system,
            [(0.9, LinearForwardProblem(observe))],
            process_error=record.process_error,
            start=record.start,
        )
        datum = np.array([0.3, -0.2])
        for build in (ExactCovariance, DenseCovariance):
            for options, atol in ((DIRECT, 1e-11), ({}, 1e-7)):
                result = KalmanFilter(
                    problem, record.prior, covariance=build(), **options
                )([datum])
                expected = result.forecasts[0].condition(
                    observe, datum, solver=gi.CholeskySolver(), definite=True
                )
                analysis = result.analyses[0]
                assert np.allclose(
                    analysis.expectation, expected.expectation, atol=atol
                )
                assert np.allclose(
                    component_covariance(analysis),
                    component_covariance(expected),
                    atol=atol,
                )
                assert np.allclose(observe(analysis.expectation), datum, atol=atol)
            # Exact data have no density under the forecast of them.
            with pytest.raises(ValueError, match="observations .0. have no error"):
                KalmanFilter(problem, record.prior, covariance=build(), evidence=True)
            with pytest.raises(ValueError, match="observations .0. have no error"):
                KalmanSmoother(problem, record.prior, covariance=build(), evidence=True)

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    @pytest.mark.parametrize("metric", ["euclidean", "dense"])
    def test_a_singular_system_is_the_solver_s_to_deal_with(
        self, record, build, metric
    ):
        """Two readings of one functional with no error: ``S`` is singular.
        Nothing is assembled to show it and nothing looks for it. A solver
        that takes a pseudo-inverse conditions on the one thing the readings
        say; a factorization of an ``S`` with a zero pivot raises what it
        raises."""
        space = record.space
        data_space = (
            record.data_space if metric == "euclidean" else make_dense_metric_space(2)
        )

        def run(operator, datum, solver, error=None, **options):
            problem = AssimilationProblem(
                record.system,
                [(0.9, LinearForwardProblem(operator, error=error), solver)],
                process_error=record.process_error,
                start=record.start,
            )
            return KalmanFilter(problem, record.prior, covariance=build(), **options)(
                [datum]
            )

        rng = np.random.default_rng(3)
        row = rng.standard_normal(3)
        single = LinearOperator.from_matrix(
            space, EuclideanSpace(1), row[None, :], form="components"
        )
        # The two readings as one functional seen through two vectors of
        # the data space: whatever its metric, they say one thing.
        lift = LinearOperator.from_vectors(
            data_space, [data_space.from_components(np.array([1.0, 3.0]))]
        )
        twice = lift @ single
        value = np.array([0.4])
        once = run(single, value, gi.CholeskySolver()).analyses[0]
        with np.errstate(divide="ignore"):
            both = run(twice, lift(value), gi.EigenSolver(rtol=1e-10)).analyses[0]
        assert np.allclose(both.expectation, once.expectation, atol=1e-9)
        assert np.allclose(
            component_covariance(both), component_covariance(once), atol=1e-9
        )
        # With an error the same readings are taken by any solver.
        error = gi.GaussianMeasure.from_covariance_matrix(
            data_space, data_space.gram_matrix(), form="galerkin"
        )
        for solver in (None, gi.CholeskySolver()):
            noisy = run(twice, lift(value), solver, error, evidence=True)
            assert np.isfinite(noisy.log_evidence.value)
        # A reading that senses nothing leaves a zero pivot, and the
        # factorization says so in its own words.
        blind = LinearOperator.from_matrix(
            space, data_space, np.zeros((2, 3)), form="components"
        )
        with pytest.raises(np.linalg.LinAlgError):
            run(blind, np.zeros(2), gi.CholeskySolver())

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_data_in_other_units_are_the_same_analysis(self, record, build):
        """Each reading in a unit of its own, sixteen orders of magnitude
        apart: the analysis is the same law, for exact data and for data
        with an error, whose evidence moves by the logarithm of the units."""
        units = np.array([1e-8, 1e8])
        datum = np.array([0.3, -0.2])
        for noisy in (False, True):
            results = []
            for scale in (np.ones(2), units):
                operator = LinearOperator.from_matrix(
                    record.space,
                    record.data_space,
                    scale[:, None] * record.observe[0],
                    form="components",
                )
                error = None
                if noisy:
                    error = gaussian(
                        record.data_space,
                        np.outer(scale, scale) * record.error_covariances[0],
                    )
                problem = AssimilationProblem(
                    record.system,
                    [(0.9, LinearForwardProblem(operator, error=error))],
                    process_error=record.process_error,
                    start=record.start,
                )
                options = EXACT if noisy else DIRECT
                results.append(
                    KalmanFilter(problem, record.prior, covariance=build(), **options)(
                        [scale * datum]
                    )
                )
            plain, scaled = results
            mine, theirs = scaled.analyses[0], plain.analyses[0]
            assert np.allclose(
                mine.expectation, theirs.expectation, rtol=1e-9, atol=0.0
            )
            covariance = component_covariance(theirs)
            assert np.allclose(
                component_covariance(mine),
                covariance,
                rtol=0.0,
                atol=1e-9 * np.abs(covariance).max(),
            )
            if noisy:
                shifted = scaled.log_evidence.value + np.log(units).sum()
                assert shifted == pytest.approx(plain.log_evidence.value, rel=1e-9)


# --------------------------------------------------------------------------- #
#                The small system on a dense metric: the smoother             #
# --------------------------------------------------------------------------- #


class TestTheSmootherAgainstTheBatchPosterior:
    @pytest.mark.parametrize("include_start", [False, True])
    def test_every_marginal_is_the_batch_posterior_at_that_state(
        self, record, representation, include_start
    ):
        problem, prior, data = record.problem, record.prior, record.truth.data
        smoother = KalmanSmoother(
            problem,
            prior,
            covariance=representation,
            include_start=include_start,
            **EXACT,
        )
        smoothed = smoother(data)
        _, reference = batch(problem, prior, data, include_start=include_start)
        assert smoothed.times == smoother.times
        assert len(smoothed.marginals) == len(data) + include_start
        for index, marginal in enumerate(smoothed.marginals):
            theirs = reference.marginal(index)
            assert np.allclose(marginal.expectation, theirs.expectation, atol=1e-11)
            assert np.allclose(
                component_covariance(marginal),
                component_covariance(theirs),
                atol=1e-11,
            )
            assert smoothed.marginal(index) is marginal

    @pytest.mark.parametrize("include_start", [False, True])
    def test_the_whole_covariance_is_the_batch_posterior_s(
        self, record, representation, include_start, rng
    ):
        """Between every two times, not only at each: the covariance of the
        trajectory is applied from the marginals and the two passes, and is
        the matrix the batch posterior gives."""
        problem, prior, data = record.problem, record.prior, record.truth.data
        smoothed = KalmanSmoother(
            problem,
            prior,
            covariance=representation,
            include_start=include_start,
            **EXACT,
        )(data)
        _, reference = batch(problem, prior, data, include_start=include_start)
        mine, theirs = component_covariance(smoothed), component_covariance(reference)
        assert np.allclose(mine, theirs, atol=1e-11)
        # The control: the states are correlated across time, so marginals
        # alone would not have passed.
        assert np.abs(block(theirs, 0, 1, 3)).max() > 1e-3
        assert check_operator(smoothed.covariance, rng=rng).worst < 1e-11
        check_traits(smoothed.covariance, rng=rng)

    def test_the_evidence_is_the_filter_s(self, record, representation):
        problem, prior, data = record.problem, record.prior, record.truth.data
        smoother = KalmanSmoother(problem, prior, covariance=representation, **EXACT)
        inversion, _ = batch(problem, prior, data)
        expected = inversion.log_evidence(data).value
        assert smoother.log_evidence(data).value == pytest.approx(expected, abs=1e-10)
        smoothed = smoother(data)
        assert smoothed.log_evidence.value == pytest.approx(expected, abs=1e-10)
        assert smoothed.filter_result.times == problem.times
        # A smoother that was not asked for the evidence computes none with
        # the trajectory, and computes it when its own method asks.
        silent = KalmanSmoother(problem, prior, covariance=representation, **DIRECT)
        assert silent(data).log_evidence is None
        assert silent(data).filter_result.log_evidence_increments is None
        asked = silent.log_evidence(data)
        assert isinstance(asked, Estimate)
        assert asked.value == pytest.approx(expected, abs=1e-10)
        assert silent.log_evidence(data, method="dense").value == pytest.approx(
            expected, abs=1e-10
        )

    def test_the_last_state_is_not_changed_and_the_earlier_ones_are(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        smoothed = KalmanSmoother(
            problem, prior, covariance=DenseCovariance(), **EXACT
        )(data)
        analyses = smoothed.filter_result.analyses
        assert np.allclose(
            smoothed.marginals[-1].expectation, analyses[-1].expectation, atol=1e-12
        )
        assert np.allclose(
            component_covariance(smoothed.marginals[-1]),
            component_covariance(analyses[-1]),
            atol=1e-12,
        )
        # Later data narrow an earlier state: the smoothed covariance is
        # below the filtered one, and not equal to it.
        assert smallest(analyses[0], smoothed.marginals[0]) > -1e-12
        assert np.abs(galerkin(analyses[0]) - galerkin(smoothed.marginals[0])).max() > (
            1e-3
        )
        assert not np.allclose(
            smoothed.marginals[0].expectation, analyses[0].expectation, atol=1e-3
        )

    def test_it_is_a_measure_estimator_on_the_batch_spaces(self, record, rng):
        problem, prior, data = record.problem, record.prior, record.truth.data
        smoother = KalmanSmoother(problem, prior, covariance=DenseCovariance(), **EXACT)
        assert isinstance(smoother, MeasureEstimator)
        assert (
            smoother.data_space == problem.batch_problem(constraint="weak").data_space
        )
        trajectory = problem.trajectory_operator(constraint="weak")
        assert smoother.property_space == trajectory.codomain
        assert smoother.problem is problem and smoother.prior is prior
        assert isinstance(smoother.filter, KalmanFilter)
        smoothed = smoother(data)
        assert isinstance(smoothed, SmoothedTrajectory)
        assert isinstance(smoothed, gi.GaussianMeasure)
        assert "5 times" in repr(smoothed) and "DenseCovariance" in repr(smoother)
        # A property of the trajectory: the difference of two states.
        space = smoother.property_space
        difference = space.projection(3) - space.projection(1)
        pushed = smoother.push_forward(difference)
        assert pushed.property_space == record.space
        _, reference = batch(problem, prior, data)
        expected = reference.push_forward(difference)
        answer = pushed(data)
        assert np.allclose(answer.expectation, expected.expectation, atol=1e-11)
        assert np.allclose(
            component_covariance(answer), component_covariance(expected), atol=1e-11
        )
        again = pushed.push_forward(LinearOperator.identity(record.space))(data)
        assert np.allclose(again.expectation, expected.expectation, atol=1e-11)

    def test_an_observation_at_the_start_time(self, record, representation):
        """The first data are of the initial state itself: no interval
        precedes them, and the start and the first observation time are one
        state held twice."""
        observations = [
            (record.start, record.observations[0][1]),
            *record.observations[1:3],
        ]
        problem = AssimilationProblem(
            record.system,
            observations,
            process_error=record.process_error,
            start=record.start,
        )
        prior, data = record.prior, record.truth.data[:3]
        smoothed = KalmanSmoother(
            problem, prior, covariance=representation, include_start=True, **EXACT
        )(data)
        inversion, reference = batch(problem, prior, data, include_start=True)
        assert smoothed.log_evidence.value == pytest.approx(
            inversion.log_evidence(data).value, abs=1e-10
        )
        assert np.allclose(
            component_covariance(smoothed), component_covariance(reference), atol=1e-11
        )
        for mine, theirs in zip(smoothed.expectation, reference.expectation):
            assert np.allclose(mine, theirs, atol=1e-11)
        assert np.allclose(
            smoothed.marginal(0).expectation, smoothed.marginal(1).expectation
        )
        forecast = smoothed.filter_result.forecasts[0]
        assert np.allclose(forecast.expectation, record.prior_mean, atol=1e-13)


# --------------------------------------------------------------------------- #
#                       Systems the problem reads otherwise                   #
# --------------------------------------------------------------------------- #


class TestOtherSystems:
    def test_a_deterministic_system_is_the_strong_constraint(self, record):
        """With no input there is no process noise, and the filter's last
        analysis is the strong-constraint posterior pushed to the end."""
        problem = AssimilationProblem(
            record.system, record.observations, start=record.start
        )
        prior, data = record.prior, record.truth.data
        inversion = gi.LinearGaussianInversion(
            problem.batch_problem(constraint="strong"),
            prior,
            solver=gi.CholeskySolver(),
        )
        trajectory = problem.trajectory_operator(
            constraint="strong", include_start=True
        )
        reference = inversion(data).push_forward(trajectory)
        for build in (ExactCovariance, DenseCovariance):
            smoothed = KalmanSmoother(
                problem, prior, covariance=build(), include_start=True, **EXACT
            )(data)
            assert smoothed.log_evidence.value == pytest.approx(
                inversion.log_evidence(data).value, abs=1e-10
            )
            assert np.allclose(
                component_covariance(smoothed),
                component_covariance(reference),
                atol=1e-11,
            )
            for mine, theirs in zip(smoothed.expectation, reference.expectation):
                assert np.allclose(mine, theirs, atol=1e-11)

    @pytest.mark.parametrize("kind", ["additive", "general"])
    def test_an_input_that_enters_through_an_operator(self, record, kind, rng):
        """Two-dimensional inputs carried into the state by an operator: as
        an additive system, and as a general linear evolution on the direct
        sum, which the filter reads the same parts from."""
        inputs = EuclideanSpace(2)
        enter = LinearOperator.from_matrix(
            inputs, record.space, rng.standard_normal((3, 2)), form="components"
        )
        additive = AdditiveDrivenSystem(record.system, input_operator=enter)
        if kind == "additive":
            system = additive
        else:
            system = DrivenSystem(
                record.space, input_space=inputs, evolution=additive.evolution
            )
        noise = gi.GaussianMeasure.from_covariance_matrix(
            inputs, np.array([[0.3, 0.1], [0.1, 0.2]]), form="galerkin"
        )
        problem = AssimilationProblem(
            system, record.observations, process_error=noise, start=record.start
        )
        prior = record.prior
        data = problem.simulate(prior, rng=rng).data
        inversion, reference = batch(problem, prior, data)
        for build in (ExactCovariance, DenseCovariance):
            smoothed = KalmanSmoother(problem, prior, covariance=build(), **EXACT)(data)
            assert smoothed.log_evidence.value == pytest.approx(
                inversion.log_evidence(data).value, abs=1e-10
            )
            assert np.allclose(
                component_covariance(smoothed),
                component_covariance(reference),
                atol=1e-11,
            )
            for mine, theirs in zip(smoothed.expectation, reference.expectation):
                assert np.allclose(mine, theirs, atol=1e-11)

    def test_a_process_noise_with_an_expectation(self, record, rng):
        """A forcing with a mean drift moves the forecast's expectation."""
        drift = np.array([0.2, -0.1, 0.4])

        def process_error(t, s):
            return gaussian(record.space, record.noise_covariance(t - s), drift)

        problem = AssimilationProblem(
            record.system,
            record.observations,
            process_error=process_error,
            start=record.start,
        )
        prior = record.prior
        data = problem.simulate(prior, rng=rng).data
        inversion, reference = batch(problem, prior, data)
        for name in ("exact", "dense", "low rank, stationary", "low rank, fixed"):
            smoothed = KalmanSmoother(
                problem, prior, covariance=REPRESENTATIONS[name](record), **EXACT
            )(data)
            assert smoothed.log_evidence.value == pytest.approx(
                inversion.log_evidence(data).value, abs=1e-10
            )
            for mine, theirs in zip(smoothed.expectation, reference.expectation):
                assert np.allclose(mine, theirs, atol=1e-11)

    def test_a_state_space_with_no_coordinates(self, rng):
        """Vectors that do no arithmetic, on a space with no component map:
        the exact and the low-rank representations work through the inner
        product alone."""
        weights = np.array([1.0, 2.5, 0.7])
        space, data_space = OpaqueSpace(weights), EuclideanSpace(2)
        flow = np.array([[0.8, 0.3, 0.0], [-0.2, 0.7, 0.1], [0.0, 0.1, 0.6]])
        observe = rng.standard_normal((2, 3))
        prior_covariance = 0.5 * np.identity(3) + 0.2
        noise_covariance = np.diag([0.1, 0.05, 0.2])
        error_covariance = 0.04 * np.identity(2)

        def on_space(matrix):
            return LinearOperator.from_callables(
                space,
                space,
                lambda x: Opaque(matrix @ x.data),
                adjoint=lambda y: Opaque(matrix.T @ (weights * y.data) / weights),
            )

        def covariance(matrix):
            # The covariance operator of components with covariance S is
            # S G, and is its own adjoint.
            return LinearOperator.self_adjoint(
                space,
                lambda x: Opaque(matrix @ (weights * x.data)),
                traits=Traits.POSITIVE_DEFINITE,
            )

        system = LinearAutonomousSystem(space, propagator=lambda _: on_space(flow))
        observation = LinearOperator.from_callables(
            space,
            data_space,
            lambda x: observe @ x.data,
            adjoint=lambda y: Opaque(observe.T @ y / weights),
        )
        error = gi.GaussianMeasure.from_covariance_matrix(
            data_space, error_covariance, form="galerkin"
        )
        prior = gi.GaussianMeasure(
            space,
            expectation=Opaque(np.array([0.5, -1.0, 0.2])),
            covariance=covariance(prior_covariance),
        )
        noise = gi.GaussianMeasure(space, covariance=covariance(noise_covariance))
        times = (1.0, 2.0, 3.0)
        problem = AssimilationProblem(
            system,
            [(time, LinearForwardProblem(observation, error=error)) for time in times],
            process_error=noise,
        )
        data = [rng.standard_normal(2) for _ in times]
        mean, expected, evidence = filter_reference(
            np.array([0.5, -1.0, 0.2]),
            prior_covariance,
            [(flow, noise_covariance, observe, error_covariance, d) for d in data],
        )
        probes = [Opaque(row) for row in np.identity(3)]
        for build in (
            ExactCovariance(),
            LowRankCovariance(prior, rank=3, rng=np.random.default_rng(2)),
        ):
            result = KalmanFilter(problem, prior, covariance=build, **EXACT)(data)
            analysis = result.analyses[-1]
            assert np.allclose(analysis.expectation.data, mean, atol=1e-10)
            # (e_i, P e_j) is (G S G)_ij.
            held = np.array(
                [
                    [analysis.directional_covariance(u, v) for v in probes]
                    for u in probes
                ]
            )
            scaled = weights[:, None] * expected * weights[None, :]
            assert np.allclose(held, scaled, atol=1e-10)
            assert result.log_evidence.value == pytest.approx(evidence, abs=1e-9)
            smoothed = KalmanSmoother(problem, prior, covariance=build, **EXACT)(data)
            assert np.allclose(smoothed.marginal(2).expectation.data, mean, atol=1e-10)
        with pytest.raises(TypeError, match="coordinate"):
            KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(data)


# --------------------------------------------------------------------------- #
#                              The online interface                           #
# --------------------------------------------------------------------------- #


class TestTheOnlineInterface:
    def test_stepping_by_hand_is_the_call_on_the_record(self, record, representation):
        problem, prior, data = record.problem, record.prior, record.truth.data
        kalman = KalmanFilter(problem, prior, covariance=representation, **EXACT)
        whole = kalman(data)
        state = kalman.start()
        assert isinstance(state, FilterState)
        assert state.time == record.start and state.count == 0
        assert state.log_evidence == Estimate(0.0, 0.0, 0)
        assert state.next_time == problem.times[0]
        for index, datum in enumerate(data):
            time = problem.times[index]
            ahead = state.forecast(time)
            assert state.time < time and state.count == index
            analysis = state.analyze(datum)
            assert state.measure is analysis and state.time == time
            assert np.allclose(
                ahead.expectation, whole.forecasts[index].expectation, atol=1e-13
            )
            assert np.allclose(
                analysis.expectation, whole.analyses[index].expectation, atol=1e-13
            )
            assert np.allclose(
                component_covariance(analysis),
                component_covariance(whole.analyses[index]),
                atol=1e-13,
            )
        assert state.next_time is None and state.count == len(data)
        assert state.log_evidence.value == pytest.approx(
            whole.log_evidence.value, abs=1e-13
        )
        assert [
            increment.value for increment in state.result().log_evidence_increments
        ] == pytest.approx(
            [increment.value for increment in whole.log_evidence_increments],
            abs=1e-13,
        )
        # Without the evidence the state has none at any point of the run.
        silent = KalmanFilter(
            problem, prior, covariance=representation, **DIRECT
        ).start()
        assert silent.log_evidence is None
        silent.analyze(data[0])
        assert silent.log_evidence is None
        assert silent.result().log_evidence_increments is None

    def test_a_forecast_does_not_advance_the_filter(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        kalman = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)
        state = kalman.start()
        state.analyze(data[0])
        held = state.measure
        far = state.forecast(60.0)
        near = state.forecast(0.7)
        assert state.measure is held and state.time == problem.times[0]
        assert state.forecast(state.time) is held
        # A forecast is one step over the whole interval, with its noise.
        flow = record.flow(0.7 - 0.5)
        assert np.allclose(near.expectation, flow @ held.expectation, atol=1e-12)
        assert np.allclose(
            component_covariance(near),
            flow @ component_covariance(held) @ flow.T + record.noise_covariance(0.2),
            atol=1e-12,
        )
        # Long after the data the forecast is the stationary measure.
        assert np.allclose(
            component_covariance(far), record.stationary_covariance, atol=1e-12
        )
        # And the run goes on as if nothing had been asked.
        for datum in data[1:]:
            state.analyze(datum)
        assert state.log_evidence.value == pytest.approx(
            kalman(data).log_evidence.value, abs=1e-13
        )

    def test_a_forecast_asked_for_and_then_assimilated_is_made_once(self, record):
        counting = CountingSystem(record.system)
        problem = AssimilationProblem(
            counting,
            record.observations,
            process_error=record.process_error,
            start=record.start,
        )
        kalman = KalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **EXACT
        )
        state = kalman.start()
        counting.count = 0
        state.forecast(problem.times[0])
        made = counting.count
        assert made == 1 + 2 * 3
        state.forecast(problem.times[0])
        state.analyze(record.truth.data[0])
        assert counting.count == made

    def test_outputs_are_conditioned_on_the_data_before_them(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        kalman = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)
        # Given out of order: after the record, before it, at an observation
        # time, at the start, and between two observations.
        wanted = [3.0, 0.3, 1.3, record.start, 2.0]
        result = kalman(data, output_times=np.array(wanted))
        assert result.output_times == tuple(wanted)
        prediction, early, at, start, between = result.outputs

        def step(measure, duration):
            flow = record.flow(duration)
            return (
                flow @ measure.expectation,
                flow @ component_covariance(measure) @ flow.T
                + record.noise_covariance(duration),
            )

        for output, (mean, covariance) in (
            (prediction, step(result.analyses[-1], 3.0 - 2.5)),
            (early, step(prior, 0.3 - record.start)),
            (between, step(result.analyses[2], 2.0 - 1.6)),
        ):
            assert np.allclose(output.expectation, mean, atol=1e-12)
            assert np.allclose(component_covariance(output), covariance, atol=1e-12)
        # At an observation time it is the analysis there, and at the start
        # the prior.
        assert at is result.analyses[1]
        assert np.allclose(start.expectation, record.prior_mean)
        assert np.allclose(
            component_covariance(start), record.prior_covariance, atol=1e-13
        )

    def test_part_of_a_record(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        kalman = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)
        whole, part = kalman(data), kalman(data[:2], output_times=[1.4])
        assert part.times == problem.times[:2]
        assert part.log_evidence.value == pytest.approx(
            sum(increment.value for increment in whole.log_evidence_increments[:2]),
            abs=1e-13,
        )
        assert np.allclose(
            part.analyses[-1].expectation, whole.analyses[1].expectation, atol=1e-13
        )
        empty = kalman([])
        assert empty.times == () and empty.log_evidence == Estimate(0.0, 0.0, 0)
        assert empty.log_evidence_increments == ()

    def test_what_a_run_refuses(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        kalman = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)
        with pytest.raises(ValueError, match="5 observations"):
            kalman([*data, data[0]])
        with pytest.raises(ValueError, match="precedes the start"):
            kalman(data, output_times=[0.1])
        for time in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite times"):
                kalman(data, output_times=[1.4, time])
            with pytest.raises(ValueError, match="finite times"):
                kalman.start().forecast(time)
        state = kalman.start()
        for datum in data:
            state.analyze(datum)
        with pytest.raises(ValueError, match="no next one"):
            state.analyze(data[0])
        with pytest.raises(ValueError, match="forward in time"):
            state.forecast(1.0)
        smoother = KalmanSmoother(problem, prior, covariance=ExactCovariance(), **EXACT)
        with pytest.raises(ValueError, match="whole record"):
            smoother(data[:3])
        with pytest.raises(ValueError, match="whole record"):
            smoother.log_evidence(data[:3])


# --------------------------------------------------------------------------- #
#                                   Drawing                                   #
# --------------------------------------------------------------------------- #


class TestDrawing:
    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_a_filtered_law_draws_with_its_declared_moments(self, record, build, rng):
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=build(), **EXACT)(data[:3])
        for measure in (result.forecasts[2], result.analyses[2]):
            assert measure.can_sample
            check_measure(measure, rng=rng, samples=6000, rtol=0.1, directions=3)

    def test_the_moment_check_would_catch_a_draw_that_skipped_the_data(
        self, record, rng
    ):
        """The control: the forecast's draws against the analysis's
        moments."""
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)(
            data[:3]
        )
        forecast, analysis = result.forecasts[2], result.analyses[2]
        space = record.space
        wrong = gi.GaussianMeasure(
            space,
            expectation=analysis.expectation,
            covariance=analysis.covariance,
            sample=lambda generator: space.subtract(
                forecast.sample(rng=generator), forecast.expectation
            ),
        )
        with pytest.raises(AssertionError, match="sample covariance"):
            check_measure(wrong, rng=rng, samples=6000, rtol=0.1, directions=3)

    def test_what_is_held_without_a_factor_says_so(self, record, rng):
        problem, prior, data = record.problem, record.prior, record.truth.data
        low = LowRankCovariance(record.stationary, rank=3, stationary=True)
        analysis = KalmanFilter(problem, prior, covariance=low, **EXACT)(data).analyses[
            -1
        ]
        assert not analysis.can_sample
        dense = analysis.with_dense_covariance()
        check_measure(dense, rng=rng, samples=6000, rtol=0.1, directions=3)
        smoothed = KalmanSmoother(
            problem, prior, covariance=DenseCovariance(), **EXACT
        )(data)
        assert not smoothed.can_sample
        check_measure(
            smoothed.marginal(1), rng=rng, samples=6000, rtol=0.1, directions=3
        )
        exact = KalmanSmoother(problem, prior, covariance=ExactCovariance(), **EXACT)(
            data
        )
        assert not exact.marginal(1).can_sample


# --------------------------------------------------------------------------- #
#                        The damped wave on the circle                        #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module", params=["one space", "two orders"])
def wave_record(request):
    """A wave observed at four points at three uneven times, the first of
    them the start time on the pair of orders."""
    rng = np.random.default_rng(31)
    model = make_wave(request.param, points=12)
    points = [0.4, 2.1, 3.9, 5.5]
    data_space = EuclideanSpace(len(points))
    evaluate = model.displacement_space.point_evaluation_operator(points)
    observe = evaluate @ model.state_space.projection("displacement")
    error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.05)
    times = (0.3, 0.8, 1.0) if request.param == "one space" else (0.0, 0.5, 1.4)
    problem = model.assimilation_problem(
        [(time, LinearForwardProblem(observe, error=error)) for time in times]
    )
    prior = model.stationary_measure
    truth = problem.simulate(prior, rng=rng)
    return model, problem, prior, truth.data


class TestTheWaveOnTheCircle:
    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_filter_and_smoother_are_the_batch_posterior(self, wave_record, build):
        model, problem, prior, data = wave_record
        space = model.state_space
        inversion, reference = batch(problem, prior, data, include_start=True)
        smoothed = KalmanSmoother(
            problem, prior, covariance=build(), include_start=True, **EXACT
        )(data)
        result = smoothed.filter_result
        assert result.log_evidence.value == pytest.approx(
            inversion.log_evidence(data).value, abs=1e-8
        )
        scale = max(space.norm(state) for state in reference.expectation)
        size = np.abs(component_covariance(prior)).max()
        for index, marginal in enumerate(smoothed.marginals):
            theirs = reference.marginal(index)
            assert (
                space.norm(space.subtract(marginal.expectation, theirs.expectation))
                < 1e-9 * scale
            )
            assert np.allclose(
                component_covariance(marginal),
                component_covariance(theirs),
                atol=1e-9 * size,
            )
        last = reference.marginal(len(data))
        analysis = result.analyses[-1]
        assert (
            space.norm(space.subtract(analysis.expectation, last.expectation))
            < 1e-9 * scale
        )
        assert np.allclose(
            component_covariance(analysis), component_covariance(last), atol=1e-9 * size
        )

    def test_the_covariance_between_times_is_the_batch_posterior_s(self, wave_record):
        model, problem, prior, data = wave_record
        _, reference = batch(problem, prior, data, include_start=True)
        smoothed = KalmanSmoother(
            problem, prior, covariance=DenseCovariance(), include_start=True, **EXACT
        )(data)
        size = np.abs(component_covariance(prior)).max()
        assert np.allclose(
            component_covariance(smoothed),
            component_covariance(reference),
            atol=1e-9 * size,
        )


# --------------------------------------------------------------------------- #
#                      The damped diffusion, mode by mode                     #
# --------------------------------------------------------------------------- #


class TestTheDiffusionModeByMode:
    """Observations of spectral coefficients leave the modes independent:
    each observed one runs a scalar Riccati recursion of its own and the
    rest stay in their stationary law."""

    POINTS = 16
    OBSERVED = (0, 1, 4, 7)
    TIMES = (0.2, 0.5, 1.3, 1.4)
    DEVIATIONS = (0.3, 0.1, 0.2, 0.05)

    @pytest.fixture(scope="class")
    def modes(self):
        rng = np.random.default_rng(8)
        space = circle.Sobolev(self.POINTS, 1.0, 0.4)
        model = DampedDiffusion(
            space,
            damping=0.5,
            diffusivity=0.05,
            noise=lambda eigenvalues: 0.5 * (1.0 + 0.0625 * eigenvalues) ** -2.0,
        )
        observe = space.coordinate_selection(list(self.OBSERVED))
        error = gi.GaussianMeasure.from_standard_deviations(
            observe.codomain, np.array(self.DEVIATIONS)
        )
        problem = model.assimilation_problem(
            [(time, LinearForwardProblem(observe, error=error)) for time in self.TIMES]
        )
        prior = model.stationary_measure
        data = problem.simulate(prior, rng=rng).data
        return model, problem, prior, data

    def scalar(self, model, data):
        """The recursion for each coefficient on its own: variances after
        every forecast and analysis, the last analysis's mean, the evidence,
        and the smoothed variances from the scalar backward recursion."""
        space = model.state_space
        stationary = np.array(
            [
                coefficient_covariance(
                    model.stationary_measure,
                    coefficient(space, index),
                    coefficient(space, index),
                )
                for index in range(space.dim)
            ]
        )
        durations = np.diff([0.0, *self.TIMES])
        variance, mean = stationary.copy(), np.zeros(space.dim)
        forecasts, analyses, decays, evidence = [], [], [], 0.0
        for duration, datum in zip(durations, data):
            decay = np.exp(-model.decay_rates * duration)
            mean = decay * mean
            variance = decay**2 * variance + stationary * (1.0 - decay**2)
            forecasts.append(variance.copy())
            decays.append(decay)
            for index, deviation, value in zip(self.OBSERVED, self.DEVIATIONS, datum):
                total = variance[index] + deviation**2
                evidence += norm(mean[index], np.sqrt(total)).logpdf(value)
                gain = variance[index] / total
                mean[index] += gain * (value - mean[index])
                variance[index] -= gain * variance[index]
            analyses.append(variance.copy())
        smoothed = [analyses[-1]]
        for index in range(len(analyses) - 2, -1, -1):
            back = analyses[index] * decays[index + 1] / forecasts[index + 1]
            smoothed.insert(
                0,
                analyses[index] + back**2 * (smoothed[0] - forecasts[index + 1]),
            )
        return forecasts, analyses, mean, evidence, smoothed

    @pytest.mark.parametrize("kind", ["exact", "dense", "low rank"])
    def test_each_mode_runs_its_own_riccati_recursion(self, modes, kind):
        model, problem, prior, data = modes
        space = model.state_space
        # The departure from the stationary covariance lives in the observed
        # modes, so a rank of their number loses nothing.
        build = {
            "exact": ExactCovariance(),
            "dense": DenseCovariance(),
            "low rank": LowRankCovariance(
                prior, rank=len(self.OBSERVED), stationary=True
            ),
        }[kind]
        forecasts, analyses, mean, evidence, smoothed = self.scalar(model, data)
        answer = KalmanSmoother(problem, prior, covariance=build, **EXACT)(data)
        result = answer.filter_result
        assert result.log_evidence.value == pytest.approx(evidence, abs=1e-9)
        assert np.allclose(
            space.to_components(result.analyses[-1].expectation), mean, atol=1e-11
        )
        for index in range(len(self.TIMES)):
            for measure, expected in (
                (result.forecasts[index], forecasts[index]),
                (result.analyses[index], analyses[index]),
                (answer.marginals[index], smoothed[index]),
            ):
                covariance = component_covariance(measure)
                assert np.allclose(np.diag(covariance), expected, rtol=1e-9)
                assert (
                    np.abs(covariance - np.diag(np.diag(covariance))).max()
                    < 1e-12 * expected.max()
                )
        if kind == "low rank":
            assert all(
                analysis.covariance.rank == len(self.OBSERVED)
                for analysis in result.analyses
            )

    def test_the_data_narrow_the_observed_modes_and_no_others(self, modes):
        model, problem, prior, data = modes
        space = model.state_space
        _, analyses, _, _, smoothed = self.scalar(model, data)
        stationary = np.diag(component_covariance(prior))
        unobserved = [i for i in range(space.dim) if i not in self.OBSERVED]
        assert np.allclose(analyses[-1][unobserved], stationary[unobserved])
        assert np.all(
            analyses[-1][list(self.OBSERVED)] < stationary[list(self.OBSERVED)]
        )
        assert np.all(
            smoothed[0][list(self.OBSERVED)] < analyses[0][list(self.OBSERVED)]
        )


# --------------------------------------------------------------------------- #
#                         The low-rank representation                         #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def sparse_wave():
    """A wave watched at three points on one side of the circle, at six
    times: eighteen data on a state of thirty-two numbers, so that a rank
    below eighteen truncates. Each observation carries a solver that
    factorizes, so every filter on the problem solves its analyses to
    rounding, and the reference is the dense representation, which is
    exact."""
    rng = np.random.default_rng(31)
    model = make_wave("two orders", points=16)
    points = [0.4, 0.9, 1.5]
    evaluate = model.displacement_space.point_evaluation_operator(points)
    observe = evaluate @ model.state_space.projection("displacement")
    error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 0.05)
    times = (0.3, 0.8, 1.0, 1.7, 2.1, 2.6)
    forward = LinearForwardProblem(observe, error=error)
    problem = model.assimilation_problem(
        [(time, forward, gi.CholeskySolver()) for time in times]
    )
    prior = model.stationary_measure
    data = problem.simulate(prior, rng=rng).data
    exact = KalmanSmoother(
        problem,
        prior,
        covariance=DenseCovariance(),
        include_start=True,
        evidence=True,
    )(data)
    return model, problem, prior, data, exact


#: Round-off, against covariances of order one.
ROUNDING = 1e-11


class TestTheLowRankRepresentation:
    @pytest.mark.parametrize("rank", [1, 3, 6, 11])
    def test_with_a_stationary_background_it_never_understates(self, sparse_wave, rank):
        """After every forecast and every analysis the covariance held lies
        between the exact one and the background, as operators."""
        model, problem, prior, data, exact = sparse_wave
        low = LowRankCovariance(prior, rank=rank, stationary=True)
        result = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
        reference = exact.filter_result
        for mine, theirs in zip(
            result.forecasts + result.analyses,
            reference.forecasts + reference.analyses,
        ):
            assert isinstance(mine.covariance, BackgroundPlusLowRank)
            assert mine.covariance.rank <= rank
            assert np.all(mine.covariance.eigenvalues <= 0.0)
            assert smallest(mine, theirs) > -ROUNDING
            assert smallest(prior, mine) > -ROUNDING
        # And it is a truncation: something was given up.
        assert np.abs(
            galerkin(result.analyses[-1]) - galerkin(reference.analyses[-1])
        ).max() > (1e-4)

    @pytest.mark.parametrize("rank", [1, 3, 6, 11])
    def test_the_smoothed_covariance_is_not_understated_either(self, sparse_wave, rank):
        model, problem, prior, data, exact = sparse_wave
        low = LowRankCovariance(prior, rank=rank, stationary=True)
        smoothed = KalmanSmoother(
            problem, prior, covariance=low, include_start=True, **EXACT
        )(data)
        for mine, theirs in zip(smoothed.marginals, exact.marginals):
            assert isinstance(mine.covariance, BackgroundPlusLowRank)
            assert mine.covariance.rank <= 2 * rank
            assert smallest(mine, theirs) > -ROUNDING
            assert smallest(prior, mine) > -ROUNDING

    def test_it_does_not_understate_the_error_of_its_own_estimate(self, sparse_wave):
        """The expectation a truncated filter returns is not the optimal
        one, and its error has a covariance of its own, which follows from
        the Kalman operators the filter used. The covariance held is no
        smaller than that, which in turn is no smaller than the exact
        posterior's."""
        model, problem, prior, data, exact = sparse_wave
        space = model.state_space
        gram = space.apply_gram_to_columns(np.identity(space.dim))

        def matrix(operator):
            return operator.matrix(form="components")

        def least(first, second):
            difference = gram @ (first - second)
            return np.linalg.eigvalsh(0.5 * (difference + difference.T)).min()

        low = LowRankCovariance(prior, rank=4, stationary=True)
        state = KalmanFilter(problem, prior, covariance=low, **EXACT).start()
        for datum in data:
            state.analyze(datum)
        actual = matrix(prior.covariance)
        for cycle, optimal, (t, s) in zip(
            state._cycles, exact.filter_result.analyses, problem.intervals
        ):
            update, flow = cycle.update, cycle.propagator
            actual = matrix(flow) @ actual @ matrix(flow.adjoint) + matrix(
                model.interval_noise(t - s).covariance
            )
            kalman = update.kalman_operator
            actual = matrix(update.residual) @ actual @ matrix(
                update.residual.adjoint
            ) + matrix(kalman) @ matrix(
                update.forward_problem.error_measure.covariance
            ) @ matrix(kalman.adjoint)
            assert least(matrix(cycle.analysis.covariance), actual) > -ROUNDING
            assert least(actual, matrix(optimal.covariance)) > -ROUNDING
        # The estimate is not the optimal one: its error is larger.
        assert np.abs(actual - matrix(optimal.covariance)).max() > 1e-4

    def test_the_truncation_does_not_depend_on_the_units_of_the_data(self, sparse_wave):
        """The same readings in units a million times smaller: what is kept
        of the departure is decided by what each direction adds to the
        covariance, so the analysis is the same."""
        model, problem, prior, data, _ = sparse_wave
        factor = 1.0e6
        rescaled = model.assimilation_problem(
            [
                (
                    time,
                    LinearForwardProblem(
                        factor * forward.forward_operator,
                        error=factor * forward.error_measure,
                    ),
                )
                for time, forward in problem.observations
            ]
        )
        low = LowRankCovariance(prior, rank=5, stationary=True)
        mine = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
        theirs = KalmanFilter(rescaled, prior, covariance=low, **EXACT)(
            [factor * datum for datum in data]
        )
        space = model.state_space
        for first, second in zip(mine.analyses, theirs.analyses):
            assert np.allclose(galerkin(first), galerkin(second), atol=1e-9)
            assert (
                space.norm(space.subtract(first.expectation, second.expectation)) < 1e-9
            )

    def test_a_plain_truncation_understates_where_the_data_are_weakest(
        self, sparse_wave
    ):
        """The control. With no background the departure is the whole
        covariance, and holding it to a rank drops the noise of every scale
        beyond the leading few: the variance claimed is far below the exact
        one, and by most on the side of the circle no instrument watches."""
        model, problem, prior, data, exact = sparse_wave
        space = model.state_space
        rank = 3
        plain = LowRankCovariance(
            LinearOperator.zero(space), rank=rank, rng=np.random.default_rng(3)
        )
        kept = LowRankCovariance(prior, rank=rank, stationary=True)
        truncated = KalmanFilter(problem, prior, covariance=plain, **EXACT)(
            data
        ).analyses[-1]
        backed = KalmanFilter(problem, prior, covariance=kept, **EXACT)(data).analyses[
            -1
        ]
        reference = exact.filter_result.analyses[-1]
        size = np.linalg.eigvalsh(galerkin(reference)).max()
        assert smallest(truncated, reference) < -0.05 * size
        assert smallest(backed, reference) > -ROUNDING

        grid = model.displacement_space.grid_axes[0]
        evaluate = model.displacement_space.point_evaluation_operator(grid)
        read = evaluate @ space.projection("displacement")

        def variance(measure):
            pushed = measure.push_forward(read).covariance
            return np.diag(pushed.matrix(form="components"))

        actual, claimed, safe = (
            variance(reference),
            variance(truncated),
            variance(backed),
        )
        far = np.abs(grid - (1.0 + np.pi)) < 1.0
        assert np.all(safe > actual - ROUNDING)
        assert np.all(claimed[far] < 0.6 * actual[far])
        # Where the instruments are the data have already settled it.
        near = np.abs(grid - 1.0) < 0.5
        assert (actual - claimed)[far].min() > 5.0 * (actual - claimed)[near].max()

    def test_it_converges_to_the_exact_answer_as_the_rank_grows(self, sparse_wave):
        model, problem, prior, data, exact = sparse_wave
        space = model.state_space
        reference = exact.filter_result
        errors, offsets, evidences = [], [], []
        for rank in (2, 6, 12, 18):
            low = LowRankCovariance(prior, rank=rank, stationary=True)
            result = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
            errors.append(
                np.abs(
                    galerkin(result.analyses[-1]) - galerkin(reference.analyses[-1])
                ).max()
            )
            offsets.append(
                space.norm(
                    space.subtract(
                        result.analyses[-1].expectation,
                        reference.analyses[-1].expectation,
                    )
                )
            )
            evidences.append(
                abs(result.log_evidence.value - reference.log_evidence.value)
            )
        assert errors[0] > errors[1] > errors[2] > 1e-6 > errors[3]
        assert offsets[0] > offsets[2] > 1e-6 > offsets[3]
        assert evidences[0] > evidences[2] > 1e-6 > evidences[3]
        # Eighteen data: at that rank nothing has been dropped.
        assert errors[3] < 1e-11 and evidences[3] < 1e-9

    def test_a_prior_below_the_background_is_compressed_from_above(self, sparse_wave):
        """A prior that is not the background but lies below it, here the
        stationary measure after a first look at the field: its departure is
        found by probing and replaced by one that is never larger."""
        model, problem, prior, data, _ = sparse_wave
        space = model.state_space
        points = np.linspace(0.0, 6.0, 9)
        look = model.displacement_space.point_evaluation_operator(
            points
        ) @ space.projection("displacement")
        seen = prior.condition(
            look,
            np.zeros(9),
            noise=gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(9), 0.1),
            solver=gi.CholeskySolver(),
        )
        narrowed = gi.GaussianMeasure(
            space,
            covariance=seen.with_dense_covariance().covariance,
            unsafe=True,
        )
        assert smallest(prior, narrowed) > -ROUNDING
        exact = KalmanFilter(problem, narrowed, covariance=DenseCovariance(), **EXACT)(
            data
        )
        for rank in (2, 5, 9):
            low = LowRankCovariance(
                prior, rank=rank, stationary=True, rng=np.random.default_rng(rank)
            )
            result = KalmanFilter(problem, narrowed, covariance=low, **EXACT)(data)
            held = (
                KalmanFilter(problem, narrowed, covariance=low, **EXACT).start().measure
            )
            assert held.covariance.rank <= rank
            assert smallest(held, narrowed) > -ROUNDING
            assert smallest(prior, held) > -ROUNDING
            for mine, theirs in zip(result.analyses, exact.analyses):
                assert smallest(mine, theirs) > -ROUNDING
        # The prior's departure has rank nine, so nine probes find all of it.
        assert np.abs(galerkin(held) - galerkin(narrowed)).max() < 1e-9

    def test_a_prior_above_the_background_voids_the_guarantee(self, sparse_wave):
        """Twice the stationary covariance: the departure starts positive,
        and at a truncated rank the covariance held falls below the exact
        one. At a rank that keeps everything the answer is still exact."""
        model, problem, prior, data, _ = sparse_wave
        space = model.state_space
        wide = gi.GaussianMeasure(space, covariance=2.0 * prior.covariance, unsafe=True)
        exact = KalmanFilter(problem, wide, covariance=DenseCovariance(), **EXACT)(data)
        low = LowRankCovariance(
            prior, rank=4, stationary=True, rng=np.random.default_rng(1)
        )
        result = KalmanFilter(problem, wide, covariance=low, **EXACT)(data)
        assert smallest(result.analyses[0], exact.analyses[0]) < -1e-3
        full = LowRankCovariance(
            prior, rank=space.dim, stationary=True, rng=np.random.default_rng(1)
        )
        result = KalmanFilter(problem, wide, covariance=full, **EXACT)(data)
        assert np.allclose(
            galerkin(result.analyses[-1]), galerkin(exact.analyses[-1]), atol=1e-9
        )

    def test_a_background_that_is_not_stationary_converges_and_promises_nothing(
        self, sparse_wave
    ):
        """Half the stationary covariance as a fixed background: every
        forecast leaves a mismatch of full rank to compress. The answer is
        exact at full rank and approaches it as the rank grows, and at a low
        rank it understates the variance in some direction."""
        model, problem, prior, data, exact = sparse_wave
        space = model.state_space
        background = 0.5 * prior.covariance
        reference = exact.filter_result
        errors = []
        for rank in (4, 16, space.dim):
            low = LowRankCovariance(
                background, rank=rank, rng=np.random.default_rng(rank)
            )
            assert not low.is_stationary
            result = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
            errors.append(
                np.abs(
                    component_covariance(result.analyses[-1])
                    - component_covariance(reference.analyses[-1])
                ).max()
            )
            if rank == 4:
                assert smallest(result.analyses[-1], reference.analyses[-1]) < -1e-3
        assert errors[0] > errors[1] > 1e-6
        assert errors[2] < 1e-9
        smoothed = KalmanSmoother(
            problem,
            prior,
            covariance=LowRankCovariance(
                background, rank=space.dim, rng=np.random.default_rng(0)
            ),
            include_start=True,
            **EXACT,
        )(data)
        for mine, theirs in zip(smoothed.marginals, exact.marginals):
            assert np.allclose(galerkin(mine), galerkin(theirs), atol=1e-9)

    @pytest.mark.parametrize(
        "separation",
        np.logspace(-11.0, -3.0, 17).tolist() + [0.0],
        ids=lambda value: f"{value:.1e}",
    )
    def test_nearly_dependent_data_do_not_break_the_guarantee(self, separation):
        """Two readings of almost one functional, the first far the more
        precise. The vectors an analysis adds to the departure are then
        nearly parallel, and the direction that tells them apart has a
        weight in their Gram matrix of the separation squared: below that
        matrix's rounding from a separation of about 1e-7 down, while its
        cross terms with the rest are as large as the separation itself. No
        rank is given up here, so the covariance held is the exact one, and
        to rounding it must not fall below it at any separation."""
        rng = np.random.default_rng(42)
        size = 6
        space, data_space = make_dense_metric_space(size), EuclideanSpace(2)
        skew = rng.standard_normal((size, size))
        generator = 0.6 * (skew - skew.T) - np.diag(rng.uniform(0.3, 2.0, size))
        stationary = solve_continuous_lyapunov(
            generator, -0.2 * spd_matrix(rng, size, shift=1.0)
        )
        stationary = 0.5 * (stationary + stationary.T)
        flow = expm(0.5 * generator)
        noise = stationary - flow @ stationary @ flow.T
        system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, expm(duration * generator), form="components"
            ),
        )
        reading, apart = rng.standard_normal(size), rng.standard_normal(size)
        observe = np.vstack([reading, reading + separation * apart])
        error = np.diag([0.01, 1.0])
        forward = LinearForwardProblem(
            LinearOperator.from_matrix(space, data_space, observe, form="components"),
            error=gi.GaussianMeasure.from_covariance_matrix(
                data_space, error, form="galerkin"
            ),
        )
        problem = AssimilationProblem(
            system,
            [(0.5, forward)],
            process_error=gaussian(space, 0.5 * (noise + noise.T)),
        )
        prior = gaussian(space, stationary)
        data = [np.array([0.3, -0.2])]

        # The exact analysis, on matrices of components.
        innovation = observe @ stationary @ observe.T + error
        gain = stationary @ observe.T @ np.linalg.inv(innovation)
        analysis = stationary - gain @ observe @ stationary
        size_of = np.linalg.eigvalsh(stationary).max()

        def least(measure, reference):
            difference = component_covariance(measure) - reference
            return np.linalg.eigvalsh(0.5 * (difference + difference.T)).min()

        low = LowRankCovariance(prior, rank=size, stationary=True)
        held = KalmanFilter(problem, prior, covariance=low, **EXACT)(data).analyses[0]
        assert least(held, analysis) > -1e-12 * size_of
        assert np.allclose(component_covariance(held), analysis, atol=1e-12 * size_of)

        smoothed = KalmanSmoother(
            problem, prior, covariance=low, include_start=True, **EXACT
        )(data)
        exact = KalmanSmoother(
            problem, prior, covariance=DenseCovariance(), include_start=True, **EXACT
        )(data)
        for mine, theirs in zip(smoothed.marginals, exact.marginals):
            reference = component_covariance(theirs)
            assert least(mine, reference) > -1e-12 * size_of
            assert np.allclose(
                component_covariance(mine), reference, atol=1e-12 * size_of
            )
        factor = held.covariance.factor
        frame = (factor.adjoint @ factor).matrix(form="components")
        assert np.allclose(frame, np.identity(frame.shape[0]), atol=1e-10)

    def test_a_representation_holds_no_state_of_a_run(self, sparse_wave):
        """A background that is not stationary, at a rank that truncates:
        every forecast is compressed with random probes, and the answer is
        still a function of the representation and the record alone."""
        model, problem, prior, data, _ = sparse_wave
        background = 0.5 * prior.covariance

        def same(first, second):
            return (
                first.log_evidence.value == second.log_evidence.value
                and all(
                    np.array_equal(galerkin(a), galerkin(b))
                    for a, b in zip(first.analyses, second.analyses)
                )
                and all(
                    np.array_equal(
                        model.state_space.to_components(a.expectation),
                        model.state_space.to_components(b.expectation),
                    )
                    for a, b in zip(first.analyses, second.analyses)
                )
            )

        generator = np.random.default_rng(7)
        low = LowRankCovariance(background, rank=4, rng=generator)
        kalman = KalmanFilter(problem, prior, covariance=low, **EXACT)
        first = kalman(data)
        assert same(first, kalman(data))
        # Two filters that share it, stepped by turns.
        one = kalman.start()
        other = KalmanFilter(problem, prior, covariance=low, **EXACT).start()
        for datum in data:
            one.analyze(datum)
            other.forecast(other.next_time + 0.01)
            other.analyze(datum)
        assert same(first, one.result()) and same(first, other.result())
        # A forecast asked for a second time, after another, is made again
        # and is the same law.
        state = kalman.start()
        state.analyze(data[0])
        ahead = state.forecast(0.8)
        state.forecast(0.9)
        again = state.forecast(0.8)
        assert again is not ahead
        assert np.array_equal(galerkin(again), galerkin(ahead))
        # The smoother, twice.
        smoother = KalmanSmoother(problem, prior, covariance=low, **EXACT)
        for mine, theirs in zip(smoother(data).marginals, smoother(data).marginals):
            assert np.array_equal(galerkin(mine), galerkin(theirs))
        # Nothing was drawn from the generator given, then or since.
        assert generator.standard_normal() == np.random.default_rng(7).standard_normal()
        # The seed decides the answer: the same one gives it again, from
        # another representation, and another one gives another.
        again = LowRankCovariance(background, rank=4, rng=np.random.default_rng(7))
        assert same(
            first, KalmanFilter(problem, prior, covariance=again, **EXACT)(data)
        )
        other = LowRankCovariance(background, rank=4, rng=np.random.default_rng(8))
        changed = KalmanFilter(problem, prior, covariance=other, **EXACT)(data)
        assert abs(changed.log_evidence.value - first.log_evidence.value) > 1e-6
        # With no generator the seed is taken once, when it is built.
        unseeded = LowRankCovariance(background, rank=4)
        kalman = KalmanFilter(problem, prior, covariance=unseeded, **EXACT)
        assert same(kalman(data), kalman(data))

    def nonpositive(self, rank):
        """A stable system whose stationary covariance is a hundred times
        the background the filter is given: the departure has to carry
        nearly all of every covariance, and at a low rank cannot."""
        rng = np.random.default_rng(100)
        size = 12
        space, data_space = make_dense_metric_space(size), EuclideanSpace(3)
        skew = rng.standard_normal((size, size))
        generator = 0.6 * (skew - skew.T) - np.diag(rng.uniform(0.3, 2.0, size))
        stationary = solve_continuous_lyapunov(
            generator, -0.2 * spd_matrix(rng, size, shift=1.0)
        )
        stationary = 0.5 * (stationary + stationary.T)

        def process_error(t, s):
            flow = expm((t - s) * generator)
            noise = stationary - flow @ stationary @ flow.T
            return gaussian(space, 0.5 * (noise + noise.T))

        system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, expm(duration * generator), form="components"
            ),
        )
        error = gi.GaussianMeasure.from_covariance_matrix(
            data_space, 0.01 * spd_matrix(rng, 3, shift=1.0), form="galerkin"
        )
        observations = [
            (
                time,
                LinearForwardProblem(
                    LinearOperator.from_matrix(
                        space,
                        data_space,
                        rng.standard_normal((3, size)),
                        form="components",
                    ),
                    error=error,
                ),
            )
            for time in (0.4, 0.9, 1.1, 2.0, 2.5, 3.5)
        ]
        problem = AssimilationProblem(system, observations, process_error=process_error)
        prior = gaussian(space, stationary)
        data = problem.simulate(prior, rng=rng).data
        background = gaussian(space, 0.01 * stationary).covariance
        low = LowRankCovariance(background, rank=rank, rng=np.random.default_rng(5))
        return space, problem, prior, data, low

    @staticmethod
    def least(measure):
        """The smallest eigenvalue of a covariance operator, and its
        largest."""
        space = measure.domain
        gram = space.apply_gram_to_columns(np.identity(space.dim))
        values = eigh(galerkin(measure), gram, eigvals_only=True)
        return values[0], values[-1]

    @pytest.mark.parametrize("rank", [3, 6])
    def test_a_held_operator_that_is_not_positive_is_reported(self, rank):
        space, problem, prior, data, low = self.nonpositive(rank)
        smoother = KalmanSmoother(
            problem, prior, covariance=low, include_start=True, **EXACT
        )
        with pytest.warns(RuntimeWarning, match="not positive semidefinite") as caught:
            smoothed = smoother(data)
        message = str(caught[0].message)
        assert "larger rank" in message and "background that dominates" in message
        # What was reported is so: one marginal has an eigenvalue far below
        # zero, and there is one report.
        shortfalls = [self.least(marginal) for marginal in smoothed.marginals]
        negative = [
            smallest for smallest, largest in shortfalls if smallest < -1e-9 * largest
        ]
        assert len(negative) == 1 and len(caught) == 1
        assert negative[0] < -0.1 * max(largest for _, largest in shortfalls)
        assert f"{negative[0]:.3g}" in message
        # The laws are as they would have been with no test made.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(LowRankCovariance, "_test_positivity", lambda *_: None)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                silent = smoother(data)
        for mine, theirs in zip(smoothed.marginals, silent.marginals):
            assert np.array_equal(galerkin(mine), galerkin(theirs))
            assert np.array_equal(mine.expectation, theirs.expectation)
        assert smoothed.log_evidence == silent.log_evidence

    def test_the_test_of_positivity_is_necessary_and_not_sufficient(self):
        """It looks at the span of the departure. The filter's analyses in
        the same run have an eigenvalue a little below zero in a direction
        that leaves that span, and they pass."""
        space, problem, prior, data, low = self.nonpositive(2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
        shortfalls = [self.least(analysis) for analysis in result.analyses]
        assert any(smallest < -1e-3 * largest for smallest, largest in shortfalls)

    def test_the_test_of_positivity_costs_the_rank_in_background_applications(
        self, sparse_wave
    ):
        """And nothing where the stationary form guarantees the sign."""
        model, problem, prior, data, _ = sparse_wave
        space = model.state_space
        count = [0]

        def counted(operator):
            def value(x):
                count[0] += 1
                return operator(x)

            return LinearOperator.from_callables(space, space, value, adjoint=value)

        def applications(build, *, tested):
            count[0] = 0
            with pytest.MonkeyPatch.context() as patch:
                if not tested:
                    patch.setattr(
                        LowRankCovariance, "_test_positivity", lambda *_: None
                    )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    result = KalmanFilter(problem, prior, covariance=build(), **EXACT)(
                        data
                    )
            return count[0], result

        def fixed():
            return LowRankCovariance(
                counted(0.5 * prior.covariance), rank=4, rng=np.random.default_rng(2)
            )

        with_test, result = applications(fixed, tested=True)
        without, _ = applications(fixed, tested=False)
        laws = result.forecasts + result.analyses
        ranks = [
            law.covariance.rank
            for law in laws
            if np.any(law.covariance.eigenvalues < 0.0)
        ]
        assert ranks and with_test - without == sum(ranks)
        assert max(ranks) <= 4

        def stationary():
            return LowRankCovariance(counted(prior.covariance), rank=4, stationary=True)

        with_test, _ = applications(stationary, tested=True)
        without, _ = applications(stationary, tested=False)
        assert with_test == without

    def test_a_guaranteed_run_raises_no_warning(self, sparse_wave):
        model, problem, prior, data, _ = sparse_wave
        low = LowRankCovariance(prior, rank=3, stationary=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            KalmanSmoother(problem, prior, covariance=low, include_start=True, **EXACT)(
                data
            )

    def test_the_departure_is_an_isometry_and_a_spectrum(self, sparse_wave, rng):
        model, problem, prior, data, _ = sparse_wave
        low = LowRankCovariance(prior, rank=5, stationary=True)
        assert low.rank == 5 and low.is_stationary
        assert low.background is prior.covariance
        assert "rank=5" in repr(low) and "stationary" in repr(low)
        result = KalmanFilter(problem, prior, covariance=low, **EXACT)(data)
        covariance = result.analyses[-1].covariance
        assert covariance.background is prior.covariance
        assert covariance.rank == 5 and "rank=5" in repr(covariance)
        factor = covariance.factor
        frame = (factor.adjoint @ factor).matrix(form="components")
        assert np.allclose(frame, np.identity(5), atol=1e-10)
        values = covariance.eigenvalues
        assert np.all(np.diff(np.abs(values)) <= 0.0)
        assert check_operator(covariance, rng=rng, measure=prior).worst < 1e-11
        # Before any data the covariance is the background alone.
        initial = (
            KalmanFilter(problem, prior, covariance=low, **EXACT)
            .start()
            .measure.covariance
        )
        assert initial.rank == 0 and initial.factor is None
        assert initial.eigenvalues.size == 0 and initial.departure is None
        probe = prior.sample(rng=rng)
        space = model.state_space
        assert (
            space.norm(space.subtract(initial(probe), prior.covariance(probe))) == 0.0
        )

    def test_what_it_refuses(self, sparse_wave, record):
        model, problem, prior, data, _ = sparse_wave
        with pytest.raises(ValueError, match="positive integer"):
            LowRankCovariance(prior, rank=0)
        with pytest.raises(ValueError, match="positive integer"):
            LowRankCovariance(prior, rank=2.5)
        with pytest.raises(TypeError, match="GaussianMeasure or its covariance"):
            LowRankCovariance(model, rank=3)
        with pytest.raises(TypeError, match="rank"):
            LowRankCovariance(prior)
        only_precision = gi.GaussianMeasure(
            record.space,
            precision=LinearOperator.identity(record.space),
        )
        with pytest.raises(ValueError, match="no covariance operator"):
            LowRankCovariance(only_precision, rank=2)
        elsewhere = LowRankCovariance(record.stationary, rank=2, stationary=True)
        with pytest.raises(ValueError, match="background is on"):
            KalmanFilter(problem, prior, covariance=elsewhere, **EXACT)(data)


# --------------------------------------------------------------------------- #
#                         What a representation costs                         #
# --------------------------------------------------------------------------- #


def counting_problem(counting, model, cycles):
    """A wave watched at three points at evenly spaced times, on a system
    that counts its propagations."""
    evaluate = model.displacement_space.point_evaluation_operator([0.4, 0.9, 1.5])
    observe = evaluate @ model.state_space.projection("displacement")
    error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 0.05)
    times = 0.3 * np.arange(1, cycles + 1)
    return AssimilationProblem(
        counting,
        [(time, LinearForwardProblem(observe, error=error)) for time in times],
        process_error=model.process_error,
    )


class TestWhatARepresentationCosts:
    """Counted in applications of a propagator or of its adjoint. No
    analysis makes one unless the covariance it conditions is a history
    of them, which only the exact representation's is."""

    DATA = 3

    def run(self, sparse_wave, cycles, build, *, smooth=False, solver=None):
        model, _, prior, _, _ = sparse_wave
        counting = CountingSystem(model)
        problem = counting_problem(counting, model, cycles)
        data = problem.simulate(prior, rng=np.random.default_rng(cycles)).data
        counting.count = 0
        estimator = KalmanSmoother if smooth else KalmanFilter
        answer = estimator(problem, prior, covariance=build(prior), solver=solver)(data)
        return counting.count, answer, counting

    def test_an_exact_forecast_costs_nothing_until_it_is_used(self, sparse_wave):
        """One propagation carries the expectation. The covariance is a
        history, and costs its propagations when it is applied."""
        model, _, prior, _, _ = sparse_wave
        _, _, counting = self.run(sparse_wave, 0, lambda prior: ExactCovariance())
        problem = counting_problem(counting, model, 2)
        state = KalmanFilter(problem, prior, covariance=ExactCovariance()).start()
        counting.count = 0
        ahead = state.forecast(0.3)
        assert counting.count == 1
        ahead.covariance(prior.sample(rng=np.random.default_rng(0)))
        assert counting.count == 3

    def test_an_application_of_an_exact_covariance_nests_its_solves(self, sparse_wave):
        """An analysis covariance applies the forecast covariance behind it
        twice and solves once, and the forecast covariance is the analysis
        before it between a propagator and its adjoint: with a solver that
        factorizes, whose solves apply nothing, the cost in propagations
        doubles and two are added, ``2 (c + 2)`` from ``c``; with one that
        iterates it more than doubles, and by more at every analysis."""
        prior = sparse_wave[2]
        probe = prior.sample(rng=np.random.default_rng(0))
        spent = {}
        for name, solver in (("direct", gi.CholeskySolver()), ("iterative", None)):
            _, result, counting = self.run(
                sparse_wave, 4, lambda prior: ExactCovariance(), solver=solver
            )
            spent[name] = []
            for analysis in result.analyses:
                # The factorization is made at the first application.
                analysis.covariance(probe)
                before = counting.count
                analysis.covariance(probe)
                spent[name].append(counting.count - before)
        expected = 0
        for count in spent["direct"]:
            expected = 2 * (expected + 2)
            assert count == expected
        for index, count in enumerate(spent["iterative"]):
            assert count > spent["direct"][index]
            if index:
                assert count > 2 * (spent["iterative"][index - 1] + 2)
        ratios = np.array(spent["iterative"]) / np.array(spent["direct"])
        assert np.all(np.diff(ratios) > 0.0)

    def test_the_dense_representation_costs_the_dimension_each_cycle(self, sparse_wave):
        model = sparse_wave[0]
        dimension = model.state_space.dim
        for cycles in (3, 6):
            count, _, _ = self.run(sparse_wave, cycles, lambda prior: DenseCovariance())
            assert count == cycles * (1 + 2 * dimension)
        # The backward pass assembles one adjoint covariance for each
        # interval between observations, and carries one vector back.
        count, _, _ = self.run(
            sparse_wave, 6, lambda prior: DenseCovariance(), smooth=True
        )
        assert count == 6 * (1 + 2 * dimension) + 5 * (1 + 2 * dimension)

    def test_the_low_rank_representation_costs_its_rank_each_cycle(self, sparse_wave):
        rank = 4
        for cycles in (3, 6, 12):
            count, _, _ = self.run(
                sparse_wave,
                cycles,
                lambda prior: LowRankCovariance(prior, rank=rank, stationary=True),
            )
            # The first forecast carries nothing, the second three
            # directions, and from then on the rank.
            assert count == cycles + 3 + rank * (cycles - 2)
            assert count <= cycles * (1 + rank)
        count, _, _ = self.run(
            sparse_wave,
            12,
            lambda prior: LowRankCovariance(prior, rank=rank, stationary=True),
            smooth=True,
        )
        assert count <= 12 * (1 + rank) + 11 * (1 + rank)

    @pytest.mark.parametrize("rank", [3, 8, 28])
    def test_a_forecast_on_a_fixed_background_costs_at_most_four_passes(
        self, sparse_wave, rank
    ):
        """The departure is carried at one propagation for each of its
        directions, and the sum of it and the mismatch compressed in four
        passes of at most ``min(r + 10, n)`` applications, each of two
        propagations. Fewer when the sum has not that rank: with the
        stationary covariance as the background, unclaimed, the mismatch is
        zero and the sum is the departure alone."""
        model, _, prior, _, _ = sparse_wave
        dimension = model.state_space.dim
        counting = CountingSystem(model)
        evaluate = model.displacement_space.point_evaluation_operator([0.4, 0.9, 1.5])
        observe = evaluate @ model.state_space.projection("displacement")
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 0.05)
        problem = AssimilationProblem(
            counting,
            [(time, LinearForwardProblem(observe, error=error)) for time in (0.3, 0.6)],
            process_error=model.process_error,
        )
        data = problem.simulate(prior, rng=np.random.default_rng(1)).data
        passes = 8 * min(rank + 10, dimension)
        spent = {}
        for name, background in (
            ("mismatched", 0.5 * prior.covariance),
            ("stationary, unclaimed", prior.covariance),
        ):
            low = LowRankCovariance(background, rank=rank, rng=np.random.default_rng(5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                state = KalmanFilter(problem, prior, covariance=low, **EXACT).start()
                state.analyze(data[0])
                carried = state.measure.covariance.rank
                counting.count = 0
                state.forecast(0.6)
            # One propagation carries the expectation.
            spent[name] = counting.count - 1 - carried
            assert spent[name] <= passes
            # The first pass is always made in full.
            assert spent[name] >= 2 * min(rank + 10, dimension)
        assert spent["stationary, unclaimed"] < spent["mismatched"]
        if rank + 10 <= dimension:
            assert spent["stationary, unclaimed"] < passes

    def test_the_exact_representation_is_the_dense_one_on_a_short_record(self, record):
        """Eight cycles of one reading each: the history is applied through
        eight nested analyses, and the laws are the dense representation's,
        draws included."""
        cycles = 8
        operator = LinearOperator.from_matrix(
            record.space,
            EuclideanSpace(1),
            np.array([[1.0, -0.5, 0.3]]),
            form="components",
        )
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(1), 0.2)
        times = record.start + 0.1 * np.arange(1, cycles + 1)
        problem = AssimilationProblem(
            record.system,
            [(time, LinearForwardProblem(operator, error=error)) for time in times],
            process_error=record.process_error,
            start=record.start,
        )
        prior = record.prior
        data = problem.simulate(prior, rng=np.random.default_rng(1)).data
        exact = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)(
            data
        )
        dense = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        assert exact.log_evidence.value == pytest.approx(
            dense.log_evidence.value, abs=1e-10
        )
        assert np.allclose(
            component_covariance(exact.analyses[-1]),
            component_covariance(dense.analyses[-1]),
            atol=1e-10,
        )
        draw = exact.analyses[-1].sample(rng=np.random.default_rng(2))
        assert np.all(np.isfinite(draw))

    def test_workers_change_nothing(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        serial = KalmanSmoother(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        assert DenseCovariance(n_jobs=2).n_jobs == 2
        for shared in (
            ExactCovariance(n_jobs=2),
            DenseCovariance(n_jobs=2),
            LowRankCovariance(record.stationary, rank=3, stationary=True, n_jobs=2),
        ):
            smoothed = KalmanSmoother(problem, prior, covariance=shared, **EXACT)(data)
            assert np.allclose(
                component_covariance(serial),
                component_covariance(smoothed),
                atol=1e-11,
            )
            assert smoothed.log_evidence.value == pytest.approx(
                serial.log_evidence.value, abs=1e-11
            )


# --------------------------------------------------------------------------- #
#        The analysis as a linear Gaussian inversion: nothing assembled       #
# --------------------------------------------------------------------------- #


class CountingObservation:
    """A linear observation that counts every application of it and of its
    adjoint."""

    def __init__(self, operator):
        self.applications = 0

        def value(x):
            self.applications += 1
            return operator(x)

        def adjoint(y):
            self.applications += 1
            return operator.adjoint(y)

        self.operator = LinearOperator.from_callables(
            operator.domain, operator.codomain, value, adjoint=adjoint
        )


class RecordingSolver(gi.CGSolver):
    """Conjugate gradients that note every operator they are asked to
    invert."""

    def __init__(self, name, log, **options):
        super().__init__(**options)
        self.name, self.log = name, log

    def _invert(self, operator):
        self.log.append((self.name, operator))
        return super()._invert(operator)


def many_data(record, count, *, solver=None):
    """The record's system observed once, by *count* readings with
    independent errors: far more data than the state has dimensions."""
    rng = np.random.default_rng(count)
    data_space = EuclideanSpace(count)
    operator = LinearOperator.from_matrix(
        record.space,
        data_space,
        rng.standard_normal((count, 3)) / np.sqrt(count),
        form="components",
    )
    counted = CountingObservation(operator)
    error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.3)
    forward = LinearForwardProblem(counted.operator, error=error)
    problem = AssimilationProblem(
        record.system,
        [(0.9, forward) if solver is None else (0.9, forward, solver)],
        process_error=record.process_error,
        start=record.start,
    )
    datum = problem.simulate(record.prior, rng=rng).data[0]
    return problem, counted, datum


class TestTheMatrixFreeDefault:
    """With no solver given an analysis is solved by conjugate gradients on
    a normal operator that is applied and never assembled."""

    @pytest.mark.parametrize("name", list(REPRESENTATIONS))
    def test_an_analysis_does_not_cost_the_number_of_data(self, name):
        """Thirty data and three hundred, of a state of twenty numbers, on
        dense metrics and through an error that is not diagonal: the normal
        operator has no more distinct eigenvalues than twenty-four whatever
        the number of data, the solver finds them, and the observation and
        its adjoint are applied no more often for ten times the data.
        Smoothing included."""
        spent = {}
        for count in (30, 300):
            setting = ManyData(count)
            operator, tally = setting.counted()
            representation = REPRESENTATIONS[name](setting)
            smoother = KalmanSmoother(
                setting.problem(operator), setting.prior, covariance=representation
            )
            smoothed = smoother([setting.datum])
            galerkin(smoothed.marginal(0))
            analysis = smoothed.filter_result.analyses[0]
            spent[count] = tally["value"] + tally["adjoint"]
            # And it is the analysis: to the default solver's tolerance.
            _, _, mean, covariance = setting.kalman()
            assert relative(analysis.expectation, mean) < 1e-5
            assert relative(component_covariance(analysis), covariance) < 1e-5
        assert spent[300] <= 1.2 * spent[30]
        # The control: a factorization assembles the operator, at one
        # application of the observation and one of its adjoint for each
        # datum.
        for count in (30, 300):
            setting = ManyData(count)
            operator, tally = setting.counted()
            representation = REPRESENTATIONS[name](setting)
            KalmanFilter(
                setting.problem(operator, solver=gi.CholeskySolver()),
                setting.prior,
                covariance=representation,
            )([setting.datum])
            assert tally["value"] + tally["adjoint"] >= 2 * count

    @pytest.mark.parametrize("name", list(REPRESENTATIONS))
    def test_many_data_are_the_analysis_a_factorization_gives(self, record, name):
        problem, _, datum = many_data(record, 300)
        results = [
            KalmanFilter(
                problem,
                record.prior,
                covariance=REPRESENTATIONS[name](record),
                solver=solver,
            )([datum]).analyses[0]
            for solver in (None, gi.CholeskySolver())
        ]
        assert np.allclose(results[0].expectation, results[1].expectation, atol=1e-7)
        assert np.allclose(
            component_covariance(results[0]),
            component_covariance(results[1]),
            atol=1e-7,
        )

    @pytest.mark.parametrize("metric", ["euclidean", "dense"])
    def test_it_is_the_batch_posterior_to_the_solver_s_tolerance(
        self, record, representation, metric, rng
    ):
        """Filter, smoother and evidence against the batch posterior, on a
        state space with a dense Gram matrix and a data space with or
        without one: to the default tolerance with the default solver, and
        closer with a tighter one. The exact representation nests its
        solves, and is given a record of three observations."""
        data_space = (
            record.data_space if metric == "euclidean" else make_dense_metric_space(2)
        )
        observations = []
        times = record.times
        if isinstance(representation, ExactCovariance):
            times = times[:3]
        for index, time in enumerate(times):
            operator = LinearOperator.from_matrix(
                record.space,
                data_space,
                rng.standard_normal((2, 3)),
                form="components",
            )
            error = gaussian(data_space, 0.05 * (1 + index) * spd_matrix(rng, 2))
            observations.append((time, LinearForwardProblem(operator, error=error)))
        problem = AssimilationProblem(
            record.system,
            observations,
            process_error=record.process_error,
            start=record.start,
        )
        prior = record.prior
        data = problem.simulate(prior, rng=rng).data
        inversion, reference = batch(problem, prior, data)
        expected = inversion.log_evidence(data).value
        for solver, atol in ((None, 1e-6), (gi.CGSolver(rtol=1e-13), 1e-10)):
            smoothed = KalmanSmoother(
                problem,
                prior,
                covariance=representation,
                solver=solver,
                evidence=True,
            )(data)
            assert np.allclose(
                component_covariance(smoothed),
                component_covariance(reference),
                atol=atol,
            )
            for mine, theirs in zip(smoothed.expectation, reference.expectation):
                assert np.allclose(mine, theirs, atol=atol)
            assert smoothed.log_evidence.value == pytest.approx(expected, abs=atol)
            last = smoothed.filter_result.analyses[-1]
            assert np.allclose(
                component_covariance(last),
                component_covariance(reference.marginal(len(data) - 1)),
                atol=atol,
            )

    def test_a_data_space_with_no_coordinates(self, record, rng):
        """Data that do no arithmetic, on a space with no component map and
        a weighted inner product: the analysis is the one on the weighted
        components, and the evidence, which then has no matrix to take a
        determinant of, is a stochastic estimate with its standard error."""
        weights = np.array([1.0, 2.0])
        data_space = OpaqueSpace(weights)
        rows = rng.standard_normal((2, 3))
        gram = gram_of(record.space)
        observe = LinearOperator.from_callables(
            record.space,
            data_space,
            lambda x: Opaque(rows @ x),
            adjoint=lambda y: np.linalg.solve(gram, rows.T @ (weights * y.data)),
        )
        # The covariance operator of components with covariance R is R G.
        error_covariance = 0.04 * spd_matrix(rng, 2)
        error = gi.GaussianMeasure(
            data_space,
            covariance=LinearOperator.self_adjoint(
                data_space,
                lambda y: Opaque(error_covariance @ (weights * y.data)),
                traits=Traits.POSITIVE_DEFINITE,
            ),
        )
        problem = AssimilationProblem(
            record.system,
            [(0.9, LinearForwardProblem(observe, error=error))],
            process_error=record.process_error,
            start=record.start,
        )
        datum = np.array([0.3, -0.2])
        duration = 0.9 - record.start
        mean, covariance, evidence = filter_reference(
            record.prior_mean,
            record.prior_covariance,
            [
                (
                    record.flow(duration),
                    record.noise_covariance(duration),
                    rows,
                    error_covariance,
                    datum,
                )
            ],
        )
        # The density is with respect to the volume of the data space's own
        # inner product, which is the components' times the root of det G.
        evidence -= 0.5 * np.log(weights).sum()
        options = {"samples": 2000, "rng": np.random.default_rng(1)}
        for build in (ExactCovariance, DenseCovariance):
            result = KalmanFilter(
                problem, record.prior, covariance=build(), evidence=options
            )([Opaque(datum)])
            analysis = result.analyses[0]
            assert np.allclose(analysis.expectation, mean, atol=1e-7)
            assert np.allclose(component_covariance(analysis), covariance, atol=1e-7)
            estimate = result.log_evidence
            assert estimate.standard_error > 0.0 and estimate.samples == 2000
            assert abs(estimate.value - evidence) < 4.0 * estimate.standard_error
            assert estimate.standard_error < 0.1
        # A solver that factorizes needs the components it has not got.
        with pytest.raises(TypeError, match="coordinate"):
            KalmanFilter(
                problem,
                record.prior,
                covariance=ExactCovariance(),
                solver=gi.CholeskySolver(),
            )([Opaque(datum)])

    @pytest.mark.parametrize("solver", [None, gi.CholeskySolver()])
    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_a_forecast_that_is_not_finite_is_refused(self, record, solver, build):
        """By name, and before a solver is given what is not a number: an
        expectation that has overflowed, or that the propagator takes past
        the largest number."""
        data = record.truth.data
        for mean in (np.array([np.inf, 0.0, 0.0]), np.array([np.nan, 0.0, 0.0])):
            prior = gaussian(record.space, record.prior_covariance, mean)
            kalman = KalmanFilter(
                record.problem, prior, covariance=build(), solver=solver
            )
            with np.errstate(invalid="ignore"):
                with pytest.raises(ValueError, match="expectation of the forecast"):
                    kalman(data)
        burst = AssimilationProblem(
            LinearAutonomousSystem(
                record.space,
                propagator=lambda duration: 1e200
                * LinearOperator.identity(record.space),
            ),
            record.observations,
            start=record.start,
        )
        prior = gaussian(record.space, record.prior_covariance, 1e200 * np.ones(3))
        state = KalmanFilter(burst, prior, covariance=build(), solver=solver).start()
        with np.errstate(over="ignore", invalid="ignore"):
            with pytest.raises(ValueError, match="expectation of the forecast"):
                state.analyze(data[0])
        assert state.count == 0

    def test_a_solve_that_returns_what_is_not_a_number_is_refused(self, record):
        """A solver that hands back an inverse without raising, whose
        solves are not numbers: the analysis is refused by name."""

        class Hollow(gi.CGSolver):
            def _invert(self, operator):
                return LinearOperator.self_adjoint(
                    operator.domain, lambda y: np.full(np.shape(y), np.nan)
                )

        # On Euclidean spaces, where nothing between the solve and the
        # filter looks at the numbers.
        space, data_space = EuclideanSpace(3), EuclideanSpace(2)
        observe = LinearOperator.from_matrix(
            space,
            data_space,
            np.array([[1.0, 0.5, 0.0], [0.0, 1.0, -0.5]]),
            form="components",
        )
        problem = AssimilationProblem(
            LinearAutonomousSystem(
                space, propagator=lambda duration: LinearOperator.identity(space)
            ),
            [
                (
                    0.0,
                    LinearForwardProblem(
                        observe,
                        error=gi.GaussianMeasure.from_standard_deviation(
                            data_space, 0.1
                        ),
                    ),
                )
            ],
        )
        prior = gi.GaussianMeasure.from_standard_deviation(space, 1.0)
        datum = np.array([0.3, -0.2])
        kalman = KalmanFilter(
            problem, prior, covariance=ExactCovariance(), solver=Hollow()
        )
        with pytest.raises(ValueError, match="expectation of the analysis is not"):
            kalman([datum])
        # The same problem with a solver that solves is taken.
        KalmanFilter(problem, prior, covariance=ExactCovariance())([datum])

    def test_data_that_are_not_finite_are_refused(self, record):
        problem, prior, data = record.problem, record.prior, record.truth.data
        for bad in (np.nan, np.inf):
            state = KalmanFilter(problem, prior, covariance=DenseCovariance()).start()
            with pytest.raises(ValueError, match="data of the observation are not"):
                state.analyze(np.array([bad, 0.0]))
            # The state is where it was, and takes the data it should have had.
            assert state.count == 0
            state.analyze(data[0])
            assert state.count == 1


class TestTheSolverOfAnObservation:
    """An observation's own solver is the one used, the filter's is the
    fallback, and the library's default the fallback of that."""

    def problem(self, record, solvers):
        return AssimilationProblem(
            record.system,
            [
                (time, forward) if solver is None else (time, forward, solver)
                for (time, forward), solver in zip(record.observations, solvers)
            ],
            process_error=record.process_error,
            start=record.start,
        )

    def test_each_analysis_is_solved_by_the_solver_it_should_be(
        self, record, representation
    ):
        log, made = [], []
        own = RecordingSolver("own", log, rtol=1e-12)
        fallback = RecordingSolver("fallback", log, rtol=1e-12)

        def factory(normal):
            made.append(normal)
            return RecordingSolver("made", log, rtol=1e-12)

        problem = self.problem(record, [None, own, factory, None, own])
        state = KalmanFilter(
            problem, record.prior, covariance=representation, solver=fallback
        ).start()
        used = []
        for datum in record.truth.data:
            del log[:]
            forecast = state.forecast(state.next_time)
            state.analyze(datum)
            # One inversion for each analysis, of that analysis's operator.
            assert len(log) == 1
            name, operator = log[0]
            used.append(name)
            assert isinstance(operator, NormalOperator)
            assert operator.prior is forecast
            index = state.count - 1
            assert operator.forward is problem.forward_problems[index].forward_operator
        assert used == ["fallback", "own", "made", "fallback", "own"]
        # The factory was handed the normal operator of its own time: the
        # one the solver it returned was then asked to invert.
        assert len(made) == 1 and isinstance(made[0], NormalOperator)
        assert made[0].forward is problem.forward_problems[2].forward_operator
        assert made[0].formalism == "data_space"
        # The answer is the one with no solver anywhere.
        plain = KalmanFilter(
            record.problem, record.prior, covariance=representation, **DIRECT
        )(record.truth.data)
        assert np.allclose(
            component_covariance(state.measure),
            component_covariance(plain.analyses[-1]),
            atol=1e-9,
        )
        assert np.allclose(
            state.measure.expectation, plain.analyses[-1].expectation, atol=1e-9
        )

    def test_with_no_solver_anywhere_it_is_the_inversion_s_default(self, record):
        state = KalmanFilter(
            record.problem, record.prior, covariance=DenseCovariance()
        ).start()
        state.analyze(record.truth.data[0])
        inversion = state._cycles[0].update.inversion
        default = gi.LinearGaussianInversion(
            record.problem.forward_problems[0], record.prior
        )
        assert type(inversion.solver) is type(default.solver) is gi.CGSolver
        assert inversion.solver.rtol == default.solver.rtol

    def test_the_smoother_solves_as_the_filter_does(self, record):
        log = []
        own = RecordingSolver("own", log, rtol=1e-12)
        fallback = RecordingSolver("fallback", log, rtol=1e-12)
        problem = self.problem(record, [own, None, None, own, None])
        smoother = KalmanSmoother(
            problem, record.prior, covariance=DenseCovariance(), solver=fallback
        )
        assert smoother.filter.solver is fallback
        smoothed = smoother(record.truth.data)
        assert [name for name, _ in log] == ["own", "fallback", "fallback", "own"] + [
            "fallback"
        ]
        _, reference = batch(record.problem, record.prior, record.truth.data)
        assert np.allclose(
            component_covariance(smoothed), component_covariance(reference), atol=1e-9
        )

    @pytest.mark.parametrize("where", ["filter", "observation"])
    def test_the_state_space_equations_give_the_same_analysis(self, record, where):
        """``ModelSpace`` solves ``P_f^-1 + H* R^-1 H`` on the state space.
        The dense representation holds a matrix and inverts it."""
        data = record.truth.data
        wrapped = gi.ModelSpace(gi.CholeskySolver())
        if where == "filter":
            problem, options = record.problem, {"solver": wrapped}
        else:
            problem = self.problem(record, [wrapped] * 5)
            options = {}
        _, reference = batch(record.problem, record.prior, data)
        inversion, _ = batch(record.problem, record.prior, data)
        smoothed = KalmanSmoother(
            problem,
            record.prior,
            covariance=DenseCovariance(),
            evidence=True,
            **options,
        )(data)
        assert np.allclose(
            component_covariance(smoothed), component_covariance(reference), atol=1e-9
        )
        for mine, theirs in zip(smoothed.expectation, reference.expectation):
            assert np.allclose(mine, theirs, atol=1e-9)
        assert smoothed.log_evidence.value == pytest.approx(
            inversion.log_evidence(data).value, abs=1e-9
        )
        # It was the state-space operator that was inverted.
        state = KalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **options
        ).start()
        state.analyze(data[0])
        normal = state._cycles[0].update.inversion.normal_operator
        assert normal.formalism == "model_space"
        assert normal.domain == record.space
        # And with a solver that iterates, or the default inside the wrapper.
        for inner in (gi.CGSolver(rtol=1e-13), None):
            result = KalmanFilter(
                record.problem,
                record.prior,
                covariance=DenseCovariance(),
                solver=gi.ModelSpace(inner),
            )(data)
            assert np.allclose(
                component_covariance(result.analyses[-1]),
                component_covariance(reference.marginal(4)),
                atol=1e-9 if inner is not None else 1e-6,
            )

    def test_many_data_solved_on_the_state_space(self, record):
        """Three hundred readings of three numbers: the equations of the
        state space are three by three, and assembling them applies the
        observation a few times, not three hundred."""
        problem, counted, datum = many_data(
            record, 300, solver=gi.ModelSpace(gi.CholeskySolver())
        )
        result = KalmanFilter(problem, record.prior, covariance=DenseCovariance())(
            [datum]
        )
        assert counted.applications < 30
        direct, _, _ = many_data(record, 300, solver=gi.CholeskySolver())
        expected = KalmanFilter(direct, record.prior, covariance=DenseCovariance())(
            [datum]
        )
        assert np.allclose(
            component_covariance(result.analyses[0]),
            component_covariance(expected.analyses[0]),
            atol=1e-10,
        )

    def test_a_representation_with_no_inverse_refuses_the_state_space(self, record):
        data = record.truth.data
        for build in (
            ExactCovariance(),
            LowRankCovariance(record.stationary, rank=3, stationary=True),
        ):
            kalman = KalmanFilter(
                record.problem,
                record.prior,
                covariance=build,
                solver=gi.ModelSpace(gi.CholeskySolver()),
            )
            with pytest.raises(ValueError, match="DenseCovariance.. holds a matrix"):
                kalman(data)
        # Exact data have no equations on the state space, and the
        # inversion says so.
        exact = AssimilationProblem(
            record.system,
            [(0.9, LinearForwardProblem(record.operators[0]))],
            process_error=record.process_error,
            start=record.start,
        )
        with pytest.raises(ValueError, match="needs an error measure"):
            KalmanFilter(
                exact,
                record.prior,
                covariance=DenseCovariance(),
                solver=gi.ModelSpace(None),
            )([data[0]])


class TestTheEvidenceIsAskedFor:
    def count_determinants(self, monkeypatch):
        import pygeoinf.numerics.functional_calculus as calculus

        calls = []
        original = calculus.log_determinant

        def counted(operator, /, **options):
            calls.append(options)
            return original(operator, **options)

        monkeypatch.setattr(calculus, "log_determinant", counted)
        return calls

    def test_without_it_no_determinant_is_taken(
        self, record, representation, monkeypatch
    ):
        calls = self.count_determinants(monkeypatch)
        problem, prior, data = record.problem, record.prior, record.truth.data
        result = KalmanFilter(problem, prior, covariance=representation)(data)
        assert result.log_evidence is None and result.log_evidence_increments is None
        KalmanSmoother(problem, prior, covariance=representation)(data)
        for evidence in (None, False):
            silent = KalmanFilter(
                problem, prior, covariance=representation, evidence=evidence
            )
            assert silent.evidence is None
            assert silent(data).log_evidence is None
        assert calls == []
        asked = KalmanFilter(problem, prior, covariance=representation, evidence=True)(
            data
        )
        assert len(calls) == len(data)
        assert len(asked.log_evidence_increments) == len(data)

    def test_it_costs_applications_that_the_analysis_does_not(self, record):
        """Thirty readings: the determinant of the default evidence is
        taken from the matrix of the normal operator, one application for
        each datum, which the analysis without it never makes."""
        spent = []
        for evidence in (None, True):
            problem, counted, datum = many_data(record, 30)
            KalmanFilter(
                problem, record.prior, covariance=DenseCovariance(), evidence=evidence
            )([datum])
            spent.append(counted.applications)
        assert spent[1] >= spent[0] + 2 * 30

    def test_the_options_are_those_of_the_inversion_s_evidence(
        self, record, monkeypatch
    ):
        calls = self.count_determinants(monkeypatch)
        problem, prior, data = record.problem, record.prior, record.truth.data
        inversion, _ = batch(problem, prior, data)
        expected = inversion.log_evidence(data).value
        del calls[:]
        exact = KalmanFilter(
            problem, prior, covariance=DenseCovariance(), evidence={"method": "dense"}
        )(data)
        assert all(call["method"] == "dense" for call in calls)
        assert exact.log_evidence.value == pytest.approx(expected, abs=1e-6)
        assert exact.log_evidence.standard_error == 0.0
        # A stochastic determinant at every analysis: an estimate with a
        # standard error, the total's the root of the sum of their squares.
        options = {
            "method": "stochastic",
            "samples": 400,
            "rng": np.random.default_rng(3),
        }
        del calls[:]
        result = KalmanFilter(
            problem, prior, covariance=DenseCovariance(), evidence=options
        )(data)
        assert len(calls) == len(data)
        assert all(call["method"] == "stochastic" for call in calls)
        assert all(call["samples"] == 400 for call in calls)
        increments = result.log_evidence_increments
        errors = np.array([increment.standard_error for increment in increments])
        assert np.all(errors > 0.0)
        total = result.log_evidence
        assert isinstance(total, Estimate)
        assert total.standard_error == pytest.approx(np.sqrt(np.sum(errors**2)))
        assert total.value == pytest.approx(
            sum(increment.value for increment in increments)
        )
        assert abs(total.value - expected) < 4.0 * total.standard_error
        assert total.standard_error < 0.2
        for mine, theirs in zip(increments, exact.log_evidence_increments):
            assert abs(mine.value - theirs.value) < 4.5 * mine.standard_error
        # The analyses do not depend on how the evidence was computed.
        assert np.allclose(
            component_covariance(result.analyses[-1]),
            component_covariance(exact.analyses[-1]),
            atol=1e-12,
        )

    def test_what_is_not_a_way_to_ask(self, record):
        for evidence in ("dense", 1, ["method"]):
            with pytest.raises(TypeError, match="evidence= is None or False"):
                KalmanFilter(
                    record.problem,
                    record.prior,
                    covariance=DenseCovariance(),
                    evidence=evidence,
                )


class TestAStochasticEvidenceIsOneAnswer:
    """An evidence with a log-determinant that is estimated draws from
    streams fixed when the filter is built: called again, the filter gives
    the same evidence, and no generator is drawn from."""

    def build(self, record, **options):
        evidence = {"method": "stochastic", "samples": 30, **options}
        return KalmanFilter(
            record.problem,
            record.prior,
            covariance=DenseCovariance(),
            evidence=evidence,
            **DIRECT,
        )

    @pytest.mark.parametrize("seeded", [True, False])
    def test_a_filter_called_three_times_gives_one_evidence(self, record, seeded):
        options = {"rng": np.random.default_rng(8)} if seeded else {}
        kalman = self.build(record, **options)
        results = [kalman(record.truth.data) for _ in range(3)]
        first = results[0].log_evidence
        assert first.standard_error > 0.0
        for result in results[1:]:
            assert result.log_evidence.value == first.value
            assert result.log_evidence.standard_error == first.standard_error
            for mine, theirs in zip(
                result.log_evidence_increments, results[0].log_evidence_increments
            ):
                assert mine.value == theirs.value

    def test_each_observation_has_a_stream_of_its_own(self, record, monkeypatch):
        """The generator each determinant is estimated with: another for
        each observation, and the same ones when the filter is called
        again."""
        import pygeoinf.numerics.functional_calculus as calculus

        handed = []
        original = calculus.log_determinant

        def noting(operator, /, **options):
            handed.append(options["rng"].bit_generator.seed_seq.spawn_key)
            return original(operator, **options)

        monkeypatch.setattr(calculus, "log_determinant", noting)
        kalman = self.build(record, rng=np.random.default_rng(8))
        kalman(record.truth.data)
        first = list(handed)
        assert len(first) == len(record.truth.data) == len(set(first))
        del handed[:]
        kalman(record.truth.data)
        assert handed == first

    def test_the_seed_is_the_generator_s_and_another_gives_another(self, record):
        data = record.truth.data
        mine = self.build(record, rng=np.random.default_rng(8))(data).log_evidence
        same = self.build(record, rng=np.random.default_rng(8))(data).log_evidence
        other = self.build(record, rng=np.random.default_rng(9))(data).log_evidence
        assert mine.value == same.value and mine.value != other.value
        # Without a generator the seed is fresh entropy, taken once.
        fresh = [self.build(record)(data).log_evidence.value for _ in range(2)]
        assert fresh[0] != fresh[1]

    def test_the_generator_is_read_for_a_seed_and_not_drawn_from(self, record):
        generator = np.random.default_rng(8)
        before = generator.bit_generator.state
        kalman = self.build(record, rng=generator)
        kalman(record.truth.data)
        kalman(record.truth.data)
        assert generator.bit_generator.state == before
        assert kalman.evidence["rng"] is generator
        with pytest.raises(TypeError, match="rng of evidence= is a numpy Generator"):
            self.build(record, rng=3)

    def test_the_smoother_s_evidence_repeats_itself_too(self, record):
        data = record.truth.data
        smoother = KalmanSmoother(
            record.problem,
            record.prior,
            covariance=DenseCovariance(),
            evidence={"method": "stochastic", "samples": 30},
            **DIRECT,
        )
        values = [smoother.log_evidence(data).value for _ in range(3)]
        assert values[0] == values[1] == values[2]
        assert smoother(data).log_evidence.value == values[0]
        # Options given with the call replace the smoother's own, and are
        # the options used: a generator among them seeds that call.
        seeded = [
            smoother.log_evidence(
                data, method="stochastic", samples=30, rng=np.random.default_rng(seed)
            ).value
            for seed in (1, 1, 2)
        ]
        assert seeded[0] == seeded[1] and seeded[0] != seeded[2]
        exact = smoother.log_evidence(data, method="dense")
        assert exact.standard_error == 0.0
        more = smoother.log_evidence(data, method="stochastic", samples=400)
        assert 0.0 < more.standard_error < smoother.log_evidence(data).standard_error
        # A smoother built with no evidence computes it when it is asked.
        plain = KalmanSmoother(
            record.problem, record.prior, covariance=DenseCovariance(), **DIRECT
        )
        assert plain.log_evidence(data).value == pytest.approx(exact.value, rel=1e-12)
        repeated = [
            plain.log_evidence(data, method="stochastic", samples=30).value
            for _ in range(2)
        ]
        assert repeated[0] == repeated[1]

    def test_its_standard_error_is_the_size_of_its_error(self, record):
        """Over sixty seeds the error of the estimate, in its own standard
        errors, has no mean to speak of and a spread near one."""
        data = record.truth.data[:2]
        problem = AssimilationProblem(
            record.system,
            record.observations[:2],
            process_error=record.process_error,
            start=record.start,
        )
        exact = KalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **EXACT
        )(data).log_evidence.value
        scores = []
        for seed in range(60):
            estimate = KalmanFilter(
                problem,
                record.prior,
                covariance=DenseCovariance(),
                evidence={
                    "method": "stochastic",
                    "samples": 40,
                    "rng": np.random.default_rng(seed),
                },
                **DIRECT,
            )(data).log_evidence
            scores.append((estimate.value - exact) / estimate.standard_error)
        scores = np.array(scores)
        assert abs(scores.mean()) < 0.5
        assert 0.6 < scores.std() < 1.5


def spoiling(operator):
    """The same linear operator, built from functions that overwrite the
    vector they are given with what cannot be mistaken for it once they
    have their answer: what an operator that works in place does to its
    argument."""

    def value(x):
        image = np.array(operator(x.copy()))
        x[...] = np.nan
        return image

    def adjoint(y):
        image = np.array(operator.adjoint(y.copy()))
        y[...] = np.nan
        return image

    return LinearOperator.from_callables(
        operator.domain, operator.codomain, value, adjoint=adjoint
    )


class TestOperatorsThatWorkInPlace:
    """A propagator, an input operator and an observation that overwrite
    their arguments are applied to copies: the run is the one the same
    operators make without doing so, and the prior is left as it was."""

    def problems(self, record, rng):
        """The record's problem with inputs that enter through an operator,
        twice: with plain operators, and with ones that spoil what they are
        given."""
        inputs = EuclideanSpace(2)
        enter = LinearOperator.from_matrix(
            inputs, record.space, rng.standard_normal((3, 2)), form="components"
        )
        noise = gi.GaussianMeasure.from_covariance_matrix(
            inputs, np.array([[0.3, 0.1], [0.1, 0.2]]), form="galerkin"
        )
        built = []
        for wrap in (lambda operator: operator, spoiling):
            system = AdditiveDrivenSystem(
                LinearAutonomousSystem(
                    record.space,
                    propagator=lambda duration, wrap=wrap: wrap(
                        record.propagator(duration)
                    ),
                ),
                input_operator=wrap(enter),
            )
            observations = [
                (
                    time,
                    LinearForwardProblem(wrap(forward.forward_operator), error=error),
                )
                for (time, forward), error in zip(record.observations, record.errors)
            ]
            built.append(
                AssimilationProblem(
                    system, observations, process_error=noise, start=record.start
                )
            )
        return built

    @pytest.mark.parametrize("name", list(REPRESENTATIONS))
    @pytest.mark.parametrize("solver", [None, gi.CholeskySolver()])
    def test_the_run_and_the_prior_are_untouched(self, record, name, solver, rng):
        plain, spoiled = self.problems(record, rng)
        data = plain.simulate(record.prior, rng=np.random.default_rng(6)).data
        if name == "exact":
            data = data[:3]
        prior = gaussian(record.space, record.prior_covariance, record.prior_mean)
        results = []
        # One representation for the three runs: a low-rank one draws its
        # probes from its own seed.
        representation = REPRESENTATIONS[name](record)
        for problem in (plain, spoiled, spoiled):
            smoother = KalmanSmoother(
                AssimilationProblem(
                    problem.system,
                    problem.observations[: len(data)],
                    process_error=problem.process_error,
                    start=problem.start,
                ),
                prior,
                covariance=representation,
                solver=solver,
                include_start=True,
            )
            results.append(smoother(data))
            assert np.array_equal(prior.expectation, record.prior_mean)
        # The plain operators are matrices and multiply as matrices, so the
        # two runs agree to rounding and not bit for bit; the spoiling
        # operators run twice agree bit for bit.
        plainly, spoiled, again = results
        laws = [
            *zip(spoiled.marginals, plainly.marginals),
            *zip(spoiled.filter_result.analyses, plainly.filter_result.analyses),
        ]
        for mine, theirs in laws:
            assert relative(mine.expectation, theirs.expectation) < 1e-9
            assert relative(galerkin(mine), galerkin(theirs)) < 1e-9
        for mine, theirs in zip(again.marginals, spoiled.marginals):
            assert np.array_equal(mine.expectation, theirs.expectation)
            assert np.array_equal(galerkin(mine), galerkin(theirs))

    def test_the_control_spoils_what_it_is_given(self, record):
        operator = spoiling(record.operators[0])
        vector = record.prior_mean.copy()
        operator(vector)
        assert np.all(np.isnan(vector))


class TestTheLowRankAnalysisWhereItTruncates:
    """Forty data of a state of twenty numbers, held to a rank of two or of
    six: the probes of an analysis span fewer directions than the reduction
    has, so the randomized compression drops some of it. What is held is
    still never below the exact covariance, to the accuracy of the solves,
    and never above the background."""

    def analysis(self, setting, rank, *, solver, seed=0, prior=None):
        representation = LowRankCovariance(
            setting.stationary,
            rank=rank,
            stationary=True,
            rng=np.random.default_rng(seed),
        )
        prior = setting.stationary if prior is None else prior
        result = KalmanFilter(
            setting.problem(solver=solver), prior, covariance=representation
        )([setting.datum])
        return result.analyses[0]

    def gap(self, setting, analysis, prior_covariance):
        """The smallest eigenvalue of the held covariance less the exact
        one, and the largest of the held less the background, each over the
        largest eigenvalue of the exact covariance, in the state's own
        metric."""
        _, _, mean, exact = setting.kalman(
            np.zeros(setting.space.dim), prior_covariance
        )
        gram = gram_of(setting.space)
        held = galerkin(analysis)
        scale = eigh(gram @ exact @ gram, gram, eigvals_only=True)[-1]
        below = eigh(held - gram @ exact @ gram, gram, eigvals_only=True)[0]
        background = gram @ setting.stationary_covariance @ gram
        above = eigh(held - background, gram, eigvals_only=True)[-1]
        return below / scale, above / scale, mean

    @pytest.mark.parametrize("rank", [2, 6])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("share", [1.0, 0.5])
    def test_it_is_conservative_with_a_factorization(self, rank, seed, share):
        setting = ManyData(40)
        prior_covariance = share * setting.stationary_covariance
        prior = gaussian(setting.space, prior_covariance)
        analysis = self.analysis(
            setting, rank, solver=gi.CholeskySolver(), seed=seed, prior=prior
        )
        assert isinstance(analysis.covariance, BackgroundPlusLowRank)
        assert analysis.covariance.rank == rank
        below, above, _ = self.gap(setting, analysis, prior_covariance)
        assert below > -1e-10 and above < 1e-10
        # And it has dropped something: the exact covariance is further
        # below it than rounding.
        _, _, _, exact = setting.kalman(np.zeros(20), prior_covariance)
        assert relative(component_covariance(analysis), exact) > 1e-3

    @pytest.mark.parametrize("rtol", [1e-8, 1e-11])
    def test_with_an_iterative_solver_it_is_conservative_to_its_tolerance(self, rtol):
        """The compression is of what the solves returned: the held
        covariance falls below the exact one by no more than the solver's
        relative tolerance times a modest factor."""
        setting = ManyData(40)
        analysis = self.analysis(setting, 4, solver=gi.CGSolver(rtol=rtol))
        below, above, _ = self.gap(setting, analysis, setting.stationary_covariance)
        assert below > -1e3 * rtol and above < 1e3 * rtol
        # The default is conjugate gradients at a tolerance of 1e-8.
        default = self.analysis(setting, 4, solver=None)
        below, _, _ = self.gap(setting, default, setting.stationary_covariance)
        assert below > -1e-5

    def test_a_loose_solve_can_break_it(self):
        """The control: with solves good to a part in ten the held
        covariance is below the exact one by far more than rounding."""
        setting = ManyData(40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            analysis = self.analysis(setting, 4, solver=gi.CGSolver(rtol=1e-1))
        below, _, _ = self.gap(setting, analysis, setting.stationary_covariance)
        assert below < -1e-4

    def test_the_answer_is_its_seed_s(self):
        """Where the basis does not span the range the analysis depends on
        the probes: the same seed gives the same law, another gives another,
        and at a rank that holds everything none of it matters."""
        setting = ManyData(40)
        solver = gi.CholeskySolver()
        first = self.analysis(setting, 4, solver=solver, seed=1)
        again = self.analysis(setting, 4, solver=solver, seed=1)
        other = self.analysis(setting, 4, solver=solver, seed=2)
        assert np.array_equal(galerkin(first), galerkin(again))
        assert relative(galerkin(first), galerkin(other)) > 1e-6
        full = [self.analysis(setting, 20, solver=solver, seed=seed) for seed in (1, 2)]
        assert relative(galerkin(full[0]), galerkin(full[1])) < 1e-10
        _, _, mean, exact = setting.kalman(np.zeros(20), setting.stationary_covariance)
        assert relative(component_covariance(full[0]), exact) < 1e-9
        assert relative(full[0].expectation, mean) < 1e-10


class TestTheSmootherWithAnErrorThatIsNotCentered:
    """One observation through an error with an expectation, after an
    interval: the smoothed state at the observation is the analysis, and at
    the start it is the prior moved by the same innovation, in which the
    error's expectation is subtracted from the data."""

    @pytest.mark.parametrize("name", list(REPRESENTATIONS))
    def test_the_smoothed_expectations_are_those_by_hand(self, name):
        setting = ManyData(5)
        smoothed = KalmanSmoother(
            setting.problem(),
            setting.prior,
            covariance=REPRESENTATIONS[name](setting),
            include_start=True,
            **DIRECT,
        )([setting.datum])
        forecast_mean, forecast, mean, _ = setting.kalman()
        read, flow = setting.read, setting.flow
        spread = read @ forecast @ read.T + setting.error_covariance
        innovation = setting.datum - read @ forecast_mean - setting.error_mean
        start = setting.prior_mean + setting.prior_covariance @ flow.T @ read.T @ (
            np.linalg.solve(spread, innovation)
        )
        tolerance = 1e-9 if name.startswith("low rank") else 1e-10
        assert relative(smoothed.marginal(1).expectation, mean) < tolerance
        assert relative(smoothed.marginal(0).expectation, start) < tolerance
        # The control: with the expectation left in the innovation the
        # start would be moved elsewhere.
        wrong = setting.prior_mean + setting.prior_covariance @ flow.T @ read.T @ (
            np.linalg.solve(spread, innovation + setting.error_mean)
        )
        assert relative(wrong, start) > 1e-3


# --------------------------------------------------------------------------- #
#                                   Refusals                                  #
# --------------------------------------------------------------------------- #


class TestWhatIsRefused:
    def test_a_filter_with_no_representation_lists_the_choices(self, record):
        for build in (KalmanFilter, KalmanSmoother):
            with pytest.raises(TypeError, match="no default") as refusal:
                build(record.problem, record.prior)
            message = str(refusal.value)
            for name in ("ExactCovariance", "DenseCovariance", "LowRankCovariance"):
                assert name in message
            with pytest.raises(TypeError, match="not a str") as refusal:
                build(record.problem, record.prior, covariance="dense")
            assert "LowRankCovariance" in str(refusal.value)

    def test_a_nonlinear_system(self, record):
        space = record.space
        cubic = Operator.from_callables(space, space, lambda x: x - 0.1 * x**3)
        system = DynamicalSystem(space, propagator=lambda t, s: cubic)
        problem = AssimilationProblem(
            system,
            record.observations,
            process_error=record.process_error,
            start=record.start,
        )
        with pytest.raises(TypeError, match="not all of this problem's are linear"):
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)

    def test_a_nonlinear_observation(self, record):
        space = record.space
        squares = Operator.from_callables(space, EuclideanSpace(3), lambda x: x**2)
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 0.1)
        problem = AssimilationProblem(
            record.system,
            [(0.5, ForwardProblem(squares, error=error))],
            process_error=record.process_error,
            start=record.start,
        )
        with pytest.raises(TypeError, match="linear"):
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)

    def test_an_evolution_that_is_linear_only_between_observations(self, record):
        """Linear over the problem's own intervals and not over another:
        the forecast that meets the nonlinear one says so."""
        space = record.space
        cubic = Operator.from_callables(space, space, lambda x: x - 0.1 * x**3)
        observed = {round(t - s, 9) for t, s in record.problem.intervals}

        def propagator(t, s):
            if round(t - s, 9) in observed:
                return record.propagator(t - s)
            return cubic

        problem = AssimilationProblem(
            DynamicalSystem(space, propagator=propagator),
            record.observations,
            process_error=record.process_error,
            start=record.start,
        )
        state = KalmanFilter(
            problem, record.prior, covariance=ExactCovariance(), **EXACT
        ).start()
        with pytest.raises(TypeError, match="is not linear"):
            state.forecast(0.33)

    def test_set_valued_uncertainties(self, record):
        space = record.space
        ball = Ball(space, radius=1.0)
        problem = AssimilationProblem(
            record.system,
            record.observations,
            process_error=ball,
            start=record.start,
        )
        with pytest.raises(TypeError, match="process uncertainty") as refusal:
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)
        assert "Ball" in str(refusal.value)

        confined = LinearForwardProblem(
            record.operators[0], error=Ball(EuclideanSpace(2), radius=0.1)
        )
        problem = AssimilationProblem(
            record.system,
            [record.observations[0], (0.9, confined)],
            process_error=record.process_error,
            start=record.start,
        )
        with pytest.raises(TypeError, match="Observation 1") as refusal:
            KalmanSmoother(problem, record.prior, covariance=DenseCovariance(), **EXACT)
        assert "set-valued" in str(refusal.value)

    def test_a_prior_that_is_not_a_gaussian_on_the_state_space(self, record):
        mixture = gi.GaussianMixture([record.prior, record.stationary])
        with pytest.raises(TypeError, match="GaussianMeasure"):
            KalmanFilter(record.problem, mixture, covariance=ExactCovariance(), **EXACT)
        elsewhere = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 1.0)
        with pytest.raises(ValueError, match="state space"):
            KalmanFilter(
                record.problem, elsewhere, covariance=ExactCovariance(), **EXACT
            )
        only_precision = gi.GaussianMeasure(
            record.space, precision=LinearOperator.identity(record.space)
        )
        with pytest.raises(ValueError, match="no covariance operator"):
            KalmanFilter(
                record.problem, only_precision, covariance=ExactCovariance(), **EXACT
            )

    def test_an_uncertainty_given_by_its_precision_alone(self, record):
        def precision_only(space):
            return gi.GaussianMeasure(space, precision=LinearOperator.identity(space))

        problem = AssimilationProblem(
            record.system,
            record.observations,
            process_error=precision_only(record.space),
            start=record.start,
        )
        with pytest.raises(ValueError, match="process noise"):
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)
        observation = LinearForwardProblem(
            record.operators[0], error=precision_only(record.data_space)
        )
        problem = AssimilationProblem(
            record.system,
            [(0.5, observation)],
            process_error=record.process_error,
            start=record.start,
        )
        with pytest.raises(ValueError, match="error of observation 0"):
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)

    def test_inputs_with_no_uncertainty(self, record):
        problem = AssimilationProblem(
            AdditiveDrivenSystem(record.system),
            record.observations,
            start=record.start,
        )
        with pytest.raises(ValueError, match="process_error"):
            KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)

    def test_a_smoother_with_nothing_to_condition_on(self, record):
        problem = AssimilationProblem(
            record.system, [], process_error=record.process_error
        )
        KalmanFilter(problem, record.prior, covariance=ExactCovariance(), **EXACT)
        with pytest.raises(ValueError, match="no observations"):
            KalmanSmoother(problem, record.prior, covariance=ExactCovariance(), **EXACT)


class TestTheFreeForecastBackground:
    """The free forecast of the prior as the background: carried by the
    forecasts, it asks for no stationary measure, and the covariance held
    lies between the exact one and the free forecast whatever the rank."""

    @pytest.fixture(scope="class")
    def wide(self, sparse_wave):
        """A prior twice the stationary measure's size, which the system does
        not leave where it is, and the exact filter from it."""
        model, problem, prior, data, _ = sparse_wave
        start = 2.0 * prior
        exact = KalmanFilter(problem, start, covariance=DenseCovariance(), **EXACT)(
            data
        )
        return model, problem, start, data, exact

    @pytest.mark.parametrize("rank", [1, 3, 6, 11])
    def test_it_lies_between_the_exact_covariance_and_the_free_forecast(
        self, wide, rank
    ):
        model, problem, start, data, exact = wide
        low = LowRankCovariance.free_forecast(rank=rank, rng=np.random.default_rng(3))
        result = KalmanFilter(problem, start, covariance=low, **EXACT)(data)
        for mine, theirs in zip(
            result.forecasts + result.analyses, exact.forecasts + exact.analyses
        ):
            held = mine.covariance
            assert isinstance(held, BackgroundPlusLowRank)
            assert held.rank <= rank
            assert np.all(held.eigenvalues <= 0.0)
            assert smallest(mine, theirs) > -ROUNDING
        # A truncation: something was given up.
        assert (
            np.abs(galerkin(result.analyses[-1]) - galerkin(exact.analyses[-1])).max()
            > 1e-4
        )

    def test_with_every_datum_held_it_is_the_exact_filter(self, wide):
        model, problem, start, data, exact = wide
        low = LowRankCovariance.free_forecast(rank=18, rng=np.random.default_rng(3))
        result = KalmanFilter(problem, start, covariance=low, **EXACT)(data)
        space = model.state_space
        for mine, theirs in zip(
            result.forecasts + result.analyses, exact.forecasts + exact.analyses
        ):
            assert np.abs(galerkin(mine) - galerkin(theirs)).max() < 1e-11
            assert space.norm(
                space.subtract(mine.expectation, theirs.expectation)
            ) < 1e-9 * max(space.norm(theirs.expectation), 1.0)
        assert abs(result.log_evidence.value - exact.log_evidence.value) < 1e-9

    def test_before_any_datum_the_forecast_is_all_background(self, wide):
        """The first forecast is the prior carried with the noise and no
        data: the free forecast itself, with no departure from it."""
        model, problem, start, data, exact = wide
        low = LowRankCovariance.free_forecast(rank=2)
        result = KalmanFilter(problem, start, covariance=low, **EXACT)(data)
        first = result.forecasts[0]
        assert first.covariance.rank == 0
        assert np.abs(galerkin(first) - galerkin(exact.forecasts[0])).max() < 1e-11

    def test_from_a_stationary_prior_it_is_the_stationary_background(self, sparse_wave):
        model, problem, prior, data, _ = sparse_wave
        free = LowRankCovariance.free_forecast(rank=6, rng=np.random.default_rng(4))
        fixed = LowRankCovariance(
            prior, rank=6, stationary=True, rng=np.random.default_rng(4)
        )
        first = KalmanFilter(problem, prior, covariance=free, **EXACT)(data)
        second = KalmanFilter(problem, prior, covariance=fixed, **EXACT)(data)
        for one, other in zip(first.analyses, second.analyses):
            assert np.abs(galerkin(one) - galerkin(other)).max() < 1e-10

    def test_the_background_is_the_free_forecast_at_every_step(self, wide):
        """The prior carried with the noise and no data, the forecast of a
        filter that takes none, at every forecast and analysis."""
        model, problem, start, data, _ = wide
        low = LowRankCovariance.free_forecast(rank=3, rng=np.random.default_rng(3))
        result = KalmanFilter(problem, start, covariance=low, **EXACT)(data)
        free = KalmanFilter(problem, start, covariance=DenseCovariance(), **EXACT)
        state = free.start()
        space = model.state_space
        for time, forecast, analysis in zip(
            problem.times, result.forecasts, result.analyses
        ):
            expected = galerkin(state.forecast(time))
            for law in (forecast, analysis):
                background = gi.GaussianMeasure(
                    space, covariance=law.covariance.background, unsafe=True
                )
                assert np.abs(galerkin(background) - expected).max() < 1e-11

    @pytest.mark.parametrize("rank", [6, 18])
    def test_a_smoother_takes_it(self, wide, rank):
        """Exact where the rank holds every datum, and never understating
        where it does not."""
        model, problem, start, data, _ = wide
        exact = KalmanSmoother(
            problem, start, covariance=DenseCovariance(), include_start=True, **EXACT
        )(data)
        low = LowRankCovariance.free_forecast(rank=rank, rng=np.random.default_rng(5))
        smoothed = KalmanSmoother(
            problem, start, covariance=low, include_start=True, **EXACT
        )(data)
        for mine, theirs in zip(smoothed.marginals, exact.marginals):
            if rank == 18:
                assert np.abs(galerkin(mine) - galerkin(theirs)).max() < 1e-10
            else:
                assert smallest(mine, theirs) > -ROUNDING

    def test_it_is_not_claimed_stationary(self):
        assert LowRankCovariance.free_forecast(rank=2).is_free_forecast
        assert "free-forecast" in repr(LowRankCovariance.free_forecast(rank=2))


class TestTheReductionFormedFromItsRange:
    """Where the data are few the reduction is formed from ``P_f H*`` and
    ``S^-1``, at one application of the forecast covariance a datum: on
    dense metrics for the state and for the data, where the data space's
    Gram matrix enters the formula."""

    def test_it_is_the_exact_filter_on_dense_metrics(self, monkeypatch):
        # The reduction is formed from its range here, never probed.
        def probed(*_args, **_kwargs):
            raise AssertionError("the reduction was probed")

        monkeypatch.setattr(LowRankCovariance, "_from_below", probed)
        rng = np.random.default_rng(21)
        space = make_dense_metric_space(6)
        data_space = make_dense_metric_space(2)
        propagation = 0.8 * np.linalg.qr(rng.standard_normal((6, 6)))[0]
        system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, propagation, form="components"
            ),
        )
        observe = LinearOperator.from_matrix(
            space, data_space, rng.standard_normal((2, 6)), form="components"
        )
        error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.3)
        forward = LinearForwardProblem(observe, error=error)
        noise = gi.GaussianMeasure.from_standard_deviation(space, 0.2)
        problem = AssimilationProblem(
            system,
            [(t, forward, gi.CholeskySolver()) for t in (1.0, 2.0, 3.0)],
            process_error=noise,
        )
        prior = gi.GaussianMeasure.from_standard_deviation(space, 1.0)
        data = problem.simulate(prior, rng=rng).data
        exact = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        low = KalmanFilter(
            problem,
            prior,
            covariance=LowRankCovariance.free_forecast(rank=6),
            **EXACT,
        )(data)
        for mine, theirs in zip(low.analyses, exact.analyses):
            assert np.abs(galerkin(mine) - galerkin(theirs)).max() < 1e-10
            assert (
                relative(
                    space.to_components(mine.expectation),
                    space.to_components(theirs.expectation),
                )
                < 1e-10
            )
