"""The ensemble Kalman filter, its measures, kernels and localization.

An ensemble filter is exact for nothing at a finite size, so it is held to
identities that are: given its forecast ensemble, the square-root form's
analysis has the Kalman expectation and covariance of that ensemble's own
moments, and the stochastic form's members are the forecast members moved
by the same Kalman operator toward data perturbed by draws that can be read
back. Both are formed a second way on the covariance of the components with
plain linear algebra, on state and data spaces with dense Gram matrices,
where an ensemble covariance is an operator in the space's inner product and
not the matrix of the components' outer products. Convergence to the Kalman
filter is then a statement at the Monte Carlo rate, on fixed seeds, with
controls that break it.

Every comparison is relative to the size of what is compared.
"""

import joblib
import numpy as np
import pytest
from numpy.random import Generator

import pygeoinf as gi
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    AutonomousSystem,
    DampedAdvection,
    DenseCovariance,
    EnsembleFilterResult,
    EnsembleKalmanFilter,
    EnsembleMeasure,
    Filter,
    FilterResult,
    KalmanFilter,
    LinearAutonomousSystem,
    Localization,
    Lorenz96,
    MarkovKernel,
    StochasticSystem,
)
from pygeoinf.geometry import Ball
from pygeoinf.inference import ForwardProblem, LinearForwardProblem
from pygeoinf.numerics.normal import NormalOperator
from pygeoinf.numerics.randomized import Estimate
from pygeoinf.symmetric_space import circle
from pygeoinf.traits import Traits

from .conftest import make_dense_metric_space, spd_matrix
from .doubles import Opaque, OpaqueSpace
from .test_assimilation import ManyData, component_covariance, gaussian
from .test_assimilation_kalman import EXACT, Record, galerkin

#: Agreement to rounding, relative to the size of what is compared.
ROUNDING = 1e-10
FORMS = ("stochastic", "square_root")


def difference(first, second):
    """The size of the difference of two arrays, relative to the larger."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    scale = max(np.linalg.norm(first), np.linalg.norm(second))
    return 0.0 if scale == 0.0 else np.linalg.norm(first - second) / scale


def stacked(ensemble):
    """The members of an ensemble on an array space, one to a row."""
    return np.array(ensemble.members)


def sample_covariance(rows):
    """The unbiased covariance matrix of the components, from members given
    one to a row."""
    anomalies = rows - rows.mean(axis=0)
    return anomalies.T @ anomalies / (len(rows) - 1)


def same_members(first, second):
    """Two ensembles hold the same members, bit for bit."""
    return all(
        np.array_equal(mine, theirs)
        for mine, theirs in zip(first.members, second.members, strict=True)
    )


class Dense:
    """A stable linear system on a dense metric, observed in a data space
    with a dense metric, through errors that are not centered.

    Every matrix is of components: ``flow`` and ``observe`` those of the
    operators, and the covariances those of the components of a draw.
    """

    start = 0.0
    times = (0.0, 0.4, 0.9)

    def __init__(self):
        rng = np.random.default_rng(41)
        self.space = space = make_dense_metric_space(4)
        self.data_space = data_space = make_dense_metric_space(3)
        self.flow = 0.9 * np.linalg.qr(rng.standard_normal((4, 4)))[0]
        self.observe = rng.standard_normal((3, 4))
        self.noise_covariance = 0.05 * spd_matrix(rng, 4, shift=1.0)
        self.error_covariance = 0.1 * spd_matrix(rng, 3, shift=1.0)
        self.error_mean = np.array([0.1, -0.2, 0.05])
        self.prior_covariance = spd_matrix(rng, 4, shift=1.0)
        self.prior_mean = np.array([1.0, -0.5, 0.3, 0.8])
        self.prior = gaussian(space, self.prior_covariance, self.prior_mean)
        self.noise = gaussian(space, self.noise_covariance)
        self.error = gaussian(data_space, self.error_covariance, self.error_mean)
        self.operator = LinearOperator.from_matrix(
            space, data_space, self.observe, form="components"
        )
        self.system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, self.flow, form="components"
            ),
        )
        self.problem = self.problem_with(self.operator)
        self.data = self.problem.simulate(self.prior, rng=rng).data

    def problem_with(self, operator, *, error="own", times=None):
        error = self.error if isinstance(error, str) else error
        return AssimilationProblem(
            self.system,
            [
                (time, ForwardProblem(operator, error=error))
                for time in (self.times if times is None else times)
            ],
            process_error=self.noise,
            start=self.start,
        )

    def kalman(self, rows, data, *, taper=None, error_mean=None):
        """The Kalman analysis of the Gaussian with the moments of the
        members given as rows: the gain, and the analysis expectation and
        covariance, of components, with plain matrices. With a *taper* the
        covariance is multiplied by it entry by entry before the gain is
        formed."""
        mean, covariance = rows.mean(axis=0), sample_covariance(rows)
        if taper is not None:
            covariance = taper * covariance
        observe = self.observe
        spread = observe @ covariance @ observe.T + self.error_covariance
        gain = covariance @ observe.T @ np.linalg.inv(spread)
        bias = self.error_mean if error_mean is None else error_mean
        expectation = mean + gain @ (data - observe @ mean - bias)
        return gain, expectation, covariance - gain @ observe @ covariance, spread


@pytest.fixture(scope="module")
def dense():
    return Dense()


@pytest.fixture(scope="module")
def record():
    return Record()


def ensemble_filter(setting, form, **options):
    """A filter of twelve members from one seed, each analysis solved by a
    factorization unless the test gives a solver, so that what is compared
    with matrices agrees to rounding; and with the evidence, where every
    observation has an error."""
    options.setdefault("size", 12)
    options.setdefault("rng", np.random.default_rng(3))
    options.setdefault("solver", gi.CholeskySolver())
    problem = options.pop("problem", setting.problem)
    options.setdefault(
        "evidence", all(forward.has_error for forward in problem.forward_problems)
    )
    return EnsembleKalmanFilter(problem, setting.prior, form=form, **options)


# --------------------------------------------------------------------------- #
#                           An ensemble as a measure                          #
# --------------------------------------------------------------------------- #


class TestEnsembleMeasure:
    @pytest.fixture(scope="class")
    def ensemble(self, dense):
        rows = np.random.default_rng(5).standard_normal((7, 4)) + 2.0
        return EnsembleMeasure(dense.space, list(rows)), rows

    def test_its_moments_are_the_members_sample_moments(self, dense, ensemble):
        measure, rows = ensemble
        assert measure.size == len(measure) == 7
        assert difference(measure.expectation, rows.mean(axis=0)) < ROUNDING
        assert difference(component_covariance(measure), sample_covariance(rows)) < 1e-9
        assert difference(np.array(measure.anomalies), rows - rows.mean(axis=0)) < 1e-12

    def test_the_covariance_is_an_operator_in_the_space_s_inner_product(
        self, dense, ensemble, rng
    ):
        """``v -> 1/(N-1) sum_i a_i (a_i, v)``, with the space's own inner
        product. The same sum with the dot product of components is another
        operator on a dense metric."""
        measure, rows = ensemble
        space = dense.space
        anomalies = rows - rows.mean(axis=0)
        vector = space.random(rng=rng)
        expected = sum(a * space.inner_product(a, vector) for a in anomalies) / 6.0
        assert difference(measure.covariance(vector), expected) < ROUNDING
        transposed = sum(a * (a @ vector) for a in anomalies) / 6.0
        assert difference(transposed, expected) > 0.05
        # Self-adjoint in that inner product, with the trace the members'
        # total variance.
        matrix = measure.covariance.matrix(form="galerkin")
        assert difference(matrix, matrix.T) < ROUNDING
        trace = np.trace(np.linalg.solve(space.gram_matrix(), matrix))
        assert abs(measure.total_variance - trace) < ROUNDING * trace

    def test_a_draw_is_one_of_the_members(self, ensemble):
        measure, rows = ensemble
        generator = np.random.default_rng(1)
        seen = set()
        for _ in range(200):
            draw = measure.sample(rng=generator)
            matches = [
                index for index, row in enumerate(rows) if np.array_equal(row, draw)
            ]
            assert len(matches) == 1
            assert draw is not measure.members[matches[0]]
            seen.add(matches[0])
        assert seen == set(range(7))

    def test_its_gaussian_has_the_same_two_moments_and_can_be_drawn(self, ensemble):
        measure, rows = ensemble
        fitted = measure.gaussian
        assert isinstance(fitted, gi.GaussianMeasure) and fitted.can_sample
        assert difference(fitted.expectation, rows.mean(axis=0)) < ROUNDING
        assert difference(component_covariance(fitted), sample_covariance(rows)) < 1e-9
        assert fitted.sample(rng=np.random.default_rng(0)).shape == (4,)

    def test_pushed_through_an_operator_it_is_the_ensemble_of_the_images(
        self, dense, ensemble
    ):
        measure, rows = ensemble
        linear = measure.push_forward(dense.operator)
        assert isinstance(linear, EnsembleMeasure)
        assert linear.domain == dense.data_space
        assert difference(stacked(linear), rows @ dense.observe.T) < ROUNDING
        assert isinstance(dense.operator @ measure, EnsembleMeasure)
        shifted = measure.translate(np.ones(4))
        assert difference(stacked(shifted), rows + 1.0) < ROUNDING
        curved = Operator.from_callables(dense.space, dense.space, lambda x: x**2)
        assert difference(stacked(measure.push_forward(curved)), rows**2) < ROUNDING
        with pytest.raises(ValueError, match="domain"):
            measure.push_forward(LinearOperator.identity(dense.data_space))

    def test_one_member_is_not_an_ensemble(self, dense):
        with pytest.raises(ValueError, match="at least two"):
            EnsembleMeasure(dense.space, [np.zeros(4)])
        assert "7 members" in repr(
            EnsembleMeasure(dense.space, list(np.identity(4)) + [np.ones(4)] * 3)
        )


# --------------------------------------------------------------------------- #
#                                   Kernels                                   #
# --------------------------------------------------------------------------- #


class TestKernels:
    def test_a_driven_system_s_kernel_draws_an_input_and_evolves(self, dense):
        """The kernel's draw is the evolution of the state and of the input
        the same generator gives the process uncertainty."""
        kernel = dense.problem.kernel(0.4, 0.0)
        assert isinstance(kernel, MarkovKernel)
        assert kernel.state_space == dense.space
        state = dense.prior_mean
        drawn = kernel.sample(state, rng=np.random.default_rng(9))
        noise = dense.noise.sample(rng=np.random.default_rng(9))
        assert difference(drawn, dense.flow @ state + noise) < ROUNDING

    def test_its_draws_have_the_moments_of_the_gaussian_forecast(self, dense):
        """``K @ mu`` against the forecast in closed form: the sample
        moments of many draws, each within a few of its standard errors."""
        carried = dense.problem.kernel(0.4, 0.0) @ dense.prior
        assert carried.can_sample and carried.expectation is None
        assert carried.domain == dense.space
        count = 20000
        rows = np.array(carried.samples(count, rng=np.random.default_rng(2)))
        exact = dense.problem.forecast(dense.prior, 0.4, 0.0)
        covariance = component_covariance(exact)
        deviations = np.sqrt(np.diag(covariance))
        offset = (rows.mean(axis=0) - exact.expectation) / (deviations / np.sqrt(count))
        assert np.abs(offset).max() < 5.0
        # An entry of a sample covariance has standard error about
        # sqrt((c_ii c_jj + c_ij^2) / count).
        errors = np.sqrt(
            (np.outer(deviations, deviations) ** 2 + covariance**2) / count
        )
        assert (np.abs(sample_covariance(rows) - covariance) / errors).max() < 5.0
        # The control: without the process noise the covariance is far off.
        bare = dense.flow @ dense.prior_covariance @ dense.flow.T
        assert (np.abs(sample_covariance(rows) - bare) / errors).max() > 10.0

    def test_many_states_are_carried_independently_of_the_workers(self, dense):
        kernel = dense.problem.kernel(0.4, 0.0)
        states = dense.prior.samples(6, rng=np.random.default_rng(0))
        serial = kernel.samples(states, rng=np.random.default_rng(4))
        parallel = kernel.samples(states, rng=np.random.default_rng(4), n_jobs=2)
        assert all(np.array_equal(a, b) for a, b in zip(serial, parallel, strict=True))
        # Each state has a stream of its own: two equal states part.
        twins = kernel.samples([states[0], states[0]], rng=np.random.default_rng(4))
        assert difference(twins[0], twins[1]) > 1e-3

    def test_a_deterministic_kernel_draws_nothing(self, dense):
        problem = AssimilationProblem(dense.system, [])
        state = dense.prior_mean
        generator = np.random.default_rng(6)
        before = generator.bit_generator.state
        drawn = problem.kernel(0.4, 0.0).sample(state, rng=generator)
        assert difference(drawn, dense.flow @ state) < ROUNDING
        assert generator.bit_generator.state == before

    def test_over_no_time_it_hands_back_a_copy(self, dense):
        state = dense.prior_mean
        same = dense.problem.kernel(0.4, 0.4).sample(state)
        assert np.array_equal(same, state) and same is not state
        with pytest.raises(ValueError, match="forward in time"):
            dense.problem.kernel(0.2, 0.4)
        for t, s in ((float("nan"), 0.0), (0.4, float("nan")), (float("inf"), 0.0)):
            with pytest.raises(ValueError, match="finite times"):
                dense.problem.kernel(t, s)
        with pytest.raises(ValueError, match="state space"):
            dense.problem.kernel(0.4, 0.0).forecast(dense.error)
        assert dense.problem.kernel(0.4, 0.0).__matmul__(3.0) is NotImplemented

    def test_a_stochastic_system_s_own_kernel_refuses_the_same_times(self, dense):
        """Asked of the system directly, and not through a problem."""
        system = simulator(dense)
        with pytest.raises(ValueError, match="forward in time"):
            system.kernel(0.0, 1.0)
        for t, s in ((float("nan"), 0.0), (0.4, float("nan")), (float("inf"), 0.0)):
            with pytest.raises(ValueError, match="finite times"):
                system.kernel(t, s)
        state = dense.prior_mean
        same = system.kernel(0.4, 0.0).sample(state, rng=np.random.default_rng(1))
        assert same.shape == state.shape

    def test_a_function_that_updates_the_state_in_place_gets_a_copy(self, dense):
        def advance(state, rng):
            state += 1.0
            return state

        kernel = MarkovKernel(dense.space, advance)
        state = dense.prior_mean.copy()
        drawn = kernel.sample(state)
        assert np.array_equal(state, dense.prior_mean)
        assert np.array_equal(drawn, dense.prior_mean + 1.0)
        states = [state.copy() for _ in range(3)]
        carried = kernel.samples(states, rng=np.random.default_rng(2))
        for mine, theirs in zip(states, carried):
            assert np.array_equal(mine, state) and mine is not theirs

    def test_a_kernel_never_hands_back_the_state_it_was_given(self, dense):
        kernel = MarkovKernel(dense.space, lambda state, rng: state)
        state = dense.prior_mean
        drawn = kernel.sample(state)
        assert np.array_equal(drawn, state) and drawn is not state

    def test_a_kernel_samples_and_has_no_density(self, dense):
        """Neither the kernel nor the forecast it gives offers a density."""
        kernel = dense.problem.kernel(0.4, 0.0)
        carried = kernel @ dense.prior
        for name in ("log_density", "density", "transition_density"):
            assert not hasattr(kernel, name)
        assert not carried.has_log_density and carried.covariance is None
        assert "MarkovKernel" in repr(kernel) and "MarkovKernel" in repr(carried)

    def test_a_set_for_the_process_uncertainty_has_no_kernel(self, dense):
        bounded = AssimilationProblem(
            dense.system, [], process_error=Ball(dense.space, radius=1.0)
        )
        with pytest.raises(TypeError, match="set"):
            bounded.kernel(0.4, 0.0)
        unforced = AssimilationProblem(AdditiveDrivenSystem(dense.system), [])
        with pytest.raises(ValueError, match="process_error"):
            unforced.kernel(0.4, 0.0)


def simulator(dense):
    """The system of *dense* as a simulator that draws its own noise, with
    the matrices written out."""

    def sample(t, s, state, rng):
        return dense.flow @ state + dense.noise.sample(rng=rng)

    return StochasticSystem(dense.space, sample=sample)


def in_place_simulator(dense):
    """The same simulator written as a time stepper often is: it overwrites
    the state it was given and hands that back."""

    def sample(t, s, state, rng):
        state[:] = dense.flow @ state
        state += dense.noise.sample(rng=rng)
        return state

    return StochasticSystem(dense.space, sample=sample)


class TestAStochasticSystem:
    def test_it_stands_where_a_driven_system_and_its_noise_would(self, dense):
        system = simulator(dense)
        problem = AssimilationProblem(
            system, dense.problem.observations, start=dense.start
        )
        assert problem.is_stochastic and not problem.is_driven
        assert not problem.is_linear and not problem.has_process_error
        assert not dense.problem.is_stochastic
        assert "stochastic" in repr(problem) and "StochasticSystem" in repr(system)
        state = dense.prior_mean
        mine = problem.kernel(0.4, 0.0).sample(state, rng=np.random.default_rng(1))
        theirs = dense.problem.kernel(0.4, 0.0).sample(
            state, rng=np.random.default_rng(1)
        )
        assert difference(mine, theirs) < ROUNDING

    def test_it_is_forecast_and_simulated_through_its_draws(self, dense):
        problem = AssimilationProblem(
            simulator(dense), dense.problem.observations, start=dense.start
        )
        forecast = problem.forecast(dense.prior, 0.4, 0.0)
        assert forecast.can_sample and forecast.covariance is None
        mine = problem.simulate(dense.prior, rng=np.random.default_rng(7))
        theirs = dense.problem.simulate(dense.prior, rng=np.random.default_rng(7))
        assert mine.inputs == () and len(mine.states) == len(dense.times)
        for own, other in zip(mine.states + mine.data, theirs.states + theirs.data):
            assert difference(own, other) < ROUNDING

    @pytest.mark.parametrize("form", FORMS)
    def test_an_ensemble_filter_on_it_is_the_one_on_the_system(self, dense, form):
        """Seed for seed: on the kernel of the driven system wrapped as a
        simulator the members are the same bits, and on the simulator
        written out by hand they agree to rounding."""
        mine = ensemble_filter(dense, form)(dense.data)
        wrapped = StochasticSystem(
            dense.space,
            sample=lambda t, s, state, rng: dense.problem.kernel(t, s).sample(
                state, rng=rng
            ),
        )
        for system, exact in ((wrapped, True), (simulator(dense), False)):
            problem = AssimilationProblem(
                system, dense.problem.observations, start=dense.start
            )
            theirs = ensemble_filter(dense, form, problem=problem)(dense.data)
            for own, other in zip(mine.analyses, theirs.analyses):
                if exact:
                    assert same_members(own, other)
                assert difference(stacked(own), stacked(other)) < ROUNDING
            assert abs(
                mine.log_evidence.value - theirs.log_evidence.value
            ) < ROUNDING * abs(mine.log_evidence.value)

    def test_a_simulator_that_works_in_place_is_the_pure_one(self, dense):
        """Draws, a simulated trajectory and a filtered record: each is what
        the simulator that returns a new state gives, bit for bit, and
        nothing the caller holds is changed."""
        pure, in_place = (
            AssimilationProblem(system, dense.problem.observations, start=dense.start)
            for system in (simulator(dense), in_place_simulator(dense))
        )
        state = dense.prior_mean.copy()
        drawn = in_place.kernel(0.4, 0.0).sample(state, rng=np.random.default_rng(1))
        assert np.array_equal(state, dense.prior_mean)
        assert np.array_equal(
            drawn, pure.kernel(0.4, 0.0).sample(state, rng=np.random.default_rng(1))
        )
        mine = in_place.simulate(dense.prior, rng=np.random.default_rng(7))
        theirs = pure.simulate(dense.prior, rng=np.random.default_rng(7))
        for own, other in zip(mine.states + mine.data, theirs.states + theirs.data):
            assert np.array_equal(own, other)
        # The states of the trajectory differ from one another, as they
        # would not if each were the one vector advanced again.
        assert difference(mine.states[0], mine.states[-1]) > 1e-3
        members = dense.prior.samples(9, rng=np.random.default_rng(2))
        kept = [member.copy() for member in members]
        for form in FORMS:
            results = [
                EnsembleKalmanFilter(
                    problem,
                    EnsembleMeasure(dense.space, members),
                    form=form,
                    evidence=True,
                    rng=np.random.default_rng(3),
                )(dense.data)
                for problem in (in_place, pure)
            ]
            for own, other in zip(
                results[0].forecasts + results[0].analyses,
                results[1].forecasts + results[1].analyses,
            ):
                assert same_members(own, other)
            assert results[0].log_evidence.value == results[1].log_evidence.value
            # An analysis is not the forecast made from it.
            assert (
                difference(
                    stacked(results[0].analyses[0]), stacked(results[0].forecasts[1])
                )
                > 1e-3
            )
        for member, copy in zip(members, kept):
            assert np.array_equal(member, copy)

    def test_what_needs_an_operator_is_refused(self, dense):
        problem = AssimilationProblem(
            simulator(dense), dense.problem.observations, start=dense.start
        )
        for call in (
            lambda: problem.propagator(0.4, 0.0),
            lambda: problem.evolution(0.4, 0.0),
            lambda: problem.input_space(0.4, 0.0),
            lambda: problem.batch_problem(constraint="weak"),
            lambda: problem.batch_problem(constraint="strong"),
            lambda: problem.trajectory_operator(constraint="strong"),
            lambda: problem.batch_prior(dense.prior, constraint="weak"),
        ):
            with pytest.raises(TypeError, match="only draws"):
                call()
        with pytest.raises(TypeError, match="linear"):
            KalmanFilter(problem, dense.prior, covariance=DenseCovariance(), **EXACT)
        with pytest.raises(ValueError, match="draws its own noise"):
            AssimilationProblem(simulator(dense), [], process_error=dense.noise)
        with pytest.raises(NotImplementedError, match="no sample function"):
            StochasticSystem(dense.space).kernel(0.4, 0.0).sample(dense.prior_mean)


# --------------------------------------------------------------------------- #
#                                 The analysis                                #
# --------------------------------------------------------------------------- #


class TestTheSquareRootAnalysis:
    @pytest.mark.parametrize("inflation", [1.0, 1.2])
    def test_it_has_the_kalman_moments_of_its_forecast_ensemble(self, dense, inflation):
        """At every observation: the analysis members' mean and covariance
        are those of the Kalman analysis of the forecast members' moments,
        to rounding, and no member is perturbed."""
        result = ensemble_filter(dense, "square_root", inflation=inflation)(dense.data)
        for forecast, analysis, data in zip(
            result.forecasts, result.analyses, dense.data
        ):
            _, expectation, covariance, _ = dense.kalman(stacked(forecast), data)
            assert difference(analysis.expectation, expectation) < ROUNDING
            assert difference(sample_covariance(stacked(analysis)), covariance) < 1e-9
            # The same through the operator the measure hands out.
            assert difference(component_covariance(analysis), covariance) < 1e-8

    def test_a_gain_built_with_component_transposes_is_another_analysis(self, dense):
        """The control. The analysis by hand on the covariance of the
        components uses matrices of the operators between components; the
        same formulas on the Galerkin matrix of the covariance, as if the
        basis were orthonormal, give another expectation."""
        result = ensemble_filter(dense, "square_root")(dense.data)
        rows, data = stacked(result.forecasts[0]), dense.data[0]
        _, expectation, _, _ = dense.kalman(rows, data)
        gram = dense.space.gram_matrix()
        wrong = gram @ sample_covariance(rows) @ gram
        observe = dense.observe
        gain = (
            wrong
            @ observe.T
            @ np.linalg.inv(observe @ wrong @ observe.T + dense.error_covariance)
        )
        mistaken = rows.mean(axis=0) + gain @ (
            data - observe @ rows.mean(axis=0) - dense.error_mean
        )
        assert difference(result.analyses[0].expectation, expectation) < ROUNDING
        assert difference(mistaken, expectation) > 1e-2

    def test_the_evidence_is_that_of_the_forecast_s_gaussian(self, dense):
        """Two routes: the Kalman filter given the Gaussian with the first
        forecast's moments as its prior, and the ensemble's own estimate."""
        result = ensemble_filter(dense, "square_root")(dense.data)
        problem = dense.problem_with(dense.operator, times=(0.0,))
        kalman = KalmanFilter(
            problem, result.forecasts[0].gaussian, covariance=DenseCovariance(), **EXACT
        )([dense.data[0]])
        estimate = result.log_evidence_increments[0].value
        assert abs(estimate - kalman.log_evidence.value) < 1e-9 * abs(
            kalman.log_evidence.value
        )
        assert (
            difference(result.analyses[0].expectation, kalman.analyses[0].expectation)
            < ROUNDING
        )
        assert (
            difference(galerkin(result.analyses[0]), galerkin(kalman.analyses[0]))
            < 1e-8
        )
        assert result.log_evidence.value == pytest.approx(
            sum(increment.value for increment in result.log_evidence_increments),
            rel=1e-13,
        )

    def test_the_anomalies_stay_centered_and_in_the_span_of_the_forecast_s(self, dense):
        result = ensemble_filter(dense, "square_root", size=3)(dense.data)
        forecast, analysis = result.forecasts[1], result.analyses[1]
        after = np.array(analysis.anomalies)
        assert np.linalg.norm(after.sum(axis=0)) < ROUNDING * np.linalg.norm(after)
        # Three members span two directions, before and after.
        both = np.vstack([np.array(forecast.anomalies), after])
        assert np.linalg.matrix_rank(both, tol=1e-9 * np.linalg.norm(both)) == 2

    def test_data_with_no_error_are_matched_exactly(self, dense):
        """No more data than members less one: every member then predicts
        the data, in both forms. Four members and three data is the limit.
        To rounding with a factorization, and to the solver's tolerance with
        the default, which assembles nothing."""
        problem = dense.problem_with(dense.operator, error=None, times=(0.4,))
        data = dense.data[1]
        for form in FORMS:
            for size in (8, 4):
                for solver, tolerance in ((gi.CholeskySolver(), 1e-9), (None, 1e-6)):
                    result = ensemble_filter(
                        dense, form, problem=problem, size=size, solver=solver
                    )([data])
                    predicted = stacked(result.analyses[0]) @ dense.observe.T
                    assert difference(predicted, np.tile(data, (size, 1))) < tolerance
                    assert result.log_evidence is None
            # Exact data have no density under the forecast of them.
            with pytest.raises(ValueError, match="observations .0. have no error"):
                ensemble_filter(dense, form, problem=problem, evidence=True)

    def test_an_observation_is_used_through_its_values_alone(self, dense):
        """The same observation given as an operator with no adjoint and no
        derivative: the members are the same to rounding."""
        blind = Operator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x
        )
        for form in FORMS:
            mine = ensemble_filter(dense, form)(dense.data)
            theirs = ensemble_filter(dense, form, problem=dense.problem_with(blind))(
                dense.data
            )
            assert (
                difference(stacked(mine.analyses[-1]), stacked(theirs.analyses[-1]))
                < ROUNDING
            )

    def test_an_observation_that_is_not_linear_uses_the_ensemble_s_cross_covariance(
        self, dense
    ):
        """``y = W x^3``: the gain is the cross-covariance of the members
        with the data they predict, over the covariance of those plus the
        error's, formed by hand."""
        cubed = Operator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x**3
        )
        problem = dense.problem_with(cubed, times=(0.0,))
        result = ensemble_filter(dense, "square_root", problem=problem)([dense.data[0]])
        rows = stacked(result.forecasts[0])
        predicted = rows**3 @ dense.observe.T
        state_anomalies = rows - rows.mean(axis=0)
        data_anomalies = predicted - predicted.mean(axis=0)
        cross = state_anomalies.T @ data_anomalies / (len(rows) - 1)
        spread = sample_covariance(predicted) + dense.error_covariance
        gain = cross @ np.linalg.inv(spread)
        expected = rows.mean(axis=0) + gain @ (
            dense.data[0] - predicted.mean(axis=0) - dense.error_mean
        )
        assert difference(result.analyses[0].expectation, expected) < ROUNDING
        covariance = sample_covariance(rows) - gain @ spread @ gain.T
        assert (
            difference(sample_covariance(stacked(result.analyses[0])), covariance)
            < 1e-9
        )


class TestTheStochasticAnalysis:
    def test_each_member_is_moved_toward_its_own_perturbed_data(self, dense):
        """``x_i + K (d - H x_i - e_i)`` with the Kalman operator of the
        forecast members' moments and the draws the analysis made."""
        state = ensemble_filter(dense, "stochastic").start()
        for data in dense.data:
            state.analyze(data)
        for cycle, data in zip(state._cycles, dense.data):
            rows = stacked(cycle.forecast)
            draws = np.array(cycle.update.perturbations)
            gain, _, _, _ = dense.kalman(rows, data)
            expected = rows + (data - rows @ dense.observe.T - draws) @ gain.T
            assert difference(stacked(cycle.analysis), expected) < ROUNDING
            # The control: with the perturbations left out the members are
            # others, by about the gain times the error.
            bare = rows + (data - rows @ dense.observe.T) @ gain.T
            assert difference(stacked(cycle.analysis), bare) > 1e-2

    def test_the_perturbations_have_the_law_of_the_observation_s_error(self, dense):
        """Their sample mean and covariance against the error's own, each
        within a few standard errors; a centered law fails the first."""
        count = 20000
        state = ensemble_filter(
            dense, "stochastic", size=count, rng=np.random.default_rng(8)
        ).start()
        state.analyze(dense.data[0])
        draws = np.array(state._cycles[0].update.perturbations)
        assert draws.shape == (count, 3)
        covariance = dense.error_covariance
        deviations = np.sqrt(np.diag(covariance))
        standard = deviations / np.sqrt(count)
        assert (np.abs(draws.mean(axis=0) - dense.error_mean) / standard).max() < 5.0
        assert (np.abs(draws.mean(axis=0)) / standard).max() > 20.0
        errors = np.sqrt(
            (np.outer(deviations, deviations) ** 2 + covariance**2) / count
        )
        assert (np.abs(sample_covariance(draws) - covariance) / errors).max() < 5.0
        doubled = np.abs(sample_covariance(draws) - 2.0 * covariance) / errors
        assert doubled.max() > 20.0

    def test_each_member_has_a_draw_of_its_own(self, dense):
        state = ensemble_filter(dense, "stochastic").start()
        state.analyze(dense.data[0])
        state.analyze(dense.data[1])
        first, second = (
            np.array(cycle.update.perturbations) for cycle in state._cycles
        )
        assert np.linalg.matrix_rank(first - first.mean(axis=0)) == 3
        # Another observation, other draws.
        assert difference(first, second) > 0.1

    def test_the_square_root_form_draws_nothing(self, dense):
        state = ensemble_filter(dense, "square_root").start()
        state.analyze(dense.data[0])
        assert state._cycles[0].update.perturbations == ()


class TestConvergenceToTheKalmanFilter:
    """On a linear problem with Gaussian measures the ensemble's analyses
    approach the Kalman filter's at the Monte Carlo rate.

    The error of an expectation is taken in the state space's norm, in units
    of the root of the Kalman covariance's trace, and that of a covariance
    as the Frobenius norm of the difference of the Galerkin matrices over
    the Kalman one's; the worse of the two over the five analyses is held
    to ``CONSTANT / sqrt(N)``. The constant is twice the largest seen over
    six seeds at the three sizes, in either form, which was 4.0.
    """

    CONSTANT = 8.0
    SIZES = (200, 800, 3200)

    @pytest.fixture(scope="class")
    def kalman(self, record):
        return KalmanFilter(
            record.problem, record.prior, covariance=DenseCovariance(), **EXACT
        )(record.truth.data)

    @staticmethod
    def errors(record, result, kalman):
        space = record.space
        worst = 0.0
        for analysis, exact in zip(result.analyses, kalman.analyses):
            matrix = galerkin(exact)
            trace = np.trace(np.linalg.solve(space.gram_matrix(), matrix))
            gap = space.norm(space.subtract(analysis.expectation, exact.expectation))
            worst = max(
                worst,
                gap / np.sqrt(trace),
                np.linalg.norm(galerkin(analysis) - matrix) / np.linalg.norm(matrix),
            )
        return worst

    @pytest.mark.parametrize("form", FORMS)
    def test_the_error_falls_as_one_over_the_root_of_the_size(
        self, record, kalman, form
    ):
        found = []
        for size in self.SIZES:
            result = ensemble_filter(
                record, form, size=size, rng=np.random.default_rng(0)
            )(record.truth.data)
            found.append(self.errors(record, result, kalman))
            assert found[-1] < self.CONSTANT / np.sqrt(size)
        # Sixteen times the members: a quarter of the error, give or take.
        assert found[-1] < 0.6 * found[0]

    @pytest.mark.parametrize("form", FORMS)
    def test_a_wrong_gain_does_not_converge(self, record, kalman, form):
        """The control: with every forecast's covariance inflated by a
        fixed factor the gain is another, and the largest ensemble is
        several times outside the bound."""
        size = self.SIZES[-1]
        result = ensemble_filter(
            record, form, size=size, inflation=1.3, rng=np.random.default_rng(0)
        )(record.truth.data)
        assert self.errors(record, result, kalman) > 5.0 * self.CONSTANT / np.sqrt(size)

    def test_a_missing_perturbation_does_not_converge(self, record, kalman):
        """The control for the stochastic form: an error whose draws are all
        its expectation leaves the members unperturbed, and their spread
        below the Kalman covariance at any size: the largest ensemble is
        outside the bound by a factor of three."""
        silent = [
            gi.GaussianMeasure(
                record.data_space,
                covariance=error.covariance,
                sample=lambda rng: np.zeros(2),
            )
            for error in record.errors
        ]
        problem = AssimilationProblem(
            record.system,
            [
                (time, LinearForwardProblem(operator, error=error))
                for time, operator, error in zip(record.times, record.operators, silent)
            ],
            process_error=record.process_error,
            start=record.start,
        )
        size = self.SIZES[-1]
        result = ensemble_filter(
            record,
            "stochastic",
            problem=problem,
            size=size,
            rng=np.random.default_rng(0),
        )(record.truth.data)
        assert self.errors(record, result, kalman) > 2.0 * self.CONSTANT / np.sqrt(size)

    @pytest.mark.parametrize("form", FORMS)
    def test_the_evidence_estimate_approaches_the_evidence(self, record, kalman, form):
        result = ensemble_filter(
            record, form, size=self.SIZES[-1], rng=np.random.default_rng(0)
        )(record.truth.data)
        assert isinstance(result, EnsembleFilterResult)
        assert isinstance(result, FilterResult)
        assert "estimate" in repr(result)
        assert abs(result.log_evidence.value - kalman.log_evidence.value) < 0.02 * abs(
            kalman.log_evidence.value
        )
        small = ensemble_filter(record, form, size=5, rng=np.random.default_rng(0))(
            record.truth.data
        )
        assert abs(small.log_evidence.value - kalman.log_evidence.value) > 0.02 * abs(
            kalman.log_evidence.value
        )


# --------------------------------------------------------------------------- #
#                                  Inflation                                  #
# --------------------------------------------------------------------------- #


class TestInflation:
    @pytest.mark.parametrize("form", FORMS)
    def test_a_factor_of_one_changes_nothing(self, dense, form):
        plain = ensemble_filter(dense, form)(dense.data)
        unit = ensemble_filter(dense, form, inflation=1.0)(dense.data)
        for mine, theirs in zip(plain.analyses, unit.analyses):
            assert same_members(mine, theirs)

    @pytest.mark.parametrize("form", FORMS)
    def test_it_scales_the_anomalies_of_a_forecast_and_leaves_its_mean(
        self, dense, form
    ):
        """The first forecast over an interval, from the same analysis and
        the same draws: the anomalies are multiplied by the factor, so the
        spread by it and the total variance by its square."""
        factor = 1.4
        problem = dense.problem_with(dense.operator, times=(0.4, 0.9))
        plain = ensemble_filter(dense, form, problem=problem)(dense.data[1:])
        wide = ensemble_filter(dense, form, problem=problem, inflation=factor)(
            dense.data[1:]
        )
        mine, theirs = wide.forecasts[0], plain.forecasts[0]
        assert difference(mine.expectation, theirs.expectation) < ROUNDING
        assert (
            difference(np.array(mine.anomalies), factor * np.array(theirs.anomalies))
            < ROUNDING
        )
        ratio = mine.total_variance / theirs.total_variance
        assert abs(ratio - factor**2) < ROUNDING * factor**2
        assert difference(galerkin(mine), factor**2 * galerkin(theirs)) < 1e-9
        # The analysis that follows is another.
        assert difference(stacked(wide.analyses[0]), stacked(plain.analyses[0])) > 1e-3

    def test_the_law_at_the_filter_s_own_time_is_not_inflated(self, dense):
        inflated = ensemble_filter(dense, "square_root", inflation=1.4)
        state = inflated.start()
        assert state.forecast(dense.start) is state.measure
        assert inflated.inflation == 1.4
        # An observation at the start time is analyzed with the initial
        # ensemble as it is; the forecast of the next is inflated.
        plain = ensemble_filter(dense, "square_root")(dense.data)
        wide = inflated(dense.data)
        assert same_members(wide.forecasts[0], plain.forecasts[0])
        assert same_members(wide.analyses[0], plain.analyses[0])
        ratio = wide.forecasts[1].total_variance / plain.forecasts[1].total_variance
        assert abs(ratio - 1.4**2) < ROUNDING * 1.4**2


# --------------------------------------------------------------------------- #
#                     A singular innovation covariance                        #
# --------------------------------------------------------------------------- #


def exact_analysis(
    spaces, rows, observe, data, form, *, error=None, solver="direct", evidence=None
):
    """One analysis of the ensemble whose members are the rows given, with
    an observation at the start time: of components, with no error unless
    one is given, and solved by a factorization unless a solver is."""
    space, data_space = spaces
    operator = LinearOperator.from_matrix(space, data_space, observe, form="components")
    system = LinearAutonomousSystem(
        space, propagator=lambda duration: LinearOperator.identity(space)
    )
    problem = AssimilationProblem(
        system, [(0.0, LinearForwardProblem(operator, error=error))]
    )
    prior = EnsembleMeasure(space, [row.copy() for row in rows])
    return EnsembleKalmanFilter(
        problem,
        prior,
        form=form,
        solver=gi.CholeskySolver() if solver == "direct" else solver,
        evidence=evidence,
        rng=np.random.default_rng(5),
    )([data])


def spaces_of(metric, dimension, count):
    """A state space and a data space of the given dimensions: Euclidean,
    or with dense Gram matrices."""
    if metric == "euclidean":
        return EuclideanSpace(dimension), EuclideanSpace(count)
    return make_dense_metric_space(dimension), make_dense_metric_space(count)


def too_many_data(rng):
    """Four members and five data of a state of six components: the
    ensemble's covariance of the data has rank three."""
    return rng.standard_normal((4, 6)) + 1.0, rng.standard_normal((5, 6))


def data_not_told_apart(rng):
    """Eight members and three data, of a state whose last three components
    are half the first in every member: the members differ in two
    directions, so the three data they predict are not independent."""
    rows = rng.standard_normal((8, 5)) + 1.0
    rows[:, 2:] = 0.5 * rows[:, :1]
    return rows, rng.standard_normal((3, 5))


SINGULAR = {"too many data": too_many_data, "data not told apart": data_not_told_apart}


class TestDataWithNoError:
    """Exact data are taken where the solver can invert ``S``. Where the
    ensemble cannot take them ``S`` is singular, which nothing assembled
    would show and nothing looks for: it is the solver's to deal with."""

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("metric", ["euclidean", "dense"])
    @pytest.mark.parametrize("kind", list(SINGULAR))
    def test_a_pseudo_inverse_conditions_on_what_the_members_tell_apart(
        self, kind, metric, form
    ):
        """With a solver that drops the directions ``S`` has nothing in,
        every member of the analysis predicts the same data: the data
        themselves in the directions the members told apart, and what they
        all predicted before in the others."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            rows, observe = SINGULAR[kind](rng)
            spaces = spaces_of(metric, rows.shape[1], observe.shape[0])
            data = rng.standard_normal(observe.shape[0])
            with np.errstate(divide="ignore"):
                result = exact_analysis(
                    spaces, rows, observe, data, form, solver=gi.EigenSolver(rtol=1e-9)
                )
            before = rows @ observe.T
            after = stacked(result.analyses[0]) @ observe.T
            scale = np.abs(before - before.mean(axis=0)).max()
            assert np.abs(after - after.mean(axis=0)).max() < 1e-7 * scale
            # Along the spread of the predictions the data are matched:
            # read on an orthonormal basis, where the pseudo-inverse of the
            # matrix is that of the operator.
            if metric == "euclidean":
                anomalies = before - before.mean(axis=0)
                residual = anomalies @ (data - after.mean(axis=0))
                assert np.abs(residual).max() < 1e-6 * scale * np.abs(data).max()

    def test_an_error_of_full_rank_makes_any_ensemble_take_the_data(self):
        rows, observe = too_many_data(np.random.default_rng(0))
        spaces = spaces_of("dense", 6, 5)
        error = gaussian(spaces[1], 0.1 * np.identity(5))
        for form in FORMS:
            for solver in ("direct", None):
                result = exact_analysis(
                    spaces,
                    rows,
                    observe,
                    np.zeros(5),
                    form,
                    error=error,
                    solver=solver,
                    evidence=True,
                )
                assert np.isfinite(result.log_evidence.value)
                assert np.all(np.isfinite(stacked(result.analyses[0])))

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("metric", ["euclidean", "dense"])
    def test_exact_data_that_repeat_one_another_and_agree_are_taken(self, metric, form):
        """Three exact data, the third the sum of the first two in every
        state, and data that agree with that: ``S`` is singular, of rank
        two, and the system each solve makes is consistent, since every
        vector solved for lies in the span of the members' predictions.
        With the default solver the analysis is the one a pseudo-inverse of
        ``S`` gives, and every member of it predicts the data."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            rows = rng.standard_normal((8, 5)) + 1.0
            observe = rng.standard_normal((3, 5))
            observe[2] = observe[0] + observe[1]
            spaces = spaces_of(metric, 5, 3)
            data = rng.standard_normal(3)
            data[2] = data[0] + data[1]
            result = exact_analysis(spaces, rows, observe, data, form, solver=None)
            after = stacked(result.analyses[0])
            covariance = sample_covariance(rows)
            spread = observe @ covariance @ observe.T
            assert np.linalg.matrix_rank(spread, tol=1e-9 * np.trace(spread)) == 2
            gain = covariance @ observe.T @ np.linalg.pinv(spread, rcond=1e-10)
            expected = rows.mean(axis=0) + gain @ (data - observe @ rows.mean(axis=0))
            assert difference(after.mean(axis=0), expected) < 1e-6
            left = covariance - gain @ observe @ covariance
            assert np.linalg.norm(left) > 0.1 * np.linalg.norm(covariance)
            assert difference(sample_covariance(after), left) < 1e-6
            assert difference(after @ observe.T, np.tile(data, (8, 1))) < 1e-6

    def test_data_that_are_nearly_exact_leave_the_variance_their_error_has(self, dense):
        """Three data of four state variables with an error a millionth of
        a millionth of the forecast's spread of them, through the
        square-root form: what is left of the variance along the data is
        the error's, to a relative accuracy that one less a number near
        one does not have."""
        tiny = 1e-12 * dense.error_covariance
        error = gaussian(dense.data_space, tiny)
        problem = dense.problem_with(dense.operator, error=error, times=(0.0,))
        result = ensemble_filter(dense, "square_root", problem=problem, evidence=None)(
            [dense.data[0]]
        )
        observe = dense.observe
        # The covariance of what the members predict, formed from the
        # predictions: projected from the covariance of the states it would
        # be a difference of numbers a million million times its size.
        seen = sample_covariance(stacked(result.forecasts[0]) @ observe.T)
        left = sample_covariance(stacked(result.analyses[0]) @ observe.T)
        # H (I - K H) P H^T = R - R S^-1 R, with nothing cancelling.
        expected = tiny - tiny @ np.linalg.solve(seen + tiny, tiny)
        assert difference(left, expected) < 1e-6
        assert np.linalg.norm(left) < 1e-10 * np.linalg.norm(seen)

    @pytest.mark.parametrize("form", FORMS)
    def test_a_factorization_of_a_zero_pivot_raises_what_it_raises(self, form):
        """An observation one of whose readings senses nothing, and no
        error: the matrix a factorization assembles has a zero row."""
        rng = np.random.default_rng(1)
        rows = rng.standard_normal((8, 5)) + 1.0
        observe = rng.standard_normal((3, 5))
        observe[1] = 0.0
        spaces = spaces_of("euclidean", 5, 3)
        with pytest.raises(np.linalg.LinAlgError):
            exact_analysis(spaces, rows, observe, np.zeros(3), form)

    @pytest.mark.parametrize("form", FORMS)
    def test_a_forecast_that_is_not_finite_is_refused(self, form):
        rows, observe = data_not_told_apart(np.random.default_rng(2))
        rows[0, 0] = np.inf
        spaces = spaces_of("euclidean", 5, 3)
        with np.errstate(invalid="ignore"):
            with pytest.raises(ValueError, match="1 of 8 members are not finite"):
                exact_analysis(spaces, rows, observe, np.zeros(3), form)

    @pytest.mark.parametrize("form", FORMS)
    def test_data_that_are_not_finite_are_refused(self, form):
        rng = np.random.default_rng(2)
        rows, observe = rng.standard_normal((8, 5)), rng.standard_normal((3, 5))
        spaces = spaces_of("euclidean", 5, 3)
        for bad in (np.nan, np.inf):
            with pytest.raises(ValueError, match="data of the observation are not"):
                exact_analysis(spaces, rows, observe, np.array([0.0, bad, 1.0]), form)

    @pytest.mark.parametrize("form", FORMS)
    def test_exact_data_in_other_units_are_the_same_analysis(self, form):
        """Three data that eight members tell apart, each in a unit of its
        own, sixteen orders of magnitude apart: with a factorization the
        members are the same members, and each predicts the data."""
        rng = np.random.default_rng(4)
        rows, observe = rng.standard_normal((8, 5)) + 1.0, rng.standard_normal((3, 5))
        data = rng.standard_normal(3)
        units = np.array([1e-8, 1.0, 1e8])
        spaces = spaces_of("euclidean", 5, 3)
        plain = exact_analysis(spaces, rows, observe, data, form)
        scaled = exact_analysis(
            spaces, rows, units[:, None] * observe, units * data, form
        )
        assert (
            difference(stacked(scaled.analyses[0]), stacked(plain.analyses[0])) < 1e-9
        )
        predicted = stacked(plain.analyses[0]) @ observe.T
        assert difference(predicted, np.tile(data, (8, 1))) < 1e-9

    @pytest.mark.parametrize("form", FORMS)
    def test_data_with_an_error_in_other_units_move_the_evidence_by_the_units(
        self, form
    ):
        rng = np.random.default_rng(4)
        rows, observe = rng.standard_normal((8, 5)) + 1.0, rng.standard_normal((3, 5))
        data = rng.standard_normal(3)
        units = np.array([1e-8, 1.0, 1e8])
        spaces = spaces_of("euclidean", 5, 3)
        covariance = 0.1 * spd_matrix(rng, 3, shift=1.0)
        results = []
        for scale in (np.ones(3), units):
            # A square-root analysis draws nothing; a stochastic one draws
            # its perturbations in the units of the data.
            error = gaussian(spaces[1], np.outer(scale, scale) * covariance)
            results.append(
                exact_analysis(
                    spaces,
                    rows,
                    scale[:, None] * observe,
                    scale * data,
                    form,
                    error=error,
                    evidence=True,
                )
            )
        plain, scaled = results
        if form == "square_root":
            assert (
                difference(stacked(scaled.analyses[0]), stacked(plain.analyses[0]))
                < 1e-9
            )
        shift = np.log(units).sum()
        assert abs(
            scaled.log_evidence.value + shift - plain.log_evidence.value
        ) < 1e-9 * max(1.0, abs(plain.log_evidence.value))


# --------------------------------------------------------------------------- #
#          The analysis as an inversion: nothing assembled, any solver        #
# --------------------------------------------------------------------------- #


class Recording(gi.CGSolver):
    """Conjugate gradients that note every operator they are asked to
    invert."""

    def __init__(self, name, log):
        super().__init__(rtol=1e-13)
        self.name, self.log = name, log

    def _invert(self, operator):
        self.log.append((self.name, operator))
        return super()._invert(operator)


def counting(operator):
    """A linear operator that counts its applications and its adjoint's,
    and the count."""
    tally = [0]

    def value(x):
        tally[0] += 1
        return operator(x)

    def adjoint(y):
        tally[0] += 1
        return operator.adjoint(y)

    return (
        LinearOperator.from_callables(
            operator.domain, operator.codomain, value, adjoint=adjoint
        ),
        tally,
    )


def cubed(dense):
    """``y = W x^3``, an observation with no derivative and no adjoint."""
    return Operator.from_callables(
        dense.space, dense.data_space, lambda x: dense.observe @ x**3
    )


class TestTheAnalysisIsMatrixFree:
    @pytest.mark.parametrize("form", FORMS)
    def test_the_default_gives_the_kalman_moments_to_its_tolerance(self, dense, form):
        """On dense Gram matrices in the state and the data, with no solver
        given and nothing assembled: the analyses are those a factorization
        gives, to the solver's tolerance, and so is the evidence."""
        mine = ensemble_filter(dense, form, solver=None)(dense.data)
        theirs = ensemble_filter(dense, form)(dense.data)
        for own, other in zip(mine.analyses, theirs.analyses):
            assert difference(stacked(own), stacked(other)) < 1e-6
        assert abs(mine.log_evidence.value - theirs.log_evidence.value) < 1e-6 * abs(
            theirs.log_evidence.value
        )
        if form == "square_root":
            for forecast, analysis, data in zip(
                mine.forecasts, mine.analyses, dense.data
            ):
                _, expectation, covariance, _ = dense.kalman(stacked(forecast), data)
                assert difference(analysis.expectation, expectation) < 1e-6
                assert (
                    difference(sample_covariance(stacked(analysis)), covariance) < 1e-6
                )

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("solver", [None, gi.CholeskySolver()])
    def test_an_observation_is_applied_once_to_each_member(self, form, solver):
        """Eight members, and thirty data or three hundred of a state of
        twenty numbers, on dense metrics and through an error that is not
        diagonal: a linear observation is applied to each member and to
        nothing else, and its adjoint not at all, whatever the solver and
        whatever the number of data."""
        for count in (30, 300):
            setting = ManyData(count)
            operator, tally = setting.counted()
            problem = AssimilationProblem(
                setting.system,
                [(0.0, ForwardProblem(operator, error=setting.error))],
                process_error=setting.noise,
            )
            state = EnsembleKalmanFilter(
                problem,
                setting.prior,
                form=form,
                size=8,
                solver=solver,
                rng=np.random.default_rng(3),
            ).start()
            tally["value"] = tally["adjoint"] = 0
            state.analyze(setting.datum)
            assert tally == {"value": 8, "adjoint": 0}

    @pytest.mark.parametrize("form", FORMS)
    def test_a_linear_observation_needs_no_adjoint(self, dense, form):
        """An observation given as a linear operator with no adjoint at
        all: the run is the one the same operator makes with its adjoint,
        bit for bit, since neither applies one."""

        def refuse(y):
            raise AssertionError("The adjoint of the observation was applied.")

        bare = LinearOperator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x
        )
        guarded = LinearOperator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x, adjoint=refuse
        )
        for solver in (None, gi.CholeskySolver()):
            reference = ensemble_filter(dense, form, solver=solver)(dense.data)
            for operator in (bare, guarded):
                result = ensemble_filter(
                    dense, form, problem=dense.problem_with(operator), solver=solver
                )(dense.data)
                for mine, theirs in zip(result.analyses, reference.analyses):
                    assert same_members(mine, theirs)
                assert result.log_evidence.value == reference.log_evidence.value

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("rtol", [1e-6, 1e-10])
    def test_the_analysis_is_held_to_the_tolerance_its_solver_is_given(
        self, dense, form, rtol
    ):
        """Conjugate gradients at a stated tolerance, against the run a
        factorization makes: the members agree to that tolerance times a
        factor of some hundreds, which the conditioning of ``S`` sets."""
        mine = ensemble_filter(dense, form, solver=gi.CGSolver(rtol=rtol))(dense.data)
        theirs = ensemble_filter(dense, form)(dense.data)
        for own, other in zip(mine.analyses, theirs.analyses):
            assert difference(stacked(own), stacked(other)) < 1e3 * rtol
        assert abs(mine.log_evidence.value - theirs.log_evidence.value) < (
            1e3 * rtol * abs(theirs.log_evidence.value)
        )

    @pytest.mark.parametrize("form", FORMS)
    def test_an_observation_that_is_not_linear_is_evaluated_once_a_member(
        self, dense, form
    ):
        """Whatever the solver, and whatever the number of data: the
        operator it inverts is built from the members' predictions."""
        evaluations = [0]

        def observe(x):
            evaluations[0] += 1
            return dense.observe @ x**3

        operator = Operator.from_callables(dense.space, dense.data_space, observe)
        problem = dense.problem_with(operator, times=(0.0,))
        for solver in (None, gi.CholeskySolver()):
            state = ensemble_filter(
                dense, form, problem=problem, size=9, solver=solver
            ).start()
            evaluations[0] = 0
            state.analyze(dense.data[0])
            assert evaluations[0] == 9

    def test_a_tapered_analysis_does_not_cost_the_number_of_data(self, dense):
        spent = {}
        taper = componentwise(dense.space, taper_matrix(4, 1.2))
        for count in (30, 300):
            rng = np.random.default_rng(count)
            data_space = EuclideanSpace(count)
            operator, tally = counting(
                LinearOperator.from_matrix(
                    dense.space,
                    data_space,
                    rng.standard_normal((count, 4)) / np.sqrt(count),
                    form="components",
                )
            )
            error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.3)
            problem = dense.problem_with(operator, error=error, times=(0.0,))
            datum = problem.simulate(dense.prior, rng=rng).data[0]
            tally[0] = 0
            state = ensemble_filter(
                dense,
                "stochastic",
                problem=problem,
                size=8,
                solver=None,
                evidence=None,
                localization=taper,
            ).start()
            state.analyze(datum)
            spent[count] = tally[0]
        assert spent[300] <= 1.2 * spent[30]
        assert spent[300] < 300

    @pytest.mark.parametrize("form", FORMS)
    def test_each_observation_s_solver_solves_its_analysis(self, dense, form):
        """The observation's own, the filter's for one that has none, and
        what a factory makes of the operator it is handed: the covariance
        of the data the members predict plus the error's, for an
        observation that is linear as for one that is not."""
        log, made = [], []

        def factory(operator):
            made.append(operator)
            return Recording("made", log)

        linear = ForwardProblem(dense.operator, error=dense.error)
        curved = ForwardProblem(cubed(dense), error=dense.error)
        problem = AssimilationProblem(
            dense.system,
            [
                (0.0, linear, Recording("own", log)),
                (0.4, linear),
                (0.9, linear, factory),
                (1.3, curved, factory),
                (1.7, curved),
            ],
            process_error=dense.noise,
            start=dense.start,
        )
        data = problem.simulate(dense.prior, rng=np.random.default_rng(2)).data
        fallback = Recording("fallback", log)
        state = ensemble_filter(dense, form, problem=problem, solver=fallback).start()
        for datum in data:
            state.analyze(datum)
        assert [name for name, _ in log] == ["own", "fallback", "made", "made"] + [
            "fallback"
        ]
        assert not any(isinstance(operator, NormalOperator) for _, operator in log)
        assert made[0] is log[2][1] and made[1] is log[3][1]
        # The operator of either observation: the sample covariance of
        # what the members predict, plus the error's.
        gram = dense.data_space.gram_matrix()
        for operator, cycle, power in ((made[0], 2, 1), (made[1], 3, 3)):
            rows = stacked(state._cycles[cycle].forecast)
            spread = (
                sample_covariance(rows**power @ dense.observe.T)
                + dense.error_covariance
            )
            held = np.linalg.solve(gram, operator.matrix(form="galerkin"))
            assert difference(held @ np.linalg.inv(gram), spread) < 1e-10
        # And the run is the one a factorization makes.
        direct = ensemble_filter(dense, form, problem=problem)(data)
        for own, other in zip(state.result().analyses, direct.analyses):
            assert difference(stacked(own), stacked(other)) < 1e-8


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

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("kind", ["linear", "not linear"])
    def test_without_it_no_determinant_is_taken(self, dense, form, kind, monkeypatch):
        calls = self.count_determinants(monkeypatch)
        operator = dense.operator if kind == "linear" else cubed(dense)
        problem = dense.problem_with(operator)
        for evidence in (None, False):
            ensemble = ensemble_filter(dense, form, problem=problem, evidence=evidence)
            assert ensemble.evidence is None
            result = ensemble(dense.data)
            assert result.log_evidence is None
            assert result.log_evidence_increments is None
            assert ensemble.start().log_evidence is None
            assert "no log evidence estimate" in repr(result)
        assert calls == []
        asked = ensemble_filter(dense, form, problem=problem, evidence=True)(dense.data)
        assert len(calls) == 3
        assert all(isinstance(i, Estimate) for i in asked.log_evidence_increments)
        assert asked.log_evidence.standard_error == 0.0
        assert "log evidence estimate -" in repr(asked)
        # The members do not depend on whether it was asked for.
        silent = ensemble_filter(dense, form, problem=problem, evidence=None)(
            dense.data
        )
        assert same_members(silent.analyses[-1], asked.analyses[-1])

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("kind", ["linear", "not linear"])
    def test_a_stochastic_determinant_gives_an_estimate_with_its_error(
        self, dense, form, kind, monkeypatch
    ):
        calls = self.count_determinants(monkeypatch)
        operator = dense.operator if kind == "linear" else cubed(dense)
        problem = dense.problem_with(operator)
        exact = ensemble_filter(dense, form, problem=problem)(dense.data)
        del calls[:]
        options = {
            "method": "stochastic",
            "samples": 400,
            "rng": np.random.default_rng(4),
        }
        result = ensemble_filter(dense, form, problem=problem, evidence=options)(
            dense.data
        )
        assert len(calls) == 3 and all(c["method"] == "stochastic" for c in calls)
        errors = np.array([i.standard_error for i in result.log_evidence_increments])
        assert np.all(errors > 0.0)
        total = result.log_evidence
        assert total.standard_error == pytest.approx(np.sqrt(np.sum(errors**2)))
        assert abs(total.value - exact.log_evidence.value) < 4.0 * total.standard_error
        assert total.standard_error < 1.0
        assert same_members(result.analyses[-1], exact.analyses[-1])

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("kind", ["linear", "not linear"])
    def test_it_is_the_density_of_the_data_under_the_predictions_gaussian(
        self, dense, form, kind
    ):
        """By hand, for an observation that is linear and for one that is
        not: the log density of the data, with respect to the volume of the
        data space's own inner product, under the Gaussian with the mean of
        the data the forecast members predict and their sample covariance
        plus the error's."""
        power = 1 if kind == "linear" else 3
        operator = dense.operator if kind == "linear" else cubed(dense)
        result = ensemble_filter(dense, form, problem=dense.problem_with(operator))(
            dense.data
        )
        gram = dense.data_space.gram_matrix()
        for forecast, data, increment in zip(
            result.forecasts, dense.data, result.log_evidence_increments
        ):
            predicted = stacked(forecast) ** power @ dense.observe.T
            spread = sample_covariance(predicted) + dense.error_covariance
            residual = data - predicted.mean(axis=0) - dense.error_mean
            expected = (
                -0.5 * residual @ np.linalg.solve(spread, residual)
                - 0.5 * np.linalg.slogdet(2.0 * np.pi * spread)[1]
                - 0.5 * np.linalg.slogdet(gram)[1]
            )
            assert increment.value == pytest.approx(expected, rel=1e-10)
            assert increment.standard_error == 0.0
            # The controls: without the constant, and without the misfit.
            misfit = -0.5 * residual @ np.linalg.solve(spread, residual)
            assert abs(increment.value - misfit) > 1e-2
            assert abs(increment.value - (expected - misfit)) > 1e-3

    @pytest.mark.parametrize("form", FORMS)
    def test_each_observation_s_determinant_has_a_stream_of_its_own(
        self, dense, form, monkeypatch
    ):
        calls = self.count_determinants(monkeypatch)
        evidence = {"method": "stochastic", "samples": 30}
        ensemble_filter(dense, form, evidence=evidence)(dense.data)
        keys = [call["rng"].bit_generator.seed_seq.spawn_key for call in calls]
        assert len(keys) == 3 == len(set(keys))

    @pytest.mark.parametrize(
        ("form", "kind"),
        [
            ("stochastic", "linear"),
            ("stochastic", "not linear"),
            ("stochastic", "tapered"),
            ("square_root", "linear"),
            ("square_root", "not linear"),
        ],
    )
    def test_a_stochastic_evidence_is_the_same_each_time_the_filter_is_called(
        self, dense, form, kind
    ):
        """Its draws come from streams fixed by a seed, the filter's own or
        that of a generator given with the evidence's options, and by the
        observation's place in the record."""
        operator = cubed(dense) if kind == "not linear" else dense.operator
        options = {"problem": dense.problem_with(operator)}
        if kind == "tapered":
            options["localization"] = componentwise(dense.space, taper_matrix(4, 1.2))
        evidence = {"method": "stochastic", "samples": 30}
        ensemble = ensemble_filter(dense, form, evidence=evidence, **options)
        values = [ensemble(dense.data).log_evidence for _ in range(3)]
        assert values[0].standard_error > 0.0
        assert values[0].value == values[1].value == values[2].value
        # The filter's seed is the evidence's, unless the options carry one.
        same = ensemble_filter(dense, form, evidence=evidence, **options)(dense.data)
        assert same.log_evidence.value == values[0].value
        other = ensemble_filter(
            dense, form, evidence=evidence, rng=np.random.default_rng(4), **options
        )(dense.data)
        assert other.log_evidence.value != values[0].value
        generator = np.random.default_rng(9)
        before = generator.bit_generator.state
        seeded = [
            ensemble_filter(
                dense,
                form,
                evidence={**evidence, "rng": np.random.default_rng(9)},
                **options,
            )(dense.data),
            ensemble_filter(
                dense, form, evidence={**evidence, "rng": generator}, **options
            )(dense.data),
        ]
        assert seeded[0].log_evidence.value == seeded[1].log_evidence.value
        assert seeded[0].log_evidence.value != values[0].value
        assert generator.bit_generator.state == before
        # The members are those of the run with no evidence at all.
        assert same_members(seeded[0].analyses[-1], same.analyses[-1])


# --------------------------------------------------------------------------- #
#                                 Localization                                #
# --------------------------------------------------------------------------- #


def taper_matrix(size, length):
    """A correlation matrix between points on a line: positive definite,
    with ones on its diagonal."""
    positions = np.arange(size)
    return np.exp(-np.abs(positions[:, None] - positions[None, :]) / length)


def correlation_operator(space, matrix):
    """The covariance operator of a law whose components have a given
    covariance matrix: its Galerkin matrix is ``G S G``."""
    gram = space.gram_matrix()
    return LinearOperator.from_matrix(
        space,
        space,
        gram @ matrix @ gram,
        form="galerkin",
        traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
    )


def componentwise(space, matrix):
    """The localization whose correlation has a given covariance of
    components, on a space whose components are values at points."""
    return Localization(
        correlation_operator(space, matrix), multiplication="componentwise"
    )


class TestLocalization:
    def test_the_tapered_covariance_is_the_schur_product_of_the_components(
        self, dense, rng
    ):
        """On a dense metric: the operator has the covariance of components
        ``taper * sample covariance``, entry by entry. The same product
        taken on the Galerkin matrices is another operator."""
        space = dense.space
        rows = rng.standard_normal((6, 4))
        anomalies = rows - rows.mean(axis=0)
        taper = taper_matrix(4, 1.5)
        tapered = componentwise(space, taper).covariance(list(anomalies))
        gram = space.gram_matrix()
        held = np.linalg.solve(
            gram, np.linalg.solve(gram, tapered.matrix(form="galerkin")).T
        )
        expected = taper * sample_covariance(rows)
        assert difference(held, expected) < ROUNDING
        matrix = tapered.matrix(form="galerkin")
        assert difference(matrix, matrix.T) < ROUNDING
        assert (
            np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).min()
            > -ROUNDING * np.abs(matrix).max()
        )
        mistaken = taper * (gram @ sample_covariance(rows) @ gram)
        assert difference(mistaken, gram @ expected @ gram) > 1e-2

    @pytest.mark.parametrize("order", [1.0, 2.0])
    def test_on_a_circle_it_is_the_product_of_the_two_point_functions(self, order, rng):
        """The tapered ``P_f H*`` for point values at grid points, against
        the dense computation: the ensemble's two-point covariance between
        every grid point and each observed point, times the correlation
        function at the distance between them."""
        points = 16
        space = circle.Sobolev(points, order, 0.3)
        correlation = space.heat_measure(0.5, pointwise_std=1.0)
        taper = Localization(correlation)
        grid = space.grid_axes[0]
        members = space.sobolev_measure(2.0, 0.4).samples(5, rng=rng)
        mean = space.sample_expectation(members)
        anomalies = [member - mean for member in members]
        tapered = taper.covariance(anomalies)
        stations = [2, 7, 11]
        # The representer of a grid value, through the metric: its inner
        # product with a field is the field's value there.
        values = np.array(anomalies)
        two_point = values.T @ values / (len(members) - 1)
        length = space.lengths[0]
        for station in stations:
            unit = np.zeros(points)
            unit[station] = 1.0
            functional = gi.LinearFunctional.from_derivative_components(
                space, space.to_components(unit) * points / length
            )
            representer = functional.representer
            assert abs(
                space.inner_product(representer, members[0]) - members[0][station]
            ) < (ROUNDING * np.abs(members[0]).max())
            separation = np.abs(grid - grid[station])
            distances = np.minimum(separation, length - separation)
            function = space.covariance_function(correlation, distances)
            assert abs(function[station] - 1.0) < 1e-9
            expected = function * two_point[:, station]
            assert difference(tapered(representer), expected) < 1e-9
            # The control: the untapered covariance is another function.
            assert difference(two_point[:, station], expected) > 0.05

    def test_on_a_sphere_it_is_the_product_up_to_the_truncation(self):
        """The tapered ``H P_f H*`` between points on a sphere, against the
        ensemble's two-point covariance times the correlation function.
        With fields smooth at the truncation the two agree to rounding;
        with scales near the shortest the basis resolves the product of two
        fields leaves the basis and they differ by a few percent. Either
        way what is applied is a covariance."""
        pytest.importorskip("pyshtools")
        from pygeoinf.symmetric_space import sphere

        def gap(lmax, correlation_scale, member_scale):
            rng = np.random.default_rng(2)
            space = sphere.Sobolev(lmax, 1.5, 0.3)
            correlation = space.heat_measure(correlation_scale, pointwise_std=1.0)
            members = space.heat_measure(member_scale, pointwise_std=1.0).samples(
                5, rng=rng
            )
            anomalies = EnsembleMeasure(space, members).anomalies
            tapered = Localization(correlation).covariance(anomalies)
            observe = space.point_evaluation_operator(
                [space.random_point(rng=rng) for _ in range(6)]
            )
            data_space = observe.codomain
            representers = [
                observe.adjoint(data_space.basis_vector(index)) for index in range(6)
            ]
            values = np.array([observe(anomaly) for anomaly in anomalies])
            two_point = values.T @ values / (len(members) - 1)
            function = np.array(
                [observe(correlation.covariance(vector)) for vector in representers]
            )
            assert difference(np.diag(function), np.ones(6)) < ROUNDING
            mine = np.array([observe(tapered(vector)) for vector in representers])
            matrix = tapered.matrix(form="galerkin")
            assert difference(matrix, matrix.T) < ROUNDING
            spectrum = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
            assert spectrum.min() > -ROUNDING * spectrum.max()
            # The control: without the taper it is another matrix.
            assert difference(two_point, function * two_point) > 0.05
            return difference(mine, function * two_point)

        assert gap(16, 0.5, 0.6) < ROUNDING
        assert 1e-3 < gap(8, 0.5, 0.25) < 0.1
        assert 1e-3 < gap(8, 0.2, 0.25) < 0.1

    def test_a_correlation_identically_one_changes_nothing(self, dense):
        """On a dense metric, with every entry of the correlation one."""
        taper = componentwise(dense.space, np.ones((4, 4)))
        plain = ensemble_filter(dense, "stochastic")(dense.data)
        tapered = ensemble_filter(dense, "stochastic", localization=taper)(dense.data)
        for mine, theirs in zip(plain.analyses, tapered.analyses):
            assert difference(stacked(mine), stacked(theirs)) < 1e-9
        assert abs(plain.log_evidence.value - tapered.log_evidence.value) < 1e-9 * abs(
            plain.log_evidence.value
        )

    def test_a_constant_correlation_function_changes_nothing_on_a_circle(self):
        """The invariant measure with variance on the constant mode alone:
        its correlation function is one at every distance."""
        space = circle.Sobolev(15, 1.0, 0.3)
        constant = np.zeros(space.dim)
        constant[space.laplacian_eigenvalues == 0.0] = 1.0
        correlation = space.invariant_measure(constant, pointwise_std=1.0)
        function = space.covariance_function(correlation, np.linspace(0.0, 3.0, 7))
        assert difference(function, np.ones(7)) < ROUNDING
        model, problem, prior, data = advection_record(space, cycles=3)
        options = dict(form="stochastic", size=6)
        plain = EnsembleKalmanFilter(
            problem, prior, rng=np.random.default_rng(1), **options
        )(data)
        tapered = EnsembleKalmanFilter(
            problem,
            prior,
            localization=Localization(correlation),
            rng=np.random.default_rng(1),
            **options,
        )(data)
        for mine, theirs in zip(plain.analyses, tapered.analyses):
            assert difference(stacked(mine), stacked(theirs)) < 1e-8

    def test_the_filter_moves_each_member_by_the_tapered_kalman_operator(self, dense):
        """Every analysis by hand, with the sample covariance of the
        components multiplied by the taper before the gain is formed, and
        the draws the analysis made."""
        taper = taper_matrix(4, 1.2)
        localization = componentwise(dense.space, taper)
        state = ensemble_filter(dense, "stochastic", localization=localization).start()
        for data in dense.data:
            state.analyze(data)
        for cycle, data in zip(state._cycles, dense.data):
            rows = stacked(cycle.forecast)
            draws = np.array(cycle.update.perturbations)
            gain, _, _, spread = dense.kalman(rows, data, taper=taper)
            expected = rows + (data - rows @ dense.observe.T - draws) @ gain.T
            assert difference(stacked(cycle.analysis), expected) < 1e-9
            untapered, _, _, _ = dense.kalman(rows, data)
            other = rows + (data - rows @ dense.observe.T - draws) @ untapered.T
            assert difference(stacked(cycle.analysis), other) > 1e-2
            # The tapered P_f H*, vector by vector, and the tapered S: the
            # normal operator of the analysis's inversion.
            tapered = localization.covariance(cycle.forecast.anomalies)
            sensed = [
                dense.operator.adjoint(dense.data_space.basis_vector(index))
                for index in range(3)
            ]
            cross = np.array([tapered(vector) for vector in sensed]).T
            gram = dense.data_space.gram_matrix()
            assert isinstance(cycle.update.normal, NormalOperator)
            claimed = (taper * sample_covariance(rows)) @ dense.observe.T
            assert difference(cross, claimed @ gram) < 1e-9
            held = np.linalg.solve(gram, cycle.update.normal.matrix(form="galerkin"))
            assert difference(held @ np.linalg.inv(gram), spread) < 1e-9

    def test_it_holds_a_small_ensemble_to_the_kalman_filter_on_advection(self):
        """Ten members on a circle of thirty-three points, a field carried
        past nine stations. Without a taper the ensemble's long-range
        covariances are noise and the filter loses the state; with one it
        stays near the Kalman filter. On each of three seeds the tapered
        error is below a quarter of the untapered one: measured, between a
        tenth and a sixth."""
        space = circle.Sobolev(33, 1.0, 0.1)
        model, problem, prior, data = advection_record(space, cycles=8)
        kalman = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        taper = Localization(space.heat_measure(0.3, pointwise_std=1.0))

        def error(localization, seed):
            result = EnsembleKalmanFilter(
                problem,
                prior,
                form="stochastic",
                size=10,
                localization=localization,
                rng=np.random.default_rng(seed),
            )(data)
            gaps = [
                space.squared_norm(space.subtract(mine.expectation, exact.expectation))
                for mine, exact in zip(result.analyses[2:], kalman.analyses[2:])
            ]
            return np.sqrt(np.mean(gaps))

        for seed in range(3):
            assert error(taper, seed) < 0.25 * error(None, seed)

    def test_what_an_analysis_costs_in_applications_of_the_taper(self, dense):
        """One application of the tapered covariance is one of the
        correlation for each member. With three data and seven members the
        Kalman operator is applied through the basis of the data space, at
        one application of the covariance for each datum; a factorization
        takes ``S`` from those columns at no more; and the default solver,
        which assembles nothing, applies the covariance once for each
        iteration of the three solves. With more data than members a
        factorization costs one application for each datum as well."""
        calls = []
        inner = correlation_operator(dense.space, taper_matrix(4, 1.2))

        def counted(vector):
            calls.append(1)
            return inner(vector)

        taper = Localization(
            LinearOperator.self_adjoint(
                dense.space, counted, traits=Traits.POSITIVE_SEMIDEFINITE
            ),
            multiplication="componentwise",
        )
        size, count = 7, dense.data_space.dim
        spent = {}
        for name, solver in (("direct", gi.CholeskySolver()), ("default", None)):
            state = ensemble_filter(
                dense,
                "stochastic",
                size=size,
                localization=taper,
                solver=solver,
                evidence=None,
            ).start()
            del calls[:]
            state.analyze(dense.data[0])
            spent[name] = len(calls)
        assert spent["direct"] == size * count
        assert spent["default"] % size == 0
        # One application for each datum, and at least one and no more than
        # a few for each of the three solves on a space of three dimensions.
        assert 2 * size * count <= spent["default"] <= (count + 4) * size * count
        # Two members and three data: the columns, one for each datum.
        few = ensemble_filter(
            dense,
            "stochastic",
            size=2,
            localization=taper,
            solver=gi.CholeskySolver(),
            evidence=None,
        ).start()
        del calls[:]
        few.analyze(dense.data[0])
        assert len(calls) == 2 * count

    def test_the_square_root_form_refuses_it(self, dense):
        taper = componentwise(dense.space, taper_matrix(4, 1.2))
        with pytest.raises(TypeError, match="cannot honor a localization") as refusal:
            ensemble_filter(dense, "square_root", localization=taper)
        assert "form='stochastic'" in str(refusal.value)

    def test_an_observation_that_is_not_linear_refuses_it(self, dense):
        taper = componentwise(dense.space, taper_matrix(4, 1.2))
        blind = Operator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x
        )
        with pytest.raises(TypeError, match="Observation 0 is not linear"):
            ensemble_filter(
                dense,
                "stochastic",
                problem=dense.problem_with(blind),
                localization=taper,
            )

    def test_a_taper_on_another_space_is_refused(self, dense):
        elsewhere = componentwise(make_dense_metric_space(5), taper_matrix(5, 1.0))
        with pytest.raises(ValueError, match="not on the state space"):
            ensemble_filter(dense, "stochastic", localization=elsewhere)
        with pytest.raises(TypeError, match="takes a Localization"):
            ensemble_filter(dense, "stochastic", localization=taper_matrix(4, 1.0))

    def test_a_correlation_is_checked_where_it_can_be(self, dense):
        space = circle.Sobolev(15, 1.0, 0.3)
        with pytest.raises(ValueError, match="pointwise_std=1.0"):
            Localization(space.heat_measure(0.5, pointwise_std=2.0))
        taper = Localization(space.heat_measure(0.5, pointwise_std=1.0))
        assert taper.state_space == space and "Localization" in repr(taper)
        assert taper.operator.domain == space
        with pytest.raises(TypeError, match="does not multiply its vectors"):
            Localization(gaussian(dense.space, taper_matrix(4, 1.0)))
        # A measure is taken for its covariance operator.
        measured = Localization(
            gaussian(dense.space, taper_matrix(4, 1.0)), multiplication="componentwise"
        )
        assert measured.state_space == dense.space
        with pytest.raises(ValueError, match="componentwise"):
            Localization(gaussian(dense.space, np.identity(4)), multiplication="rows")
        # A space with a product of its own has components that are not
        # values at points, and the componentwise product is not offered.
        with pytest.raises(ValueError, match="multiplies its vectors itself") as no:
            Localization(
                space.heat_measure(0.5, pointwise_std=1.0),
                multiplication="componentwise",
            )
        assert "Leave multiplication= out" in str(no.value)
        with pytest.raises(TypeError, match="GaussianMeasure"):
            Localization(taper_matrix(4, 1.0))
        with pytest.raises(TypeError, match="operator on the state space"):
            Localization(dense.operator)
        with pytest.raises(ValueError, match="at least two"):
            taper.covariance([space.zero()])
        precision_only = gi.GaussianMeasure(
            dense.space, precision=gaussian(dense.space, np.identity(4)).covariance
        )
        with pytest.raises(ValueError, match="no covariance operator"):
            Localization(precision_only, multiplication="componentwise")

    def test_a_multiplication_may_be_given_as_a_function(self, dense, rng):
        """The caller's own product: here the componentwise one, written
        out with its adjoint in the dense metric."""
        space = dense.space
        gram = space.gram_matrix()

        def multiply(vector):
            return LinearOperator.from_callables(
                space,
                space,
                lambda u: vector * u,
                adjoint=lambda v: np.linalg.solve(gram, vector * (gram @ v)),
            )

        taper = taper_matrix(4, 1.5)
        correlation = correlation_operator(space, taper)
        rows = rng.standard_normal((5, 4))
        anomalies = list(rows - rows.mean(axis=0))
        mine = Localization(correlation, multiplication=multiply).covariance(anomalies)
        theirs = componentwise(space, taper).covariance(anomalies)
        assert (
            difference(mine.matrix(form="galerkin"), theirs.matrix(form="galerkin"))
            < ROUNDING
        )


def counting_taper(space, matrix):
    """The localization whose correlation has a given covariance of
    components, counting the applications of the correlation: the
    localization, and the count."""
    inner = correlation_operator(space, matrix)
    calls = [0]

    def value(vector):
        calls[0] += 1
        return inner(vector)

    operator = LinearOperator.self_adjoint(
        space, value, traits=Traits.POSITIVE_SEMIDEFINITE
    )
    return Localization(operator, multiplication="componentwise"), calls


def tapered_analysis(
    setting, localization, *, size, solver, evidence=None, n_jobs=None
):
    """The one analysis of a :class:`ManyData` setting by a stochastic filter
    with the localization: the filter's state after it."""
    state = EnsembleKalmanFilter(
        setting.problem(),
        setting.prior,
        form="stochastic",
        size=size,
        localization=localization,
        solver=solver,
        evidence=evidence,
        rng=np.random.default_rng(3),
        n_jobs=n_jobs,
    ).start()
    state.analyze(setting.datum)
    return state


class TestATaperedAnalysisThroughTheColumns:
    """Six members, and three data or fourteen: fewer data than members,
    and more. Twenty state variables on a dense metric, data on a dense
    metric of their own, and an error that is neither centered nor
    diagonal. Only the stochastic form takes a localization; the
    square-root form refuses one (above)."""

    SIZE = 6
    TAPER = taper_matrix(20, 3.0)

    @pytest.mark.parametrize("count", [3, 14])
    @pytest.mark.parametrize(
        "solver", [gi.CholeskySolver(), gi.LUSolver()], ids=["cholesky", "lu"]
    )
    def test_it_is_the_inversion_s_analysis_member_by_member(self, count, solver):
        """A factorization of the Galerkin matrix and one of the components:
        to rounding, each member moved by the Kalman operator of the
        inversion whose prior has the tapered covariance, applied to its
        own perturbed innovation; that is, the tapered Kalman analysis of
        the components by hand. The evidence is the density of the data
        under the Gaussian of the predictions' mean and ``S``, with respect
        to the volume of the data space's inner product. The control: an
        ``S`` whose ``H P_f H*`` is the Galerkin matrix taken for the
        components, the data space's metric applied once too often, moves
        the members elsewhere."""
        setting = ManyData(count)
        localization = componentwise(setting.space, self.TAPER)
        state = tapered_analysis(
            setting, localization, size=self.SIZE, solver=solver, evidence=True
        )
        cycle = state._cycles[0]
        forecast, draws = cycle.forecast, cycle.update.perturbations
        data_space, observe = setting.data_space, setting.operator

        prior = gi.GaussianMeasure(
            setting.space,
            expectation=forecast.expectation,
            covariance=localization.covariance(forecast.anomalies),
            unsafe=True,
        )
        inversion = gi.LinearGaussianInversion(
            LinearForwardProblem(observe, error=setting.error),
            prior,
            solver=gi.CholeskySolver(),
        )
        kalman = inversion.kalman_operator
        moved = [
            member
            + kalman(
                data_space.subtract(
                    data_space.subtract(setting.datum, observe(member)), draw
                )
            )
            for member, draw in zip(forecast.members, draws)
        ]
        assert difference(stacked(cycle.analysis), np.array(moved)) < ROUNDING

        rows, read = stacked(forecast), setting.read
        covariance = self.TAPER * sample_covariance(rows)
        spread = read @ covariance @ read.T + setting.error_covariance
        gain = covariance @ read.T @ np.linalg.inv(spread)
        departures = setting.datum - rows @ read.T - np.array(draws)
        expected = rows + departures @ gain.T
        assert difference(stacked(cycle.analysis), expected) < ROUNDING

        gram = data_space.gram_matrix()
        residual = setting.datum - (rows @ read.T).mean(axis=0) - setting.error_mean
        density = (
            -0.5 * residual @ np.linalg.solve(spread, residual)
            - 0.5 * np.linalg.slogdet(2.0 * np.pi * spread)[1]
            - 0.5 * np.linalg.slogdet(gram)[1]
        )
        increment = state.result().log_evidence_increments[0]
        assert increment.value == pytest.approx(density, rel=ROUNDING)
        assert increment.standard_error == 0.0

        mistaken = gram @ read @ covariance @ read.T + setting.error_covariance
        other = rows + departures @ (covariance @ read.T @ np.linalg.inv(mistaken)).T
        assert difference(expected, other) > 1e-2

    @pytest.mark.parametrize("count", [3, 14])
    def test_a_factorization_applies_the_taper_once_for_each_datum(self, count):
        """``N m`` applications of the correlation, ``N`` for each
        application of the tapered covariance and one of those for each
        datum, the evidence asked for or not: ``S`` is taken from the
        columns, and every member is moved through them. Probing ``S``
        and then moving each member by the inversion's Kalman operator
        would cost ``N (m + N)``."""
        setting = ManyData(count)
        localization, calls = counting_taper(setting.space, self.TAPER)
        for evidence in (None, True):
            state = EnsembleKalmanFilter(
                setting.problem(),
                setting.prior,
                form="stochastic",
                size=self.SIZE,
                localization=localization,
                solver=gi.CholeskySolver(),
                evidence=evidence,
                rng=np.random.default_rng(3),
            ).start()
            calls[0] = 0
            state.analyze(setting.datum)
            assert calls[0] == self.SIZE * count

    @pytest.mark.parametrize("count", [3, 6, 14])
    def test_a_solver_that_iterates_takes_the_fewer_solves(self, count):
        """Conjugate gradients apply ``S``, and with it the tapered
        covariance, once in each iteration, whichever way the members are
        moved: through the columns at one application and one solve for
        each datum, or through the inversion's Kalman operator at one of
        each for each member. The analysis makes as many solves as the
        fewer of the two, and every application of the correlation is
        accounted for: ``N`` for each column or member and ``N`` for each
        iteration."""
        setting = ManyData(count)
        localization, calls = counting_taper(setting.space, self.TAPER)
        starts, steps = [0], [0]

        def note(step):
            if step.iteration == 0:
                starts[0] += 1
            else:
                steps[0] += 1

        state = EnsembleKalmanFilter(
            setting.problem(),
            setting.prior,
            form="stochastic",
            size=self.SIZE,
            localization=localization,
            solver=gi.CGSolver(rtol=1e-10, callback=note),
            rng=np.random.default_rng(3),
        ).start()
        calls[0] = 0
        state.analyze(setting.datum)
        assert starts[0] == min(count, self.SIZE)
        assert calls[0] == self.SIZE * (starts[0] + steps[0])
        direct = tapered_analysis(
            setting,
            componentwise(setting.space, self.TAPER),
            size=self.SIZE,
            solver=gi.CholeskySolver(),
        )
        assert difference(stacked(state.measure), stacked(direct.measure)) < 1e-6

    def test_the_columns_do_not_depend_on_the_workers(self):
        """More data than members, the columns made in two processes."""
        setting = ManyData(14)
        localization = componentwise(setting.space, self.TAPER)
        options = dict(size=self.SIZE, solver=gi.CholeskySolver(), evidence=True)
        serial = tapered_analysis(setting, localization, **options)
        parallel = tapered_analysis(setting, localization, n_jobs=2, **options)
        assert same_members(serial.measure, parallel.measure)
        assert serial.log_evidence.value == parallel.log_evidence.value

    def test_a_factorization_s_own_workers_make_them_where_the_filter_has_none(
        self, monkeypatch
    ):
        """The workers each loop of the analysis is asked to use: the
        solver's two where the filter names none, and the filter's one
        where it does. The answer is the same either way."""
        import pygeoinf.assimilation.ensemble as module

        asked = []
        original = module.parallel_map

        def recording(function, items, /, *, n_jobs=None):
            asked.append(n_jobs)
            return original(function, items, n_jobs=n_jobs)

        monkeypatch.setattr(module, "parallel_map", recording)
        setting = ManyData(14)
        localization = componentwise(setting.space, self.TAPER)
        solver = gi.CholeskySolver(n_jobs=2)
        runs = {}
        for workers in (None, 1):
            del asked[:]
            runs[workers] = tapered_analysis(
                setting, localization, size=self.SIZE, solver=solver, n_jobs=workers
            )
            assert (2 in asked) == (workers is None)
        assert same_members(runs[None].measure, runs[1].measure)

    @staticmethod
    def spent(count, size, *, columns=None, solver=None):
        """The applications of the correlation in one analysis with a
        factorization, and the state after it."""
        setting = ManyData(count)
        localization, calls = counting_taper(
            setting.space, TestATaperedAnalysisThroughTheColumns.TAPER
        )
        state = EnsembleKalmanFilter(
            setting.problem(),
            setting.prior,
            form="stochastic",
            size=size,
            localization=localization,
            solver=gi.CholeskySolver() if solver is None else solver,
            columns=columns,
            rng=np.random.default_rng(3),
        ).start()
        state.analyze(setting.datum)
        return calls[0], state

    @pytest.mark.parametrize(
        ("size", "count"), [(3, 12), (3, 13), (4, 16), (3, 16), (4, 17)]
    )
    def test_a_factorization_holds_the_columns_up_to_four_data_a_member(
        self, size, count
    ):
        """At four data a member and below, ``N m`` applications through
        the columns; one datum more, or one member fewer, and the members
        are moved one at a time after the matrix is probed: ``N (m + N)``."""
        spent, _ = self.spent(count, size)
        if count <= 4 * size:
            assert spent == size * count
        else:
            assert spent == size * (count + size)

    @pytest.mark.parametrize(
        ("size", "count", "columns"), [(3, 13, True), (3, 12, False)]
    )
    def test_either_way_may_be_forced(self, size, count, columns):
        """Through the columns beyond four data a member, and one member at
        a time below: the forced way's applications, and the analysis the
        other way gives, to rounding."""
        forced, mine = self.spent(count, size, columns=columns)
        chosen, theirs = self.spent(count, size)
        assert forced == size * (count if columns else count + size)
        assert chosen == size * (count + size if columns else count)
        assert difference(stacked(mine.measure), stacked(theirs.measure)) < ROUNDING

    @pytest.mark.parametrize(("count", "columns"), [(14, True), (3, False)])
    def test_forced_with_a_solver_that_iterates(self, count, columns):
        """Conjugate gradients through the columns with more data than
        members solve once for each datum, and one member at a time with
        fewer solve once for each member; every application is accounted
        for as before, and the analysis is the factorization's to the
        solver's tolerance."""
        starts, steps = [0], [0]

        def note(step):
            if step.iteration == 0:
                starts[0] += 1
            else:
                steps[0] += 1

        solver = gi.CGSolver(rtol=1e-10, callback=note)
        spent, state = self.spent(count, self.SIZE, columns=columns, solver=solver)
        assert starts[0] == (count if columns else self.SIZE)
        assert spent == self.SIZE * (starts[0] + steps[0])
        _, direct = self.spent(count, self.SIZE)
        assert difference(stacked(state.measure), stacked(direct.measure)) < 1e-6

    def test_what_columns_takes(self, dense):
        taper = componentwise(dense.space, taper_matrix(4, 1.2))
        with pytest.raises(TypeError, match="True, False or None"):
            ensemble_filter(dense, "stochastic", localization=taper, columns=1)
        with pytest.raises(TypeError, match="no localization") as refusal:
            ensemble_filter(dense, "stochastic", columns=True)
        assert "Leave columns= out" in str(refusal.value)
        opaque = OpaqueSpace(np.ones(3))
        observation = LinearOperator.from_callables(
            dense.space, opaque, lambda x: Opaque(dense.observe @ x)
        )
        problem = AssimilationProblem(
            dense.system,
            [(0.4, ForwardProblem(observation))],
            process_error=dense.noise,
            start=dense.start,
        )
        with pytest.raises(TypeError, match="no coordinates") as refusal:
            ensemble_filter(
                dense,
                "stochastic",
                problem=problem,
                localization=taper,
                columns=True,
                evidence=None,
            )
        assert "pass False" in str(refusal.value)
        for columns in (None, False):
            ensemble = ensemble_filter(
                dense,
                "stochastic",
                problem=problem,
                localization=taper,
                columns=columns,
                evidence=None,
            )
            assert ensemble.columns is columns


def advection_record(space, *, cycles):
    """A field carried around a circle and damped, forced by noise of unit
    stationary pointwise variance, and watched at every fourth grid point."""

    def shape(eigenvalues):
        return (1.0 + 0.15**2 * eigenvalues) ** -2.0

    damping = 0.2
    size = 1.0 / space.pointwise_variance(
        lambda eigenvalues: shape(eigenvalues) / (2.0 * damping)
    )
    model = DampedAdvection(
        space,
        velocity=1.0,
        damping=damping,
        noise=lambda eigenvalues: size * shape(eigenvalues),
    )
    stations = space.grid_axes[0][::4]
    observe = space.point_evaluation_operator(stations)
    error = gi.GaussianMeasure.from_standard_deviation(
        EuclideanSpace(len(stations)), 0.1
    )
    times = 0.5 * np.arange(1, cycles + 1)
    problem = model.assimilation_problem(
        [(time, LinearForwardProblem(observe, error=error)) for time in times]
    )
    prior = model.stationary_measure
    data = problem.simulate(prior, rng=np.random.default_rng(0)).data
    return model, problem, prior, data


# --------------------------------------------------------------------------- #
#                               Reproducibility                               #
# --------------------------------------------------------------------------- #


class TestReproducibility:
    @pytest.mark.parametrize("form", FORMS)
    def test_a_filter_called_twice_gives_one_answer(self, dense, form):
        ensemble = ensemble_filter(dense, form)
        first, second = ensemble(dense.data), ensemble(dense.data)
        for mine, theirs in zip(
            first.forecasts + first.analyses, second.forecasts + second.analyses
        ):
            assert same_members(mine, theirs)
        assert first.log_evidence.value == second.log_evidence.value

    @pytest.mark.parametrize("form", FORMS)
    def test_the_same_generator_gives_the_same_result_and_another_does_not(
        self, dense, form
    ):
        first = ensemble_filter(dense, form, rng=np.random.default_rng(11))(dense.data)
        second = ensemble_filter(dense, form, rng=np.random.default_rng(11))(dense.data)
        other = ensemble_filter(dense, form, rng=np.random.default_rng(12))(dense.data)
        assert same_members(first.analyses[-1], second.analyses[-1])
        assert (
            difference(stacked(first.analyses[-1]), stacked(other.analyses[-1])) > 1e-3
        )

    @pytest.mark.parametrize("form", FORMS)
    def test_the_result_does_not_depend_on_the_workers(self, dense, form):
        serial = ensemble_filter(dense, form, n_jobs=1)(dense.data)
        parallel = ensemble_filter(dense, form, n_jobs=2)(dense.data)
        for mine, theirs in zip(
            serial.forecasts + serial.analyses, parallel.forecasts + parallel.analyses
        ):
            assert same_members(mine, theirs)
        assert serial.log_evidence.value == parallel.log_evidence.value

    def test_a_tapered_result_does_not_depend_on_the_workers(self, dense):
        taper = componentwise(dense.space, taper_matrix(4, 1.2))
        serial = ensemble_filter(dense, "stochastic", localization=taper)(dense.data)
        parallel = ensemble_filter(dense, "stochastic", localization=taper, n_jobs=2)(
            dense.data
        )
        assert same_members(serial.analyses[-1], parallel.analyses[-1])

    def test_no_generator_is_kept_and_the_caller_s_is_not_drawn_from(self, dense):
        generator = np.random.default_rng(5)
        ensemble = ensemble_filter(dense, "stochastic", rng=generator)
        ensemble(dense.data)
        assert not any(
            isinstance(value, Generator) for value in vars(ensemble).values()
        )
        assert generator.standard_normal() == np.random.default_rng(5).standard_normal()

    def test_filters_built_one_after_another_from_one_generator_differ(self, dense):
        """Each takes a seed of its own from the generator it is given."""
        generator = np.random.default_rng(5)
        first = ensemble_filter(dense, "stochastic", rng=generator)(dense.data)
        second = ensemble_filter(dense, "stochastic", rng=generator)(dense.data)
        assert (
            difference(stacked(first.analyses[0]), stacked(second.analyses[0])) > 1e-3
        )

    @pytest.mark.parametrize("form", FORMS)
    def test_stepped_by_hand_it_is_the_call(self, dense, form):
        ensemble = ensemble_filter(dense, form, inflation=1.1)
        whole = ensemble(dense.data, output_times=[0.6, 1.5])
        assert isinstance(ensemble, Filter)
        state = ensemble.start()
        assert state.count == 0 and state.time == dense.start
        assert state.next_time == dense.times[0]
        state.analyze(dense.data[0])
        state.analyze(dense.data[1])
        ahead = state.forecast(0.6)
        # A forecast does not advance the state, and asked for twice is the
        # same ensemble.
        assert state.time == 0.4 and state.count == 2
        assert state.forecast(0.6) is ahead
        assert same_members(ahead, whole.outputs[0])
        state.analyze(dense.data[2])
        assert state.next_time is None
        stepped = state.result()
        assert same_members(stepped.analyses[-1], whole.analyses[-1])
        assert (
            stepped.log_evidence.value
            == whole.log_evidence.value
            == state.log_evidence.value
        )
        assert same_members(state.forecast(1.5), whole.outputs[1])
        assert whole.output_times == (0.6, 1.5) and whole.times == dense.times
        with pytest.raises(ValueError, match="no next one"):
            state.analyze(dense.data[0])
        with pytest.raises(ValueError, match="forward in time"):
            state.forecast(0.1)
        for time in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite times"):
                state.forecast(time)
            # Refused before the record is run.
            with pytest.raises(ValueError, match="finite times"):
                ensemble(dense.data, output_times=[0.6, time])

    @pytest.mark.parametrize("form", FORMS)
    def test_asking_for_outputs_does_not_change_the_run(self, dense, form):
        """Before the first observation's interval ends, between two
        observations and after the last: the forecasts and analyses of the
        record are the same bits with the outputs as without."""
        problem = dense.problem_with(dense.operator, times=(0.4, 0.9))
        options = dict(problem=problem, inflation=1.2)
        plain = ensemble_filter(dense, form, **options)(dense.data[1:])
        asked = ensemble_filter(dense, form, **options)(
            dense.data[1:], output_times=[0.1, 0.3, 0.6, 0.7, 1.5, 2.0]
        )
        for mine, theirs in zip(
            plain.forecasts + plain.analyses, asked.forecasts + asked.analyses
        ):
            assert same_members(mine, theirs)
        assert plain.log_evidence_increments == asked.log_evidence_increments
        # Asked for again, an output is the same ensemble.
        again = ensemble_filter(dense, form, **options)(
            dense.data[1:], output_times=[2.0, 0.6]
        )
        assert same_members(again.outputs[0], asked.outputs[5])
        assert same_members(again.outputs[1], asked.outputs[2])

    def test_forecasts_to_two_times_have_independent_draws(self, dense):
        """Two predictions from the last analysis. The system's propagator
        and noise are the same over any interval, so what each member was
        given by the noise is its forecast less the propagator applied to
        the member it started from. Between the two times those are
        uncorrelated, to the sampling error of the ensemble; drawn from one
        stream they would be the same vectors."""
        size = 4000
        ensemble = ensemble_filter(dense, "stochastic", size=size)
        result = ensemble(dense.data, output_times=[1.5, 2.5])
        start = stacked(result.analyses[-1])

        def noise(members):
            return np.array(members) - start @ dense.flow.T

        def correlations(first, second):
            first = (first - first.mean(axis=0)) / first.std(axis=0)
            second = (second - second.mean(axis=0)) / second.std(axis=0)
            return first.T @ second / size

        early, late = (noise(output.members) for output in result.outputs)
        # Each is a draw of the noise: the forecasts are not one another.
        for drawn in (early, late):
            assert difference(sample_covariance(drawn), dense.noise_covariance) < 0.1
        # Sixteen correlations, each of standard deviation one over the
        # root of the size.
        assert np.abs(correlations(early, late)).max() < 4.0 / np.sqrt(size)
        # The control: both forecasts made from one stream.
        shared = [
            noise(
                dense.problem.kernel(time, 0.9).samples(
                    result.analyses[-1].members, rng=np.random.default_rng(8)
                )
            )
            for time in (1.5, 2.5)
        ]
        assert np.array_equal(shared[0], shared[1])
        assert np.diag(correlations(*shared)).min() > 0.999
        # Two forecasts from the start are independent in the same way.
        state = ensemble.start()
        initial = stacked(state.measure)
        drawn = [
            np.array(state.forecast(time).members) - initial @ dense.flow.T
            for time in (0.2, 0.3)
        ]
        assert np.abs(correlations(*drawn)).max() < 4.0 / np.sqrt(size)

    def test_the_seed_is_the_generator_s_next_child_and_not_its_state(self, dense):
        """Numbers drawn from a generator beforehand change nothing; a
        child spawned from it beforehand does, though it leaves the state
        of the generator as it was."""
        fresh = ensemble_filter(dense, "stochastic", rng=np.random.default_rng(11))
        used = np.random.default_rng(11)
        used.standard_normal(7)
        drawn = ensemble_filter(dense, "stochastic", rng=used)
        spawned_from = np.random.default_rng(11)
        spawned_from.spawn(1)
        assert (
            spawned_from.bit_generator.state
            == np.random.default_rng(11).bit_generator.state
        )
        spawned = ensemble_filter(dense, "stochastic", rng=spawned_from)
        reference = fresh(dense.data).analyses[-1]
        assert same_members(drawn(dense.data).analyses[-1], reference)
        other = spawned(dense.data).analyses[-1]
        assert difference(stacked(other), stacked(reference)) > 1e-3

    def test_an_ensemble_given_as_the_prior_is_taken_as_it_is(self, dense):
        members = dense.prior.samples(9, rng=np.random.default_rng(2))
        prior = EnsembleMeasure(dense.space, members)
        ensemble = EnsembleKalmanFilter(dense.problem, prior, form="square_root")
        assert ensemble.size == 9 and ensemble.prior is prior
        result = ensemble(dense.data)
        # The first observation is at the start time: its forecast is the
        # prior's own members.
        assert result.forecasts[0] is prior
        with pytest.raises(ValueError, match="9 members"):
            EnsembleKalmanFilter(dense.problem, prior, form="square_root", size=5)


# --------------------------------------------------------------------------- #
#                         Units, and spaces of any kind                       #
# --------------------------------------------------------------------------- #


class _Breaks(RuntimeError):
    """The error of a model run out of its range."""


class TestAForecastThatRaises:
    """A forecast whose member's run raises leaves the filter at its last
    analysis: the record so far is a run on the data before it, bit for
    bit, under threads too."""

    @staticmethod
    def setting(limit):
        space, data_space = EuclideanSpace(3), EuclideanSpace(2)

        def run(x):
            y = 1.3 * np.asarray(x)
            if y[0] > limit[0]:
                raise _Breaks(f"a member reached {y[0]:.3f}")
            return y

        system = AutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(space, space, run),
        )
        H = LinearOperator.from_matrix(
            space, data_space, np.array([[1.0, 0, 0], [0, 1.0, 0]]), form="components"
        )
        noise = gi.GaussianMeasure.from_standard_deviation(data_space, 0.1)
        problem = AssimilationProblem(
            system,
            [
                (float(t), LinearForwardProblem(H, error=noise), gi.CholeskySolver())
                for t in (1, 2, 3, 4, 5)
            ],
            process_error=gi.GaussianMeasure.from_standard_deviation(space, 0.05),
        )
        prior = gi.GaussianMeasure.from_standard_deviation(space, 1.0)
        # Data that pull the members up until one's run raises.
        data = [np.array([10.0, 0.0]) * (k + 1) for k in range(5)]
        return problem, prior, data

    @pytest.mark.parametrize("n_jobs", [None, 4])
    def test_the_record_so_far_is_a_run_on_the_data_before(self, n_jobs):
        limit = [40.0]
        problem, prior, data = self.setting(limit)

        def make():
            return EnsembleKalmanFilter(
                problem,
                prior,
                form="square_root",
                size=8,
                inflation=1.05,
                rng=np.random.default_rng(5),
                n_jobs=n_jobs,
            )

        with joblib.parallel_config(backend="threading"):
            state = make().start()
            with pytest.raises(_Breaks):
                for datum in data:
                    state.analyze(datum)
            broken = state.result()
            assert 0 < state.count == len(broken.analyses) < len(data)
            with pytest.raises(_Breaks):
                state.analyze(data[state.count])
            limit[0] = np.inf
            fresh = make()(data[: len(broken.analyses)])
        assert broken.times == fresh.times
        for mine, theirs in zip(
            broken.forecasts + broken.analyses,
            fresh.forecasts + fresh.analyses,
            strict=True,
        ):
            assert same_members(mine, theirs)


class TestItIsTheSameFilterInOtherUnits:
    @pytest.mark.parametrize("form", FORMS)
    def test_rescaled_states_and_data_give_rescaled_members(self, dense, form):
        """The state in units a million times smaller and the data in
        units a thousand times larger: every member is the same member,
        rescaled, and the evidence moves by the change of units alone."""
        state_unit, data_unit = 1e-6, 1e3
        space, data_space = dense.space, dense.data_space
        operator = LinearOperator.from_matrix(
            space,
            data_space,
            (data_unit / state_unit) * dense.observe,
            form="components",
        )
        error = gaussian(
            data_space,
            data_unit**2 * dense.error_covariance,
            data_unit * dense.error_mean,
        )
        problem = AssimilationProblem(
            dense.system,
            [(time, ForwardProblem(operator, error=error)) for time in dense.times],
            process_error=gaussian(space, state_unit**2 * dense.noise_covariance),
            start=dense.start,
        )
        prior = gaussian(
            space, state_unit**2 * dense.prior_covariance, state_unit * dense.prior_mean
        )
        options = dict(
            form=form,
            size=10,
            inflation=1.1,
            solver=gi.CholeskySolver(),
            evidence=True,
        )
        scaled = EnsembleKalmanFilter(
            problem, prior, rng=np.random.default_rng(3), **options
        )([data_unit * datum for datum in dense.data])
        plain = EnsembleKalmanFilter(
            dense.problem, dense.prior, rng=np.random.default_rng(3), **options
        )(dense.data)
        for mine, theirs in zip(scaled.analyses, plain.analyses):
            assert difference(stacked(mine), state_unit * stacked(theirs)) < 1e-8
        shift = len(dense.times) * data_space.dim * np.log(data_unit)
        assert abs(
            scaled.log_evidence.value + shift - plain.log_evidence.value
        ) < 1e-8 * abs(plain.log_evidence.value)


class TestOnASpaceWithNoCoordinates:
    @pytest.mark.parametrize("form", FORMS)
    def test_the_filter_works_through_the_inner_product_alone(self, form, rng):
        """Vectors that refuse arithmetic, in a space with no component map:
        the square-root analysis still has the Kalman moments of its
        forecast, read through inner products with probe vectors."""
        weights = np.array([1.0, 2.5, 0.7])
        space, data_space = OpaqueSpace(weights), EuclideanSpace(2)
        flow = np.array([[0.8, 0.3, 0.0], [-0.2, 0.7, 0.1], [0.0, 0.1, 0.6]])
        observe = rng.standard_normal((2, 3))
        error_covariance = 0.04 * np.identity(2)
        system = StochasticSystem(
            space,
            sample=lambda t, s, state, rng: Opaque(
                flow @ state.data + 0.1 * rng.standard_normal(3)
            ),
        )
        observation = Operator.from_callables(
            space, data_space, lambda x: observe @ x.data
        )
        error = gi.GaussianMeasure.from_covariance_matrix(
            data_space, error_covariance, form="galerkin"
        )
        problem = AssimilationProblem(
            system,
            [(time, ForwardProblem(observation, error=error)) for time in (1.0, 2.0)],
        )
        start = np.random.default_rng(0).standard_normal((6, 3))
        prior = EnsembleMeasure(space, [Opaque(row) for row in start])
        data = [rng.standard_normal(2) for _ in range(2)]
        result = EnsembleKalmanFilter(
            problem, prior, form=form, rng=np.random.default_rng(1)
        )(data)
        rows = np.array([member.data for member in result.forecasts[1].members])
        after = np.array([member.data for member in result.analyses[1].members])
        covariance = sample_covariance(rows)
        spread = observe @ covariance @ observe.T + error_covariance
        gain = covariance @ observe.T @ np.linalg.inv(spread)
        if form == "square_root":
            expected = rows.mean(axis=0) + gain @ (
                data[1] - observe @ rows.mean(axis=0)
            )
            assert difference(after.mean(axis=0), expected) < ROUNDING
            assert (
                difference(
                    sample_covariance(after), covariance - gain @ spread @ gain.T
                )
                < 1e-9
            )
        else:
            state = EnsembleKalmanFilter(
                problem, prior, form=form, rng=np.random.default_rng(1)
            ).start()
            state.analyze(data[0])
            state.analyze(data[1])
            draws = np.array(state._cycles[1].update.perturbations)
            expected = rows + (data[1] - rows @ observe.T - draws) @ gain.T
            assert difference(after, expected) < ROUNDING
        # The covariance operator, through the space's inner product.
        probes = [Opaque(row) for row in np.identity(3)]
        analysis = result.analyses[1]
        held = np.array(
            [[analysis.directional_covariance(u, v) for v in probes] for u in probes]
        )
        scaled = weights[:, None] * sample_covariance(after) * weights[None, :]
        assert difference(held, scaled) < 1e-9

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("count", [2, 9])
    def test_a_data_space_needs_no_coordinates_either(self, dense, form, count, rng):
        """Data that refuse arithmetic, in a space with no component map
        and a weighted inner product, fewer than the members and more: the
        analysis is the one by hand on the weighted components."""
        weights = np.linspace(1.0, 2.5, count)
        data_space = OpaqueSpace(weights)
        observe = rng.standard_normal((count, 4))
        # Components with covariance R have the covariance operator R W.
        error_covariance = 0.1 * spd_matrix(rng, count, shift=1.0)
        root = np.linalg.cholesky(error_covariance)
        error = gi.GaussianMeasure(
            data_space,
            covariance=LinearOperator.self_adjoint(
                data_space,
                lambda y: Opaque(error_covariance @ (weights * y.data)),
                traits=Traits.POSITIVE_DEFINITE,
            ),
            sample=lambda rng: Opaque(root @ rng.standard_normal(count)),
        )
        observation = Operator.from_callables(
            dense.space, data_space, lambda x: Opaque(observe @ x)
        )
        problem = AssimilationProblem(
            dense.system,
            [(0.4, ForwardProblem(observation, error=error))],
            process_error=dense.noise,
            start=dense.start,
        )
        datum = rng.standard_normal(count)
        state = EnsembleKalmanFilter(
            problem,
            dense.prior,
            form=form,
            size=7,
            solver=gi.CGSolver(rtol=1e-12),
            rng=np.random.default_rng(1),
        ).start()
        state.analyze(Opaque(datum))
        cycle = state._cycles[0]
        rows, after = stacked(cycle.forecast), stacked(cycle.analysis)
        covariance = sample_covariance(rows)
        spread = observe @ covariance @ observe.T + error_covariance
        gain = covariance @ observe.T @ np.linalg.inv(spread)
        if form == "square_root":
            expected = rows.mean(axis=0) + gain @ (datum - observe @ rows.mean(axis=0))
            assert difference(after.mean(axis=0), expected) < 1e-8
            assert (
                difference(
                    sample_covariance(after), covariance - gain @ spread @ gain.T
                )
                < 1e-8
            )
        else:
            draws = np.array([draw.data for draw in cycle.update.perturbations])
            expected = rows + (datum - rows @ observe.T - draws) @ gain.T
            assert difference(after, expected) < 1e-8

    @pytest.mark.parametrize("form", FORMS)
    def test_an_analysis_costs_vector_operations_in_proportion_to_the_members(
        self, form
    ):
        """Counted on a space that counts: four times the members, four
        times the combinations of vectors and the inner products, where a
        transform formed as a matrix on the members would take sixteen."""
        weights = np.array([1.0, 2.5, 0.7, 1.3, 0.4])
        data_space = EuclideanSpace(2)
        observe = np.random.default_rng(3).standard_normal((2, 5))
        error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.3)
        counts = {}
        for size in (8, 32):
            space = OpaqueSpace(weights)
            observation = Operator.from_callables(
                space, data_space, lambda x: observe @ x.data
            )
            system = StochasticSystem(space, sample=lambda t, s, state, rng: state)
            problem = AssimilationProblem(
                system, [(0.0, ForwardProblem(observation, error=error))]
            )
            rows = np.random.default_rng(size).standard_normal((size, 5))
            prior = EnsembleMeasure(space, [Opaque(row) for row in rows])
            state = EnsembleKalmanFilter(
                problem, prior, form=form, rng=np.random.default_rng(1)
            ).start()
            space.calls.reset()
            state.analyze(np.array([0.2, -0.1]))
            counts[size] = space.calls["axpy"] + space.calls["inner_product"]
        assert counts[8] > 0
        assert counts[32] < 6 * counts[8]


# --------------------------------------------------------------------------- #
#                                  Lorenz-96                                  #
# --------------------------------------------------------------------------- #


def lorenz_experiment(cycles, *, form, size, inflation):
    """Forty variables at the standard forcing, every other one observed at
    each step with unit error, and no model error: the time-averaged error
    of the analysis mean and the ensemble's spread, each a root mean square
    over the variables, after the first quarter of the record."""
    lorenz = Lorenz96(40)
    space, data_space = lorenz.state_space, EuclideanSpace(20)
    observe = LinearOperator.from_matrix(
        space, data_space, np.identity(40)[::2], form="components"
    )
    error = gi.GaussianMeasure.from_standard_deviation(data_space, 1.0)
    times = 0.05 * np.arange(1, cycles + 1)
    problem = AssimilationProblem(
        lorenz, [(time, LinearForwardProblem(observe, error=error)) for time in times]
    )
    start = lorenz.propagator(10.0)(
        8.0 + 0.01 * np.random.default_rng(0).standard_normal(40)
    )
    prior = gi.GaussianMeasure.from_standard_deviation(space, 1.0, expectation=start)
    truth = problem.simulate(prior, rng=np.random.default_rng(1))
    result = EnsembleKalmanFilter(
        problem,
        prior,
        form=form,
        size=size,
        inflation=inflation,
        rng=np.random.default_rng(2),
    )(truth.data)
    burn = cycles // 4
    errors = [
        np.linalg.norm(analysis.expectation - state) / np.sqrt(40)
        for analysis, state in zip(result.analyses[burn:], truth.states[burn:])
    ]
    spreads = [
        np.sqrt(analysis.total_variance / 40) for analysis in result.analyses[burn:]
    ]
    return float(np.mean(errors)), float(np.mean(spreads))


class TestLorenz96:
    """The standard setting. Measured over 80 cycles: an error of 0.35 for
    the square-root form with forty members and an inflation of 1.05, and
    0.38 for the stochastic form with 1.1; over 1000 cycles, 0.34 and 0.40.
    The observation error is one."""

    @pytest.mark.parametrize(
        "form, inflation", [("square_root", 1.05), ("stochastic", 1.1)]
    )
    def test_the_analysis_error_is_below_the_observation_error(self, form, inflation):
        error, spread = lorenz_experiment(80, form=form, size=40, inflation=inflation)
        assert error < 0.6
        assert 0.5 < spread / error < 2.0

    def test_ten_members_with_no_inflation_lose_the_state(self):
        """The control: the same filter, too small and not inflated, ends
        at the error of a guess from the climate, several times the
        observation error, with a spread that claims a quarter of it."""
        error, spread = lorenz_experiment(
            80, form="square_root", size=10, inflation=1.0
        )
        assert error > 2.0
        assert spread < 0.25 * error

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "form, inflation", [("square_root", 1.05), ("stochastic", 1.1)]
    )
    def test_it_holds_over_a_long_record(self, form, inflation):
        error, spread = lorenz_experiment(1000, form=form, size=40, inflation=inflation)
        assert error < 0.6
        assert 0.5 < spread / error < 2.0


# --------------------------------------------------------------------------- #
#                                   Refusals                                  #
# --------------------------------------------------------------------------- #


class TestWhatTheEnsembleFilterRefuses:
    def test_the_form_is_required(self, dense):
        with pytest.raises(TypeError, match="no default") as refusal:
            EnsembleKalmanFilter(dense.problem, dense.prior, size=10)
        assert "'stochastic'" in str(refusal.value)
        assert "'square_root'" in str(refusal.value)
        with pytest.raises(ValueError, match="one of two"):
            EnsembleKalmanFilter(dense.problem, dense.prior, form="etkf", size=10)

    @pytest.mark.parametrize("size", [1, 0, -3, 2.5])
    def test_an_ensemble_smaller_than_two_is_refused(self, dense, size):
        with pytest.raises(ValueError, match="at least two members"):
            EnsembleKalmanFilter(
                dense.problem, dense.prior, form="stochastic", size=size
            )

    def test_the_size_is_required(self, dense):
        with pytest.raises(ValueError, match="pass size="):
            EnsembleKalmanFilter(dense.problem, dense.prior, form="stochastic")

    @pytest.mark.parametrize("inflation", [0.0, -1.0, float("nan"), float("inf")])
    def test_an_inflation_that_is_not_a_positive_factor_is_refused(
        self, dense, inflation
    ):
        with pytest.raises(ValueError, match="positive factor"):
            ensemble_filter(dense, "stochastic", inflation=inflation)

    def test_a_prior_that_is_no_source_of_members_is_refused(self, dense):
        with pytest.raises(TypeError, match="measure to draw"):
            EnsembleKalmanFilter(
                dense.problem, dense.prior_mean, form="stochastic", size=4
            )
        with pytest.raises(ValueError, match="state space"):
            EnsembleKalmanFilter(dense.problem, dense.error, form="stochastic", size=4)
        no_sampler = gi.GaussianMeasure(dense.space, covariance=dense.prior.covariance)
        assert not no_sampler.can_sample
        with pytest.raises(TypeError, match="cannot be sampled"):
            EnsembleKalmanFilter(dense.problem, no_sampler, form="stochastic", size=4)

    def test_set_valued_uncertainties_are_refused(self, dense):
        bounded = AssimilationProblem(
            dense.system,
            dense.problem.observations,
            process_error=Ball(dense.space, radius=1.0),
        )
        with pytest.raises(TypeError, match="set"):
            ensemble_filter(dense, "stochastic", problem=bounded)
        with_set = dense.problem_with(
            dense.operator, error=Ball(dense.data_space, radius=1.0)
        )
        for form in FORMS:
            with pytest.raises(TypeError, match="set-valued"):
                ensemble_filter(dense, form, problem=with_set)

    def test_inputs_with_no_uncertainty_are_refused(self, dense):
        unforced = AssimilationProblem(
            AdditiveDrivenSystem(dense.system), dense.problem.observations
        )
        with pytest.raises(ValueError, match="process_error"):
            ensemble_filter(dense, "stochastic", problem=unforced)

    @pytest.mark.parametrize("form", FORMS)
    def test_a_process_uncertainty_that_cannot_be_drawn_is_refused(self, dense, form):
        """When the filter is built, and not at its first forecast."""
        mute = gi.GaussianMeasure(dense.space, covariance=dense.noise.covariance)
        assert not mute.can_sample
        problem = AssimilationProblem(
            dense.system,
            dense.problem.observations,
            process_error=mute,
            start=dense.start,
        )
        with pytest.raises(ValueError, match="cannot be sampled") as refusal:
            ensemble_filter(dense, form, problem=problem)
        assert "from 0 to 0.4" in str(refusal.value)
        assert "process uncertainty" in str(refusal.value)

    def test_an_error_that_cannot_be_drawn_is_refused_by_the_stochastic_form(
        self, dense
    ):
        mute = gi.GaussianMeasure(dense.data_space, covariance=dense.error.covariance)
        assert not mute.can_sample
        problem = dense.problem_with(dense.operator, error=mute)
        with pytest.raises(ValueError, match="cannot be sampled") as refusal:
            ensemble_filter(dense, "stochastic", problem=problem)
        assert "square_root" in str(refusal.value)
        # The square-root form draws nothing, and takes it.
        result = ensemble_filter(dense, "square_root", problem=problem)(dense.data)
        assert len(result.analyses) == 3

    def test_a_state_space_solver_is_refused(self, dense):
        """An ensemble's covariance has no inverse to solve with."""
        wrapped = gi.ModelSpace(gi.CholeskySolver())
        for form in FORMS:
            with pytest.raises(TypeError, match="observation 0 is given a ModelSpace"):
                ensemble_filter(dense, form, solver=wrapped)
        forward = dense.problem.forward_problems[0]
        problem = AssimilationProblem(
            dense.system,
            [(0.0, forward), (0.4, forward, wrapped)],
            process_error=dense.noise,
            start=dense.start,
        )
        with pytest.raises(TypeError, match="observation 1 is given a ModelSpace"):
            ensemble_filter(dense, "stochastic", problem=problem)
        with pytest.raises(TypeError, match="evidence= is None or False"):
            ensemble_filter(dense, "stochastic", evidence="yes")

    def test_too_many_data_vectors_are_refused(self, dense):
        ensemble = ensemble_filter(dense, "square_root")
        with pytest.raises(ValueError, match="3 observations"):
            ensemble(list(dense.data) * 2)
        assert "EnsembleKalmanFilter" in repr(ensemble)
        assert ensemble.form == "square_root"
        assert isinstance(ensemble.solver, gi.CholeskySolver)
        assert ensemble.evidence == {}
        plain = EnsembleKalmanFilter(
            dense.problem, dense.prior, form="square_root", size=4
        )
        assert plain.solver is None and plain.evidence is None
        assert ensemble.localization is None and ensemble.n_jobs is None
