"""Dynamical systems and the assimilation problem, against matrices by hand.

Everything runs on a three-dimensional state space with a dense Gram matrix,
where an adjoint is not a transpose and a covariance operator is not the
covariance of the components: a system, its noise and its observations are
given as matrices in components, every answer the package gives is formed a
second way with plain linear algebra, and the batch posterior is held to the
sequential recursion on the same record.
"""

import ast
import itertools
import pathlib

import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.stats import multivariate_normal

import pygeoinf as gi
from pygeoinf.algebra.direct_sum import DirectSum, RowLinearOperator
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    AutonomousSystem,
    DrivenSystem,
    DynamicalSystem,
    LinearAutonomousSystem,
    LinearDynamicalSystem,
)
from pygeoinf.geometry import Ball
from pygeoinf.inference import ForwardProblem, LinearForwardProblem
from pygeoinf.probability.base import PushForwardMeasure
from pygeoinf.testing import (
    check_derivative,
    check_measure,
    check_operator,
    check_propagator,
    check_stationary_measure,
)

from .conftest import joblib_cloudpickle, make_dense_metric_space, spd_matrix


def gram_of(space):
    """The Gram matrix of a coordinate space, a direct sum included."""
    return space.apply_gram_to_columns(np.identity(space.dim))


def gaussian(space, covariance, expectation=None):
    """The Gaussian whose components have a given covariance matrix.

    The covariance *operator* of that law has Galerkin matrix ``G S G``, not
    ``S``: the two agree only on an orthonormal basis.
    """
    gram = gram_of(space)
    return gi.GaussianMeasure.from_covariance_matrix(
        space, gram @ covariance @ gram, form="galerkin", expectation=expectation
    )


def component_covariance(measure):
    """The covariance matrix of a Gaussian's components, read back."""
    space = measure.domain
    inverse = np.linalg.inv(gram_of(space))
    return inverse @ measure.covariance.matrix(form="galerkin") @ inverse


def components(space, vector):
    return space.to_components(vector)


class ManyData:
    """A stable linear system of twenty state variables on a dense metric,
    observed once after an interval by *count* data, in a data space with a
    dense metric of its own, through an error that is not centered and
    whose covariance is not diagonal.

    The error's covariance operator is a multiple of the identity plus
    three directions of further variance. The normal operator of the
    analysis, ``H P H* + R``, is then a multiple of the identity plus an
    operator of rank at most twenty-three, whatever the number of data: a
    solver that needs one iteration for each distinct eigenvalue needs no
    more for ten times the data, and a count of applications that grows
    with the data is a count of something assembled.

    Every matrix is of components, as in the settings beside it.
    """

    start = 0.0
    time = 0.4

    def __init__(self, count, *, seed=0):
        rng = np.random.default_rng([seed, count])
        self.count = count
        self.space = space = make_dense_metric_space(20)
        self.data_space = data_space = make_dense_metric_space(count)
        self.flow = 0.9 * np.linalg.qr(rng.standard_normal((20, 20)))[0]
        self.read = rng.standard_normal((count, 20)) / np.sqrt(count)
        self.noise_covariance = 0.05 * spd_matrix(rng, 20, shift=1.0)
        self.prior_covariance = spd_matrix(rng, 20, shift=1.0)
        self.prior_mean = rng.standard_normal(20)
        # In components, the identity operator's covariance is the inverse
        # of the Gram matrix, which is not diagonal.
        further = rng.standard_normal((count, 3)) / np.sqrt(count)
        self.error_covariance = 0.3**2 * np.linalg.inv(gram_of(data_space)) + (
            further @ np.diag([0.5, 0.2, 0.1]) @ further.T
        )
        self.error_mean = 0.1 * rng.standard_normal(count)
        self.prior = gaussian(space, self.prior_covariance, self.prior_mean)
        self.noise = gaussian(space, self.noise_covariance)
        self.error = gaussian(data_space, self.error_covariance, self.error_mean)
        # The covariance the evolution over an interval leaves as it is.
        self.stationary_covariance = solve_discrete_lyapunov(
            self.flow, self.noise_covariance
        )
        self.stationary = gaussian(space, self.stationary_covariance)
        self.operator = LinearOperator.from_matrix(
            space, data_space, self.read, form="components"
        )
        self.system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, self.flow, form="components"
            ),
        )
        self.datum = self.problem().simulate(self.prior, rng=rng).data[0]

    def problem(self, operator=None, *, solver=None, error="own"):
        """The problem of the one observation, through *operator* in place
        of the setting's own, with a solver of its own if one is given."""
        forward = ForwardProblem(
            self.operator if operator is None else operator,
            error=self.error if isinstance(error, str) else error,
        )
        entry = (self.time, forward) if solver is None else (self.time, forward, solver)
        return AssimilationProblem(
            self.system, [entry], process_error=self.noise, start=self.start
        )

    def counted(self, operator=None):
        """The observation, or another linear operator, counting how often
        it is applied and how often its adjoint is: the operator, and the
        two counts under ``"value"`` and ``"adjoint"``."""
        inner = self.operator if operator is None else operator
        tally = {"value": 0, "adjoint": 0}

        def value(x):
            tally["value"] += 1
            return inner(x)

        def adjoint(y):
            tally["adjoint"] += 1
            return inner.adjoint(y)

        return (
            LinearOperator.from_callables(
                inner.domain, inner.codomain, value, adjoint=adjoint
            ),
            tally,
        )

    def kalman(self, prior_mean=None, prior_covariance=None):
        """The forecast and the analysis of the one cycle, by hand: the two
        expectations and the two covariances, of components. From the
        setting's prior, or from another's moments."""
        flow, read = self.flow, self.read
        if prior_mean is None:
            prior_mean = self.prior_mean
        if prior_covariance is None:
            prior_covariance = self.prior_covariance
        forecast_mean = flow @ prior_mean
        forecast = flow @ prior_covariance @ flow.T + self.noise_covariance
        spread = read @ forecast @ read.T + self.error_covariance
        gain = forecast @ read.T @ np.linalg.inv(spread)
        innovation = self.datum - read @ forecast_mean - self.error_mean
        return (
            forecast_mean,
            forecast,
            forecast_mean + gain @ innovation,
            forecast - gain @ read @ forecast,
        )


def filter_reference(mean, covariance, cycles):
    """The Kalman recursion in components, with plain linear algebra.

    Each cycle is ``(E, Q, H, R, d)``: the propagator and the interval
    noise's covariance over the interval before an observation, the
    observation's matrix and error covariance, and its data.

    Returns the mean and covariance after the last analysis, and the log
    evidence as the sum of the one-step predictive log densities.
    """
    log_evidence = 0.0
    for flow, noise, observe, error, data in cycles:
        mean = flow @ mean
        covariance = flow @ covariance @ flow.T + noise
        innovation = observe @ covariance @ observe.T + error
        log_evidence += multivariate_normal(observe @ mean, innovation).logpdf(data)
        gain = covariance @ observe.T @ np.linalg.inv(innovation)
        mean = mean + gain @ (data - observe @ mean)
        covariance = covariance - gain @ observe @ covariance
    return mean, covariance, log_evidence


class Setting:
    """A stable linear system on a dense metric, forced, and observed twice."""

    start = 0.2
    times = (0.5, 1.3)

    def __init__(self):
        rng = np.random.default_rng(11)
        self.space = space = make_dense_metric_space(3)
        self.data_space = data_space = EuclideanSpace(2)
        self.generator = np.array(
            [[-0.6, 1.0, 0.0], [-1.0, -0.4, 0.3], [0.2, 0.0, -0.9]]
        )
        assert np.all(np.linalg.eigvals(self.generator).real < 0.0)
        # The forcing's covariance per unit time, and the stationary
        # covariance it gives, both of components.
        self.rate = 0.1 * spd_matrix(rng, 3, shift=1.0)
        self.stationary_covariance = solve_continuous_lyapunov(
            self.generator, -self.rate
        )
        self.system = LinearAutonomousSystem(space, propagator=self.propagator)
        self.stationary = gaussian(space, self.stationary_covariance)

        self.observe = [rng.standard_normal((2, 3)) for _ in self.times]
        self.error_covariances = [0.09 * np.identity(2), 0.05 * spd_matrix(rng, 2)]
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
        self.prior_mean = np.array([1.0, -0.5, 0.3])
        self.prior_covariance = 0.2 * spd_matrix(rng, 3, shift=1.0)
        self.prior = gaussian(space, self.prior_covariance, self.prior_mean)
        self.truth = self.problem.simulate(self.prior, rng=rng)

    def flow(self, duration):
        """The propagator's matrix on components."""
        return expm(self.generator * duration)

    def propagator(self, duration):
        return LinearOperator.from_matrix(
            self.space, self.space, self.flow(duration), form="components"
        )

    def noise_covariance(self, duration):
        """The interval noise's covariance of components: the stationary
        covariance less what the propagator leaves of it."""
        flow = self.flow(duration)
        return self.stationary_covariance - flow @ self.stationary_covariance @ flow.T

    def process_error(self, t, s):
        return gaussian(self.space, self.noise_covariance(t - s))

    @property
    def durations(self):
        return [t - s for t, s in self.problem.intervals]

    def weak_matrix(self):
        """The weak-constraint forward operator on components, by hand:
        ``d_1 = H_1 (E_1 x_0 + w_1)``, ``d_2 = H_2 (E_2 (E_1 x_0 + w_1) + w_2)``."""
        first, second = (self.flow(duration) for duration in self.durations)
        one, two = self.observe
        zero = np.zeros((2, 3))
        return np.block(
            [[one @ first, one, zero], [two @ second @ first, two @ second, two]]
        )

    def weak_prior_covariance(self):
        from scipy.linalg import block_diag

        return block_diag(
            self.prior_covariance,
            *(self.noise_covariance(duration) for duration in self.durations),
        )

    def cycles(self, data):
        return [
            (self.flow(duration), self.noise_covariance(duration), observe, error, d)
            for duration, observe, error, d in zip(
                self.durations, self.observe, self.error_covariances, data
            )
        ]


@pytest.fixture(scope="module")
def setting():
    return Setting()


def cubic_decay(space):
    """The flow of ``dx/dt = -x^3`` on each component: nonlinear, exact, and
    carrying its derivative."""

    def propagator(duration):
        def value(x):
            return x / np.sqrt(1.0 + 2.0 * x**2 * duration)

        def derivative(x):
            slopes = (1.0 + 2.0 * x**2 * duration) ** -1.5
            return LinearOperator.from_matrix(
                space, space, np.diag(slopes), form="components"
            )

        return Operator.from_callables(space, space, value, derivative=derivative)

    return AutonomousSystem(space, propagator=propagator)


class TestTheSystems:
    def test_an_autonomous_propagator_composes_exactly(self, setting, rng):
        report = check_propagator(
            setting.system, [0.0, 0.3, 0.7, 1.5], rng=rng, measure=setting.prior
        )
        assert report.worst < 1e-13

    def test_a_propagator_of_two_times_composes_exactly(self, setting, rng):
        """A rate that grows with time: the propagator depends on both
        times, not on their difference."""

        def clock(time):
            return time + 0.3 * time**2

        system = LinearDynamicalSystem(
            setting.space,
            propagator=lambda t, s: setting.propagator(clock(t) - clock(s)),
        )
        assert not system.is_autonomous
        assert check_propagator(system, [0.1, 0.4, 1.0], rng=rng).worst < 1e-13
        # Not a function of the elapsed time alone.
        x = setting.prior.sample(rng=rng)
        assert not np.allclose(
            system.propagator(1.0, 0.5)(x), system.propagator(0.5, 0.0)(x)
        )

    def test_a_nonlinear_propagator_composes_exactly(self, setting, rng):
        system = cubic_decay(setting.space)
        assert check_propagator(system, [0.0, 0.2, 0.9], rng=rng).worst < 1e-13
        check_derivative(system.propagator(0.4), setting.prior.sample(rng=rng), rng=rng)

    def test_a_propagator_that_does_not_compose_is_caught(self, setting, rng):
        """One explicit Euler step is right to first order over any
        interval, and two of them are not one."""
        space, generator = setting.space, setting.generator
        euler = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, np.identity(3) + duration * generator, form="components"
            ),
        )
        with pytest.raises(AssertionError, match="compose"):
            check_propagator(euler, [0.0, 0.3, 0.7], rng=rng)

    def test_a_propagator_that_does_not_start_at_the_identity_is_caught(
        self, setting, rng
    ):
        space = setting.space
        shifted = LinearAutonomousSystem(
            space, propagator=lambda duration: setting.propagator(duration + 0.1)
        )
        with pytest.raises(AssertionError, match="identity"):
            check_propagator(shifted, [0.0, 0.5], rng=rng)

    def test_the_check_needs_increasing_times(self, setting):
        with pytest.raises(ValueError, match="increasing"):
            check_propagator(setting.system, [0.5, 0.2])
        with pytest.raises(ValueError, match="increasing"):
            check_propagator(setting.system, [0.5])

    def test_an_autonomous_system_takes_one_time_or_two(self, setting, rng):
        system = setting.system
        assert system.is_autonomous
        x = setting.prior.sample(rng=rng)
        assert np.allclose(
            system.propagator(0.8, 0.3)(x), setting.flow(0.5) @ x, atol=1e-14
        )
        # One operator for one elapsed time, so that what it caches is kept.
        assert system.propagator(0.5) is system.propagator(0.5)
        assert system.propagator(1.0, 0.5) is system.propagator(0.5)
        with pytest.raises(TypeError, match="elapsed time"):
            system.propagator(1.0, 0.5, 0.2)
        with pytest.raises(TypeError, match="elapsed time"):
            system.propagator()

    def test_a_trajectory_steps_through_its_times(self, setting, rng):
        x = setting.prior.sample(rng=rng)
        times = [0.0, 0.4, 0.5, 1.7]
        states = setting.system.trajectory(x, times)
        assert states[0] is not x
        for time, state in zip(times, states):
            assert np.allclose(state, setting.flow(time) @ x, atol=1e-13)
        with pytest.raises(ValueError, match="at least one"):
            setting.system.trajectory(x, [])

    def test_a_linear_system_refuses_a_nonlinear_propagator(self, setting):
        space = setting.space
        system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(
                space, space, lambda x: x
            ),
        )
        with pytest.raises(TypeError, match="linear propagators"):
            system.propagator(0.1)
        # The nonlinear system takes the same operator.
        AutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(
                space, space, lambda x: x
            ),
        ).propagator(0.1)

    def test_a_propagator_off_the_state_space_is_refused(self, setting):
        other = EuclideanSpace(3)
        system = DynamicalSystem(
            setting.space, propagator=lambda t, s: LinearOperator.identity(other)
        )
        with pytest.raises(ValueError, match="state space"):
            system.propagator(1.0, 0.0)

    def test_a_system_with_no_propagator_says_so(self, setting):
        with pytest.raises(NotImplementedError, match="no propagator"):
            DynamicalSystem(setting.space).propagator(1.0, 0.0)
        with pytest.raises(NotImplementedError, match="no propagator"):
            AutonomousSystem(setting.space).propagator(1.0)
        with pytest.raises(NotImplementedError, match="no input space"):
            DrivenSystem(setting.space).input_space(1.0, 0.0)
        with pytest.raises(NotImplementedError, match="no evolution"):
            DrivenSystem(setting.space, input_space=setting.space).evolution(1.0, 0.0)


class TestTheDrivenSystems:
    def input_matrix(self):
        return np.array([[1.0, 0.0], [0.5, -1.0], [0.0, 2.0]])

    def additive(self, setting):
        inputs = EuclideanSpace(2)
        return AdditiveDrivenSystem(
            setting.system,
            input_operator=LinearOperator.from_matrix(
                inputs, setting.space, self.input_matrix(), form="components"
            ),
        )

    def test_an_additive_evolution_is_the_propagator_plus_the_input(self, setting, rng):
        driven = self.additive(setting)
        evolution = driven.evolution(0.9, 0.2)
        assert isinstance(evolution, RowLinearOperator)
        assert evolution.domain == DirectSum([setting.space, EuclideanSpace(2)])
        assert driven.input_space(0.9, 0.2) == EuclideanSpace(2)
        x, w = setting.prior.sample(rng=rng), rng.standard_normal(2)
        assert np.allclose(
            evolution((x, w)),
            setting.flow(0.7) @ x + self.input_matrix() @ w,
            atol=1e-13,
        )
        # The adjoint is taken in the state space's metric, which is dense.
        assert check_operator(evolution, rng=rng).worst < 1e-12

    def test_with_no_input_operator_the_input_is_added_to_the_state(self, setting, rng):
        driven = AdditiveDrivenSystem(setting.system)
        assert driven.system is setting.system
        assert driven.input_space(1.0, 0.0) == setting.space
        assert driven.input_operator(1.0, 0.0).is_identity
        x, w = setting.prior.sample(rng=rng), setting.prior.sample(rng=rng)
        assert np.allclose(
            driven.evolution(1.0, 0.0)((x, w)), setting.flow(1.0) @ x + w, atol=1e-13
        )

    def test_an_input_operator_may_depend_on_the_interval(self, setting, rng):
        inputs = EuclideanSpace(2)
        driven = AdditiveDrivenSystem(
            setting.system,
            input_operator=lambda t, s: LinearOperator.from_matrix(
                inputs, setting.space, (t - s) * self.input_matrix(), form="components"
            ),
        )
        w = rng.standard_normal(2)
        zero = setting.space.zero()
        assert np.allclose(
            driven.evolution(0.9, 0.4)((zero, w)), 0.5 * self.input_matrix() @ w
        )

    def test_a_nonlinear_propagator_gives_a_nonlinear_evolution(self, setting, rng):
        driven = AdditiveDrivenSystem(cubic_decay(setting.space))
        evolution = driven.evolution(0.6, 0.1)
        assert not isinstance(evolution, LinearOperator)
        point = (setting.prior.sample(rng=rng), setting.prior.sample(rng=rng))
        check_derivative(evolution, point, rng=rng)
        assert check_operator(evolution.derivative(point), rng=rng).worst < 1e-12

    def test_an_input_operator_is_checked(self, setting):
        with pytest.raises(ValueError, match="into the state space"):
            AdditiveDrivenSystem(
                setting.system,
                input_operator=LinearOperator.identity(EuclideanSpace(3)),
            ).input_operator(1.0, 0.0)
        with pytest.raises(TypeError, match="linear"):
            AdditiveDrivenSystem(
                setting.system,
                input_operator=lambda t, s: Operator.from_callables(
                    setting.space, setting.space, lambda x: x
                ),
            ).input_operator(1.0, 0.0)

    def test_an_evolution_off_the_direct_sum_is_refused(self, setting):
        driven = DrivenSystem(
            setting.space,
            input_space=EuclideanSpace(2),
            evolution=lambda t, s: setting.propagator(t - s),
        )
        with pytest.raises(ValueError, match="An evolution maps"):
            driven.evolution(1.0, 0.0)


class TestTheForecast:
    def test_a_gaussian_forecast_is_exact(self, setting):
        """``E S E^T + Q`` on the covariance of the components."""
        forecast = setting.problem.forecast(setting.prior, 0.9, 0.2)
        assert isinstance(forecast, gi.GaussianMeasure)
        flow = setting.flow(0.7)
        expected = flow @ setting.prior_covariance @ flow.T + setting.noise_covariance(
            0.7
        )
        assert np.allclose(forecast.expectation, flow @ setting.prior_mean, atol=1e-13)
        assert np.allclose(component_covariance(forecast), expected, atol=1e-12)

    def test_the_covariance_is_carried_by_the_adjoint_and_not_the_transpose(
        self, setting
    ):
        """What the dense metric is for. As an operator the covariance is
        ``C -> Phi C Phi* + Q`` with ``Phi*`` the adjoint in the space's
        metric; carried by the transpose of the propagator's matrix it is
        another operator, by tens of per cent here, and on a diagonal metric
        the two would have agreed."""
        forecast = setting.problem.forecast(setting.prior, 0.9, 0.2)
        flow, gram = setting.flow(0.7), gram_of(setting.space)
        prior = setting.prior.covariance.matrix(form="components")
        noise = setting.process_error(0.9, 0.2).covariance.matrix(form="components")
        adjoint = np.linalg.solve(gram, flow.T @ gram)
        right = flow @ prior @ adjoint + noise
        wrong = flow @ prior @ flow.T + noise
        library = forecast.covariance.matrix(form="components")
        assert np.allclose(library, right, atol=1e-12)
        assert np.linalg.norm(library - wrong) > 0.1 * np.linalg.norm(library)

    def test_the_additive_forecast_is_the_push_forward_of_the_product(
        self, setting, rng
    ):
        """The same law two ways: the sum of the two independent images, and
        the product measure pushed through an evolution given whole."""
        space = setting.space
        pairs = DirectSum([space, space])

        def evolution(t, s):
            flow = setting.flow(t - s)
            return LinearOperator.from_matrix(
                pairs, space, np.hstack([flow, np.identity(3)]), form="components"
            )

        general = AssimilationProblem(
            DrivenSystem(space, input_space=space, evolution=evolution),
            [],
            process_error=setting.process_error,
        )
        pushed = general.forecast(setting.prior, 0.9, 0.2)
        summed = setting.problem.forecast(setting.prior, 0.9, 0.2)
        assert isinstance(pushed, gi.GaussianMeasure)
        assert np.allclose(pushed.expectation, summed.expectation, atol=1e-13)
        assert np.allclose(
            component_covariance(pushed), component_covariance(summed), atol=1e-12
        )
        check_measure(pushed, rng=rng, samples=4000, rtol=0.1)
        check_measure(summed, rng=rng, samples=4000, rtol=0.1)

    def test_an_input_operator_shapes_the_noise(self, setting):
        inputs = EuclideanSpace(2)
        matrix = np.array([[1.0, 0.0], [0.5, -1.0], [0.0, 2.0]])
        driven = AdditiveDrivenSystem(
            setting.system,
            input_operator=LinearOperator.from_matrix(
                inputs, setting.space, matrix, form="components"
            ),
        )
        problem = AssimilationProblem(
            driven,
            [],
            process_error=gi.GaussianMeasure.from_standard_deviation(inputs, 0.5),
        )
        forecast = problem.forecast(setting.prior, 1.0, 0.4)
        flow = setting.flow(0.6)
        expected = flow @ setting.prior_covariance @ flow.T + 0.25 * matrix @ matrix.T
        assert np.allclose(component_covariance(forecast), expected, atol=1e-12)

    def test_a_deterministic_forecast_is_the_push_forward_alone(self, setting):
        problem = AssimilationProblem(setting.system, [])
        assert not problem.is_driven
        forecast = problem.forecast(setting.prior, 0.7, 0.0)
        flow = setting.flow(0.7)
        assert np.allclose(
            component_covariance(forecast),
            flow @ setting.prior_covariance @ flow.T,
            atol=1e-12,
        )

    def test_a_nonlinear_forecast_can_be_sampled(self, setting):
        """Drawn as it is defined: a state, an input, and the evolution."""
        system = cubic_decay(setting.space)
        problem = AssimilationProblem(system, [], process_error=setting.process_error)
        forecast = problem.forecast(setting.prior, 0.8, 0.3)
        assert not forecast.has_covariance and forecast.can_sample
        draw = forecast.sample(rng=np.random.default_rng(5))
        again = np.random.default_rng(5)
        state = setting.prior.sample(rng=again)
        noise = setting.process_error(0.8, 0.3).sample(rng=again)
        assert np.allclose(draw, system.propagator(0.5)(state) + noise, atol=1e-14)

        deterministic = AssimilationProblem(system, []).forecast(
            setting.prior, 0.8, 0.3
        )
        assert isinstance(deterministic, PushForwardMeasure)

    def test_a_forecast_over_no_time_is_the_measure(self, setting):
        assert setting.problem.forecast(setting.prior, 0.4, 0.4) is setting.prior

    def test_what_cannot_be_forecast_is_refused(self, setting):
        problem = setting.problem
        with pytest.raises(ValueError, match="runs forward"):
            problem.forecast(setting.prior, 0.1, 0.4)
        # A NaN is in no order with anything, and is asked for by name: of
        # a system with inputs and of one with none.
        unforced = AssimilationProblem(setting.system, [])
        for t, s in (
            (float("nan"), 0.4),
            (0.4, float("nan")),
            (float("inf"), 0.4),
            (0.4, float("-inf")),
        ):
            for posed in (problem, unforced):
                with pytest.raises(ValueError, match="finite times"):
                    posed.forecast(setting.prior, t, s)
        with pytest.raises(ValueError, match="state space"):
            problem.forecast(setting.errors[0], 0.4, 0.1)
        unknown = AssimilationProblem(AdditiveDrivenSystem(setting.system), [])
        assert unknown.is_driven and not unknown.has_process_error
        with pytest.raises(ValueError, match="no process uncertainty"):
            unknown.forecast(setting.prior, 0.4, 0.1)
        bounded = AssimilationProblem(
            setting.system, [], process_error=Ball(setting.space, radius=1.0)
        )
        assert isinstance(bounded.process_error(0.4, 0.1), Ball)
        with pytest.raises(TypeError, match="set"):
            bounded.forecast(setting.prior, 0.4, 0.1)
        elsewhere = AssimilationProblem(
            setting.system, [], process_error=setting.errors[0]
        )
        with pytest.raises(ValueError, match="input space"):
            elsewhere.forecast(setting.prior, 0.4, 0.1)


class TestAStationaryMeasure:
    def test_it_is_invariant_under_the_forecast(self, setting, rng):
        report = check_stationary_measure(
            setting.problem, setting.stationary, 0.9, 0.2, rng=rng
        )
        assert report.worst < 1e-12
        # The same number by hand: the Lyapunov equation's solution.
        forecast = setting.problem.forecast(setting.stationary, 0.9, 0.2)
        assert np.allclose(
            component_covariance(forecast), setting.stationary_covariance, atol=1e-13
        )

    def test_a_measure_that_is_not_stationary_is_caught(self, setting, rng):
        centered = gaussian(setting.space, setting.prior_covariance)
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(setting.problem, centered, 0.9, 0.2, rng=rng)
        shifted = setting.stationary.translate(np.array([0.3, 0.0, 0.0]))
        with pytest.raises(AssertionError, match="expectation is unchanged"):
            check_stationary_measure(setting.problem, shifted, 0.9, 0.2, rng=rng)

    def sampled_problem(self, setting):
        """The same evolution as an operator that does not say it is linear,
        so that its forecast can only be sampled."""
        space = setting.space
        pairs = DirectSum([space, space])

        def evolution(t, s):
            flow = setting.flow(t - s)
            return Operator.from_callables(
                pairs, space, lambda pair: flow @ pair[0] + pair[1]
            )

        return AssimilationProblem(
            DrivenSystem(space, input_space=space, evolution=evolution),
            [],
            process_error=setting.process_error,
        )

    def test_it_is_invariant_under_a_forecast_that_can_only_be_sampled(
        self, setting, rng
    ):
        problem = self.sampled_problem(setting)
        assert not problem.forecast(setting.stationary, 0.9, 0.2).has_covariance
        report = check_stationary_measure(
            problem, setting.stationary, 0.9, 0.2, rng=rng
        )
        assert set(report.defects) == {
            "the expectation is unchanged by the forecast",
            "the covariance is unchanged by the forecast",
        }
        # Against the stationary measure's own samples, when it declares no
        # moments: a forecast of it stands in for one that does not.
        undeclared = problem.forecast(setting.stationary, 0.6, 0.1)
        check_stationary_measure(problem, undeclared, 0.9, 0.2, rng=rng)

    def test_the_sampled_check_catches_a_wrong_measure(self, setting, rng):
        problem = self.sampled_problem(setting)
        inflated = gaussian(setting.space, 2.0 * setting.stationary_covariance)
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(problem, inflated, 0.9, 0.2, rng=rng)
        shifted = setting.stationary.translate(np.array([0.5, 0.0, 0.0]))
        with pytest.raises(AssertionError, match="expectation is unchanged"):
            check_stationary_measure(problem, shifted, 0.9, 0.2, rng=rng)

    def test_the_sampled_check_is_the_same_check_in_any_units(self, setting):
        """The state measured in a unit a thousand, or a billion, times
        larger: every covariance shrinks by the square, and a doubled
        covariance is as wrong as it was."""
        space = setting.space
        worst = {}
        for unit in (1.0, 1e-3, 1e-9):

            def process_error(t, s, unit=unit):
                return gaussian(space, unit**2 * setting.noise_covariance(t - s))

            def evolution(t, s):
                flow = setting.flow(t - s)
                return Operator.from_callables(
                    DirectSum([space, space]),
                    space,
                    lambda pair: flow @ pair[0] + pair[1],
                )

            problem = AssimilationProblem(
                DrivenSystem(space, input_space=space, evolution=evolution),
                [],
                process_error=process_error,
            )
            covariance = unit**2 * setting.stationary_covariance
            report = check_stationary_measure(
                problem,
                gaussian(space, covariance),
                0.9,
                0.2,
                rng=np.random.default_rng(3),
            )
            worst[unit] = report.defects
            with pytest.raises(AssertionError, match="covariance is unchanged"):
                check_stationary_measure(
                    problem,
                    gaussian(space, 2.0 * covariance),
                    0.9,
                    0.2,
                    rng=np.random.default_rng(3),
                )
            shift = unit * np.array([0.5, 0.0, 0.0])
            with pytest.raises(AssertionError, match="expectation is unchanged"):
                check_stationary_measure(
                    problem,
                    gaussian(space, covariance, shift),
                    0.9,
                    0.2,
                    rng=np.random.default_rng(3),
                )
        # The defects are ratios, so they are the same numbers.
        for unit in (1e-3, 1e-9):
            for axiom, defect in worst[1.0].items():
                assert worst[unit][axiom] == pytest.approx(defect, rel=1e-6)

    def test_the_sampled_check_holds_a_law_far_from_the_origin_to_its_covariance(
        self, setting
    ):
        """A stationary law whose expectation is a hundred million of its
        own deviations from the origin: the rounding allowed a covariance
        is that of the draws' spread about their mean, and not of their
        size, so a covariance declared at twice its value is still
        refused."""
        space = setting.space
        deviation = float(np.sqrt(np.trace(setting.stationary_covariance)))
        center = 1e8 * deviation * np.array([0.6, -0.5, 0.4])

        def process_error(t, s):
            # What keeps the expectation where it is: m = Phi m + m_q.
            flow = setting.flow(t - s)
            return gaussian(
                space, setting.noise_covariance(t - s), center - flow @ center
            )

        def evolution(t, s):
            flow = setting.flow(t - s)
            return Operator.from_callables(
                DirectSum([space, space]),
                space,
                lambda pair: flow @ pair[0] + pair[1],
            )

        problem = AssimilationProblem(
            DrivenSystem(space, input_space=space, evolution=evolution),
            [],
            process_error=process_error,
        )
        covariance = setting.stationary_covariance
        check_stationary_measure(
            problem,
            gaussian(space, covariance, center),
            0.9,
            0.2,
            rng=np.random.default_rng(3),
        )
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(
                problem,
                gaussian(space, 2.0 * covariance, center),
                0.9,
                0.2,
                rng=np.random.default_rng(3),
            )

    def test_a_point_mass_at_a_fixed_point_is_stationary(self, setting):
        """No variance in any direction: all that is left to allow for is
        the rounding of the inner products, which scales with the state.
        Over several seeds, since rounding does not show on every probe."""
        space = setting.space
        there, back = setting.flow(0.7), setting.flow(-0.7)
        for unit in (1.0, 1e-9):
            point = unit * np.array([0.3, -1.1, 0.7])
            # The identity, to rounding and not exactly.
            rest = AssimilationProblem(
                DynamicalSystem(
                    space,
                    propagator=lambda t, s: Operator.from_callables(
                        space, space, lambda x: back @ (there @ x)
                    ),
                ),
                [],
            )
            assert not np.array_equal(back @ (there @ point), point)
            mass = PushForwardMeasure(
                setting.stationary,
                Operator.from_callables(space, space, lambda x, point=point: point),
            )
            for seed in range(8):
                check_stationary_measure(
                    rest, mass, 0.9, 0.2, rng=np.random.default_rng(seed), samples=500
                )
            drift = AssimilationProblem(
                DynamicalSystem(
                    space,
                    propagator=lambda t, s: Operator.from_callables(
                        space, space, lambda x: 1.001 * x
                    ),
                ),
                [],
            )
            with pytest.raises(AssertionError, match="expectation is unchanged"):
                check_stationary_measure(
                    drift, mass, 0.9, 0.2, rng=np.random.default_rng(0), samples=500
                )

    def test_a_measure_on_another_space_is_refused(self, setting):
        with pytest.raises(ValueError, match="state space"):
            check_stationary_measure(setting.problem, setting.errors[0], 0.9, 0.2)


class TestSimulation:
    def test_a_draw_is_consistent_with_the_evolution(self, setting):
        problem, truth = setting.problem, setting.truth
        assert len(truth.inputs) == len(truth.states) == len(truth.data) == 2
        state = truth.initial_state
        for duration, w, later in zip(setting.durations, truth.inputs, truth.states):
            state = setting.flow(duration) @ state + w
            assert np.allclose(later, state, atol=1e-13)
        # The same states from the batch unknown, by the trajectory operator.
        trajectory = problem.trajectory_operator(constraint="weak")
        for ours, theirs in zip(trajectory(truth.model), truth.states):
            assert np.allclose(ours, theirs, atol=1e-13)

    def test_a_draw_is_a_function_of_the_seed(self, setting):
        first = setting.problem.simulate(setting.prior, rng=np.random.default_rng(3))
        again = setting.problem.simulate(setting.prior, rng=np.random.default_rng(3))
        other = setting.problem.simulate(setting.prior, rng=np.random.default_rng(4))
        assert np.array_equal(np.concatenate(first.data), np.concatenate(again.data))
        assert not np.allclose(np.concatenate(first.data), np.concatenate(other.data))

    def test_its_moments_are_those_of_the_joint_law(self, setting, rng):
        """Unknowns and data drawn by ``simulate``, against the joint law of
        the batch problem, whose moments are in closed form."""
        problem = setting.problem
        batch = problem.batch_problem(constraint="weak")
        joint = batch.joint_measure(
            problem.batch_prior(setting.prior, constraint="weak")
        )
        space = joint.domain

        def fluctuation(generator):
            draw = problem.simulate(setting.prior, rng=generator)
            return space.subtract((draw.model, draw.data), joint.expectation)

        simulated = gi.GaussianMeasure(
            space,
            expectation=joint.expectation,
            covariance=joint.covariance,
            sample=fluctuation,
        )
        check_measure(simulated, rng=rng, samples=4000, rtol=0.1, directions=space.dim)

    def test_the_moment_check_would_catch_a_wrong_noise(self, setting, rng):
        """The control: the same draws against the joint law of a problem
        whose process noise is twice as large."""
        problem = setting.problem
        louder = AssimilationProblem(
            setting.system,
            setting.observations,
            process_error=lambda t, s: gaussian(
                setting.space, 2.0 * setting.noise_covariance(t - s)
            ),
            start=setting.start,
        )
        joint = louder.batch_problem(constraint="weak").joint_measure(
            louder.batch_prior(setting.prior, constraint="weak")
        )
        space = joint.domain

        def fluctuation(generator):
            draw = problem.simulate(setting.prior, rng=generator)
            return space.subtract((draw.model, draw.data), joint.expectation)

        simulated = gi.GaussianMeasure(
            space,
            expectation=joint.expectation,
            covariance=joint.covariance,
            sample=fluctuation,
        )
        with pytest.raises(AssertionError, match="sample covariance"):
            check_measure(
                simulated, rng=rng, samples=3000, rtol=0.1, directions=space.dim
            )

    def test_a_deterministic_system_has_no_inputs_to_draw(self, setting, rng):
        problem = AssimilationProblem(
            setting.system, setting.observations, start=setting.start
        )
        draw = problem.simulate(setting.prior, rng=rng)
        assert draw.inputs == () and draw.model is draw.initial_state
        for time, state in zip(setting.times, draw.states):
            assert np.allclose(
                state, setting.flow(time - setting.start) @ draw.initial_state
            )

    def test_what_cannot_be_simulated_is_refused(self, setting, rng):
        with pytest.raises(ValueError, match="state space"):
            setting.problem.simulate(setting.errors[0], rng=rng)
        unknown = AssimilationProblem(
            AdditiveDrivenSystem(setting.system), setting.observations
        )
        with pytest.raises(ValueError, match="no process uncertainty"):
            unknown.simulate(setting.prior, rng=rng)


class TestTheBatchProblem:
    def test_the_weak_forward_operator_is_the_matrix_built_by_hand(self, setting, rng):
        problem = setting.problem
        batch = problem.batch_problem(constraint="weak")
        assert isinstance(batch, LinearForwardProblem) and problem.is_linear
        assert batch.model_space == DirectSum([setting.space] * 3)
        assert batch.model_space.labels == ("initial_state", "input_1", "input_2")
        assert batch.data_space == DirectSum([setting.data_space] * 2)
        assert np.allclose(
            batch.forward_operator.matrix(form="components", by="columns"),
            setting.weak_matrix(),
            atol=1e-13,
        )
        # The adjoint is the backward sweep, in a dense metric; by rows the
        # matrix is assembled from it alone.
        prior = problem.batch_prior(setting.prior, constraint="weak")
        assert check_operator(batch.forward_operator, rng=rng, measure=prior).worst < (
            1e-12
        )
        assert np.allclose(
            batch.forward_operator.matrix(form="components", by="rows"),
            setting.weak_matrix(),
            atol=1e-13,
        )

    def test_the_weak_prior_is_the_product(self, setting):
        prior = setting.problem.batch_prior(setting.prior, constraint="weak")
        assert isinstance(prior, gi.GaussianMeasure)
        assert prior.domain.labels == ("initial_state", "input_1", "input_2")
        assert np.allclose(
            component_covariance(prior), setting.weak_prior_covariance(), atol=1e-13
        )
        mean = np.concatenate(prior.expectation)
        assert np.allclose(mean, np.concatenate([setting.prior_mean, np.zeros(6)]))

    def test_the_error_is_the_product_of_the_observations_errors(self, setting):
        from scipy.linalg import block_diag

        batch = setting.problem.batch_problem(constraint="weak")
        assert np.allclose(
            batch.error_measure.covariance.matrix(form="components"),
            block_diag(*setting.error_covariances),
            atol=1e-13,
        )

    def weak_posterior(self, setting):
        problem = setting.problem
        inversion = gi.LinearGaussianInversion(
            problem.batch_problem(constraint="weak"),
            problem.batch_prior(setting.prior, constraint="weak"),
            solver=gi.CholeskySolver(),
        )
        return inversion, inversion(setting.truth.data)

    def test_the_weak_posterior_is_the_conjugate_update_by_hand(self, setting):
        from scipy.linalg import block_diag

        _, posterior = self.weak_posterior(setting)
        matrix = setting.weak_matrix()
        covariance = setting.weak_prior_covariance()
        mean = np.concatenate([setting.prior_mean, np.zeros(6)])
        data = np.concatenate(setting.truth.data)
        innovation = matrix @ covariance @ matrix.T + block_diag(
            *setting.error_covariances
        )
        gain = covariance @ matrix.T @ np.linalg.inv(innovation)
        assert np.allclose(
            np.concatenate(posterior.expectation),
            mean + gain @ (data - matrix @ mean),
            atol=1e-10,
        )
        assert np.allclose(
            component_covariance(posterior),
            covariance - gain @ matrix @ covariance,
            atol=1e-10,
        )

    def test_the_weak_posterior_is_the_sequential_answer(self, setting):
        """Pushed to the last state it is the Kalman filter's last analysis,
        and its evidence is the product of the one-step predictions."""
        problem = setting.problem
        inversion, posterior = self.weak_posterior(setting)
        mean, covariance, log_evidence = filter_reference(
            setting.prior_mean,
            setting.prior_covariance,
            setting.cycles(setting.truth.data),
        )
        trajectory = problem.trajectory_operator(constraint="weak")
        last = posterior.push_forward(trajectory.codomain.projection(1) @ trajectory)
        assert np.allclose(last.expectation, mean, atol=1e-10)
        assert np.allclose(component_covariance(last), covariance, atol=1e-10)
        assert inversion.log_evidence(setting.truth.data).value == pytest.approx(
            log_evidence, abs=1e-9
        )

    def test_the_strong_problem_takes_the_initial_state_alone(self, setting, rng):
        problem = setting.problem
        batch = problem.batch_problem(constraint="strong")
        assert batch.model_space == setting.space
        first, second = (setting.flow(duration) for duration in setting.durations)
        expected = np.vstack(
            [setting.observe[0] @ first, setting.observe[1] @ second @ first]
        )
        assert np.allclose(
            batch.forward_operator.matrix(form="components"), expected, atol=1e-13
        )
        assert problem.batch_prior(setting.prior, constraint="strong") is setting.prior
        assert check_operator(batch.forward_operator, rng=rng).worst < 1e-12
        # A deterministic system gives the same problem.
        exact = AssimilationProblem(
            setting.system, setting.observations, start=setting.start
        ).batch_problem(constraint="strong")
        assert np.allclose(
            exact.forward_operator.matrix(form="components"), expected, atol=1e-13
        )

    def test_the_strong_posterior_is_a_filter_with_no_process_noise(self, setting):
        problem = AssimilationProblem(
            setting.system, setting.observations, start=setting.start
        )
        data = setting.truth.data
        inversion = gi.LinearGaussianInversion(
            problem.batch_problem(constraint="strong"),
            setting.prior,
            solver=gi.CholeskySolver(),
        )
        posterior = inversion(data)
        cycles = [
            (flow, np.zeros((3, 3)), observe, error, d)
            for flow, _, observe, error, d in setting.cycles(data)
        ]
        mean, covariance, log_evidence = filter_reference(
            setting.prior_mean, setting.prior_covariance, cycles
        )
        trajectory = problem.trajectory_operator(constraint="strong")
        last = posterior.push_forward(trajectory.codomain.projection(1) @ trajectory)
        assert np.allclose(last.expectation, mean, atol=1e-10)
        assert np.allclose(component_covariance(last), covariance, atol=1e-10)
        assert inversion.log_evidence(data).value == pytest.approx(
            log_evidence, abs=1e-9
        )
        # Ignoring the process noise is not the same answer.
        _, weak = self.weak_posterior(setting)
        assert not np.allclose(weak.expectation[0], posterior.expectation, atol=1e-3)

    def test_an_observation_at_the_start_is_of_the_initial_state(self, setting, rng):
        observations = [(0.0, setting.observations[0][1]), setting.observations[1]]
        problem = AssimilationProblem(
            setting.system, observations, process_error=setting.process_error
        )
        assert problem.intervals == ((1.3, 0.0),)
        batch = problem.batch_problem(constraint="weak")
        assert batch.model_space.labels == ("initial_state", "input_1")
        flow = setting.flow(1.3)
        one, two = setting.observe
        expected = np.block([[one, np.zeros((2, 3))], [two @ flow, two]])
        assert np.allclose(
            batch.forward_operator.matrix(form="components"), expected, atol=1e-13
        )
        assert check_operator(batch.forward_operator, rng=rng).worst < 1e-12
        # The first state handed back is a copy, not the unknown itself.
        model = (setting.prior.sample(rng=rng), setting.prior.sample(rng=rng))
        states = problem.trajectory_operator(constraint="weak")(model)
        assert states[0] is not model[0] and np.array_equal(states[0], model[0])
        draw = problem.simulate(setting.prior, rng=rng)
        assert len(draw.inputs) == 1 and np.array_equal(
            draw.states[0], draw.initial_state
        )

    def test_a_single_observation_at_the_start_leaves_no_input_to_estimate(
        self, setting, rng
    ):
        """The weak unknown is then the initial state alone, still as a
        vector of a direct sum, and a draw's unknown is one."""
        problem = AssimilationProblem(
            setting.system,
            [(0.2, setting.observations[0][1])],
            process_error=setting.process_error,
            start=0.2,
        )
        assert problem.intervals == ()
        batch = problem.batch_problem(constraint="weak")
        assert batch.model_space == DirectSum([setting.space])
        draw = problem.simulate(setting.prior, rng=rng)
        assert isinstance(draw.model, tuple) and len(draw.model) == 1
        assert np.allclose(
            batch.forward_operator(draw.model)[0],
            setting.observe[0] @ draw.initial_state,
            atol=1e-14,
        )
        prior = problem.batch_prior(setting.prior, constraint="weak")
        posterior = gi.LinearGaussianInversion(
            batch, prior, solver=gi.CholeskySolver()
        )(draw.data)
        mean, covariance, _ = filter_reference(
            setting.prior_mean,
            setting.prior_covariance,
            [
                (
                    np.identity(3),
                    np.zeros((3, 3)),
                    setting.observe[0],
                    setting.error_covariances[0],
                    draw.data[0],
                )
            ],
        )
        assert np.allclose(posterior.expectation[0], mean, atol=1e-10)
        assert np.allclose(component_covariance(posterior), covariance, atol=1e-10)

    @pytest.mark.parametrize("constraint", ["strong", "weak"])
    def test_the_trajectory_may_start_with_the_initial_state(
        self, setting, rng, constraint
    ):
        problem = setting.problem
        short = problem.trajectory_operator(constraint=constraint)
        whole = problem.trajectory_operator(constraint=constraint, include_start=True)
        assert whole.codomain == DirectSum([setting.space] * 3)
        model = problem.batch_prior(setting.prior, constraint=constraint).sample(
            rng=rng
        )
        initial = model[0] if constraint == "weak" else model
        states = whole(model)
        assert states[0] is not initial and np.array_equal(states[0], initial)
        for ours, theirs in zip(states[1:], short(model)):
            assert np.array_equal(ours, theirs)
        # Its matrix is the identity on the initial state, above the rest.
        matrix = whole.matrix(form="components", by="columns")
        assert np.allclose(matrix[:3, :3], np.identity(3)) and not matrix[:3, 3:].any()
        assert np.allclose(
            matrix[3:], short.matrix(form="components", by="columns"), atol=1e-14
        )
        assert check_operator(whole, rng=rng).worst < 1e-12

    def test_no_two_states_of_a_trajectory_are_one_vector(self, setting, rng):
        """With an observation at the start, the initial state appears twice;
        each is its own copy, or an in-place update would count it double."""
        observations = [(0.0, setting.observations[0][1]), setting.observations[1]]
        problem = AssimilationProblem(
            setting.system, observations, process_error=setting.process_error
        )
        whole = problem.trajectory_operator(constraint="weak", include_start=True)
        model = (setting.prior.sample(rng=rng), setting.prior.sample(rng=rng))
        states = whole(model)
        assert states[0] is not states[1] and np.array_equal(states[0], states[1])
        assert check_operator(whole, rng=rng).worst < 1e-12

    def test_an_evolution_that_hands_back_its_argument_is_copied(self, setting, rng):
        """The identity as a propagator returns the vector it was given, and
        an evolution may return its input. Every state handed out is still
        a vector of its own: of a trajectory, of the trajectory operator
        under either constraint, and of a simulation."""
        space = setting.space

        def distinct(vectors):
            return all(
                first is not second and not np.shares_memory(first, second)
                for index, first in enumerate(vectors)
                for second in vectors[index + 1 :]
            )

        still = LinearDynamicalSystem(
            space, propagator=lambda t, s: LinearOperator.identity(space)
        )
        x = setting.prior.sample(rng=rng)
        states = still.trajectory(x, [0.0, 1.0, 2.0])
        assert distinct([x, *states])
        assert all(np.array_equal(state, x) for state in states)

        observations = [
            (time, problem)
            for time, (_, problem) in zip((0.5, 1.3), setting.observations)
        ]
        problem = AssimilationProblem(still, observations)
        for include_start in (False, True):
            whole = problem.trajectory_operator(
                constraint="strong", include_start=include_start
            )
            states = whole(x)
            assert distinct([x, *states])
            assert all(np.array_equal(state, x) for state in states)
            assert distinct([x, *whole.at(x).value])
        drawn = problem.simulate(setting.prior, rng=rng)
        assert distinct([drawn.initial_state, *drawn.states])

        # Driven, with an evolution that returns its input, or its state.
        pairs = DirectSum([space, space])
        for kept in (0, 1):
            driven = DrivenSystem(
                space,
                input_space=space,
                evolution=lambda t, s, kept=kept: Operator.from_callables(
                    pairs, space, lambda pair: pair[kept]
                ),
            )
            problem = AssimilationProblem(
                driven, observations, process_error=setting.process_error
            )
            whole = problem.trajectory_operator(constraint="weak", include_start=True)
            model = tuple(setting.prior.sample(rng=rng) for _ in range(3))
            states = whole(model)
            assert distinct([*model, *states])
            drawn = problem.simulate(setting.prior, rng=rng)
            assert distinct([drawn.initial_state, *drawn.inputs, *drawn.states])

    def test_a_driven_system_with_no_input_is_its_zero_input_evolution(
        self, setting, rng
    ):
        """The strong constraint on a system given by its evolution alone."""
        space = setting.space
        pairs = DirectSum([space, space])

        def evolution(t, s):
            return LinearOperator.from_matrix(
                pairs,
                space,
                np.hstack([setting.flow(t - s), np.identity(3)]),
                form="components",
            )

        problem = AssimilationProblem(
            DrivenSystem(space, input_space=space, evolution=evolution),
            setting.observations,
            process_error=setting.process_error,
            start=setting.start,
        )
        x = setting.prior.sample(rng=rng)
        assert np.allclose(
            problem.propagator(0.9, 0.2)(x), setting.flow(0.7) @ x, atol=1e-13
        )
        assert np.allclose(
            problem.batch_problem(constraint="strong").forward_operator.matrix(
                form="components"
            ),
            setting.problem.batch_problem(constraint="strong").forward_operator.matrix(
                form="components"
            ),
            atol=1e-13,
        )
        assert np.allclose(
            problem.batch_problem(constraint="weak").forward_operator.matrix(
                form="components"
            ),
            setting.weak_matrix(),
            atol=1e-13,
        )

    def nonlinear_problem(self, setting):
        def observe(x):
            return np.array([x[0] * x[1], np.sin(x[2])])

        def observe_derivative(x):
            matrix = np.array([[x[1], x[0], 0.0], [0.0, 0.0, np.cos(x[2])]])
            return LinearOperator.from_matrix(
                setting.space, setting.data_space, matrix, form="components"
            )

        nonlinear = ForwardProblem(
            Operator.from_callables(
                setting.space,
                setting.data_space,
                observe,
                derivative=observe_derivative,
            ),
            error=setting.errors[0],
        )
        return AssimilationProblem(
            cubic_decay(setting.space),
            [(0.5, nonlinear), setting.observations[1]],
            process_error=setting.process_error,
            start=setting.start,
        )

    @pytest.mark.parametrize("constraint", ["strong", "weak"])
    def test_a_nonlinear_problem_carries_its_tangent_and_adjoint(
        self, setting, rng, constraint
    ):
        """The derivative against finite differences, and its adjoint, the
        backward sweep through the adjoints of the linearized evolutions,
        against the derivative in a dense metric."""
        problem = self.nonlinear_problem(setting)
        assert not problem.is_linear
        batch = problem.batch_problem(constraint=constraint)
        assert not isinstance(batch, LinearForwardProblem)
        forward = batch.forward_operator
        assert forward.has_derivative
        prior = problem.batch_prior(setting.prior, constraint=constraint)
        point = prior.sample(rng=rng)
        check_derivative(forward, point, rng=rng, rtol=1e-6)
        assert check_operator(forward.derivative(point), rng=rng).worst < 1e-12
        # The value at a point is what the trajectory, observed, gives.
        linearization = forward.at(point)
        assert all(
            np.allclose(a, b, atol=1e-14)
            for a, b in zip(linearization.value, forward(point))
        )
        whole = problem.trajectory_operator(constraint=constraint, include_start=True)
        check_derivative(whole, point, rng=rng, rtol=1e-6)
        assert check_operator(whole.derivative(point), rng=rng).worst < 1e-12

    def test_a_nonlinear_draw_passes_through_the_batch_forward_operator(
        self, setting, rng
    ):
        problem = self.nonlinear_problem(setting)
        draw = problem.simulate(setting.prior, rng=rng)
        trajectory = problem.trajectory_operator(constraint="weak")
        assert not isinstance(trajectory, LinearOperator)
        for ours, theirs in zip(trajectory(draw.model), draw.states):
            assert np.allclose(ours, theirs, atol=1e-13)

    def test_the_trajectory_operators_survive_pickling(self, setting, rng):
        """What a worker process receives: the linear operator comes back
        linear and the nonlinear one nonlinear, each acting as it did."""
        cloudpickle = joblib_cloudpickle()
        for problem in (setting.problem, self.nonlinear_problem(setting)):
            operator = problem.trajectory_operator(
                constraint="weak", include_start=True
            )
            restored = cloudpickle.loads(cloudpickle.dumps(operator))
            assert type(restored) is type(operator)
            model = problem.batch_prior(setting.prior, constraint="weak").sample(
                rng=rng
            )
            for ours, theirs in zip(restored(model), operator(model)):
                assert np.array_equal(ours, theirs)

    def test_a_problem_with_no_derivative_says_so(self, setting):
        space = setting.space
        bare = AutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(
                space, space, lambda x: x * np.exp(-duration)
            ),
        )
        problem = AssimilationProblem(bare, setting.observations)
        assert not problem.batch_problem(
            constraint="strong"
        ).forward_operator.has_derivative

    def test_what_cannot_be_posed_is_refused(self, setting):
        problem = setting.problem
        with pytest.raises(ValueError, match="'strong' or 'weak'"):
            problem.batch_problem(constraint="soft")
        deterministic = AssimilationProblem(setting.system, setting.observations)
        with pytest.raises(ValueError, match="has none"):
            deterministic.batch_problem(constraint="weak")
        with pytest.raises(ValueError, match="has none"):
            deterministic.batch_prior(setting.prior, constraint="weak")
        with pytest.raises(ValueError, match="deterministic"):
            deterministic.evolution(1.0, 0.0)
        with pytest.raises(ValueError, match="deterministic"):
            deterministic.input_space(1.0, 0.0)
        with pytest.raises(ValueError, match="no process uncertainty"):
            deterministic.process_error(1.0, 0.0)
        empty = AssimilationProblem(
            setting.system, [], process_error=setting.process_error
        )
        with pytest.raises(ValueError, match="has none"):
            empty.batch_problem(constraint="weak")
        with pytest.raises(ValueError, match="state space"):
            problem.batch_prior(setting.errors[0], constraint="weak")

        unknown = AssimilationProblem(
            AdditiveDrivenSystem(setting.system), setting.observations
        )
        # With no process uncertainty the weak problem still stands, its
        # inputs plain unknowns; only their prior is missing.
        assert unknown.batch_problem(constraint="weak").model_space.dim == 9
        with pytest.raises(ValueError, match="no process uncertainty"):
            unknown.batch_prior(setting.prior, constraint="weak")
        bounded = AssimilationProblem(
            setting.system,
            setting.observations,
            process_error=Ball(setting.space, radius=1.0),
        )
        with pytest.raises(TypeError, match="set"):
            bounded.batch_prior(setting.prior, constraint="weak")

    def test_mixed_and_set_valued_errors_are_refused(self, setting):
        exact = LinearForwardProblem(setting.operators[0])
        mixed = AssimilationProblem(
            setting.system, [(0.5, exact), setting.observations[1]]
        )
        with pytest.raises(ValueError, match="noisy data as exact"):
            mixed.batch_problem(constraint="strong")
        bounded = LinearForwardProblem(
            setting.operators[0], error=Ball(setting.data_space, radius=1.0)
        )
        sets = AssimilationProblem(
            setting.system, [(0.5, bounded), setting.observations[1]]
        )
        with pytest.raises(TypeError, match="set-valued"):
            sets.batch_problem(constraint="strong")
        # With no errors at all the problem is posed, exact.
        clean = AssimilationProblem(
            setting.system,
            [
                (time, LinearForwardProblem(op))
                for time, op in zip((0.5, 1.3), setting.operators)
            ],
        )
        assert not clean.batch_problem(constraint="strong").has_error


class TestTheProblem:
    def test_it_reports_what_it_was_given(self, setting):
        problem = setting.problem
        assert problem.system is setting.system
        assert problem.state_space == setting.space
        assert problem.start == 0.2 and problem.times == (0.5, 1.3)
        assert problem.intervals == ((0.5, 0.2), (1.3, 0.5))
        assert [time for time, _ in problem.observations] == [0.5, 1.3]
        assert problem.forward_problems[1] is setting.observations[1][1]
        assert problem.is_driven and problem.has_process_error
        assert problem.input_space(0.5, 0.2) == setting.space
        assert "driven" in repr(problem) and "2 observation times" in repr(problem)

    def test_one_measure_serves_every_interval(self, setting):
        noise = gaussian(setting.space, setting.rate)
        problem = AssimilationProblem(
            setting.system, setting.observations, process_error=noise
        )
        assert problem.process_error(0.5, 0.0) is noise
        assert problem.process_error(1.3, 0.5) is noise

    def test_the_times_are_checked(self, setting):
        first, second = (problem for _, problem in setting.observations)
        with pytest.raises(ValueError, match="strictly increasing"):
            AssimilationProblem(setting.system, [(0.5, first), (0.5, second)])
        with pytest.raises(ValueError, match="strictly increasing"):
            AssimilationProblem(setting.system, [(0.5, first), (0.3, second)])
        with pytest.raises(ValueError, match="start time"):
            AssimilationProblem(setting.system, [(0.5, first)], start=1.0)

    @pytest.mark.parametrize("time", [float("nan"), float("inf"), -float("inf")])
    def test_a_time_that_is_not_a_finite_number_is_refused(self, setting, time):
        """A NaN is in order with nothing, and so out of order with nothing:
        left to the comparisons it builds a problem with no intervals."""
        first, second = (problem for _, problem in setting.observations)
        with pytest.raises(ValueError, match="Observation 0 is at time .* finite"):
            AssimilationProblem(setting.system, [(time, first), (0.9, second)])
        with pytest.raises(ValueError, match="Observation 1 is at time .* finite"):
            AssimilationProblem(setting.system, [(0.5, first), (time, second)])
        with pytest.raises(ValueError, match="start time is .* finite"):
            AssimilationProblem(setting.system, [(0.5, first)], start=time)
        with pytest.raises(ValueError, match="start time is .* finite"):
            AssimilationProblem(setting.system, [], start=time)

    def test_an_observation_of_another_space_is_refused(self, setting):
        other = EuclideanSpace(3)
        elsewhere = LinearForwardProblem(LinearOperator.identity(other))
        with pytest.raises(ValueError, match="state space"):
            AssimilationProblem(setting.system, [(0.5, elsewhere)])

    def test_something_that_is_not_a_system_is_refused(self, setting):
        with pytest.raises(TypeError, match="DynamicalSystem"):
            AssimilationProblem(setting.propagator(0.1), [])


class TestObservationsAndTheirSolvers:
    """Observations are given as a list or added one at a time, and each may
    carry the solver of its own analysis."""

    def three(self, setting):
        """Three observations of the setting's state, the middle one with a
        solver and the last with a factory of one."""
        first, second = (problem for _, problem in setting.observations)
        third = LinearForwardProblem(setting.operators[0], error=setting.errors[1])
        cholesky = gi.CholeskySolver()

        def factory(normal):
            return gi.CGSolver(rtol=1e-12)

        return [(0.5, first), (0.9, second, cholesky), (1.3, third, factory)]

    def build(self, setting, entries):
        return AssimilationProblem(
            setting.system,
            entries,
            process_error=setting.process_error,
            start=setting.start,
        )

    def test_pairs_and_triples_are_mixed_in_one_list(self, setting):
        entries = self.three(setting)
        problem = self.build(setting, entries)
        assert problem.times == (0.5, 0.9, 1.3)
        assert problem.solvers == (None, entries[1][2], entries[2][2])
        assert problem.solvers[1] is entries[1][2]
        # The observations are the pairs they were before solvers.
        assert [len(entry) for entry in problem.observations] == [2, 2, 2]
        for (time, forward), entry in zip(problem.observations, entries):
            assert time == entry[0] and forward is entry[1]
        plain = self.build(setting, [entry[:2] for entry in entries])
        assert plain.solvers == (None, None, None)

    def test_every_kind_of_solver_an_inversion_takes_is_taken(self, setting):
        forward = setting.observations[0][1]
        kinds = [
            None,
            gi.CGSolver(),
            gi.CholeskySolver(),
            gi.ModelSpace(gi.CholeskySolver()),
            gi.ModelSpace(None),
            lambda normal: gi.CGSolver(),
        ]
        for kind in kinds:
            problem = self.build(setting, [(0.5, forward, kind)])
            assert problem.solvers == (kind,)
            added = self.build(setting, []).with_observation(0.5, forward, solver=kind)
            assert added.solvers == (kind,)

    @pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
    def test_adding_one_at_a_time_is_the_list_in_any_order(self, setting, order):
        entries = self.three(setting)
        listed = self.build(setting, entries)
        built = self.build(setting, [])
        for index in order:
            time, forward, *solver = entries[index]
            built = built.with_observation(time, forward, solver=(solver or [None])[0])
        assert built.times == listed.times
        assert built.intervals == listed.intervals
        assert built.start == listed.start and built.system is listed.system
        assert all(
            mine is theirs
            for mine, theirs in zip(built.forward_problems, listed.forward_problems)
        )
        assert all(
            mine is theirs for mine, theirs in zip(built.solvers, listed.solvers)
        )
        # The same problem: the same draw of a record from the same seed.
        mine = built.simulate(setting.prior, rng=np.random.default_rng(3))
        theirs = listed.simulate(setting.prior, rng=np.random.default_rng(3))
        for first, second in zip(mine.data, theirs.data):
            assert np.array_equal(first, second)
        assert np.allclose(
            component_covariance(built.process_error(0.9, 0.5)),
            setting.noise_covariance(0.4),
        )

    def test_the_original_is_not_changed(self, setting):
        entries = self.three(setting)
        base = self.build(setting, entries[:2])
        times, solvers = base.times, base.solvers
        forwards, intervals = base.forward_problems, base.intervals
        more = base.with_observation(1.3, entries[2][1], solver=entries[2][2])
        assert more is not base and isinstance(more, AssimilationProblem)
        assert more.times == (0.5, 0.9, 1.3) and len(more.solvers) == 3
        assert base.times == times == (0.5, 0.9) and base.solvers == solvers
        assert base.forward_problems == forwards and base.intervals == intervals
        # Nor by an addition before its observations, or between them.
        early = base.with_observation(0.3, entries[2][1])
        assert early.times == (0.3, 0.5, 0.9) and base.times == (0.5, 0.9)
        assert early.solvers == (None, None, entries[1][2])
        # An observation at the start time itself is of the initial state.
        initial = base.with_observation(setting.start, entries[2][1])
        assert initial.times[0] == setting.start
        assert initial.intervals == base.intervals

    def test_what_an_addition_refuses_the_list_refuses(self, setting):
        entries = self.three(setting)
        base = self.build(setting, entries[:2])
        forward = entries[2][1]
        with pytest.raises(ValueError, match="already has an observation at time 0.9"):
            base.with_observation(0.9, forward)
        with pytest.raises(ValueError, match="strictly increasing"):
            self.build(setting, [*entries[:2], (0.9, forward)])
        with pytest.raises(ValueError, match="precedes the start time"):
            base.with_observation(0.1, forward)
        with pytest.raises(ValueError, match="start time"):
            self.build(setting, [(0.1, forward), *entries[:2]])
        for time in (float("nan"), float("inf"), -float("inf")):
            with pytest.raises(ValueError, match="finite"):
                base.with_observation(time, forward)
        elsewhere = LinearForwardProblem(LinearOperator.identity(EuclideanSpace(3)))
        with pytest.raises(ValueError, match="state space"):
            base.with_observation(1.3, elsewhere)
        with pytest.raises(TypeError, match="ForwardProblem"):
            base.with_observation(1.3, setting.operators[0])
        with pytest.raises(TypeError, match="ForwardProblem"):
            self.build(setting, [(0.5, setting.operators[0])])
        # A class is callable, and is not a solver: an instance of one is.
        for solver in ("cholesky", 1.0e-8, gi.CholeskySolver, gi.GaussianMeasure):
            with pytest.raises(TypeError, match="solver of observation 2"):
                base.with_observation(1.3, forward, solver=solver)
            with pytest.raises(TypeError, match="solver of observation 0"):
                self.build(setting, [(0.5, forward, solver)])
        with pytest.raises(TypeError, match=r"write CholeskySolver\(\)"):
            base.with_observation(1.3, forward, solver=gi.CholeskySolver)
        # Every refusal left the problem as it was.
        assert base.times == (0.5, 0.9)

    def test_a_triple_with_no_solver_is_the_pair(self, setting):
        """None in the third place is an observation given no solver, so
        the triples of a problem rebuild it as it is, solvers and all, where
        its pairs alone rebuild it without them."""
        entries = self.three(setting)
        problem = self.build(setting, entries)
        triples = list(zip(problem.times, problem.forward_problems, problem.solvers))
        assert triples[0][2] is None
        rebuilt = self.build(setting, triples)
        assert rebuilt.times == problem.times
        assert all(
            mine is theirs for mine, theirs in zip(rebuilt.solvers, problem.solvers)
        )
        assert self.build(setting, problem.observations).solvers == (None,) * 3

    def test_an_addition_has_steps_of_its_own(self, setting):
        """A problem keeps the evolutions of its intervals once it has made
        them. One with an observation added has other intervals, and makes
        its own: its batch problem is the one the list gives, after the
        original has made and kept its."""
        entries = self.three(setting)
        base = self.build(setting, [entries[0], entries[2]])
        before = base.batch_problem(constraint="weak").forward_operator
        more = base.with_observation(entries[1][0], entries[1][1])
        listed = self.build(setting, entries)
        mine = more.batch_problem(constraint="weak").forward_operator
        theirs = listed.batch_problem(constraint="weak").forward_operator
        assert mine.domain == theirs.domain and mine.domain != before.domain
        model = listed.simulate(setting.prior, rng=np.random.default_rng(5)).model
        for own, other in zip(mine(model), theirs(model)):
            assert np.array_equal(own, other)
        # And the original's is what it was.
        again = base.batch_problem(constraint="weak").forward_operator
        short = base.simulate(setting.prior, rng=np.random.default_rng(5)).model
        for own, other in zip(again(short), before(short)):
            assert np.array_equal(own, other)

    def test_an_entry_is_a_pair_or_a_triple(self, setting):
        forward = setting.observations[0][1]
        for entry in ((0.5,), (0.5, forward, None, None), 0.5, forward):
            with pytest.raises(TypeError, match="Observation 0 is given as"):
                self.build(setting, [entry])

    def test_the_batch_problem_does_not_read_them(self, setting):
        """One inverse problem, whose estimator is given its own solver."""
        entries = self.three(setting)
        with_solvers = self.build(setting, entries)
        without = self.build(setting, [entry[:2] for entry in entries])
        data = with_solvers.simulate(setting.prior, rng=np.random.default_rng(4)).data
        posteriors = [
            gi.LinearGaussianInversion(
                problem.batch_problem(constraint="weak"),
                problem.batch_prior(setting.prior, constraint="weak"),
                solver=gi.CholeskySolver(),
            )(data)
            for problem in (with_solvers, without)
        ]
        assert np.array_equal(
            component_covariance(posteriors[0]), component_covariance(posteriors[1])
        )

    def test_a_model_s_problem_takes_them_too(self):
        from pygeoinf.assimilation import DampedDiffusion
        from pygeoinf.symmetric_space import circle

        space = circle.Sobolev(8, 1.0, 0.3)
        model = DampedDiffusion(
            space,
            damping=0.5,
            diffusivity=0.1,
            noise=lambda eigenvalues: (1.0 + 0.09 * eigenvalues) ** -2.0,
        )
        observe = space.point_evaluation_operator([0.3, 1.1])
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(2), 0.1)
        forward = LinearForwardProblem(observe, error=error)
        solver = gi.CholeskySolver()
        problem = model.assimilation_problem([(0.5, forward), (1.0, forward, solver)])
        assert problem.solvers == (None, solver)
        assert problem.with_observation(0.2, forward).times == (0.2, 0.5, 1.0)


def test_nothing_below_imports_the_package():
    """The package poses problems for the rest of the library to answer, so
    it sits above all of it: no other module imports it, save for the names
    a type annotation needs, which are never imported at run time."""
    root = pathlib.Path(gi.__file__).parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if "assimilation" in path.relative_to(root).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        annotations_only = {
            id(node)
            for block in ast.walk(tree)
            if isinstance(block, ast.If)
            and isinstance(block.test, ast.Name)
            and block.test.id == "TYPE_CHECKING"
            for node in ast.walk(block)
        }
        for node in ast.walk(tree):
            if id(node) in annotations_only:
                continue
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            if any("assimilation" in name.split(".") for name in names):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []
