"""Advection on a circle, the Lorenz-96 system, and the extended Kalman filter.

The two models are held to routes that do not use their formulas: a shift
of a field to a roll of its grid values and to the phase of its Fourier
coefficients, the interval noise to the stationary identity on matrices,
the Runge-Kutta step to a finer integration and its derivative to finite
differences and to the transpose of its own matrix. The extended filter is
held to the Kalman filter where the problem is linear, and where it is not
to the recursion written out with the Jacobians by hand, on a state space
with a dense Gram matrix, where the adjoint of a derivative is not the
transpose of its matrix.

Every comparison is relative to the size of what is compared, so each test
is the same test in other units.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import pygeoinf as gi
from pygeoinf.algebra.direct_sum import DirectSum
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    AutonomousSystem,
    DampedAdvection,
    DampedDiffusion,
    DenseCovariance,
    DrivenSystem,
    DynamicalSystem,
    ExactCovariance,
    ExtendedKalmanFilter,
    KalmanFilter,
    Lorenz96,
    LowRankCovariance,
    StochasticSystem,
)
from pygeoinf.geometry import Ball
from pygeoinf.inference import ForwardProblem, LinearForwardProblem
from pygeoinf.numerics.normal import NormalOperator
from pygeoinf.numerics.randomized import Estimate
from pygeoinf.symmetric_space import circle, torus
from pygeoinf.testing import (
    check_derivative,
    check_operator,
    check_propagator,
    check_stationary_measure,
)

from .conftest import make_dense_metric_space, spd_matrix
from .test_assimilation import ManyData, component_covariance, gaussian
from .test_assimilation_kalman import (
    DIRECT,
    EXACT,
    REPRESENTATIONS,
    Record,
    batch,
    spoiling,
)
from .test_assimilation_models import make_wave, smooth

#: Agreement to rounding, relative to the size of what is compared.
ROUNDING = 1e-11


def difference(first, second):
    """The size of the difference of two arrays, relative to the larger."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    scale = max(np.linalg.norm(first), np.linalg.norm(second))
    return 0.0 if scale == 0.0 else np.linalg.norm(first - second) / scale


def apart(space, first, second):
    """The distance between two vectors, relative to the larger."""
    scale = max(space.norm(first), space.norm(second))
    return 0.0 if scale == 0.0 else space.norm(space.subtract(first, second)) / scale


# --------------------------------------------------------------------------- #
#                           Advection on the circle                           #
# --------------------------------------------------------------------------- #

POINTS = 21
VELOCITY, DAMPING, DIFFUSIVITY = 0.7, 0.3, 0.02


def make_advection(space, **changes):
    options = dict(
        velocity=VELOCITY, damping=DAMPING, diffusivity=DIFFUSIVITY, noise=smooth
    )
    options.update(changes)
    return DampedAdvection(space, **options)


@pytest.fixture(scope="module", params=["Lebesgue", "Sobolev"])
def advection(request):
    """Advection on a space whose metric is the identity in the spectral
    basis, and on one whose metric weights the wavenumbers."""
    if request.param == "Lebesgue":
        return make_advection(circle.Lebesgue(POINTS))
    return make_advection(circle.Sobolev(POINTS, 1.5, 0.4))


class TestDampedAdvection:
    def test_the_propagator_composes_and_has_its_adjoint(self, advection, rng):
        prior = advection.stationary_measure
        report = check_propagator(
            advection, [0.0, 0.2, 0.5, 1.3], rng=rng, measure=prior
        )
        assert report.worst < 1e-13
        assert (
            check_operator(advection.propagator(0.6), rng=rng, measure=prior).worst
            < 1e-12
        )

    def test_a_whole_number_of_grid_spacings_is_a_roll_of_the_grid(
        self, advection, rng
    ):
        """With no diffusivity every wavenumber decays at one rate, and a
        shift by grid spacings moves the grid values along."""
        space = advection.state_space
        spacing = space.lengths[0] / POINTS
        model = make_advection(space, diffusivity=0.0)
        field = model.stationary_measure.sample(rng=rng)
        duration = 3.0 * spacing / VELOCITY
        expected = np.exp(-DAMPING * duration) * np.roll(field, 3)
        assert difference(model.propagator(duration)(field), expected) < ROUNDING
        # The other way round the circle is not the same field.
        assert difference(np.roll(field, -3), np.roll(field, 3)) > 0.1

    def test_a_shift_is_a_phase_on_each_fourier_coefficient(self, advection, rng):
        """The route through numpy's transform: coefficient ``k`` of
        ``u(x - c tau)`` is that of ``u`` times ``exp(-i k c tau)``, and the
        diffusion's decay multiplies it."""
        space = advection.state_space
        field = advection.stationary_measure.sample(rng=rng)
        duration = 0.83
        wavenumbers = 2.0 * np.pi * np.arange(POINTS // 2 + 1) / space.lengths[0]
        factors = np.exp(
            -1j * wavenumbers * VELOCITY * duration
            - (DAMPING + DIFFUSIVITY * wavenumbers**2) * duration
        )
        expected = np.fft.irfft(np.fft.rfft(field) * factors, n=POINTS)
        assert difference(advection.propagator(duration)(field), expected) < ROUNDING

    def test_it_is_the_diffusion_when_nothing_moves(self, advection, rng):
        space = advection.state_space
        still = make_advection(space, velocity=0.0)
        diffusion = DampedDiffusion(
            space, damping=DAMPING, diffusivity=DIFFUSIVITY, noise=smooth
        )
        field = advection.stationary_measure.sample(rng=rng)
        assert (
            apart(space, still.propagator(0.4)(field), diffusion.propagator(0.4)(field))
            < ROUNDING
        )
        # And is not, when something does: it is no function of the Laplacian.
        assert (
            apart(
                space,
                advection.propagator(0.4)(field),
                diffusion.propagator(0.4)(field),
            )
            > 0.05
        )

    def test_the_stationary_measure_is_left_unchanged(self, advection, rng):
        problem = advection.assimilation_problem([])
        report = check_stationary_measure(
            problem, advection.stationary_measure, 0.9, 0.0, rng=rng
        )
        assert report.worst < 1e-12

    def test_the_interval_noise_is_what_the_stationary_identity_gives(self, advection):
        """``Q == B - Phi B Phi*`` on matrices, which the model does not
        compute: it hands out the diffusion's interval noise unchanged."""
        duration = 0.7
        flow = advection.propagator(duration)
        stationary = advection.stationary_measure.covariance
        carried = (flow @ stationary @ flow.adjoint).matrix(form="galerkin")
        expected = stationary.matrix(form="galerkin") - carried
        noise = advection.interval_noise(duration).covariance.matrix(form="galerkin")
        assert difference(noise, expected) < ROUNDING
        # The two modes of a pair share their weight in the metric, so the
        # adjoint has the transposed component matrix at any Sobolev order;
        # and the propagator is not its own adjoint, as a function of the
        # Laplacian would be.
        components = flow.matrix(form="components")
        assert (
            difference(flow.adjoint.matrix(form="components"), components.T) < ROUNDING
        )
        assert difference(components.T, components) > 0.05

    def test_on_an_even_grid_the_nyquist_cosine_is_damped_and_not_carried(self, rng):
        space = circle.Sobolev(12, 1.0, 0.4)
        model = make_advection(space)
        index = int(space.component_of([6], phase=0))
        nyquist = space.basis_vector(index)
        duration = 0.37
        rate = DAMPING + DIFFUSIVITY * space.laplacian_eigenvalues[index]
        image = model.propagator(duration)(nyquist)
        assert apart(space, image, np.exp(-rate * duration) * nyquist) < ROUNDING
        report = check_propagator(
            model, [0.0, 0.3, 1.1], rng=rng, measure=model.stationary_measure
        )
        assert report.worst < 1e-13

    def test_the_kalman_filter_on_it_is_the_batch_posterior(self, advection):
        """The reference the ensemble filters are held to is exact here."""
        space = advection.state_space
        if space.order == 0.0:
            pytest.skip("point values need a Sobolev order above one half")
        points = [0.4, 2.1, 3.9, 5.5]
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(4), 0.05)
        observe = space.point_evaluation_operator(points)
        problem = advection.assimilation_problem(
            [(time, LinearForwardProblem(observe, error=error)) for time in (0.3, 0.9)]
        )
        prior = advection.stationary_measure
        data = problem.simulate(prior, rng=np.random.default_rng(4)).data
        inversion, reference = batch(problem, prior, data)
        result = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            data
        )
        last, analysis = reference.marginal(1), result.analyses[-1]
        assert apart(space, analysis.expectation, last.expectation) < 1e-9
        assert (
            difference(component_covariance(analysis), component_covariance(last))
            < 1e-9
        )
        evidence = inversion.log_evidence(data).value
        assert abs(result.log_evidence.value - evidence) < 1e-9 * abs(evidence)

    def test_what_it_cannot_be_built_on_is_refused(self):
        with pytest.raises(TypeError, match="circle"):
            make_advection(torus.Lebesgue((6, 6)))
        with pytest.raises(ValueError, match="velocity"):
            make_advection(circle.Lebesgue(9), velocity=float("inf"))
        with pytest.raises(ValueError, match="decay rate"):
            make_advection(circle.Lebesgue(9), damping=0.0, diffusivity=0.0)
        assert "DampedAdvection" in repr(make_advection(circle.Lebesgue(9)))
        assert make_advection(circle.Lebesgue(9)).velocity == VELOCITY


# --------------------------------------------------------------------------- #
#                                  Lorenz-96                                  #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def lorenz():
    return Lorenz96(40)


@pytest.fixture(scope="module")
def on_attractor(lorenz):
    """A state after a spin-up from a perturbed fixed point."""
    start = 8.0 + 0.01 * np.random.default_rng(2).standard_normal(40)
    return lorenz.propagator(10.0)(start)


class TestLorenz96:
    def test_the_tendency_is_the_equation(self, lorenz, on_attractor):
        """Written with explicit indices, and through the energy budget: the
        quadratic term does no work, so ``x . dx/dt == -|x|^2 + F sum x``."""
        x, n = on_attractor, 40
        expected = np.array(
            [
                (x[(i + 1) % n] - x[i - 2]) * x[i - 1] - x[i] + lorenz.forcing
                for i in range(n)
            ]
        )
        assert difference(lorenz.tendency(x), expected) < ROUNDING
        budget = -x @ x + lorenz.forcing * x.sum()
        assert abs(x @ lorenz.tendency(x) - budget) < ROUNDING * abs(budget)
        fixed = np.full(n, lorenz.forcing)
        assert np.linalg.norm(lorenz.tendency(fixed)) < ROUNDING * lorenz.forcing

    def test_the_step_is_fourth_order(self, on_attractor):
        """Against an integration to a far tighter tolerance: halving the
        step divides the error by sixteen."""
        reference = solve_ivp(
            lambda _, y: Lorenz96(40).tendency(y),
            [0.0, 0.2],
            on_attractor,
            method="DOP853",
            rtol=1e-12,
            atol=1e-12 * np.linalg.norm(on_attractor),
        ).y[:, -1]
        errors = [
            difference(Lorenz96(40, step=step).propagator(0.2)(on_attractor), reference)
            for step in (0.05, 0.025, 0.0125)
        ]
        assert errors[0] < 1e-2
        assert 12.0 < errors[0] / errors[1] < 20.0
        assert 12.0 < errors[1] / errors[2] < 20.0

    @pytest.mark.parametrize("duration", [0.05, 0.15])
    def test_the_derivative_is_the_tangent_linear_model(
        self, lorenz, on_attractor, duration, rng
    ):
        propagator = lorenz.propagator(duration)
        assert propagator.has_derivative
        report = check_derivative(propagator, on_attractor, rng=rng, rtol=1e-6)
        assert report.worst < 1e-6
        # at() gives the value with the derivative, from one sweep.
        local = propagator.at(on_attractor)
        assert difference(local.value, propagator(on_attractor)) < ROUNDING

    @pytest.mark.parametrize("duration", [0.05, 0.15])
    def test_the_adjoint_model_is_the_adjoint_of_the_tangent(
        self, lorenz, on_attractor, duration, rng
    ):
        derivative = lorenz.propagator(duration).derivative(on_attractor)
        assert check_operator(derivative, rng=rng).worst < 1e-12
        # On a Euclidean space the adjoint is the transposed matrix, each
        # assembled from its own sweep.
        forward = derivative.matrix(form="components")
        backward = derivative.adjoint.matrix(form="components")
        assert difference(backward, forward.T) < ROUNDING
        # A sweep that forgot the stages' coupling would be the identity
        # plus one tendency's Jacobian; the step is not that.
        assert difference(forward, np.identity(40)) > 0.01

    def test_the_derivative_of_several_steps_is_the_product_of_each(
        self, lorenz, on_attractor
    ):
        one = lorenz.propagator(0.05)
        after = one(on_attractor)
        product = one.derivative(after).matrix(form="components") @ one.derivative(
            on_attractor
        ).matrix(form="components")
        both = lorenz.propagator(0.1).derivative(on_attractor).matrix(form="components")
        assert difference(both, product) < ROUNDING

    def test_the_propagator_composes_exactly(self, lorenz, on_attractor, rng):
        prior = gi.GaussianMeasure.from_standard_deviation(
            lorenz.state_space, 1.0, expectation=on_attractor
        )
        report = check_propagator(
            lorenz, [0.0, 0.05, 0.15, 0.4], rng=rng, measure=prior, rtol=1e-12
        )
        assert report.worst < 1e-12
        assert lorenz.propagator(0.0).is_identity
        assert lorenz.is_autonomous

    def test_nearby_states_part_at_the_rate_the_system_is_known_for(
        self, lorenz, on_attractor
    ):
        """Chaotic at the standard forcing: over five time units a small
        error doubles every few tenths of one (measured: 0.25 to 0.27 over
        four perturbations), and at a small forcing it does not grow."""
        nudge = 1e-8 * np.random.default_rng(3).standard_normal(40)
        flow = lorenz.propagator(5.0)
        growth = np.linalg.norm(
            flow(on_attractor + nudge) - flow(on_attractor)
        ) / np.linalg.norm(nudge)
        assert 0.2 < 5.0 * np.log(2.0) / np.log(growth) < 0.5
        calm = Lorenz96(40, forcing=0.5)
        settled = calm.propagator(5.0)(0.5 + nudge * 1e7)
        calm_flow = calm.propagator(5.0)
        calm_growth = np.linalg.norm(
            calm_flow(settled + nudge) - calm_flow(settled)
        ) / np.linalg.norm(nudge)
        assert calm_growth < 1.0

    def test_an_elapsed_time_off_the_steps_is_refused(self, lorenz):
        for duration in (0.07, 0.025, -0.05):
            with pytest.raises(ValueError, match="whole number"):
                lorenz.propagator(duration)
        # Times formed by adding steps are read as the steps they are.
        times = np.cumsum(np.full(40, 0.05))
        assert times[-1] - times[-4] != 0.15
        state = np.linspace(1.0, 5.0, 40)
        summed = lorenz.propagator(times[-1], times[-4])(state)
        assert np.array_equal(summed, lorenz.propagator(0.15)(state))

    def test_a_count_of_steps_is_whole_to_rounding_and_no_further(self, lorenz):
        state = np.linspace(1.0, 5.0, 40)
        one_step = lorenz.propagator(0.05)
        # The rounding of a sum of steps, and of a product by a count.
        assert 0.1 + 0.2 != 0.3
        assert np.array_equal(
            lorenz.propagator(0.1 + 0.2)(state), lorenz.propagator(0.3)(state)
        )
        assert "600000 steps" in repr(lorenz.propagator(0.05 * 600000))
        # A fraction of a step is one however many whole steps come with
        # it, and a short time is not no time.
        for duration in (0.05 * 600000.4, 0.05 * (1.0 + 2e-6), 1e-9, -1e-9):
            with pytest.raises(ValueError, match="whole number") as refusal:
                lorenz.propagator(duration)
            assert "steps of 0.05" in str(refusal.value)
        # Late in a long record the difference of two times carries the
        # rounding of the times, far more than that of one step, and is
        # still read as the step it is; a fraction of a step there is not.
        late = 100001 * 0.05
        assert late - 5000.0 != 0.05
        assert abs((late - 5000.0) / 0.05 - 1.0) > 1e3 * np.finfo(float).eps
        assert lorenz.propagator(late, 5000.0) is one_step
        with pytest.raises(ValueError, match="whole number"):
            lorenz.propagator(late + 0.02, 5000.0)
        with pytest.raises(ValueError, match="whole number"):
            lorenz.propagator(late - 5000.0)

    def test_times_equal_to_rounding_are_no_time_apart_whichever_is_larger(
        self, lorenz
    ):
        state = np.linspace(1.0, 5.0, 40)
        assert 0.3 - (0.1 + 0.2) < 0.0
        for propagator in (
            lorenz.propagator(0.3, 0.1 + 0.2),
            lorenz.propagator(0.1 + 0.2, 0.3),
            lorenz.propagator(0.3 - (0.1 + 0.2)),
            lorenz.propagator((0.1 + 0.2) - 0.3),
            lorenz.propagator(0.0),
        ):
            assert propagator.is_identity
            assert np.array_equal(propagator(state), state)
        # A whole number of steps backward is refused as that.
        for times in ((0.1, 0.3), (-0.05,), (5000.0, 5000.05)):
            with pytest.raises(ValueError, match="backward"):
                lorenz.propagator(*times)

    def test_an_elapsed_time_that_is_not_finite_is_refused(self, lorenz):
        nan, infinite = float("nan"), float("inf")
        for times in (
            (nan,),
            (infinite,),
            (-infinite,),
            (nan, 0.0),
            (0.5, nan),
            (infinite, 0.0),
            (infinite, infinite),
        ):
            with pytest.raises(ValueError, match="finite times"):
                lorenz.propagator(*times)
        with pytest.raises(TypeError, match="elapsed time, or the two"):
            lorenz.propagator(0.3, 0.2, 0.1)

    def test_what_is_not_a_lorenz_system_is_refused(self):
        with pytest.raises(ValueError, match="at least four"):
            Lorenz96(3)
        with pytest.raises(ValueError, match="step"):
            Lorenz96(8, step=0.0)
        with pytest.raises(ValueError, match="forcing"):
            Lorenz96(8, forcing=float("nan"))
        system = Lorenz96(8, forcing=6.0, step=0.01)
        assert (system.forcing, system.step, system.state_space.dim) == (6.0, 0.01, 8)
        assert "Lorenz96" in repr(system)


# --------------------------------------------------------------------------- #
#                The extended filter on linear problems                       #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def record():
    return Record()


def same_result(first, second, space, tolerance=ROUNDING):
    """Two filter results agree, law by law and in their evidence."""
    assert first.times == second.times
    for mine, theirs in zip(
        first.forecasts + first.analyses, second.forecasts + second.analyses
    ):
        assert apart(space, mine.expectation, theirs.expectation) < tolerance
        assert (
            difference(
                mine.covariance.matrix(form="galerkin"),
                theirs.covariance.matrix(form="galerkin"),
            )
            < tolerance
        )
    for mine, theirs in zip(
        first.log_evidence_increments, second.log_evidence_increments
    ):
        assert abs(mine.value - theirs.value) < tolerance * max(abs(theirs.value), 1.0)


class TestTheExtendedFilterOnALinearProblem:
    @pytest.mark.parametrize("name", list(REPRESENTATIONS))
    def test_it_is_the_kalman_filter(self, record, name):
        """With every covariance representation: a linear operator is its
        own derivative, and the two filters make the same steps."""
        data = record.truth.data
        extended = ExtendedKalmanFilter(
            record.problem,
            record.prior,
            covariance=REPRESENTATIONS[name](record),
            **EXACT,
        )(data)
        kalman = KalmanFilter(
            record.problem,
            record.prior,
            covariance=REPRESENTATIONS[name](record),
            **EXACT,
        )(data)
        same_result(extended, kalman, record.space)

    @pytest.mark.parametrize("kind", ["one space", "two orders"])
    def test_it_is_the_kalman_filter_on_the_damped_wave(self, kind):
        model = make_wave(kind, points=12)
        points = [0.4, 2.1, 3.9, 5.5]
        evaluate = model.displacement_space.point_evaluation_operator(points)
        observe = evaluate @ model.state_space.projection("displacement")
        error = gi.GaussianMeasure.from_standard_deviation(EuclideanSpace(4), 0.05)
        problem = model.assimilation_problem(
            [(time, LinearForwardProblem(observe, error=error)) for time in (0.3, 0.8)]
        )
        prior = model.stationary_measure
        data = problem.simulate(prior, rng=np.random.default_rng(31)).data
        extended = ExtendedKalmanFilter(
            problem, prior, covariance=ExactCovariance(), **EXACT
        )(data)
        kalman = KalmanFilter(problem, prior, covariance=ExactCovariance(), **EXACT)(
            data
        )
        same_result(extended, kalman, model.state_space)

    def test_it_is_the_kalman_filter_on_a_system_given_by_its_evolution(self, record):
        """A driven system that is not the additive class, with noise and
        errors that are not centered: the evolution is linearized on the
        pair of state and input."""
        space, data_space = record.space, record.data_space
        pairs = DirectSum([space, space])
        enter = np.array([[1.0, 0.2, 0.0], [0.0, 0.7, 0.1], [0.3, 0.0, 1.1]])

        def evolution(t, s):
            return LinearOperator.from_matrix(
                pairs, space, np.hstack([record.flow(t - s), enter]), form="components"
            )

        drift = np.array([0.3, -0.2, 0.1])
        bias = np.array([0.05, -0.1])
        observations = [
            (
                time,
                LinearForwardProblem(
                    operator,
                    error=gi.GaussianMeasure.from_covariance_matrix(
                        data_space, matrix, form="galerkin", expectation=bias
                    ),
                ),
            )
            for time, operator, matrix in zip(
                record.times, record.operators, record.error_covariances
            )
        ]
        problem = AssimilationProblem(
            DrivenSystem(space, input_space=space, evolution=evolution),
            observations,
            process_error=lambda t, s: gaussian(
                space, record.noise_covariance(t - s), drift
            ),
            start=record.start,
        )
        data = problem.simulate(record.prior, rng=np.random.default_rng(8)).data
        extended = ExtendedKalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **EXACT
        )(data)
        kalman = KalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **EXACT
        )(data)
        same_result(extended, kalman, space)

    def test_a_stationary_background_is_taken_where_the_evolution_is_linear(
        self, record
    ):
        """Only the observation is not linear: the claim of a stationary
        background is about the evolution, and still holds."""
        space, data_space = record.space, record.data_space
        matrix = record.observe[0]

        def derivative(x):
            return LinearOperator.from_matrix(
                space, data_space, matrix * (1.0 + x**2), form="components"
            )

        curved = Operator.from_callables(
            space,
            data_space,
            lambda x: matrix @ (x + x**3 / 3.0),
            derivative=derivative,
        )
        problem = AssimilationProblem(
            record.system,
            [(0.5, ForwardProblem(curved, error=record.errors[0]))],
            process_error=record.process_error,
            start=record.start,
        )
        held = LowRankCovariance(record.stationary, rank=3, stationary=True)
        result = ExtendedKalmanFilter(problem, record.prior, covariance=held, **EXACT)(
            [record.truth.data[0]]
        )
        dense = ExtendedKalmanFilter(
            problem, record.prior, covariance=DenseCovariance(), **EXACT
        )([record.truth.data[0]])
        same_result(result, dense, space, tolerance=1e-9)


# --------------------------------------------------------------------------- #
#               The extended filter on problems that are not linear           #
# --------------------------------------------------------------------------- #


class Curved:
    """A nonlinear evolution and a nonlinear observation on a dense metric,
    each with the Jacobian of its components written out.

    The evolution over an elapsed time ``tau`` is ``x -> E x + tau * sin(x)``
    component by component after a rotation, and the observation reads
    ``W (x + x^2 / 2)``. The matrices below are those of the derivatives
    between components, which is all the recursion in components needs.
    """

    start = 0.1
    times = (0.4, 0.9, 1.1)

    def __init__(self):
        rng = np.random.default_rng(21)
        self.space = space = make_dense_metric_space(3)
        self.data_space = data_space = make_dense_metric_space(4)
        self.turn = np.array([[0.9, 0.3, 0.0], [-0.3, 0.8, 0.1], [0.0, -0.1, 0.7]])
        self.read = rng.standard_normal((4, 3))
        self.noise_covariance = 0.02 * spd_matrix(rng, 3, shift=1.0)
        self.noise_mean = np.array([0.05, -0.02, 0.03])
        self.error_covariance = 0.05 * spd_matrix(rng, 4, shift=1.0)
        self.error_mean = np.array([0.02, 0.0, -0.03, 0.01])
        self.prior_mean = np.array([0.6, -0.4, 0.8])
        self.prior_covariance = 0.1 * spd_matrix(rng, 3, shift=1.0)
        self.prior = gaussian(space, self.prior_covariance, self.prior_mean)
        self.noise = gaussian(space, self.noise_covariance, self.noise_mean)
        self.error = gaussian(data_space, self.error_covariance, self.error_mean)
        self.system = AutonomousSystem(space, propagator=self.propagator)
        self.observation = Operator.from_callables(
            space,
            data_space,
            self.observe,
            derivative=lambda x: LinearOperator.from_matrix(
                space, data_space, self.observe_jacobian(x), form="components"
            ),
        )
        self.problem = AssimilationProblem(
            self.system,
            [
                (time, ForwardProblem(self.observation, error=self.error))
                for time in self.times
            ],
            process_error=self.noise,
            start=self.start,
        )
        self.data = self.problem.simulate(self.prior, rng=rng).data

    def flow(self, x, duration):
        return self.turn @ x + duration * np.sin(x)

    def flow_jacobian(self, x, duration):
        return self.turn + duration * np.diag(np.cos(x))

    def observe(self, x):
        return self.read @ (x + 0.5 * x**2)

    def observe_jacobian(self, x):
        return self.read * (1.0 + x)

    def propagator(self, duration):
        space = self.space
        return Operator.from_callables(
            space,
            space,
            lambda x: self.flow(x, duration),
            derivative=lambda x: LinearOperator.from_matrix(
                space, space, self.flow_jacobian(x, duration), form="components"
            ),
        )

    def by_hand(self, *, forecast_at=None, analysis_at=None):
        """The extended recursion on the covariance of the components, with
        plain matrices. The two options move the points the Jacobians are
        taken at, for the controls."""
        mean, covariance = self.prior_mean, self.prior_covariance
        laws, evidence = [], 0.0
        earlier = self.start
        for time, data in zip(self.times, self.data):
            duration = time - earlier
            jacobian = self.flow_jacobian(
                mean if forecast_at is None else forecast_at, duration
            )
            mean = self.flow(mean, duration) + self.noise_mean
            covariance = jacobian @ covariance @ jacobian.T + self.noise_covariance
            read = self.observe_jacobian(mean if analysis_at is None else analysis_at)
            innovation = data - self.observe(mean) - self.error_mean
            spread = read @ covariance @ read.T + self.error_covariance
            gain = covariance @ read.T @ np.linalg.inv(spread)
            # The density of the data against the data space's own volume:
            # that of their components, over the root of the Gram
            # determinant.
            sign, volume = np.linalg.slogdet(spread)
            gram = self.data_space.gram_matrix()
            evidence += -0.5 * (
                innovation @ np.linalg.solve(spread, innovation)
                + volume
                + np.linalg.slogdet(gram)[1]
                + len(data) * np.log(2.0 * np.pi)
            )
            mean = mean + gain @ innovation
            covariance = covariance - gain @ read @ covariance
            laws.append((mean, covariance))
            earlier = time
        return laws, evidence


@pytest.fixture(scope="module")
def curved():
    return Curved()


class TestTheExtendedFilterOnANonlinearProblem:
    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_every_analysis_is_the_recursion_by_hand(self, curved, build):
        """Three cycles, so that the point of linearization is seen to move
        with the expectation; on a dense metric, for the state and for the
        data."""
        result = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=build(), **EXACT
        )(curved.data)
        laws, _ = curved.by_hand()
        for analysis, (mean, covariance) in zip(result.analyses, laws):
            assert difference(analysis.expectation, mean) < 1e-10
            assert difference(component_covariance(analysis), covariance) < 1e-10

    def test_a_free_forecast_background_holding_every_datum_is_the_recursion(
        self, curved
    ):
        """The free forecast carried through the filter's own derivatives:
        at a rank that holds every datum, nothing is dropped."""
        held = LowRankCovariance.free_forecast(
            rank=curved.problem.state_space.dim, rng=np.random.default_rng(2)
        )
        result = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=held, **EXACT
        )(curved.data)
        laws, _ = curved.by_hand()
        for analysis, (mean, covariance) in zip(result.analyses, laws):
            assert difference(analysis.expectation, mean) < 1e-9
            assert difference(component_covariance(analysis), covariance) < 1e-9

    def test_the_evidence_is_that_of_the_linearized_predictions(self, curved):
        result = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=DenseCovariance(), **EXACT
        )(curved.data)
        _, evidence = curved.by_hand()
        kalman_like = result.log_evidence
        assert isinstance(kalman_like, Estimate)
        assert kalman_like.standard_error == 0.0
        assert abs(kalman_like.value - evidence) < 1e-10 * abs(evidence)

    def test_linearizing_anywhere_else_is_another_answer(self, curved):
        """The controls: the Jacobians taken at the prior's expectation
        throughout, and the problem's own curvature."""
        result = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=DenseCovariance(), **EXACT
        )(curved.data)
        last = result.analyses[-1]
        for options in (
            dict(forecast_at=curved.prior_mean),
            dict(analysis_at=curved.prior_mean),
        ):
            laws, _ = curved.by_hand(**options)
            mean, covariance = laws[-1]
            assert difference(last.expectation, mean) > 1e-3
            assert difference(component_covariance(last), covariance) > 1e-3

    def test_a_transposed_jacobian_is_another_answer(self, curved):
        """The adjoint of a derivative is taken in the space's own inner
        product. A derivative whose adjoint is its transposed matrix, as on
        an orthonormal basis, carries the covariance to another operator:
        the first forecast already differs."""
        space = curved.space

        def transposed(matrix):
            return LinearOperator.from_callables(
                space, space, lambda x: matrix @ x, adjoint=lambda y: matrix.T @ y
            )

        system = AutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(
                space,
                space,
                lambda x: curved.flow(x, duration),
                derivative=lambda x: transposed(curved.flow_jacobian(x, duration)),
            ),
        )
        problem = AssimilationProblem(
            system, [], process_error=curved.noise, start=curved.start
        )
        time = curved.times[0]
        jacobian = curved.flow_jacobian(curved.prior_mean, time - curved.start)
        expected = (
            jacobian @ curved.prior_covariance @ jacobian.T + curved.noise_covariance
        )
        wrong = ExtendedKalmanFilter(
            problem, curved.prior, covariance=ExactCovariance(), **EXACT
        ).start()
        right = ExtendedKalmanFilter(
            AssimilationProblem(
                curved.system, [], process_error=curved.noise, start=curved.start
            ),
            curved.prior,
            covariance=ExactCovariance(),
            **EXACT,
        ).start()
        assert difference(component_covariance(right.forecast(time)), expected) < 1e-10
        assert difference(component_covariance(wrong.forecast(time)), expected) > 1e-2

    def test_an_input_that_multiplies_the_state_is_linearized_on_the_pair(self, curved):
        """``G(x, w) = E x + (1 + x) * w`` component by component: the
        derivative with respect to the input depends on the state, and the
        one with respect to the state on the input's expectation."""
        space = curved.space
        pairs = DirectSum([space, space])
        turn = curved.turn

        def value(pair):
            x, w = pair
            return turn @ x + (1.0 + x) * w

        def derivative(pair):
            x, w = pair
            return LinearOperator.from_matrix(
                pairs,
                space,
                np.hstack([turn + np.diag(w), np.diag(1.0 + x)]),
                form="components",
            )

        system = DrivenSystem(
            space,
            input_space=space,
            evolution=lambda t, s: Operator.from_callables(
                pairs, space, value, derivative=derivative
            ),
        )
        observe = LinearOperator.from_matrix(
            space, curved.data_space, curved.read, form="components"
        )
        problem = AssimilationProblem(
            system,
            [(0.5, LinearForwardProblem(observe, error=curved.error))],
            process_error=curved.noise,
        )
        data = curved.data[0]
        result = ExtendedKalmanFilter(
            problem, curved.prior, covariance=DenseCovariance(), **EXACT
        )([data])
        mean, covariance = curved.prior_mean, curved.prior_covariance
        drift = curved.noise_mean
        by_state = turn + np.diag(drift)
        by_input = np.diag(1.0 + mean)
        forecast_mean = turn @ mean + (1.0 + mean) * drift
        forecast = (
            by_state @ covariance @ by_state.T
            + by_input @ curved.noise_covariance @ by_input.T
        )
        assert difference(result.forecasts[0].expectation, forecast_mean) < 1e-10
        assert difference(component_covariance(result.forecasts[0]), forecast) < 1e-10
        spread = curved.read @ forecast @ curved.read.T + curved.error_covariance
        gain = forecast @ curved.read.T @ np.linalg.inv(spread)
        expected = forecast_mean + gain @ (
            data - curved.read @ forecast_mean - curved.error_mean
        )
        assert difference(result.analyses[0].expectation, expected) < 1e-10

    def test_it_is_the_same_filter_in_other_units(self, curved):
        """The state in units a million times smaller and the data in units
        a thousand times larger: the same expectations, rescaled."""
        state_unit, data_unit = 1e-6, 1e3
        space, data_space = curved.space, curved.data_space

        def propagator(duration):
            return Operator.from_callables(
                space,
                space,
                lambda x: state_unit * curved.flow(x / state_unit, duration),
                derivative=lambda x: LinearOperator.from_matrix(
                    space,
                    space,
                    curved.flow_jacobian(x / state_unit, duration),
                    form="components",
                ),
            )

        observation = Operator.from_callables(
            space,
            data_space,
            lambda x: data_unit * curved.observe(x / state_unit),
            derivative=lambda x: LinearOperator.from_matrix(
                space,
                data_space,
                (data_unit / state_unit) * curved.observe_jacobian(x / state_unit),
                form="components",
            ),
        )
        error = gaussian(
            data_space,
            data_unit**2 * curved.error_covariance,
            data_unit * curved.error_mean,
        )
        problem = AssimilationProblem(
            AutonomousSystem(space, propagator=propagator),
            [(time, ForwardProblem(observation, error=error)) for time in curved.times],
            process_error=gaussian(
                space,
                state_unit**2 * curved.noise_covariance,
                state_unit * curved.noise_mean,
            ),
            start=curved.start,
        )
        prior = gaussian(
            space,
            state_unit**2 * curved.prior_covariance,
            state_unit * curved.prior_mean,
        )
        scaled = ExtendedKalmanFilter(
            problem, prior, covariance=DenseCovariance(), **EXACT
        )([data_unit * datum for datum in curved.data])
        plain = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=DenseCovariance(), **EXACT
        )(curved.data)
        for mine, theirs in zip(scaled.analyses, plain.analyses):
            assert difference(mine.expectation, state_unit * theirs.expectation) < 1e-9
            assert (
                difference(
                    component_covariance(mine),
                    state_unit**2 * component_covariance(theirs),
                )
                < 1e-9
            )
        # The density of the data changes by the Jacobian of the change of
        # units, once for each datum.
        shift = len(curved.times) * data_space.dim * np.log(data_unit)
        moved = scaled.log_evidence.value + shift - plain.log_evidence.value
        assert abs(moved) < 1e-9 * abs(plain.log_evidence.value)

    def test_it_steps_one_observation_at_a_time(self, curved):
        extended = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=DenseCovariance(), evidence=True
        )
        whole = extended(curved.data, output_times=[0.6])
        state = extended.start()
        assert state.time == curved.start and state.count == 0
        ahead = state.forecast(0.6)
        # A forecast does not advance the state, and asked for twice it is
        # the same law.
        assert state.time == curved.start
        assert state.forecast(0.6) is ahead
        for datum in curved.data:
            state.analyze(datum)
        stepped = state.result()
        same_result(stepped, whole, curved.space)
        # The output between two observations is a forecast from the first.
        first = extended.start()
        first.analyze(curved.data[0])
        between = first.forecast(0.6)
        assert difference(whole.outputs[0].expectation, between.expectation) < ROUNDING
        for time in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite times"):
                first.forecast(time)
            with pytest.raises(ValueError, match="finite times"):
                extended(curved.data, output_times=[0.6, time])
        with pytest.raises(ValueError, match="forward in time"):
            first.forecast(0.2)
        local = curved.flow(whole.analyses[0].expectation, 0.6 - 0.4)
        assert difference(between.expectation, local + curved.noise_mean) < ROUNDING
        assert "ExtendedKalmanFilter" in repr(extended)
        assert extended.solver is None and extended.prior is curved.prior
        assert extended.evidence == {}

    def test_it_follows_lorenz_96_where_the_linearization_holds(self):
        """Forty variables, every other one observed at each step with unit
        error, and a little model error: the time-averaged error of the
        analysis is below the observation error, and the filter's own
        spread is of the size of its error. Measured over 80 cycles: an
        error of 0.35 and a spread of 0.37."""
        error, spread = lorenz_extended(model_error=0.05, cycles=80)
        assert error < 0.6
        assert 0.5 < spread / error < 2.0

    def test_with_no_model_error_it_loses_the_state_and_does_not_say_so(self):
        """The control, and what the linearization costs. With an exact
        model nothing feeds the covariance but the derivative, the spread
        the filter reports falls below its error, it trusts its forecast
        over the data, and the state is lost: an error above the
        observations' with a spread a fraction of it. Measured over 200
        cycles: an error of 2.2 and a spread of 0.25."""
        error, spread = lorenz_extended(model_error=None, cycles=200)
        assert error > 1.0
        assert spread < 0.4 * error


def lorenz_extended(*, model_error, cycles):
    """The extended filter on Lorenz-96, forty variables with every other
    one observed at each step with unit error: the time-averaged error of
    the analysis and the spread it reports, each a root mean square over
    the variables, after the first quarter of the record."""
    lorenz = Lorenz96(40)
    space, data_space = lorenz.state_space, EuclideanSpace(20)
    observe = LinearOperator.from_matrix(
        space, data_space, np.identity(40)[::2], form="components"
    )
    error = gi.GaussianMeasure.from_standard_deviation(data_space, 1.0)
    times = 0.05 * np.arange(1, cycles + 1)
    process_error = (
        None
        if model_error is None
        else gi.GaussianMeasure.from_standard_deviation(space, model_error)
    )
    problem = AssimilationProblem(
        lorenz,
        [(time, LinearForwardProblem(observe, error=error)) for time in times],
        process_error=process_error,
    )
    start = lorenz.propagator(10.0)(
        8.0 + 0.01 * np.random.default_rng(0).standard_normal(40)
    )
    prior = gi.GaussianMeasure.from_standard_deviation(space, 1.0, expectation=start)
    truth = problem.simulate(prior, rng=np.random.default_rng(1))
    result = ExtendedKalmanFilter(
        problem, prior, covariance=DenseCovariance(), **EXACT
    )(truth.data)
    burn = cycles // 4
    errors, spreads = [], []
    for analysis, state in zip(result.analyses[burn:], truth.states[burn:]):
        errors.append(np.linalg.norm(analysis.expectation - state) / np.sqrt(40))
        variance = np.trace(analysis.covariance.matrix(form="components")) / 40
        spreads.append(np.sqrt(variance))
    return float(np.mean(errors)), float(np.mean(spreads))


class TestTheLinearizedAnalysisIsAnInversion:
    """The extended filter's analysis is the linear Gaussian inversion of
    the observation linearized about the forecast's expectation: matrix-free
    by default, solved as the observation says, with an evidence when asked."""

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_the_default_is_the_recursion_to_the_solver_s_tolerance(
        self, curved, build
    ):
        """On dense Gram matrices in the state and the data, with nothing
        assembled and no solver given."""
        extended = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=build(), evidence=True
        )
        result = extended(curved.data[:2] if build is ExactCovariance else curved.data)
        laws, evidence = curved.by_hand()
        for analysis, (mean, covariance) in zip(result.analyses, laws):
            assert difference(analysis.expectation, mean) < 1e-6
            assert difference(component_covariance(analysis), covariance) < 1e-6
        if build is DenseCovariance:
            assert abs(result.log_evidence.value - evidence) < 1e-6 * abs(evidence)

    def test_an_analysis_does_not_cost_the_number_of_data(self):
        """Thirty readings of a state of twenty numbers and three hundred,
        on dense metrics and through an error that is not diagonal: the
        derivative of the observation and its adjoint are applied no more
        often for ten times the data."""
        spent = {}
        for count in (30, 300):
            setting = ManyData(count)
            space, data_space, read = setting.space, setting.data_space, setting.read
            # One tally for the derivative taken at each point.
            tallies = []

            def counted(x, setting=setting, tallies=tallies):
                jacobian = LinearOperator.from_matrix(
                    setting.space,
                    setting.data_space,
                    setting.read * (1.0 + 0.1 * x),
                    form="components",
                )
                operator, counts = setting.counted(jacobian)
                tallies.append(counts)
                return operator

            observation = Operator.from_callables(
                space,
                data_space,
                lambda x, read=read: read @ (x + 0.05 * x**2),
                derivative=counted,
            )
            problem = setting.problem(observation)
            datum = problem.simulate(setting.prior, rng=np.random.default_rng(1)).data[
                0
            ]
            for build in (ExactCovariance, DenseCovariance):
                del tallies[:]
                result = ExtendedKalmanFilter(
                    problem, setting.prior, covariance=build()
                )([datum])
                component_covariance(result.analyses[0])
                spent[count, build] = sum(
                    counts["value"] + counts["adjoint"] for counts in tallies
                )
        for build in (ExactCovariance, DenseCovariance):
            assert spent[30, build] > 0
            assert spent[300, build] <= 1.2 * spent[30, build]

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    @pytest.mark.parametrize("rtol", [1e-6, 1e-10])
    def test_it_is_held_to_the_tolerance_its_solver_is_given(self, curved, build, rtol):
        """Conjugate gradients at a stated tolerance, against the recursion
        by hand: to that tolerance times a factor of some hundreds, which
        the conditioning of the normal operator sets."""
        data = curved.data[:2] if build is ExactCovariance else curved.data
        result = ExtendedKalmanFilter(
            curved.problem,
            curved.prior,
            covariance=build(),
            solver=gi.CGSolver(rtol=rtol),
        )(data)
        laws, _ = curved.by_hand()
        for analysis, (mean, covariance) in zip(result.analyses, laws):
            assert difference(analysis.expectation, mean) < 1e3 * rtol
            assert difference(component_covariance(analysis), covariance) < 1e3 * rtol

    def test_a_stochastic_evidence_is_the_same_each_time_the_filter_is_called(
        self, curved
    ):
        evidence = {"method": "stochastic", "samples": 30}

        def build(**options):
            return ExtendedKalmanFilter(
                curved.problem,
                curved.prior,
                covariance=DenseCovariance(),
                evidence={**evidence, **options},
                **DIRECT,
            )

        extended = build(rng=np.random.default_rng(2))
        values = [extended(curved.data).log_evidence for _ in range(3)]
        assert values[0].standard_error > 0.0
        assert values[0].value == values[1].value == values[2].value
        again = build(rng=np.random.default_rng(2))(curved.data).log_evidence
        other = build(rng=np.random.default_rng(3))(curved.data).log_evidence
        assert again.value == values[0].value and other.value != values[0].value
        # With no generator the seed is fresh, and still one seed.
        fresh = build()
        assert fresh(curved.data).log_evidence.value == (
            fresh(curved.data).log_evidence.value
        )

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_operators_that_work_in_place_are_given_copies(self, curved, build):
        """An evolution and an observation that overwrite the vector they
        are given, and whose derivatives do the same to theirs: the run is
        the one of the operators that do not, and the prior is left as it
        was."""
        space, data_space = curved.space, curved.data_space

        def spoiled(function, jacobian, codomain):
            def value(x):
                image = np.array(function(x.copy()))
                x[...] = np.nan
                return image

            def linearize(x):
                point = x.copy()
                matrix = LinearOperator.from_matrix(
                    space, codomain, jacobian(point), form="components"
                )
                image = np.array(function(point))
                x[...] = np.nan
                return gi.Linearization(point, image, spoiling(matrix))

            return Operator.from_callables(space, codomain, value, linearize=linearize)

        def propagator(duration):
            return spoiled(
                lambda x: curved.flow(x, duration),
                lambda x: curved.flow_jacobian(x, duration),
                space,
            )

        problem = AssimilationProblem(
            AutonomousSystem(space, propagator=propagator),
            [
                (
                    time,
                    ForwardProblem(
                        spoiled(curved.observe, curved.observe_jacobian, data_space),
                        error=curved.error,
                    ),
                )
                for time in curved.times
            ],
            process_error=curved.noise,
            start=curved.start,
        )
        data = curved.data[:2] if build is ExactCovariance else curved.data
        prior = gaussian(space, curved.prior_covariance, curved.prior_mean)
        results = [
            ExtendedKalmanFilter(chosen, prior, covariance=build(), **DIRECT)(data)
            for chosen in (curved.problem, problem, problem)
        ]
        assert np.array_equal(prior.expectation, curved.prior_mean)
        for mine, theirs in zip(results[1].analyses, results[0].analyses):
            assert difference(mine.expectation, theirs.expectation) < 1e-10
            assert (
                difference(component_covariance(mine), component_covariance(theirs))
                < 1e-9
            )
        for mine, theirs in zip(results[2].analyses, results[1].analyses):
            assert np.array_equal(mine.expectation, theirs.expectation)

    def test_each_observation_s_solver_solves_its_linearized_analysis(self, curved):
        log, made = [], []

        class Recording(gi.CGSolver):
            def __init__(self, name):
                super().__init__(rtol=1e-13)
                self.name = name

            def _invert(self, operator):
                log.append((self.name, operator))
                return super()._invert(operator)

        def factory(normal):
            made.append(normal)
            return Recording("made")

        forward = curved.problem.forward_problems[0]
        problem = AssimilationProblem(
            curved.system,
            [(0.4, forward, Recording("own")), (0.9, forward), (1.1, forward, factory)],
            process_error=curved.noise,
            start=curved.start,
        )
        state = ExtendedKalmanFilter(
            problem,
            curved.prior,
            covariance=DenseCovariance(),
            solver=Recording("fallback"),
        ).start()
        for datum in curved.data:
            forecast = state.forecast(state.next_time)
            state.analyze(datum)
            # The operator inverted is that of the observation linearized
            # at the forecast's expectation.
            normal = log[-1][1]
            assert isinstance(normal, NormalOperator)
            assert np.allclose(
                normal.forward.matrix(form="components"),
                curved.observe_jacobian(forecast.expectation),
            )
        assert [name for name, _ in log] == ["own", "fallback", "made"]
        assert len(made) == 1 and made[0] is log[-1][1]
        laws, _ = curved.by_hand()
        for analysis, (mean, covariance) in zip(state.result().analyses, laws):
            assert difference(analysis.expectation, mean) < 1e-9
            assert difference(component_covariance(analysis), covariance) < 1e-9

    def test_the_state_space_equations_give_the_same_analysis(self, curved):
        wrapped = gi.ModelSpace(gi.CholeskySolver())
        result = ExtendedKalmanFilter(
            curved.problem,
            curved.prior,
            covariance=DenseCovariance(),
            solver=wrapped,
            evidence=True,
        )(curved.data)
        laws, evidence = curved.by_hand()
        for analysis, (mean, covariance) in zip(result.analyses, laws):
            assert difference(analysis.expectation, mean) < 1e-9
            assert difference(component_covariance(analysis), covariance) < 1e-9
        assert abs(result.log_evidence.value - evidence) < 1e-9 * abs(evidence)
        with pytest.raises(ValueError, match="DenseCovariance.. holds a matrix"):
            ExtendedKalmanFilter(
                curved.problem,
                curved.prior,
                covariance=ExactCovariance(),
                solver=wrapped,
            )(curved.data)

    def test_no_evidence_unless_it_is_asked_for(self, curved, monkeypatch):
        import pygeoinf.numerics.functional_calculus as calculus

        calls = []
        original = calculus.log_determinant

        def counted(operator, /, **options):
            calls.append(options)
            return original(operator, **options)

        monkeypatch.setattr(calculus, "log_determinant", counted)
        silent = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=DenseCovariance()
        )
        assert silent.evidence is None
        result = silent(curved.data)
        assert result.log_evidence is None and result.log_evidence_increments is None
        assert silent.start().log_evidence is None
        assert calls == []
        # Asked for with a stochastic determinant, it is an estimate with
        # its standard error, and the linearized model's evidence within it.
        options = {
            "method": "stochastic",
            "samples": 400,
            "rng": np.random.default_rng(5),
        }
        asked = ExtendedKalmanFilter(
            curved.problem,
            curved.prior,
            covariance=DenseCovariance(),
            evidence=options,
        )(curved.data)
        assert len(calls) == 3 and all(c["method"] == "stochastic" for c in calls)
        _, evidence = curved.by_hand()
        total = asked.log_evidence
        errors = [
            increment.standard_error for increment in asked.log_evidence_increments
        ]
        assert min(errors) > 0.0
        assert total.standard_error == pytest.approx(np.sqrt(np.sum(np.square(errors))))
        assert abs(total.value - evidence) < 4.0 * total.standard_error
        assert total.standard_error < 0.3

    @pytest.mark.parametrize("build", [ExactCovariance, DenseCovariance])
    def test_exact_data_are_taken_where_the_solver_can_invert(self, curved, build):
        """Two exact readings of three components: the analysis satisfies
        the linearized readings exactly and leaves them no variance. Four
        of them leave a singular system, which is not looked for: a solver
        that takes a pseudo-inverse conditions on all the state there is."""
        space = curved.space

        def reading(count):
            read = curved.read[:count]
            data_space = EuclideanSpace(count)
            return Operator.from_callables(
                space,
                data_space,
                lambda x: read @ (x + 0.5 * x**2),
                derivative=lambda x: LinearOperator.from_matrix(
                    space, data_space, read * (1.0 + x), form="components"
                ),
            )

        def run(count, solver, datum):
            problem = AssimilationProblem(
                curved.system,
                [(0.4, ForwardProblem(reading(count)), solver)],
                process_error=curved.noise,
                start=curved.start,
            )
            result = ExtendedKalmanFilter(problem, curved.prior, covariance=build())(
                [datum]
            )
            return result.forecasts[0], result.analyses[0]

        datum = np.array([0.7, -0.2])
        for solver, atol in ((gi.CholeskySolver(), 1e-10), (None, 1e-6)):
            forecast, analysis = run(2, solver, datum)
            ahead = forecast.expectation
            jacobian = curved.read[:2] * (1.0 + ahead)
            predicted = curved.read[:2] @ (ahead + 0.5 * ahead**2)
            moved = jacobian @ (analysis.expectation - ahead)
            assert np.allclose(moved, datum - predicted, atol=atol)
            left = jacobian @ component_covariance(analysis) @ jacobian.T
            assert np.abs(left).max() < atol
            assert np.abs(component_covariance(analysis)).max() > 1e-3
        with np.errstate(divide="ignore"):
            _, pinned = run(4, gi.EigenSolver(rtol=1e-10), np.zeros(4))
        assert np.all(np.isfinite(pinned.expectation))
        assert np.abs(component_covariance(pinned)).max() < 1e-9


class TestWhatTheExtendedFilterRefuses:
    def test_a_covariance_representation_is_required(self, curved):
        with pytest.raises(TypeError, match="no default") as refusal:
            ExtendedKalmanFilter(curved.problem, curved.prior, **EXACT)
        for name in ("ExactCovariance", "DenseCovariance", "LowRankCovariance"):
            assert name in str(refusal.value)
        with pytest.raises(TypeError, match="covariance representation"):
            ExtendedKalmanFilter(
                curved.problem, curved.prior, covariance="dense", **EXACT
            )

    def test_a_stationary_background_is_refused_on_a_nonlinear_evolution(self, curved):
        held = LowRankCovariance(curved.prior, rank=2, stationary=True)
        with pytest.raises(TypeError, match="stationary") as refusal:
            ExtendedKalmanFilter(curved.problem, curved.prior, covariance=held, **EXACT)
        assert "DenseCovariance" in str(refusal.value)
        # Without the claim the representation is taken.
        fixed = LowRankCovariance(curved.prior, rank=3, rng=np.random.default_rng(1))
        result = ExtendedKalmanFilter(
            curved.problem, curved.prior, covariance=fixed, **EXACT
        )(curved.data)
        laws, _ = curved.by_hand()
        assert difference(result.analyses[-1].expectation, laws[-1][0]) < 1e-8

    def test_a_stationary_background_needs_a_system_known_to_be_linear(self, record):
        """With no interval between observations there is nothing to ask a
        system that promises nothing, and the claim is refused; a system
        that promises linear propagators is taken at its word."""
        lorenz = Lorenz96(4)
        normal = gaussian(lorenz.state_space, np.identity(4))
        unobserved = AssimilationProblem(lorenz, [])
        assert unobserved.intervals == ()
        with pytest.raises(TypeError, match="stationary") as refusal:
            ExtendedKalmanFilter(
                unobserved,
                normal,
                covariance=LowRankCovariance(normal, rank=2, stationary=True),
                **EXACT,
            )
        assert "Lorenz96" in str(refusal.value)
        assert "LinearAutonomousSystem" in str(refusal.value)
        # Without the claim the same problem is forecast.
        plain = ExtendedKalmanFilter(
            unobserved, normal, covariance=LowRankCovariance(normal, rank=4), **EXACT
        )([], output_times=[0.05])
        assert plain.outputs[0].domain == lorenz.state_space
        # A linear system, as unobserved: its forecast is the Kalman filter's.
        space = record.space
        problem = AssimilationProblem(
            record.system, [], process_error=record.process_error, start=record.start
        )
        held = LowRankCovariance(record.stationary, rank=space.dim, stationary=True)
        mine = ExtendedKalmanFilter(problem, record.prior, covariance=held, **EXACT)(
            [], output_times=[1.0]
        )
        theirs = KalmanFilter(problem, record.prior, covariance=held, **EXACT)(
            [], output_times=[1.0]
        )
        assert apart(
            space, mine.outputs[0].expectation, theirs.outputs[0].expectation
        ) < (ROUNDING)
        assert (
            difference(
                mine.outputs[0].covariance.matrix(form="galerkin"),
                theirs.outputs[0].covariance.matrix(form="galerkin"),
            )
            < ROUNDING
        )

    def test_a_stationary_background_is_refused_at_an_interval_that_is_not_linear(
        self, record
    ):
        """A system that promises nothing, linear up to its one observation
        and not after it: the claim passes where the filter is built, on
        the interval there is to ask, and is refused at the forecast to an
        output time over the other."""
        space = record.space

        def propagator(t, s):
            if t <= 0.5:
                return record.propagator(t - s)
            return Operator.from_callables(space, space, np.tanh)

        system = DynamicalSystem(space, propagator=propagator)
        problem = AssimilationProblem(
            system,
            [record.observations[0]],
            process_error=record.process_error,
            start=record.start,
        )
        held = LowRankCovariance(record.stationary, rank=space.dim, stationary=True)
        extended = ExtendedKalmanFilter(problem, record.prior, covariance=held, **EXACT)
        data = [record.truth.data[0]]
        assert len(extended(data, output_times=[0.4]).outputs) == 1
        with pytest.raises(TypeError, match="stationary") as refusal:
            extended(data, output_times=[0.9])
        assert "from 0.5 to 0.9" in str(refusal.value)

    def test_an_evidence_of_exact_data_is_refused(self, curved):
        problem = AssimilationProblem(
            curved.system,
            [(0.4, ForwardProblem(curved.observation))],
            process_error=curved.noise,
            start=curved.start,
        )
        with pytest.raises(ValueError, match="observations .0. have no error"):
            ExtendedKalmanFilter(
                problem, curved.prior, covariance=DenseCovariance(), evidence=True
            )
        with pytest.raises(TypeError, match="evidence= is None or False"):
            ExtendedKalmanFilter(
                curved.problem,
                curved.prior,
                covariance=DenseCovariance(),
                evidence="yes",
            )

    def test_an_evolution_with_no_derivative_is_refused(self, curved):
        space = curved.space
        system = AutonomousSystem(
            space,
            propagator=lambda duration: Operator.from_callables(
                space, space, lambda x: curved.flow(x, duration)
            ),
        )
        problem = AssimilationProblem(
            system,
            [(0.5, ForwardProblem(curved.observation, error=curved.error))],
            process_error=curved.noise,
        )
        with pytest.raises(TypeError, match="no derivative") as refusal:
            ExtendedKalmanFilter(
                problem, curved.prior, covariance=DenseCovariance(), **EXACT
            )
        assert "EnsembleKalmanFilter" in str(refusal.value)

    def test_an_observation_with_no_derivative_is_refused(self, curved):
        blind = Operator.from_callables(curved.space, curved.data_space, curved.observe)
        problem = AssimilationProblem(
            curved.system,
            [(0.5, ForwardProblem(blind, error=curved.error))],
            process_error=curved.noise,
        )
        with pytest.raises(TypeError, match="Observation 0 carries no derivative"):
            ExtendedKalmanFilter(
                problem, curved.prior, covariance=DenseCovariance(), **EXACT
            )

    def test_a_system_known_only_through_draws_is_refused(self, curved):
        system = StochasticSystem(
            curved.space, sample=lambda t, s, state, rng: curved.flow(state, t - s)
        )
        problem = AssimilationProblem(
            system, [(0.5, ForwardProblem(curved.observation, error=curved.error))]
        )
        with pytest.raises(TypeError, match="only draws"):
            ExtendedKalmanFilter(
                problem, curved.prior, covariance=DenseCovariance(), **EXACT
            )

    def test_measures_that_are_not_gaussian_are_refused(self, curved):
        space, data_space = curved.space, curved.data_space
        build = dict(covariance=DenseCovariance())
        with pytest.raises(TypeError, match="GaussianMeasure"):
            ExtendedKalmanFilter(
                curved.problem,
                curved.prior.push_forward(curved.propagator(0.1)),
                **build,
            )
        with pytest.raises(ValueError, match="state space"):
            ExtendedKalmanFilter(curved.problem, curved.error, **build)
        with_set = AssimilationProblem(
            curved.system,
            [
                (
                    0.5,
                    ForwardProblem(
                        curved.observation, error=Ball(data_space, radius=1.0)
                    ),
                )
            ],
            process_error=curved.noise,
        )
        with pytest.raises(TypeError, match="set-valued"):
            ExtendedKalmanFilter(with_set, curved.prior, **build)
        bounded = AssimilationProblem(
            curved.system,
            [(0.5, ForwardProblem(curved.observation, error=curved.error))],
            process_error=Ball(space, radius=1.0),
        )
        with pytest.raises(TypeError, match="Gaussian measure"):
            ExtendedKalmanFilter(bounded, curved.prior, **build)
        unforced = AssimilationProblem(
            AdditiveDrivenSystem(curved.system),
            [(0.5, ForwardProblem(curved.observation, error=curved.error))],
        )
        with pytest.raises(ValueError, match="process_error"):
            ExtendedKalmanFilter(unforced, curved.prior, **build)
