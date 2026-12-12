"""The damped diffusion and the damped wave, on a circle.

Each model gives three things in closed form, mode by mode: a propagator, the
law of the noise over an interval, and a stationary measure. Each is held
here to a second route that does not use the formula: the matrix exponential
computed by scipy, the stochastic equation integrated with fine steps, the
Lyapunov equation, the sampling package's Ornstein-Uhlenbeck flow, and, for
the weak-constraint posterior of a wave observed at points, the Kalman
recursion on matrices. The wave runs on one space for both fields and on a
pair of different Sobolev orders, where the metrics of the two differ and an
off-diagonal block's adjoint carries their ratio.

The equations are written with the library's Laplacian, the positive one,
and the last class holds each formula as written to what the propagators do.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm

import pygeoinf as gi
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AssimilationProblem,
    DampedAdvection,
    DampedDiffusion,
    DampedWave,
    LinearAutonomousSystem,
)
from pygeoinf.inference import LinearForwardProblem
from pygeoinf.sampling import PriorOU, State, Target
from pygeoinf.symmetric_space import circle, torus
from pygeoinf.testing import (
    check_measure,
    check_operator,
    check_propagator,
    check_stationary_measure,
)

from .conftest import joblib_cloudpickle
from .test_assimilation import component_covariance, filter_reference

POINTS = 24
TIMES = [0.0, 0.2, 0.5, 1.3]


def smooth(eigenvalues):
    """A noise spectrum that decays like the eigenvalue to the power -2."""
    return 0.5 * (1.0 + 0.25**2 * eigenvalues) ** -2.0


def white(eigenvalues):
    """Forcing white in space: the identity covariance, per unit time."""
    return np.ones_like(eigenvalues)


def coefficient(space, index):
    """A spectral coefficient of a field, as the pair a covariance is read
    with: the basis vector's squared norm, and the basis vector."""
    basis = space.basis_vector(int(index))
    return space.inner_product(basis, basis), basis


def coefficient_covariance(measure, first, second):
    """``Cov(c_i, c_j)`` for two coefficients of a Gaussian's draws, each
    given as ``(squared norm, vector)`` with the basis vector embedded in the
    measure's domain.

    Read through the covariance operator and the inner product: the pairing
    of a draw with a basis vector is the coefficient times the metric there.
    """
    (norm_i, vector_i), (norm_j, vector_j) = first, second
    return measure.directional_covariance(vector_i, vector_j) / (norm_i * norm_j)


def runge_kutta(rate, start, duration, steps=400):
    """``dy/dt = rate(y)`` from *start* over *duration*, by the classical
    fourth-order rule with fine steps."""
    y, h = np.array(start, dtype=float), duration / steps
    for _ in range(steps):
        k1 = rate(y)
        k2 = rate(y + 0.5 * h * k1)
        k3 = rate(y + 0.5 * h * k2)
        k4 = rate(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


# --------------------------------------------------------------------------- #
#                                The diffusion                                #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def diffusion():
    space = circle.Sobolev(POINTS, 1.0, 0.4)
    return DampedDiffusion(space, damping=0.5, diffusivity=0.05, noise=smooth)


class TestDampedDiffusion:
    def test_the_propagator_composes_exactly(self, diffusion, rng):
        report = check_propagator(
            diffusion, TIMES, rng=rng, measure=diffusion.stationary_measure
        )
        assert report.worst < 1e-13
        assert (
            check_operator(
                diffusion.propagator(0.3), rng=rng, measure=diffusion.stationary_measure
            ).worst
            < 1e-12
        )

    def test_each_mode_decays_at_its_own_rate(self, diffusion):
        space = diffusion.state_space
        rates = 0.5 + 0.05 * space.laplacian_eigenvalues
        assert np.allclose(diffusion.decay_rates, rates)
        propagator = diffusion.propagator(0.7)
        for index in (0, 3, POINTS - 1):
            basis = space.basis_vector(index)
            assert np.allclose(
                space.to_components(propagator(basis)),
                np.exp(-0.7 * rates[index]) * space.to_components(basis),
                atol=1e-14,
            )

    def test_the_stationary_measure_is_invariant(self, diffusion, rng):
        problem = diffusion.assimilation_problem([])
        stationary = diffusion.stationary_measure
        report = check_stationary_measure(problem, stationary, 1.1, 0.4, rng=rng)
        assert report.worst < 1e-13
        # Mode by mode, by hand: what is left of the variance plus what the
        # interval adds is the variance.
        rates, noise = diffusion.decay_rates, diffusion.noise_spectrum
        variance = noise / (2.0 * rates)
        carried = np.exp(-2.0 * rates * 0.7) * variance
        added = noise * (1.0 - np.exp(-2.0 * rates * 0.7)) / (2.0 * rates)
        forecast = problem.forecast(stationary, 1.1, 0.4)
        assert np.allclose(forecast.covariance.eigenvalues, carried + added, rtol=1e-13)
        assert np.allclose(carried + added, variance, rtol=1e-13)
        # The forecast stays an invariant measure of the space, with its
        # factor and precision, and so draws as cheaply as the one it was.
        assert forecast.covariance_factor is not None and forecast.precision is not None

    def test_another_model_s_stationary_measure_is_not_invariant(self, diffusion, rng):
        other = DampedDiffusion(
            diffusion.state_space, damping=0.8, diffusivity=0.05, noise=smooth
        )
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(
                diffusion.assimilation_problem([]),
                other.stationary_measure,
                1.1,
                0.4,
                rng=rng,
            )

    @pytest.mark.parametrize("cut", [1e-2, 1e-4, 1e-6, 1e-8])
    def test_a_stationary_measure_with_its_short_scales_cut_off_is_caught(self, cut):
        """A measure that is the stationary one on its own support and has
        no variance elsewhere: the forecast puts the interval noise there."""
        space = circle.Sobolev(64, 1.0, 0.1)
        model = DampedDiffusion(
            space,
            damping=0.5,
            diffusivity=0.05,
            noise=lambda eigenvalues: np.exp(-(0.2**2) * eigenvalues),
        )
        problem = model.assimilation_problem([])
        variances = model.noise_spectrum / (2.0 * model.decay_rates)
        kept = variances > cut * variances.max()
        assert 16 < np.count_nonzero(kept) < 40
        cut_off = space.invariant_measure(np.where(kept, variances, 0.0), unsafe=True)
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(
                problem, cut_off, 0.7, 0.0, rng=np.random.default_rng(0)
            )
        # Probed with its own draws it would pass: they have nothing where
        # it is wrong, which is why the check does not probe with them.
        report = check_stationary_measure(
            problem, cut_off, 0.7, 0.0, rng=np.random.default_rng(0), measure=cut_off
        )
        assert report.worst < 1e-13
        # And the true one passes on the probes that caught the other.
        report = check_stationary_measure(
            problem, model.stationary_measure, 0.7, 0.0, rng=np.random.default_rng(0)
        )
        assert report.worst < 1e-13

    def test_the_interval_noise_is_the_variance_equation_integrated(self, diffusion):
        """The variance of a mode's coefficient obeys ``dP/dt = -2 a P + s``
        from zero, ``s`` the forcing's variance on the coefficient."""
        space = diffusion.state_space
        noise = diffusion.interval_noise(0.9)
        for index in (0, 1, 6, POINTS - 1):
            rate = diffusion.decay_rates[index]
            forcing = diffusion.noise_spectrum[index] / space.metric_values[index]
            integrated = runge_kutta(lambda p: -2.0 * rate * p + forcing, [0.0], 0.9)
            mode = coefficient(space, index)
            library = coefficient_covariance(noise, mode, mode)
            assert library == pytest.approx(integrated[0], rel=1e-8)

    @pytest.mark.parametrize("duration", [1e-8, 1e-14])
    def test_a_short_interval_adds_the_forcing_s_variance_times_its_length(
        self, diffusion, duration
    ):
        """To leading order, with nothing yet decayed. One less the
        exponential of so small a number would have lost it to rounding."""
        added = diffusion.interval_noise(duration).covariance.eigenvalues
        assert np.allclose(
            added, diffusion.noise_spectrum * duration, rtol=1e-6, atol=0.0
        )
        naive = (1.0 - np.exp(-2.0 * diffusion.decay_rates * 1e-14)) / (
            2.0 * diffusion.decay_rates
        )
        assert not np.allclose(naive, 1e-14, rtol=1e-6, atol=0.0)

    def test_the_interval_noise_is_the_equation_simulated(self, diffusion, rng):
        """The stochastic equation itself, by Euler-Maruyama with fine steps,
        on a few modes: the spread of what the forcing alone leaves after the
        interval, against the interval noise's declared variance."""
        space = diffusion.state_space
        modes = np.array([0, 2, 7, 15])
        rates = diffusion.decay_rates[modes]
        forcing = diffusion.noise_spectrum[modes] / space.metric_values[modes]
        paths, steps, duration = 4000, 400, 0.9
        h = duration / steps
        state = np.zeros((paths, modes.size))
        for _ in range(steps):
            kicks = rng.standard_normal(state.shape) * np.sqrt(forcing * h)
            state = state - rates * state * h + kicks
        noise = diffusion.interval_noise(duration)
        for column, index in enumerate(modes):
            mode = coefficient(space, index)
            declared = coefficient_covariance(noise, mode, mode)
            observed = state[:, column].var()
            # A sample variance of n draws is good to sqrt(2 / n); the scheme
            # itself is biased by a few times rate * h.
            assert observed == pytest.approx(declared, rel=6.0 * np.sqrt(2.0 / paths))
        # The control: over half the interval the variance is not this one.
        short = diffusion.interval_noise(0.5 * duration)
        mode = coefficient(space, 0)
        declared = coefficient_covariance(short, mode, mode)
        assert state[:, 0].var() != pytest.approx(declared, rel=0.3)

    def test_its_draws_have_the_declared_moments(self, diffusion, rng):
        check_measure(diffusion.interval_noise(0.6), rng=rng, samples=3000, rtol=0.12)
        check_measure(diffusion.stationary_measure, rng=rng, samples=3000, rtol=0.12)

    def test_no_time_adds_no_noise_and_a_long_time_all_of_it(self, diffusion, rng):
        probe = diffusion.stationary_measure.sample(rng=rng)
        space = diffusion.state_space
        assert space.norm(diffusion.interval_noise(0.0).covariance(probe)) == 0.0
        late = diffusion.interval_noise(200.0).covariance(probe)
        settled = diffusion.stationary_measure.covariance(probe)
        assert space.norm(space.subtract(late, settled)) < 1e-12 * space.norm(settled)

    def test_the_assimilation_problem_carries_the_interval_noise(self, diffusion, rng):
        problem = diffusion.assimilation_problem([], start=0.5)
        assert isinstance(problem, AssimilationProblem) and problem.start == 0.5
        assert problem.system is diffusion and problem.is_driven
        probe = diffusion.stationary_measure.sample(rng=rng)
        space = diffusion.state_space
        ours = problem.process_error(1.2, 0.5).covariance(probe)
        theirs = diffusion.interval_noise(0.7).covariance(probe)
        assert space.norm(space.subtract(ours, theirs)) < 1e-14 * space.norm(theirs)

    def test_it_runs_forward_only(self, diffusion):
        with pytest.raises(ValueError, match="forward only"):
            diffusion.propagator(-0.1)
        with pytest.raises(ValueError, match="forward only"):
            diffusion.propagator(0.1, 0.3)
        with pytest.raises(ValueError, match="forward only"):
            diffusion.interval_noise(-0.1)


class TestTheDiffusionAgainstTheOrnsteinUhlenbeckFlow:
    """With no diffusivity, unit damping and forcing of twice a covariance
    ``K``, the model is the process ``du = -u dt + sqrt(2) K^1/2 dW`` that
    the sampling package's exact flow steps."""

    @pytest.fixture(scope="class")
    def pair(self):
        space = circle.Sobolev(POINTS, 1.0, 0.4)
        reference = space.sobolev_measure(2.0, 0.3, amplitude=0.7)
        spectrum = reference.covariance.eigenvalues

        def twice(eigenvalues):
            return 2.0 * 0.7**2 * (1.0 + 0.3**2 * eigenvalues) ** -2.0

        model = DampedDiffusion(space, damping=1.0, diffusivity=0.0, noise=twice)
        assert np.allclose(model.noise_spectrum, 2.0 * spectrum, rtol=1e-13)
        return model, reference, PriorOU(Target.from_reference(reference))

    def test_the_stationary_measure_is_the_flow_s_reference(self, pair, rng):
        model, reference, _ = pair
        space = model.state_space
        probe = reference.sample(rng=rng)
        ours = model.stationary_measure.covariance(probe)
        theirs = reference.covariance(probe)
        assert space.norm(space.subtract(ours, theirs)) < 1e-13 * space.norm(theirs)

    def test_one_step_is_the_propagator_plus_the_interval_noise(self, pair, rng):
        """The flow's step from a state, less its step from zero with the
        same draw, is the propagator; its step from zero is a draw of the
        interval noise, with covariance ``sin^2(angle) K``."""
        model, reference, flow = pair
        space, time = model.state_space, 0.37
        start = reference.sample(rng=rng)
        moved, _ = flow.apply(State(start), time, rng=np.random.default_rng(8))
        kicked, _ = flow.apply(State(space.zero()), time, rng=np.random.default_rng(8))
        carried = space.subtract(moved.position, kicked.position)
        expected = model.propagator(time)(start)
        assert space.norm(space.subtract(carried, expected)) < 1e-13 * space.norm(
            expected
        )

        probe = reference.sample(rng=rng)
        ours = model.interval_noise(time).covariance(probe)
        theirs = space.scale(np.sin(flow.angle(time)) ** 2, reference.covariance(probe))
        assert space.norm(space.subtract(ours, theirs)) < 1e-13 * space.norm(theirs)

    def test_the_flow_s_kicks_are_draws_of_the_interval_noise(self, pair, rng):
        """The flow's own draws, held to the model's declared covariance."""
        model, _, flow = pair
        space, time = model.state_space, 0.37
        noise = model.interval_noise(time)

        def kick(generator):
            return flow.apply(State(space.zero()), time, rng=generator)[0].position

        stepped = gi.GaussianMeasure(space, covariance=noise.covariance, sample=kick)
        check_measure(stepped, rng=rng, samples=3000, rtol=0.12)
        # The control: the same kicks are not draws over twice the time.
        longer = gi.GaussianMeasure(
            space, covariance=model.interval_noise(2.0 * time).covariance, sample=kick
        )
        with pytest.raises(AssertionError, match="sample covariance"):
            check_measure(longer, rng=rng, samples=3000, rtol=0.12)

    def test_with_diffusivity_the_two_part_company(self, pair, rng):
        model, reference, flow = pair
        space = model.state_space
        diffusing = DampedDiffusion(
            space, damping=1.0, diffusivity=0.05, noise=lambda lam: 2.0 * smooth(lam)
        )
        start = reference.sample(rng=rng)
        moved, _ = flow.apply(State(start), 0.37, rng=np.random.default_rng(8))
        kicked, _ = flow.apply(State(space.zero()), 0.37, rng=np.random.default_rng(8))
        carried = space.subtract(moved.position, kicked.position)
        expected = diffusing.propagator(0.37)(start)
        assert space.norm(space.subtract(carried, expected)) > 1e-3 * space.norm(
            expected
        )


class TestTheSpectrumOfTheForcing:
    """A spectrum is a function of the Laplacian eigenvalue or the array of
    its values on the space's own, and is taken as it is given."""

    def test_a_tabulated_spectrum_is_the_function_it_tabulates(self, rng):
        space = circle.Sobolev(POINTS, 1.0, 0.4)
        table = smooth(space.laplacian_eigenvalues)
        options = dict(damping=0.5, diffusivity=0.05)
        for build in (
            lambda noise: DampedDiffusion(space, noise=noise, **options),
            lambda noise: DampedAdvection(space, velocity=0.7, noise=noise, **options),
        ):
            function, tabulated = build(smooth), build(table)
            assert np.array_equal(tabulated.noise_spectrum, function.noise_spectrum)
            # A list of the same values is the same spectrum.
            assert np.array_equal(build(list(table)).noise_spectrum, table)
            probe = function.stationary_measure.sample(rng=rng)
            assert np.array_equal(
                tabulated.propagator(0.37)(probe), function.propagator(0.37)(probe)
            )
            for measure in (
                lambda model: model.interval_noise(0.37),
                lambda model: model.stationary_measure,
            ):
                assert np.array_equal(
                    measure(tabulated).covariance.eigenvalues,
                    measure(function).covariance.eigenvalues,
                )
        # The array given is not the array held.
        model = DampedDiffusion(space, noise=table, **options)
        table[:] = 0.0
        assert np.all(model.noise_spectrum > 0.0)

    @pytest.mark.parametrize("kind", ["one space", "two orders"])
    def test_a_tabulated_spectrum_of_a_wave_is_on_the_velocity_space(self, kind, rng):
        function = make_wave(kind)
        table = smooth(function.velocity_space.laplacian_eigenvalues)
        tabulated = make_wave(kind, noise=table)
        assert np.array_equal(tabulated.noise_spectrum, function.noise_spectrum)
        assert np.array_equal(
            tabulated.mode_propagators(0.37), function.mode_propagators(0.37)
        )
        for index in (0, 3, POINTS - 1):
            for measure in (
                lambda model: model.interval_noise(0.37),
                lambda model: model.stationary_measure,
            ):
                assert np.array_equal(
                    mode_covariance(tabulated, measure(tabulated), index),
                    mode_covariance(function, measure(function), index),
                )

    def test_a_table_that_is_not_a_spectrum_is_refused(self):
        space = circle.Lebesgue(POINTS)
        table = smooth(space.laplacian_eigenvalues)
        options = dict(damping=0.5, diffusivity=0.1)
        with pytest.raises(ValueError, match="has shape .* one value for each"):
            DampedDiffusion(space, noise=table[:-1], **options)
        with pytest.raises(ValueError, match="one value for each"):
            DampedDiffusion(space, noise=np.tile(table, (2, 1)), **options)
        with pytest.raises(ValueError, match="one value for each"):
            DampedDiffusion(space, noise=1.0, **options)
        for bad in (-1.0, np.nan, np.inf):
            spoiled = table.copy()
            spoiled[5] = bad
            with pytest.raises(ValueError, match="finite and non-negative"):
                DampedDiffusion(space, noise=spoiled, **options)
            with pytest.raises(ValueError, match="finite and non-negative"):
                make_wave("two orders", noise=spoiled)
        with pytest.raises(TypeError, match="not real numbers"):
            DampedDiffusion(space, noise="white", **options)
        with pytest.raises(ValueError, match="one value for each"):
            make_wave("one space", noise=table[:-1])

    def test_advection_refuses_a_table_that_parts_a_cosine_from_its_sine(self, rng):
        """Advection turns the cosine and the sine of a wavenumber into one
        another, so the forcing of the pair is one number. A table that
        gives them two is refused by name; the same table is a spectrum the
        diffusion takes, and one that gives each pair one value, in any
        order of the pairs, is taken by both."""
        space = circle.Sobolev(POINTS, 1.0, 0.4)
        options = dict(damping=0.5, diffusivity=0.05)
        uneven = smooth(space.laplacian_eigenvalues)
        sines = np.flatnonzero(space.phases == 1)
        uneven[sines[2]] *= 0.25
        with pytest.raises(ValueError, match="cosine and the sine") as refusal:
            DampedAdvection(space, velocity=0.7, noise=uneven, **options)
        assert "one number" in str(refusal.value)
        DampedDiffusion(space, noise=uneven, **options)
        # A table that is no function of the eigenvalue, and even on pairs:
        # the stationary identity holds of it.
        even = uneven.copy()
        wavevectors = space.wavevectors[:, sines]
        cosines = np.asarray(space.component_of(wavevectors, phase=0), dtype=int)
        factors = rng.uniform(0.5, 2.0, sines.size)
        even[sines] = factors * smooth(space.laplacian_eigenvalues)[sines]
        even[cosines] = even[sines]
        model = DampedAdvection(space, velocity=0.7, noise=even, **options)
        report = check_stationary_measure(
            model.assimilation_problem([]), model.stationary_measure, 0.6, 0.1, rng=rng
        )
        assert report.worst < 1e-12

    def test_what_is_not_a_function_or_an_array_of_real_numbers_is_refused(self):
        space = circle.Lebesgue(POINTS)
        options = dict(damping=0.5, diffusivity=0.1)
        table = smooth(space.laplacian_eigenvalues)
        stationary = DampedDiffusion(space, noise=smooth, **options).stationary_measure
        refused = [
            None,
            "white",
            [str(value) for value in table],
            table > 0.5,
            table.astype(complex),
            stationary,
            stationary.covariance,
            gi.LinearOperator.identity(space),
            lambda eigenvalues: eigenvalues > 1.0,
            lambda eigenvalues: None,
        ]
        for noise in refused:
            with pytest.raises(TypeError, match="noise spectrum is a function"):
                DampedDiffusion(space, noise=noise, **options)
            with pytest.raises(TypeError, match="noise spectrum is a function"):
                DampedAdvection(space, velocity=0.3, noise=noise, **options)
            with pytest.raises(TypeError, match="noise spectrum is a function"):
                make_wave("one space", noise=noise)
        # Whole numbers are numbers.
        whole = np.ones(POINTS, dtype=int)
        assert np.array_equal(
            DampedDiffusion(space, noise=whole, **options).noise_spectrum, whole
        )

    @pytest.mark.parametrize("given", ["function", "table"])
    def test_a_spectrum_that_is_not_trace_class_is_accepted_without_comment(
        self, given, rng
    ):
        """Forcing white in space on a torus, with and without diffusivity,
        and on the two spaces of a wave: no stationary covariance here is
        trace class, and the model is built as asked, with no error and no
        warning. It is the one place a white covariance is put on a function
        space, to state that the library leaves the judgment to the user."""
        space = torus.Lebesgue((8, 8))

        def spectrum(on):
            return white if given == "function" else white(on.laplacian_eigenvalues)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            flat = DampedDiffusion(
                space, damping=0.5, diffusivity=0.0, noise=spectrum(space)
            )
            diffusing = DampedDiffusion(
                space, damping=0.5, diffusivity=0.05, noise=spectrum(space)
            )
            wave = make_wave("two orders", noise=spectrum(circle.Lebesgue(POINTS)))
            measures = [
                model.stationary_measure for model in (flat, diffusing, wave)
            ] + [model.interval_noise(0.3) for model in (flat, diffusing, wave)]
        assert all(measure.can_sample for measure in measures)
        # They are the models the formulas give: every mode with the
        # forcing's own variance over twice its decay rate.
        assert np.allclose(flat.stationary_measure.covariance.eigenvalues, 1.0)
        assert np.allclose(
            diffusing.stationary_measure.covariance.eigenvalues,
            1.0 / (2.0 * (0.5 + 0.05 * space.laplacian_eigenvalues)),
        )
        for model in (flat, diffusing, wave):
            report = check_stationary_measure(
                model.assimilation_problem([]),
                model.stationary_measure,
                0.6,
                0.1,
                rng=rng,
            )
            assert report.worst < 1e-12

    def test_white_forcing_is_accepted_on_a_sphere(self):
        pytest.importorskip("pyshtools")
        from pygeoinf.symmetric_space import sphere

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = DampedDiffusion(
                sphere.Lebesgue(6), damping=0.5, diffusivity=0.05, noise=white
            )
        assert np.allclose(model.noise_spectrum, 1.0)


class TestWhatTheDiffusionRefuses:
    def test_a_mode_that_does_not_decay_is_refused(self):
        space = circle.Lebesgue(POINTS)
        with pytest.raises(ValueError, match="random walk"):
            DampedDiffusion(space, damping=0.0, diffusivity=0.1, noise=smooth)
        with pytest.raises(ValueError, match="random walk"):
            DampedDiffusion(space, damping=-0.2, diffusivity=1.0, noise=smooth)
        with pytest.raises(ValueError, match="backward heat equation"):
            DampedDiffusion(space, damping=0.5, diffusivity=-0.1, noise=smooth)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_a_coefficient_that_is_not_a_finite_number_is_refused(self, bad):
        """By name, where the model is built, for every coefficient of
        every model."""
        space = circle.Lebesgue(POINTS)
        for name in ("damping", "diffusivity"):
            options = {"damping": 0.5, "diffusivity": 0.1, name: bad}
            with pytest.raises(ValueError, match=f"The {name} is .* finite number"):
                DampedDiffusion(space, noise=smooth, **options)
            with pytest.raises(ValueError, match=f"The {name} is .* finite number"):
                DampedAdvection(space, velocity=0.3, noise=smooth, **options)
        with pytest.raises(ValueError, match="The velocity is .* finite number"):
            DampedAdvection(space, velocity=bad, damping=0.5, noise=smooth)
        for name, said in (
            ("damping", "damping"),
            ("wave_speed", "wave speed"),
            ("mass", "mass"),
        ):
            with pytest.raises(ValueError, match=f"The {said} is .* finite number"):
                make_wave("one space", **{name: bad})

    def test_a_noise_that_is_not_a_spectrum_is_refused(self):
        space = circle.Lebesgue(POINTS)
        with pytest.raises(ValueError, match="non-negative"):
            DampedDiffusion(
                space, damping=0.5, diffusivity=0.1, noise=lambda lam: 1.0 - lam
            )
        with pytest.raises(ValueError, match="returned shape .* one value for each"):
            DampedDiffusion(
                space, damping=0.5, diffusivity=0.1, noise=lambda lam: np.ones(3)
            )

    def test_a_space_with_no_laplacian_is_refused(self):
        with pytest.raises(TypeError, match="symmetric space"):
            DampedDiffusion(
                EuclideanSpace(4), damping=0.5, diffusivity=0.1, noise=smooth
            )


# --------------------------------------------------------------------------- #
#                                   The wave                                  #
# --------------------------------------------------------------------------- #

DAMPING, SPEED, MASS = 0.6, 0.8, 0.5


def make_wave(kind, points=POINTS, **changes):
    """A damped wave on one space for both fields, or on a displacement
    space one Sobolev order above the velocity's."""
    displacement = circle.Sobolev(points, 2.0, 0.4)
    velocity = None if kind == "one space" else displacement.with_order(1.0)
    options = dict(damping=DAMPING, wave_speed=SPEED, mass=MASS, noise=smooth)
    options.update(changes)
    return DampedWave(displacement, velocity_space=velocity, **options)


@pytest.fixture(scope="module", params=["one space", "two orders"])
def wave(request):
    return make_wave(request.param)


def mode_generator(model, index):
    """The matrix of one mode's oscillator."""
    return np.array([[0.0, 1.0], [-model.squared_frequencies[index], -model.damping]])


def mode_vectors(model, index):
    """The two coefficients of a mode, displacement then velocity, each as
    ``(squared norm, vector)`` with the basis vector embedded in the state
    space."""
    spaces = (model.displacement_space, model.velocity_space)
    found = []
    for position, space in enumerate(spaces):
        norm, basis = coefficient(space, index)
        embedded = tuple(
            basis if other == position else spaces[other].zero() for other in range(2)
        )
        found.append((norm, embedded))
    return found


def mode_covariance(model, measure, index):
    """The covariance of one mode's two coefficients under a measure."""
    vectors = mode_vectors(model, index)
    return np.array(
        [[coefficient_covariance(measure, a, b) for b in vectors] for a in vectors]
    )


class TestDampedWave:
    def test_the_state_is_displacement_and_velocity(self, wave):
        space = wave.state_space
        assert space.labels == ("displacement", "velocity")
        assert space.subspace("displacement") == wave.displacement_space
        assert space.subspace("velocity") == wave.velocity_space
        assert wave.is_autonomous
        assert isinstance(wave, LinearAutonomousSystem)
        assert np.allclose(
            wave.squared_frequencies,
            MASS + SPEED**2 * wave.displacement_space.laplacian_eigenvalues,
        )
        assert (wave.damping, wave.wave_speed, wave.mass) == (DAMPING, SPEED, MASS)

    def test_the_propagator_composes_exactly(self, wave, rng):
        report = check_propagator(wave, TIMES, rng=rng, measure=wave.stationary_measure)
        assert report.worst < 1e-12

    def test_the_propagator_s_adjoint_is_taken_in_the_two_metrics(self, wave, rng):
        report = check_operator(
            wave.propagator(0.7), rng=rng, measure=wave.stationary_measure
        )
        assert report.worst < 1e-12

    @pytest.mark.parametrize("damping", [0.6, 2.0 * np.sqrt(MASS), 9.0])
    def test_each_mode_s_propagator_is_the_matrix_exponential(self, damping):
        """Underdamped throughout; critically damped on the constant mode;
        and overdamped on the low modes with the high ones still oscillating."""
        model = make_wave("one space", damping=damping)
        ours = model.mode_propagators(0.83)
        discriminant = 0.25 * damping**2 - model.squared_frequencies
        if damping == 9.0:
            assert np.any(discriminant > 0.0) and np.any(discriminant < 0.0)
        for index in range(POINTS):
            assert np.allclose(
                ours[index], expm(0.83 * mode_generator(model, index)), atol=1e-13
            )

    def test_a_strongly_overdamped_mode_does_not_overflow(self):
        """``cosh`` of the hyperbolic angle alone would: the two decaying
        exponentials do not."""
        model = make_wave("one space", damping=400.0)
        long = model.mode_propagators(10.0)
        assert np.all(np.isfinite(long))
        half = model.mode_propagators(5.0)
        assert np.allclose(long, half @ half, rtol=1e-10, atol=1e-300)
        assert np.allclose(model.mode_propagators(0.0), np.identity(2))

    def test_the_operator_acts_mode_by_mode(self, wave, rng):
        """The assembled block operator against the matrices it was built
        from, on the coefficients of a state."""
        spaces = (wave.displacement_space, wave.velocity_space)
        state = wave.stationary_measure.sample(rng=rng)
        before = np.stack(
            [space.to_components(field) for space, field in zip(spaces, state)], axis=1
        )
        moved = wave.propagator(0.7)(state)
        after = np.stack(
            [space.to_components(field) for space, field in zip(spaces, moved)], axis=1
        )
        expected = np.einsum("kij,kj->ki", wave.mode_propagators(0.7), before)
        assert np.allclose(after, expected, atol=1e-13)

    def test_the_operator_survives_pickling(self, wave, rng):
        """As a worker process receives it."""
        pickle = joblib_cloudpickle()
        propagator = wave.propagator(0.7)
        restored = pickle.loads(pickle.dumps(propagator))
        assert type(restored) is type(propagator)
        space = wave.state_space
        state = wave.stationary_measure.sample(rng=rng)
        for image in (propagator, propagator.adjoint):
            other = restored if image is propagator else restored.adjoint
            assert space.norm(space.subtract(image(state), other(state))) == 0.0

    def test_the_stationary_measure_is_invariant(self, wave, rng):
        problem = wave.assimilation_problem([])
        report = check_stationary_measure(
            problem, wave.stationary_measure, 1.1, 0.4, rng=rng
        )
        assert report.worst < 1e-12

    def test_another_model_s_stationary_measure_is_not_invariant(self, wave, rng):
        other = DampedWave(
            wave.displacement_space,
            velocity_space=wave.velocity_space,
            damping=DAMPING,
            wave_speed=SPEED,
            mass=2.0 * MASS,
            noise=smooth,
        )
        with pytest.raises(AssertionError, match="covariance is unchanged"):
            check_stationary_measure(
                wave.assimilation_problem([]),
                other.stationary_measure,
                1.1,
                0.4,
                rng=rng,
            )

    def test_the_stationary_covariance_solves_the_lyapunov_equation(self, wave):
        """``M S + S M^T + diag(0, s) == 0`` on each mode, with ``s`` the
        forcing's variance on the velocity coefficient: the operator's
        eigenvalue over the velocity space's metric."""
        stationary = wave.stationary_measure
        metric = wave.velocity_space.metric_values
        for index in (0, 1, 8, POINTS - 1):
            covariance = mode_covariance(wave, stationary, index)
            generator = mode_generator(wave, index)
            forcing = np.diag([0.0, wave.noise_spectrum[index] / metric[index]])
            residual = generator @ covariance + covariance @ generator.T + forcing
            assert np.abs(residual).max() < 1e-13 * np.abs(forcing).max()
            # Equipartition: potential and kinetic energy agree in the mean,
            # and displacement and velocity are uncorrelated.
            assert wave.squared_frequencies[index] * covariance[0, 0] == pytest.approx(
                covariance[1, 1], rel=1e-12
            )
            assert covariance[0, 1] == 0.0

    def test_the_interval_noise_is_the_covariance_equation_integrated(self, wave):
        """``dP/dt = M P + P M^T + diag(0, s)`` from zero, with fine steps."""
        duration = 0.9
        noise = wave.interval_noise(duration)
        metric = wave.velocity_space.metric_values
        for index in (0, 1, 8, POINTS - 1):
            generator = mode_generator(wave, index)
            forcing = np.diag([0.0, wave.noise_spectrum[index] / metric[index]])

            def rate(flat, generator=generator, forcing=forcing):
                p = flat.reshape(2, 2)
                return (generator @ p + p @ generator.T + forcing).ravel()

            integrated = runge_kutta(rate, np.zeros(4), duration, steps=2000).reshape(
                2, 2
            )
            library = mode_covariance(wave, noise, index)
            assert np.allclose(
                library, integrated, rtol=1e-7, atol=1e-9 * integrated[1, 1]
            )
            # Forced through the velocity, the two are correlated.
            assert library[0, 1] > 0.0

    def test_the_interval_noise_is_the_equation_simulated(self, wave, rng):
        """The oscillator itself under white forcing, by Euler-Maruyama with
        fine steps: the sample covariance of where it ends from rest."""
        duration, paths, steps = 0.9, 4000, 600
        h = duration / steps
        noise = wave.interval_noise(duration)
        metric = wave.velocity_space.metric_values
        for index in (0, 5):
            frequency = wave.squared_frequencies[index]
            forcing = wave.noise_spectrum[index] / metric[index]
            u, v = np.zeros(paths), np.zeros(paths)
            for _ in range(steps):
                kicks = rng.standard_normal(paths) * np.sqrt(forcing * h)
                u, v = u + v * h, v - (frequency * u + wave.damping * v) * h + kicks
            observed = np.cov(np.stack([u, v]))
            declared = mode_covariance(wave, noise, index)
            scale = np.sqrt(np.outer(np.diag(declared), np.diag(declared)))
            assert np.abs(observed - declared).max() < 0.12 * scale.max()
            assert np.all(np.abs(observed - declared) < 0.12 * scale)

    def test_its_draws_have_the_declared_moments(self, wave, rng):
        space = wave.state_space
        check_measure(
            wave.interval_noise(0.6), rng=rng, samples=3000, rtol=0.12, directions=6
        )
        check_measure(wave.stationary_measure, rng=rng, samples=3000, rtol=0.12)
        # Across the two fields as well, where the cross-covariance is: the
        # first probes above are all of the displacement.
        noise = wave.interval_noise(0.6)
        draws = noise.samples(3000, rng=rng)
        for index in (0, 3):
            vectors = mode_vectors(wave, index)
            pairings = np.array(
                [
                    [space.inner_product(x, embedded) for _, embedded in vectors]
                    for x in draws
                ]
            )
            norms = np.array([norm for norm, _ in vectors])
            observed = np.cov((pairings / norms).T)
            declared = mode_covariance(wave, noise, index)
            scale = np.sqrt(np.outer(np.diag(declared), np.diag(declared)))
            assert np.all(np.abs(observed - declared) < 0.12 * scale)

    def test_no_time_adds_no_noise_and_a_long_time_all_of_it(self, wave, rng):
        space = wave.state_space
        probe = wave.stationary_measure.sample(rng=rng)
        settled = wave.stationary_measure.covariance(probe)
        nothing = wave.interval_noise(0.0).covariance(probe)
        assert space.norm(nothing) < 1e-14 * space.norm(settled)
        late = wave.interval_noise(400.0).covariance(probe)
        assert space.norm(space.subtract(late, settled)) < 1e-12 * space.norm(settled)

    def test_a_short_interval_still_gives_a_covariance(self, wave, rng):
        """Over a short time the displacement's variance is smaller than the
        velocity's by the square of the time; the factor keeps both."""
        for duration in (1e-6, 1e-10):
            noise = wave.interval_noise(duration)
            space = wave.state_space
            for _ in range(5):
                probe = wave.stationary_measure.sample(rng=rng)
                assert noise.directional_variance(probe) > 0.0
                image = noise.covariance(probe)
                root = noise.covariance_factor(noise.covariance_factor.adjoint(probe))
                assert space.norm(space.subtract(image, root)) <= 1e-13 * space.norm(
                    image
                )
            # Mode by mode, the leading terms of the integral: the velocity
            # is kicked, and the displacement follows.
            forcing = wave.noise_spectrum / wave.velocity_space.metric_values
            for index in (0, 5, POINTS - 1):
                expected = forcing[index] * np.array(
                    [
                        [duration**3 / 3.0, duration**2 / 2.0],
                        [duration**2 / 2.0, duration],
                    ]
                )
                assert np.allclose(
                    mode_covariance(wave, noise, index), expected, rtol=1e-4, atol=0.0
                )

    @pytest.mark.parametrize(
        "regime", ["underdamped", "critical", "near critical", "overdamped"]
    )
    def test_the_interval_noise_is_the_forcing_integral_over_any_interval(self, regime):
        """``s int_0^tau r(t) r(t)^T dt``, with ``r`` the mode's response to
        a kick of its velocity, by a composite Gauss-Legendre rule on matrix
        exponentials: from an interval of 1e-8, where the displacement's
        variance is twenty-four orders below the stationary one, to one of
        a hundred, where it is the stationary one."""
        changes = {
            "underdamped": dict(),
            # A quarter of the squared damping is the constant mode's
            # squared frequency, exactly; then within rounding of it.
            "critical": dict(damping=2.0, mass=1.0),
            "near critical": dict(damping=2.0 * (1.0 + 1e-9), mass=1.0),
            "overdamped": dict(damping=25.0),
        }[regime]
        model = make_wave("two orders", **changes)
        discriminant = 0.25 * model.damping**2 - model.squared_frequencies
        if regime == "underdamped":
            assert np.all(discriminant < 0.0)
        elif regime == "critical":
            assert discriminant[0] == 0.0 and np.all(discriminant[1:] < 0.0)
        elif regime == "near critical":
            assert 0.0 < discriminant[0] < 1e-8
        else:
            assert np.all(discriminant > 0.0)
        forcing = model.noise_spectrum / model.velocity_space.metric_values
        nodes, weights = np.polynomial.legendre.leggauss(8)

        def integral(index, duration):
            # Panels over which the mode's fastest rate turns it through
            # no more than a radian.
            generator = mode_generator(model, index)
            fastest = np.abs(np.linalg.eigvals(generator)).max()
            edges = np.linspace(
                0.0, duration, 1 + max(1, int(np.ceil(fastest * duration)))
            )
            widths = np.diff(edges)
            times = (edges[:-1, None] + 0.5 * (nodes + 1.0) * widths[:, None]).ravel()
            response = expm(times[:, None, None] * generator)[:, :, 1]
            return forcing[index] * np.einsum(
                "n,ni,nj->ij",
                (0.5 * weights * widths[:, None]).ravel(),
                response,
                response,
            )

        for duration in (1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2):
            noise = model.interval_noise(duration)
            for index in (0, 3, POINTS - 1):
                library = mode_covariance(model, noise, index)
                expected = integral(index, duration)
                scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
                assert np.all(np.abs(library - expected) < 1e-10 * scale)
        # The control: the stationary covariance less what the propagator
        # leaves of it is the same matrix, and as a difference of floating
        # point numbers it has lost the displacement's variance long before.
        duration, index = 1e-6, 3
        flow = model.mode_propagators(duration)[index]
        settled = mode_covariance(model, model.stationary_measure, index)
        difference = settled - flow @ settled @ flow.T
        expected = integral(index, duration)
        assert abs(difference[0, 0] - expected[0, 0]) > 1e-3 * expected[0, 0]

    def test_it_runs_forward_only(self, wave):
        with pytest.raises(ValueError, match="forward only"):
            wave.propagator(-0.1)
        with pytest.raises(ValueError, match="forward only"):
            wave.interval_noise(-0.1)
        with pytest.raises(ValueError, match="forward only"):
            wave.mode_propagators(-0.1)


class TestWhatTheWaveRefuses:
    def test_no_restoring_force_on_the_constant_mode(self):
        with pytest.raises(ValueError, match="nothing restores it") as refusal:
            make_wave("one space", mass=0.0)
        assert "eigenvalue 0 " in str(refusal.value)
        assert "positive mass" in str(refusal.value)
        with pytest.raises(ValueError, match="nothing restores it"):
            make_wave("two orders", mass=-0.1)
        # And whatever the forcing puts on that mode: none at all is refused
        # too, the mode being unstable with or without it.
        with pytest.raises(ValueError, match="nothing restores it"):
            make_wave(
                "one space", mass=0.0, noise=lambda lam: lam * (1.0 + lam) ** -4.0
            )

    def test_no_friction(self):
        with pytest.raises(ValueError, match="positive damping"):
            make_wave("one space", damping=0.0)
        with pytest.raises(ValueError, match="non-negative"):
            make_wave("one space", wave_speed=-1.0)

    def test_spaces_that_hold_different_fields(self):
        with pytest.raises(ValueError, match="same fields"):
            DampedWave(
                circle.Sobolev(POINTS, 2.0, 0.4),
                velocity_space=circle.Sobolev(POINTS + 2, 1.0, 0.4),
                damping=DAMPING,
                wave_speed=SPEED,
                mass=MASS,
                noise=smooth,
            )
        with pytest.raises(TypeError, match="symmetric space"):
            DampedWave(
                EuclideanSpace(4),
                damping=DAMPING,
                wave_speed=SPEED,
                mass=MASS,
                noise=smooth,
            )
        with pytest.raises(TypeError, match="velocity space"):
            DampedWave(
                circle.Sobolev(POINTS, 2.0, 0.4),
                velocity_space=EuclideanSpace(POINTS),
                damping=DAMPING,
                wave_speed=SPEED,
                mass=MASS,
                noise=smooth,
            )


def spaces_for_the_formulas():
    """A circle whose metric weights the wavenumbers and, where pyshtools
    is installed, a sphere."""
    found = [pytest.param(lambda: circle.Sobolev(POINTS, 2.0, 0.4), id="circle")]

    def on_a_sphere():
        pytest.importorskip("pyshtools")
        from pygeoinf.symmetric_space import sphere

        return sphere.Sobolev(5, 2.0, 0.4)

    return [*found, pytest.param(on_a_sphere, id="sphere")]


class TestTheFormulasAreInTheLibrarysConvention:
    """The Laplacian is the positive one. Each model's equation is read as
    it is written, with a space's ``laplacian_eigenvalues`` for the
    Laplacian, and the rates and frequencies it gives are those the
    propagator has; read with the other sign they are not."""

    DAMPING, DIFFUSIVITY, DURATION = 0.5, 0.05, 0.7

    def test_the_eigenvalues_are_those_of_minus_the_second_derivative(self):
        """On a circle, where a second derivative can be taken another way,
        through numpy's transform of the grid values."""
        space = circle.Sobolev(POINTS, 1.0, 0.4)
        eigenvalues = space.laplacian_eigenvalues
        assert np.all(eigenvalues >= 0.0) and eigenvalues[0] == 0.0
        wavenumbers = 2.0 * np.pi * np.fft.fftfreq(POINTS, d=space.lengths[0] / POINTS)
        for index in range(space.dim):
            basis = space.basis_vector(index)
            second = np.fft.ifft(-(wavenumbers**2) * np.fft.fft(basis)).real
            assert np.allclose(-second, eigenvalues[index] * basis, atol=1e-9)
            assert np.allclose(
                space.laplacian(basis), eigenvalues[index] * basis, atol=1e-9
            )

    def test_on_a_sphere_they_are_the_degree_times_the_next(self):
        pytest.importorskip("pyshtools")
        from pygeoinf.symmetric_space import sphere

        space = sphere.Lebesgue(5)
        degrees = np.arange(6)
        assert np.allclose(
            np.unique(np.round(space.laplacian_eigenvalues, 9)),
            degrees * (degrees + 1.0),
        )

    @pytest.mark.parametrize("build", spaces_for_the_formulas())
    def test_a_diffusion_s_mode_decays_at_damping_plus_diffusivity_times_lambda(
        self, build
    ):
        """``du = -(damping + diffusivity * Laplacian) u dt``: the factor
        the propagator puts on a basis function is the exponential of minus
        that rate times the elapsed time."""
        space = build()
        model = DampedDiffusion(
            space, damping=self.DAMPING, diffusivity=self.DIFFUSIVITY, noise=smooth
        )
        eigenvalues = space.laplacian_eigenvalues
        assert np.all(eigenvalues >= 0.0)
        written = self.DAMPING + self.DIFFUSIVITY * eigenvalues
        other_sign = self.DAMPING - self.DIFFUSIVITY * eigenvalues
        propagator = model.propagator(self.DURATION)
        measured = np.empty(space.dim)
        for index in range(space.dim):
            basis = space.basis_vector(index)
            factor = space.inner_product(propagator(basis), basis) / (
                space.squared_norm(basis)
            )
            measured[index] = -np.log(factor) / self.DURATION
        assert np.allclose(measured, written, rtol=1e-12)
        assert np.allclose(model.decay_rates, written, rtol=1e-14)
        # Every mode but the constant one decays faster than the damping
        # alone, which the other sign would have slower.
        assert np.all(measured[eigenvalues > 0.0] > self.DAMPING)
        assert not np.allclose(measured, other_sign, rtol=1e-3)

    def test_a_positive_velocity_carries_a_field_toward_increasing_coordinate(self):
        """With no diffusivity a shift by whole grid spacings is a roll of
        the grid values, toward higher indices for a positive velocity, and
        the other way for a negative one."""
        space = circle.Lebesgue(21)
        spacing = space.lengths[0] / 21
        field = np.exp(-0.5 * ((np.arange(21) - 6.0) / 1.5) ** 2)
        for velocity, shift in ((0.7, 2), (-0.7, -2)):
            model = DampedAdvection(space, velocity=velocity, damping=0.3, noise=smooth)
            duration = 2.0 * spacing / 0.7
            carried = model.propagator(duration)(field)
            expected = np.exp(-0.3 * duration) * np.roll(field, shift)
            assert np.linalg.norm(carried - expected) < 1e-11 * np.linalg.norm(field)
            assert int(np.argmax(carried)) == 6 + shift
            # The adjoint carries it back.
            back = model.propagator(duration).adjoint(carried)
            assert int(np.argmax(back)) == 6

    def test_an_advected_mode_decays_at_the_same_rate(self):
        """``du = -(velocity * d/dx + damping + diffusivity * Laplacian) u
        dt``: transport turns a cosine and its sine into one another and
        changes the length of neither, so what the propagator takes off the
        norm of a basis function is the diffusion's decay."""
        space = circle.Sobolev(POINTS, 1.0, 0.4)
        model = DampedAdvection(
            space,
            velocity=0.7,
            damping=self.DAMPING,
            diffusivity=self.DIFFUSIVITY,
            noise=smooth,
        )
        eigenvalues = space.laplacian_eigenvalues
        written = self.DAMPING + self.DIFFUSIVITY * eigenvalues
        propagator = model.propagator(self.DURATION)
        measured = np.array(
            [
                -np.log(
                    space.norm(propagator(space.basis_vector(index)))
                    / space.norm(space.basis_vector(index))
                )
                / self.DURATION
                for index in range(space.dim)
            ]
        )
        assert np.allclose(measured, written, rtol=1e-12)
        assert not np.allclose(
            measured, self.DAMPING - self.DIFFUSIVITY * eigenvalues, rtol=1e-3
        )

    @pytest.mark.parametrize("build", spaces_for_the_formulas())
    def test_a_wave_s_mode_oscillates_at_mass_plus_speed_squared_times_lambda(
        self, build
    ):
        """``u_tt + damping * u_t + (mass + wave_speed^2 * Laplacian) u =
        0``: what the propagator does to a mode's displacement and velocity
        is the exponential of that oscillator's matrix, computed by scipy."""
        space = build()
        model = DampedWave(
            space, damping=DAMPING, wave_speed=SPEED, mass=MASS, noise=smooth
        )
        eigenvalues = space.laplacian_eigenvalues
        assert np.all(eigenvalues >= 0.0)
        written = MASS + SPEED**2 * eigenvalues
        assert np.allclose(model.squared_frequencies, written, rtol=1e-14)
        propagator = model.propagator(self.DURATION)
        ours = model.mode_propagators(self.DURATION)
        indices = np.unique(np.linspace(0, space.dim - 1, 12).astype(int))
        differs = False
        for index in indices:
            generator = np.array([[0.0, 1.0], [-written[index], -DAMPING]])
            expected = expm(self.DURATION * generator)
            assert np.allclose(ours[index], expected, atol=1e-12)
            # And through the operator itself: a unit displacement and a
            # unit velocity on the mode, carried and read back.
            basis = space.basis_vector(int(index))
            for column, start in enumerate(
                [(basis, space.zero()), (space.zero(), basis)]
            ):
                carried = propagator(start)
                read = [space.to_components(part)[index] for part in carried]
                assert np.allclose(read, expected[:, column], atol=1e-12)
            reversed_sign = np.array(
                [[0.0, 1.0], [-(MASS - SPEED**2 * eigenvalues[index]), -DAMPING]]
            )
            differs = differs or not np.allclose(
                ours[index], expm(self.DURATION * reversed_sign), atol=1e-3
            )
        assert differs


class TestTheWeakConstraintPosteriorOfAWave:
    """A wave observed at points, three times: the posterior of the initial
    state and the three interval noises from the library's estimator, against
    the Kalman recursion on the matrices of the same problem."""

    @pytest.fixture(scope="class", params=["one space", "two orders"])
    def record(self, request):
        rng = np.random.default_rng(31)
        model = make_wave(request.param, points=12)
        points = [0.4, 2.1, 3.9, 5.5]
        data_space = EuclideanSpace(len(points))
        evaluate = model.displacement_space.point_evaluation_operator(points)
        observe = evaluate @ model.state_space.projection("displacement")
        error = gi.GaussianMeasure.from_standard_deviation(data_space, 0.05)
        times = (0.3, 0.8, 1.0)
        problem = model.assimilation_problem(
            [(time, LinearForwardProblem(observe, error=error)) for time in times]
        )
        prior = model.stationary_measure
        truth = problem.simulate(prior, rng=rng)
        return model, problem, prior, truth, observe

    def test_it_is_the_sequential_answer(self, record):
        model, problem, prior, truth, observe = record
        batch = problem.batch_problem(constraint="weak")
        assert isinstance(batch, LinearForwardProblem)
        assert batch.model_space.dim == 4 * model.state_space.dim
        inversion = gi.LinearGaussianInversion(
            batch,
            problem.batch_prior(prior, constraint="weak"),
            solver=gi.CholeskySolver(),
        )
        posterior = inversion(truth.data)

        space = model.state_space
        matrix = observe.matrix(form="components")
        cycles = [
            (
                model.propagator(t, s).matrix(form="components"),
                component_covariance(model.interval_noise(t - s)),
                matrix,
                0.05**2 * np.identity(4),
                data,
            )
            for (t, s), data in zip(problem.intervals, truth.data)
        ]
        mean, covariance, log_evidence = filter_reference(
            np.zeros(space.dim), component_covariance(prior), cycles
        )
        trajectory = problem.trajectory_operator(constraint="weak")
        last = posterior.push_forward(trajectory.codomain.projection(2) @ trajectory)
        scale = np.abs(mean).max()
        assert np.allclose(
            space.to_components(last.expectation), mean, atol=1e-9 * scale
        )
        assert np.allclose(
            component_covariance(last), covariance, atol=1e-9 * np.abs(covariance).max()
        )
        assert inversion.log_evidence(truth.data).value == pytest.approx(
            log_evidence, abs=1e-7
        )

    def test_the_data_draw_the_posterior_toward_the_truth(self, record):
        """What the data buy: at the observed points and the last time the
        posterior mean is within a few error bars of the truth, and far
        closer than the prior's spread."""
        model, problem, prior, truth, observe = record
        inversion = gi.LinearGaussianInversion(
            problem.batch_problem(constraint="weak"),
            problem.batch_prior(prior, constraint="weak"),
            solver=gi.CholeskySolver(),
        )
        trajectory = problem.trajectory_operator(constraint="weak")
        read = observe @ trajectory.codomain.projection(2) @ trajectory
        seen = inversion(truth.data).push_forward(read)
        actual = observe(truth.states[2])
        spread = np.sqrt(np.diag(seen.covariance.matrix(form="components")))
        before = np.sqrt(
            np.diag(prior.push_forward(observe).covariance.matrix(form="components"))
        )
        assert np.all(np.abs(seen.expectation - actual) < 5.0 * spread)
        assert np.all(spread < 0.5 * before)
