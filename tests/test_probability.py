"""Measures: sampling, moments, pushforward, and the white-noise correction."""

import warnings

import numpy as np
import pytest

from pygeoinf.algebra.operators import AffineOperator, LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.probability import (
    GaussianMeasure,
    ProbabilityMeasure,
    PushForwardMeasure,
)
from pygeoinf.testing import check_measure, check_traits
from pygeoinf.traits import Traits

from .conftest import make_dense_metric_space, make_weighted_space, spd_matrix
from .doubles import OpaqueSpace, StrictSpace

SAMPLES = 30000


def spd(rng, n):
    return spd_matrix(rng, n)


class TestConstruction:
    def test_a_factor_gives_a_covariance_with_traits_for_free(self, rng):
        """L L* is recognized as positive semidefinite by the palindrome rule."""
        X, Y = EuclideanSpace(3), EuclideanSpace(5)
        factor = LinearOperator.from_matrix(
            X, Y, rng.normal(size=(5, 3)), form="components"
        )
        mu = GaussianMeasure(Y, covariance_factor=factor)
        assert Traits.SELF_ADJOINT & mu.covariance.traits
        assert Traits.POSITIVE_SEMIDEFINITE & mu.covariance.traits

    def test_an_invertible_factor_gives_definiteness(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 2.0)
        assert Traits.POSITIVE_DEFINITE & mu.covariance.traits

    def test_an_unstructured_covariance_is_refused(self, rng):
        X = EuclideanSpace(4)
        unstructured = LinearOperator.from_matrix(X, X, spd(rng, 4), form="components")
        with pytest.raises(ValueError, match="must claim"):
            GaussianMeasure(X, covariance=unstructured)

    def test_the_message_points_at_the_remedy(self, rng):
        X = EuclideanSpace(4)
        unstructured = LinearOperator.from_matrix(X, X, spd(rng, 4), form="components")
        with pytest.raises(ValueError, match="check_traits"):
            GaussianMeasure(X, covariance=unstructured)

    def test_something_must_be_supplied(self):
        with pytest.raises(ValueError, match="needs a covariance"):
            GaussianMeasure(EuclideanSpace(3))

    def test_a_covariance_on_the_wrong_space_is_refused(self, rng):
        X, Y = EuclideanSpace(3), EuclideanSpace(4)
        wrong = LinearOperator.from_matrix(
            Y, Y, spd(rng, 4), traits=Traits.POSITIVE_SEMIDEFINITE, form="components"
        )
        with pytest.raises(ValueError, match="operator on"):
            GaussianMeasure(X, covariance=wrong)

    @pytest.mark.parametrize(
        "build",
        [lambda: EuclideanSpace(3), make_weighted_space, make_dense_metric_space],
    )
    def test_a_component_covariance_matrix_round_trips(self, build, rng):
        """The Galerkin matrix of a component-form covariance is ``G C_c``.

        Only a non-diagonal Gram tells this apart from ``C_c G``: on a
        diagonal metric the two agree, which is why the transposed form here
        went unnoticed. The input must be a genuine component matrix, so it is
        built as ``G^-1 S`` from a symmetric ``S``.
        """
        X = build()
        galerkin = spd(rng, X.dim)
        components = np.column_stack([X.solve_gram(c) for c in galerkin.T])

        mu = GaussianMeasure.from_covariance_matrix(X, components, form="components")

        assert mu.covariance.matrix(form="components") == pytest.approx(components)
        assert mu.covariance.matrix(form="galerkin") == pytest.approx(galerkin)

    @pytest.mark.parametrize(
        "build",
        [lambda: EuclideanSpace(3), make_weighted_space, make_dense_metric_space],
    )
    def test_the_normalizing_constant_uses_the_component_determinant(self, build, rng):
        """``det C_c``, not ``det(G C_c)``: the metric's own determinant is not
        part of the measure, and the density is with respect to the space's
        volume measure."""
        X = build()
        galerkin = spd(rng, X.dim)
        components = np.column_stack([X.solve_gram(c) for c in galerkin.T])
        mu = GaussianMeasure.from_covariance_matrix(X, components, form="components")

        _, logdet = np.linalg.slogdet(components)
        expected = -0.5 * X.dim * np.log(2.0 * np.pi) - 0.5 * logdet
        assert mu.log_normalizing_constant() == pytest.approx(expected)

    @pytest.mark.parametrize(
        "build",
        [lambda: EuclideanSpace(3), make_weighted_space, make_dense_metric_space],
    )
    def test_a_covariance_matrix_brings_its_precision(self, build, rng):
        """The inverse factor comes with the covariance matrix; without it
        every measure built this way would have no density.

        The closed form carries the metric twice: the precision's component
        matrix is ``C_c^-1``, so the factor's is ``R^-1 G`` and not ``R^-1``.
        """
        X = build()
        galerkin = spd(rng, X.dim)
        mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")
        components = np.column_stack([X.solve_gram(c) for c in galerkin.T])

        assert mu.precision is not None
        assert mu.precision.matrix(form="components") == pytest.approx(
            np.linalg.inv(components)
        )
        x = X.random(rng=rng)
        coordinates = X.to_components(x)
        expected = (
            coordinates @ X.gram_matrix() @ np.linalg.inv(components) @ coordinates
        )
        assert mu.mahalanobis_squared(x) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "build",
        [lambda: EuclideanSpace(4), make_weighted_space, make_dense_metric_space],
    )
    def test_a_singular_covariance_is_accepted(self, build, rng):
        """A covariance is positive *semi*definite, and the Cholesky route
        refuses every degenerate one; an eigendecomposition accepts them, and
        the measure is still samplable, and still has no
        density, which is the truth about a degenerate Gaussian."""
        X = build()
        rotation, _ = np.linalg.qr(rng.standard_normal((X.dim, X.dim)))
        spectrum = np.zeros(X.dim)
        spectrum[: X.dim - 2] = np.arange(1, X.dim - 1, dtype=float)
        galerkin = rotation @ np.diag(spectrum) @ rotation.T

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")

        assert mu.covariance.matrix(form="galerkin") == pytest.approx(
            galerkin, abs=1e-12
        )
        assert mu.can_sample
        assert mu.precision is None
        with pytest.raises(NotImplementedError, match="no precision"):
            mu.mahalanobis_squared(X.random(rng=rng))

    def test_a_slightly_negative_eigenvalue_is_clipped_with_a_warning(self, rng):
        """What a semidefinite matrix assembled in floating point looks like.

        The negative eigenvalues sit well above the rounding of the rotation
        (about 1e-16, whose sign is the platform's), so that they are negative
        on every LAPACK, and well inside the clipping tolerance."""
        X = make_dense_metric_space(5)
        rotation, _ = np.linalg.qr(rng.standard_normal((5, 5)))
        spectrum = np.array([3.0, 2.0, 1.0, -1e-12, -2e-12])
        galerkin = rotation @ np.diag(spectrum) @ rotation.T

        with pytest.warns(UserWarning, match="small negative eigenvalues"):
            mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")
        assert mu.covariance.matrix(form="galerkin") == pytest.approx(
            galerkin, abs=1e-11
        )

    def test_a_genuinely_indefinite_matrix_is_still_refused(self, rng):
        X = make_weighted_space()
        rotation, _ = np.linalg.qr(rng.standard_normal((X.dim, X.dim)))
        spectrum = np.ones(X.dim)
        spectrum[-1] = -1.0
        galerkin = rotation @ np.diag(spectrum) @ rotation.T

        with pytest.raises(ValueError, match="not positive"):
            GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")

    def test_the_singular_sample_stays_in_the_range(self, rng):
        """The check that the accepted factor is the right one: every draw
        lies in the covariance's range, and the sample covariance of the
        components is ``G^-1 C_gal G^-1``."""
        X = make_dense_metric_space(4)
        gram = X.gram_matrix()
        rotation, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        galerkin = rotation @ np.diag([4.0, 2.0, 0.0, 0.0]) @ rotation.T

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")

        draws = np.array([X.to_components(mu.sample(rng=rng)) for _ in range(4000)])
        inverse = np.linalg.inv(gram)
        expected = inverse @ galerkin @ inverse
        # Six standard errors of a covariance entry at this many draws: the
        # factor's eigenvector signs differ between LAPACK builds, so one
        # seed is a different realization on another platform.
        tolerance = 6.0 * np.sqrt(2.0 / len(draws)) * np.abs(expected).max()
        assert np.cov(draws.T) == pytest.approx(expected, abs=tolerance)
        # every draw is in the range: the two null directions carry nothing.
        # The residue is the square root of eigh's own error on a zero
        # eigenvalue, so 1e-16 in the spectrum is 1e-8 in the factor.
        null = rotation[:, 2:]
        assert np.max(np.abs(draws @ gram @ null)) < 1e-6

    def test_the_normalizing_constant_is_exact_for_a_diagonal_covariance(self):
        """The diagonal route is taken before any retraiting, so it stays exact."""
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 2.0)
        expected = -0.5 * X.dim * np.log(2.0 * np.pi) - X.dim * np.log(2.0)
        assert mu.log_normalizing_constant() == pytest.approx(expected)


class TestMomentsMatchSamples:
    @pytest.mark.parametrize(
        "build",
        [lambda: EuclideanSpace(4), make_weighted_space, make_dense_metric_space],
    )
    def test_isotropic(self, build, rng):
        mu = GaussianMeasure.from_standard_deviation(build(), 1.5)
        check_measure(mu, rng=rng, samples=SAMPLES)

    def test_with_a_nontrivial_factor(self, rng):
        X = make_weighted_space()
        E = EuclideanSpace(X.dim)
        factor = LinearOperator.from_matrix(
            E, X, rng.normal(size=(X.dim, X.dim)), form="components"
        )
        mu = GaussianMeasure(X, covariance_factor=factor)
        check_measure(mu, rng=rng, samples=SAMPLES)

    def test_with_a_nonzero_mean(self, rng):
        X = make_weighted_space()
        mean = X.random(rng=rng)
        mu = GaussianMeasure.from_standard_deviation(X, 1.2, expectation=mean)
        check_measure(mu, rng=rng, samples=SAMPLES)

    def test_from_a_covariance_matrix(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, X.dim), form="galerkin")
        check_measure(mu, rng=rng, samples=SAMPLES)

    def test_from_samples(self, rng):
        """The empirical construction is coordinate-free."""
        X = make_weighted_space()
        source = GaussianMeasure.from_standard_deviation(X, 2.0)
        draws = source.samples(4000, rng=rng)
        mu = GaussianMeasure.from_samples(X, draws)

        assert X.norm(X.subtract(mu.expectation, X.sample_expectation(draws))) < 1e-10
        for i in range(X.dim):
            u = X.basis_vector(i)
            empirical = np.mean(
                [X.inner_product(X.subtract(x, mu.expectation), u) ** 2 for x in draws]
            )
            assert X.inner_product(mu.covariance(u), u) == pytest.approx(
                empirical, rel=1e-3
            )

    def test_from_samples_needs_two(self, rng):
        X = EuclideanSpace(3)
        with pytest.raises(ValueError, match="two samples"):
            GaussianMeasure.from_samples(X, [X.random(rng=rng)])


class TestWhiteNoiseCorrection:
    """White noise drawn in the space's own inner product, at the point where
    it actually bites: sampling."""

    def test_isotropic_covariance_is_the_identity_on_the_space(self, rng):
        """sigma^2 I on the space, not sigma^2 G in components."""
        X = make_weighted_space()
        sigma = 1.5
        mu = GaussianMeasure.from_standard_deviation(X, sigma)
        draws = mu.samples(SAMPLES, rng=rng)

        for i in range(X.dim):
            u = X.basis_vector(i)
            empirical = np.mean([X.inner_product(x, u) ** 2 for x in draws])
            # Identity covariance means E[(X,u)^2] == sigma^2 (u,u) ...
            assert empirical == pytest.approx(
                sigma**2 * X.inner_product(u, u), rel=0.08
            )
            # ... and NOT sigma^2 (u,u)^2, which is what a component-space draw
            # would give. On this space the two differ by the metric value.
            wrong = sigma**2 * X.inner_product(u, u) ** 2
            if not np.isclose(X.inner_product(u, u), 1.0):
                assert not np.isclose(empirical, wrong, rtol=0.2)

    def test_the_check_catches_a_component_space_draw(self, rng):
        X = make_weighted_space()

        class ComponentNoiseMeasure(GaussianMeasure):
            def sample(self, *, rng=None):
                rng = np.random.default_rng() if rng is None else rng
                return X.from_components(rng.standard_normal(X.dim))

        mu = ComponentNoiseMeasure(X, covariance=LinearOperator.identity(X))
        with pytest.raises(AssertionError, match="sample covariance"):
            check_measure(mu, rng=rng, samples=8000)


class TestPushForward:
    def test_a_linear_map_keeps_it_gaussian(self, rng):
        X, Y = make_weighted_space(), EuclideanSpace(3)
        A = LinearOperator.from_matrix(
            X, Y, rng.normal(size=(3, X.dim)), form="components"
        )
        mu = GaussianMeasure.from_standard_deviation(X, 1.3)
        nu = A @ mu
        assert isinstance(nu, GaussianMeasure)
        check_measure(nu, rng=rng, samples=SAMPLES)

    def test_the_pushforward_covariance_is_recognized_as_semidefinite(self, rng):
        """A C A*, with nothing asserted."""
        X, Y = make_weighted_space(), EuclideanSpace(3)
        A = LinearOperator.from_matrix(
            X, Y, rng.normal(size=(3, X.dim)), form="components"
        )
        nu = A @ GaussianMeasure.from_standard_deviation(X, 1.3)
        assert Traits.POSITIVE_SEMIDEFINITE & nu.covariance.traits
        check_traits(nu.covariance, rng=rng)

    def test_an_affine_map_shifts_the_mean(self, rng):
        X, Y = EuclideanSpace(4), EuclideanSpace(3)
        A = LinearOperator.from_matrix(X, Y, rng.normal(size=(3, 4)), form="components")
        b = Y.random(rng=rng)
        mu = GaussianMeasure.from_standard_deviation(X, 1.0)
        nu = AffineOperator(A, b) @ mu
        assert isinstance(nu, GaussianMeasure)
        assert np.allclose(nu.expectation, b)
        check_measure(nu, rng=rng, samples=SAMPLES)

    def test_a_nonlinear_map_is_still_samplable(self, rng):
        """No closed density, but the samples are what nonlinear work needs."""
        X, Y = EuclideanSpace(3), EuclideanSpace(2)

        def value(x):
            return np.array([float(x @ x), float(x[0])])

        F = Operator.from_callables(X, Y, value)
        nu = F @ GaussianMeasure.from_standard_deviation(X, 1.0)

        assert isinstance(nu, PushForwardMeasure)
        assert not nu.has_covariance and not nu.has_expectation
        draws = nu.samples(2000, rng=rng)
        # E[|x|^2] == 3 for a standard normal on R^3.
        assert np.mean([d[0] for d in draws]) == pytest.approx(3.0, rel=0.1)

    def test_domain_mismatch_is_refused(self, rng):
        X, Y = EuclideanSpace(4), EuclideanSpace(3)
        A = LinearOperator.from_matrix(Y, Y, np.identity(3), form="components")
        mu = GaussianMeasure.from_standard_deviation(X, 1.0)
        with pytest.raises(ValueError, match="domain"):
            A @ mu


class TestAlgebra:
    def test_independent_sum(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 1.0)
        nu = GaussianMeasure.from_standard_deviation(X, 2.0)
        total = mu + nu
        assert isinstance(total, GaussianMeasure)
        # Variances add: 1 + 4 == 5.
        u = X.basis_vector(0)
        assert X.inner_product(total.covariance(u), u) == pytest.approx(
            5.0 * X.inner_product(u, u)
        )
        check_measure(total, rng=rng, samples=SAMPLES)

    def test_scaling_squares_the_covariance(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 1.0)
        scaled = 3.0 * mu
        u = X.basis_vector(1)
        assert X.inner_product(scaled.covariance(u), u) == pytest.approx(
            9.0 * X.inner_product(u, u)
        )
        check_measure(scaled, rng=rng, samples=SAMPLES)

    def test_translation(self, rng):
        X = make_weighted_space()
        shift = X.random(rng=rng)
        mu = GaussianMeasure.from_standard_deviation(X, 1.0).translate(shift)
        assert np.allclose(X.to_components(mu.expectation), X.to_components(shift))

    def test_a_subclass_stays_in_its_class(self, rng):
        """The specialization protocol, for measures."""
        X = EuclideanSpace(4)

        class Tagged(GaussianMeasure):
            def _rebuild(self, domain, **kwargs):
                return Tagged(domain, **kwargs)

        mu = Tagged(X, covariance_factor=2.0 * LinearOperator.identity(X))
        assert isinstance(3.0 * mu, Tagged)
        assert isinstance(mu + mu, Tagged)
        A = LinearOperator.from_matrix(X, X, np.identity(4), form="components")
        assert isinstance(A @ mu, Tagged)


class TestDensities:
    def test_log_density_and_gradient(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 2.0)
        assert mu.has_log_density and mu.has_grad_log_density

        x = X.random(rng=rng)
        # log p(x) == -|x|^2 / (2 sigma^2), up to a constant.
        assert mu.log_density(x) == pytest.approx(-0.5 * X.squared_norm(x) / 4.0)
        # The gradient is a VECTOR, and equals -x/sigma^2.
        assert np.allclose(
            X.to_components(mu.grad_log_density(x)), X.to_components(X.scale(-0.25, x))
        )

    def test_the_gradient_really_is_a_gradient(self, rng):
        """Finite-difference the log density along a direction."""
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(
            X, 1.7, expectation=X.random(rng=rng)
        )
        x = X.random(rng=rng)
        gradient = mu.grad_log_density(x)

        step = 1e-6
        for _ in range(3):
            d = X.random(rng=rng)
            forward = mu.log_density(X.axpy(step, d, X.copy(x)))
            backward = mu.log_density(X.axpy(-step, d, X.copy(x)))
            numerical = (forward - backward) / (2.0 * step)
            assert X.inner_product(gradient, d) == pytest.approx(numerical, rel=1e-5)

    def test_absent_precision_is_reported_clearly(self, rng):
        X = EuclideanSpace(4)
        mu = GaussianMeasure(
            X,
            covariance=LinearOperator.from_matrix(
                X,
                X,
                spd(rng, 4),
                traits=Traits.POSITIVE_SEMIDEFINITE,
                form="components",
            ),
        )
        assert not mu.has_log_density
        with pytest.raises(NotImplementedError, match="no precision"):
            mu.log_density(X.random(rng=rng))


class TestCoordinateFree:
    def test_sampling_and_moments_without_components(self, rng):
        X = OpaqueSpace(np.array([1.0, 4.0, 9.0]))
        mu = GaussianMeasure.from_standard_deviation(X, 1.4)
        check_measure(mu, rng=rng, samples=20000, rtol=0.1)

    def test_from_samples_is_coordinate_free(self, rng):
        """Building the measure touches no component map.

        Note the samples themselves must come from somewhere: white noise on a
        CoordinateSpace is inherently a coordinate operation, since G^-1/2 is a
        statement about a basis. A genuinely coordinate-free space supplies its
        own white_noise, as OpaqueSpace does above.
        """
        base = make_weighted_space()
        strict = StrictSpace(base)
        draws = [strict.random(rng=rng) for _ in range(500)]

        mu = GaussianMeasure.from_samples(strict, draws)
        u = strict.random(rng=rng)
        assert strict.inner_product(mu.covariance(u), u) > 0.0
        total = draws[0]
        for draw in draws[1:]:
            total = strict.add(total, draw)
        mean = strict.scale(1.0 / len(draws), total)
        assert strict.norm(strict.subtract(mu.expectation, mean)) < 1e-10 * strict.norm(
            mean
        )

    def test_sampling_needs_a_factor(self, rng):
        X = EuclideanSpace(4)
        mu = GaussianMeasure(
            X,
            covariance=LinearOperator.from_matrix(
                X,
                X,
                spd(rng, 4),
                traits=Traits.POSITIVE_SEMIDEFINITE,
                form="components",
            ),
        )
        assert not mu.can_sample
        with pytest.raises(NotImplementedError, match="no factor"):
            mu.sample(rng=rng)


class TestReproducibility:
    def test_the_same_seed_gives_the_same_samples(self):
        """Draws come from the generator passed in, never from the global state."""
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(X, 1.0)
        first = mu.sample(rng=np.random.default_rng(42))
        second = mu.sample(rng=np.random.default_rng(42))
        assert np.allclose(X.to_components(first), X.to_components(second))


class TestPrecisionSurvivesTheAlgebra:
    """No operation drops the precision, translation included."""

    @pytest.fixture(params=["euclidean", "weighted", "dense"])
    def measure(self, request):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        values = np.linspace(1.0, 3.0, 4)
        if request.param == "dense":
            # A diagonal of components is not self-adjoint on a dense metric;
            # a diagonal Galerkin matrix is, and its inverse is G D^-1 G.
            space = make_dense_metric_space(4)
            gram = space.gram_matrix()
            traits = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
            return space, GaussianMeasure(
                space,
                covariance=LinearOperator.from_matrix(
                    space, space, np.diag(values), form="galerkin", traits=traits
                ),
                precision=LinearOperator.from_matrix(
                    space,
                    space,
                    gram @ np.diag(1.0 / values) @ gram,
                    form="galerkin",
                    traits=traits,
                ),
            )
        space = (
            EuclideanSpace(4) if request.param == "euclidean" else make_weighted_space()
        )
        return space, GaussianMeasure(
            space,
            covariance=DiagonalLinearOperator(space, values),
            precision=DiagonalLinearOperator(space, 1.0 / values),
        )

    def operations(self, space, mu, rng):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        diagonal = DiagonalLinearOperator(space, np.linspace(0.5, 2.0, space.dim))
        return [
            ("scaled", 2.0 * mu),
            ("divided", mu / 2.0),
            ("summed", mu + mu),
            ("translated", mu.translate(space.random(rng=rng))),
            ("mapped", mu.affine_map(diagonal)),
        ]

    def test_the_precision_survives_and_inverts_the_covariance(self, measure, rng):
        """Not merely present: the right operator. ``C -> alpha^2 C`` means
        ``P -> P / alpha^2``, and getting the power wrong would be invisible to
        a test that only asked whether a precision existed."""
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        space, mu = measure
        for name, derived in self.operations(space, mu, rng):
            if name == "summed" and not isinstance(
                mu.covariance, DiagonalLinearOperator
            ):
                # Two diagonal covariances add to a diagonal one whose
                # inverse is closed-form; a sum of general operators has no
                # precision without a solve, and claims none.
                assert derived.precision is None
                continue
            assert derived.precision is not None, name
            probe = space.random(rng=rng)
            residual = space.subtract(
                derived.precision(derived.covariance(probe)), probe
            )
            assert space.norm(residual) < 1e-10 * space.norm(probe), name

    def test_a_translated_measure_still_has_a_density(self, measure, rng):
        """A shift does not touch the covariance, so losing the density under
        one was pure loss — and translation is the commonest of the three."""
        space, mu = measure
        shift = space.random(rng=rng)
        moved = mu.translate(shift)
        point = space.random(rng=rng)

        assert moved.has_log_density
        assert moved.log_density(point) == pytest.approx(
            mu.log_density(space.subtract(point, shift))
        )

    def test_a_sum_of_diagonal_measures_keeps_one_draw(self, measure, rng):
        """``sqrt(a + b)`` is a diagonal factor, so the sum needs one white
        noise draw rather than one per summand. A fact about diagonal
        covariances: a sum of general ones draws once per summand."""
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        space, mu = measure
        if not isinstance(mu.covariance, DiagonalLinearOperator):
            pytest.skip("the one-draw sum is a diagonal fast path")
        total = mu + mu
        assert total.covariance_factor is not None
        check_measure(total, rng=rng, samples=SAMPLES)

    def test_a_product_carries_a_block_precision(self):
        """What the Woodbury data form needs: without it the preconditioner
        inverts Q by conjugate gradients on every application."""
        first = GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 2.0)
        second = GaussianMeasure.from_standard_deviation(make_weighted_space(), 0.5)
        product = GaussianMeasure.from_product([first, second])

        assert product.precision is not None
        probe = product.domain.random()
        residual = product.domain.subtract(
            product.precision(product.covariance(probe)), probe
        )
        assert product.domain.norm(residual) < 1e-10 * product.domain.norm(probe)


class TestStochasticNorms:
    """The ``"stochastic"`` option is a Hutchinson trace; forming the dense
    component matrix and returning the exact answer is the one thing a
    matrix-free estimator is supposed not to do."""

    @pytest.fixture
    def measure(self, rng):
        X = make_dense_metric_space(20)
        matrix = rng.standard_normal((20, 20))
        galerkin = matrix @ matrix.T + 0.5 * np.identity(20)
        components = np.linalg.solve(X.gram_matrix(), galerkin)
        return GaussianMeasure.from_covariance_matrix(
            X, galerkin, form="galerkin"
        ), components

    def test_the_nuclear_norm_is_a_trace_of_the_component_matrix(self, measure, rng):
        """Not of the Galerkin one, which carries an extra factor of ``G``.
        The probes are white noise *on the space*, which is what makes the
        expectation the operator's own trace."""
        mu, components = measure
        exact = np.trace(components)
        estimate = mu.nuclear_norm(method="stochastic", samples=4000, rng=rng)
        assert estimate == pytest.approx(exact, rel=0.05)
        assert mu.nuclear_norm(method="dense") == pytest.approx(exact)

    def test_the_hilbert_schmidt_norm_estimates_the_trace_of_the_square(
        self, measure, rng
    ):
        mu, components = measure
        exact = np.sqrt(np.sum(components * components.T))
        estimate = mu.hilbert_schmidt_norm(method="stochastic", samples=4000, rng=rng)
        assert estimate == pytest.approx(exact, rel=0.05)

    def test_it_does_not_form_the_matrix(self, measure, rng):
        """The point of the option. A covariance that refuses to be assembled
        still has an estimable trace."""
        mu, components = measure
        space = mu.domain
        applications = []

        def apply(x):
            applications.append(x)
            return mu.covariance(x)

        refuses = LinearOperator.self_adjoint(
            space, apply, traits=Traits.POSITIVE_DEFINITE
        )
        opaque = GaussianMeasure(space, covariance=refuses)
        estimate = opaque.nuclear_norm(method="stochastic", samples=200, rng=rng)
        assert estimate == pytest.approx(np.trace(components), rel=0.2)
        assert len(applications) == 200

    def test_the_exact_norms_never_form_the_matrix(self, measure, rng, monkeypatch):
        """The exact route sums a probed diagonal in linear memory and never
        forms the dense component matrix. A covariance that
        refuses to be assembled still has exact norms: N applications for the
        trace and 2N for the trace of the square."""
        mu, components = measure
        space = mu.domain
        applications = []

        def apply(x):
            applications.append(x)
            return mu.covariance(x)

        opaque = GaussianMeasure(
            space,
            covariance=LinearOperator.self_adjoint(
                space, apply, traits=Traits.POSITIVE_DEFINITE
            ),
        )
        monkeypatch.setattr(
            LinearOperator,
            "matrix",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("dense")),
        )
        assert opaque.nuclear_norm() == pytest.approx(np.trace(components))
        assert len(applications) == space.dim
        applications.clear()
        assert opaque.hilbert_schmidt_norm() == pytest.approx(
            np.sqrt(np.sum(components * components.T))
        )
        assert len(applications) == 2 * space.dim

    def test_a_stored_matrix_is_read_not_reassembled(self, measure, monkeypatch):
        """A covariance built from a matrix already holds it; the norms read
        it rather than probing or forming a second copy."""
        mu, components = measure
        monkeypatch.setattr(
            LinearOperator,
            "matrix",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("dense")),
        )
        assert mu.nuclear_norm() == pytest.approx(np.trace(components))
        assert mu.hilbert_schmidt_norm() == pytest.approx(
            np.sqrt(np.sum(components * components.T))
        )

    def test_a_tolerance_stops_when_it_is_met(self, measure, rng):
        mu, components = measure
        estimate = mu.nuclear_norm(method="stochastic", samples=50, rtol=0.02, rng=rng)
        assert estimate == pytest.approx(np.trace(components), rel=0.1)

    def test_an_unknown_method_is_refused(self, measure):
        mu, _ = measure
        with pytest.raises(ValueError, match="Unknown method"):
            mu.nuclear_norm(method="magic")
        with pytest.raises(ValueError, match="Unknown method"):
            mu.hilbert_schmidt_norm(method="magic")


class TestStochasticDivergence:
    """A route that estimated three things and combined them: the trace
    of ``C_o^-1 C_s`` and two log-determinants, each with its own probes. Two
    of those are large and nearly equal whenever the measures are close, so the
    answer was a small difference of large noisy numbers -- ``KL(mu || mu)``
    came back as ``369 +/- 35``, and the other way round as ``-351 +/- 33``.

    It is now one trace of ``g(M) == M - 1 - log M`` with ``M`` similar to
    ``C_o^-1 C_s``, which is non-negative and vanishes at ``M == I``.
    """

    @staticmethod
    def build(space, seed, /, *, shift=0.0):
        matrix = np.random.default_rng(seed).standard_normal((space.dim, space.dim))
        galerkin = matrix @ matrix.T + 0.5 * np.identity(space.dim)
        expectation = None
        if shift:
            expectation = space.from_components(shift * np.ones(space.dim))
        return GaussianMeasure.from_covariance_matrix(
            space, galerkin, form="galerkin", expectation=expectation
        )

    @pytest.fixture(
        params=[
            lambda: EuclideanSpace(8),
            make_weighted_space,
            make_dense_metric_space,
        ],
        ids=["euclidean", "weighted", "dense-metric"],
    )
    def space(self, request):
        return request.param()

    def test_a_measure_from_itself_is_zero_probe_by_probe(self, space):
        """Not zero on average: zero in every probe, because ``M`` is the
        identity and ``g`` has a double zero there. The old route needed the
        cancellation to happen between three separate estimates and it did
        not."""
        mu = self.build(space, 1)
        estimate = mu.kl_divergence_estimate(
            mu, method="stochastic", samples=8, rng=np.random.default_rng(0)
        )
        assert abs(estimate.value) < 1e-8
        assert estimate.standard_error < 1e-8

    def test_it_agrees_with_the_dense_route(self, space):
        mu = self.build(space, 1)
        nu = self.build(space, 2, shift=0.3)
        exact = mu.kl_divergence(nu, method="dense")
        estimate = mu.kl_divergence_estimate(
            nu, method="stochastic", samples=4000, rng=np.random.default_rng(5)
        )
        assert abs(estimate.value - exact) < 4.0 * estimate.standard_error

    def test_it_is_never_negative_and_never_less_certain_than_it_is_large(self, space):
        """A divergence cannot be negative, and this estimator cannot report
        one: every probe returns ``(x, g(M) x) >= 0``. The same
        non-negativity bounds the standard error by the mean, since
        ``sum x_i^2 <= (sum x_i)^2`` for non-negative ``x``."""
        mu = self.build(space, 1)
        for seed in range(3, 9):
            nu = self.build(space, seed)
            estimate = mu.kl_divergence_estimate(
                nu, method="stochastic", samples=4, rng=np.random.default_rng(seed)
            )
            assert estimate.value >= 0.0
            assert estimate.standard_error <= estimate.value + 1e-12

    def test_a_solver_that_does_not_invert_is_refused(self, rng):
        """A Krylov solver stops on the residual, which on an ill-conditioned
        covariance says almost nothing about the error. The old route trusted
        it: CG at ``rtol=1e-8`` on a covariance of condition 4e10 gave a trace
        of 217 where the truth was 289."""
        from pygeoinf.numerics.solvers import CGSolver

        X = EuclideanSpace(60)
        spectrum = np.geomspace(1.0, 1e-12, 60)
        rotation, _ = np.linalg.qr(rng.standard_normal((60, 60)))
        covariance = LinearOperator.from_matrix(
            X,
            X,
            rotation @ np.diag(spectrum) @ rotation.T,
            form="components",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        factor = LinearOperator.from_matrix(
            EuclideanSpace(60),
            X,
            rotation @ np.diag(np.sqrt(spectrum)),
            form="components",
        )
        reference = GaussianMeasure(X, covariance=covariance)
        mine = GaussianMeasure(X, covariance_factor=factor)

        with pytest.raises(ValueError, match="round trip"):
            mine.kl_divergence_estimate(
                reference,
                method="stochastic",
                samples=4,
                solver=CGSolver(rtol=1e-6, strict=False),
                rng=rng,
            )

    def test_an_unearned_definiteness_claim_is_not_made_for_the_caller(self, rng):
        """The old route wrote ``with_traits(POSITIVE_DEFINITE)`` on both
        covariances so that CG and Lanczos would accept them. That is the
        caller's claim to make."""
        X = EuclideanSpace(6)
        matrix = rng.standard_normal((6, 6))
        semidefinite = LinearOperator.from_matrix(
            X,
            X,
            matrix @ matrix.T,
            form="components",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
        )
        reference = GaussianMeasure(X, covariance=semidefinite)
        mine = self.build(X, 1)

        with pytest.raises(ValueError, match="POSITIVE_DEFINITE"):
            mine.kl_divergence_estimate(reference, method="stochastic", samples=4)

    def test_it_says_so_when_it_has_no_square_root(self, rng):
        """``C_o^-1 C_s`` is not self-adjoint; the estimator needs it written
        around a factor of one side or the other."""
        X = EuclideanSpace(6)
        matrix = rng.standard_normal((6, 6))
        definite = LinearOperator.from_matrix(
            X,
            X,
            matrix @ matrix.T + np.identity(6),
            form="components",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        bare = GaussianMeasure(X, covariance=definite)
        reference = GaussianMeasure(
            X,
            covariance=definite,
            precision=LinearOperator.from_matrix(
                X,
                X,
                np.linalg.inv(matrix @ matrix.T + np.identity(6)),
                form="components",
                traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
            ),
        )

        with pytest.raises(ValueError, match="square root"):
            bare.kl_divergence_estimate(reference, method="stochastic", samples=4)


class TestConditioningAppliesTheCovarianceTwice:
    """``(I - C A* N^-1 A) C`` rather than ``C - C A* N^-1 A C``: the same
    operator, one fewer application of ``C`` per action."""

    def test_two_applications_and_the_same_answer(self, rng):
        from pygeoinf.numerics.solvers import CholeskySolver

        X = make_dense_metric_space(5)
        target = EuclideanSpace(2)
        gram = X.gram_matrix()
        galerkin = spd(rng, 5)
        base = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")

        tally = []

        def counted(x):
            tally.append(1)
            return base.covariance(x)

        covariance = LinearOperator.self_adjoint(
            X, counted, traits=Traits.POSITIVE_DEFINITE
        )
        measure = GaussianMeasure(X, covariance=covariance)
        operator = LinearOperator.from_matrix(
            X, target, rng.normal(size=(2, 5)), form="galerkin"
        )
        noise = GaussianMeasure.from_standard_deviation(target, 0.3)
        conditioned = measure.condition(
            operator, target.random(rng=rng), noise=noise, solver=CholeskySolver()
        )

        tally.clear()
        conditioned.covariance(X.random(rng=rng))
        assert len(tally) == 2

        components = np.linalg.solve(gram, galerkin)
        forward = operator.matrix(form="components")
        adjoint = np.linalg.solve(gram, forward.T)
        middle = forward @ components @ adjoint + 0.09 * np.identity(2)
        expected = components - components @ adjoint @ np.linalg.solve(
            middle, forward @ components
        )
        assert conditioned.covariance.matrix(form="components") == pytest.approx(
            expected, abs=1e-10
        )


class TestTheAmbientBall:
    """A dense component matrix and a non-symmetric eigendecomposition,
    whatever the covariance, would be cubic, and this is reached on every
    Backus route with a Gaussian error. A randomized spectrum and a sampling
    radius are the alternatives, and a diagonal covariance costs nothing at
    all."""

    def test_a_diagonal_covariance_needs_no_decomposition(self, rng):
        """Exact, and the spectrum is already in hand. Measured at dimension
        8000: 0.48 s of eigenvalues against 16 us."""
        X = EuclideanSpace(60)
        deviations = np.linspace(0.5, 2.0, 60)
        mu = GaussianMeasure.from_standard_deviations(X, deviations)

        from pygeoinf.numerics.quadratic_forms import weighted_chi2_quantile

        expected = np.sqrt(weighted_chi2_quantile(deviations**2, 0.9))
        assert mu.ambient_ball(level=0.9).radius == pytest.approx(expected)

    def test_every_route_gives_the_same_ball(self, rng):
        """On a dense metric, where the operator's eigenvalues are those of
        ``G^-1 C_gal`` and not of any symmetric matrix in sight."""
        X = make_dense_metric_space(20)
        galerkin = spd(rng, 20)
        mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")

        exact = np.linalg.eigvals(np.linalg.solve(X.gram_matrix(), galerkin)).real
        from pygeoinf.numerics.quadratic_forms import weighted_chi2_quantile

        expected = np.sqrt(weighted_chi2_quantile(np.clip(exact, 0.0, None), 0.9))

        dense = mu.ambient_ball(level=0.9, method="dense")
        assert dense.radius == pytest.approx(expected, rel=1e-8)
        spectral = mu.ambient_ball(
            level=0.9, method="randomized", rank=20, rng=np.random.default_rng(1)
        )
        assert spectral.radius == pytest.approx(expected, rel=1e-6)
        sampled = mu.ambient_ball(
            level=0.9, method="sampling", samples=40000, rng=np.random.default_rng(2)
        )
        assert sampled.radius == pytest.approx(expected, rel=0.05)

    def test_a_truncated_spectrum_is_a_lower_bound(self, rng):
        """Which is the honest reading of a randomized route: the tail it
        drops is positive, so the ball it gives is too small."""
        X = make_dense_metric_space(20)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 20), form="galerkin")
        full = mu.ambient_ball(level=0.9, method="dense").radius
        truncated = mu.ambient_ball(
            level=0.9, method="randomized", rank=5, rng=np.random.default_rng(1)
        ).radius
        assert truncated < full

    def test_the_ball_covers_what_it_claims(self, rng):
        X = make_dense_metric_space(12)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 12), form="galerkin")
        ball = mu.ambient_ball(level=0.9)
        draws = mu.samples(8000, rng=rng)
        assert np.mean([ball.contains(x) for x in draws]) == pytest.approx(
            0.9, abs=0.02
        )

    def test_auto_says_what_it_needs_when_it_cannot_afford_a_route(self):
        """A large space, a covariance that cannot be sampled and no rank: the
        only exact route is cubic and the message says which of the three
        things to supply."""
        from pygeoinf.algebra.operators import LinearOperator as _Operator

        X = EuclideanSpace(4000)
        covariance = _Operator.self_adjoint(
            X, lambda v: v, traits=Traits.POSITIVE_DEFINITE
        )
        mu = GaussianMeasure(X, covariance=covariance)
        with pytest.raises(ValueError, match="No affordable route"):
            mu.ambient_ball(level=0.9)
        # ...and it is affordable once told how
        assert mu.ambient_ball(level=0.9, method="randomized", rank=8).radius > 0.0

    def test_a_long_spectrum_takes_the_matched_quantile(self):
        """Imhof's inversion sums over every weight at every quadrature point:
        0.8 s at 500 weights, 10.4 s at 2000. A sum of that many comparable
        chi-squares is within 3e-5 of its moment-matched one, in 1 ms."""
        weights = np.linspace(0.25, 4.0, 2000)
        assert GaussianMeasure._quantile_method_for(weights) == "matched"
        # a spectrum carried by a handful of modes is not, and keeps Imhof
        dominated = np.concatenate([[1e6, 1e6], np.full(2000, 1e-8)])
        assert GaussianMeasure._quantile_method_for(dominated) == "imhof"
        assert GaussianMeasure._quantile_method_for(np.ones(50)) == "imhof"


class TestDenseCovariance:
    """``with_dense_covariance(n_jobs=)``. Every pyslfp plotting script calls
    it before drawing a variance
    field: the covariance of a posterior is a graph of operators, and once it
    is going to be applied ``dim`` times it is cheaper assembled."""

    @pytest.fixture
    def opaque(self, rng):
        """A measure whose covariance is a callable: no factor, no precision,
        nothing to read a matrix off."""
        X = make_dense_metric_space(6)
        galerkin = spd(rng, 6)
        components = np.linalg.solve(X.gram_matrix(), galerkin)

        def apply(vector):
            return X.from_components(components @ X.to_components(vector))

        covariance = LinearOperator.self_adjoint(
            X, apply, traits=Traits.POSITIVE_DEFINITE
        )
        mean = X.random(rng=rng)
        return (
            X,
            components,
            GaussianMeasure(X, covariance=covariance, expectation=mean),
        )

    def test_it_assembles_the_same_law(self, opaque, rng):
        X, components, measure = opaque
        assert not measure.can_sample
        assert measure.precision is None

        dense = measure.with_dense_covariance(n_jobs=2)

        assert dense.covariance.matrix(form="components") == pytest.approx(components)
        assert X.norm(X.subtract(dense.expectation, measure.expectation)) < 1e-14

    def test_the_result_can_be_sampled_and_has_a_density(self, opaque, rng):
        """Which the original could do neither of: the factorization that
        assembling makes possible supplies both."""
        X, components, measure = opaque
        dense = measure.with_dense_covariance()

        assert dense.can_sample
        assert dense.precision.matrix(form="components") == pytest.approx(
            np.linalg.inv(components)
        )
        draws = np.array([X.to_components(dense.sample(rng=rng)) for _ in range(20000)])
        inverse = np.linalg.inv(X.gram_matrix())
        expected = components @ inverse
        scale = float(np.max(np.abs(expected)))
        assert np.cov(draws.T) == pytest.approx(expected, abs=0.05 * scale)

    def test_the_assembly_happens_once(self, opaque):
        X, _, measure = opaque
        tally = []
        counting = LinearOperator.self_adjoint(
            X,
            lambda v: (tally.append(1), measure.covariance(v))[1],
            traits=Traits.POSITIVE_DEFINITE,
        )
        wrapped = GaussianMeasure(X, covariance=counting)

        first = wrapped.with_dense_covariance()
        assert len(tally) == X.dim
        assert wrapped.with_dense_covariance(n_jobs=4) is first
        assert len(tally) == X.dim

    def test_a_measure_without_a_covariance_says_so(self):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        space = EuclideanSpace(4)
        measure = GaussianMeasure(
            space, precision=DiagonalLinearOperator(space, np.ones(4))
        )
        with pytest.raises(ValueError, match="covariance"):
            measure.with_dense_covariance()


class TestPrecisionOnlyMeasures:
    """``covariance is None`` is legal, so it must fail legibly."""

    def test_a_two_point_covariance_needs_the_covariance(self):
        from pygeoinf.symmetric_space import Sobolev

        space = Sobolev((16,), 2.0, 0.3)
        precision = space.sobolev_measure(1.0, 0.3).precision
        measure = GaussianMeasure(space, precision=precision)
        with pytest.raises(ValueError, match="two-point covariance needs"):
            measure.two_point_covariance(0.5)

    @pytest.fixture
    def precision_only(self):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        space = EuclideanSpace(4)
        return space, GaussianMeasure(
            space, precision=DiagonalLinearOperator(space, np.linspace(1.0, 2.0, 4))
        )

    @pytest.mark.parametrize(
        "operation",
        ["nuclear_norm", "hilbert_schmidt_norm", "ambient_ball", "directional"],
    )
    def test_what_needs_a_covariance_says_so(self, precision_only, operation):
        """These raised ``TypeError: unsupported operand type(s) for *:
        'NoneType'`` from several frames down."""
        space, measure = precision_only
        calls = {
            "nuclear_norm": lambda: measure.nuclear_norm(),
            "hilbert_schmidt_norm": lambda: measure.hilbert_schmidt_norm(),
            "ambient_ball": lambda: measure.ambient_ball(),
            "directional": lambda: measure.directional_variance(space.basis_vector(0)),
        }
        with pytest.raises(ValueError, match="covariance"):
            calls[operation]()

    def test_what_needs_only_a_precision_works(self, precision_only, rng):
        """An ellipsoid is defined by a precision, and a density needs one:
        neither has any business asking for the covariance."""
        space, measure = precision_only
        point = space.random(rng=rng)

        assert measure.log_density(point) < 0.0
        region = measure.credible_set(level=0.9)
        assert region.contains(space.zero())

    def test_the_algebra_keeps_it_usable(self, precision_only, rng):
        space, measure = precision_only
        shift = space.random(rng=rng)
        for derived in (2.0 * measure, measure.translate(shift)):
            assert derived.precision is not None
            assert derived.has_log_density


class TestStandardDeviations:
    @pytest.mark.parametrize("build", [lambda: EuclideanSpace(4), make_weighted_space])
    def test_a_deviation_per_direction(self, build, rng):
        space = build()
        deviations = np.array([0.5, 1.0, 2.0, 3.0])
        mu = GaussianMeasure.from_standard_deviations(space, deviations)

        assert mu.can_sample
        assert mu.has_log_density
        for index, deviation in enumerate(deviations):
            direction = space.basis_vector(index)
            # (C u, u) with C == diag(sigma^2) as an operator, so on a
            # weighted space the metric enters once, not twice.
            assert mu.directional_variance(direction) == pytest.approx(
                deviation**2 * space.squared_norm(direction), rel=1e-12
            )
        check_measure(mu, rng=rng, samples=SAMPLES)

    def test_a_non_diagonal_metric_is_refused(self):
        """``diag(sigma)`` is not self-adjoint there, so ``L L*`` is not
        ``diag(sigma^2)``: on a dense metric the construction would give a
        covariance with off-diagonal entries and the wrong variances, and it
        says what to use instead."""
        space = make_dense_metric_space(4)
        with pytest.raises(ValueError, match="from_covariance_matrix"):
            GaussianMeasure.from_standard_deviations(
                space, np.array([1.0, 2.0, 3.0, 4.0])
            )

    def test_the_singular_form_refuses_an_array(self):
        with pytest.raises(ValueError, match="from_standard_deviations"):
            GaussianMeasure.from_standard_deviation(
                EuclideanSpace(3), np.array([1.0, 2.0, 3.0])
            )

    def test_bad_input_is_refused(self):
        space = EuclideanSpace(3)
        with pytest.raises(ValueError, match="Expected 3"):
            GaussianMeasure.from_standard_deviations(space, np.ones(2))
        with pytest.raises(ValueError, match="must be positive"):
            GaussianMeasure.from_standard_deviations(space, np.array([1.0, 0.0, 1.0]))


class TestConditioning:
    """The conditioned measure must be samplable: pyslfp conditions every prior."""

    @pytest.fixture(params=["euclidean", "weighted", "dense"])
    def setting(self, request, rng):
        space = {
            "euclidean": lambda: EuclideanSpace(5),
            "weighted": make_weighted_space,
            "dense": lambda: make_dense_metric_space(5),
        }[request.param]()
        constraint = EuclideanSpace(2)
        # Two independent rows: onto its codomain, which an exact
        # conditioning needs and which is the caller's to claim.
        operator = LinearOperator.from_matrix(
            space,
            constraint,
            rng.normal(size=(2, space.dim)),
            form="components",
            traits=Traits.SURJECTIVE,
        )
        return space, operator, GaussianMeasure.from_standard_deviation(space, 1.2)

    def test_an_exactly_conditioned_measure_can_be_sampled(self, setting, rng):
        """By the Matheron rule. Without it the conditioned prior could not
        generate synthetic data, and every posterior built on it lost its
        sampler too."""
        space, operator, prior = setting
        posterior = prior.condition(operator, np.zeros(2))

        assert posterior.can_sample
        draws = [posterior.sample(rng=rng) for _ in range(200)]
        for draw in draws:
            assert np.abs(operator(draw)).max() < 1e-8

    @pytest.mark.slow
    def test_the_draws_have_the_stated_moments(self, setting, rng):
        space, operator, prior = setting
        noise = GaussianMeasure.from_standard_deviation(operator.codomain, 0.3)
        for posterior in (
            prior.condition(operator, np.zeros(2)),
            prior.condition(operator, np.array([0.4, -0.2]), noise=noise),
        ):
            check_measure(posterior, rng=rng, samples=60000)

    def test_the_solve_can_be_chosen(self, setting, rng):
        """It was a dense ``np.linalg.inv`` with no way past it."""
        from pygeoinf.numerics.solvers import CholeskySolver

        space, operator, prior = setting
        direct = prior.condition(operator, np.zeros(2), solver=CholeskySolver())
        default = prior.condition(operator, np.zeros(2))
        probe = space.random(rng=rng)
        assert space.norm(
            space.subtract(direct.covariance(probe), default.covariance(probe))
        ) < 1e-8 * space.norm(probe)


class TestParallelLoops:
    """``n_jobs`` at the loops *around* operators, never inside them."""

    def test_draws_do_not_depend_on_the_job_count(self, rng):
        """One stream per draw is spawned from the parent whether or not the
        loop is parallel, so the same seed gives the same draws at any
        ``n_jobs`` -- and the workers never share a stream."""
        space = make_dense_metric_space(6)
        measure = GaussianMeasure.from_standard_deviation(space, 1.5)

        serial = measure.samples(12, rng=np.random.default_rng(3))
        parallel = measure.samples(12, rng=np.random.default_rng(3), n_jobs=2)
        assert len(parallel) == 12
        for x, y in zip(serial, parallel):
            assert np.allclose(x, y)
        assert not np.allclose(serial[0], serial[1])

    def test_parallel_draws_have_the_right_law(self, rng):
        space = make_weighted_space()
        measure = GaussianMeasure.from_standard_deviation(space, 1.5)
        draws = measure.samples(2000, rng=np.random.default_rng(3), n_jobs=2)
        for index in range(space.dim):
            direction = space.basis_vector(index)
            empirical = np.mean([space.inner_product(x, direction) ** 2 for x in draws])
            assert empirical == pytest.approx(
                1.5**2 * space.inner_product(direction, direction), rel=0.12
            )

    def test_a_parallel_matrix_is_the_serial_one(self, rng):
        space = make_dense_metric_space()
        codomain = EuclideanSpace(4)
        matrix = rng.normal(size=(4, space.dim))
        operator = LinearOperator.from_callables(
            space,
            codomain,
            lambda x: codomain.from_components(matrix @ space.to_components(x)),
            adjoint=lambda y: space.from_components(
                space.solve_gram(
                    matrix.T @ codomain.apply_gram(codomain.to_components(y))
                )
            ),
        )
        for form in ("components", "galerkin"):
            for by in ("columns", "rows"):
                assert operator.matrix(form=form, by=by) == pytest.approx(
                    operator.matrix(form=form, by=by, n_jobs=2)
                )

    def test_a_trace_estimate_does_not_depend_on_the_job_count(self, rng):
        from pygeoinf.numerics.randomized import random_trace

        space = make_dense_metric_space(5)
        operator = LinearOperator.from_matrix(
            space, space, np.diag([1.0, 2.0, 3.0, 4.0, 5.0]), form="components"
        )
        serial = random_trace(operator, samples=8, rng=np.random.default_rng(2))
        parallel = random_trace(
            operator, samples=8, rng=np.random.default_rng(2), n_jobs=2
        )
        assert serial.value == pytest.approx(parallel.value)
        assert serial.standard_error == pytest.approx(parallel.standard_error)
        adaptive = random_trace(
            operator, samples=8, rtol=0.5, rng=np.random.default_rng(2), n_jobs=2
        )
        assert adaptive.samples >= 8

    def test_the_process_backend_works_on_a_sphere(self, rng):
        """The only safe backend there: the pyshtools transforms crash the
        interpreter when called from two Python threads at once."""
        pytest.importorskip("pyshtools")
        from pygeoinf.symmetric_space.sphere import Sobolev

        space = Sobolev(10, 2.0, 0.3)
        measure = space.sobolev_measure(2.0, 0.3, pointwise_std=1.5)
        points = space.random_points(6, rng=rng)

        serial = space.pointwise_variance_at(measure, points)
        parallel = space.pointwise_variance_at(measure, points, n_jobs=2)
        assert parallel == pytest.approx(serial)

        draws = measure.samples(4, rng=np.random.default_rng(1), n_jobs=2)
        assert len(draws) == 4

    def test_the_job_count_is_validated(self):
        from pygeoinf.parallel import resolve_jobs

        assert resolve_jobs(None) == 1
        assert resolve_jobs(1) == 1
        assert resolve_jobs(-1) >= 1
        with pytest.raises(ValueError, match="positive count"):
            resolve_jobs(0)
        with pytest.raises(ValueError, match="positive count"):
            resolve_jobs(-2)

    def test_all_cores_means_the_cores_this_process_may_use(self):
        """``-1`` follows the affinity mask, not the machine: in a scheduler
        allocation ``os.cpu_count`` reports the whole node."""
        import os

        from pygeoinf.parallel import resolve_jobs

        if not hasattr(os, "sched_setaffinity"):
            pytest.skip("no affinity control on this platform")
        original = os.sched_getaffinity(0)
        if len(original) < 2:
            pytest.skip("one core only")
        try:
            os.sched_setaffinity(0, set(sorted(original)[:1]))
            assert resolve_jobs(-1) == 1
        finally:
            os.sched_setaffinity(0, original)

    def test_workers_get_one_thread_each(self, monkeypatch):
        """joblib's own default hands each worker cores // n_jobs OpenMP and
        BLAS threads, which for this library's transforms is a measured loss;
        the loop caps them at one. An exported variable, or a
        ``parallel_config`` context, wins over that -- so the variables are
        cleared here first, or a runner that exports them tests its own
        environment instead."""
        import os

        from joblib import parallel_config

        from pygeoinf.parallel import parallel_map

        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)

        def threads(_):
            return os.environ.get("OMP_NUM_THREADS"), os.environ.get(
                "OPENBLAS_NUM_THREADS"
            )

        assert set(parallel_map(threads, range(4), n_jobs=2)) == {("1", "1")}
        with parallel_config(backend="loky", inner_max_num_threads=2):
            assert set(parallel_map(threads, range(4), n_jobs=2)) == {("2", "2")}

    def test_a_nested_loop_runs_serially_in_its_worker(self):
        """joblib would otherwise turn the inner request into threads inside
        the worker -- on a sphere, a crash. So a forwarded ``n_jobs`` can never
        produce threads."""
        import os
        import threading

        from pygeoinf.parallel import parallel_map

        def inner(_):
            return set(
                parallel_map(
                    lambda j: (os.getpid(), threading.current_thread().name),
                    range(3),
                    n_jobs=3,
                )
            )

        for where in parallel_map(inner, range(2), n_jobs=2):
            assert len(where) == 1
            ((pid, thread),) = where
            assert pid != os.getpid()
            assert thread == "MainThread"

    def test_a_context_chooses_the_backend(self):
        """The loops pass only ``n_jobs``; everything else is joblib's
        ``parallel_config``, which is how a threading backend -- safe for
        NumPy-bound work -- or a cluster is chosen."""
        import threading

        from joblib import parallel_config

        from pygeoinf.parallel import parallel_map

        with parallel_config(backend="threading"):
            kinds = set(
                parallel_map(
                    lambda i: type(threading.current_thread()).__name__,
                    range(4),
                    n_jobs=2,
                )
            )
        assert kinds == {"DummyProcess"}


class TestAMarginalsFactorMatchesItsCovariance:
    """``marginal`` gives a diagonal block its square root as a covariance
    factor, so that the marginal can still be sampled. On a non-diagonal metric
    that root is not one: ``L`` with component matrix ``diag(r)`` has adjoint
    ``G^-1 diag(r) G``, so ``L L*`` is ``diag(r) G^-1 diag(r) G`` and equals
    ``diag(r^2)`` only when the two commute. The sampler is what would be
    wrong, and nothing would say so.
    """

    @staticmethod
    def build(space, values):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        return DiagonalLinearOperator(space, values).with_traits(
            Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
        )

    @staticmethod
    def joint(first, second, blocks):
        from pygeoinf.algebra.direct_sum import BlockLinearOperator, DirectSum
        from pygeoinf.algebra.operators import LinearOperator as _Operator

        total = DirectSum([first, second])
        zero_upper = _Operator.zero(second, codomain=first)
        zero_lower = _Operator.zero(first, codomain=second)
        covariance = BlockLinearOperator(
            [[blocks[0], zero_upper], [zero_lower, blocks[1]]]
        ).with_traits(Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE)
        return total, GaussianMeasure(total, covariance=covariance)

    def test_on_a_diagonal_metric_the_factor_is_kept(self):
        first, second = make_weighted_space(), make_weighted_space()
        values = np.linspace(1.0, 2.0, first.dim)
        total, measure = self.joint(
            first,
            second,
            [self.build(first, values), self.build(second, values)],
        )
        marginal = measure.marginal(0)

        assert marginal.can_sample
        factor = marginal.covariance_factor
        assert (factor @ factor.adjoint).matrix(form="components") == pytest.approx(
            np.diag(values)
        )

    def test_on_a_dense_metric_it_is_not_offered(self):
        """Because there it is not a factor of anything."""
        first, second = make_dense_metric_space(4), make_dense_metric_space(4)
        values = np.linspace(1.0, 2.0, 4)
        total, measure = self.joint(
            first,
            second,
            [self.build(first, values), self.build(second, values)],
        )
        marginal = measure.marginal(0)

        assert marginal.covariance.matrix(form="components") == pytest.approx(
            np.diag(values)
        )
        assert marginal.covariance_factor is None
        # ...and the reason: the root would not have been one
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        root = DiagonalLinearOperator(first, np.sqrt(values))
        product = (root @ root.adjoint).matrix(form="components")
        assert not np.allclose(product, np.diag(values))


class TestSaddlepoint:
    """The Lugannani-Rice approximation to the weighted chi-square, beside
    Imhof."""

    def test_it_converges_to_the_exact_chi_square(self):
        """On equal weights the error falls like one over the number of
        terms; the public routine handles that case exactly, so this goes
        through the approximation itself."""
        from scipy.stats import chi2

        from pygeoinf.numerics.quadratic_forms import _saddlepoint

        previous = None
        for n in (4, 16, 64, 256):
            worst = max(
                abs(_saddlepoint(np.ones(n), chi2.ppf(level, n)) - level) / (1 - level)
                for level in (0.5, 0.9, 0.99, 0.999)
            )
            if previous is not None:
                assert worst < previous / 3.0
            previous = worst
        assert previous < 1e-5

    def test_it_agrees_with_imhof_and_is_far_cheaper(self):
        from pygeoinf.numerics.quadratic_forms import (
            weighted_chi2_cdf,
            weighted_chi2_quantile,
        )

        weights = 1.0 / np.arange(1, 65) ** 2
        for level in (0.9, 0.99, 0.999):
            value = weighted_chi2_quantile(weights, level, method="imhof")
            assert weighted_chi2_cdf(
                weights, value, method="saddlepoint"
            ) == pytest.approx(level, abs=2e-3)
        # And the quantile by the saddlepoint is a root find on it.
        assert weighted_chi2_quantile(
            weights, 0.95, method="saddlepoint"
        ) == pytest.approx(
            weighted_chi2_quantile(weights, 0.95, method="imhof"), rel=5e-3
        )

    def test_the_mean_and_the_extremes_are_handled(self):
        from pygeoinf.numerics.quadratic_forms import weighted_chi2_cdf

        weights = np.array([3.0, 1.0, 0.5])
        at_mean = weighted_chi2_cdf(weights, float(weights.sum()), method="saddlepoint")
        assert 0.4 < at_mean < 0.7
        assert weighted_chi2_cdf(weights, 1e-9, method="saddlepoint") == pytest.approx(
            0.0, abs=1e-6
        )
        assert weighted_chi2_cdf(weights, 1e3, method="saddlepoint") == pytest.approx(
            1.0, abs=1e-9
        )
        assert weighted_chi2_cdf(weights, 0.0, method="saddlepoint") == 0.0


class TestTheFunctionSpaceMarkerGatesDensities:
    """On a space that discretises functions, a density against the space's
    own volume measure is an artefact of the truncation, so the density
    family refuses without ``unsafe=True``, as point evaluation refuses
    below the order that admits it. On an
    intrinsically finite space nothing changes."""

    @staticmethod
    def function_space():
        from pygeoinf.symmetric_space import Sobolev

        return Sobolev((16,), 2.0, 0.3)

    def test_the_marker_and_its_propagation(self):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator
        from pygeoinf.algebra.direct_sum import DirectSum
        from pygeoinf.algebra.spaces import MassWeightedSpace

        space = self.function_space()
        finite = EuclideanSpace(3)
        assert space.is_function_space
        assert not finite.is_function_space
        assert DirectSum([space, finite]).is_function_space
        assert not DirectSum([finite, finite]).is_function_space
        mass = DiagonalLinearOperator(finite, np.array([1.0, 2.0, 3.0]))
        assert not MassWeightedSpace(finite, mass).is_function_space

    @staticmethod
    def _identity_mass(space):
        return LinearOperator.identity(space).with_traits(
            Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
        )

    def test_a_space_without_coordinates_carries_the_marker(self, rng):
        """The marker is on ``HilbertSpace`` itself. It was on
        ``CoordinateSpace``, so every density on a backend's coordinate-free
        space raised ``AttributeError``, and so did a direct sum or a
        mass-weighted space built over one."""
        from pygeoinf.algebra.direct_sum import DirectSum
        from pygeoinf.algebra.spaces import MassWeightedSpace

        opaque = OpaqueSpace(np.array([1.0, 2.0, 3.0]))
        assert not opaque.is_function_space
        assert not DirectSum([opaque, EuclideanSpace(2)]).is_function_space
        assert DirectSum([self.function_space(), opaque]).is_function_space
        weighted = MassWeightedSpace(opaque, self._identity_mass(opaque))
        assert not weighted.is_function_space

        identity = self._identity_mass(opaque)
        measure = GaussianMeasure(opaque, covariance=identity, precision=identity)
        x = opaque.random(rng=rng)
        assert measure.log_density(x) == pytest.approx(
            -0.5 * measure.mahalanobis_squared(x)
        )

    def test_a_mass_weighted_space_takes_its_base_marker_without_coordinates(self):
        """The delegation is on ``MassWeightedSpace`` itself, not only on its
        coordinate variant, so a coordinate-free base that discretises
        functions is still one after reweighting."""
        from pygeoinf.algebra.spaces import MassWeightedSpace

        class OpaqueFunctions(OpaqueSpace):
            @property
            def is_function_space(self) -> bool:
                return True

        base = OpaqueFunctions(np.array([1.0, 2.0]))
        weighted = MassWeightedSpace(base, self._identity_mass(base))
        assert type(weighted) is MassWeightedSpace
        assert weighted.is_function_space

    def test_the_density_family_refuses_and_unsafe_proceeds(self, rng):
        space = self.function_space()
        measure = space.sobolev_measure(2.0, 0.3)
        x = measure.sample(rng=rng)

        for call in (
            lambda **k: measure.log_density(x, **k),
            lambda **k: measure.grad_log_density(x, **k),
            lambda **k: measure.mahalanobis_squared(x, **k),
            lambda **k: measure.log_normalizing_constant(**k),
            lambda **k: measure.credible_set(level=0.9, **k),
        ):
            with pytest.raises(ValueError, match="discretises a function space"):
                call()
            call(unsafe=True)

    def test_a_finite_space_is_untouched(self, rng):
        space = make_dense_metric_space(4)
        measure = GaussianMeasure.from_standard_deviation(space, 1.5)
        x = measure.sample(rng=rng)
        assert measure.log_density(x) == pytest.approx(
            -0.5 * measure.mahalanobis_squared(x)
        )
        measure.credible_set(level=0.9)

    def test_the_mixture_is_gated_too(self, rng):
        from pygeoinf.probability import GaussianMixture

        space = self.function_space()
        components = [
            space.sobolev_measure(2.0, 0.3),
            space.sobolev_measure(2.0, 0.5),
        ]
        mixture = GaussianMixture(components, weights=np.array([0.5, 0.5]))
        x = mixture.sample(rng=rng)
        with pytest.raises(ValueError, match="discretises a function space"):
            mixture.log_density(x)
        with pytest.raises(ValueError, match="discretises a function space"):
            mixture.marginal_probabilities(x)
        probabilities = mixture.marginal_probabilities(x, unsafe=True)
        assert probabilities.sum() == pytest.approx(1.0)


def test_an_identity_covariance_samples_without_a_factor(rng):
    """The identity is its own factor, so a white measure can be drawn from."""
    from pygeoinf.algebra.operators import LinearOperator
    from pygeoinf.probability.gaussian import GaussianMeasure

    from .conftest import make_dense_metric_space

    space = make_dense_metric_space(4)
    identity = LinearOperator.identity(space)
    measure = GaussianMeasure(space, covariance=identity, precision=identity)
    assert measure.can_sample
    draw = measure.sample(rng=rng)
    assert space.to_components(draw).shape == (space.dim,)


class TestHardeningsAreGatedOnFunctionSpaces:
    """The credible ellipsoid is a Mahalanobis set, so on a space that
    discretises functions it is refused by name without ``unsafe=True``, as
    the density family is; the ambient ball, a norm bound, is not gated,
    and the weakened ellipsoid is gated only where it is the credible
    set."""

    @staticmethod
    def measure():
        from pygeoinf.symmetric_space.circle import Sobolev

        space = Sobolev(16, 2.0, 0.2)
        assert space.is_function_space
        return space, GaussianMeasure.from_standard_deviation(space, 1.0, unsafe=True)

    def test_the_credible_set_is_refused_without_unsafe(self):
        space, mu = self.measure()
        with pytest.raises(ValueError, match="refused on"):
            mu.credible_set(level=0.9)
        ellipsoid = mu.credible_set(level=0.9, unsafe=True)
        assert ellipsoid.contains(space.zero())

    def test_the_ambient_ball_needs_no_unsafe(self):
        space, mu = self.measure()
        ball = mu.ambient_ball(level=0.9)
        assert ball.contains(space.zero())


class TestZeroExpectation:
    def test_it_says_whether_a_mean_was_supplied(self, rng):
        space = make_weighted_space()
        centred = GaussianMeasure.from_standard_deviation(space, 1.0)
        assert centred.has_zero_expectation
        shift = space.random(rng=rng)
        moved = centred.translate(shift)
        assert not moved.has_zero_expectation
        assert space.norm(space.subtract(moved.expectation, shift)) < 1e-14
        explicit = GaussianMeasure.from_standard_deviation(
            space, 1.0, expectation=space.zero()
        )
        assert not explicit.has_zero_expectation

    def test_the_algebra_keeps_a_centred_measure_centred(self, rng):
        space = make_weighted_space()
        centred = GaussianMeasure.from_standard_deviation(space, 1.0)
        operator = LinearOperator.from_matrix(
            space, space, np.diag(np.arange(1.0, space.dim + 1)), form="components"
        )
        assert centred.affine_map(operator).has_zero_expectation
        assert (2.0 * centred).has_zero_expectation
        assert (centred + centred).has_zero_expectation
        shift = space.random(rng=rng)
        assert not centred.affine_map(operator, translation=shift).has_zero_expectation
        moved = centred.translate(shift)
        assert not (2.0 * moved).has_zero_expectation
        assert not (centred + moved).has_zero_expectation
        assert not moved.affine_map(operator).has_zero_expectation
        assert (
            space.norm(
                space.subtract(moved.affine_map(operator).expectation, operator(shift))
            )
            < 1e-12
        )

    def test_a_product_of_centred_factors_is_centred(self, rng):
        space = make_weighted_space()
        centred = GaussianMeasure.from_standard_deviation(space, 1.0)
        product = GaussianMeasure.from_product([centred, centred])
        assert product.has_zero_expectation
        assert product.marginal(0).has_zero_expectation
        correlated = GaussianMeasure.from_product(
            [centred, centred], correlation=np.array([[1.0, 0.5], [0.5, 1.0]])
        )
        assert correlated.has_zero_expectation
        moved = centred.translate(space.random(rng=rng))
        mixed = GaussianMeasure.from_product([centred, moved])
        assert not mixed.has_zero_expectation
        assert not mixed.marginal(1).has_zero_expectation

    def test_a_centred_product_can_be_tensored(self):
        space = make_weighted_space()
        centred = GaussianMeasure.from_standard_deviation(space, 1.0)
        product = GaussianMeasure.from_product([centred, centred])
        time = GaussianMeasure.from_standard_deviation(EuclideanSpace(4), 1.0)
        measure = GaussianMeasure.from_tensor_product([product, time])
        assert measure.has_zero_expectation


class TestTheIdentityRefusalKeysOnTheMarker:
    def test_a_function_space_that_is_not_a_module_is_refused(self):
        class Discretization(EuclideanSpace):
            @property
            def is_function_space(self) -> bool:
                return True

        space = Discretization(5)
        with pytest.raises(ValueError, match="not trace class"):
            GaussianMeasure.from_standard_deviation(space, 1.0)
        GaussianMeasure.from_standard_deviation(space, 1.0, unsafe=True)


class TestATruncatedSpectrumWarns:
    def test_the_randomized_route_says_what_it_dropped(self, rng):
        X = make_dense_metric_space(20)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 20), form="galerkin")
        with pytest.warns(UserWarning, match="of the trace"):
            mu.ambient_ball(level=0.9, method="randomized", rank=3, rng=rng)

    def test_at_full_rank_there_is_nothing_to_warn_of(self):
        """Every eigenvalue kept means nothing dropped. A spectrum dominated by
        a few modes is where a 32-probe trace estimate scatters most, and where
        comparing against it would warn on some seeds."""
        import warnings

        from pygeoinf.algebra.spaces import EuclideanSpace

        X = EuclideanSpace(64)
        spectrum = 1.0 / (1.0 + np.arange(64.0)) ** 4
        mu = GaussianMeasure.from_covariance_matrix(
            X, np.diag(spectrum), form="components"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for seed in range(20):
                mu.ambient_ball(
                    level=0.9,
                    method="randomized",
                    rank=64,
                    rng=np.random.default_rng(seed),
                )


class TestACorrelatedProduct:
    """Factors tied through their latent white noise by a correlation
    matrix: marginals unchanged, cross blocks ``R_ij L_i L_j*``."""

    @staticmethod
    def factors():
        X = EuclideanSpace(5)
        a = GaussianMeasure.from_standard_deviations(X, np.linspace(0.5, 1.5, 5))
        b = GaussianMeasure.from_standard_deviations(X, np.linspace(2.0, 0.4, 5))
        return X, a, b

    def test_the_marginals_and_the_cross_block(self, rng):
        from pygeoinf.testing import check_measure

        X, a, b = self.factors()
        rho = 0.6
        joint = GaussianMeasure.from_product(
            [a, b], correlation=np.array([[1.0, rho], [rho, 1.0]])
        )
        check_measure(joint, rng=rng)
        x, y = X.random(rng=rng), X.random(rng=rng)
        image = joint.covariance((x, X.zero()))
        assert image[0] == pytest.approx(a.covariance(x))
        assert image[1] == pytest.approx(
            rho * b.covariance_factor(a.covariance_factor.adjoint(x))
        )
        image = joint.covariance((X.zero(), y))
        assert image[1] == pytest.approx(b.covariance(y))

    def test_the_identity_is_the_independent_product(self, rng):
        X, a, b = self.factors()
        tied = GaussianMeasure.from_product([a, b], correlation=np.eye(2))
        free = GaussianMeasure.from_product([a, b])
        v = (X.random(rng=rng), X.random(rng=rng))
        assert tied.covariance(v)[0] == pytest.approx(free.covariance(v)[0])
        assert tied.covariance(v)[1] == pytest.approx(free.covariance(v)[1])

    def test_the_precision_inverts_the_covariance(self, rng):
        X, a, b = self.factors()
        joint = GaussianMeasure.from_product(
            [a, b], correlation=np.array([[1.0, -0.4], [-0.4, 1.0]])
        )
        assert joint.precision is not None
        v = (X.random(rng=rng), X.random(rng=rng))
        back = joint.precision(joint.covariance(v))
        assert back[0] == pytest.approx(v[0]) and back[1] == pytest.approx(v[1])

    def test_draws_carry_the_correlation(self, rng):
        X, a, b = self.factors()
        joint = GaussianMeasure.from_product(
            [a, b], correlation=np.array([[1.0, 0.9], [0.9, 1.0]])
        )
        draws = joint.samples(2000, rng=rng)
        first = np.array([d[0][0] / 0.5 for d in draws])
        second = np.array([d[1][0] / 2.0 for d in draws])
        assert np.corrcoef(first, second)[0, 1] == pytest.approx(0.9, abs=0.05)

    def test_factors_on_different_spaces_are_refused(self):
        """Modes of different spaces have nothing in common to tie: a
        correlation between them is refused by name."""
        from pygeoinf.symmetric_space.circle import Sobolev

        A, B = Sobolev(16, 2.0, 0.2), Sobolev(16, 1.5, 0.4)
        a, b = A.sobolev_measure(2.0, 0.2), B.sobolev_measure(2.0, 0.4)
        with pytest.raises(ValueError, match="same domain"):
            GaussianMeasure.from_product(
                [a, b], correlation=np.array([[1.0, 0.5], [0.5, 1.0]])
            )

    def test_what_is_refused(self):
        X, a, b = self.factors()
        with pytest.raises(ValueError, match="unit diagonal"):
            GaussianMeasure.from_product(
                [a, b], correlation=np.array([[2.0, 0.0], [0.0, 1.0]])
            )
        with pytest.raises(ValueError, match="positive semidefinite"):
            GaussianMeasure.from_product(
                [a, b], correlation=np.array([[1.0, 1.5], [1.5, 1.0]])
            )
        with pytest.raises(ValueError, match="one row per factor"):
            GaussianMeasure.from_product([a, b], correlation=np.eye(3))
        Y = EuclideanSpace(3)
        c = GaussianMeasure.from_standard_deviation(Y, 1.0)
        with pytest.raises(ValueError, match="same domain"):
            GaussianMeasure.from_product([a, c], correlation=np.eye(2))


def _sampler_only(rng):
    """A measure with a nonzero mean that samples through a callable: the
    conditioning of a prior on a dense metric, which has no covariance
    factor. Returned with the prior and the space."""
    X = make_dense_metric_space(3)
    line = EuclideanSpace(1)
    prior = GaussianMeasure.from_covariance_matrix(
        X,
        spd(rng, 3),
        form="galerkin",
        expectation=X.from_components(np.array([10.0, -4.0, 3.0])),
    )
    reading = LinearOperator.from_matrix(
        X, line, np.array([[0.0, 0.0, 1.0]]), form="components"
    )
    noise = GaussianMeasure.from_standard_deviation(line, 0.1)
    posterior = prior.condition(reading, np.array([5.0]), noise=noise)
    return X, prior, posterior


class TestDerivedSamplersDrawAboutTheirOwnMean:
    """A measure that samples through a callable hands the algebra its centered
    fluctuation, and every measure built from it draws about its own
    expectation, not about that plus the source's. Only the draws show it:
    the expectations are right either way."""

    OPERATIONS = ["translate", "push_forward", "sum", "product", "scale", "marginal"]

    @staticmethod
    def derived(operation, X, prior, posterior):
        if operation == "translate":
            return posterior.translate(X.from_components(np.array([1.0, 2.0, -3.0])))
        if operation == "push_forward":
            matrix = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
            B = LinearOperator.from_matrix(
                X, EuclideanSpace(2), matrix, form="components"
            )
            return B @ posterior
        if operation == "sum":
            return posterior + prior
        if operation == "product":
            return GaussianMeasure.from_product([posterior, prior])
        if operation == "scale":
            return 2.0 * posterior
        return GaussianMeasure.from_product([posterior, prior]).marginal(0)

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_the_draws_have_the_declared_moments(self, operation, rng):
        X, prior, posterior = _sampler_only(rng)
        assert posterior.covariance_factor is None and posterior.can_sample
        measure = self.derived(operation, X, prior, posterior)
        assert measure.can_sample
        check_measure(measure, rng=rng, samples=6000)

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_the_sample_mean_is_the_expectation(self, operation, rng):
        X, prior, posterior = _sampler_only(rng)
        measure = self.derived(operation, X, prior, posterior)
        space = measure.domain
        drawn = measure.sample_expectation(4000, rng=rng)
        distance = space.norm(space.subtract(drawn, measure.expectation))
        assert distance < 0.05 * space.norm(measure.expectation)

    @staticmethod
    def point_problem(rng):
        from pygeoinf.inference.problem import LinearForwardProblem
        from pygeoinf.symmetric_space.circle import Sobolev

        X = Sobolev(32, 1.0, 0.3)
        A = X.point_evaluation_operator([np.array([t]) for t in (0.5, 1.5, 3.0, 4.5)])
        noise = GaussianMeasure.from_standard_deviation(A.codomain, 0.1)
        mean = X.scale(3.0, X.sobolev_measure(2.0, 0.3).sample(rng=rng))
        prior = X.sobolev_measure(2.0, 0.3, expectation=mean)
        return X, A, LinearForwardProblem(A, error=noise), prior

    def test_the_joint_measure_of_a_posterior(self, rng):
        from pygeoinf.inference.gaussian import LinearGaussianInversion

        X, A, problem, prior = self.point_problem(rng)
        posterior = LinearGaussianInversion(problem, prior)(np.full(4, 2.0))
        joint = problem.joint_measure(posterior)
        data = A.codomain
        predicted = A(posterior.expectation)
        assert data.to_components(joint.expectation[1]) == pytest.approx(
            data.to_components(predicted)
        )
        drawn = joint.sample_expectation(3000, rng=rng)[1]
        assert np.max(np.abs(drawn - predicted)) < 0.05 * np.max(np.abs(predicted))
        check_measure(joint, rng=rng, samples=3000, rtol=0.15)

    def test_the_data_measure_of_a_prior_with_a_mean(self, rng):
        X, A, problem, prior = self.point_problem(rng)
        measure = problem.data_measure_from_model_measure(prior)
        predicted = A(prior.expectation)
        drawn = measure.sample_expectation(4000, rng=rng)
        spread = np.sqrt(np.max(np.diag(measure.covariance.matrix(form="components"))))
        assert np.max(np.abs(drawn - predicted)) < 6.0 * spread / np.sqrt(4000)
        check_measure(measure, rng=rng, samples=6000)


class TestTheCorrelatedPrecisionWhateverTheRoot:
    """A precision factor is fixed only up to a unitary on the left, so the
    correlated product cannot take each factor's for the inverse of its
    covariance factor: ``-1.0 * a`` keeps ``a``'s and negates its covariance
    factor, and a hand-built pair may carry any rotation of the inverse."""

    @staticmethod
    def rotated(X, rng):
        """A Cholesky factor of a Galerkin matrix with a rotated inverse root."""
        galerkin = spd(rng, X.dim)
        root = np.linalg.cholesky(galerkin)
        rotation, _ = np.linalg.qr(rng.standard_normal((X.dim, X.dim)))
        latent = EuclideanSpace(X.dim)
        factor = LinearOperator.from_matrix(latent, X, root, form="galerkin")
        inverse = LinearOperator.from_matrix(
            X,
            latent,
            rotation @ np.linalg.solve(root, X.gram_matrix()),
            form="components",
        )
        return GaussianMeasure(X, covariance_factor=factor, precision_factor=inverse)

    @pytest.mark.parametrize("case", ["negated", "rotated"])
    def test_the_precision_inverts_the_covariance(self, case, rng):
        X = make_dense_metric_space(3)
        a = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        b = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        first = -1.0 * a if case == "negated" else self.rotated(X, rng)
        check_measure(first, rng=rng, samples=2000)
        joint = GaussianMeasure.from_product(
            [first, b], correlation=np.array([[1.0, 0.6], [0.6, 1.0]])
        )
        assert joint.precision is not None
        space = joint.domain
        for _ in range(3):
            v = space.random(rng=rng)
            back = joint.precision(joint.covariance(v))
            assert space.norm(space.subtract(back, v)) < 1e-10 * space.norm(v)
        check_measure(joint, rng=rng, samples=4000)

    def test_a_factor_that_is_not_invertible_gets_no_precision(self, rng):
        """A factor with more latent directions than the space has a right
        inverse but no inverse; the product then has no precision rather
        than a wrong one."""
        X = EuclideanSpace(3)
        wide = LinearOperator.from_matrix(
            EuclideanSpace(3),
            X,
            np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            form="components",
        )
        a = GaussianMeasure(X, covariance_factor=wide)
        b = GaussianMeasure.from_standard_deviation(X, 1.0)
        joint = GaussianMeasure.from_product(
            [a, b], correlation=np.array([[1.0, 0.3], [0.3, 1.0]])
        )
        assert joint.precision is None
        assert (
            GaussianMeasure.from_product(
                [b, b], correlation=np.array([[1.0, 0.3], [0.3, 1.0]])
            ).precision
            is not None
        )


class TestTheCheckSeesThePrecision:
    """A wrong precision changes no draw, so ``check_measure`` compares the
    operators a measure carries with its covariance before drawing."""

    def test_a_precision_that_does_not_invert_the_covariance_fails(self, rng):
        X = make_dense_metric_space(3)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        report = check_measure(mu, rng=rng, samples=2000)
        assert "the precision inverts the covariance" in report.defects
        wrong = GaussianMeasure(
            X, covariance_factor=mu.covariance_factor, precision=2.0 * mu.precision
        )
        with pytest.raises(AssertionError, match="precision inverts the covariance"):
            check_measure(wrong, rng=rng, samples=2000)

    def test_a_factor_that_does_not_square_to_the_covariance_fails(self, rng):
        X = make_dense_metric_space(3)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        nu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        mixed = GaussianMeasure(
            X, covariance=mu.covariance, covariance_factor=nu.covariance_factor
        )
        with pytest.raises(AssertionError, match="factor squares to the covariance"):
            check_measure(mixed, rng=rng, samples=2000)

    def test_a_precision_factor_that_does_not_square_to_the_precision_fails(self, rng):
        X = make_dense_metric_space(3)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        mixed = GaussianMeasure(
            X,
            covariance_factor=mu.covariance_factor,
            precision=mu.precision,
            precision_factor=2.0 * mu.precision_factor,
        )
        with pytest.raises(AssertionError, match="precision factor squares"):
            check_measure(mixed, rng=rng, samples=2000)

    def test_atol_is_an_absolute_allowance(self, rng):
        X = make_dense_metric_space(3)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        wrong = GaussianMeasure(
            X,
            covariance_factor=mu.covariance_factor,
            precision=1.2 * mu.precision,
        )
        check_measure(wrong, rng=rng, samples=2000, rtol=0.08, atol=10.0)


class Claimed(ProbabilityMeasure):
    """Draws of one measure under the declared moments of another."""

    def __init__(self, drawn, expectation, covariance):
        super().__init__(drawn.domain)
        self._drawn = drawn
        self._expectation = expectation
        self._covariance = covariance

    def sample(self, *, rng=None):
        return self._drawn.sample(rng=rng)

    @property
    def expectation(self):
        return self._expectation

    @property
    def covariance(self):
        return self._covariance


def point_mass(space, point):
    """The measure whose every draw is *point*."""
    return PushForwardMeasure(
        GaussianMeasure.from_standard_deviation(space, 1.0),
        Operator.from_callables(space, space, lambda x: point),
    )


def half_a_deviation(measure, direction):
    """The shift that moves a projection on *direction* by half its standard
    deviation under *measure*."""
    image = measure.covariance(direction)
    return 0.5 * image / np.sqrt(measure.domain.inner_product(image, direction))


class TestTheMomentChecksAreTheSameInAnyUnits:
    """``check_measure`` and ``check_scheme`` allow for sampling error and for
    rounding at the subject's own scale, and for nothing absolute. A state
    in units ``1e8`` or ``1e16`` times larger is then the same check: what
    passes still passes, what fails still fails, and the defects, which are
    ratios, are the same numbers."""

    UNITS = (1.0, 1e-8, 1e-16)

    @staticmethod
    def measures(unit, *, distance=1.0):
        """A Gaussian on a dense metric with every length scaled by *unit*,
        and two false claims about its draws: twice its covariance, and its
        expectation moved half a standard deviation along the first probe.
        Its expectation is some *distance* standard deviations from the
        origin."""
        space = make_dense_metric_space(3)
        mean = distance * unit * np.array([0.3, -1.1, 0.7])
        true = GaussianMeasure.from_covariance_matrix(
            space,
            unit**2 * spd(np.random.default_rng(1), 3),
            form="galerkin",
            expectation=mean,
        )
        doubled = Claimed(true, mean, 2.0 * true.covariance)
        shift = half_a_deviation(true, space.basis_vector(0))
        return true, doubled, Claimed(true, mean + shift, true.covariance)

    @staticmethod
    def flat(unit):
        """A Gaussian with no variance along the first basis vector and an
        expectation that is not orthogonal to it, the full measure it was
        projected from, and that basis vector."""
        space = make_dense_metric_space(3)
        first = space.basis_vector(0)
        projector = LinearOperator.self_adjoint(
            space,
            lambda x: x
            - (space.inner_product(first, x) / space.squared_norm(first)) * first,
        )
        full = GaussianMeasure.from_covariance_matrix(
            space, unit**2 * spd(np.random.default_rng(1), 3), form="galerkin"
        )
        mean = unit * np.array([0.3, -1.1, 0.7])
        return full.affine_map(projector, translation=mean), full, first

    @staticmethod
    def schemes(unit, *, offset=None, word="OBAB"):
        """A Hamiltonian scheme over a Gaussian reference scaled by *unit*,
        and the same scheme with a last flow that breaks its invariance:
        one that halves the position's covariance, and one that moves the
        position by *offset*, by default half a standard deviation along
        the first basis vector."""
        from pygeoinf.algebra.operators import Functional
        from pygeoinf.sampling import Hamiltonian, SplittingScheme, Target
        from pygeoinf.sampling.flows import Flow

        space = make_dense_metric_space(3)
        reference = GaussianMeasure.from_covariance_matrix(
            space,
            unit**2 * spd(np.random.default_rng(1), 3),
            form="galerkin",
            expectation=unit * np.array([0.3, -1.1, 0.7]),
        )
        if offset is None:
            offset = half_a_deviation(reference, space.basis_vector(0))
        center = reference.expectation

        class Shrink(Flow):
            def apply(self, state, time, /, *, rng=None):
                about = center + (state.position - center) / np.sqrt(2.0)
                return state.moved(about, state.velocity), 0.0

        class Shift(Flow):
            def apply(self, state, time, /, *, rng=None):
                return state.moved(state.position + offset, state.velocity), 0.0

        def broken(flow):
            class Broken(Hamiltonian):
                def _build_flows(self):
                    return {**super()._build_flows(), "S": flow(self._target)}

                def with_target(self, target, /):
                    return Broken(target)

            return Broken

        target = Target(
            Functional.from_callables(
                space, lambda x: 0.0, gradient=lambda x: space.zero()
            ),
            reference,
        )
        return (
            reference,
            SplittingScheme(Hamiltonian(target), word, step=0.7),
            SplittingScheme(broken(Shrink)(target), word + "S", step=0.7),
            SplittingScheme(broken(Shift)(target), word + "S", step=0.7),
        )

    def test_check_measure_gives_one_verdict(self):
        defects = {}
        for unit in self.UNITS:
            true, doubled, shifted = self.measures(unit)
            defects[unit] = check_measure(
                true, rng=np.random.default_rng(3), samples=4000
            ).defects
            with pytest.raises(AssertionError, match="sample covariance matches"):
                check_measure(doubled, rng=np.random.default_rng(3), samples=4000)
            with pytest.raises(AssertionError, match="sample mean matches"):
                check_measure(shifted, rng=np.random.default_rng(3), samples=4000)
        for unit in self.UNITS[1:]:
            for axiom, defect in defects[1.0].items():
                assert defects[unit][axiom] == pytest.approx(defect, rel=1e-6)

    def test_check_measure_along_a_direction_of_no_variance(self):
        """The projections on that direction are the expectation's, to
        rounding and not exactly, and rounding at the size of the draws is
        all that is allowed there: an expectation off by a part in a million
        of that size is refused, and so is a variance of a part in a hundred
        million of the measure's own. Over several seeds, since rounding
        does not show on every draw."""
        for unit in self.UNITS:
            measure, full, first = self.flat(unit)
            space, mean = measure.domain, measure.expectation
            assert space.inner_product(measure.covariance(first), first) == 0.0
            draws = measure.samples(50, rng=np.random.default_rng(0))
            exact = space.inner_product(mean, first)
            assert any(space.inner_product(x, first) != exact for x in draws)
            for seed in range(6):
                check_measure(measure, rng=np.random.default_rng(seed), samples=4000)
            moved = Claimed(measure, mean + 1e-6 * unit * first, measure.covariance)
            with pytest.raises(AssertionError, match="sample mean matches"):
                check_measure(moved, rng=np.random.default_rng(0), samples=4000)
            thick = Claimed(measure + 1e-4 * full, mean, measure.covariance)
            with pytest.raises(AssertionError, match="sample covariance matches"):
                check_measure(thick, rng=np.random.default_rng(0), samples=4000)

    def test_a_distant_expectation_does_not_loosen_the_covariance(self):
        """The rounding allowed a covariance entry is at the size of the
        draws' variance and not of their norm, so a measure a hundred
        million standard deviations from the origin is held to its
        covariance all the same."""
        for unit in self.UNITS:
            true, doubled, _ = self.measures(unit, distance=1e8)
            check_measure(true, rng=np.random.default_rng(3), samples=4000)
            with pytest.raises(AssertionError, match="sample covariance matches"):
                check_measure(doubled, rng=np.random.default_rng(3), samples=4000)

    def test_check_measure_takes_an_absolute_allowance(self):
        """An *atol* is in the units of what is compared: one that covers
        the doubled covariance of a small state does nothing for the same
        claim about a large one."""
        _, small, _ = self.measures(1e-8)
        space = small.domain
        atol = max(
            space.inner_product(small.covariance(u), u)
            for u in (space.basis_vector(i) for i in range(3))
        )
        check_measure(small, rng=np.random.default_rng(3), samples=4000, atol=atol)
        _, large, _ = self.measures(1.0)
        with pytest.raises(AssertionError, match="sample covariance matches"):
            check_measure(large, rng=np.random.default_rng(3), samples=4000, atol=atol)

    def test_check_scheme_gives_one_verdict(self):
        from pygeoinf.testing import check_scheme

        defects = {}
        for unit in self.UNITS:
            _, sound, shrunk, shifted = self.schemes(unit)
            defects[unit] = check_scheme(
                sound, rng=np.random.default_rng(3), samples=2000
            ).defects
            with pytest.raises(AssertionError, match="covariance is invariant"):
                check_scheme(shrunk, rng=np.random.default_rng(3), samples=2000)
            with pytest.raises(AssertionError, match="mean is invariant"):
                check_scheme(shifted, rng=np.random.default_rng(3), samples=2000)
        for unit in self.UNITS[1:]:
            for axiom, defect in defects[1.0].items():
                assert defects[unit][axiom] == pytest.approx(defect, rel=1e-6)

    def test_check_scheme_along_a_direction_of_no_variance(self):
        """A reference with no variance along the probe: the step must
        leave the projection where it was, to rounding at the size of the
        states, and a drift of a part in a million of that size is
        refused."""
        from pygeoinf.algebra.operators import Functional
        from pygeoinf.sampling import PreconditionedOU, SplittingScheme, Target
        from pygeoinf.sampling.flows import Flow
        from pygeoinf.testing import check_scheme

        for unit in self.UNITS:
            reference, _, first = self.flat(unit)
            space = reference.domain
            target = Target(
                Functional.from_callables(
                    space, lambda x: 0.0, gradient=lambda x: space.zero()
                ),
                reference,
            )
            probe = point_mass(space, first)

            class Drift(Flow):
                def apply(self, state, time, /, *, rng=None, unit=unit, first=first):
                    moved = state.position + 1e-6 * unit * first
                    return state.moved(moved, state.velocity), 0.0

            class Drifting(PreconditionedOU):
                def _build_flows(self):
                    return {**super()._build_flows(), "S": Drift(self._target)}

                def with_target(self, target, /):
                    return Drifting(target)

            for seed in range(6):
                check_scheme(
                    SplittingScheme(PreconditionedOU(target), "O", step=0.7),
                    rng=np.random.default_rng(seed),
                    measure=probe,
                    samples=500,
                )
            with pytest.raises(AssertionError, match="mean is invariant"):
                check_scheme(
                    SplittingScheme(Drifting(target), "OS", step=0.7),
                    rng=np.random.default_rng(0),
                    measure=probe,
                    samples=500,
                )

    def test_check_scheme_takes_an_absolute_allowance(self):
        """As for a measure: an *atol* that covers the halved covariance of
        a small reference does nothing for a large one."""
        from pygeoinf.testing import check_scheme

        reference, _, small, _ = self.schemes(1e-8)
        space = reference.domain
        along = reference.sample(rng=np.random.default_rng(5))
        atol = space.inner_product(reference.covariance(along), along)
        check_scheme(
            small,
            rng=np.random.default_rng(3),
            measure=point_mass(space, along),
            samples=2000,
            atol=atol,
        )
        _, _, large, _ = self.schemes(1.0)
        with pytest.raises(AssertionError, match="covariance is invariant"):
            check_scheme(
                large,
                rng=np.random.default_rng(3),
                measure=point_mass(space, along),
                samples=2000,
                atol=atol,
            )


class TestACovarianceMatrixIsNotSymmetrizedIntoAnotherOne:
    """The representation mistake ``form=`` exists to catch is refused, not
    symmetrized into a different covariance."""

    def test_a_symmetric_component_matrix_on_a_weighted_space_is_refused(self, rng):
        W = make_weighted_space()
        with pytest.raises(ValueError, match="form='galerkin'"):
            GaussianMeasure.from_covariance_matrix(
                W, spd(rng, W.dim), form="components"
            )

    def test_a_non_symmetric_galerkin_matrix_is_refused(self, rng):
        W = make_weighted_space()
        skewed = spd(rng, W.dim) + 3.0 * np.triu(np.ones((W.dim, W.dim)), 1)
        with pytest.raises(ValueError, match="form='components'"):
            GaussianMeasure.from_covariance_matrix(W, skewed, form="galerkin")

    def test_round_off_is_symmetrized(self, rng):
        X = make_dense_metric_space(4)
        galerkin = spd(rng, 4)
        noisy = galerkin + 1e-13 * rng.standard_normal((4, 4))
        mu = GaussianMeasure.from_covariance_matrix(X, noisy, form="galerkin")
        assert mu.covariance.matrix(form="galerkin") == pytest.approx(
            0.5 * (noisy + noisy.T)
        )


class TestMarginalsKeepWhatTheJointHas:
    """A marginal draws whenever the joint does, and has a precision whenever
    the joint's is block diagonal."""

    def test_an_independent_product_of_invariant_measures(self, rng):
        from pygeoinf.symmetric_space.circle import Sobolev

        A, B = Sobolev(16, 1.0, 0.3), Sobolev(12, 2.0, 0.2)
        first, second = A.sobolev_measure(1.0, 0.3), B.sobolev_measure(2.0, 0.2)
        joint = GaussianMeasure.from_product([first, second])
        marginal = joint.marginal(1)
        assert marginal.can_sample and marginal.precision is not None
        check_measure(marginal, rng=rng, samples=4000)
        x = B.random(rng=rng)
        assert B.norm(
            B.subtract(marginal.covariance(x), second.covariance(x))
        ) < 1e-12 * B.norm(second.covariance(x))

    def test_a_correlated_product(self, rng):
        X = make_dense_metric_space(3)
        a = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        b = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        joint = GaussianMeasure.from_product(
            [a, b], correlation=np.array([[1.0, 0.5], [0.5, 1.0]])
        )
        marginal = joint.marginal(0)
        assert marginal.can_sample
        check_measure(marginal, rng=rng, samples=4000)

    def test_a_layered_prior(self, rng):
        from pygeoinf.interval import Layered

        space = Layered([0.0, 0.5, 1.0], 12, order=1.0, length_scale=0.2)
        prior = space.sobolev_measure(1.5)
        marginal = prior.marginal(0)
        assert marginal.can_sample and marginal.precision is not None
        check_measure(marginal, rng=rng, samples=3000, rtol=0.2)

    def test_a_product_keeps_its_precision_factor(self, rng):
        X = make_dense_metric_space(3)
        a = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        b = GaussianMeasure.from_covariance_matrix(X, spd(rng, 3), form="galerkin")
        joint = GaussianMeasure.from_product([a, b])
        assert joint.precision is not None and joint.precision_factor is not None
        check_measure(joint, rng=rng, samples=3000)
        marginal = joint.marginal(1)
        assert marginal.precision is not None
        assert marginal.precision_factor is not None
        check_measure(marginal, rng=rng, samples=3000)


def _components_covariance(measure):
    """The covariance in components, ``C_c`` with ``C x == C_c G x``."""
    space = measure.domain
    columns = np.array(
        [
            space.to_components(measure.covariance(space.basis_vector(k)))
            for k in range(space.dim)
        ]
    ).T
    return columns @ np.linalg.inv(space.gram_matrix())


def _schur_conditional(joint, key, given):
    """The conditional's mean and covariance in components, from the dense
    Schur complement of the joint's."""
    domain = joint.domain
    index = domain.index(key)
    starts = np.cumsum([0] + [summand.dim for summand in domain.subspaces])
    own = np.arange(starts[index], starts[index + 1])
    others = np.setdiff1d(np.arange(domain.dim), own)
    covariance = _components_covariance(joint)
    mean = domain.to_components(joint.expectation)
    values = domain.to_components(given)
    regression = covariance[np.ix_(own, others)] @ np.linalg.inv(
        covariance[np.ix_(others, others)]
    )
    return (
        mean[own] + regression @ (values[others] - mean[others]),
        covariance[np.ix_(own, own)] - regression @ covariance[np.ix_(others, own)],
    )


class TestTheConditionalOfASummand:
    """Every route to a summand's law given the others is the dense Schur
    complement of the joint covariance; the closed forms never condition."""

    @pytest.fixture
    def no_conditioning(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("the closed form conditioned")

        monkeypatch.setattr(GaussianMeasure, "condition", refuse)

    @staticmethod
    def assert_is_the_schur_complement(joint, key, rng):
        given = joint.sample(rng=rng)
        conditional = joint.conditional(key, given)
        mean, covariance = _schur_conditional(joint, key, given)
        space = conditional.domain
        scale = np.abs(covariance).max()
        assert space.to_components(conditional.expectation) == pytest.approx(
            mean, abs=1e-10 * max(1.0, np.abs(mean).max())
        )
        assert np.abs(_components_covariance(conditional) - covariance).max() < (
            1e-10 * scale
        )
        return conditional

    @staticmethod
    def latent_product(rng):
        Y = make_dense_metric_space(4)
        factors = [
            GaussianMeasure.from_standard_deviation(Y, s).translate(Y.random(rng=rng))
            for s in (1.0, 0.5, 2.0)
        ]
        correlation = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])
        return factors, GaussianMeasure.from_product(
            factors, correlation=correlation, labels=("u", "v", "w")
        )

    def test_a_spectrally_correlated_measure(self, rng, no_conditioning):
        from pygeoinf.symmetric_space.circle import Sobolev

        X = Sobolev(16, 1.0, 0.3)
        variances = (1.0 + np.arange(16)) ** -2.0
        decay = 0.8 * np.exp(-np.arange(16) / 10)
        blocks = np.array(
            [
                variances[k]
                * np.array(
                    [[1.0, decay[k], 0.3], [decay[k], 1.0, 0.2], [0.3, 0.2, 1.0]]
                )
                for k in range(16)
            ]
        )
        joint = X.correlated_measure(
            blocks,
            expectation=[X.random(rng=rng) for _ in range(3)],
            labels=("a", "b", "c"),
        )
        conditional = self.assert_is_the_schur_complement(joint, "b", rng)
        check_measure(conditional, rng=rng, samples=3000)

    def test_a_product_correlated_through_its_noises(self, rng, no_conditioning):
        _, joint = self.latent_product(rng)
        conditional = self.assert_is_the_schur_complement(joint, "u", rng)
        check_measure(conditional, rng=rng, samples=3000)

    def test_a_translated_product(self, rng, no_conditioning):
        _, joint = self.latent_product(rng)
        moved = joint.translate(joint.domain.random(rng=rng))
        self.assert_is_the_schur_complement(moved, 1, rng)

    def test_a_general_covariance(self, rng):
        _, product = self.latent_product(rng)
        domain = product.domain
        joint = GaussianMeasure.from_covariance_matrix(
            domain,
            spd(rng, domain.dim),
            form="galerkin",
            expectation=domain.random(rng=rng),
        )
        self.assert_is_the_schur_complement(joint, 1, rng)

    def test_an_independent_product_is_its_marginal(self, rng, no_conditioning):
        factors, _ = self.latent_product(rng)
        joint = GaussianMeasure.from_product(factors, labels=("u", "v", "w"))
        conditional = self.assert_is_the_schur_complement(joint, "w", rng)
        x = factors[2].domain.random(rng=rng)
        assert conditional.covariance(x) == pytest.approx(factors[2].covariance(x))

    def test_a_measure_off_a_direct_sum_is_refused(self, rng):
        mu = GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 1.0)
        with pytest.raises(ValueError, match="direct sum"):
            mu.conditional(0, EuclideanSpace(3).random(rng=rng))


class TestSmallerShouldFixes:
    def test_a_density_cannot_be_sampled_and_says_so(self, rng):
        from pygeoinf.algebra.operators import Functional
        from pygeoinf.probability import AbsolutelyContinuousMeasure

        X = EuclideanSpace(3)
        reference = GaussianMeasure.from_standard_deviation(X, 1.0)
        measure = AbsolutelyContinuousMeasure(
            reference, Functional.from_callables(X, lambda x: 0.0)
        )
        assert not measure.can_sample
        assert not (2.0 * measure).can_sample
        A = LinearOperator.from_matrix(X, X, np.eye(3), form="components")
        assert not measure.push_forward(A).can_sample

    def test_a_diagonal_covariance_brings_its_factor_and_precision(self, rng):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator

        for X in (EuclideanSpace(3), make_weighted_space()):
            values = np.linspace(1.0, 2.0, X.dim)
            for covariance in (
                DiagonalLinearOperator(X, values),
                0.25 * LinearOperator.identity(X),
            ):
                mu = GaussianMeasure(X, covariance=covariance)
                assert mu.can_sample and mu.precision is not None
                check_measure(mu, rng=rng, samples=4000)

    def test_a_hilbert_schmidt_norm_without_coordinates_is_not_guessed(self, rng):
        X = OpaqueSpace(np.array([1.0, 4.0, 9.0]))
        mu = GaussianMeasure.from_standard_deviation(X, 1.4)
        with pytest.raises(TypeError):
            mu.hilbert_schmidt_norm()
        assert mu.hilbert_schmidt_norm(method="stochastic", rng=rng) > 0.0

    def test_the_normalizing_constant_is_exact_or_refused(self, rng):
        X = make_dense_metric_space(5)
        galerkin = spd(rng, 5)
        mu = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")
        components = np.linalg.solve(X.gram_matrix(), galerkin)
        expected = -2.5 * np.log(2.0 * np.pi) - 0.5 * np.linalg.slogdet(components)[1]
        assert mu.log_normalizing_constant() == pytest.approx(expected, rel=1e-12)
        again = GaussianMeasure.from_covariance_matrix(X, galerkin, form="galerkin")
        with pytest.raises(ValueError, match="dense_limit"):
            again.log_normalizing_constant(dense_limit=4)
        opaque = OpaqueSpace(np.array([1.0, 4.0, 9.0]))
        with pytest.raises(ValueError, match="no exact route"):
            GaussianMeasure.from_standard_deviation(
                opaque, 1.0
            ).log_normalizing_constant()

    def test_one_name_per_route(self, rng):
        X = EuclideanSpace(4)
        a = GaussianMeasure.from_standard_deviations(X, np.linspace(1.0, 2.0, 4))
        b = GaussianMeasure.from_standard_deviations(X, np.linspace(2.0, 1.0, 4))
        exact = a.kl_divergence(b, method="dense")
        assert a.kl_divergence(b, method="diagonal") == pytest.approx(exact)
        with pytest.raises(ValueError, match="'diagonal'"):
            a.kl_divergence(b, method="spectral")
        assert a.ambient_ball(level=0.9, method="randomized", rank=4).radius > 0.0
        with pytest.raises(ValueError, match="Unknown method"):
            a.ambient_ball(level=0.9, method="spectral", rank=4)

    def test_the_sampling_routes_never_hold_the_draws(self, rng, monkeypatch):
        X = make_dense_metric_space(4)
        mu = GaussianMeasure.from_covariance_matrix(X, spd(rng, 4), form="galerkin")
        draws = mu.samples(500, rng=np.random.default_rng(3))
        squared = [X.squared_norm(X.subtract(x, mu.expectation)) for x in draws]

        def refuse(*args, **kwargs):
            raise AssertionError("the draws were materialized")

        monkeypatch.setattr(mu, "samples", refuse)
        ball = mu.ambient_ball(
            level=0.9, method="sampling", samples=500, rng=np.random.default_rng(3)
        )
        assert ball.radius == pytest.approx(np.sqrt(np.quantile(squared, 0.9)))

    def test_the_sampled_pointwise_variance_streams_the_same_draws(self, rng):
        from pygeoinf.symmetric_space.circle import Sobolev

        X = Sobolev(16, 1.0, 0.3)
        mu = X.sobolev_measure(1.0, 0.3)
        draws = mu.samples(40, rng=np.random.default_rng(4))
        expected = np.mean([x * x for x in draws], axis=0)
        variance = mu.sample_pointwise_variance(40, rng=np.random.default_rng(4))
        assert variance == pytest.approx(expected)

    def test_a_level_is_validated_before_any_draw(self):
        mu = GaussianMeasure.from_standard_deviation(EuclideanSpace(3), 1.0)
        for level in (0.0, 1.0, 1.5):
            with pytest.raises(ValueError, match="level"):
                mu.ambient_ball(level=level, method="sampling")

    def test_a_measure_can_be_negated(self, rng):
        X = make_weighted_space()
        mu = GaussianMeasure.from_standard_deviation(
            X, 1.0, expectation=X.from_components(np.array([1.0, 2.0, 3.0, 4.0]))
        )
        negated = -mu
        assert X.to_components(negated.expectation) == pytest.approx(
            -X.to_components(mu.expectation)
        )
