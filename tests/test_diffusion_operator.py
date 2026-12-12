"""
The divergence-form operator ``-div(a grad u)`` on the symmetric spaces.

Every symmetric space builds it from an identity in the Laplacian and grid
products; a periodic box builds it directly from its derivatives, with a
block on the self-conjugate modes that the derivative cannot carry. Each is
held to what is computed another way: a spectral derivative by FFT,
independent of the package, on the circle and the torus; a closed form on
the sphere; the Laplacian at a constant coefficient; the other form; and its
symmetry and sign as a dense matrix, with the identity form on a rough
coefficient as the negative control for the sign.
"""

import numpy as np
import pytest

from pygeoinf.symmetric_space import box, circle, torus
from pygeoinf.symmetric_space.base import SymmetricSpace
from pygeoinf.testing import check_operator
from pygeoinf.traits import Traits

from .conftest import values

ROUNDING = 1e-12


def fft_diffusion(a, u, lengths):
    """``-div(a grad u)`` on a periodic grid by FFT, the product on the grid.
    Independent of the package."""
    shape = u.shape
    rates = np.meshgrid(
        *[
            2.0 * np.pi * np.fft.fftfreq(n, d=length / n)
            for n, length in zip(shape, lengths)
        ],
        indexing="ij",
    )
    spectrum = np.fft.fftn(u)
    result = np.zeros(shape)
    for k in rates:
        flux = a * np.real(np.fft.ifftn(1j * k * spectrum))
        result -= np.real(np.fft.ifftn(1j * k * np.fft.fftn(flux)))
    return result


def relative(first, second):
    return np.max(np.abs(first - second)) / np.max(np.abs(second))


def rough_coefficient(space, rng):
    """A positive coefficient that varies from point to point of the grid."""
    shape = np.shape(space.grid_values(space.project_function(lambda _: 1.0)))
    return space.from_grid_values(np.exp(1.5 * rng.standard_normal(shape)))


def circle_fields(X):
    (length,) = X.lengths

    def wave(t):
        return 2.0 * np.pi * t / length

    a = X.project_function(
        lambda t: np.exp(0.8 * np.sin(wave(t)) + 0.4 * np.cos(3 * wave(t)))
    )
    u = X.project_function(lambda t: np.sin(3 * wave(t)) + 0.5 * np.cos(5 * wave(t)))
    return a, u


BOXES = [
    pytest.param(lambda: circle.Lebesgue(64), id="even circle"),
    pytest.param(lambda: circle.Lebesgue(65), id="odd circle"),
    pytest.param(lambda: torus.Lebesgue((8, 6)), id="even torus"),
    pytest.param(lambda: torus.Lebesgue((7, 9)), id="odd torus"),
]


class TestOnABox:
    @pytest.mark.parametrize("n", [64, 65])
    def test_on_a_circle_it_is_the_derivative_of_a_times_the_derivative(self, n):
        X = circle.Lebesgue(n)
        a, u = circle_fields(X)
        result = X.diffusion_operator(a)(u)
        assert relative(result, fft_diffusion(a, u, X.lengths)) < ROUNDING

    def test_on_a_torus_it_is_the_divergence_of_a_times_the_gradient(self):
        """With trigonometric polynomials whose products stay below each
        axis's Nyquist wavenumber. Above it the two computations take
        different conventions for a derivative the grid cannot resolve: the
        package's rotates a pair at an axis's Nyquist wavenumber by its
        representative's sign, which keeps ``D^T D`` the Laplacian, and the
        FFT's real part drops it."""
        X = torus.Lebesgue((16, 12))
        a = X.project_function(lambda p: 2.0 + 0.6 * np.cos(p[0]) * np.sin(2 * p[1]))
        u = X.project_function(
            lambda p: np.sin(2 * p[0]) * np.cos(p[1]) + np.cos(3 * p[1])
        )
        result = X.diffusion_operator(a)(u)
        assert relative(result, fft_diffusion(a, u, X.lengths)) < ROUNDING

    @pytest.mark.parametrize("make", BOXES)
    def test_a_constant_coefficient_gives_the_laplacian_scaled(self, make):
        X = make()
        operator = X.diffusion_operator(1.7).matrix(form="galerkin")
        laplacian = X.laplacian.matrix(form="galerkin")
        assert relative(operator, 1.7 * laplacian) < ROUNDING

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda: box.Interval(32, lower=0.0, upper=1.0), id="interval"),
            pytest.param(
                lambda: box.Lebesgue((16, 12), bounds=[(0, 1), (0, 2)]), id="box"
            ),
        ],
    )
    def test_a_constant_is_constant_across_a_bounded_boxs_padding(self, make):
        """Not a projection of the constant function, which a bounded box
        rolls off to zero across its padding: every form of a constant gives
        the one operator, the Laplacian scaled."""
        X = make()
        laplacian = X.laplacian.matrix(form="galerkin")
        for constant in (2, 2.0, np.float64(2.0), np.int64(2), np.array(2.0)):
            operator = X.diffusion_operator(constant).matrix(form="galerkin")
            assert relative(operator, 2.0 * laplacian) < ROUNDING

    def test_grid_values_of_another_shape_are_refused(self):
        X = torus.Lebesgue((8, 6))
        with pytest.raises(ValueError, match="shape"):
            X.diffusion_operator(np.ones(6))

    def test_a_coefficient_changed_later_does_not_change_the_operator(self, rng):
        X = circle.Lebesgue(16)
        a = X.project_function(lambda t: 2.0 + np.cos(t))
        operator = X.diffusion_operator(a)
        u = X.random(rng=rng)
        before = operator(u)
        X.axpy(0.5, X.random(rng=rng), a)
        assert np.array_equal(operator(u), before)

    def test_the_components_action_takes_a_stack(self, rng):
        """The action on a stack of component vectors, one a row, is the
        action on each."""
        X = circle.Lebesgue(16)
        action = X.diffusion_operator(rough_coefficient(X, rng))._components_action()
        stack = rng.standard_normal((3, X.dim))
        assert relative(action(stack), np.array([action(row) for row in stack])) < (
            ROUNDING
        )

    def test_the_nyquist_cosine_is_not_annihilated(self):
        """The negative control for the block on the self-conjugate modes:
        the derivative sends the Nyquist cosine to zero, and the direct form
        alone would too."""
        X = circle.Lebesgue(16)
        nyquist = X.component_of([8])
        cosine = X.from_components(np.eye(X.dim)[nyquist])
        assert X.norm(X.derivative_operator()(cosine)) == 0.0
        image = X.diffusion_operator(1.7)(cosine)
        rate = X.laplacian_eigenvalues[nyquist]
        assert rate > 0.0
        assert np.allclose(*values(X, image, X.multiply(1.7 * rate, cosine)))

    @pytest.mark.parametrize("make", BOXES)
    def test_it_is_symmetric_and_semidefinite_for_a_rough_coefficient(self, make, rng):
        X = make()
        matrix = X.diffusion_operator(rough_coefficient(X, rng)).matrix(form="galerkin")
        assert np.max(np.abs(matrix - matrix.T)) < ROUNDING * np.max(np.abs(matrix))
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        assert eigenvalues[0] > -ROUNDING * eigenvalues[-1]
        # The constant is in the null space, and nothing else.
        assert eigenvalues[1] > 1e-6 * eigenvalues[-1]

    @pytest.mark.parametrize("make", BOXES)
    def test_the_identity_form_is_not_semidefinite_for_a_rough_coefficient(
        self, make, rng
    ):
        """Why a box takes the direct form: the identity form's products
        alias, and on a coefficient that varies from point to point its
        eigenvalues go well below zero."""
        X = make()
        a = rough_coefficient(X, rng)
        matrix = SymmetricSpace.diffusion_operator(X, a).matrix(form="galerkin")
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        assert eigenvalues[0] < -1e-3 * eigenvalues[-1]

    @pytest.mark.parametrize("make", BOXES)
    def test_the_two_forms_agree_for_a_smooth_coefficient(self, make, rng):
        """Where every product fits on the grid the two forms are the same
        operator; they part only by aliasing."""
        X = make()
        coarse = np.where(X.degrees <= max(X.shape) // 8, 1.0, 0.0)
        a = X.add(
            X.project_function(lambda _: 2.0),
            X.from_components(0.1 * coarse * rng.standard_normal(X.dim)),
        )
        u = X.from_components(coarse * rng.standard_normal(X.dim))
        direct = X.diffusion_operator(a)(u)
        identity = SymmetricSpace.diffusion_operator(X, a)(u)
        assert relative(identity, direct) < ROUNDING

    @pytest.mark.parametrize("make", BOXES)
    def test_it_is_self_adjoint(self, make, rng):
        X = make()
        operator = X.diffusion_operator(rough_coefficient(X, rng))
        check_operator(operator, rng=rng)
        assert Traits.SELF_ADJOINT & operator.traits

    def test_it_is_linear_in_the_coefficient(self, rng):
        X = circle.Lebesgue(32)
        a, b, u = X.random(rng=rng), X.random(rng=rng), X.random(rng=rng)
        together = X.diffusion_operator(X.add(a, X.multiply(2.0, b)))(u)
        apart = X.add(
            X.diffusion_operator(a)(u), X.multiply(2.0, X.diffusion_operator(b)(u))
        )
        assert relative(together, apart) < ROUNDING

    def test_on_a_sobolev_space_it_acts_the_same_and_is_lifted(self, rng):
        X = circle.Sobolev(32, 1.0, 0.05)
        a = rough_coefficient(X, rng)
        operator = X.diffusion_operator(a)
        check_operator(operator, rng=rng)
        assert not (Traits.SELF_ADJOINT & operator.traits)
        u = X.random(rng=rng)
        plain = X.with_order(0.0).diffusion_operator(a)
        assert np.allclose(operator(u), plain(u))


class TestOnTheSphere:
    """The identity form, which every symmetric space has."""

    @pytest.fixture(autouse=True)
    def _shtools(self):
        pytest.importorskip("pyshtools")

    def test_it_is_a_closed_form_for_an_axisymmetric_coefficient(self):
        """With ``a == 3/2 + cos(colat)/2`` and ``u == cos(colat)`` on the
        unit sphere, ``-div(a grad u) == -sin^2/2 + 3 cos + cos^2`` of the
        colatitude: every product fits, so it holds to rounding."""
        from pygeoinf.symmetric_space.sphere import Lebesgue

        X = Lebesgue(12)

        def colatitude_cosine(p):
            return np.sin(np.radians(p[0]))

        a = X.project_function(lambda p: 1.5 + 0.5 * colatitude_cosine(p))
        u = X.project_function(colatitude_cosine)
        expected = X.project_function(
            lambda p: -0.5 * (1.0 - colatitude_cosine(p) ** 2)
            + 3.0 * colatitude_cosine(p)
            + colatitude_cosine(p) ** 2
        )
        result = X.diffusion_operator(a)(u)
        assert relative(*values(X, result, expected)) < ROUNDING

    def test_a_constant_coefficient_gives_the_laplacian_scaled(self):
        from pygeoinf.symmetric_space.sphere import Lebesgue

        X = Lebesgue(10)
        operator = X.diffusion_operator(1.7).matrix(form="galerkin")
        laplacian = X.laplacian.matrix(form="galerkin")
        assert relative(operator, 1.7 * laplacian) < ROUNDING

    def test_it_is_symmetric_and_nearly_semidefinite_for_a_smooth_coefficient(
        self, rng
    ):
        from pygeoinf.symmetric_space.sphere import Lebesgue

        X = Lebesgue(12)
        a = X.project_function(
            lambda p: np.exp(0.5 * np.sin(np.radians(p[0])) * np.cos(np.radians(p[1])))
        )
        operator = X.diffusion_operator(a)
        check_operator(operator, rng=rng)
        assert Traits.SELF_ADJOINT & operator.traits
        matrix = operator.matrix(form="galerkin")
        assert np.max(np.abs(matrix - matrix.T)) < ROUNDING * np.max(np.abs(matrix))
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        assert eigenvalues[0] > -1e-10 * eigenvalues[-1]

    def test_a_coefficient_changed_later_does_not_change_the_operator(self, rng):
        """A sphere's field holds its grid without a copy, and the operator
        keeps ``L a`` as it was: it must keep ``a`` as it was too."""
        from pygeoinf.symmetric_space.sphere import Lebesgue

        X = Lebesgue(8)
        a = X.project_function(lambda p: 1.5 + 0.5 * np.cos(np.radians(p[1])))
        operator = X.diffusion_operator(a)
        u = X.random(rng=rng)
        before = X.grid_values(operator(u)).copy()
        X.axpy(0.3, X.random(rng=rng), a)
        assert np.array_equal(X.grid_values(operator(u)), before)

    def test_on_a_sobolev_space_it_acts_the_same_and_is_lifted(self, rng):
        from pygeoinf.symmetric_space.sphere import Sobolev

        X = Sobolev(10, 2.0, 0.3)
        a = X.project_function(lambda p: 1.5 + 0.5 * np.cos(np.radians(p[1])))
        operator = X.diffusion_operator(a)
        check_operator(operator, rng=rng)
        assert not (Traits.SELF_ADJOINT & operator.traits)
        u = X.random(rng=rng)
        plain = X.with_order(0.0).diffusion_operator(a)
        assert np.allclose(*values(X, operator(u), plain(u)))
