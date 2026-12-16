"""
Variational inference by transport of a Gaussian reference.

The free energy's gradient is checked against finite differences on a space
whose metric is the identity and on a Sobolev space, where the pairing
space's metric differs from the model's. The determinants are checked
against the dense matrix and against each other. The contraction the family
promises is checked at parameters far from the start, and the fit is checked
to move a linear-Gaussian approximation towards the exact posterior.
"""

import numpy as np
import pytest

from pygeoinf import testing
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.inference.gaussian import LinearGaussianInversion
from pygeoinf.inference.laplace import LaplaceApproximation
from pygeoinf.inference.problem import ForwardProblem, LinearForwardProblem
from pygeoinf.inference.variational import VariationalApproximation
from pygeoinf.numerics.optimization import LBFGS
from pygeoinf.probability.gaussian import GaussianMeasure
from pygeoinf.probability.reference import GaussianReference, MixtureReference
from pygeoinf.sampling.target import Target
from pygeoinf.symmetric_space import circle
from pygeoinf.variational.determinants import _sylvester
from pygeoinf.variational import (
    Band,
    DenseCoupling,
    Displacement,
    ExactDeterminant,
    FreeEnergy,
    Functionals,
    LikelihoodInformed,
    LinearResponse,
    MeasureFamily,
    ProjectedDeterminant,
    SampleAverage,
    SandwichCoupling,
    SeriesDeterminant,
    SpectralCoupling,
    SubspaceCoupling,
    TanhResponse,
    TransportMap,
    VariationalPosterior,
    WholeSpace,
)

# ------------------------------------------------------------------ #
#                             Problems                               #
# ------------------------------------------------------------------ #


def euclidean_problem(seed: int = 0):
    """A nonlinear problem on R^4 with a correlated prior of nonzero mean."""
    rng = np.random.default_rng(seed)
    n = 4
    space = EuclideanSpace(n)
    b = rng.standard_normal((n, n))
    covariance = 0.3 * (b @ b.T / n + np.eye(n))
    prior = GaussianMeasure.from_covariance_matrix(
        space, covariance, form="components", expectation=0.1 * np.ones(n)
    )
    data_space = EuclideanSpace(3)
    g = rng.standard_normal((3, n))

    def value(m):
        return np.tanh(g @ m) + 0.2 * (g @ m) ** 2

    def derivative(m):
        z = g @ m
        rows = (1.0 - np.tanh(z) ** 2 + 0.4 * z)[:, None] * g
        return LinearOperator.from_matrix(space, data_space, rows, form="components")

    forward = Operator.from_callables(space, data_space, value, derivative=derivative)
    error = GaussianMeasure.from_standard_deviation(data_space, 0.3)
    problem = ForwardProblem(forward, error=error)
    data = value(prior.sample(rng=rng)) + 0.3 * rng.standard_normal(3)
    return problem, prior, data


def circle_problem(points: int = 16, seed: int = 1):
    """Attenuation along arcs of a circle, on a Sobolev space."""
    rng = np.random.default_rng(seed)
    arcs = [
        (np.array([a]), np.array([a + 1.2]))
        for a in np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
    ]
    space = circle.Sobolev(points, 1.0, 0.3)
    prior = space.sobolev_measure(2.0, 0.3)
    paths = space.path_integral_operator(arcs, dense=True)
    data_space = paths.codomain

    def value(m):
        return np.exp(-paths(m))

    def derivative(m):
        weights = LinearOperator.from_matrix(
            data_space, data_space, np.diag(-np.exp(-paths(m))), form="components"
        )
        return weights @ paths

    forward = Operator.from_callables(space, data_space, value, derivative=derivative)
    error = GaussianMeasure.from_standard_deviation(data_space, 0.05)
    problem = ForwardProblem(forward, error=error)
    data = value(prior.sample(rng=rng)) + 0.05 * rng.standard_normal(len(arcs))
    return problem, prior, data


def mixed_stages(space):
    """A tanh stage and a linear one: dense on a Euclidean space, a sandwich
    and a spectral multiplier on a function space, which also has tanh
    stages of finite rank: on a window's average, and on two arcs' averages
    shaped independently, with a coarser resolution."""
    if isinstance(space, EuclideanSpace):
        return [
            Displacement(coupling=DenseCoupling()),
            Displacement(coupling=DenseCoupling(), response=LinearResponse()),
        ]
    return [
        Displacement(coupling=SandwichCoupling(modes=3)),
        Displacement(coupling=SpectralCoupling(count=2), response=LinearResponse()),
        Displacement(coupling=SubspaceCoupling(window(space))),
        Displacement(
            coupling=SubspaceCoupling(arc_averages(space), independent=True),
            resolution=0.5,
        ),
    ]


def dense_stages(count: int, response=None):
    """Dense stages for a small Euclidean space."""
    return [
        Displacement(coupling=DenseCoupling(), response=response) for _ in range(count)
    ]


def family_and_target(build, *, contraction: float = 0.6):
    problem, prior, data = build()
    target = Target(problem.potential(data), prior)
    transport = TransportMap(stages=mixed_stages(prior.domain), contraction=contraction)
    return transport.on(target.reference), target, prior


def random_parameters(family, scale: float, rng):
    space = family.parameter_space
    return space.scale(scale, space.random(rng=rng))


# ------------------------------------------------------------------ #
#                          The pointwise map                         #
# ------------------------------------------------------------------ #


class TestApplyPointwise:
    def test_a_symmetric_space_applies_on_the_grid(self):
        space = circle.Sobolev(16, 1.0, 0.3)
        x = space.random(rng=np.random.default_rng(0))
        np.testing.assert_allclose(space.apply_pointwise(np.tanh, x), np.tanh(x))

    def test_a_mass_weighted_space_uses_its_base(self):
        from pygeoinf.algebra.diagonal import DiagonalLinearOperator
        from pygeoinf.algebra.spaces import MassWeightedSpace
        from pygeoinf.traits import Traits

        base = circle.Lebesgue(16)
        mass = DiagonalLinearOperator(
            base,
            1.0 + base.laplacian_eigenvalues,
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        space = MassWeightedSpace(base, mass)
        x = base.random(rng=np.random.default_rng(1))
        np.testing.assert_allclose(space.apply_pointwise(np.sin, x), np.sin(x))


# ------------------------------------------------------------------ #
#                             The family                             #
# ------------------------------------------------------------------ #


class TestTransportFamily:
    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_the_map_carries_its_derivative(self, build):
        rng = np.random.default_rng(2)
        family, _, prior = family_and_target(build)
        parameters = random_parameters(family, 0.5, rng)
        testing.check_derivative(
            family.map(parameters), prior.sample(rng=rng), rng=rng, measure=prior
        )

    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_the_inverse_recovers_the_start(self, build):
        rng = np.random.default_rng(3)
        family, _, prior = family_and_target(build)
        space = family.model_space
        parameters = random_parameters(family, 2.0, rng)
        x = prior.sample(rng=rng)
        back = family.inverse(parameters, family.map(parameters)(x))
        assert space.norm(space.subtract(back, x)) <= 1e-10 * space.norm(x)

    def test_the_sharpness_is_bounded_by_the_resolution(self):
        """``kappa`` lies in ``(1/2, 1/w)`` for any sharpness, and starts at
        one."""
        family, _, _ = family_and_target(circle_problem)
        for stage in family._stages:
            root = np.sqrt(stage.reach)
            low = stage.scales(np.array([-60.0]))[0] * root
            high = stage.scales(np.array([60.0]))[0] * root
            start = stage.scales(np.array([stage.initial_sharpness()]))[0] * root
            assert low == pytest.approx(0.5)
            assert high == pytest.approx(1.0 / stage.spec.resolution)
            assert start == pytest.approx(1.0)

    def test_the_initial_member_is_the_identity(self):
        rng = np.random.default_rng(4)
        family, _, prior = family_and_target(circle_problem)
        x = prior.sample(rng=rng)
        np.testing.assert_array_equal(family.map(family.initial_parameters())(x), x)

    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_each_stage_contracts_by_construction(self, build):
        """``||J (F(u) - F(v))||_H <= rho ||J (u - v)||_H`` at parameters far
        from the start, where nothing but the construction holds it; for a
        stage of finite rank, in its whitened coordinates."""
        rng = np.random.default_rng(5)
        family, _, prior = family_and_target(build, contraction=0.7)
        space, pairing, inclusion = (
            family.model_space,
            family.pairing_space,
            family.inclusion,
        )
        parameters = random_parameters(family, 20.0, rng)
        for stage, theta in zip(family._stages, parameters):
            if stage.span is None:

                def norm(w):
                    return pairing.norm(inclusion(w))

            else:

                def norm(w, span=stage.span):
                    return float(np.linalg.norm(span.adjoint(inclusion(w))))

            for _ in range(5):
                u, v = prior.sample(rng=rng), prior.sample(rng=rng)
                change = space.subtract(
                    stage.at(theta, u).displacement, stage.at(theta, v).displacement
                )
                assert norm(change) <= 0.7 * norm(space.subtract(u, v)) * (1.0 + 1e-12)

    def test_the_covariance_norm_from_the_spectrum_is_the_dense_one(self):
        from scipy.linalg import eigh

        family, _, prior = family_and_target(circle_problem)
        inclusion, pairing = family.inclusion, family.pairing_space
        operator = inclusion @ prior.covariance @ inclusion.adjoint
        galerkin = operator.matrix(form="galerkin")
        dense = eigh(
            0.5 * (galerkin + galerkin.T), pairing.gram_matrix(), eigvals_only=True
        )[-1]
        assert family.covariance_norm == pytest.approx(dense, rel=1e-10)

    def test_the_dense_route_takes_a_general_reference(self):
        problem, prior, data = euclidean_problem()
        space = prior.domain
        chart = [space.from_components(np.eye(4)[0])]
        reference = GaussianReference(prior, chart, np.array([0.3]), np.array([[0.05]]))
        family = TransportMap(stages=dense_stages(1)).on(reference)
        matrix = reference.covariance.matrix(form="components")
        assert family.covariance_norm == pytest.approx(
            np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).max(), rel=1e-10
        )

    def test_the_pairing_space_of_a_sobolev_space_is_its_lebesgue_space(self):
        family, _, prior = family_and_target(circle_problem)
        assert family.pairing_space.order == 0.0
        assert family.pairing_space != family.model_space

    def test_the_family_is_the_same_in_any_units(self):
        """Fields measured in other units rescale the offsets and nothing
        else: ``T_lambda(lambda u) == lambda T(u)``."""
        rng = np.random.default_rng(6)
        space = circle.Sobolev(16, 1.0, 0.3)
        prior = space.sobolev_measure(2.0, 0.3)
        scaled = prior * 7.0
        transport = TransportMap(stages=2)
        family = transport.on(prior)
        family_scaled = transport.on(scaled)
        parameters = random_parameters(family, 1.0, rng)
        rescaled = tuple(
            (coupling, space.scale(7.0, offset), sharpness)
        for coupling, offset, sharpness in parameters
        )
        x = prior.sample(rng=rng)
        np.testing.assert_allclose(
            family_scaled.map(rescaled)(7.0 * x),
            7.0 * family.map(parameters)(x),
            rtol=1e-10,
            atol=1e-12 * np.abs(x).max(),
        )


class TestTransportMapArguments:
    def test_refuses_a_contraction_outside_the_unit_interval(self):
        with pytest.raises(ValueError):
            TransportMap(contraction=1.0)

    def test_refuses_no_stages(self):
        with pytest.raises(ValueError):
            TransportMap(stages=0)

    def test_refuses_a_response_that_does_not_vanish_at_zero(self):
        class Shifted(TanhResponse):
            def value(self, t):
                return np.tanh(t) + 1.0

        with pytest.raises(ValueError):
            Displacement(response=Shifted())

    def test_refuses_a_mixture_reference(self):
        problem, prior, _ = euclidean_problem()
        mixture = MixtureReference.__new__(MixtureReference)
        with pytest.raises(TypeError):
            TransportMap().on(mixture)


# ------------------------------------------------------------------ #
#                             Couplings                              #
# ------------------------------------------------------------------ #


def pairing_space():
    return circle.Lebesgue(32)


def arc_averages(space, starts=(0.5, 2.0), length=1.0):
    """Averages of a field over arcs of the circle."""
    arcs = [(np.array([s]), np.array([s + length])) for s in starts]
    return space.path_average_operator(arcs, dense=True)


def window(space, center=1.0, width=0.4):
    """``u -> int w u``, with ``w`` a smooth window of unit mass: a
    functional bounded on ``L2``, read through the ``L2`` pairing."""
    lebesgue = circle.Lebesgue(space.dim)
    grid = lebesgue.grid_axes[0]
    w = np.exp((np.cos(grid - center) - 1.0) / width**2)
    w = w / lebesgue.inner_product(w, np.ones_like(w))
    data = EuclideanSpace(1)
    reading = LinearOperator.from_callables(
        lebesgue,
        data,
        lambda v: np.array([lebesgue.inner_product(w, v)]),
        adjoint=lambda y: y[0] * w,
    )
    return LinearOperator.from_formal_adjoint(space, data, reading)


COUPLINGS = [
    SpectralCoupling(),
    SpectralCoupling(lengths=[0.3]),
    SandwichCoupling(),
    SandwichCoupling(spectral=SpectralCoupling(count=2), modes=2),
    SubspaceCoupling(arc_averages(circle.Sobolev(32, 1.0, 0.3))),
    SubspaceCoupling(arc_averages(circle.Sobolev(32, 1.0, 0.3)), independent=True),
    SubspaceCoupling(window(circle.Sobolev(32, 1.0, 0.3))),
]


class TestCouplings:
    @pytest.mark.parametrize("coupling", COUPLINGS, ids=repr)
    def test_the_norm_is_below_one_for_any_parameters(self, coupling):
        rng = np.random.default_rng(20)
        space = pairing_space()
        parameters = coupling.parameter_space(space)
        for _ in range(3):
            theta = parameters.scale(30.0, parameters.random(rng=rng))
            matrix = coupling.operator(space, theta).matrix(form="components")
            assert np.linalg.norm(matrix, 2) < 1.0

    @pytest.mark.parametrize("coupling", COUPLINGS, ids=repr)
    def test_the_parameter_derivative_and_its_adjoint(self, coupling):
        rng = np.random.default_rng(21)
        space = pairing_space()
        parameters = coupling.parameter_space(space)
        v = space.random(rng=rng)
        theta = parameters.random(rng=rng)

        def value(t):
            return coupling.operator(space, t)(v)

        def derivative(t):
            return coupling.parameter_derivative(space, t, v)

        operator = Operator.from_callables(parameters, space, value, derivative=derivative)
        testing.check_derivative(operator, theta, rng=rng)
        testing.check_operator(derivative(theta), rng=rng)
        testing.check_operator(coupling.operator(space, theta), rng=rng)

    @pytest.mark.parametrize(
        "coupling, space",
        [(c, s) for c in COUPLINGS for s in (pairing_space(), circle.Sobolev(32, 1.0, 0.3))]
        + [(DenseCoupling(), EuclideanSpace(5))],
        ids=repr,
    )
    def test_the_direct_gradient_is_the_derivative_adjoint(self, coupling, space):
        """The gradient a coupling computes without operators is the
        adjoint of its derivative, on a metric that is ``L2`` and on one
        that is not."""
        rng = np.random.default_rng(23)
        parameters = coupling.parameter_space(space)
        theta = parameters.random(rng=rng)
        v, a = space.random(rng=rng), space.random(rng=rng)
        at = coupling.at(space, theta)
        direct = at.parameter_gradient(v, a)
        through = at.parameter_derivative(v).adjoint(a)
        difference = parameters.subtract(direct, through)
        assert parameters.norm(difference) <= 1e-12 * parameters.norm(through)

    def test_a_spectral_coupling_commutes_with_rotation(self):
        """On the circle a shift of the field shifts its image."""
        space = pairing_space()
        coupling = SpectralCoupling()
        theta = np.array([0.4, -1.0, 2.0, 0.5, -0.3])
        x = space.random(rng=np.random.default_rng(22))
        w = coupling.operator(space, theta)
        np.testing.assert_allclose(w(np.roll(x, 5)), np.roll(w(x), 5), atol=1e-12)

    def test_the_default_lengths_do_not_depend_on_the_grid(self):
        coupling = SpectralCoupling(count=3)
        assert coupling.lengths(circle.Lebesgue(16)) == pytest.approx(
            coupling.lengths(circle.Lebesgue(256))
        )

    def test_the_fine_scales_see_the_pointwise_weight(self):
        space = circle.Lebesgue(256)
        coupling = SpectralCoupling()
        theta = np.array([0.7, 3.0, -2.0, 1.0, 1.0])
        symbol = coupling.symbol(space, theta)
        top = np.argmax(space.laplacian_eigenvalues)
        assert symbol[top] == pytest.approx(0.7 / np.sqrt(1.0 + 0.49), rel=1e-6)

    def test_the_sandwich_modes_complete_their_eigenvalue(self):
        space = pairing_space()
        modes = SandwichCoupling(modes=2).modes(space)
        values = space.laplacian_eigenvalues[modes]
        assert len(modes) == 3 and np.allclose(sorted(values), [0.0, 1.0, 1.0])

    def test_a_subspace_coupling_reads_only_its_functionals(self):
        """A field the functionals do not see is sent to zero, and the image
        lies along the representers."""
        model = circle.Sobolev(32, 1.0, 0.3)
        space = pairing_space()
        functionals = arc_averages(model)
        coupling = SubspaceCoupling(functionals)
        assert coupling.rank(space) == 2
        rng = np.random.default_rng(24)
        theta = coupling.parameter_space(space).random(rng=rng)
        w = coupling.operator(space, theta)
        v = space.random(rng=rng)
        image = w(v)
        # Remove from v its part along the representers: what is left has
        # zero averages, and W sends it to zero.
        basis, _ = coupling._frame(space)
        q = [space.from_components(c) for c in basis.T]
        unseen = v
        for direction in q:
            unseen = space.axpy(-space.inner_product(direction, v), direction, unseen)
        np.testing.assert_allclose(functionals(unseen), 0.0, atol=1e-12)
        assert space.norm(w(unseen)) <= 1e-12 * space.norm(image)
        assert space.norm(image) <= space.norm(v)

    def test_a_subspace_coupling_is_the_same_on_every_grid(self):
        """The same parameters act alike on a smooth field at two
        resolutions, for a functional bounded on ``L2``."""
        theta = np.array([0.8])
        values = []
        for points in (32, 256):
            model = circle.Sobolev(points, 1.0, 0.3)
            space = circle.Lebesgue(points)
            w = SubspaceCoupling(window(model)).operator(space, theta)
            grid = space.grid_axes[0]
            field = np.cos(grid) + 0.5 * np.sin(2.0 * grid)
            values.append(arc_averages(space, starts=(0.5, 4.0))(w(field)))
        np.testing.assert_allclose(values[0], values[1], rtol=1e-6, atol=1e-8)

    def test_a_space_without_laplacian_eigenvalues_is_refused(self):
        with pytest.raises(TypeError):
            SpectralCoupling().parameter_space(EuclideanSpace(3))


# ------------------------------------------------------------------ #
#                            Determinants                            #
# ------------------------------------------------------------------ #


class TestDeterminants:
    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_the_exact_route_is_the_dense_determinant(self, build):
        rng = np.random.default_rng(7)
        family, _, prior = family_and_target(build)
        space = family.model_space
        parameters = random_parameters(family, 1.0, rng)
        at = family._stages[0].at(parameters[0], prior.sample(rng=rng))
        route = ExactDeterminant()
        value, _ = route.evaluate(at, route.probes(family), gradient=False)
        columns = [
            space.to_components(at.covariance(at.force_derivative(space.basis_vector(i))))
            for i in range(space.dim)
        ]
        dense = np.linalg.slogdet(np.identity(space.dim) + np.column_stack(columns))[1]
        assert value == pytest.approx(dense, rel=1e-10, abs=1e-12)

    def test_a_finite_rank_stage_is_the_dense_determinant(self):
        """A stage on a subspace coupling takes its determinant on the
        coupling's range alone, and that is exact."""
        rng = np.random.default_rng(11)
        family, _, prior = family_and_target(circle_problem)
        space = family.model_space
        stage = family._stages[2]
        assert len(stage.determinant_columns) == 1
        parameters = random_parameters(family, 1.0, rng)
        at = stage.at(parameters[2], prior.sample(rng=rng))
        value, _ = _sylvester(at, stage.determinant_columns, gradient=False)
        columns = [
            space.to_components(at.covariance(at.force_derivative(space.basis_vector(i))))
            for i in range(space.dim)
        ]
        dense = np.linalg.slogdet(np.identity(space.dim) + np.column_stack(columns))[1]
        assert value == pytest.approx(dense, rel=1e-10, abs=1e-12)

    def test_a_finite_rank_stage_reads_whitened_coordinates(self):
        """Its coordinates are standard normal under the reference: the span's
        adjoint sees the reference's covariance on it as the identity."""
        family, _, _ = family_and_target(circle_problem)
        stage = family._stages[2]
        span, inclusion = stage.span, family.inclusion
        count = span.domain.dim
        seen = np.column_stack(
            [
                span.adjoint(inclusion(family._covariance(inclusion.adjoint(span(e)))))
                for e in np.eye(count)
            ]
        )
        np.testing.assert_allclose(seen, np.eye(count), atol=1e-10)
        assert stage.reach == 1.0

    def test_the_series_agrees_with_the_exact_route(self):
        rng = np.random.default_rng(8)
        family, _, prior = family_and_target(circle_problem)
        parameters = random_parameters(family, 1.0, rng)
        at = family._stages[0].at(parameters[0], prior.sample(rng=rng))
        exact = ExactDeterminant()
        value, _ = exact.evaluate(at, exact.probes(family), gradient=False)
        series = SeriesDeterminant(probes=2000)
        estimate, _ = series.evaluate(at, series.probes(family, rng=rng), gradient=False)
        singles = [
            series.evaluate(at, [p], gradient=False)[0]
            for p in series.probes(family, rng=rng)[:200]
        ]
        error = np.std(singles, ddof=1) / np.sqrt(2000)
        assert abs(estimate - value) <= 5.0 * error

    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_the_factor_is_ordered_and_orthogonal_in_the_pairing_space(self, build):
        family, _, _ = family_and_target(build)
        pairing, inclusion = family.pairing_space, family.inclusion
        columns = family.covariance_columns()
        variances = family.covariance_variances()
        assert np.all(np.diff(variances) <= 0.0)
        images = [inclusion(c) for c in columns]
        gram = np.array([[pairing.inner_product(x, y) for y in images] for x in images])
        np.testing.assert_allclose(gram, np.diag(variances), atol=1e-12 * variances[0])
        assert variances[0] == pytest.approx(family.covariance_norm, rel=1e-10)
        space = family.model_space
        x = space.random(rng=np.random.default_rng(3))
        factored = space.zero()
        for c in columns:
            factored = space.axpy(space.inner_product(c, x), c, factored)
        expected = family.reference.covariance(x)
        assert space.norm(space.subtract(factored, expected)) <= 1e-10 * space.norm(expected)

    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    def test_the_projection_is_within_its_bound(self, build):
        rng = np.random.default_rng(10)
        family, _, prior = family_and_target(build)
        parameters = random_parameters(family, 1.0, rng)
        at = family._stages[0].at(parameters[0], prior.sample(rng=rng))
        exact = ExactDeterminant()
        value, _ = exact.evaluate(at, exact.probes(family), gradient=False)
        for rank in (1, 2, 3):
            route = ProjectedDeterminant(rank=rank)
            projected, _ = route.evaluate(at, route.probes(family), gradient=False)
            assert abs(projected - value) <= 1.5 * route.error_bound(family) + 1e-14
        full = ProjectedDeterminant(tolerance=1e-12)
        assert full.rank(family) == len(family.covariance_columns())
        projected, _ = full.evaluate(at, full.probes(family), gradient=False)
        assert projected == pytest.approx(value, rel=1e-12, abs=1e-14)

    def test_the_rank_falls_as_the_tolerance_grows(self):
        family, _, _ = family_and_target(circle_problem)
        ranks = [ProjectedDeterminant(tolerance=t).rank(family) for t in (1e-6, 1e-3, 1e-1)]
        assert ranks[0] >= ranks[1] >= ranks[2] >= 1
        for t, rank in zip((1e-6, 1e-3, 1e-1), ranks):
            assert ProjectedDeterminant(rank=rank).error_bound(family) <= t

    def test_the_number_of_terms_follows_the_contraction(self):
        route = SeriesDeterminant(rtol=1e-6)
        assert route.terms(0.3) < route.terms(0.5) < route.terms(0.9)
        rho, count = 0.5, route.terms(0.5)
        assert rho**count / ((count + 1) * (1 - rho)) <= 1e-6


# ------------------------------------------------------------------ #
#                           The free energy                          #
# ------------------------------------------------------------------ #


class TestFreeEnergy:
    @pytest.mark.parametrize("build", [euclidean_problem, circle_problem])
    @pytest.mark.parametrize(
        "route",
        [ExactDeterminant(), ProjectedDeterminant(rank=3), SeriesDeterminant(probes=2)],
        ids=repr,
    )
    def test_the_gradient_is_the_derivative_s_representer(self, build, route):
        rng = np.random.default_rng(9)
        family, target, _ = family_and_target(build)
        energy = FreeEnergy(
            family, target, draws=3, log_determinant=route, rng=np.random.default_rng(1)
        )
        parameters = random_parameters(family, 0.5, rng)
        testing.check_gradient(energy, parameters, rng=rng)

    def test_at_the_start_the_relative_entropy_is_zero(self):
        family, target, _ = family_and_target(euclidean_problem)
        energy = FreeEnergy(
            family,
            target,
            draws=4,
            log_determinant=ExactDeterminant(),
            rng=np.random.default_rng(2),
        )
        _, entropy = energy.estimate(family.initial_parameters())
        assert entropy.value == pytest.approx(0.0, abs=1e-14)

    def test_the_sample_does_not_depend_on_the_workers(self):
        family, target, _ = family_and_target(euclidean_problem)
        parameters = random_parameters(family, 0.5, np.random.default_rng(3))
        values = [
            FreeEnergy(
                family, target, draws=4, rng=np.random.default_rng(4), n_jobs=jobs
            )(parameters)
            for jobs in (1, 2)
        ]
        assert values[0] == pytest.approx(values[1], rel=1e-12)

    def test_refuses_a_family_on_another_reference(self):
        problem, prior, data = euclidean_problem()
        target = Target(problem.potential(data), prior)
        family = TransportMap(stages=dense_stages(1)).on(prior)
        with pytest.raises(ValueError):
            FreeEnergy(family, target)


# ------------------------------------------------------------------ #
#                       The fit and the estimator                    #
# ------------------------------------------------------------------ #


def linear_gaussian():
    rng = np.random.default_rng(10)
    n = 3
    space = EuclideanSpace(n)
    b = rng.standard_normal((n, n))
    prior = GaussianMeasure.from_covariance_matrix(
        space, b @ b.T / n + 0.5 * np.eye(n), form="components"
    )
    data_space = EuclideanSpace(2)
    operator = LinearOperator.from_matrix(
        space, data_space, rng.standard_normal((2, n)), form="components"
    )
    error = GaussianMeasure.from_standard_deviation(data_space, 1.0)
    problem = LinearForwardProblem(operator, error=error)
    data = operator(prior.sample(rng=rng)) + rng.standard_normal(2)
    return problem, prior, data


def approximation_moments(posterior: VariationalPosterior):
    """The Gaussian ``q`` of an affine map: its mean and covariance."""
    space = posterior.family.model_space
    model = posterior.transport.at(space.zero())
    tangent = model.derivative.matrix(form="components")
    covariance = posterior.source.covariance.matrix(form="components")
    mean = posterior.transport(posterior.source.expectation)
    return mean, tangent @ covariance @ tangent.T


class TestFit:
    def test_a_linear_family_moves_towards_the_exact_posterior(self):
        problem, prior, data = linear_gaussian()
        exact = LinearGaussianInversion(problem, prior)(data)
        stages = dense_stages(2, LinearResponse())
        estimator = VariationalApproximation(
            problem,
            prior,
            transport=TransportMap(stages=stages, contraction=0.6),
            fit=SampleAverage(
                draws=50,
                log_determinant=ExactDeterminant(),
                optimizer=LBFGS(max_iterations=60),
                rng=np.random.default_rng(11),
            ),
        )
        posterior = estimator(data)
        mean, covariance = approximation_moments(posterior)
        q = GaussianMeasure.from_covariance_matrix(
            prior.domain, covariance, form="components", expectation=mean
        )
        assert q.kl_divergence(exact) < 0.2 * prior.kl_divergence(exact)
        assert posterior.fit.iterations > 0

    def test_the_result_draws_and_carries_the_exact_density(self):
        problem, prior, data = euclidean_problem()
        estimator = VariationalApproximation(
            problem,
            prior,
            transport=TransportMap(stages=dense_stages(1)),
            fit=SampleAverage(
                draws=4,
                optimizer=LBFGS(max_iterations=3),
                rng=np.random.default_rng(12),
            ),
        )
        posterior = estimator(data)
        x = posterior.sample(rng=np.random.default_rng(13))
        assert x.shape == (4,)
        assert posterior.relative_log_density(x) == pytest.approx(
            -problem.potential(data)(x)
        )
        assert posterior.reference is prior
        back = posterior.inverse(x)
        np.testing.assert_allclose(posterior.transport(back), x, rtol=1e-10)
        assert posterior.evidence_lower_bound.value == -posterior.free_energy.value

    def test_a_fresh_estimate_has_its_own_standard_error(self):
        problem, prior, data = euclidean_problem()
        target = Target(problem.potential(data), prior)
        posterior = SampleAverage(
            draws=4, optimizer=LBFGS(max_iterations=2), rng=np.random.default_rng(14)
        )(target, TransportMap(stages=dense_stages(1)))
        energy, entropy = posterior.estimate_free_energy(
            draws=16, rng=np.random.default_rng(15)
        )
        assert energy.samples == 16 and energy.standard_error > 0.0
        assert entropy.samples == 16


class TestPullback:
    def fitted(self, stages):
        problem, prior, data = euclidean_problem()
        target = Target(problem.potential(data), prior)
        posterior = SampleAverage(
            draws=4, optimizer=LBFGS(max_iterations=3), rng=np.random.default_rng(18)
        )(target, TransportMap(stages=stages))
        return problem, prior, data, posterior

    @pytest.mark.parametrize("finite", [False, True], ids=["full", "finite"])
    def test_the_residual_is_the_free_energy_s_integrand(self, finite):
        space = EuclideanSpace(4)
        if finite:
            functionals = LinearOperator.from_matrix(
                space,
                EuclideanSpace(2),
                np.random.default_rng(19).standard_normal((2, 4)),
                form="components",
            )
            stages = [Displacement(coupling=SubspaceCoupling(functionals))]
        else:
            stages = dense_stages(2)
        problem, prior, data, posterior = self.fitted(stages)
        pulled = posterior.pullback().residual_functional()
        covariance = prior.covariance.matrix(form="components")
        mean = prior.expectation

        def quadratic(x):
            return 0.5 * (x - mean) @ np.linalg.solve(covariance, x - mean)

        for seed in (20, 21):
            u = prior.sample(rng=np.random.default_rng(seed))
            x = posterior.transport(u)
            jacobian = posterior.transport.derivative(u).matrix(form="components")
            expected = (
                problem.potential(data)(x)
                + quadratic(x)
                - quadratic(u)
                - np.linalg.slogdet(jacobian)[1]
            )
            assert pulled(u) == pytest.approx(expected, rel=1e-9)

    def test_a_chain_on_it_records_posterior_draws(self):
        from pygeoinf.sampling import PCN, Chains

        _, prior, _, posterior = self.fitted(dense_stages(1))
        result = Chains(
            PCN(step=0.5, acceptance=None),
            steps=20,
            chains=2,
            rng=np.random.default_rng(22),
        )(
            posterior.pullback(),
            record=posterior.transport,
            record_names=[f"m{i}" for i in range(4)],
        )
        assert result.scalars().shape[:2] == (5, 2)
        assert 0.0 < result.acceptance_rate <= 1.0


class TestVariationalApproximation:
    def test_refuses_a_forward_operator_without_a_derivative(self):
        problem, prior, _ = euclidean_problem()
        forward = Operator.from_callables(
            prior.domain, problem.data_space, problem.forward_operator
        )
        bare = ForwardProblem(forward, error=problem.error_measure)
        with pytest.raises(ValueError):
            VariationalApproximation(bare, prior)

    def test_refuses_a_fit_of_the_wrong_kind(self):
        problem, prior, _ = euclidean_problem()
        with pytest.raises(TypeError):
            VariationalApproximation(problem, prior, fit=LBFGS())

    def test_refuses_a_reference_over_another_prior(self):
        problem, prior, _ = euclidean_problem()
        other = GaussianReference.from_prior(prior * 2.0)
        with pytest.raises(ValueError):
            VariationalApproximation(problem, prior, reference=other)

    def test_builds_the_target_on_the_reference(self):
        problem, prior, data = euclidean_problem()
        reference = GaussianReference.from_prior(prior)
        estimator = VariationalApproximation(problem, prior, reference=reference)
        assert estimator.target(data).reference is reference
        assert estimator.property_space == prior.domain

    def test_refuses_a_transport_and_a_family_together(self):
        problem, prior, _ = circle_problem()
        with pytest.raises(ValueError):
            VariationalApproximation(
                problem, prior, transport=TransportMap(), family=MeasureFamily(WholeSpace())
            )

    def test_refuses_a_likelihood_informed_support_without_a_laplace(self):
        problem, prior, _ = circle_problem()
        with pytest.raises(ValueError):
            VariationalApproximation(
                problem, prior, family=MeasureFamily(LikelihoodInformed())
            )

    def test_a_family_fit_records_its_family_and_its_diagnostic(self):
        """A likelihood-informed support on a Laplace reference: the support is
        resolved at the mode, fitted, checked, and enlarged once at most."""
        problem, prior, data = circle_problem()
        laplace = LaplaceApproximation.from_problem(
            problem, prior, rank=4, rng=np.random.default_rng(30)
        )
        support = LikelihoodInformed(
            rank=2, tolerance=1e-6, rounds=1, added=1, draws=4,
            rng=np.random.default_rng(31),
        )
        estimator = VariationalApproximation(
            problem,
            prior,
            family=MeasureFamily(support, contrast=1.0, interaction="independent"),
            reference=laplace,
            fit=SampleAverage(
                draws=4, optimizer=LBFGS(max_iterations=2), rng=np.random.default_rng(32)
            ),
        )
        posterior = estimator(data)
        family = posterior.measure_family
        assert family.rank == 3 and family.added == 1
        assert family.linear_stages == 0
        assert posterior.support_error.rank == 3
        assert "1 added" in family.describe(draws=4)
        assert posterior.realized_contrast >= 0.0


# ------------------------------------------------------------------ #
#                           Measure families                         #
# ------------------------------------------------------------------ #


class TestMeasureFamily:
    def test_the_contrast_and_the_scale_set_the_stages(self):
        """``tanh`` stages deepen a dip by ``-log(1 - rho)`` each, linear
        stages narrow by ``1 - rho`` each."""
        _, prior, _ = circle_problem()
        family = MeasureFamily(Band(3), scale=0.1, contrast=3.3, contraction=0.8)
        assert family.nonlinear_stages == 3
        assert family.linear_stages(0.2) == 1 and family.linear_stages(0.1) == 2
        resolved = family.resolve(prior)
        responses = [type(stage.response) for stage in resolved.transport.stages]
        assert responses == [LinearResponse] * 2 + [TanhResponse] * 3
        assert resolved.contrast_bound == pytest.approx(-3.0 * np.log(0.2))

    def test_a_family_with_no_stage_is_refused(self):
        _, prior, _ = circle_problem()
        with pytest.raises(ValueError):
            MeasureFamily(Band(3), scale=1.0, contrast=0.0).resolve(prior)

    def test_the_whole_space_has_no_independent_coordinates(self):
        with pytest.raises(ValueError):
            MeasureFamily(WholeSpace(), interaction="independent")

    @pytest.mark.parametrize(
        "support",
        [
            Band(4),
            WholeSpace(count=2),
            Band(2) + Functionals(window(circle.Sobolev(16, 1.0, 0.3))),
        ],
        ids=repr,
    )
    def test_the_parameter_count_is_the_built_family_s(self, support):
        _, prior, _ = circle_problem()
        resolved = MeasureFamily(support, interaction="full").resolve(prior)
        built = resolved.transport.on(prior)
        assert resolved.parameter_count == built.parameter_space.dim
        assert resolved.sample_bias(10) == resolved.parameter_count / 20.0

    def test_a_band_completes_its_last_eigenvalue(self):
        """Four modes on the circle are completed to five, the constant and two
        pairs."""
        _, prior, _ = circle_problem()
        assert MeasureFamily(Band(4)).resolve(prior).rank == 5

    def test_supports_add(self):
        space = circle.Sobolev(16, 1.0, 0.3)
        prior = space.sobolev_measure(2.0, 0.3)
        support = Band(2) + Functionals(window(space))
        assert MeasureFamily(support).resolve(prior).rank == 4

    def test_an_enlarged_family_reads_the_new_functionals(self):
        rng = np.random.default_rng(33)
        _, prior, _ = circle_problem()
        family = MeasureFamily(Band(2))
        resolved = family.resolve(prior)
        enlarged = family.enlarged(resolved, [prior.sample(rng=rng)])
        assert enlarged.rank == resolved.rank + 1 and enlarged.added == 1
        assert "1 added" in enlarged.describe()

    def test_the_description_names_the_axes(self):
        _, prior, _ = circle_problem()
        text = MeasureFamily(Band(2), contrast=1.0).resolve(prior).describe(draws=8)
        for phrase in ("support", "Gaussian part", "contrast", "resolution", "draws"):
            assert phrase in text


# ------------------------------------------------------------------ #
#                     Supports: what the theory says                 #
# ------------------------------------------------------------------ #


def wide_linear_gaussian():
    """A linear problem on R^5 with three data and a prior of nonzero mean."""
    rng = np.random.default_rng(40)
    n = 5
    space = EuclideanSpace(n)
    b = rng.standard_normal((n, n))
    prior = GaussianMeasure.from_covariance_matrix(
        space, b @ b.T / n + 0.5 * np.eye(n), form="components",
        expectation=0.3 * rng.standard_normal(n),
    )
    data_space = EuclideanSpace(3)
    operator = LinearOperator.from_matrix(
        space, data_space, rng.standard_normal((3, n)), form="components"
    )
    error = GaussianMeasure.from_standard_deviation(data_space, 0.5)
    problem = LinearForwardProblem(operator, error=error)
    data = operator(prior.sample(rng=rng)) + 0.5 * rng.standard_normal(3)
    return problem, prior, data


class TestSupports:
    def test_the_linearized_support_error_is_the_exact_gap(self):
        """For a linear problem, the best measure that keeps the prior's
        conditional law given ``R u`` is the posterior with the potential
        replaced by its conditional mean, a linear posterior for the forward
        operator ``G S R``; its relative entropy to the posterior is the
        informed directions' support error."""
        problem, prior, data = wide_linear_gaussian()
        laplace = LaplaceApproximation.from_problem(
            problem, prior, rank=3, rng=np.random.default_rng(41)
        )
        informed = laplace.informed_directions(data)
        exact = LinearGaussianInversion(problem, prior)(data)
        space = prior.domain
        c0 = prior.covariance.matrix(form="components")
        m0 = prior.expectation
        g = problem.forward_operator.matrix(form="components")
        noise = 0.25 * np.eye(3)
        assert informed.count == 3
        for rank in range(informed.count + 1):
            if rank == 0:
                best = prior
            else:
                r = np.array([space.to_components(f) for f in informed.functionals[:rank]])
                s = c0 @ r.T @ np.linalg.inv(r @ c0 @ r.T)
                forward = g @ s @ r
                shifted = data - g @ (np.eye(5) - s @ r) @ m0
                precision = np.linalg.inv(c0) + forward.T @ np.linalg.solve(noise, forward)
                covariance = np.linalg.inv(precision)
                residual = np.linalg.solve(noise, shifted - forward @ m0)
                mean = m0 + covariance @ forward.T @ residual
                best = GaussianMeasure.from_covariance_matrix(
                    space, 0.5 * (covariance + covariance.T), form="components",
                    expectation=mean,
                )
            assert informed.support_error(rank) == pytest.approx(
                best.kl_divergence(exact), rel=1e-6, abs=1e-9
            )

    def test_the_diagnostic_vanishes_when_the_data_see_only_the_functionals(self):
        """The circle's data are functions of six arc integrals: off their
        support the potential's gradient is zero, and off a band's it is not."""
        problem, prior, data = circle_problem()
        target = Target(problem.potential(data), prior)
        posterior = SampleAverage(
            draws=4, optimizer=LBFGS(max_iterations=1), rng=np.random.default_rng(42)
        )(target, TransportMap(stages=[Displacement(coupling=SpectralCoupling(count=2))]))
        arcs = [
            (np.array([a]), np.array([a + 1.2]))
            for a in np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
        ]
        paths = prior.domain.path_integral_operator(arcs, dense=True)
        whole = posterior.estimate_support_error(draws=6, rng=np.random.default_rng(43))
        seen = posterior.estimate_support_error(
            functionals=paths, draws=6, rng=np.random.default_rng(43)
        )
        band = MeasureFamily(Band(2)).resolve(prior).functionals
        coarse = posterior.estimate_support_error(
            functionals=band, draws=6, rng=np.random.default_rng(43)
        )
        assert whole.mean.value > 0.0
        assert seen.maximum <= 1e-12 * whole.maximum
        assert coarse.mean.value > 1e-3 * whole.mean.value
        assert coarse.count_for(0.0) <= 6

    def test_the_diagnostic_s_directions_remove_their_share(self):
        """Adding the leading direction lowers the estimate by half its
        share, at the same draws."""
        problem, prior, data = circle_problem()
        target = Target(problem.potential(data), prior)
        posterior = SampleAverage(
            draws=4, optimizer=LBFGS(max_iterations=1), rng=np.random.default_rng(44)
        )(target, TransportMap(stages=[Displacement(coupling=SpectralCoupling(count=2))]))
        family = MeasureFamily(Band(2))
        resolved = family.resolve(prior)
        before = posterior.estimate_support_error(
            functionals=resolved.functionals, draws=6, rng=np.random.default_rng(45)
        )
        enlarged = family.enlarged(resolved, before.directions(1))
        after = posterior.estimate_support_error(
            functionals=enlarged.functionals, draws=6, rng=np.random.default_rng(45)
        )
        assert after.mean.value == pytest.approx(before.remaining(1), rel=1e-8, abs=1e-12)

