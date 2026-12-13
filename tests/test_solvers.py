"""Solvers: declared preconditions, coordinate freedom, and correctness."""

import numpy as np
import pytest

from pygeoinf.algebra.operators import LinearOperator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.numerics import (
    BiCGStabSolver,
    CGSolver,
    CholeskySolver,
    ConvergenceError,
    EigenSolver,
    FlexibleCGSolver,
    GMRESSolver,
    IdentityPreconditioner,
    InverseOperator,
    JacobiPreconditioner,
    LSQRSolver,
    LUSolver,
    MinResSolver,
    SpectralPreconditioner,
)
from pygeoinf.testing import check_operator, check_traits
from pygeoinf.traits import Traits

from .conftest import (
    make_dense_metric_space,
    make_weighted_space,
)
from .doubles import NoCoordinatesError, StrictSpace
from .conftest import nonsymmetric, spd_operator
from .conftest import positive_definite

N = 12


def spd(rng, n=N):
    root = rng.normal(size=(n, n))
    return root @ root.T + n * np.identity(n)


@pytest.fixture
def spd_problem(rng):
    X = EuclideanSpace(N)
    matrix = spd(rng)
    A = LinearOperator.from_matrix(
        X, X, matrix, traits=Traits.POSITIVE_DEFINITE, form="components"
    )
    b = rng.normal(size=N)
    return A, b, np.linalg.solve(matrix, b)


SQUARE_SOLVERS = [
    CGSolver,
    MinResSolver,
    BiCGStabSolver,
    CholeskySolver,
    LUSolver,
    EigenSolver,
]


class TestCorrectness:
    @pytest.mark.parametrize("solver_class", SQUARE_SOLVERS)
    def test_solves_a_definite_system(self, solver_class, spd_problem, rng):
        A, b, exact = spd_problem
        result = solver_class()(A).solve(b)
        assert np.allclose(result.solution, exact, atol=1e-8)
        assert result.converged

    def test_minres_handles_an_indefinite_system(self, rng):
        """Where CG cannot go, and is not allowed to try."""
        X = EuclideanSpace(N)
        matrix = rng.normal(size=(N, N))
        matrix = matrix + matrix.T
        A = LinearOperator.from_matrix(
            X, X, matrix, traits=Traits.SELF_ADJOINT, form="components"
        )
        b = rng.normal(size=N)
        result = MinResSolver(rtol=1e-10)(A).solve(b)
        assert np.allclose(result.solution, np.linalg.solve(matrix, b), atol=1e-7)

    def test_bicgstab_handles_a_nonsymmetric_system(self, rng):
        X = EuclideanSpace(N)
        matrix = rng.normal(size=(N, N)) + N * np.identity(N)
        A = LinearOperator.from_matrix(X, X, matrix, form="components")
        b = rng.normal(size=N)
        result = BiCGStabSolver(rtol=1e-10)(A).solve(b)
        assert np.allclose(result.solution, np.linalg.solve(matrix, b), atol=1e-7)

    def test_solving_on_a_weighted_space(self, rng):
        """The metric must not leak into the answer."""
        X = make_weighted_space()
        n = X.dim
        matrix = spd(rng, n)
        A = LinearOperator.self_adjoint(
            X,
            lambda x: X.from_components(X.solve_gram(matrix @ X.to_components(x))),
            traits=Traits.POSITIVE_DEFINITE,
        )
        check_traits(A, rng=rng)
        b = X.random(rng=rng)
        solution = CGSolver(rtol=1e-12)(A).solve(b).solution
        assert np.allclose(X.to_components(A(solution)), X.to_components(b), atol=1e-8)


class TestDeclaredPreconditions:
    """A refusal, not an ``assert``, which ``-O`` deletes."""

    def test_cg_refuses_an_operator_that_has_not_earned_it(self, rng):
        X = EuclideanSpace(N)
        A = LinearOperator.from_matrix(
            X, X, spd(rng), form="components"
        )  # no traits claimed
        with pytest.raises(ValueError, match="POSITIVE_DEFINITE"):
            CGSolver()(A)

    def test_the_message_names_what_is_missing(self, rng):
        X = EuclideanSpace(N)
        A = LinearOperator.from_matrix(
            X, X, spd(rng), traits=Traits.SELF_ADJOINT, form="components"
        )
        with pytest.raises(ValueError, match="missing"):
            CGSolver()(A)

    def test_minres_accepts_mere_self_adjointness(self, rng):
        X = EuclideanSpace(N)
        A = LinearOperator.from_matrix(
            X, X, spd(rng), traits=Traits.SELF_ADJOINT, form="components"
        )
        assert isinstance(MinResSolver()(A), InverseOperator)

    def test_rectangular_systems_are_refused_with_a_pointer(self, rng):
        X, Y = EuclideanSpace(N), EuclideanSpace(5)
        A = LinearOperator.from_matrix(X, Y, rng.normal(size=(5, N)), form="components")
        with pytest.raises(ValueError, match="LeastSquaresSolver"):
            LUSolver()(A)

    def test_a_false_definiteness_claim_is_caught_during_the_solve(self, rng):
        """CG detects the lie itself, and says how to check the claim."""
        X = EuclideanSpace(N)
        matrix = rng.normal(size=(N, N))
        matrix = -(matrix @ matrix.T) - N * np.identity(N)
        liar = LinearOperator.from_matrix(
            X, X, matrix, traits=Traits.POSITIVE_DEFINITE, form="components"
        )
        with pytest.raises(ConvergenceError, match="check_traits"):
            CGSolver()(liar).solve(rng.normal(size=N))


class TestBreakdown:
    """A poisoned solve stops at once and says why.

    Checking only the curvature is not enough: a NaN from an ill-posed
    preconditioner would then run to the iteration cap -- 800 operator applications on a
    400-dimensional problem -- before "did not converge, residual nan", and
    under ``strict=False`` came back as a NaN solution with a warning.
    """

    @staticmethod
    def poisoned(space):
        nan = np.full(space.dim, np.nan)
        return LinearOperator.from_callables(
            space, space, lambda r: nan.copy(), adjoint=lambda r: nan.copy()
        )

    @pytest.mark.parametrize(
        "Solver",
        [
            "CGSolver",
            "FlexibleCGSolver",
            "MinResSolver",
            "GMRESSolver",
            "BiCGStabSolver",
        ],
    )
    def test_a_non_finite_residual_is_refused_at_once(self, spd_problem, Solver):
        from pygeoinf.numerics import solvers

        A, b, _ = spd_problem
        seen = []
        solver = getattr(solvers, Solver)(
            preconditioner=self.poisoned(A.domain),
            callback=lambda step: seen.append(step.iteration),
        )
        with pytest.raises(ConvergenceError, match="non-finite"):
            solver(A).solve(b)
        # Refused on the first poisoned step, not at the iteration cap.
        assert len(seen) <= 2

    def test_strict_false_does_not_downgrade_a_breakdown(self, spd_problem):
        A, b, _ = spd_problem
        with pytest.raises(ConvergenceError, match="non-finite"):
            CGSolver(strict=False, preconditioner=self.poisoned(A.domain))(A).solve(b)

    def test_an_overflowing_operator_is_refused(self, rng):
        """inf, not only NaN."""
        X = EuclideanSpace(N)
        huge = LinearOperator.from_callables(
            X, X, lambda x: 1e300 * x * 1e300, adjoint=lambda x: 1e300 * x * 1e300
        ).with_traits(Traits.POSITIVE_DEFINITE)
        with pytest.raises(ConvergenceError, match="non-finite"):
            with np.errstate(over="ignore"):
                CGSolver()(huge).solve(rng.normal(size=N) * 1e300)

    def test_cg_refuses_an_indefinite_preconditioner(self, spd_problem):
        """``(r, P r) <= 0`` is the textbook breakdown of preconditioned CG.
        The curvature check guards the operator; this one
        guards the preconditioner, and its message says which."""
        A, b, _ = spd_problem
        negative = -1.0 * LinearOperator.identity(A.domain)
        with pytest.raises(ConvergenceError, match="preconditioner is not positive"):
            CGSolver(preconditioner=negative)(A).solve(b)


class TestCoordinateFreedom:
    """The iterative solvers must never reach for a component map."""

    @pytest.fixture
    def strict_problem(self, rng):
        base = make_weighted_space()
        strict = StrictSpace(base)
        n = base.dim
        matrix = spd(rng, n)
        A = LinearOperator.self_adjoint(
            strict,
            lambda x: base.from_components(
                base.solve_gram(matrix @ base.to_components(x))
            ),
            traits=Traits.POSITIVE_DEFINITE,
        )
        return strict, A, strict.random(rng=rng)

    def test_cg_is_coordinate_free(self, strict_problem):
        strict, A, b = strict_problem
        result = CGSolver(rtol=1e-12)(A).solve(b)
        assert result.converged
        assert strict.norm(strict.subtract(A(result.solution), b)) < 1e-8

    def test_minres_is_coordinate_free(self, strict_problem):
        strict, A, b = strict_problem
        assert MinResSolver(rtol=1e-12)(A).solve(b).converged

    def test_bicgstab_is_coordinate_free(self, strict_problem):
        strict, A, b = strict_problem
        assert BiCGStabSolver(rtol=1e-12)(A).solve(b).converged

    def test_lsqr_is_coordinate_free(self, strict_problem):
        strict, A, b = strict_problem
        assert LSQRSolver(rtol=1e-12)(A).solve(b).converged

    def test_the_direct_solvers_do_need_coordinates(self, strict_problem):
        """The negative control: this split is real, not decorative."""
        _, A, _ = strict_problem
        # The refusal comes at the first solve, where the matrix is extracted;
        # building the inverse is free and touches no components.
        with pytest.raises(NoCoordinatesError):
            CholeskySolver()(A)(A.domain.zero())


class TestInverseOperator:
    def test_traits_propagate_through_inversion(self, spd_problem, rng):
        A, _, _ = spd_problem
        inverse = CholeskySolver()(A)
        assert Traits.POSITIVE_DEFINITE & inverse.traits
        check_traits(inverse, rng=rng)
        check_operator(inverse, rng=rng)

    def test_solves_on_threads_at_once_share_one_factorization(self, rng):
        """The matrix is extracted once however many threads make the first
        solves: they wait for one factorization."""
        import threading
        import time

        X = EuclideanSpace(N)
        matrix = rng.normal(size=(N, N))
        matrix = matrix @ matrix.T + N * np.identity(N)
        extractions = []

        def apply(x):
            extractions.append(1)
            time.sleep(0.001)
            return matrix @ x

        A = LinearOperator.from_callables(
            X,
            X,
            apply,
            adjoint=apply,
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        inverse = CholeskySolver()(A)
        start = threading.Barrier(4)
        out = [None] * 4

        def solve(k):
            start.wait()
            out[k] = inverse(np.ones(N))

        threads = [threading.Thread(target=solve, args=(k,)) for k in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(extractions) == N
        assert all(np.array_equal(out[0], x) for x in out)

    def test_an_inverse_crosses_to_worker_processes(self, spd_problem, rng):
        """Pickled as joblib ships work, before and after its factorization,
        and the copy solves as the original does."""
        from .conftest import joblib_cloudpickle

        pickler = joblib_cloudpickle()
        A, _, _ = spd_problem
        inverse = CholeskySolver()(A)
        y = A.codomain.random(rng=rng)
        fresh = pickler.loads(pickler.dumps(inverse))
        expected = inverse(y)
        factored = pickler.loads(pickler.dumps(inverse))
        for copy in (fresh, factored):
            assert np.allclose(copy(y), expected, rtol=0.0, atol=1e-12)

    def test_the_inverse_inverts(self, spd_problem, rng):
        A, _, _ = spd_problem
        inverse = CholeskySolver()(A)
        x = A.domain.random(rng=rng)
        assert np.allclose(inverse(A(x)), x, atol=1e-8)

    def test_the_adjoint_of_the_inverse_is_the_inverse_of_the_adjoint(self, rng):
        X = EuclideanSpace(N)
        matrix = rng.normal(size=(N, N)) + N * np.identity(N)
        A = LinearOperator.from_matrix(X, X, matrix, form="components")
        inverse = LUSolver()(A)
        check_operator(inverse, rng=rng)
        y = X.random(rng=rng)
        assert np.allclose(inverse.adjoint(y), np.linalg.solve(matrix.T, y), atol=1e-8)

    def test_it_composes_into_the_algebra(self, spd_problem, rng):
        A, b, exact = spd_problem
        inverse = CholeskySolver()(A)
        identity_like = inverse @ A
        x = A.domain.random(rng=rng)
        assert np.allclose(identity_like(x), x, atol=1e-8)

    def test_solvers_are_stateless(self, rng):
        """One solver, two operators, no interference."""
        X = EuclideanSpace(N)
        solver = CGSolver(rtol=1e-12)
        results = []
        for _ in range(2):
            matrix = spd(rng)
            A = LinearOperator.from_matrix(
                X, X, matrix, traits=Traits.POSITIVE_DEFINITE, form="components"
            )
            b = rng.normal(size=N)
            result = solver(A).solve(b)
            results.append((result, np.linalg.solve(matrix, b)))
        for result, exact in results:
            assert np.allclose(result.solution, exact, atol=1e-8)


class TestConvergenceReporting:
    def test_failure_raises_by_default(self, spd_problem):
        A, b, _ = spd_problem
        with pytest.raises(ConvergenceError, match="did not converge"):
            CGSolver(rtol=1e-16, max_iterations=1)(A).solve(b)

    def test_failure_can_be_downgraded(self, spd_problem):
        A, b, _ = spd_problem
        with pytest.warns(RuntimeWarning, match="did not converge"):
            result = CGSolver(rtol=1e-16, max_iterations=1, strict=False)(A).solve(b)
        assert not result.converged

    def test_lsqr_downgrades_to_the_same_warning(self, rng):
        """Every other iterative solver warns under ``strict=False``; LSQR
        returned the unconverged solve in silence."""
        A = LinearOperator.from_matrix(
            EuclideanSpace(12),
            EuclideanSpace(20),
            rng.normal(size=(20, 12)),
            form="components",
        )
        b = rng.normal(size=20)
        with pytest.raises(ConvergenceError, match="did not converge"):
            LSQRSolver(max_iterations=1)(A).solve(b)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            result = LSQRSolver(max_iterations=1, strict=False)(A).solve(b)
        assert not result.converged

    def test_lsqr_refuses_a_non_finite_residual(self, rng):
        """A NaN is a breakdown, refused at once as the other solvers refuse
        it, not run to the cap and reported as slow convergence."""
        X = EuclideanSpace(6)
        poisoned = LinearOperator.from_callables(
            X,
            X,
            lambda x: np.full(6, np.nan),
            adjoint=lambda y: np.full(6, np.nan),
        )
        with pytest.raises(ConvergenceError, match="non-finite"):
            LSQRSolver(strict=False)(poisoned).solve(X.random(rng=rng))

    def test_diagnostics_come_back_with_the_answer(self, spd_problem):
        A, b, _ = spd_problem
        result = CGSolver()(A).solve(b)
        assert result.iterations > 0
        assert result.residual_norm >= 0.0
        assert "iterations" in repr(result)

    def test_a_warm_start_costs_fewer_iterations(self, spd_problem):
        A, b, exact = spd_problem
        inverse = CGSolver(rtol=1e-10)(A)
        cold = inverse.solve(b)
        warm = inverse.solve(b, x0=A.domain.from_components(exact * 0.999))
        assert warm.iterations < cold.iterations

    @pytest.mark.parametrize("solver_class", [CGSolver, MinResSolver, BiCGStabSolver])
    def test_every_iterative_solver_reports_its_history(
        self, solver_class, spd_problem
    ):
        """The class docstring promised a callback for all of them; MINRES,
        BiCGStab and LSQR never called one and came back with an empty
        history, so a non-convergence in those three left no trail."""
        A, b, _ = spd_problem
        seen = []
        result = solver_class(
            rtol=1e-10,
            callback=lambda step: seen.append((step.iteration, step.residual)),
        )(A).solve(b)

        assert result.converged
        assert len(result.history) > 1
        assert len(seen) == len(result.history)
        assert [residual for _, residual in seen] == list(result.history)
        # The residual is being driven down, not merely recorded.
        assert result.history[-1] < result.history[0]

    def test_lsqr_reports_its_history(self, rng):
        A = LinearOperator.from_matrix(
            EuclideanSpace(12),
            EuclideanSpace(20),
            rng.normal(size=(20, 12)),
            form="components",
        )
        seen = []
        result = LSQRSolver(
            rtol=1e-12, callback=lambda step: seen.append(step.iteration)
        )(A).solve(rng.normal(size=20))
        assert len(result.history) > 1
        assert len(seen) == len(result.history)


class TestTheCallbackSeesVectorsOfTheSpace:
    def test_an_iterate_under_a_view_is_lifted(self, rng):
        """A direct sum has components but its vectors are tuples: a solve on
        the component views must still hand the callback tuples."""
        from pygeoinf.algebra.direct_sum import BlockDiagonalLinearOperator, DirectSum

        from .conftest import spd_matrix

        parts = [EuclideanSpace(2), EuclideanSpace(3)]
        blocks = [
            LinearOperator.from_matrix(
                part, part, spd_matrix(rng, part.dim), form="components"
            ).with_traits(Traits.POSITIVE_DEFINITE)
            for part in parts
        ]
        operator = BlockDiagonalLinearOperator(blocks)
        space = operator.domain
        assert isinstance(space, DirectSum)
        seen = []
        solver = CGSolver(callback=lambda step: seen.append(step.iterate))
        b = space.random(rng=rng)
        x = solver(operator).solve(b).solution
        assert seen and all(isinstance(iterate, tuple) for iterate in seen)
        assert np.allclose(space.to_components(seen[-1]), space.to_components(x))


class TestLSQRWarmStart:
    """``x0`` was accepted and silently dropped."""

    @pytest.fixture
    def least_squares(self, rng):
        domain, codomain = EuclideanSpace(20), EuclideanSpace(30)
        operator = LinearOperator.from_matrix(
            domain, codomain, rng.normal(size=(30, 20)), form="components"
        )
        return operator, rng.normal(size=30)

    def test_starting_from_the_answer_costs_one_iteration(self, least_squares):
        """It cost a full cold solve before, because ``solve_fn`` never passed
        ``x0`` down. Both halves are needed: the start has to reach the
        iteration, and the tolerances have to be relative to the data rather
        than to the shifted residual, which for a warm start is already ~0."""
        operator, data = least_squares
        inverse = LSQRSolver(rtol=1e-12)(operator)
        cold = inverse.solve(data)
        warm = inverse.solve(data, x0=cold.solution)

        assert cold.iterations > 5
        assert warm.iterations <= 2
        assert (
            operator.domain.norm(operator.domain.subtract(warm.solution, cold.solution))
            < 1e-10
        )

    def test_a_damped_warm_start_is_refused(self, least_squares):
        """Shifting moves the penalty onto the correction, which minimizes
        something else; this says so instead of doing it."""
        operator, data = least_squares
        inverse = LSQRSolver(damping=0.5)(operator)
        with pytest.raises(ValueError, match="cannot be warm-started"):
            inverse.solve(data, x0=operator.domain.random())


class TestPreconditioning:
    def test_identity_preconditioner_changes_nothing(self, spd_problem):
        A, b, exact = spd_problem
        result = CGSolver(preconditioner=IdentityPreconditioner())(A).solve(b)
        assert np.allclose(result.solution, exact, atol=1e-8)

    def test_jacobi_helps_a_badly_scaled_system(self, rng):
        X = EuclideanSpace(N)
        scales = np.logspace(0, 5, N)
        matrix = np.diag(scales) + 0.01 * np.identity(N)
        A = LinearOperator.from_matrix(
            X, X, matrix, traits=Traits.POSITIVE_DEFINITE, form="components"
        )
        b = rng.normal(size=N)
        # The plain solve on a condition number of 1e5 may not meet the
        # tolerance within the default cap; it is the comparator, not the claim.
        plain = CGSolver(rtol=1e-10, strict=False)(A).solve(b)
        preconditioned = CGSolver(rtol=1e-10, preconditioner=JacobiPreconditioner())(
            A
        ).solve(b)
        assert preconditioned.iterations < plain.iterations
        assert np.allclose(
            preconditioned.solution, np.linalg.solve(matrix, b), atol=1e-6
        )

    def test_a_ready_made_operator_is_accepted(self, spd_problem, rng):
        A, b, exact = spd_problem
        approximate_inverse = CholeskySolver()(A)
        result = CGSolver(preconditioner=approximate_inverse)(A).solve(b)
        assert np.allclose(result.solution, exact, atol=1e-8)
        assert result.iterations <= 2

    def test_jacobi_needs_coordinates(self, rng):
        base = make_weighted_space()
        strict = StrictSpace(base)
        A = LinearOperator.self_adjoint(
            strict, lambda x: base.scale(2.0, x), traits=Traits.POSITIVE_DEFINITE
        )
        with pytest.raises(NoCoordinatesError):
            JacobiPreconditioner()(A)


class TestLeastSquares:
    @pytest.mark.parametrize("shape", [(7, 12), (12, 7), (9, 9)])
    def test_matches_dense_least_squares(self, shape, rng):
        m, n = shape
        X, Y = EuclideanSpace(n), EuclideanSpace(m)
        matrix = rng.normal(size=(m, n))
        b = rng.normal(size=m)
        A = LinearOperator.from_matrix(X, Y, matrix, form="components")
        result = LSQRSolver(rtol=1e-13)(A).solve(b)
        assert np.allclose(
            result.solution, np.linalg.lstsq(matrix, b, rcond=None)[0], atol=1e-8
        )

    def test_damping_solves_the_regularized_problem(self, rng):
        n, m, damping = 12, 7, 0.7
        X, Y = EuclideanSpace(n), EuclideanSpace(m)
        matrix = rng.normal(size=(m, n))
        b = rng.normal(size=m)
        A = LinearOperator.from_matrix(X, Y, matrix, form="components")
        result = LSQRSolver(damping=damping, rtol=1e-13)(A).solve(b)
        expected = np.linalg.solve(
            matrix.T @ matrix + damping**2 * np.identity(n), matrix.T @ b
        )
        assert np.allclose(result.solution, expected, atol=1e-8)

    def test_the_pseudo_inverse_claims_no_invertibility(self, rng):
        X, Y = EuclideanSpace(12), EuclideanSpace(7)
        A = LinearOperator.from_matrix(
            X, Y, rng.normal(size=(7, 12)), form="components"
        )
        assert LSQRSolver()(A).traits == Traits.NONE

    def test_negative_damping_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            LSQRSolver(damping=-1.0)


class TestDirectInverseAdjoint:
    """The adjoint of a factorized inverse must reuse the factorization."""

    def test_it_does_not_refactorize(self, rng):
        """``inv.adjoint`` inverted ``A*`` from scratch: a second matrix
        extraction and a second factorization of what is, up to a transpose,
        the same matrix. And ``_adjoint_value`` went through a *second* cache,
        so both paths built their own.
        """
        space = EuclideanSpace(50)
        matrix = rng.normal(size=(50, 50)) + 50.0 * np.identity(50)
        applications = 0

        def value(x):
            nonlocal applications
            applications += 1
            return matrix @ x

        def adjoint(y):
            nonlocal applications
            applications += 1
            return matrix.T @ y

        operator = LinearOperator.from_callables(space, space, value, adjoint=adjoint)
        inverse = LUSolver()(operator)
        # The extraction happens at the first solve, so make one; what is
        # being tested is that the adjoint then adds nothing.
        probe = rng.normal(size=50)
        inverse(probe)

        applications = 0
        recovered = inverse.adjoint(probe)
        assert applications == 0
        # Second path, which shares the factorization.
        inverse.adjoint_inverse(probe)
        assert applications == 0

        # And it is the right operator: A* (A*)^-1 x == x.
        applications = 0
        assert operator.adjoint(recovered) == pytest.approx(probe)

    def test_it_is_right_on_a_weighted_space(self, rng):
        """The transposed solve carries the metric, and that is where a sign or
        a Gram in the wrong place would show."""
        space = make_weighted_space()
        size = space.dim
        matrix = rng.normal(size=(size, size)) + size * np.identity(size)
        operator = LinearOperator.from_matrix(space, space, matrix, form="components")
        inverse = LUSolver()(operator)

        probe = space.random(rng=rng)
        recovered = operator.adjoint(inverse.adjoint(probe))
        assert space.norm(space.subtract(recovered, probe)) < 1e-10 * space.norm(probe)


class TestIterativeInverseAdjoint:
    """The adjoint solve is preconditioned by ``P*``, from the same ``P``."""

    @pytest.mark.parametrize(
        "build", [lambda: EuclideanSpace(40), lambda: make_dense_metric_space(40)]
    )
    @pytest.mark.parametrize("Solver", ["BiCGStabSolver", "GMRESSolver"])
    def test_a_fixed_preconditioner_is_transposed_for_the_adjoint(
        self, build, Solver, rng
    ):
        """With ``P == A^-1`` exactly, both solves should take one step. An
        adjoint handed ``P`` itself, which is no preconditioner for ``A*``
        at all, would converge, to the right answer, in thirteen."""
        from pygeoinf.numerics import solvers

        space = build()
        size = space.dim
        matrix = rng.normal(size=(size, size)) + 4.0 * np.diag(
            np.linspace(1.0, size, size)
        )
        operator = LinearOperator.from_matrix(space, space, matrix, form="galerkin")
        solver = getattr(solvers, Solver)(
            rtol=1e-10, strict=False, preconditioner=LUSolver()(operator)
        )
        inverse = solver(operator)
        probe = space.random(rng=rng)
        forward = inverse.solve(probe)
        adjoint = inverse.adjoint.solve(probe)
        assert forward.iterations <= 2
        assert adjoint.iterations <= 2
        recovered = operator.adjoint(adjoint.solution)
        assert space.norm(space.subtract(recovered, probe)) < 1e-8 * space.norm(probe)

    def test_a_deferred_direct_preconditioner_is_factorized_once(
        self, rng, monkeypatch
    ):
        """``P*`` is one transposed solve away from ``P``; the adjoint must
        not rebuild the preconditioner from ``A*`` and factorize it again."""
        space = EuclideanSpace(30)
        matrix = rng.normal(size=(30, 30)) + 30.0 * np.identity(30)
        operator = LinearOperator.from_matrix(space, space, matrix, form="galerkin")
        factorizations = 0
        original = LUSolver._factorize

        def counting(self, *args, **kwargs):
            nonlocal factorizations
            factorizations += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(LUSolver, "_factorize", counting)
        inverse = BiCGStabSolver(rtol=1e-10, preconditioner=LUSolver())(operator)
        probe = space.random(rng=rng)
        inverse(probe)
        recovered = operator.adjoint(inverse.adjoint(probe))
        assert factorizations == 1
        assert space.norm(space.subtract(recovered, probe)) < 1e-8 * space.norm(probe)


class TestADirectSolverFactorisesOnFirstUse:
    """``solver(A)`` is free; the matrix is extracted and factorized on the
    first solve and kept. Paying the O(dim) extraction and O(dim^3)
    factorization at construction would cost 0.40 s at dimension 1500 to
    build an estimator that is then reduced, swept or made a surrogate of;
    factorizing inside every posterior call is the other wrong answer."""

    @pytest.mark.parametrize("Solver", [LUSolver, CholeskySolver, EigenSolver])
    def test_nothing_happens_until_the_first_solve(self, Solver, rng, monkeypatch):
        space = EuclideanSpace(20)
        root = rng.normal(size=(20, 20))
        operator = LinearOperator.from_matrix(
            space,
            space,
            root @ root.T + 20.0 * np.identity(20),
            traits=Traits.POSITIVE_DEFINITE,
            form="galerkin",
        )
        factorizations = []
        original = Solver._factorize
        monkeypatch.setattr(
            Solver,
            "_factorize",
            lambda self, m: (factorizations.append(1), original(self, m))[1],
        )
        extractions = []
        matrix = LinearOperator.matrix

        def counting_matrix(self, *args, **kwargs):
            if self is operator:  # the operator's extraction, not the inverse's own
                extractions.append(1)
            return matrix(self, *args, **kwargs)

        monkeypatch.setattr(LinearOperator, "matrix", counting_matrix)

        inverse = Solver()(operator)
        assert factorizations == [] and extractions == []
        y = space.random(rng=rng)
        first = inverse(y)
        assert len(factorizations) == 1 and len(extractions) == 1
        inverse(y)
        inverse.adjoint(y)
        inverse.matrix()
        assert len(factorizations) == 1 and len(extractions) == 1
        assert np.allclose(operator(first), y)


class TestProgressCallback:
    """The diagnostic an inversion otherwise discards."""

    def test_it_records_the_last_solve(self, spd_problem):
        from pygeoinf.numerics.solvers import ProgressCallback

        A, b, _ = spd_problem
        progress = ProgressCallback()
        result = CGSolver(rtol=1e-10, callback=progress)(A).solve(b)

        assert progress.iterations == result.iterations
        assert progress.residual == pytest.approx(result.residual_norm)
        assert list(progress.residuals) == list(result.history)

    def test_it_resets_between_solves(self, spd_problem, rng):
        """An estimator solves more than once -- at construction and at every
        application -- so the counts have to belong to the last one rather than
        accumulating."""
        from pygeoinf.numerics.solvers import ProgressCallback

        A, b, _ = spd_problem
        progress = ProgressCallback()
        inverse = CGSolver(rtol=1e-10, callback=progress)(A)
        inverse.solve(b)
        first = progress.iterations
        inverse.solve(A.domain.random(rng=rng))
        assert progress.iterations > 0
        assert len(progress.residuals) == progress.iterations + 1
        assert first > 0

    def test_it_reports_only_when_asked(self, spd_problem):
        """A library that writes to stdout uninvited is a nuisance inside a
        loop, so nothing is printed without a sink."""
        from pygeoinf.numerics.solvers import ProgressCallback

        A, b, _ = spd_problem
        lines = []
        CGSolver(rtol=1e-10, callback=ProgressCallback(report=lines.append))(A).solve(b)
        assert lines
        assert lines[0].startswith("iteration 0:")

    def test_it_survives_an_estimator(self, rng):
        """The workflow it exists for: pyslfp prints the iteration count after
        every solve, and ``est(data)`` discards the SolveResult."""
        import pygeoinf as gi
        from pygeoinf.numerics.solvers import ProgressCallback

        model, data_space = EuclideanSpace(30), EuclideanSpace(15)
        forward = LinearOperator.from_matrix(
            model, data_space, rng.normal(size=(15, 30)), form="components"
        )
        problem = gi.LinearForwardProblem(
            forward, error=gi.GaussianMeasure.from_standard_deviation(data_space, 0.1)
        )
        prior = gi.GaussianMeasure.from_standard_deviation(model, 1.0)
        progress = ProgressCallback()
        estimator = gi.LinearGaussianInversion(
            problem, prior, solver=CGSolver(rtol=1e-10, callback=progress)
        )
        _, observed = problem.synthetic_model_and_data(prior, rng=rng)
        estimator(observed)
        assert progress.iterations > 0


class TestSolutionTracking:
    """The callback can see the iterate, which is what
    ``SolutionTrackingCallback`` needs: a residual history is not a solution
    history."""

    @pytest.fixture
    def square_problem(self, rng):
        """Non-symmetric, for the solvers that do not need symmetry."""
        n = 24
        M = rng.normal(size=(n, n))
        M = M @ M.T + n * np.eye(n) + 0.3 * rng.normal(size=(n, n))
        A = LinearOperator.from_matrix(
            EuclideanSpace(n), EuclideanSpace(n), M, form="components"
        )
        return A, rng.normal(size=n)

    @pytest.mark.parametrize("solver_class", [CGSolver, FlexibleCGSolver, MinResSolver])
    def test_the_iterates_carry_the_residuals_they_report(
        self, solver_class, spd_problem
    ):
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A, b, _ = spd_problem
        path = SolutionTrackingCallback()
        result = solver_class(rtol=1e-10, callback=path)(A).solve(b)

        assert len(path.iterates) == result.iterations + 1
        space = A.domain
        for x, residual in zip(path.iterates, path.residuals):
            true = space.norm(space.subtract(b, A(x)))
            assert true == pytest.approx(residual, rel=1e-6, abs=1e-12)
        assert np.allclose(path.iterates[-1], result.solution)

    @pytest.mark.parametrize("solver_class", [BiCGStabSolver, GMRESSolver])
    def test_the_unsymmetric_solvers_do_too(self, solver_class, square_problem):
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A, b = square_problem
        path = SolutionTrackingCallback()
        result = solver_class(rtol=1e-10, callback=path)(A).solve(b)

        assert result.converged
        assert len(path.iterates) == len(path.residuals) > 2
        space = A.domain
        for x, residual in zip(path.iterates, path.residuals):
            true = space.norm(space.subtract(b, A(x)))
            assert true == pytest.approx(residual, rel=1e-6, abs=1e-10)
        assert np.allclose(path.iterates[-1], result.solution)

    def test_gmres_forms_the_iterate_inside_a_cycle(self, square_problem):
        """GMRES only assembles its iterate at the end of a restart cycle, so
        the one it hands out mid-cycle is built from the Arnoldi basis on
        demand; with a short restart the path crosses several cycles."""
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A, b = square_problem
        path = SolutionTrackingCallback()
        result = GMRESSolver(rtol=1e-10, restart=5, callback=path)(A).solve(b)

        assert result.converged and result.iterations > 5
        assert len(path.iterates) == len(path.residuals)
        space = A.domain
        for x, residual in zip(path.iterates, path.residuals):
            true = space.norm(space.subtract(b, A(x)))
            assert true == pytest.approx(residual, rel=1e-6, abs=1e-10)

    def test_gmres_does_not_form_the_iterate_unless_asked(
        self, square_problem, monkeypatch
    ):
        """The assembly costs a triangular solve and a vector operation per
        basis vector; a callback that only counts steps must not pay it."""
        from pygeoinf.numerics import solvers
        from pygeoinf.numerics.solvers import (
            ProgressCallback,
            SolutionTrackingCallback,
        )

        A, b = square_problem
        solves = []
        real = solvers._triangular_weights
        monkeypatch.setattr(
            solvers,
            "_triangular_weights",
            lambda *a, **k: (solves.append(1), real(*a, **k))[1],
        )
        GMRESSolver(rtol=1e-10, restart=5, callback=ProgressCallback())(A).solve(b)
        counting = len(solves)
        solves.clear()
        path = SolutionTrackingCallback()
        GMRESSolver(rtol=1e-10, restart=5, callback=path)(A).solve(b)
        assert len(solves) == counting + len(path.iterates) - 1

    def test_lsqr_tracks_its_iterates(self, rng):
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A = LinearOperator.from_matrix(
            EuclideanSpace(12),
            EuclideanSpace(20),
            rng.normal(size=(20, 12)),
            form="components",
        )
        b = rng.normal(size=20)
        path = SolutionTrackingCallback()
        result = LSQRSolver(rtol=1e-12, callback=path)(A).solve(b)

        assert len(path.iterates) == len(path.residuals) == result.iterations
        domain, codomain = A.domain, A.codomain
        for x, residual in zip(path.iterates, path.residuals):
            normal = domain.norm(A.adjoint(codomain.subtract(b, A(x))))
            assert normal == pytest.approx(residual, rel=1e-6, abs=1e-9)
        assert np.allclose(path.iterates[-1], result.solution)

    def test_the_iterates_are_independent_copies(self, spd_problem):
        """The solvers update in place; a history of live references would be
        a history in which every entry is the final answer."""
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A, b, _ = spd_problem
        path = SolutionTrackingCallback()
        CGSolver(rtol=1e-10, callback=path)(A).solve(b)
        assert not np.allclose(path.iterates[0], path.iterates[-1])
        first = path.iterates[1].copy()
        path.iterates[-1][:] = 0.0
        assert np.array_equal(path.iterates[1], first)

    def test_it_resets_between_solves(self, spd_problem, rng):
        from pygeoinf.numerics.solvers import SolutionTrackingCallback

        A, b, _ = spd_problem
        path = SolutionTrackingCallback()
        inverse = CGSolver(rtol=1e-10, callback=path)(A)
        inverse.solve(b)
        inverse.solve(A.domain.random(rng=rng))
        assert len(path.iterates) == path.iterations + 1

    def test_a_step_says_what_it_is(self, spd_problem):
        from pygeoinf.numerics.solvers import SolveStep

        steps = []
        A, b, _ = spd_problem
        CGSolver(rtol=1e-10, callback=steps.append)(A).solve(b)
        assert all(isinstance(step, SolveStep) for step in steps)
        assert repr(steps[0]).startswith("SolveStep(iteration=0")


class TestPreconditionedMinRes:
    """MINRES with a preconditioner.

    A class that advertised preconditioning through its base and then refused
    it once a solve was under way would fail in the worst place to find out.
    """

    @staticmethod
    def indefinite(space, rng, spread=300.0):
        """Self-adjoint with eigenvalues of both signs, which is the case
        MINRES exists for and CG cannot touch."""
        n = space.dim
        basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
        eigenvalues = np.concatenate(
            [
                np.linspace(1.0, spread, n - n // 3),
                -np.linspace(1.0, spread / 4.0, n // 3),
            ]
        )
        matrix = basis @ np.diag(eigenvalues) @ basis.T
        return LinearOperator.from_matrix(
            space,
            space,
            0.5 * (matrix + matrix.T),
            form="galerkin",
            traits=Traits.SELF_ADJOINT,
        )

    def test_it_solves_an_indefinite_system(self, rng):
        space = EuclideanSpace(60)
        operator = self.indefinite(space, rng)
        wanted = space.random(rng=rng)

        result = (
            MinResSolver(rtol=1e-10, max_iterations=3000)
            .with_preconditioner(JacobiPreconditioner())(operator)
            .solve(operator(wanted))
        )
        assert result.converged
        assert space.norm(space.subtract(result.solution, wanted)) < 1e-8 * space.norm(
            wanted
        )

    def test_it_is_what_makes_a_dense_metric_solvable(self, rng):
        """The preconditioning is real rather than merely accepted: on a
        non-diagonal Gram matrix the Jacobi-preconditioned method reaches
        the answer, and in no more steps than the plain one, which on this
        problem loses its orthogonality long before it gets there. The plain
        run is a capped comparator, not a claim: in exact arithmetic it
        would finish within the dimension, so how far it gets is a matter
        of rounding."""
        space = make_dense_metric_space(40)
        operator = self.indefinite(space, rng)
        wanted = space.random(rng=rng)
        right_hand_side = operator(wanted)

        plain = MinResSolver(rtol=1e-10, max_iterations=200, strict=False)(
            operator
        ).solve(right_hand_side)
        preconditioned = (
            MinResSolver(rtol=1e-10, max_iterations=3000)
            .with_preconditioner(JacobiPreconditioner())(operator)
            .solve(right_hand_side)
        )

        assert preconditioned.converged
        assert preconditioned.iterations <= plain.iterations
        assert space.norm(
            space.subtract(preconditioned.solution, wanted)
        ) < 1e-6 * space.norm(wanted)

    def test_the_unpreconditioned_path_is_untouched(self, rng):
        """Passing no preconditioner must run the same recurrences it always
        did: with M the identity the M-norm is the norm."""
        space = EuclideanSpace(N)
        operator = LinearOperator.from_matrix(
            space, space, spd(rng), form="galerkin", traits=Traits.POSITIVE_DEFINITE
        )
        wanted = space.random(rng=rng)
        result = MinResSolver(rtol=1e-12)(operator).solve(operator(wanted))
        assert result.converged
        assert space.norm(space.subtract(result.solution, wanted)) < 1e-9

    def test_an_indefinite_preconditioner_is_refused(self, rng):
        """It runs in the inner product M induces, so an indefinite M has no
        inner product to offer. Said plainly, rather than as a NaN twenty
        iterations later."""
        space = EuclideanSpace(20)
        operator = self.indefinite(space, rng)
        flipped = LinearOperator.self_adjoint(
            space, lambda x: -x, traits=Traits.SELF_ADJOINT
        )

        solver = MinResSolver(max_iterations=50).with_preconditioner(flipped)
        # A ConvergenceError, as CG reports its indefinite preconditioner:
        # one kind of failure, one exception to catch.
        with pytest.raises(ConvergenceError, match="positive-definite"):
            solver(operator).solve(space.random(rng=rng))


class TestPreconditionersStaySparse:
    """Neither of these may form the dense matrix.

    Both did, which defeats the point of them: a sparse preconditioner exists
    for the case where the dense matrix does not fit, and forming it to decide
    which entries to keep gives that away; a matrix-free operator is probed
    column by column for exactly this reason.
    """

    @staticmethod
    def banded(n, rng):
        """Applied matrix-free, so nothing dense exists unless someone makes
        it. Tridiagonal and diagonally dominant, hence positive definite."""
        diagonal = np.full(n, 4.0)
        off = rng.uniform(0.2, 0.5, n - 1)

        def apply(c):
            out = diagonal * c
            out[:-1] += off * c[1:]
            out[1:] += off * c[:-1]
            return out

        return LinearOperator.self_adjoint(
            EuclideanSpace(n), apply, traits=Traits.POSITIVE_DEFINITE
        )

    @staticmethod
    def build(which, n):
        from pygeoinf.numerics.preconditioners import (
            BlockPreconditioner,
            ColumnThresholdedPreconditioner,
        )

        if which == "block":
            return BlockPreconditioner(
                [list(range(i, min(i + 20, n))) for i in range(0, n, 20)]
            )
        return ColumnThresholdedPreconditioner(0.1)

    @pytest.mark.parametrize("which", ["block", "thresholded"])
    def test_it_never_forms_the_dense_matrix(self, which, rng, monkeypatch):
        """Named directly: the dense route is not merely avoided by accident,
        it is not taken."""
        from pygeoinf.algebra.operators import LinearOperator as Operator

        def refuse(*args, **kwargs):
            raise AssertionError("the dense matrix was formed")

        monkeypatch.setattr(Operator, "matrix", refuse)
        self.build(which, 200)(self.banded(200, rng))

    @pytest.mark.parametrize("which", ["block", "thresholded"])
    def test_and_it_still_preconditions(self, which, rng):
        """Sparse and useless would be no improvement."""
        n = 200
        operator = self.banded(n, rng)
        space = operator.domain
        wanted = space.random(rng=rng)
        preconditioner = self.build(which, n)

        result = (
            CGSolver(rtol=1e-10)
            .with_preconditioner(preconditioner)(operator)
            .solve(operator(wanted))
        )
        assert result.converged
        assert space.norm(space.subtract(result.solution, wanted)) < 1e-8


class TestJacobiCanEstimate:
    """The diagonal can be estimated from a few probes, not only read exactly
    at one operator application per component -- which on a large
    matrix-free operator is the whole reason someone reached for a
    preconditioner in the first place."""

    @staticmethod
    def problem(rng, n=400):
        matrix = rng.standard_normal((n, n))
        matrix = matrix @ matrix.T / n + np.diag(rng.uniform(1.0, 20.0, n))
        space = EuclideanSpace(n)
        # Matrix-free, so nothing can read the diagonal off a stored array.
        operator = LinearOperator.self_adjoint(
            space, lambda c: matrix @ c, traits=Traits.POSITIVE_DEFINITE
        )
        return space, operator

    def test_an_estimate_preconditions_about_as_well(self, rng):
        """Measured: 20 probes builds in 0.6 ms against 12.1 exact, and costs
        14 CG iterations against 13. Unpreconditioned is 38."""
        space, operator = self.problem(rng)
        wanted = space.random(rng=rng)
        right_hand_side = operator(wanted)

        counts = {}
        for label, preconditioner in [
            ("exact", JacobiPreconditioner()),
            (
                "estimated",
                JacobiPreconditioner(samples=20, rng=np.random.default_rng(1)),
            ),
        ]:
            result = (
                CGSolver(rtol=1e-10, max_iterations=2000)
                .with_preconditioner(preconditioner)(operator)
                .solve(right_hand_side)
            )
            assert result.converged
            counts[label] = result.iterations

        plain = CGSolver(rtol=1e-10, max_iterations=2000)(operator).solve(
            right_hand_side
        )
        assert counts["estimated"] <= counts["exact"] + 5
        assert counts["estimated"] < plain.iterations / 2

    def test_it_costs_fewer_applications(self, rng):
        """The point of it. Exact is one application per component."""
        space, operator = self.problem(rng)
        counted = {"n": 0}
        original = operator._value

        def counting(x):
            counted["n"] += 1
            return original(x)

        object.__setattr__(operator, "_value", counting)

        JacobiPreconditioner(samples=20, rng=np.random.default_rng(1))(operator)
        assert counted["n"] <= 20

    def test_no_samples_at_all_is_refused(self):
        with pytest.raises(ValueError, match="At least one sample"):
            JacobiPreconditioner(samples=0)


class TestPreconditionerReplacement:
    """Returning the solver unchanged is not the same thing as attaching."""

    def test_replacing_one_is_refused(self, rng):
        space = EuclideanSpace(8)
        solver = CGSolver(preconditioner=LinearOperator.identity(space))
        with pytest.raises(ValueError, match="already has a preconditioner"):
            solver.with_preconditioner(JacobiPreconditioner())

    def test_attaching_to_a_bare_solver_still_works(self, rng):
        attached = CGSolver().with_preconditioner(JacobiPreconditioner())
        assert isinstance(attached.preconditioner, JacobiPreconditioner)
        assert CGSolver().preconditioner is None


class TestSquareMeansTheSameSpace:
    """Matching dimensions are not enough: every iterative method here adds
    the iterate to the residual, so the two must be vectors of one space. Two
    spaces of equal dimension over the same vectors but different metrics
    would give a plausible wrong answer rather than an error."""

    def test_a_metric_mismatch_is_refused(self, rng):
        space = EuclideanSpace(4)
        other = make_weighted_space()
        assert space.dim == other.dim

        operator = LinearOperator.from_matrix(
            space, other, np.eye(4), form="components"
        )
        with pytest.raises(ValueError, match="not the same space"):
            CGSolver()(operator)


class TestWoodburyInnerDefault:
    """A strict inner solver aborts the outer solve, so the default is
    forgiving; and the forms claim self-adjointness, which ordinary CG relies
    on to below its own tolerance, so the default is tight. At ``1e-3`` the
    claim fails by a quarter, and CG with the preconditioner need not
    converge where CG alone takes four steps."""

    def test_the_default_inner_solver_is_tight_and_forgiving(self):
        from pygeoinf.numerics.preconditioners import WoodburyPreconditioner

        space = EuclideanSpace(6)
        identity = LinearOperator.identity(space)
        preconditioner = WoodburyPreconditioner(identity, identity, identity)

        inner = preconditioner._inner_solver()
        assert not inner._strict
        assert inner.rtol <= 1e-10

    def test_the_default_composes_with_ordinary_cg(self, rng):
        from pygeoinf.numerics import NormalOperator
        from pygeoinf.numerics.preconditioners import WoodburyPreconditioner
        from pygeoinf.probability.gaussian import GaussianMeasure

        from .conftest import spd_matrix

        model = make_dense_metric_space(12)
        data = make_weighted_space()
        forward = LinearOperator.from_matrix(
            model, data, rng.standard_normal((data.dim, model.dim)), form="components"
        )
        prior = GaussianMeasure.from_covariance_matrix(
            model, 0.1 * spd_matrix(rng, model.dim), form="galerkin"
        )
        weights = data.gram_diagonal()
        deviations = np.array([0.1, 0.2, 0.3, 0.4])
        error = GaussianMeasure.from_covariance_matrix(
            data, np.diag(weights * deviations**2 * weights), form="galerkin"
        )
        normal = NormalOperator(forward, prior, error=error)
        preconditioner = WoodburyPreconditioner.from_normal(normal)(normal)
        check_traits(preconditioner, rng=rng, rtol=1e-6)
        b = data.random(rng=rng)
        plain = CGSolver(rtol=1e-10)(normal).solve(b)
        result = CGSolver(rtol=1e-10, preconditioner=preconditioner)(normal).solve(b)
        assert result.converged and result.iterations <= plain.iterations
        true = data.norm(data.subtract(b, normal(result.solution)))
        assert true <= 1e-9 * data.norm(b)


class TestSparsePreconditionerTraits:
    """A sparse approximate inverse may claim self-adjointness only where it
    has it.

    Both classes claimed ``SELF_ADJOINT`` unconditionally -- on a
    non-self-adjoint operator, and on ``form="components"`` of a self-adjoint
    one over a space whose metric is not the identity, where the inverse's
    component matrix is ``B^-1`` and ``G B^-1`` is not symmetric.
    ``check_traits`` fails on a dense Gram, and preconditioned CG would have
    converged quietly to something else.
    """

    @staticmethod
    def preconditioners(form):
        from pygeoinf.numerics.preconditioners import (
            BandedPreconditioner,
            BlockPreconditioner,
        )

        return [
            BandedPreconditioner(1, form=form),
            BlockPreconditioner([[0, 1], [2, 3]], form=form),
        ]

    @staticmethod
    def dense_metric_operator(rng, dim, *, self_adjoint):
        space = make_dense_metric_space(dim)
        matrix = rng.standard_normal((dim, dim)) + dim * np.identity(dim)
        if not self_adjoint:
            return LinearOperator.from_matrix(space, space, matrix, form="components")
        symmetric = matrix @ matrix.T + dim * np.identity(dim)
        return LinearOperator.from_matrix(
            space,
            space,
            symmetric,
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )

    @pytest.mark.parametrize("index", [0, 1])
    def test_a_non_self_adjoint_operator_gives_no_claim(self, index, rng):
        operator = self.dense_metric_operator(rng, 8, self_adjoint=False)
        inverse = self.preconditioners("components")[index](operator)
        assert not (Traits.SELF_ADJOINT & inverse.traits)
        check_traits(inverse, rng=rng)

    @pytest.mark.parametrize("index", [0, 1])
    def test_the_components_form_gives_no_claim_on_a_dense_metric(self, index, rng):
        """The operator *is* self-adjoint; the banded components matrix still
        does not represent a self-adjoint inverse there."""
        operator = self.dense_metric_operator(rng, 8, self_adjoint=True)
        inverse = self.preconditioners("components")[index](operator)
        assert not (Traits.SELF_ADJOINT & inverse.traits)
        check_traits(inverse, rng=rng)

    @pytest.mark.parametrize("index", [0, 1])
    def test_the_galerkin_form_keeps_the_claim(self, index, rng):
        """Where it is true, it is still made: ``G B^-1 G`` is symmetric."""
        operator = self.dense_metric_operator(rng, 8, self_adjoint=True)
        inverse = self.preconditioners("galerkin")[index](operator)
        assert Traits.SELF_ADJOINT & inverse.traits
        check_traits(inverse, rng=rng)

    @pytest.mark.parametrize("index", [0, 1])
    def test_an_orthonormal_space_keeps_it_in_components(self, index, rng):
        """There ``G`` is the identity and the two forms coincide."""
        space = EuclideanSpace(8)
        operator = LinearOperator.from_matrix(
            space,
            space,
            spd(rng, 8),
            form="components",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        inverse = self.preconditioners("components")[index](operator)
        assert Traits.SELF_ADJOINT & inverse.traits
        check_traits(inverse, rng=rng)


class TestDampedSolvesExtractsItsMatricesOnce:
    """A direct solver factorizes a matrix, and it gets one by asking the
    member of the family for it. Where the member cannot write its own matrix
    down that costs ``dim`` applications, and a sweep that paid it again at
    every multiplier although only the scalar had changed would spend, at
    dimension 200 and nine multipliers, 1800 applications where 200 do.
    """

    @staticmethod
    def family(space, solver, *, counter=None, stored=False):
        from pygeoinf.numerics import DampedSolves

        rng = np.random.default_rng(20260830)
        matrix = rng.standard_normal((space.dim, space.dim))
        matrix = matrix @ matrix.T + space.dim * np.identity(space.dim)

        if stored:
            base = LinearOperator.from_matrix(
                space,
                space,
                matrix,
                form="galerkin",
                traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
            )
        else:
            # Matrix-free, so nothing can read its matrix: the case the
            # caching exists for. The action is the Galerkin matrix's, so the
            # operator is self-adjoint on whatever metric the space carries.
            def apply(x):
                if counter is not None:
                    counter.append(1)
                return space.from_components(
                    space.solve_gram(matrix @ space.to_components(x))
                )

            base = LinearOperator.self_adjoint(
                space, apply, traits=Traits.POSITIVE_SEMIDEFINITE
            )
        return matrix, DampedSolves(
            base,
            LinearOperator.identity(space),
            solver,
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )

    def test_the_sweep_costs_one_extraction_not_one_per_multiplier(self, rng):
        space = EuclideanSpace(20)
        counter: list[int] = []
        matrix, solves = self.family(space, CholeskySolver(), counter=counter)
        vector = space.random(rng=rng)

        for damping in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            solution = solves.solve(damping, vector).solution
            expected = np.linalg.solve(
                matrix + damping * np.identity(space.dim), vector
            )
            assert solution == pytest.approx(expected, rel=1e-9)

        # One extraction of the base, and none of the identity, which reads
        # its own matrix, however many multipliers.
        assert len(counter) == space.dim

    def test_it_is_right_on_a_metric_that_is_not_diagonal(self, rng):
        """The two matrices are added in the solver's own form, so the metric
        has to be carried by the extraction rather than by the sum. Checked
        against the member built the old way."""
        space = make_dense_metric_space(12)
        _, solves = self.family(space, CholeskySolver())
        vector = space.random(rng=rng)

        for damping in (0.5, 3.0):
            solution = solves.solve(damping, vector).solution
            member = solves.base + damping * solves.shift
            residual = space.subtract(member(solution), vector)
            assert space.norm(residual) < 1e-9 * space.norm(vector)

    def test_a_member_that_knows_its_matrix_is_left_alone(self):
        """The sum of two matrix-backed operators reads its own matrix, keeps
        a sparse array sparse, and there is nothing here to improve on."""
        space = EuclideanSpace(20)
        _, solves = self.family(space, CholeskySolver(), stored=True)
        assert solves._matrices() is None

    def test_an_iterative_solver_is_left_alone(self):
        """Nothing to factorize, so nothing to extract: an iterative solver
        must keep the member it can precondition against."""
        space = EuclideanSpace(20)
        _, solves = self.family(space, CGSolver())
        assert solves._matrices() is None


class TestAdaptiveKnobs:
    """The randomized routines underneath always stopped on a tolerance; the
    callers passed fixed counts only. The knobs are threaded through, with
    the fixed defaults unchanged."""

    def test_the_jacobi_preconditioner_passes_the_tolerance_on(
        self, spd_problem, monkeypatch
    ):
        from pygeoinf.numerics import preconditioners

        A, b, _ = spd_problem
        seen = {}
        real = preconditioners.random_diagonal

        def spy(operator, **kwargs):
            seen.update(kwargs)
            return real(operator, **kwargs)

        monkeypatch.setattr(preconditioners, "random_diagonal", spy)
        JacobiPreconditioner(rtol=1e-3, max_samples=400, block_size=10)(A)
        assert seen["rtol"] == 1e-3 and seen["max_samples"] == 400
        assert seen["samples"] == 10  # the first batch defaults to the block
        seen.clear()
        JacobiPreconditioner(samples=30, rtol=1e-2)(A)
        assert seen["samples"] == 30 and seen["rtol"] == 1e-2

    def test_a_tolerance_driven_jacobi_estimate_is_accurate(self, rng):
        """On a dense operator whose diagonal is known: the tolerance buys
        accuracy, and the preconditioner's action is the inverse diagonal."""
        from tests.conftest import make_dense_metric_space

        X = make_dense_metric_space(12)
        raw = rng.normal(size=(12, 12))
        galerkin = raw @ raw.T + 12.0 * np.eye(12)
        A = LinearOperator.from_matrix(
            X, X, galerkin, form="galerkin", traits=Traits.POSITIVE_DEFINITE
        )
        exact = np.diag(A.matrix(form="galerkin"))
        inverse = JacobiPreconditioner(rtol=2e-3, max_samples=20_000, rng=rng)(A)
        # Applying the preconditioner to the representer of e_i gives e_i / d_i.
        estimated = np.array(
            [
                1.0
                / X.to_components(
                    inverse(X.from_components(X.solve_gram(np.eye(12)[i])))
                )[i]
                for i in range(12)
            ]
        )
        assert np.allclose(estimated, exact, rtol=0.15)

    def test_the_spectral_preconditioner_adapts_its_rank(self, rng, monkeypatch):
        """``rank=None`` grows the range until the tolerance is met: on an
        operator with three dominant modes and a flat tail, it resolves the
        three and stops, and conjugate gradients converges in a few steps."""
        from pygeoinf.numerics import preconditioners

        X = EuclideanSpace(30)
        values = np.concatenate([[1000.0, 500.0, 200.0], np.full(27, 1.0)])
        Q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
        matrix = Q @ np.diag(values) @ Q.T
        A = LinearOperator.from_matrix(
            X, X, matrix, form="components", traits=Traits.POSITIVE_DEFINITE
        )
        seen = {}
        real = preconditioners.random_eig

        def spy(operator, **kwargs):
            seen.update(kwargs)
            return real(operator, **kwargs)

        monkeypatch.setattr(preconditioners, "random_eig", spy)
        adaptive = SpectralPreconditioner(rank=None, rtol=1e-2, block_size=2, rng=rng)
        assert adaptive(A) is not None
        assert seen["rank"] is None and seen["rtol"] == 1e-2
        b = X.random(rng=rng)
        plain = CGSolver(rtol=1e-10)(A).solve(b)
        fast = CGSolver(rtol=1e-10, preconditioner=adaptive)(A).solve(b)
        assert fast.converged and fast.iterations < plain.iterations
        assert X.norm(X.subtract(fast.solution, plain.solution)) < 1e-6 * X.norm(
            plain.solution
        )
        with pytest.raises(ValueError, match="positive"):
            SpectralPreconditioner(rank=0)


class TestSpectralFamilySolver:
    """One factorization serves every member of ``base + t * shift``."""

    @staticmethod
    def family(space, rng, *, counter=None, singular=False):
        from pygeoinf.numerics import DampedSolves, SpectralFamilySolver

        n = space.dim
        root = rng.standard_normal((n, n - 2 if singular else n))
        base_matrix = root @ root.T  # Galerkin form: symmetric
        shift_root = rng.standard_normal((n, n))
        shift_matrix = shift_root @ shift_root.T + n * np.identity(n)

        if counter is None:
            base = LinearOperator.from_matrix(
                space,
                space,
                base_matrix,
                form="galerkin",
                traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
            )
        else:

            def apply(x):
                counter.append(1)
                return space.from_components(
                    space.solve_gram(base_matrix @ space.to_components(x))
                )

            base = LinearOperator.self_adjoint(
                space, apply, traits=Traits.POSITIVE_SEMIDEFINITE
            )
        shift = LinearOperator.from_matrix(
            space,
            space,
            shift_matrix,
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        solves = DampedSolves(
            base,
            shift,
            SpectralFamilySolver(),
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        return base_matrix, shift_matrix, base, shift, solves

    def test_every_member_is_solved_exactly_on_a_dense_metric(self, rng):
        space = make_dense_metric_space(9)
        base_matrix, shift_matrix, _, _, solves = self.family(space, rng)
        gram = space.gram_matrix()
        for damping in (0.0, 0.3, 2.0, 50.0):
            y = space.random(rng=rng)
            result = solves.solve(damping, y)
            # (B + t S) c_x == G c_y in the Galerkin form.
            expected = np.linalg.solve(
                base_matrix + damping * shift_matrix, gram @ space.to_components(y)
            )
            assert space.to_components(result.solution) == pytest.approx(
                expected, rel=1e-10, abs=1e-12
            )
            assert result.iterations == 0 and result.converged

    def test_the_base_is_applied_once_for_the_whole_sweep(self, rng):
        space = EuclideanSpace(12)
        counter: list[int] = []
        base_matrix, shift_matrix, _, _, solves = self.family(
            space, rng, counter=counter
        )
        y = space.random(rng=rng)
        for damping in (0.1, 1.0, 10.0, 100.0, 1000.0):
            solution = solves.solve(damping, y).solution
            expected = np.linalg.solve(base_matrix + damping * shift_matrix, y)
            assert solution == pytest.approx(expected, rel=1e-9)
        assert len(counter) == space.dim

    def test_the_inverse_knows_its_matrix(self, rng):
        space = make_dense_metric_space(6)
        base_matrix, shift_matrix, base, shift, solves = self.family(space, rng)
        damping = 0.7
        from pygeoinf.numerics import SpectralFamilySolver

        bound = SpectralFamilySolver().for_family(base, shift)
        inverse = bound.at(damping, solves.operator(damping))
        member = base + damping * shift
        components = member.matrix(form="components")
        assert inverse.matrix(form="components") == pytest.approx(
            np.linalg.inv(components), rel=1e-9
        )
        check_operator(inverse, rng=rng, rtol=1e-8)

    def test_zero_damping_on_a_singular_base_is_the_pseudo_inverse(self, rng):
        """The minimum-norm solution in the *shift's* inner product: it
        solves the system on the range, and it is S-orthogonal to the
        kernel, which is what whitening by the shift makes the dropped
        directions mean."""
        space = EuclideanSpace(8)
        base_matrix, shift_matrix, _, _, solves = self.family(space, rng, singular=True)
        y = base_matrix @ rng.standard_normal(8)  # in the range
        solution = solves.solve(0.0, y).solution
        assert base_matrix @ solution == pytest.approx(y, rel=1e-8)
        _, vectors = np.linalg.eigh(base_matrix)
        kernel = vectors[:, :2]  # the two zero modes
        assert kernel.T @ (shift_matrix @ solution) == pytest.approx(
            np.zeros(2), abs=1e-8
        )

    def test_standalone_it_is_an_eigen_solver(self, rng):
        from pygeoinf.numerics import EigenSolver, SpectralFamilySolver

        space = make_dense_metric_space(7)
        root = rng.standard_normal((7, 7))
        operator = LinearOperator.from_matrix(
            space,
            space,
            root @ root.T + np.identity(7),
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        y = space.random(rng=rng)
        assert space.to_components(
            SpectralFamilySolver()(operator)(y)
        ) == pytest.approx(space.to_components(EigenSolver()(operator)(y)), rel=1e-10)

    def test_an_unclaimed_shift_or_a_foreign_member_is_refused(self, rng):
        from pygeoinf.numerics import SpectralFamilySolver

        space = EuclideanSpace(5)
        _, _, base, shift, solves = self.family(space, rng)
        unclaimed = LinearOperator.from_matrix(
            space, space, 2.0 * np.identity(5), form="galerkin"
        )
        with pytest.raises(ValueError, match="positive definite"):
            SpectralFamilySolver().for_family(base, unclaimed)
        with pytest.raises(ValueError, match="self-adjoint"):
            SpectralFamilySolver().for_family(unclaimed, shift)
        bound = SpectralFamilySolver().for_family(base, shift)
        other = make_dense_metric_space(5)
        with pytest.raises(ValueError, match="prepared on"):
            bound.at(1.0, LinearOperator.identity(other))


class TestEveryIterativeSolverReportsConvergence:
    """``strict`` means the same thing on every Krylov method: a solve that
    cannot meet its tolerance within the cap raises, and ``strict=False``
    turns the exception into a warning and an unconverged result. One
    iteration at a tolerance below the arithmetic's floor cannot converge."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda **k: MinResSolver(**k),
            lambda **k: GMRESSolver(**k),
            lambda **k: BiCGStabSolver(**k),
            lambda **k: FlexibleCGSolver(**k),
        ],
        ids=["minres", "gmres", "bicgstab", "fcg"],
    )
    def test_it_raises_then_warns(self, spd_problem, make):
        A, b, _ = spd_problem
        with pytest.raises(ConvergenceError, match="did not converge"):
            make(rtol=1e-16, max_iterations=1)(A).solve(b)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            result = make(rtol=1e-16, max_iterations=1, strict=False)(A).solve(b)
        assert not result.converged


class TestEverySolverRefusesWhatItHasNotBeenPromised:
    """A solver that needs a trait refuses an operator that does not claim
    it, by name, rather than running on the assumption and failing later."""

    @pytest.mark.parametrize(
        "solver, trait",
        [
            (CholeskySolver(), "POSITIVE_DEFINITE"),
            (EigenSolver(), "SELF_ADJOINT"),
            (MinResSolver(), "SELF_ADJOINT"),
            (FlexibleCGSolver(), "POSITIVE_DEFINITE"),
        ],
        ids=["cholesky", "eigen", "minres", "fcg"],
    )
    def test_the_refusal_names_the_trait(self, solver, trait, rng):
        X = EuclideanSpace(N)
        unclaimed = LinearOperator.from_matrix(X, X, spd(rng), form="components")
        with pytest.raises(ValueError, match=trait):
            solver(unclaimed)


class TestGMRES:
    def test_it_solves_a_nonsymmetric_system_exactly(self, rng):
        X = EuclideanSpace(12)
        operator, matrix = nonsymmetric(X, rng)
        b = X.random(rng=rng)
        result = GMRESSolver(rtol=1e-12, restart=X.dim)(operator).solve(b)
        assert result.converged
        assert result.iterations <= X.dim
        assert np.allclose(result.solution, np.linalg.solve(matrix, b))

    def test_it_works_on_a_weighted_space(self, rng):
        """Coordinate-free: the Krylov basis is orthonormal in *this* metric."""
        X = make_weighted_space()
        operator, matrix = nonsymmetric(X, rng)
        b = X.random(rng=rng)
        result = GMRESSolver(rtol=1e-12, restart=X.dim)(operator).solve(b)
        assert np.allclose(
            X.to_components(result.solution),
            np.linalg.solve(matrix, X.to_components(b)),
        )

    def test_restarting_still_converges(self, rng):
        X = EuclideanSpace(12)
        operator, matrix = nonsymmetric(X, rng)
        b = X.random(rng=rng)
        result = GMRESSolver(rtol=1e-12, restart=3, max_iterations=400)(operator).solve(
            b
        )
        assert result.converged
        assert result.iterations > X.dim  # restarting costs iterations
        assert np.allclose(result.solution, np.linalg.solve(matrix, b))

    def test_it_asks_nothing_of_its_operator(self):
        assert GMRESSolver.requires == Traits.NONE

    def test_a_nonsense_restart_is_refused(self):
        with pytest.raises(ValueError, match="restart length"):
            GMRESSolver(restart=0)


class TestFlexibleCG:
    def test_it_agrees_with_cg_on_a_fixed_preconditioner(self, rng):
        """Polak-Ribiere and Fletcher-Reeves coincide exactly there.

        Which is the point: the extra term measures the failure of an
        assumption that a fixed preconditioner does not break.
        """
        X = make_weighted_space()
        operator = positive_definite(X, rng)
        b = X.random(rng=rng)
        strict = CGSolver(rtol=1e-12)(operator).solve(b)
        flexible = FlexibleCGSolver(rtol=1e-12)(operator).solve(b)
        assert np.allclose(
            X.to_components(strict.solution), X.to_components(flexible.solution)
        )
        assert abs(strict.iterations - flexible.iterations) <= 1

    def test_it_converges_with_a_changing_preconditioner(self, rng):
        X = make_weighted_space()
        operator = positive_definite(X, rng)
        inner = CGSolver(rtol=0.3, max_iterations=1, strict=False)(operator)
        preconditioner = LinearOperator.from_callables(X, X, inner, adjoint=inner)
        b = X.random(rng=rng)
        with pytest.warns(RuntimeWarning, match="did not converge in 1 iteration"):
            result = FlexibleCGSolver(
                rtol=1e-10, preconditioner=preconditioner, strict=False
            )(operator).solve(b)
        assert X.norm(X.subtract(operator(result.solution), b)) < 1e-8 * X.norm(b)


class TestSolverDiagnostics:
    def test_the_callback_sees_every_step(self, rng):
        X = make_weighted_space()
        operator = positive_definite(X, rng)
        seen = []
        result = CGSolver(
            rtol=1e-12, callback=lambda step: seen.append(step.iteration)
        )(operator).solve(X.random(rng=rng))
        assert seen == list(range(result.iterations + 1))

    def test_the_history_records_the_residuals(self, rng):
        X = make_weighted_space()
        operator = positive_definite(X, rng)
        result = CGSolver(rtol=1e-12)(operator).solve(X.random(rng=rng))
        assert len(result.history) == result.iterations + 1
        assert result.history[-1] == pytest.approx(result.residual_norm)

    def test_a_stalled_solve_says_where_it_stalled(self, rng):
        """Which the final residual alone cannot."""
        X = make_weighted_space()
        operator = positive_definite(X, rng)
        with pytest.warns(RuntimeWarning, match="did not converge in 2 iter"):
            result = CGSolver(rtol=1e-16, max_iterations=2, strict=False)(
                operator
            ).solve(X.random(rng=rng))
        assert not result.converged
        assert len(result.history) >= 2


class TestARootFindSaysWhyItStopped:
    """A saturated sweep and a failed inner solve both stop the widening and
    mean different things. ConvergenceError was read as saturation, so a sweep
    whose solver merely ran out of iterations reported 'no root in this range'."""

    def test_a_convergence_failure_is_recorded_not_disguised(self):
        from pygeoinf.numerics.root_find import monotone_root
        from pygeoinf.numerics.solvers import ConvergenceError

        def evaluate(multiplier, guess):
            from pygeoinf.numerics.root_find import Evaluation

            if multiplier > 4.0:
                raise ConvergenceError("ran out of iterations")
            return Evaluation(
                value=10.0 / multiplier, solution=multiplier, iterations=1
            )

        result = monotone_root(evaluate, 0.5, initial=1.0)
        assert result.breakdown is not None
        assert isinstance(result.breakdown, ConvergenceError)

    def test_a_genuine_saturation_is_not(self):
        """A singular operator is an answer about the range, and reports no
        breakdown."""
        from pygeoinf.numerics.root_find import Evaluation, monotone_root

        def evaluate(multiplier, guess):
            if multiplier > 4.0:
                raise np.linalg.LinAlgError("singular")
            return Evaluation(
                value=10.0 / multiplier, solution=multiplier, iterations=1
            )

        result = monotone_root(evaluate, 0.5, initial=1.0)
        assert result.breakdown is None
        assert result.exhausted is not None


class TestASingularOperatorWhoseKrylovSpaceClosesIsNotConverged:
    """On a mask, a projector or a diagonal with a zero the Krylov space
    closes in exact arithmetic. With a right-hand side outside the range the
    recurrences report a residual near ``1e-16`` while the true residual is
    of order one, so convergence is declared on the true residual."""

    @staticmethod
    def _mask():
        space = make_weighted_space()
        values = np.array([1.0, 1.0, 0.0, 0.0])
        operator = LinearOperator.from_callables(
            space,
            space,
            lambda x: values * x,
            adjoint=lambda x: values * x,
            traits=Traits.SELF_ADJOINT,
        )
        return space, operator, values

    @staticmethod
    def _indefinite():
        space = make_weighted_space()
        values = np.array([1.0, -2.0, 0.0, 3.0])
        operator = LinearOperator.from_callables(
            space,
            space,
            lambda x: values * x,
            adjoint=lambda x: values * x,
            traits=Traits.SELF_ADJOINT,
        )
        return space, operator, values

    @pytest.mark.parametrize("solver", [GMRESSolver, MinResSolver])
    @pytest.mark.parametrize("build", ["_mask", "_indefinite"])
    def test_an_inconsistent_system_raises(self, solver, build):
        space, operator, _ = getattr(self, build)()
        b = np.array([1.0, 2.0, 3.0, 1.0])
        with pytest.raises(ConvergenceError):
            solver(rtol=1e-10)(operator).solve(b)

    @pytest.mark.parametrize("solver", [GMRESSolver, MinResSolver])
    @pytest.mark.parametrize("build", ["_mask", "_indefinite"])
    def test_the_residual_it_reports_is_the_true_one(self, solver, build):
        space, operator, values = getattr(self, build)()
        b = np.array([1.0, 2.0, 3.0, 1.0])
        with pytest.warns(RuntimeWarning, match="did not converge"):
            result = solver(rtol=1e-10, strict=False)(operator).solve(b)
        assert not result.converged
        true = space.norm(space.subtract(b, operator(result.solution)))
        assert result.residual_norm == pytest.approx(true, rel=1e-10)
        # No better than the least-squares minimum, the part of b off the range.
        floor = space.norm(np.where(values == 0.0, b, 0.0))
        assert true >= floor * (1.0 - 1e-10)

    @pytest.mark.parametrize("solver", [GMRESSolver, MinResSolver])
    @pytest.mark.parametrize("build", ["_mask", "_indefinite"])
    def test_a_consistent_system_on_the_same_operator_still_converges(
        self, solver, build
    ):
        space, operator, values = getattr(self, build)()
        b = np.where(values == 0.0, 0.0, np.array([1.0, 2.0, 3.0, 1.0]))
        result = solver(rtol=1e-10)(operator).solve(b)
        assert result.converged
        true = space.norm(space.subtract(b, operator(result.solution)))
        assert true <= 1e-10 * space.norm(b)


class TestGMRESStopsOnTheTrueResidual:
    """Preconditioned from the left, GMRES would measure ``||P r||``, and a
    badly scaled preconditioner would stop it after one step at a true
    relative residual of 1.9. From the right, the residual it minimizes is
    ``b - A x`` itself, which is what ``rtol`` describes."""

    def test_a_badly_scaled_preconditioner_does_not_fake_convergence(self, rng):
        n = 50
        space = make_dense_metric_space(n)
        matrix = rng.standard_normal((n, n)) + 8.0 * np.identity(n)
        operator = LinearOperator.from_matrix(space, space, matrix, form="components")
        scaling = np.diag([1e-4] * (n // 2) + [1e4] * (n - n // 2))
        preconditioner = LinearOperator.from_matrix(
            space, space, scaling @ np.linalg.inv(matrix), form="components"
        )
        b = space.random(rng=rng)
        result = GMRESSolver(rtol=1e-8, preconditioner=preconditioner)(operator).solve(
            b
        )
        true = space.norm(space.subtract(b, operator(result.solution)))
        assert result.converged
        assert true <= 1e-8 * space.norm(b)
        assert result.residual_norm == pytest.approx(true, rel=1e-6, abs=1e-14)


class TestADampingFloorAboveOne:
    """A damping has the units of the operator, so a floor of ten is
    ordinary, and the search starts above it: a start at one would lie below
    the floor and the root find would refuse it."""

    @pytest.fixture
    def problem(self, rng):
        from pygeoinf.inference import LinearForwardProblem
        from pygeoinf.probability.gaussian import GaussianMeasure

        model = make_dense_metric_space(20)
        data = EuclideanSpace(10)
        forward = LinearOperator.from_matrix(
            model, data, 100.0 * rng.standard_normal((10, 20)), form="components"
        )
        error = GaussianMeasure.from_standard_deviations(
            data, np.linspace(0.5, 1.5, 10)
        )
        return LinearForwardProblem(forward, error=error)

    def test_the_search_starts_above_the_floor(self, problem, rng):
        from pygeoinf.numerics.tikhonov import TikhonovFamily, misfit_search

        family = TikhonovFamily(problem.forward_operator, error=problem.error_measure)
        data = problem.synthetic_data(problem.model_space.random(rng=rng), rng=rng)
        target = problem.critical_chi_squared(level=0.95)

        def search(**kwargs):
            return misfit_search(
                family,
                family.right_hand_side(data),
                lambda model: problem.chi_squared(model, data),
                target,
                rtol=1e-10,
                **kwargs,
            )

        free = search()
        assert free.converged and free.argument > 100.0
        floored = search(minimum_damping=10.0)
        assert floored.converged
        assert floored.argument == pytest.approx(free.argument, rel=1e-6)

    def test_the_minimum_norm_estimator_takes_the_floor(self, problem, rng):
        from pygeoinf.inference import MinimumNorm

        data = problem.synthetic_data(problem.model_space.random(rng=rng), rng=rng)
        free = MinimumNorm(problem)(data)
        floored = MinimumNorm(problem, minimum_damping=10.0)(data)
        space = problem.model_space
        assert space.norm(space.subtract(floored, free)) <= 1e-5 * space.norm(free)


class TestAFamilySweepKeepsOnlyRecentMembers:
    """A member assembled as a dense matrix, or a Woodbury form holding its
    inner factorization, kept for every multiplier a sweep visits would grow
    memory by a matrix per probe, while only the last member is used
    again."""

    def test_the_damped_solves_keep_two_members(self, rng):
        space = make_dense_metric_space(20)
        matrix, solves = TestDampedSolvesExtractsItsMatricesOnce.family(
            space, CholeskySolver()
        )
        vector = space.random(rng=rng)
        gram = space.gram_matrix()
        for multiplier in np.logspace(-2, 3, 12):
            solution = solves.solve(float(multiplier), vector).solution
            expected = np.linalg.solve(
                matrix + multiplier * gram, gram @ space.to_components(vector)
            )
            assert solution == pytest.approx(expected, rel=1e-9)
            assert len(solves._cache) <= 2

    def test_the_woodbury_family_keeps_two_forms(self, rng):
        from pygeoinf.numerics.preconditioners import WoodburyPreconditioner

        model = make_dense_metric_space(8)
        data = make_weighted_space()
        forward = LinearOperator.from_matrix(
            model, data, rng.standard_normal((data.dim, model.dim)), form="components"
        )
        prior = LinearOperator.from_matrix(
            model,
            model,
            model.gram_matrix()
            @ np.diag(np.linspace(0.5, 2.0, model.dim))
            @ model.gram_matrix(),
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        noise = LinearOperator.from_matrix(
            data,
            data,
            np.diag(data.gram_diagonal() * np.array([0.1, 0.2, 0.3, 0.4])),
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        )
        preconditioner = WoodburyPreconditioner(
            forward, prior, noise, solver=CholeskySolver()
        )
        base = forward @ prior @ forward.adjoint
        family = preconditioner.for_family(base, noise)
        for multiplier in (0.5, 0.1, 2.0, 7.0, 0.3, 4.0, 9.0, 1.5):
            member = (base + multiplier * noise).with_traits(
                Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
            )
            inverse = family.at(multiplier, member)
            y = data.random(rng=rng)
            x = inverse(y)
            assert data.norm(data.subtract(member(x), y)) < 1e-9 * data.norm(y)
            assert len(family._forms) <= 2
        # Zero is answered at the smallest positive multiplier seen.
        family.at(0.0, base.with_traits(Traits.SELF_ADJOINT))
        assert (False, 0.1) in family._forms


class TestAPreconditionerOnTheWrongSpaces:
    """A ready-made preconditioner is checked against the operator before
    any solve: one on another space of the same dimension would otherwise be
    taken silently, and one of another dimension fail deep in the
    arithmetic."""

    @pytest.mark.parametrize("solver", [CGSolver, GMRESSolver, MinResSolver])
    def test_it_is_refused_by_name(self, solver, rng):
        space = make_weighted_space()
        operator = spd_operator(space, rng)
        other = EuclideanSpace(space.dim)
        bigger = EuclideanSpace(space.dim + 1)
        for wrong in (other, bigger):
            preconditioner = LinearOperator.identity(wrong)
            with pytest.raises(ValueError, match="maps"):
                solver(preconditioner=preconditioner)(operator)

    def test_the_right_spaces_are_accepted(self, rng):
        space = make_weighted_space()
        operator = spd_operator(space, rng)
        b = space.random(rng=rng)
        result = CGSolver(preconditioner=LinearOperator.identity(space))(
            operator
        ).solve(b)
        assert result.converged


class TestDampedSolvesTakesItsOptionsByName:
    """The options are keyword-only and the sweep's own state is not an
    argument at all."""

    def test_an_option_given_by_position_is_refused(self):
        from pygeoinf.numerics import DampedSolves

        space = EuclideanSpace(3)
        identity = LinearOperator.identity(space)
        with pytest.raises(TypeError):
            DampedSolves(identity, identity, CholeskySolver(), None)
        with pytest.raises(TypeError):
            DampedSolves(identity, identity, CholeskySolver(), _cache={})
        solves = DampedSolves(identity, identity, CholeskySolver(), refresh=5.0)
        assert solves.refresh == 5.0
