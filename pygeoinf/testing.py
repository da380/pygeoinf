"""
Numerical checks on the axioms the library assumes but cannot enforce.

These are free functions for test suites, kept out of the classes they check.

Every check raises ``AssertionError`` with a message naming the axiom that
failed, and on success returns a :class:`CheckReport` carrying the worst
relative defect it measured for each identity it tested. The report is what a
backend over an inexact adjoint wants: pass an ``rtol`` the implementation can
meet, read the defect back, and record it falling under refinement. The
default tolerances suit an exact implementation in double precision.

Every tolerance is relative to the size of what is compared, and every
``atol=`` defaults to zero, so the same check in other units passes or fails
alike. A comparison whose target is zero, ``x + (-x)`` against the zero
vector for one, takes the size of its inputs as its scale.

Probe vectors come from the space's ``random`` method unless a ``measure=`` on
the space is passed, in which case they are draws from it. ``random`` is the
neutral default on a space with no further structure, and an unrealistic one
on a function space, where it is rough in every mode at once and not the kind
of vector an operator will meet; a check can then pass or fail for the wrong
reason. A prior on the space is usually the better source of probes. The
adjoint identity also probes the codomain, which takes a
``codomain_measure=`` of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
from numpy.random import Generator

from .algebra.operators import (
    Functional,
    LinearOperator,
    MatrixLinearOperator,
    Operator,
)
from .algebra.spaces import CoordinateSpace, HilbertSpace, resolve_rng
from .geometry.convex import ConvexSet
from .probability.base import ProbabilityMeasure
from .traits import Traits

if TYPE_CHECKING:  # pragma: no cover
    from .assimilation.problem import AssimilationProblem
    from .assimilation.systems import DynamicalSystem

__all__ = [
    "CheckReport",
    "check_space",
    "check_coordinates",
    "check_white_noise",
    "check_representer",
    "check_operator",
    "check_traits",
    "check_derivative",
    "check_gradient",
    "check_second_derivative",
    "check_hessian",
    "check_measure",
    "check_projection",
    "check_convexity",
    "check_affine",
    "check_scheme",
    "check_propagator",
    "check_stationary_measure",
]


@dataclass(frozen=True)
class CheckReport:
    """What a check measured on the way to passing.

    ``defects`` maps each identity tested to the worst *relative* defect
    observed for it -- the residual over the scale it was judged against, the
    same quantity the check compared with its tolerance. A failure raises
    before any report is made, so a report in hand means the check passed;
    the defects say by how much. For a backend whose adjoint is consistent
    only to discretisation level, the adjoint defect under a loose ``rtol``
    is the number to record as the mesh refines, and the floor below which a
    solver tolerance is not meaningful.
    """

    check: str
    defects: dict[str, float] = field(default_factory=dict)

    @property
    def worst(self) -> float:
        """The largest recorded defect, zero when nothing was recorded."""
        return max(self.defects.values(), default=0.0)

    def __repr__(self) -> str:
        return f"CheckReport({self.check}, worst={self.worst:.3g})"


def _record(record: dict[str, float] | None, axiom: str, defect: float) -> None:
    """Keep the worst defect seen for an axiom, and fail outright on a defect
    that is not a finite number: a NaN would otherwise slip past both the
    maximum and the comparison that follows it."""
    defect = float(defect)
    if not np.isfinite(defect):
        _fail(axiom, f"the defect is {defect!r}, not a finite number")
    if record is not None:
        record[axiom] = max(record.get(axiom, 0.0), defect)


def _draw(
    space: HilbertSpace, rng: Generator | None, measure: ProbabilityMeasure | None
) -> object:
    """A probe vector: the space's ``random`` vector, or a draw from *measure*.

    See the module docstring for why a measure is often the better source.

    Raises:
        ValueError: if the measure lives on another space.
    """
    if measure is None:
        return space.random(rng=rng)
    if measure.domain != space:
        raise ValueError(
            f"The measure lives on {measure.domain!r}, and the probes are "
            f"drawn on {space!r}."
        )
    return measure.sample(rng=rng)


#: The relative rounding error allowed in a pairing, as a multiple of the
#: Cauchy-Schwarz bound on it: an inner product of two vectors carries an
#: absolute error of a few hundred times machine precision times the product
#: of their norms, however small the product itself comes out.
_ROUNDING = 1e3 * np.finfo(float).eps


def _fail(axiom: str, detail: str) -> None:
    raise AssertionError(f"Axiom failed: {axiom}. {detail}")


def _projection_rounding(
    space: HilbertSpace, draws: Sequence[object], probes: Sequence[object]
) -> tuple[np.ndarray, np.ndarray]:
    """What rounding does to the inner products of some draws with some
    probes, as two numbers for each probe.

    The first is the error of one inner product: :data:`_ROUNDING` times
    the probe's norm and the draws' root-mean-square norm. The second is
    the largest spread the inner product can have over the draws, by
    Cauchy-Schwarz: the probe's norm times the draws' root-mean-square
    distance from their mean. Both scale with the draws, and neither is
    zero along a direction the draws do not vary in unless they do not
    vary at all.
    """
    center = draws[0]
    for x in draws[1:]:
        center = space.add(center, x)
    center = space.scale(1.0 / len(draws), center)
    size = np.sqrt(np.mean([space.squared_norm(x) for x in draws]))
    width = np.sqrt(
        np.mean([space.squared_norm(space.subtract(x, center)) for x in draws])
    )
    norms = np.array([space.norm(u) for u in probes])
    return _ROUNDING * float(size) * norms, float(width) * norms


def _covariance_rounding(
    errors: np.ndarray, spreads: np.ndarray, i: int, j: int
) -> float:
    """The rounding to allow between a sample covariance entry and the
    declared one, from the two numbers of :func:`_projection_rounding`.

    The sample entry is a mean product of two centered inner products, each
    in error by its own rounding, and is off by no more than each error
    times the other's spread, and their product. The declared entry is an
    operator applied and paired, in error by :data:`_ROUNDING` times the
    operator's norm, which the draws' total variance bounds, and the two
    probes' norms.
    """
    return float(
        errors[i] * spreads[j]
        + errors[j] * spreads[i]
        + errors[i] * errors[j]
        + _ROUNDING * spreads[i] * spreads[j]
    )


def _assert_close(
    space: HilbertSpace,
    a: object,
    b: object,
    axiom: str,
    *,
    rtol: float = 1e-10,
    atol: float = 0.0,
    scale: float | None = None,
    record: dict[str, float] | None = None,
) -> None:
    """Assert two vectors agree, measured in the space's own norm.

    The residual is judged relative to ``scale``, by default the larger of
    the two norms, so a vector of any size is held to the same relative
    agreement; ``atol`` is an absolute allowance on top, zero unless asked
    for. A comparison whose target is the zero vector has no size of its
    own and passes the size of its inputs as ``scale``.
    """
    residual = space.norm(space.subtract(a, b))
    if scale is None:
        scale = max(space.norm(a), space.norm(b))
    _record(record, axiom, residual / scale if scale > 0.0 else residual)
    if residual > atol + rtol * scale:
        _fail(axiom, f"residual {residual:g} against scale {scale:g}")


def _assert_arrays_close(
    a: np.ndarray,
    b: np.ndarray,
    axiom: str,
    *,
    rtol: float,
    atol: float,
    scale: float | None = None,
    record: dict[str, float] | None = None,
) -> None:
    """Assert two component arrays agree, relative to ``scale``, by default
    the larger of their Euclidean norms, with ``atol`` an absolute allowance
    on top."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    residual = float(np.linalg.norm(a - b))
    if scale is None:
        scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
    _record(record, axiom, residual / scale if scale > 0.0 else residual)
    if residual > atol + rtol * scale:
        _fail(axiom, f"residual {residual:g} against scale {scale:g}")


def _assert_scalar(
    value: float,
    expected: float,
    axiom: str,
    *,
    rtol: float = 1e-10,
    atol: float = 0.0,
    scale: float | None = None,
    bound: float = 0.0,
    record: dict[str, float] | None = None,
) -> None:
    """Assert two scalars agree, relative to ``scale``.

    The default scale is the larger magnitude of the two, with ``atol`` an
    absolute allowance on top; a check whose expected value is zero passes the
    scale it means instead. A pairing of two vectors passes the
    Cauchy-Schwarz bound on it as ``bound``: the rounding error in
    computing it is a small multiple of machine precision times that
    bound, whatever the pairing's own size, so that much is allowed on
    top. The recorded defect is still the residual over the scale.
    """
    if scale is None:
        scale = max(abs(value), abs(expected))
    residual = abs(value - expected)
    _record(record, axiom, residual / scale if scale > 0.0 else residual)
    if residual > atol + rtol * scale + _ROUNDING * bound:
        _fail(axiom, f"{value!r} != {expected!r} against scale {scale:g}")


def check_space(
    space: HilbertSpace,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    rebuild: Callable[[], HilbertSpace] | None = None,
    rtol: float = 1e-10,
    atol: float = 0.0,
) -> CheckReport:
    """Check the vector space and inner product axioms.

    Args:
        space: the space to check.
        rng: generator used to draw test vectors.
        measure: a measure on the space to draw the probe vectors from, in
            place of the space's ``random`` method; see the module docstring.
        trials: how many random triples to test.
        rebuild: optional zero-argument callable returning an independently
            constructed space that should compare equal to ``space``. Supply it
            to catch identity-based equality, which silently produces spurious
            "domain mismatch" errors later.
        rtol: the agreement required of each identity, relative to the size
            of what is compared.
        atol: an absolute allowance added to every comparison. Zero by
            default, and nothing else in the check is absolute: the same
            space in other units passes or fails alike.

    Returns:
        The report, carrying the worst defect of each axiom.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}

    def close(a: object, b: object, axiom: str, scale: float | None = None) -> None:
        _assert_close(
            space, a, b, axiom, rtol=rtol, atol=atol, scale=scale, record=defects
        )

    def scalar(
        value: float,
        expected: float,
        axiom: str,
        scale: float | None = None,
        bound: float = 0.0,
    ) -> None:
        _assert_scalar(
            value,
            expected,
            axiom,
            rtol=rtol,
            atol=atol,
            scale=scale,
            bound=bound,
            record=defects,
        )

    if space.dim < 0:
        _fail("dimension is non-negative", f"dim == {space.dim}")

    # --- identity ---------------------------------------------------------
    if space != space:
        _fail("a space equals itself", repr(space))
    try:
        hash(space)
    except TypeError as error:
        _fail("a space is hashable", str(error))
    if rebuild is not None:
        other = rebuild()
        if space != other:
            _fail(
                "structurally identical spaces are equal",
                f"{space!r} != {other!r}; the key is probably built from an "
                f"object compared by identity",
            )
        if hash(space) != hash(other):
            _fail("equal spaces hash equally", f"{space!r} vs {other!r}")

    if space.dim == 0:
        return CheckReport("check_space", defects)

    for _ in range(trials):
        x, y, z = (
            _draw(space, rng, measure),
            _draw(space, rng, measure),
            _draw(space, rng, measure),
        )
        a, b = float(rng.normal()), float(rng.normal())

        # --- vector space axioms -----------------------------------------
        close(space.add(x, y), space.add(y, x), "addition commutes")
        close(
            space.add(space.add(x, y), z),
            space.add(x, space.add(y, z)),
            "addition associates",
        )
        close(space.add(x, space.zero()), x, "zero is the additive identity")
        # Both sides are zero: the scale is the vector negated.
        close(
            space.add(x, space.negative(x)),
            space.zero(),
            "negation inverts addition",
            scale=space.norm(x),
        )
        close(space.scale(1.0, x), x, "scaling by one is the identity")
        close(
            space.scale(a, space.scale(b, x)),
            space.scale(a * b, x),
            "scalar multiplication associates",
        )
        close(
            space.scale(a, space.add(x, y)),
            space.add(space.scale(a, x), space.scale(a, y)),
            "scaling distributes over addition",
        )
        close(
            space.scale(a + b, x),
            space.add(space.scale(a, x), space.scale(b, x)),
            "scaling distributes over scalar addition",
        )

        # --- inner product axioms ----------------------------------------
        nx, ny, nz = space.norm(x), space.norm(y), space.norm(z)
        scalar(
            space.inner_product(x, y),
            space.inner_product(y, x),
            "the inner product is symmetric",
            bound=nx * ny,
        )
        scalar(
            space.inner_product(space.add(x, y), z),
            space.inner_product(x, z) + space.inner_product(y, z),
            "the inner product is additive",
            bound=(nx + ny) * nz,
        )
        scalar(
            space.inner_product(space.scale(a, x), y),
            a * space.inner_product(x, y),
            "the inner product is homogeneous",
            bound=abs(a) * nx * ny,
        )
        if space.squared_norm(x) <= 0.0:
            _fail(
                "the inner product is positive definite",
                f"||x||^2 == {space.squared_norm(x)}",
            )
        scalar(
            space.norm(x) ** 2,
            space.squared_norm(x),
            "the norm is the root of the squared norm",
        )

        # --- in-place operations agree with their out-of-place forms ------
        expected = space.add(x, space.scale(a, y))
        target = space.copy(x)
        result = space.axpy(a, y, target)
        close(result, expected, "axpy agrees with add and scale")

        expected = space.scale(a, x)
        target = space.copy(x)
        result = space.scale_inplace(a, target)
        close(result, expected, "scale_inplace agrees with scale")

        # --- copy is independent ------------------------------------------
        original = space.copy(x)
        duplicate = space.copy(x)
        space.scale_inplace(2.0, duplicate)
        close(x, original, "copy does not alias its source")

    # --- derived helpers ---------------------------------------------------
    vectors = [_draw(space, rng, measure) for _ in range(min(3, space.dim))]
    orthonormal = space.gram_schmidt(vectors)
    for i, u in enumerate(orthonormal):
        for j, v in enumerate(orthonormal):
            scalar(
                space.inner_product(u, v),
                1.0 if i == j else 0.0,
                "gram_schmidt returns an orthonormal set",
                1.0,
            )

    samples = [_draw(space, rng, measure) for _ in range(4)]
    total = space.zero()
    for s in samples:
        total = space.axpy(0.25, s, total)
    close(
        space.sample_expectation(samples),
        total,
        "sample_expectation is the average of its arguments",
    )
    return CheckReport("check_space", defects)


def check_coordinates(
    space: CoordinateSpace,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    rtol: float = 1e-10,
    atol: float = 0.0,
) -> CheckReport:
    """Check the coordinate map, the Gram matrix, and the pairing axiom.

    Args:
        space: the space to check.
        rng: the generator for the probe vectors.
        measure: a measure on the space to draw the probe vectors from, in
            place of the space's ``random`` method; see the module docstring.
        trials: how many random vectors to check each axiom on. More than one
            because a single draw can satisfy an identity by accident.
        rtol: the agreement required of each identity. The ``solve_gram``
            round trip is allowed ``1e-8`` even under a tighter ``rtol``,
            because a Gram solve may be iterative.
        atol: an absolute allowance added to every comparison. Zero by
            default, and nothing else in the check is absolute: the same
            space in other units passes or fails alike.

    Returns:
        The report, carrying the worst defect of each axiom.

    Raises:
        AssertionError: naming the axiom that failed and the numbers that
            failed it.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}

    if not isinstance(space, CoordinateSpace):
        _fail(
            "the space provides coordinates",
            f"{type(space).__name__} is not a CoordinateSpace",
        )
    if space.dim == 0:
        return CheckReport("check_coordinates", defects)

    gram = space.gram_matrix()
    _assert_arrays_close(
        gram,
        gram.T,
        "the Gram matrix is symmetric",
        rtol=rtol,
        atol=atol,
        record=defects,
    )
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues.min() <= 0.0:
        _fail(
            "the Gram matrix is positive definite",
            f"least eigenvalue {eigenvalues.min():g}",
        )
    if space.is_orthonormal:
        _assert_arrays_close(
            gram,
            np.identity(space.dim),
            "an orthonormal basis has an identity Gram matrix",
            rtol=rtol,
            atol=atol,
            record=defects,
        )

    for _ in range(trials):
        x, y = _draw(space, rng, measure), _draw(space, rng, measure)
        cx = space.to_components(x)
        cy = space.to_components(y)
        a = float(rng.normal())

        if cx.shape != (space.dim,):
            _fail("components have shape (dim,)", f"got {cx.shape} for dim {space.dim}")

        _assert_close(
            space,
            space.from_components(cx),
            x,
            "the coordinate map round-trips",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
        _assert_arrays_close(
            space.to_components(space.from_components(cx)),
            cx,
            "components round-trip",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
        _assert_arrays_close(
            space.to_components(space.add(x, y)),
            cx + cy,
            "the coordinate map is additive",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
        _assert_arrays_close(
            space.to_components(space.scale(a, x)),
            a * cx,
            "the coordinate map is homogeneous",
            rtol=rtol,
            atol=atol,
            record=defects,
        )

        _assert_scalar(
            space.inner_product(x, y),
            float(cx @ gram @ cy),
            "the inner product agrees with the Gram matrix",
            rtol=rtol,
            record=defects,
        )
        _assert_arrays_close(
            space.apply_gram(cx),
            gram @ cx,
            "apply_gram agrees with the Gram matrix",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
        _assert_arrays_close(
            space.solve_gram(space.apply_gram(cx)),
            cx,
            "solve_gram inverts apply_gram",
            rtol=max(rtol, 1e-8),
            atol=atol,
            record=defects,
        )

        nested = check_representer(space, cx, rng=rng, measure=measure, rtol=rtol)
        for axiom, defect in nested.defects.items():
            _record(defects, axiom, defect)

    for i in range(min(space.dim, 4)):
        e = space.basis_vector(i)
        expected = np.zeros(space.dim)
        expected[i] = 1.0
        _assert_arrays_close(
            space.to_components(e),
            expected,
            "basis_vector has the expected components",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
    return CheckReport("check_coordinates", defects)


def check_representer(
    space: CoordinateSpace,
    derivative_components: np.ndarray,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 3,
    rtol: float = 1e-10,
) -> CheckReport:
    """Check the pairing axiom that separates a derivative from a gradient.

    For a functional given by ``g`` in the derivative convention — the array a
    numerical adjoint method returns, acting as ``x -> g . c_x`` — its Riesz
    representer ``v`` must satisfy ``(v, x) == g . c_x`` for every ``x``.

    Handing ``g`` straight to an optimizer as if it were the gradient fails this
    identity by a factor of the Gram matrix, which is exactly the classic
    adjoint-method error. On an orthonormal basis the two coincide and there is
    nothing to catch.

    Args:
        space: the space to check.
        rng: the generator for the probe vectors.
        measure: a measure on the space to draw the probe vectors from, in
            place of the space's ``random`` method; see the module docstring.
        trials: how many random functionals to check.
        rtol: the agreement required.

    Returns:
        The report, carrying the worst pairing defect.

    Raises:
        AssertionError: if a representer does not reproduce its functional.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    g = np.asarray(derivative_components, dtype=float)
    v = space.representer(g)

    for _ in range(trials):
        x = _draw(space, rng, measure)
        _assert_scalar(
            space.inner_product(v, x),
            float(g @ space.to_components(x)),
            "the representer pairs with vectors as the derivative does",
            rtol=rtol,
            record=defects,
        )
    return CheckReport("check_representer", defects)


def check_white_noise(
    space: HilbertSpace,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    samples: int = 20000,
    rtol: float = 0.06,
) -> CheckReport:
    """Check that ``white_noise`` really has identity covariance on the space.

    Tests ``E[(x, u) (x, v)] == (u, v)`` over pairs of basis-like directions.
    This is a statistical check, so it needs a seeded generator and a tolerance
    that scales like ``1 / sqrt(samples)``.

    An entry is judged against ``sqrt((u, u) (v, v))``, as :func:`check_measure`
    judges a covariance, and not against one. The products ``(x, u)`` and
    ``(x, v)`` are jointly normal with those variances, so the sampling error
    of their mean product is at most ``sqrt(2 (u, u) (v, v) / samples)``. It
    grows with the metric, and judging each entry against that scale is what
    lets one ``rtol`` serve a metric of any size. The allowance on an entry
    is *rtol* times that scale and nothing more: no part of it is absolute,
    so the same space in other units of length passes or fails alike. Only
    the zero vector has a scale of zero, and its pairing with any draw is
    held to exactly zero.

    A space that draws standard normal *components* fails this check whenever
    its basis is not orthonormal: their covariance is ``G``, not the identity.

    Args:
        space: the space to check.
        rng: the generator. Seed it: this is a statistical check and an
            unseeded failure cannot be reproduced.
        measure: on a space without coordinates, draw the test directions
            ``u`` from this measure rather than from ``space.random``. On a
            coordinate space the directions are basis vectors and this is
            unused. The noise itself always comes from ``white_noise``.
        samples: how many draws to average over.
        rtol: the agreement required, as a fraction of
            ``sqrt((u, u) (v, v))``. It must scale like ``1 / sqrt(samples)``
            -- tightening one without the other only makes the check flaky --
            and the default is some six standard errors at the default
            *samples*.

    Returns:
        The report, carrying the worst covariance-entry deviation as a
        fraction of its scale -- the same quantity ``rtol`` bounds.

    Raises:
        AssertionError: if the sample covariance is not the identity on the
            space to within *rtol*.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    if space.dim == 0:
        return CheckReport("check_white_noise", defects)

    if isinstance(space, CoordinateSpace):
        directions = [space.basis_vector(i) for i in range(min(space.dim, 3))]
    else:
        directions = [_draw(space, rng, measure) for _ in range(min(space.dim, 3))]

    projections = np.empty((samples, len(directions)))
    for n in range(samples):
        x = space.white_noise(rng=rng)
        for k, u in enumerate(directions):
            projections[n, k] = space.inner_product(x, u)

    empirical = projections.T @ projections / samples
    sizes = [space.inner_product(u, u) for u in directions]
    for i, u in enumerate(directions):
        for j, v in enumerate(directions):
            expected = space.inner_product(u, v)
            scale = float(np.sqrt(max(sizes[i], 0.0) * max(sizes[j], 0.0)))
            residual = abs(empirical[i, j] - expected)
            allowance = rtol * scale
            if residual > allowance:
                _fail(
                    "white noise has identity covariance",
                    f"E[(x,u_{i})(x,u_{j})] == {empirical[i, j]:g} but "
                    f"(u_{i}, u_{j}) == {expected:g}, beyond {allowance:g}; a "
                    f"factor of the Gram matrix here means components were "
                    f"drawn as N(0, I) instead of N(0, G^-1)",
                )
            _record(
                defects,
                "white noise has identity covariance",
                residual / scale if scale > 0.0 else residual,
            )
    return CheckReport("check_white_noise", defects)


# --------------------------------------------------------------------- #
#                               Operators                               #
# --------------------------------------------------------------------- #


def check_operator(
    operator: LinearOperator,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    codomain_measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    rtol: float = 1e-9,
    atol: float = 0.0,
) -> CheckReport:
    """Check linearity, the defining property of the adjoint, and that every
    shortcut the operator offers agrees with its action.

    The adjoint identity ``(A x, y)_Y == (x, A* y)_X`` is the one that catches
    a mass matrix applied in the wrong place, which is the most common way for
    a hand-written adjoint to be subtly wrong on a non-orthonormal space.

    The identity takes a probe ``x`` in the domain and a probe ``y`` in the
    codomain, so each space has its own source of probes. On an operator
    into a different function space, pass a measure on each.

    The shortcuts are the action on component arrays, when the operator has
    one (:meth:`~pygeoinf.algebra.operators.LinearOperator.components_action`
    and its adjoint's), and a block application that overrides the
    one-at-a-time default. A product or a sum uses them in place of the
    action whenever its neighbors have them too, so one that disagrees
    would pass every other identity here and give a different answer inside
    any product.

    One ``rtol`` covers both identities, deliberately: an operator that is a
    solve is linear, and adjoint, only to its inner tolerance, so the two
    defects degrade together. A discrete adjoint should pass at ``1e-9``; a
    continuous one is checked with the ``rtol`` it can meet, and the report's
    defect is the number to watch fall under refinement.

    Args:
        operator: the operator to check.
        rng: the generator for the probe vectors.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        codomain_measure: a measure on the codomain to draw the adjoint's
            probe vectors from, in place of its ``random`` method. When it
            is omitted and the codomain is the domain, ``measure`` serves
            both.
        trials: how many pairs to check the adjoint identity on.
        rtol: the agreement required, for linearity, the adjoint and the
            shortcuts alike.
        atol: an absolute allowance added to every comparison, for
            operators whose output is zero to rounding.

    Returns:
        The report, carrying the worst linearity and adjoint defects, and
        those of the shortcuts the operator has.

    Raises:
        AssertionError: naming the axiom that failed.
    """
    rng = resolve_rng(rng)
    domain, codomain = operator.domain, operator.codomain
    if codomain_measure is None and codomain == domain:
        codomain_measure = measure
    defects: dict[str, float] = {}

    for _ in range(trials):
        x, y = _draw(domain, rng, measure), _draw(domain, rng, measure)
        a, b = float(rng.normal()), float(rng.normal())

        combination = domain.add(domain.scale(a, x), domain.scale(b, y))
        expected = codomain.add(
            codomain.scale(a, operator(x)), codomain.scale(b, operator(y))
        )
        _assert_close(
            codomain,
            operator(combination),
            expected,
            "the operator is linear",
            rtol=rtol,
            atol=atol,
            record=defects,
        )

    adjoint = operator.adjoint
    if adjoint.domain != codomain or adjoint.codomain != domain:
        _fail(
            "the adjoint maps between the right spaces",
            f"{adjoint.domain!r} -> {adjoint.codomain!r}",
        )
    if operator.adjoint is not adjoint:
        _fail("the adjoint is memoized", "A.adjoint is not A.adjoint")
    if adjoint.adjoint is not operator:
        _fail("the adjoint is an involution", "A.adjoint.adjoint is not A")

    probes = []
    for _ in range(trials):
        x, y = _draw(domain, rng, measure), _draw(codomain, rng, codomain_measure)
        probes.append((x, y))
        ax, ay = operator(x), adjoint(y)
        _assert_scalar(
            codomain.inner_product(ax, y),
            domain.inner_product(x, ay),
            "the adjoint satisfies (A x, y) == (x, A* y)",
            rtol=rtol,
            atol=atol,
            bound=max(
                codomain.norm(ax) * codomain.norm(y),
                domain.norm(x) * domain.norm(ay),
            ),
            record=defects,
        )

    _check_shortcuts(operator, probes, rtol, atol, defects)
    return CheckReport("check_operator", defects)


def _check_shortcuts(
    operator: LinearOperator,
    probes: list[tuple[object, object]],
    rtol: float,
    atol: float,
    defects: dict[str, float],
) -> None:
    """Compare the components actions and an overridden block application
    with the operator's own action and its adjoint's, on the probe pairs
    the adjoint identity was checked on, so that no further draw is made."""
    domain, codomain = operator.domain, operator.codomain
    on_arrays = isinstance(domain, CoordinateSpace) and isinstance(
        codomain, CoordinateSpace
    )
    action = operator.components_action() if on_arrays else None
    adjoint_action = operator.components_adjoint_action() if on_arrays else None
    for x, y in probes if action or adjoint_action else ():
        if action is not None:
            _assert_close(
                codomain,
                codomain.from_components(action(domain.to_components(x))),
                operator(x),
                "the components action agrees with the action",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
        if adjoint_action is not None:
            _assert_close(
                domain,
                domain.from_components(adjoint_action(codomain.to_components(y))),
                operator.adjoint(y),
                "the adjoint's components action agrees with the adjoint",
                rtol=rtol,
                atol=atol,
                record=defects,
            )

    cls = type(operator)
    xs = [x for x, _ in probes[:2]]
    ys = [y for _, y in probes[:2]]
    if cls.apply_block is not LinearOperator.apply_block:
        for image, x in zip(operator.apply_block(xs), xs):
            _assert_close(
                codomain,
                image,
                operator(x),
                "the block application agrees with single applications",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
    if cls._adjoint_apply_block is not LinearOperator._adjoint_apply_block:
        for image, y in zip(operator._adjoint_apply_block(ys), ys):
            _assert_close(
                domain,
                image,
                operator.adjoint(y),
                "the adjoint's block application agrees with single applications",
                rtol=rtol,
                atol=atol,
                record=defects,
            )


def check_traits(
    operator: LinearOperator,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    rtol: float = 1e-9,
    atol: float = 0.0,
) -> CheckReport:
    """Verify the traits the operator *claims*.

    Traits are assertions by whoever built the operator; nothing enforces them
    at construction. This is the safety net. Only claimed traits are checked —
    an absent trait is not a claim that the property fails.

    Each claim is tested on probe vectors, except ``INVERTIBLE`` and
    ``SURJECTIVE``, which no probe can confirm. They are verified where that
    is cheap and otherwise left unverified: an operator that scales
    components is invertible exactly when no scaling is zero, and one built
    from a dense array is ranked by a decomposition of that array (full
    rank for invertibility, rank equal to the codomain's dimension for
    surjectivity). A sparse array, a product of stored factors or an
    operator that is applied rather than stored would cost a dense matrix
    or as many applications as the dimension, and every covariance claims
    invertibility through positive definiteness, so there the claim is
    taken on trust.

    Args:
        operator: the operator whose claims are to be checked.
        rng: the generator for the probe vectors.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        trials: how many vectors to test each claim on.
        rtol: the agreement required of each claimed identity.
        atol: an absolute allowance added to every comparison.

    Returns:
        The report, carrying the worst defect of each claimed trait.

    Raises:
        AssertionError: naming the trait that is claimed but does not hold.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    traits = operator.traits
    domain, codomain = operator.domain, operator.codomain

    def claims(member: Traits) -> bool:
        return traits & member == member

    if claims(Traits.SELF_ADJOINT) and domain != codomain:
        _fail(
            "a self-adjoint operator is an endomorphism", f"{domain!r} -> {codomain!r}"
        )

    for _ in range(trials):
        x, y = _draw(domain, rng, measure), _draw(domain, rng, measure)

        if claims(Traits.SELF_ADJOINT):
            ax, ay = operator(x), operator(y)
            _assert_scalar(
                codomain.inner_product(ax, y),
                domain.inner_product(x, ay),
                "the claimed SELF_ADJOINT operator is symmetric",
                rtol=rtol,
                atol=atol,
                bound=max(
                    codomain.norm(ax) * domain.norm(y),
                    domain.norm(x) * codomain.norm(ay),
                ),
                record=defects,
            )

        if claims(Traits.POSITIVE_SEMIDEFINITE):
            ax = operator(x)
            quadratic = domain.inner_product(ax, x)
            if quadratic < -(atol + rtol * domain.norm(ax) * domain.norm(x)):
                _fail(
                    "the claimed POSITIVE_SEMIDEFINITE operator is non-negative",
                    f"(A x, x) == {quadratic:g}",
                )

        if claims(Traits.POSITIVE_DEFINITE):
            quadratic = domain.inner_product(operator(x), x)
            if quadratic <= 0.0:
                _fail(
                    "the claimed POSITIVE_DEFINITE operator is strictly positive",
                    f"(A x, x) == {quadratic:g} for a nonzero x",
                )

        if claims(Traits.ISOMETRY):
            _assert_scalar(
                codomain.squared_norm(operator(x)),
                domain.squared_norm(x),
                "the claimed ISOMETRY preserves the norm",
                rtol=rtol,
                atol=atol,
                record=defects,
            )

        if claims(Traits.IDEMPOTENT):
            image = operator(x)
            _assert_close(
                codomain,
                operator(image),
                image,
                "the claimed IDEMPOTENT operator satisfies A A == A",
                rtol=max(rtol, 1e-10),
                atol=atol,
                record=defects,
            )

    if claims(Traits.UNITARY) and domain.dim != codomain.dim:
        _fail("a claimed UNITARY operator is square", f"{domain.dim} != {codomain.dim}")

    if claims(Traits.INVERTIBLE):
        if domain.dim != codomain.dim:
            _fail(
                "a claimed INVERTIBLE operator is square",
                f"{domain.dim} != {codomain.dim}",
            )
        # Only where it is cheap; see the docstring.
        scaling = operator._known_scaling()
        if scaling is not None:
            zeros = int(np.count_nonzero(np.asarray(scaling) == 0.0))
            if zeros:
                _fail(
                    "the claimed INVERTIBLE operator has full rank",
                    f"{zeros} of its {domain.dim} scalings are zero",
                )
        elif isinstance(operator, MatrixLinearOperator) and isinstance(
            operator.stored_matrix, np.ndarray
        ):
            rank = np.linalg.matrix_rank(operator.stored_matrix)
            if rank < domain.dim:
                _fail(
                    "the claimed INVERTIBLE operator has full rank",
                    f"rank {rank} of {domain.dim}",
                )
    if claims(Traits.SURJECTIVE):
        if codomain.dim > domain.dim:
            _fail(
                "a claimed SURJECTIVE operator has a codomain no larger than "
                "its domain",
                f"{codomain.dim} > {domain.dim}",
            )
        elif isinstance(operator, MatrixLinearOperator) and isinstance(
            operator.stored_matrix, np.ndarray
        ):
            rank = np.linalg.matrix_rank(operator.stored_matrix)
            if rank < codomain.dim:
                _fail(
                    "the claimed SURJECTIVE operator has rank equal to its "
                    "codomain's dimension",
                    f"rank {rank} of {codomain.dim}",
                )
    return CheckReport("check_traits", defects)


def check_derivative(
    operator: Operator,
    point: object,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    step: float = 1e-6,
    trials: int = 3,
    rtol: float = 1e-5,
    atol: float = 0.0,
) -> CheckReport:
    """Check the derivative against central finite differences.

    Args:
        operator: the operator to check.
        point: where to check it.
        rng: the generator for the probe directions.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        step: the finite-difference step. Central differences, so the error
            is ``O(step^2)`` in truncation and ``O(1/step)`` in rounding --
            which is why the default is near the square root of machine
            epsilon rather than as small as possible.
        trials: how many directions to check.
        rtol: the agreement required, relative to the size of the derivative
            along the direction.
        atol: an absolute allowance, for a derivative the difference cannot
            resolve at all because the operator's values dwarf it.

    Returns:
        The report, carrying the worst finite-difference defect.

    Raises:
        AssertionError: if the operator carries no derivative, or the
            difference disagrees with it.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    if not operator.has_derivative:
        _fail(
            "the operator carries a derivative", f"{type(operator).__name__} does not"
        )

    domain, codomain = operator.domain, operator.codomain
    linearization = operator.at(point)
    derivative = linearization.derivative

    for _ in range(trials):
        direction = _draw(domain, rng, measure)
        direction = domain.scale(1.0 / max(domain.norm(direction), 1e-30), direction)

        forward = operator(domain.axpy(step, direction, domain.copy(point)))
        backward = operator(domain.axpy(-step, direction, domain.copy(point)))
        numerical = codomain.scale(
            1.0 / (2.0 * step), codomain.subtract(forward, backward)
        )
        analytic = derivative(direction)

        residual = codomain.norm(codomain.subtract(numerical, analytic))
        scale = max(codomain.norm(numerical), codomain.norm(analytic))
        _record(
            defects,
            "the derivative agrees with finite differences",
            residual / scale if scale > 0.0 else residual,
        )
        if residual > atol + rtol * scale:
            _fail(
                "the derivative agrees with finite differences",
                f"residual {residual:g} against scale {scale:g}",
            )
    return CheckReport("check_derivative", defects)


def check_gradient(
    functional: Functional,
    point: object,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    step: float = 1e-6,
    trials: int = 3,
    rtol: float = 1e-5,
    atol: float = 0.0,
) -> CheckReport:
    """Check that the gradient really is the gradient, not the derivative.

    Compares ``(grad, d)`` against the central difference of the functional
    along ``d``. On a non-orthonormal space, supplying a derivative array where
    a gradient was wanted fails this by exactly a factor of the Gram matrix —
    which is the classic adjoint-method error. On an orthonormal space the two
    coincide and there is nothing to catch, which is why the error survives in
    practice.

    Args:
        functional: the functional to check.
        point: where to check it.
        rng: the generator for the probe directions.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        step: the finite-difference step; see :func:`check_derivative`.
        trials: how many directions to check.
        rtol: the agreement required, relative to the pairing.
        atol: an absolute allowance; see :func:`check_derivative`.

    Returns:
        The report, carrying the worst pairing defect.

    Raises:
        AssertionError: if the gradient is not the derivative's representer.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    domain = functional.domain
    gradient = functional.at(point).gradient

    for _ in range(trials):
        direction = _draw(domain, rng, measure)
        direction = domain.scale(1.0 / max(domain.norm(direction), 1e-30), direction)

        forward = functional(domain.axpy(step, direction, domain.copy(point)))
        backward = functional(domain.axpy(-step, direction, domain.copy(point)))
        numerical = (forward - backward) / (2.0 * step)
        analytic = domain.inner_product(gradient, direction)

        scale = max(abs(numerical), abs(analytic))
        _record(
            defects,
            "the gradient pairs with a direction as the derivative does",
            abs(numerical - analytic) / scale
            if scale > 0.0
            else abs(numerical - analytic),
        )
        if abs(numerical - analytic) > atol + rtol * scale:
            _fail(
                "the gradient pairs with a direction as the derivative does",
                f"(grad, d) == {analytic:g} but the finite difference is "
                f"{numerical:g}; a mismatch by a factor of the Gram matrix "
                f"means a derivative was supplied where a gradient was wanted",
            )
    return CheckReport("check_gradient", defects)


def check_second_derivative(
    operator: Operator,
    point: object,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    step: float = 1e-5,
    trials: int = 3,
    rtol: float = 1e-4,
    atol: float = 0.0,
) -> CheckReport:
    """Check ``F''(x)[d, .]`` against finite differences of the derivative.

    Args:
        operator: the operator to check.
        point: where to check it.
        rng: the generator for the probe directions.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        step: the finite-difference step; see :func:`check_derivative`.
        trials: how many directions to check.
        rtol: the agreement required. Looser than for a first derivative, the
            differencing being of an already-differenced quantity.
        atol: an absolute allowance; see :func:`check_derivative`.

    Returns:
        The report, carrying the worst finite-difference defect.

    Raises:
        AssertionError: if the operator carries no second derivative, or it
            disagrees with the differences.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    if not operator.has_second_derivative:
        _fail(
            "the operator carries a second derivative",
            f"{type(operator).__name__} does not",
        )

    domain, codomain = operator.domain, operator.codomain
    for _ in range(trials):
        d = _draw(domain, rng, measure)
        d = domain.scale(1.0 / max(domain.norm(d), 1e-30), d)
        e = _draw(domain, rng, measure)
        e = domain.scale(1.0 / max(domain.norm(e), 1e-30), e)

        forward = operator.derivative(domain.axpy(step, d, domain.copy(point)))(e)
        backward = operator.derivative(domain.axpy(-step, d, domain.copy(point)))(e)
        numerical = codomain.scale(
            1.0 / (2.0 * step), codomain.subtract(forward, backward)
        )
        analytic = operator.second_derivative(point, d)(e)

        residual = codomain.norm(codomain.subtract(numerical, analytic))
        scale = max(codomain.norm(numerical), codomain.norm(analytic))
        _record(
            defects,
            "the second derivative agrees with finite differences",
            residual / scale if scale > 0.0 else residual,
        )
        if residual > atol + rtol * scale:
            _fail(
                "the second derivative agrees with finite differences",
                f"residual {residual:g} against scale {scale:g}",
            )
    return CheckReport("check_second_derivative", defects)


def check_hessian(
    functional: Functional,
    point: object,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    step: float = 1e-5,
    trials: int = 3,
    rtol: float = 1e-4,
    atol: float = 0.0,
) -> CheckReport:
    """Check a functional's Hessian against differences of its gradient.

    ``H d`` is compared with the central difference of the gradient along
    ``d``, and the Hessian is checked self-adjoint, ``(H d, e) == (d, H e)``,
    in the space's own inner product. The quadratic model ``at(point)``
    must carry the Hessian too, since a Newton method reads it there.

    Args:
        functional: the functional to check.
        point: where to check it.
        rng: the generator for the probe directions.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        step: the finite-difference step; see :func:`check_derivative`.
        trials: how many directions to check.
        rtol: the agreement required. Looser than for a gradient, the
            differencing being of an already-differenced quantity; the
            symmetry is held to it too.
        atol: an absolute allowance; see :func:`check_derivative`.

    Returns:
        The report, carrying the worst finite-difference and symmetry
        defects.

    Raises:
        AssertionError: if the functional carries no Hessian, its quadratic
            model does not, or the Hessian disagrees with the differences or
            is not self-adjoint.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    if not functional.has_hessian:
        _fail(
            "the functional carries a Hessian", f"{type(functional).__name__} does not"
        )
    if functional.at(point).hessian is None:
        _fail(
            "the quadratic model carries the Hessian",
            "at() returned a model without one, although has_hessian is True",
        )

    domain = functional.domain
    hessian = functional.hessian(point)
    for _ in range(trials):
        d = _draw(domain, rng, measure)
        d = domain.scale(1.0 / max(domain.norm(d), 1e-30), d)
        e = _draw(domain, rng, measure)
        e = domain.scale(1.0 / max(domain.norm(e), 1e-30), e)

        forward = functional.gradient(domain.axpy(step, d, domain.copy(point)))
        backward = functional.gradient(domain.axpy(-step, d, domain.copy(point)))
        numerical = domain.scale(1.0 / (2.0 * step), domain.subtract(forward, backward))
        hd = hessian(d)
        residual = domain.norm(domain.subtract(numerical, hd))
        scale = max(domain.norm(numerical), domain.norm(hd))
        _record(
            defects,
            "the Hessian agrees with differences of the gradient",
            residual / scale if scale > 0.0 else residual,
        )
        if residual > atol + rtol * scale:
            _fail(
                "the Hessian agrees with differences of the gradient",
                f"residual {residual:g} against scale {scale:g}",
            )

        he = hessian(e)
        _assert_scalar(
            domain.inner_product(hd, e),
            domain.inner_product(d, he),
            "the Hessian is self-adjoint",
            rtol=rtol,
            atol=atol,
            bound=max(domain.norm(hd), domain.norm(he)),
            record=defects,
        )
    return CheckReport("check_hessian", defects)


# --------------------------------------------------------------------- #
#                               Measures                                #
# --------------------------------------------------------------------- #


def check_measure(
    measure: ProbabilityMeasure,
    /,
    *,
    rng: Generator | None = None,
    samples: int = 20000,
    rtol: float = 0.08,
    atol: float = 0.0,
    directions: int = 3,
) -> CheckReport:
    """Check that a measure's samples match the moments it declares.

    Compares the sample mean against ``expectation`` and the sample second
    moments against ``covariance``, along a few probe directions. A moment the
    measure does not claim is not checked: ``None`` is not a failure.

    The operators a measure carries beside its covariance are checked against
    it on the same probes, before any draw: the precision must invert the
    covariance (``P C u == u``), the covariance factor must square to it
    (``L L* u == C u``), and the precision factor to the precision (``Li*
    Li u == P u``). A wrong precision changes no draw, so only this catches
    it.

    The allowances are statistical, and each is relative to the measure's
    own scale, so the same measure in other units of the space passes or
    fails alike:

    * the sample mean along a probe ``u`` is allowed six of its standard
      errors, ``6 s / sqrt(n)`` with ``s`` the sample's spread along ``u``;
    * the sample covariance estimator has a standard error of order
      ``sqrt(C_ii C_jj / n)``, so an entry is allowed *rtol* times
      ``sqrt(C_ii C_jj)``, and not a fraction of the entry itself, which
      may be zero in expectation;
    * each is allowed, on top, the rounding of the inner products it is
      made of. A draw's inner product with a probe is in error by a small
      multiple of machine precision times the probe's norm and the draws'
      root-mean-square norm. A mean is allowed that much, and a covariance
      entry what two such errors come to in a product of centered inner
      products, with as much for the rounding of the declared covariance,
      at the size of the draws' variance.

    Along a direction the measure gives no variance the last is the whole
    allowance: the sample mean must equal the declared one there to
    rounding at the size of the draws, and the sample covariance vanish to
    rounding at the size of their variance. A variance below some ``1e-12``
    of the draws' total is, for the same reason, not told from none.

    Args:
        measure: the measure to check.
        rng: the generator. Seed it, as for :func:`check_white_noise`.
        samples: how many draws to take.
        rtol: the agreement required, relative: of the sample moments with
            the declared ones, a statistical bound that scales with the
            sample count, and of the operator identities, which are exact
            algebra and are held to the same bound.
        atol: an absolute allowance added to every comparison. Zero by
            default, and nothing else in the check is absolute.
        directions: how many probe directions to compare moments along.

    Returns:
        The report: the mean's worst deviation in standard errors, the
        covariance's worst deviation as the fraction ``rtol`` bounds, each
        counted from beyond the rounding allowed it, and the worst relative
        defect of each operator identity checked.

    Raises:
        AssertionError: if a declared moment disagrees with the samples, or
            the precision or a factor disagrees with the covariance.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    space = measure.domain
    if space.dim == 0:
        return CheckReport("check_measure", defects)

    if isinstance(space, CoordinateSpace):
        probes = [space.basis_vector(i) for i in range(min(space.dim, directions))]
    else:
        probes = [space.random(rng=rng) for _ in range(min(space.dim, directions))]

    covariance = measure.covariance
    precision = getattr(measure, "precision", None)
    covariance_factor = getattr(measure, "covariance_factor", None)
    precision_factor = getattr(measure, "precision_factor", None)
    for u in probes:
        if covariance is not None and precision is not None:
            _assert_close(
                space,
                precision(covariance(u)),
                u,
                "the precision inverts the covariance",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
        if covariance is not None and covariance_factor is not None:
            _assert_close(
                space,
                covariance_factor(covariance_factor.adjoint(u)),
                covariance(u),
                "the covariance factor squares to the covariance",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
        if precision is not None and precision_factor is not None:
            _assert_close(
                space,
                precision_factor.adjoint(precision_factor(u)),
                precision(u),
                "the precision factor squares to the precision",
                rtol=rtol,
                atol=atol,
                record=defects,
            )

    draws = measure.samples(samples, rng=rng)
    projections = np.array([[space.inner_product(x, u) for u in probes] for x in draws])
    spread = np.std(projections, axis=0)
    # The rounding of an inner product scales with the norms of the two
    # vectors in it, whatever its own size: all that is left to allow for
    # along a direction the measure gives no variance.
    errors, spreads = _projection_rounding(space, draws, probes)

    if measure.has_expectation:
        for i, u in enumerate(probes):
            observed = float(projections[:, i].mean())
            expected = space.inner_product(measure.expectation, u)
            # Six standard errors of the mean: a false alarm is far worse than
            # a missed one in a check that runs on every test invocation.
            standard_error = float(spread[i]) / np.sqrt(samples)
            residual = abs(observed - expected)
            rounding = float(errors[i])
            allowance = atol + 6.0 * standard_error + rounding
            if residual > allowance:
                _fail(
                    "the sample mean matches the declared expectation",
                    f"E[(X, u_{i})] == {observed:g} but "
                    f"(m, u_{i}) == {expected:g}, beyond {allowance:g}",
                )
            excess = max(residual - rounding, 0.0)
            _record(
                defects,
                "the sample mean matches the declared expectation",
                excess / standard_error if standard_error > 0.0 else excess,
            )

    if covariance is None:
        return CheckReport("check_measure", defects)

    centered = projections - projections.mean(axis=0, keepdims=True)
    empirical = centered.T @ centered / (samples - 1)
    diagonal = [space.inner_product(covariance(u), u) for u in probes]

    for i, u in enumerate(probes):
        for j, v in enumerate(probes):
            expected = space.inner_product(covariance(u), v)
            scale = float(np.sqrt(max(diagonal[i], 0.0) * max(diagonal[j], 0.0)))
            residual = abs(empirical[i, j] - expected)
            rounding = _covariance_rounding(errors, spreads, i, j)
            allowance = atol + rtol * scale + rounding
            if residual > allowance:
                _fail(
                    "the sample covariance matches the declared covariance",
                    f"Cov[(X,u_{i}), (X,u_{j})] == {empirical[i, j]:g} but "
                    f"(C u_{i}, u_{j}) == {expected:g}, beyond {allowance:g}",
                )
            excess = max(residual - rounding, 0.0)
            _record(
                defects,
                "the sample covariance matches the declared covariance",
                excess / scale if scale > 0.0 else excess,
            )
    return CheckReport("check_measure", defects)


def check_projection(
    subset: ConvexSet,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    probes: int = 30,
    rtol: float = 1e-8,
    atol: float = 0.0,
) -> CheckReport:
    """Check that a convex set's projection really is the metric projection.

    Three properties, for each of a few probe points:

    - **lands in the set**: the projected point is a member;
    - **idempotent**: projecting the projected point leaves it where it is,
      which is what a proximal method relies on;
    - **nearest**: no nearby point of the set is closer to the probe.

    The third is checked by sampling rather than proved, which is the honest
    thing for a numerical check. It is what tells the metric projection apart
    from other maps onto the set, such as one onto its boundary.

    Args:
        subset: the convex set whose projection is to be checked.
        rng: the generator for the probe points.
        measure: a measure on the space to draw the probe vectors from, in
            place of the space's ``random`` method; see the module docstring.
        trials: how many points to project.
        probes: how many nearby points of the set to compare distances with,
            for each projection.
        rtol: the agreement required of the idempotency identity. The two
            membership tests have fixed tolerances of their own: a projected
            point counts as a member at ``contains(..., rtol=1e-6)``, which
            allows an iterative projection its own stopping tolerance, and a
            nearby point is compared only when it is a member at ``1e-9``,
            so that a point just outside the set cannot be mistaken for a
            closer one inside it.
        atol: an absolute allowance on the idempotency identity.

    Returns:
        The report, carrying the worst idempotency defect.

    Raises:
        AssertionError: if the projection does not land in the set, is not
            idempotent, or a nearby point of the set is closer than it.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    space = subset.domain

    for _ in range(trials):
        x = _draw(space, rng, measure)
        projected = subset.project(x)

        if not subset.contains(projected, rtol=1e-6):
            _fail("a projection lands in the set", f"{space.norm(projected):g}")

        _assert_close(
            space,
            subset.project(projected),
            projected,
            "the projection is idempotent",
            rtol=rtol,
            atol=atol,
            record=defects,
        )

        distance = space.norm(space.subtract(x, projected))
        for _ in range(probes):
            nearby = space.axpy(
                0.1 * distance / max(space.norm(x), 1.0),
                _draw(space, rng, measure),
                space.copy(projected),
            )
            if not subset.contains(nearby, rtol=1e-9):
                continue
            if space.norm(space.subtract(x, nearby)) < distance * (1.0 - 1e-9):
                _fail(
                    "the projection is the nearest point",
                    f"found a point of the set closer than {distance:g}",
                )
    return CheckReport("check_projection", defects)


def check_convexity(
    functional: Functional,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 20,
    rtol: float = 1e-8,
) -> CheckReport:
    """Check that a functional is convex, by sampling.

    The inequality ``f(t x + (1 - t) y) <= t f(x) + (1 - t) f(y)`` on random
    pairs and random ``t``: a check, not a proof, as every sampled axiom
    here is. Its use is on a functional about to be handed to a method that
    assumes convexity, such as a bundle method, or made into a sublevel set
    that is meant to be convex. A value of ``+inf`` on the right leaves
    nothing to test and the pair is skipped.

    Args:
        functional: the functional to test.
        rng: the generator for the probe points.
        measure: a measure on the space to draw the probe vectors from, in
            place of the space's ``random`` method; see the module docstring.
        trials: how many pairs to test.
        rtol: the allowance, relative to the size of the right-hand side.

    Returns:
        The report, carrying the worst convexity violation, zero when no
        pair tried violates the inequality.

    Raises:
        AssertionError: if a pair violates the inequality.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    space = functional.domain
    for _ in range(trials):
        x, y = _draw(space, rng, measure), _draw(space, rng, measure)
        t = float(rng.uniform())
        between = space.axpy(1.0 - t, y, space.scale(t, x))
        fx, fy = float(functional(x)), float(functional(y))
        right = t * fx + (1.0 - t) * fy
        if not np.isfinite(right):
            continue
        left = float(functional(between))
        scale = max(abs(t * fx) + abs((1.0 - t) * fy), 1e-300)
        _record(defects, "the functional is convex", max(left - right, 0.0) / scale)
        allowance = rtol * scale
        if left > right + allowance:
            _fail(
                "the functional is convex",
                f"f(t x + (1 - t) y) == {left:g} exceeds "
                f"t f(x) + (1 - t) f(y) == {right:g} at t == {t:.3f}",
            )
    return CheckReport("check_convexity", defects)


def check_affine(
    operator: Operator,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    codomain_measure: ProbabilityMeasure | None = None,
    trials: int = 5,
    rtol: float = 1e-8,
    atol: float = 0.0,
) -> CheckReport:
    """Check that an affine operator is what it claims, ``x -> A x + b``.

    Three identities, then the linear part's own axioms. The translation is
    recovered by applying the operator to zero; affine combinations are
    preserved, ``F(a x + (1 - a) y) == a F(x) + (1 - a) F(y)`` for any
    ``a``, which is linearity with the translation canceling; and the
    derivative at a random point is the linear part, applied to a random
    direction. Then :func:`check_operator` on the linear part, which is
    where a mass matrix in the wrong place shows up as a failed adjoint
    identity.

    Args:
        operator: an :class:`~pygeoinf.algebra.operators.AffineOperator`.
        rng: the generator for the probe vectors.
        measure: a measure on the domain to draw the probe vectors from, in
            place of its ``random`` method; see the module docstring.
        codomain_measure: a measure on the codomain, for the adjoint
            identity in the nested :func:`check_operator`, which says what
            happens when it is omitted.
        trials: how many random points and combinations to test.
        rtol: the allowance, relative to the size of what is compared.
        atol: an absolute allowance added to every comparison, here and in
            the nested :func:`check_operator`.

    Returns:
        The report, carrying the affine identities' worst defects and the
        linear part's, from :func:`check_operator`, together.

    Raises:
        AssertionError: naming the identity that failed.
        TypeError: if the operator is not affine.
    """
    from .algebra.operators import AffineOperator

    if not isinstance(operator, AffineOperator):
        raise TypeError(
            f"check_affine needs an AffineOperator, got {type(operator).__name__}."
        )
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    domain, codomain = operator.domain, operator.codomain
    linear = operator.linear_part

    # The translation may be zero, and then has no size of its own: the
    # scale takes in the linear part's at a probe.
    at_zero = operator(domain.zero())
    translation = operator.translation
    _assert_close(
        codomain,
        at_zero,
        translation,
        "applying the operator to zero recovers the translation",
        rtol=rtol,
        atol=atol,
        scale=max(
            codomain.norm(at_zero),
            codomain.norm(translation),
            codomain.norm(linear(_draw(domain, rng, measure))),
        ),
        record=defects,
    )
    for _ in range(trials):
        x, y = _draw(domain, rng, measure), _draw(domain, rng, measure)
        a = float(rng.normal())
        combination = domain.axpy(1.0 - a, y, domain.scale(a, x))
        expected = codomain.axpy(1.0 - a, operator(y), codomain.scale(a, operator(x)))
        _assert_close(
            codomain,
            operator(combination),
            expected,
            "the operator preserves affine combinations",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
        direction = _draw(domain, rng, measure)
        _assert_close(
            codomain,
            operator.derivative(x)(direction),
            linear(direction),
            "the derivative is the linear part",
            rtol=rtol,
            atol=atol,
            record=defects,
        )
    nested = check_operator(
        linear,
        rng=rng,
        measure=measure,
        codomain_measure=codomain_measure,
        trials=trials,
        rtol=rtol,
        atol=atol,
    )
    for axiom, defect in nested.defects.items():
        _record(defects, axiom, defect)
    return CheckReport("check_affine", defects)


def check_scheme(
    scheme: object,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    samples: int = 4000,
    rtol: float = 0.1,
    atol: float = 0.0,
    directions: int = 3,
    reversibility_rtol: float = 1e-8,
) -> CheckReport:
    """Check a splitting scheme against what its construction promises.

    Two properties a scheme of a function-space sampler has by design, and
    which an ordering or sign error breaks:

    * **The reference is invariant at any step.** With the likelihood
      removed, every flow left is an exact solve of the reference's own
      dynamics, so one application of the word, at the scheme's own step
      however large, must map the reference (with an independent ``N(0,
      K)`` velocity, for an inertial dynamics) to itself. Over a mixture
      reference the state carries a component, drawn from its share of the
      density, and the velocity is drawn from that component's covariance.
      The sample mean and covariance of the position, and of the velocity,
      along a few probe directions are compared with the reference's, as
      :func:`check_measure` compares them, and so is the cross-covariance
      of position and velocity, which must vanish. The probes are draws of
      the reference, which weight its modes as it does, unless *measure* is
      given. The allowances are those of :func:`check_measure`, relative
      to the reference's own scale: six standard errors on a mean, *rtol*
      times ``sqrt(C_ii C_jj)`` on a covariance entry, and on top of each
      the rounding of its inner products, at the size of the positions or
      of the velocities. Along a direction the reference gives no variance
      the rounding is the whole allowance.
    * **A deterministic word is reversed by a velocity flip.** Applying it,
      flipping, applying it again and flipping must return the start, on
      the scheme's own target, likelihood included.

    Whether acceptance stays flat under mesh refinement is the other test
    the theory asks for; it takes two schemes on two meshes and is the
    caller's to arrange.

    Args:
        scheme: the :class:`~pygeoinf.sampling.SplittingScheme`
            to check.
        rng: the generator. Seed it.
        measure: a measure on the model space to draw the probe directions
            from, in place of the reference; see the module docstring.
        samples: how many draws the invariance check takes.
        rtol: the statistical agreement required of the moments, as in
            :func:`check_measure`.
        atol: an absolute allowance added to every moment comparison and
            to the round trip. Zero by default, and nothing else in the
            check is absolute: the same scheme in other units of the model
            space passes or fails alike.
        directions: how many probe directions the moments are compared
            along.
        reversibility_rtol: the agreement required of the round trip,
            relative to the size of the state.

    Returns:
        The report: the mean's worst deviation in standard errors, the
        covariances' worst deviation as the fraction *rtol* bounds, each
        counted from beyond the rounding allowed it, and the round trip's
        worst relative defect.

    Raises:
        AssertionError: if the reference is not left invariant or a
            deterministic word is not reversed by the flip.
        ValueError: if *measure* lives on another space.
    """
    from .sampling.target import Target

    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    dynamics = scheme.dynamics
    reference = dynamics.reference
    space = reference.domain
    free = scheme.with_dynamics(dynamics.with_target(Target.from_reference(reference)))
    source = reference if measure is None else measure
    probes = [_draw(space, rng, source) for _ in range(min(space.dim, directions))]
    count = len(probes)

    rows, positions, velocities = [], [], []
    for _ in range(samples):
        state = free.dynamics.initial_state(reference.sample(rng=rng), rng=rng)
        state, _ = free.apply(state, rng=rng)
        row = [space.inner_product(state.position, u) for u in probes]
        positions.append(state.position)
        if state.velocity is not None:
            row += [space.inner_product(state.velocity, u) for u in probes]
            velocities.append(state.velocity)
        rows.append(row)
    projections = np.array(rows)
    parts = 2 if projections.shape[1] > count else 1
    # The rounding of an inner product scales with the norms of the two
    # vectors in it: the probe's, and the position's or the velocity's.
    errors, spreads = _projection_rounding(space, positions, probes)
    if parts == 2:
        more = _projection_rounding(space, velocities, probes)
        errors = np.concatenate([errors, more[0]])
        spreads = np.concatenate([spreads, more[1]])
    mean = reference.expectation
    expected_mean = [space.inner_product(mean, u) for u in probes] + [0.0] * (
        count if parts == 2 else 0
    )
    spread = np.std(projections, axis=0)
    for i, expected in enumerate(expected_mean):
        observed = float(projections[:, i].mean())
        standard_error = float(spread[i]) / np.sqrt(samples)
        residual = abs(observed - expected)
        rounding = float(errors[i])
        if residual > atol + 6.0 * standard_error + rounding:
            _fail(
                "the reference's mean is invariant",
                f"a projection's mean is {observed:g} after one step, "
                f"{expected:g} before, beyond six standard errors of "
                f"{standard_error:g}",
            )
        excess = max(residual - rounding, 0.0)
        _record(
            defects,
            "the reference's mean is invariant",
            excess / standard_error if standard_error > 0.0 else excess,
        )

    def gram(covariance):
        images = [covariance(u) for u in probes]
        return np.array(
            [[space.inner_product(image, v) for v in probes] for image in images]
        )

    block = gram(reference.covariance)
    expected_cov = np.zeros((parts * count, parts * count))
    expected_cov[:count, :count] = block
    if parts == 2:
        # Over a mixture the velocity is N(0, K_j) given the component, so
        # its covariance is the weighted sum of the components'.
        if dynamics.target.is_mixture:
            velocity_block = sum(
                weight * gram(component.covariance)
                for weight, component in zip(reference.weights, reference.components)
            )
        else:
            velocity_block = block
        expected_cov[count:, count:] = velocity_block
    centered = projections - projections.mean(axis=0, keepdims=True)
    empirical = centered.T @ centered / (samples - 1)
    diagonal = np.diag(expected_cov)
    for i in range(parts * count):
        for j in range(parts * count):
            scale = float(np.sqrt(max(diagonal[i], 0.0) * max(diagonal[j], 0.0)))
            residual = abs(empirical[i, j] - expected_cov[i, j])
            rounding = _covariance_rounding(errors, spreads, i, j)
            allowance = atol + rtol * scale + rounding
            if residual > allowance:
                _fail(
                    "the reference's covariance is invariant",
                    f"entry ({i}, {j}) is {empirical[i, j]:g} after one step and "
                    f"{expected_cov[i, j]:g} before, beyond {allowance:g}",
                )
            excess = max(residual - rounding, 0.0)
            _record(
                defects,
                "the reference's covariance is invariant",
                excess / scale if scale > 0.0 else excess,
            )

    if scheme.is_deterministic and dynamics.has_velocity:
        for _ in range(3):
            start = dynamics.initial_state(reference.sample(rng=rng), rng=rng)
            forward, _ = scheme.apply(start, rng=rng)
            back, _ = scheme.apply(dynamics.flip(forward), rng=rng)
            back = dynamics.flip(back)
            for name, a, b in (
                ("position", back.position, start.position),
                ("velocity", back.velocity, start.velocity),
            ):
                _assert_close(
                    space,
                    a,
                    b,
                    f"a flip reverses the word ({name})",
                    rtol=reversibility_rtol,
                    atol=atol,
                    record=defects,
                )
    return CheckReport("check_scheme", defects)


def check_propagator(
    system: "DynamicalSystem",
    times: Sequence[float],
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    trials: int = 3,
    rtol: float = 1e-9,
    atol: float = 0.0,
) -> CheckReport:
    """Check that a system's propagators compose, and start at the identity.

    The rule a deterministic evolution obeys and an implementation can
    break: carrying a state from ``s`` to ``t`` is carrying it from ``s`` to
    any time ``r`` between and from there to ``t``,
    ``Phi(t, s) == Phi(t, r) Phi(r, s)``, and carrying it over no time at all
    leaves it where it was. Both are checked on probe states, for every three
    of the given times in order, so that a propagator which is right over
    one step and wrong over two fails. The propagators need not be linear.

    Args:
        system: a :class:`~pygeoinf.assimilation.DynamicalSystem`, or
            anything with a ``state_space`` and a ``propagator(t, s)``.
        times: the times to take triples from, increasing; at least two.
            With two, the rule is checked with the middle time at either
            end, which holds exactly when the propagator over no time is
            the identity.
        rng: the generator for the probe states.
        measure: a measure on the state space to draw the probe states
            from, in place of its ``random`` method; see the module
            docstring. On a function space a prior, or the system's
            stationary measure, is the realistic source.
        trials: how many probe states to check each identity on.
        rtol: the agreement required, relative to the size of the states
            compared. An exact propagator passes at the default; one that
            integrates numerically is checked with the ``rtol`` it can meet.
        atol: an absolute allowance added to every comparison.

    Returns:
        The report, carrying the worst defect of the composition rule and
        of the identity at equal times.

    Raises:
        AssertionError: naming the identity that failed.
        ValueError: if fewer than two times are given, or they are not
            increasing.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    times = [float(time) for time in times]
    if len(times) < 2 or any(b <= a for a, b in zip(times[:-1], times[1:])):
        raise ValueError("check_propagator needs at least two increasing times.")
    space = system.state_space

    for _ in range(trials):
        state = _draw(space, rng, measure)
        for time in times:
            _assert_close(
                space,
                system.propagator(time, time)(state),
                state,
                "the propagator over no time is the identity",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
        for first, start in enumerate(times):
            for last in range(first + 1, len(times)):
                end = times[last]
                whole = system.propagator(end, start)(state)
                # With only two times the middle one sits at either end.
                between = times[first + 1 : last] or [start, end]
                for middle in between:
                    halfway = system.propagator(middle, start)(state)
                    _assert_close(
                        space,
                        system.propagator(end, middle)(halfway),
                        whole,
                        "the propagators compose, Phi(t, s) == Phi(t, r) Phi(r, s)",
                        rtol=rtol,
                        atol=atol,
                        record=defects,
                    )
    return CheckReport("check_propagator", defects)


def check_stationary_measure(
    problem: "AssimilationProblem",
    stationary: ProbabilityMeasure,
    t: float,
    s: float,
    /,
    *,
    rng: Generator | None = None,
    measure: ProbabilityMeasure | None = None,
    directions: int = 3,
    rtol: float = 1e-9,
    samples: int = 4000,
    sample_rtol: float = 0.1,
    atol: float = 0.0,
) -> CheckReport:
    """Check that a measure is left unchanged by a problem's forecast.

    A stationary measure of a stochastic system is one the evolution maps to
    itself: the forecast of it from ``s`` to ``t`` is the same measure,
    whatever the interval. For a linear system with covariance ``B``,
    propagator ``Phi`` and interval noise covariance ``Q`` that is
    ``Phi B Phi* + Q == B``, the identity that fixes the interval noise once
    the propagator and the stationary measure are known.

    The two measures are compared through their expectations and their
    covariances along probe directions. When both declare those moments the
    comparison is of the operators themselves and is held to *rtol*: it is
    exact algebra. When the forecast can only be sampled, as under a
    nonlinear evolution, its sample moments are compared with the
    stationary measure's, which are its declared ones or, failing those,
    its own sample moments; the agreement is then statistical, the mean
    within six standard errors and the covariance within *sample_rtol*, as
    for :func:`check_measure`.

    **The probes are not draws of the measure under test.** Such a draw has
    nothing outside that measure's support, and a claimed measure that is
    missing variance there, a stationary measure with its short scales cut
    off for one, would be compared with its forecast only where the two
    agree. The probes are of two kinds, *directions* of each:

    * the space's ``random`` vectors, which weight every direction alike, so
      that a covariance wrong in a direction of small variance is seen at
      its full size relative to the largest. A covariance is trace class,
      and takes even so rough a probe to a smooth image;
    * draws of the forecast, when it can be drawn from. Its support holds
      the claimed measure's and the interval noise's, and its draws weight
      the directions as the state itself does.

    A draw weights a direction by the root of its variance there, so the
    second kind alone sees a defect in a direction of relative variance
    ``w`` at ``w^(3/2)``, and misses one below about ``rtol^(2/3)``; the
    first kind sees it at ``w``.

    Args:
        problem: an :class:`~pygeoinf.assimilation.AssimilationProblem`, or
            anything with a ``state_space`` and a ``forecast(measure, t, s)``.
        stationary: the measure claimed to be stationary.
        t: the time forecast to.
        s: the time forecast from.
        rng: the generator, for the probes and for any draws. Seed it.
        measure: a measure on the state space to draw every probe from, in
            place of the two kinds above. Give one whose support holds the
            forecast's: a draw sees nothing outside the support of the
            measure it came from.
        directions: how many probe directions of each kind the moments are
            compared along.
        rtol: the agreement required of declared moments, relative to the
            size of what is compared.
        samples: how many draws a sampled comparison takes.
        sample_rtol: the agreement required of a sampled covariance, as a
            fraction of the geometric mean of the two variances involved.
        atol: an absolute allowance added to every comparison. Zero by
            default, and nothing else in the check is absolute: the same
            system in other units of the state passes or fails alike.

    Returns:
        The report: the worst relative defect of the expectation and of the
        covariance when they are declared, and otherwise the mean's worst
        deviation in standard errors and the covariance's as the fraction
        *sample_rtol* bounds.

    Raises:
        AssertionError: if the forecast differs from the measure.
        ValueError: if *stationary*, or *measure*, lives on another space.
    """
    rng = resolve_rng(rng)
    defects: dict[str, float] = {}
    space = problem.state_space
    if stationary.domain != space:
        raise ValueError(
            f"The measure lives on {stationary.domain!r}, and the problem's "
            f"state space is {space!r}."
        )
    forecast = problem.forecast(stationary, t, s)
    count = min(space.dim, directions)
    probes = [_draw(space, rng, measure) for _ in range(count)]
    if measure is None and forecast.can_sample:
        probes += [forecast.sample(rng=rng) for _ in range(count)]

    declared = stationary.has_expectation and stationary.has_covariance
    if declared and forecast.has_expectation and forecast.has_covariance:
        images = [stationary.covariance(probe) for probe in probes]
        for probe, image in zip(probes, images):
            _assert_close(
                space,
                forecast.covariance(probe),
                image,
                "the covariance is unchanged by the forecast",
                rtol=rtol,
                atol=atol,
                record=defects,
            )
        # An expectation is often zero, and then has no size of its own: the
        # scale takes in the measure's standard deviation along the probes.
        spread = max(
            (
                np.sqrt(max(space.inner_product(probe, image), 0.0)) / space.norm(probe)
                for probe, image in zip(probes, images)
            ),
            default=0.0,
        )
        _assert_close(
            space,
            forecast.expectation,
            stationary.expectation,
            "the expectation is unchanged by the forecast",
            rtol=rtol,
            atol=atol,
            scale=max(
                space.norm(forecast.expectation),
                space.norm(stationary.expectation),
                float(spread),
            ),
            record=defects,
        )
        return CheckReport("check_stationary_measure", defects)

    def projections(
        drawn: ProbabilityMeasure,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The draws' inner products with the probes, and what rounding
        does to them: the two numbers of :func:`_projection_rounding` for
        each probe."""
        draws = drawn.samples(samples, rng=rng)
        table = np.array(
            [[space.inner_product(x, probe) for probe in probes] for x in draws]
        )
        return table, *_projection_rounding(space, draws, probes)

    def moments(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centered = table - table.mean(axis=0, keepdims=True)
        return table.mean(axis=0), centered.T @ centered / (samples - 1)

    table, errors, spreads = projections(forecast)
    observed_mean, observed_covariance = moments(table)
    if declared:
        mean = stationary.expectation
        expected_mean = np.array([space.inner_product(mean, u) for u in probes])
        images = [stationary.covariance(u) for u in probes]
        expected_covariance = np.array(
            [[space.inner_product(image, v) for v in probes] for image in images]
        )
        # One sample mean is uncertain, the other exact.
        inflation = 1.0
    else:
        table, other_errors, other_spreads = projections(stationary)
        expected_mean, expected_covariance = moments(table)
        errors = np.maximum(errors, other_errors)
        spreads = np.maximum(spreads, other_spreads)
        # Both are sample moments, and their errors add in quadrature.
        inflation = float(np.sqrt(2.0))

    # Every allowance scales with the state: the statistical ones with the
    # variances compared, and the rounding with the draws, a mean's with
    # their size and a covariance's with their spread about their mean,
    # which is all that is left to allow for in a direction the measure
    # gives no variance. A law far from the origin is then held to its
    # covariance as closely as one about it.
    variances = np.clip(np.diag(expected_covariance), 0.0, None)
    for i in range(len(probes)):
        standard_error = float(np.sqrt(variances[i] / samples)) * inflation
        residual = abs(observed_mean[i] - expected_mean[i])
        if residual > atol + 6.0 * standard_error + errors[i]:
            _fail(
                "the expectation is unchanged by the forecast",
                f"a projection's mean is {observed_mean[i]:g} after the "
                f"forecast and {expected_mean[i]:g} before, beyond six "
                f"standard errors of {standard_error:g}",
            )
        _record(
            defects,
            "the expectation is unchanged by the forecast",
            residual / standard_error if standard_error > 0.0 else residual,
        )
        for j in range(len(probes)):
            scale = float(np.sqrt(variances[i] * variances[j]))
            residual = abs(observed_covariance[i, j] - expected_covariance[i, j])
            allowance = inflation * sample_rtol * scale
            rounding = _covariance_rounding(errors, spreads, i, j)
            if residual > atol + allowance + rounding:
                _fail(
                    "the covariance is unchanged by the forecast",
                    f"entry ({i}, {j}) is {observed_covariance[i, j]:g} after "
                    f"the forecast and {expected_covariance[i, j]:g} before, "
                    f"beyond {allowance:g}",
                )
            _record(
                defects,
                "the covariance is unchanged by the forecast",
                residual / scale if scale > 0.0 else residual,
            )
    return CheckReport("check_stationary_measure", defects)
