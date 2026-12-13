"""
The feasible property set of a nonlinear inference problem, probed from inside.

The set is ``T(S)`` with ``S == {m in prior : d − F(m) in noise}``: every
value a property ``T m`` takes over the models that lie in a convex
constraint set and whose predictions ``F(m)`` fit the data to within a
convex noise set. With ``F`` linear this is the convex set of
:class:`~pygeoinf.geometry.feasible.FeasiblePropertySet`. With ``F``
nonlinear the feasible models are not a convex set, their image need be
neither convex nor connected, and no single optimization describes it.

What can always be had is a statement from inside. A model that is checked,
by evaluating ``F``, to lie in the prior and fit the data puts its property
in the set, whatever search produced it. :class:`LocalSearch` finds such
models by constrained local optimization: the farthest in a direction, the
one closest to the prior's center, the one with a given property. Each
answer is a point of the set and a bound on it from inside, and says
nothing about what lies beyond it: another start may find a part of the set
the first never reached.

A statement from outside needs a bound on how far ``F`` departs from its
linearization, and such a bound is only useful locally. On a :class:`Cell`,
a piece of the model space about a model ``m_K``, write
``R(m) == F(m) − F(m_K) − F'(m_K)(m − m_K)`` for the remainder. A
:class:`RemainderBound` claims a convex set ``Z`` of the data space that
holds ``R(m)`` for every model of the cell, and then the feasible models of
the cell lie between two feasible sets of the *linearized* problem: the one
whose noise set is grown by ``Z``, which contains them, and the one whose
noise set is shrunk by ``Z``, which they contain. Both are convex sets with
every probe of the linear theory. The claim is the caller's, certified or
estimated, and every model evaluated in a cell tests it. An estimate that a
model contradicts is enlarged to hold that model and the bound found again;
a claim that cannot be enlarged is reported refuted.

The same claim bounds how far ``(λ, F)`` curves over a ball
(:meth:`RemainderBound.curvature_bound`), and that gives a statement from
outside with no cells at all: where the constraint set is a ball, a local
search's answer and its multipliers give an outer value at one further
evaluation (:class:`OptimalityCertificate`), which meets the attained value
when the constraint set's multiplier outweighs that curvature, the answer
then being the global maximizer. Where it does not, the same bound is
minimized over the data multiplier (:class:`ConvexifiedDual`): the
Lagrangian dual of the whole problem with its inner supremum made concave
by the curvature bound, every iterate of which is an outer value. An
ellipsoid given with its covariance is taken as the ball it is in the
metric of its precision, which is exact as far as the covariance given is
the precision's inverse.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
import heapq
import itertools
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from numpy.random import Generator

from ..algebra.operators import (
    AffineOperator,
    EvaluationError,
    Functional,
    LinearFunctional,
    LinearOperator,
    Operator,
)
from ..algebra.direct_sum import ColumnLinearOperator
from ..algebra.linearization import Linearization, QuadraticModel
from ..algebra.spaces import (
    CoordinateSpace,
    EuclideanSpace,
    HilbertSpace,
    MassWeightedSpace,
    resolve_rng,
)
from ..numerics.functional_calculus import lanczos_tridiagonalize
from ..numerics.optimization import (
    LBFGS,
    AugmentedLagrangian,
    Optimizer,
    lanczos_trust_region,
)
from ..numerics.solvers import ConvergenceError, LinearSolver
from ..parallel import parallel_map, resolve_jobs
from .convex import Ball, ConvexSet, Ellipsoid, Zonotope
from .feasible import (
    Dual,
    FeasiblePropertySet,
    FeasibleStructure,
    InclusionResult,
    SupportResult,
    SweepResult,
    _Unbounded,
    _computes_support,
    _is_point,
    _require_property_coordinates,
    _support_of,
)
from .sets import SublevelSet, Subset

__all__ = [
    "BranchAndPrune",
    "BranchInclusionResult",
    "BranchSupportResult",
    "Cell",
    "CellRecord",
    "CellSupportResult",
    "ComponentwiseRemainder",
    "ConvexifiedDual",
    "ConvexifiedSupportResult",
    "CurvatureBound",
    "LocalSearch",
    "NonlinearFeasiblePropertySet",
    "NormRemainder",
    "OptimalityCertificate",
    "OptimalitySupportResult",
    "RemainderBound",
    "SampledRemainder",
]


_INDEPENDENCE = 1e-10
"""The least eigenvalue of the Gram matrix of slab directions scaled to unit norm at which they count as linearly independent."""


def _scale_of(level: float) -> float:
    """The size a level is measured against: its own magnitude, or one at zero."""
    return abs(level) if level != 0.0 else 1.0


def _rescaled(functional: Functional, scale: float, shift: float) -> Functional:
    """``scale * f − shift``, keeping the gradient and the Hessian."""

    def value(x: Any) -> float:
        return float(functional(x)) * scale - shift

    def linearize(x: Any) -> QuadraticModel:
        local = functional.at(x)
        return QuadraticModel(
            x,
            float(local.value) * scale - shift,
            local.derivative * scale,
            None if local.hessian is None else local.hessian * scale,
        )

    return Functional.from_callables(
        functional.domain,
        value,
        linearize=linearize,
        hessian=(lambda x: functional.hessian(x) * scale)
        if functional.has_hessian
        else None,
    )


# --------------------------------------------------------------------- #
#                      Cells and remainder bounds                        #
# --------------------------------------------------------------------- #


class Cell:
    """A piece of the model space about a model: slabs along chosen directions.

    ``{ m : |(u_j, m − center)| <= w_j for every j, |m − center| <= radius,
    m in ball }``. A cell is where a forward operator is compared with its
    linearization about the center, so it is thin along the directions
    ``u_j`` in which the operator curves and as wide as the constraint set
    allows in the others. Across its slabs a cell is bounded by a ball that
    holds it: one about its own center, of ``radius``, or ``ball``, a ball
    about another model, which for a cell cut from a ball constraint set is
    the set itself. The second does not grow as the cell's center moves
    away from the ball's: the part of a model across the slabs is then the
    part of its offset from the ball's center, however far along the slabs
    the cell lies. A cell is meant to be intersected with a constraint set,
    and has no boundary of its own across its slabs beyond these.
    """

    def __init__(
        self,
        domain: HilbertSpace,
        center: Any,
        /,
        *,
        directions: Sequence[Any] = (),
        half_widths: Sequence[float] = (),
        radius: float = float("inf"),
        ball: Ball | None = None,
    ) -> None:
        """
        Args:
            domain: the model space.
            center: the model the cell is about.
            directions: the vectors ``u_j`` the slabs are taken along. They
                must be linearly independent.
            half_widths: the half-width ``w_j`` of each slab, positive.
            radius: a bound on the distance of any model of the cell from
                the center; infinite if nothing is known. Slabs along a
                basis of the whole space give a bound of their own, and the
                smaller is kept.
            ball: a ball of the model space that holds every model of the
                cell, such as a constraint set that is one; none if omitted.
                The cell is the part of the slabs inside it, and its
                distance from the ball's center bounds :attr:`radius` too.

        Raises:
            ValueError: if the half-widths do not match the directions in
                number, one is not positive, or the directions are
                dependent.
        """
        self._domain = domain
        self._center = center
        self._directions = tuple(directions)
        self._half_widths = np.asarray(half_widths, dtype=float).reshape(-1)
        self._radius = float(radius)
        self._ball = ball
        if self._half_widths.shape != (len(self._directions),):
            raise ValueError("There must be one half-width per direction.")
        if np.any(self._half_widths <= 0.0):
            raise ValueError("Every half-width must be positive.")
        if self._radius <= 0.0:
            raise ValueError("The radius must be positive.")
        count = len(self._directions)
        self._gram = np.array(
            [
                [domain.inner_product(a, b) for b in self._directions]
                for a in self._directions
            ]
        ).reshape(count, count)
        # Slabs along a basis of the whole space leave no part of a vector
        # outside their span.
        self._spanning = bool(count) and count == domain.dim
        if self._directions:
            if not _independent_gram(self._gram):
                raise ValueError("The slab directions must be linearly independent.")
            if self._spanning:
                # Slabs along a basis bound the cell on their own: the
                # squared distance is the offsets' quadratic form in the
                # inverse Gram matrix.
                reach = np.sqrt(
                    np.linalg.eigvalsh(np.linalg.inv(self._gram)).max()
                ) * np.linalg.norm(self._half_widths)
                self._radius = min(self._radius, float(reach))
        self._orthonormal = bool(
            self._directions
            and np.abs(self._gram - np.eye(len(self._directions))).max() <= 1e-10
        )
        # The ball's center seen from the cell's: its offsets along the slab
        # directions, and the norm of the part of it outside their span.
        self._shift = np.zeros(count)
        self._across = 0.0
        if ball is not None:
            offset = domain.subtract(ball.center, center)
            self._shift = np.array(
                [domain.inner_product(u, offset) for u in self._directions]
            )
            across = domain.copy(offset)
            if self._directions:
                weights = np.linalg.solve(self._gram, self._shift)
                for weight, direction in zip(weights, self._directions):
                    across = domain.axpy(-float(weight), direction, across)
            self._across = 0.0 if self._spanning else float(domain.norm(across))
            self._radius = min(
                self._radius, float(ball.radius) + float(domain.norm(offset))
            )

    @property
    def domain(self) -> HilbertSpace:
        """The model space."""
        return self._domain

    @property
    def center(self) -> Any:
        """The model the cell is about."""
        return self._center

    @property
    def directions(self) -> tuple[Any, ...]:
        """The vectors the slabs are taken along."""
        return self._directions

    @property
    def half_widths(self) -> np.ndarray:
        """The half-width of each slab."""
        return self._half_widths

    @property
    def radius(self) -> float:
        """A bound on the distance of any model of the cell from the center."""
        return self._radius

    @property
    def ball(self) -> Ball | None:
        """The ball that holds every model of the cell, where one was given."""
        return self._ball

    def offsets(self, model: Any, /) -> np.ndarray:
        """``(u_j, m − center)`` for each slab direction."""
        space = self._domain
        offset = space.subtract(model, self._center)
        return np.array([space.inner_product(u, offset) for u in self._directions])

    def point(self, offsets: Any, /) -> Any:
        """The model nearest the center with the given :meth:`offsets`.

        Args:
            offsets: one value per slab direction.
        """
        space = self._domain
        out = space.copy(self._center)
        if self._directions:
            weights = np.linalg.solve(self._gram, np.asarray(offsets, dtype=float))
            for weight, direction in zip(weights, self._directions):
                out = space.axpy(float(weight), direction, out)
        return out

    def contains(self, model: Any, /, *, rtol: float = 1e-9) -> bool:
        """Whether a model lies within every slab, within the radius and in the ball.

        Args:
            model: a model.
            rtol: how far outside still counts as inside, relative to each
                half-width and to the radius, and as the ball's own
                membership test reads it.
        """
        space = self._domain
        if np.any(np.abs(self.offsets(model)) > self._half_widths * (1.0 + rtol)):
            return False
        distance = space.norm(space.subtract(model, self._center))
        if not distance <= self._radius * (1.0 + rtol):
            return False
        return self._ball is None or bool(self._ball.contains(model, rtol=rtol))

    def half_width(self, vector: Any, /) -> float:
        """A bound on ``|(v, m − center)|`` over the cell, for any vector ``v``.

        See :meth:`bounds_along`, which this is for one vector. Exact for a
        slab direction itself.

        Args:
            vector: a vector of the model space.
        """
        space = self._domain
        pairings = np.array([space.inner_product(u, vector) for u in self._directions])
        size = np.array([float(space.norm(vector))])
        rest = self._rests([vector], pairings[None, :])
        return float(self.bounds_along(pairings[None, :], size, rests=rest)[0])

    def _rests(self, vectors: Sequence[Any], pairings: np.ndarray) -> np.ndarray:
        """The norms of the vectors' parts outside the span of the slab directions.

        Formed as vectors and then measured, which is accurate to the
        rounding of the vectors themselves; the same number from the
        pairings and the norms alone is a difference of two squares, and
        loses half the digits.
        """
        if self._spanning:
            return np.zeros(len(vectors))
        space = self._domain
        pairings = np.asarray(pairings, dtype=float).reshape(
            len(vectors), len(self._directions)
        )
        out = []
        for vector, paired in zip(vectors, pairings):
            residual = space.copy(vector)
            if self._directions:
                weights = np.linalg.solve(self._gram, paired)
                for weight, direction in zip(weights, self._directions):
                    residual = space.axpy(-float(weight), direction, residual)
            out.append(float(space.norm(residual)))
        return np.array(out)

    def bounds_along(
        self,
        pairings: np.ndarray,
        sizes: np.ndarray,
        /,
        *,
        rests: np.ndarray | None = None,
    ) -> np.ndarray:
        """Bounds on ``|(v, m − center)|`` over the cell, for several vectors at once.

        A vector enters through its inner products with the slab directions
        and its norm, which is all the bound reads. Write
        ``v == sum_j a_j u_j + v⊥`` with ``v⊥`` orthogonal to the slab
        directions; ``|v⊥|`` is the rest. The part in the span is bounded by
        ``sum_j |a_j| w_j``, the rest by its norm times the cell's reach
        across the slabs, and the whole of ``v`` by its norm times the
        radius; the smaller is taken.

        With a ball of center ``c`` and radius ``r``, write ``o == c −
        center``, ``s_j == (u_j, o)`` and ``e`` for the norm of the part of
        ``o`` outside the span. Then ``(v⊥, m − center) == (v⊥, m − c) +
        (v⊥, o)``, whose size is at most ``|v⊥| (r + e)``; ``e`` is zero for
        a cell whose center lies off the ball's along the slabs alone, as
        every cell cut from another by its slabs does, and the reach across
        is then the ball's radius however far that is. The whole of ``v`` is
        bounded by ``|v| r + |a · s| + |v⊥| e``.

        Where the directions are orthonormal the bound is sharpened to the
        supremum over the slabs cut by the ball, by its dual: for any ``k``,
        ``(v, m − center) <= sum_j |a_j − k_j| w_j + (k, s) +
        r sqrt(|k|^2 + |v⊥|^2) + |v⊥| e``, the slabs' support function at
        ``a − k`` plus the ball's at what the slabs leave, and the same with
        ``−a`` for ``−v``. The ``k`` taken are the iterates of the fixed
        point that is the optimum, ``k_j`` the clip of ``a_j`` to
        ``[−L (w_j + s_j), L (w_j − s_j)]`` with
        ``L == sqrt(|k|^2 + |v⊥|^2) / r``, which is exact when ``e`` is
        zero; every iterate bounds, and the least is kept. A slab wider than
        the ball allows simply drops out. The same holds of the ball of the
        radius about the cell's own center, with ``s`` and ``e`` zero, and
        the least of all is taken.

        Args:
            pairings: one row per vector, its inner products ``(u_j, v)``
                with the slab directions.
            sizes: the vectors' norms.
            rests: the norms ``|v⊥|`` of the vectors' parts outside the
                span of the slab directions, where the caller has them.
                Worked out from the pairings and the norms if omitted, as a
                difference of two squares, which is exact in exact
                arithmetic and in floating point leaves a vector in the
                span with a rest of about ``1e-8`` of its norm.

        Returns:
            One bound per vector; infinite where the cell has no finite
            radius and the vector is not in the span of the slab directions,
            to within ``1e-8`` of its norm, the threshold at which a search
            over cells takes a direction to be in the span of others.
        """
        sizes = np.asarray(sizes, dtype=float)
        radius = self._radius
        ball = self._ball
        count = len(self._directions)
        pairings = np.asarray(pairings, dtype=float).reshape(len(sizes), count)
        weights = np.linalg.solve(self._gram, pairings.T).T if count else pairings
        if self._spanning:
            rest = np.zeros(len(sizes))
        elif rests is not None:
            rest = np.maximum(np.asarray(rests, dtype=float).reshape(-1), 0.0)
        else:
            rest = np.sqrt(
                np.maximum(sizes**2 - np.einsum("ij,ij->i", pairings, weights), 0.0)
            )
        along = np.abs(weights) @ self._half_widths
        if np.isfinite(radius):
            bound = np.minimum(along + rest * radius, sizes * radius)
            if self._orthonormal and radius > 0.0:
                bound = np.minimum(
                    bound, self._cut(weights, rest, self._zero_shift, radius)
                )
        else:
            # Nothing bounds the cell across its slabs: a vector is bounded
            # only if it lies in their span, and is taken to when what is
            # left of it is within the threshold at which a search over
            # cells drops a direction as dependent on others.
            bound = np.where(rest <= 1e-8 * sizes, along, np.inf)
        if ball is not None:
            reach, shift, across = float(ball.radius), self._shift, self._across
            offset = np.abs(weights @ shift) + rest * across
            bound = np.minimum(bound, along + rest * (reach + across))
            bound = np.minimum(bound, sizes * reach + offset)
            if self._orthonormal and reach > 0.0:
                sharpened = rest * across + np.maximum(
                    self._cut(weights, rest, shift, reach),
                    self._cut(-weights, rest, shift, reach),
                )
                bound = np.minimum(bound, sharpened)
        return np.maximum(bound, 0.0)

    @property
    def _zero_shift(self) -> np.ndarray:
        return np.zeros(len(self._directions))

    def _cut(
        self, weights: np.ndarray, rest: np.ndarray, shift: np.ndarray, reach: float
    ) -> np.ndarray:
        """``sup (v, m − center)`` over slabs cut by a ball, for orthonormal slab directions.

        The ball is centered where the slab offsets are ``shift`` and the
        part across the slabs is zero; ``weights`` are the ``a_j`` and
        ``rest`` the ``|v⊥|`` of each vector. Any ``k`` gives a bound,
        ``sum_j |a_j − k_j| w_j + (k, shift) + reach sqrt(|k|^2 + |v⊥|^2)``,
        by weak duality for the slabs and the ball; the least over the
        fixed-point iterates is returned.
        """
        widths = self._half_widths
        low, high = -widths - shift, widths - shift
        level = np.sqrt(rest**2 + (weights**2).sum(axis=1)) / reach
        best = np.full(len(rest), np.inf)
        for _ in range(60):
            kept = np.clip(weights, level[:, None] * low, level[:, None] * high)
            size = np.sqrt(rest**2 + (kept**2).sum(axis=1))
            best = np.minimum(
                best,
                np.abs(weights - kept) @ widths + kept @ shift + reach * size,
            )
            updated = size / reach
            settled = np.abs(updated - level).max(initial=0.0) <= 1e-12 * max(
                level.max(initial=0.0), 1e-300
            )
            level = updated
            if settled:
                break
        return best

    def _halved(self, index: int) -> "Cell":
        """This cell about the same center, with one slab half as wide."""
        widths = self._half_widths.copy()
        widths[index] *= 0.5
        return Cell(
            self._domain,
            self._center,
            directions=self._directions,
            half_widths=widths,
            radius=self._radius,
            ball=self._ball,
        )

    def row_operator(self) -> LinearOperator:
        """``m -> ((u_j, m))_j``, into a Euclidean space of the slabs' number."""
        space, directions = self._domain, self._directions

        def value(model: Any) -> np.ndarray:
            return np.array([space.inner_product(u, model) for u in directions])

        def adjoint(weights: np.ndarray) -> Any:
            out = space.zero()
            for weight, direction in zip(weights, directions):
                out = space.axpy(float(weight), direction, out)
            return out

        return LinearOperator.from_callables(
            space, EuclideanSpace(len(directions)), value, adjoint=adjoint
        )

    def __repr__(self) -> str:
        return f"Cell(slabs={len(self._directions)}, radius={self._radius:.3g})"


class RemainderBound(ABC):
    """A claim about how far a forward operator departs from its linearization over a cell.

    For a cell about ``m_K`` the remainder is
    ``R(m) == F(m) − F(m_K) − F'(m_K)(m − m_K)``, and :meth:`remainder_set`
    returns a convex set of the data space claimed to hold it for every
    model of the cell. The claim concerns one forward operator, which the
    bound was written for. ``certified`` says whether it is a theorem about
    that operator or an estimate; an outer bound on a feasible set is as
    good as the claim it was built on, and reports which kind that was.

    A certified claim is proved in exact arithmetic: the set holds the
    remainder of the real numbers the computation stands for. The rounding
    of the floating-point computation of the set, of the remainder and of
    a bound built on them is not bounded, there being no directed rounding
    anywhere.
    """

    def __init__(self, /, *, certified: bool) -> None:
        """
        Args:
            certified: whether the claim is proved for the operator, in
                exact arithmetic, as opposed to estimated.
        """
        self._certified = bool(certified)

    @property
    def certified(self) -> bool:
        """Whether the claim is proved, in exact arithmetic, as opposed to estimated."""
        return self._certified

    def slab_directions(self) -> tuple[Any, ...] | None:
        """The model-space directions the forward operator curves along, where the bound knows them.

        What a search over cells cuts its slabs along. None for a bound
        that reads only a cell's radius, or has no such directions to name.
        """
        return None

    def including(self, model: Any, /) -> "RemainderBound | None":
        """This claim enlarged to hold a model's remainder, where it can be.

        What repairs a claim a checked model has contradicted: the bound
        returned claims, for every cell that holds the model, a set that
        holds the model's remainder there. A proved bound has nothing to
        learn from a model, and a model that contradicts one shows an
        error in the proof; so does an estimate with no means of taking a
        model in. Both return None, which is the default.

        Args:
            model: a model of the forward operator's domain.

        Returns:
            The enlarged claim, or None where this one cannot be enlarged.
        """
        return None

    @abstractmethod
    def remainder_set(self, cell: Cell, /) -> ConvexSet:
        """A convex set of the data space claimed to hold the remainder over the cell.

        Args:
            cell: the cell, whose center is the linearization point.

        Returns:
            The set: a ball, or a set with a projection and a
            ``bounding_ball``.
        """

    def curvature_set(self, ball: Ball, /) -> ConvexSet | None:
        """A set holding the second derivative's values over a ball, where the claim is built from one.

        A convex set ``Y`` of the data space with ``F''(m)[δ, δ]`` in ``Y``
        for every model ``m`` of the ball and every ``δ`` with
        ``|δ| <= r``, the ball's radius. The remainder over a cell is an
        average of such values with total weight one half, so a claim built
        from a ``Y`` claims half of it as the remainder set; but a remainder
        set is not in general half of such a set, and only a claim that
        knows it was built so returns one. None, the default, otherwise: an
        estimate from sampled remainders, say, holds those remainders and
        says nothing of the second derivative's values.

        Args:
            ball: a ball of the model space.
        """
        return None

    def curvature_bound(self, ball: Ball | Ellipsoid, /) -> "CurvatureBound | None":
        """``κ(λ)``, a bound on how far ``(λ, F)`` curves downward over a ball, or None.

        By default from :meth:`curvature_set`: for ``|δ| == r``,
        ``(δ, −∇²(λ, F)(m) δ) == (−λ, F''(m)[δ, δ]) <= h_Y(−λ)``, so
        ``κ(λ) == h_Y(−λ) / r²``, convex in ``λ`` and certified as the
        claim is. A claim with more structure returns a tighter bound; one
        that says nothing of the curvature over a ball returns None, and no
        certificate of global optimality rests on it.

        The constraint set may also be an ellipsoid
        ``(m − m_0, P (m − m_0)) <= 1``. The bound is then on the curvature
        measured in the metric of its precision, ``−∇²(λ, F)(m) <= κ(λ) P``
        at every model of the ellipsoid, which is what makes
        ``(c, m) − (λ, F(m)) + (κ / 2)(1 − (m − m_0, P (m − m_0)))`` concave
        there. A curvature set is stated for a ball in the model space's
        own metric and says nothing in another, so the default gives none
        for an ellipsoid; a claim that knows its functionals does.

        Args:
            ball: a ball of the model space, or an ellipsoid with its
                covariance, the constraint set a certificate is sought
                over.
        """
        if not isinstance(ball, Ball):
            return None
        found = self.curvature_set(ball)
        if found is None:
            return None
        return CurvatureBound.from_curvature_set(ball, found, certified=self.certified)

    def _remainder_set_and_cost(self, cell: Cell, /) -> tuple[ConvexSet, int]:
        """The remainder set, and how many evaluations of the forward operator it took."""
        return self.remainder_set(cell), 0

    def _remainder_sets_and_cost(
        self, cell: Cell, /
    ) -> tuple[ConvexSet, list[ConvexSet] | None, int]:
        """The remainder set, the sets of the cell with each slab halved where they come free with it, and the evaluations.

        The halved cells are about the same center; their sets are what a
        search over cells chooses the slab to split by. None where they
        are to be worked out as sets of their own.
        """
        found, cost = self._remainder_set_and_cost(cell)
        return found, None, cost


class _PerCell(RemainderBound):
    """A remainder bound whose set is worked out once for each cell it is asked about.

    What a search over cells asks the same cell's set for several times
    over: to bound it, to choose where to split it, and to tighten it. The
    forward evaluations the sets cost are counted.
    """

    def __init__(self, remainder: RemainderBound, /) -> None:
        super().__init__(certified=remainder.certified)
        self._remainder = remainder
        self._sets: dict[int, tuple[Cell, ConvexSet, list[ConvexSet] | None]] = {}
        self.evaluations = 0

    def slab_directions(self) -> tuple[Any, ...] | None:
        """The directions of the bound it answers by."""
        return self._remainder.slab_directions()

    def including(self, model: Any, /) -> RemainderBound | None:
        """The bound it answers by, enlarged to hold a model."""
        return self._remainder.including(model)

    def curvature_set(self, ball: Ball, /) -> ConvexSet | None:
        """The curvature set of the bound it answers by."""
        return self._remainder.curvature_set(ball)

    def curvature_bound(self, ball: Ball | Ellipsoid, /) -> "CurvatureBound | None":
        """The curvature bound of the bound it answers by."""
        return self._remainder.curvature_bound(ball)

    def _kept(self, cell: Cell) -> tuple[Cell, ConvexSet, list[ConvexSet] | None]:
        kept = self._sets.get(id(cell))
        if kept is None or kept[0] is not cell:
            found, halves, cost = self._remainder._remainder_sets_and_cost(cell)
            self.evaluations += int(cost)
            kept = (cell, found, halves)
            self._sets[id(cell)] = kept
        return kept

    def remainder_set(self, cell: Cell, /) -> ConvexSet:
        """The set of the bound it answers by, worked out the first time the cell is asked about."""
        return self._kept(cell)[1]

    def _remainder_sets_and_cost(
        self, cell: Cell, /
    ) -> tuple[ConvexSet, list[ConvexSet] | None, int]:
        _, found, halves = self._kept(cell)
        return found, halves, 0

    def halved_sets(self, cell: Cell, /) -> list[ConvexSet]:
        """The sets of the cell with each slab halved in turn, about the same center.

        Those that came with the cell's own set where the bound gives
        them so, worked out as sets of their own otherwise.
        """
        _, _, halves = self._kept(cell)
        if halves is None:
            halves = [
                self.remainder_set(cell._halved(index))
                for index in range(len(cell.directions))
            ]
        return halves


class NormRemainder(RemainderBound):
    """The remainder bounded in norm: ``|F''(m)[v, v]| <= L |v|^2`` over the cell.

    Then ``|R(m)| <= (L / 2) |m − m_K|^2``, and the remainder lies in the
    ball of radius ``(L / 2) radius^2`` about the origin of the data space,
    the cell's radius being the largest distance from its center. The
    bound takes no account of the cell's slabs: it is the right one for a
    cell that is small in every direction and of little use for one as
    wide as a constraint set on a function space.
    """

    def __init__(
        self,
        data_space: HilbertSpace,
        constant: float | Callable[[Cell], float],
        /,
        *,
        certified: bool = True,
    ) -> None:
        """
        Args:
            data_space: the forward operator's codomain.
            constant: ``L``, a bound on the second derivative's norm as a
                bilinear map: a number that holds over every cell the bound
                is asked about, or a callable of the cell returning one
                that holds over that cell.
            certified: whether ``L`` is proved for the operator, in exact
                arithmetic.

        Raises:
            ValueError: if a constant given as a number is negative.
        """
        super().__init__(certified=certified)
        if not callable(constant) and constant < 0.0:
            raise ValueError("The constant must not be negative.")
        self._data_space = data_space
        self._constant = constant

    def remainder_set(self, cell: Cell, /) -> Ball:
        """The ball of radius ``(L / 2) radius^2`` about the origin.

        Raises:
            ValueError: if the cell has no finite radius.
        """
        if not np.isfinite(cell.radius):
            raise ValueError(
                "A norm bound needs a cell of finite radius; give the cell "
                "one, or use a bound that reads the cell's slabs."
            )
        constant = self._constant
        if callable(constant):
            constant = float(constant(cell))
        return Ball(self._data_space, radius=0.5 * constant * cell.radius**2)

    def curvature_set(self, ball: Ball, /) -> Ball:
        """The ball of radius ``L r²`` about the origin, ``L`` taken over the ball as a cell.

        ``|F''(m)[δ, δ]| <= L |δ|^2 <= L r²`` for every model of the ball
        and every ``|δ| <= r``: the set this bound's remainder set is half
        of, for the ball as a cell about its center.
        """
        constant = self._constant
        if callable(constant):
            constant = float(constant(_ball_cell(ball)))
        return Ball(self._data_space, radius=constant * float(ball.radius) ** 2)


class ComponentwiseRemainder(RemainderBound):
    """The remainder of a scalar function applied to linear functionals of the model.

    A forward operator ``F(m) = W g(B m)``: linear functionals
    ``t_q = (b_q, m)`` of the model, a scalar function ``g_q`` applied to
    each, and optionally a linear map ``W`` of the results into the data
    space; without ``W`` the results are the data, over the data space's
    basis. Point values squared are of this form, and so is a line integral
    of a function of a field, once its quadrature is written out: the
    ``b_q`` are evaluations at the nodes and ``W`` holds the weights.

    The remainder of ``g_q`` is ``g_q''(s) (b_q, m − m_K)^2 / 2`` at some
    ``s`` between the two values of ``t_q``. With ``w_q`` the cell's
    half-width along ``b_q`` and ``[lo_q, hi_q]`` a range of ``g_q''`` over
    ``[t_q − w_q, t_q + w_q]``, it lies between ``min(lo_q, 0) w_q^2 / 2``
    and ``max(hi_q, 0) w_q^2 / 2``: one-sided for a second derivative of one
    sign, and nothing at all for a linear ``g_q``. The remainder set is the
    box of those ranges over the data space's basis, taken through ``W``
    where there is one by the range of each row of its matrix, which
    contains the image of the box and is that image when no two data share
    a functional.
    """

    def __init__(
        self,
        data_space: CoordinateSpace,
        rows: Sequence[Any] | LinearOperator,
        curvature: Callable[[np.ndarray, np.ndarray], tuple[Any, Any]],
        /,
        *,
        then: LinearOperator | None = None,
        certified: bool = True,
    ) -> None:
        """
        Args:
            data_space: the forward operator's codomain, whose basis the
                remainder's components are taken in.
            rows: the functionals ``b_q``: the model-space vectors
                themselves, or the operator ``B`` into a Euclidean space
                whose components they give.
            curvature: called with the arrays ``t − w`` and ``t + w`` and
                returning two arrays, a lower and an upper bound on each
                ``g_q''`` over its interval.
            then: ``W``, from the Euclidean space of the functionals'
                values into the data space; omitted when the values are
                the data.
            certified: whether the ranges are proved, in exact arithmetic.

        Raises:
            ValueError: if the rows do not match the space they feed, the
                data space or the domain of ``then``, in number.
            TypeError: if ``rows`` is an operator into a space that is not
                Euclidean.
        """
        super().__init__(certified=certified)
        self._data_space = data_space
        self._curvature = curvature
        self._then = then
        if isinstance(rows, LinearOperator):
            if not isinstance(rows.codomain, EuclideanSpace):
                raise TypeError(
                    "An operator giving the functionals must map into a "
                    "Euclidean space, whose components are their values."
                )
            self._operator: LinearOperator | None = rows
            self._rows: tuple[Any, ...] | None = None
            count = rows.codomain.dim
        else:
            self._operator = None
            self._rows = tuple(rows)
            count = len(self._rows)
        fed = data_space.dim if then is None else then.domain.dim
        if count != fed:
            raise ValueError(
                f"There are {count} functionals for a space of dimension {fed}."
            )
        self._count = count
        self._sizes: np.ndarray | None = None
        self._paired: tuple[Any, np.ndarray] | None = None
        self._rests: np.ndarray | None = None
        self._matrix: np.ndarray | None = None

    def _materialized(self) -> tuple[Any, ...]:
        if self._rows is None:
            space = self._operator.codomain
            self._rows = tuple(
                self._operator.adjoint(space.basis_vector(q))
                for q in range(self._count)
            )
        return self._rows

    def slab_directions(self) -> tuple[Any, ...]:
        """The functionals ``b_q``: the only directions the forward operator sees the model along."""
        return self._materialized()

    def remainder_set(self, cell: Cell, /) -> Zonotope:
        """The box of coefficient ranges over the data space's basis.

        Raises:
            ValueError: if the cell is unbounded along a functional, having
                neither a finite radius nor that functional within its
                slabs' span.
        """
        space, data_space = cell.domain, self._data_space
        if self._operator is not None:
            at_center = np.asarray(self._operator(cell.center), dtype=float)
        else:
            at_center = np.array(
                [space.inner_product(row, cell.center) for row in self._rows]
            )
        if self._sizes is None:
            self._sizes = np.array([space.norm(row) for row in self._materialized()])
        # Cells of one search share their directions, so the functionals'
        # inner products with them are worked out once.
        if self._paired is None or self._paired[0] is not cell.directions:
            if self._operator is not None:
                columns = [
                    np.asarray(self._operator(direction), dtype=float)
                    for direction in cell.directions
                ]
                paired = np.array(columns).T.reshape(self._count, len(cell.directions))
            else:
                paired = np.array(
                    [
                        [
                            space.inner_product(direction, row)
                            for direction in cell.directions
                        ]
                        for row in self._rows
                    ]
                ).reshape(self._count, len(cell.directions))
            self._paired = (cell.directions, paired)
            self._rests = None
        rests = None
        if not np.isfinite(cell.radius):
            # Unbounded across its slabs, a cell bounds only the functionals
            # in their span, which is decided on the parts outside it
            # measured as vectors.
            if self._rests is None:
                self._rests = cell._rests(self._materialized(), self._paired[1])
            rests = self._rests
        widths = cell.bounds_along(self._paired[1], self._sizes, rests=rests)
        if not np.all(np.isfinite(widths)):
            raise ValueError(
                "The cell is unbounded along a functional; give it a radius "
                "or a slab along every functional the forward operator "
                "curves in."
            )
        low, high = self._curvature(at_center - widths, at_center + widths)
        low = 0.5 * np.minimum(np.asarray(low, dtype=float), 0.0) * widths**2
        high = 0.5 * np.maximum(np.asarray(high, dtype=float), 0.0) * widths**2
        if self._then is not None:
            if self._matrix is None:
                self._matrix = np.asarray(self._then.matrix(form="components"))
            positive = np.maximum(self._matrix, 0.0)
            negative = np.minimum(self._matrix, 0.0)
            low, high = (
                positive @ low + negative @ high,
                positive @ high + negative @ low,
            )
        return Zonotope(
            data_space,
            [data_space.basis_vector(i) for i in range(data_space.dim)],
            lower=low,
            upper=high,
        )

    def curvature_set(self, ball: Ball, /) -> Zonotope:
        """Twice the remainder set of the ball as a cell about its center.

        Over the ball each ``(b_q, m)`` lies within ``r |b_q|`` of its value
        at the center and each ``(b_q, δ)^2`` between zero and ``r^2
        |b_q|^2``, so ``F''(m)[δ, δ]``, whose ``q``-th term is
        ``g_q''((b_q, m)) (b_q, δ)^2``, lies in the box this bound claims
        half of as the remainder set.
        """
        found = self.remainder_set(_ball_cell(ball))
        return Zonotope(
            found.domain,
            found.generators,
            lower=2.0 * found.lower,
            upper=2.0 * found.upper,
        )

    def curvature_bound(self, ball: Ball | Ellipsoid, /) -> "CurvatureBound | None":
        """``κ(λ)`` from the functionals' Gram matrix: the largest eigenvalue of a sum over them.

        ``−∇²(λ, F)(m) == sum_q (−ω_q g_q''((b_q, m))) b_q ⊗ b_q`` with
        ``ω == W* λ``, or ``ω_q == (λ, e_q)`` without ``W``. Over the ball
        each coefficient is at most ``γ_q == max(−ω_q lo_q, −ω_q hi_q)``,
        the second derivative's range taken over ``r |b_q|`` about its
        value at the center, and each ``b_q ⊗ b_q`` is positive
        semi-definite, so ``κ(λ) == max(0, λ_max(sum_q γ_q b_q ⊗ b_q))``.
        That eigenvalue is the largest of the symmetric matrix
        ``Cᵀ diag(γ) C``, with ``C Cᵀ`` the Gram matrix of the ``b_q`` in
        the model space's metric, since ``B* diag(γ) B`` and
        ``diag(γ) B B*`` share their non-zero eigenvalues whatever the
        signs of the ``γ_q``. Convex in ``λ``, and as certified as the
        ranges of ``g_q''``.

        The bound through :meth:`curvature_set` adds up each functional's
        worst case, ``sum_q max(γ_q, 0) |b_q|^2``, the trace of the
        positive part where this is its largest eigenvalue: looser by up to
        the number of functionals.

        Over an ellipsoid ``(m − m_0, P (m − m_0)) <= 1`` with covariance
        ``C == P^-1`` the same holds in the metric of ``P``: each
        ``(b_q, m)`` ranges over ``sqrt((b_q, C b_q))`` about its value at
        the center, and the eigenvalue is that of the sum relative to
        ``P``, the largest of ``Cᵀ diag(γ) C`` with ``C Cᵀ`` now the Gram
        matrix ``(b_q, C b_p)`` of the functionals in the dual metric. None
        for an ellipsoid that is unbounded or carries no covariance.
        """
        space = ball.domain
        rows = self._materialized()
        if isinstance(ball, Ball):
            duals: Sequence[Any] = rows
        elif ball.is_bounded and ball.covariance is not None:
            duals = [ball.covariance(row) for row in rows]
        else:
            return None
        if self._operator is not None:
            at_center = np.asarray(self._operator(ball.center), dtype=float)
            gram = np.array(
                [np.asarray(self._operator(dual), dtype=float) for dual in duals]
            )
        else:
            at_center = np.array(
                [space.inner_product(row, ball.center) for row in rows]
            )
            gram = np.array([[space.inner_product(a, b) for b in duals] for a in rows])
        gram = 0.5 * (gram + gram.T)
        if isinstance(ball, Ball):
            if self._sizes is None:
                self._sizes = np.array([space.norm(row) for row in rows])
            widths = float(ball.radius) * self._sizes
        else:
            widths = np.sqrt(np.maximum(np.diagonal(gram), 0.0))
        low, high = self._curvature(at_center - widths, at_center + widths)
        shape = (self._count,)
        low = np.broadcast_to(np.asarray(low, dtype=float), shape)
        high = np.broadcast_to(np.asarray(high, dtype=float), shape)
        values, vectors = np.linalg.eigh(gram)
        keep = values > 0.0
        factor = vectors[:, keep] * np.sqrt(values[keep])
        data_space, then = self._data_space, self._then

        def weights(unit: Any) -> np.ndarray:
            if then is not None:
                return np.asarray(then.adjoint(unit), dtype=float).reshape(-1)
            return np.array(
                [
                    data_space.inner_product(unit, data_space.basis_vector(q))
                    for q in range(self._count)
                ]
            )

        def combine(coefficients: np.ndarray) -> Any:
            # The vector whose inner product with a multiplier is the
            # coefficients' pairing with its weights.
            if then is not None:
                return then(np.asarray(coefficients, dtype=float))
            total = data_space.zero()
            for q, coefficient in enumerate(coefficients):
                total = data_space.axpy(
                    float(coefficient), data_space.basis_vector(q), total
                )
            return total

        return _NodeCurvature(
            ball,
            data_space,
            weights,
            low,
            high,
            factor,
            combine=combine,
            certified=self.certified,
        )


class SampledRemainder(RemainderBound):
    """The remainder estimated from evaluations of the forward operator: not certified.

    The remainder is computed at models of the cell and the estimate is the
    box, over the data space's basis, of the coefficients seen, widened by
    a safety factor and taken to include the origin. Nothing proves the box
    holds the remainder elsewhere in the cell, so a bound built on this is
    an estimate and says so.

    Along the slabs the models are at the ends of each slab, at the corners
    where the slabs are few, and at random points between. Across the
    slabs a cell is as wide as the constraint set, and there the models
    move by perturbations the caller supplies through ``across``, a draw
    from a prior measure say, taken with their part along the slabs removed
    and scaled out to the cell's radius: without them nothing is learned of
    how the operator curves in the directions the slabs do not span, and
    the estimate is of a cell that is thin in every direction.

    The same perturbations and the same points of the slabs are used for
    every cell, so the estimate is a fixed function of the cell, and two
    cells can be compared by it. The perturbations are drawn at
    construction, and the points of the slabs follow from a seed drawn
    then and the number of slabs, so the estimate does not depend on the
    order cells are asked about in, nor on which copy of the estimate is
    asked, as in a worker process.

    The models are drawn at random, and a model found by optimization is
    not: it sits where the operator curves most in the direction that
    serves it, and may have a remainder no draw came near. :meth:`including`
    takes such a model in. Every cell that holds it is then sampled at it
    as well, so the estimate stays a fixed function of the cell.
    """

    def __init__(
        self,
        forward: Operator,
        /,
        *,
        samples: int = 32,
        safety: float = 2.0,
        rng: Generator | None = None,
        across: Callable[[], Any] | None = None,
        within: Subset | None = None,
        shape: str = "box",
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            forward: the forward operator, into a space with coordinates.
            samples: how many random models to evaluate beyond the ends of
                the slabs and their corners.
            safety: the factor the observed ranges are widened by; at least
                one.
            shape: ``"box"`` for the box of the coefficients seen over the
                data space's basis, or ``"ball"`` for the ball about the
                origin that holds the remainders seen. The box keeps a
                remainder's sign, and is the tighter where each datum's
                remainder has one; with many data and no such structure its
                corners lie far beyond any remainder seen, and the ball is
                the tighter by far.
            rng: the generator the seed of the random points of the slabs
                is drawn from, once.
            across: called with no arguments and returning a model-space
                perturbation; ``samples`` of them are drawn, once. Each
                sampled model is then also moved across the slabs by one
                of them.
            within: a set with a projection, the constraint set, that each
                sampled model is brought into, so that the models sampled
                are models the cell and the set both allow.
            n_jobs: worker processes for the evaluations of the forward
                operator at a cell's sampled models, and for the Lanczos
                estimates at the models of a curvature bound, one for each
                model. Serial by default. Inside a worker, as in a search
                over cells that has workers of its own, the loops are
                serial.

        Raises:
            ValueError: if the safety factor is below one, or the shape is
                neither of the two.
        """
        super().__init__(certified=False)
        if safety < 1.0:
            raise ValueError("The safety factor must be at least one.")
        if shape not in ("box", "ball"):
            raise ValueError(f'The shape is "box" or "ball", got {shape!r}.')
        self._forward = forward
        self._samples = int(samples)
        self._safety = float(safety)
        self._seed = int(resolve_rng(rng).integers(2**63 - 1))
        self._within = within
        self._shape = shape
        self._n_jobs = n_jobs
        self._across = (
            None if across is None else [across() for _ in range(self._samples)]
        )
        self._patterns: dict[int, np.ndarray] = {}
        self._kept: tuple[tuple[Any, Any], ...] = ()

    @property
    def kept(self) -> tuple[Any, ...]:
        """The models taken in by :meth:`including`, in the order they were given."""
        return tuple(model for model, _ in self._kept)

    def including(self, model: Any, /) -> "SampledRemainder":
        """This estimate with one more model that every cell holding it is sampled at.

        The points of the slabs and the perturbations across them are
        shared with this estimate, which is left as it was.

        Args:
            model: a model the forward operator evaluates.

        Returns:
            The estimate with the model added to those it keeps.
        """
        other = copy.copy(self)
        other._kept = self._kept + ((model, self._forward(model)),)
        return other

    def _slab_points(self, count: int) -> np.ndarray:
        """Where along the slabs to sample, as multiples of the half-widths; fixed by the seed and the slab count."""
        if count not in self._patterns:
            points = [np.zeros(count)]
            points += [
                np.eye(count)[j] * sign for j in range(count) for sign in (-1.0, 1.0)
            ]
            if 0 < count <= 6:
                points += [
                    np.array([1.0 if (index >> j) & 1 else -1.0 for j in range(count)])
                    for index in range(2**count)
                ]
            drawn = np.random.default_rng([self._seed, count])
            points += list(drawn.uniform(-1.0, 1.0, size=(self._samples, count)))
            self._patterns[count] = np.array(points).reshape(len(points), count)
        return self._patterns[count]

    def remainder_set(self, cell: Cell, /) -> ConvexSet:
        """The widened box, or ball, of the remainders at the sampled models.

        The sampled models are those of the slabs' points and, of the
        models taken in by :meth:`including`, the ones the cell holds.

        A model the forward operator refuses, by raising
        :class:`~pygeoinf.algebra.operators.EvaluationError` or by
        returning a value that is not finite, is passed over: it is no
        model of the feasible set.

        Raises:
            ValueError: if the cell has neither slabs to sample along nor
                perturbations to sample across them with, has no finite
                radius to scale those perturbations to, or holds no
                sampled model the forward operator evaluates.
            EvaluationError: if the forward operator cannot be evaluated
                at the cell's center.
        """
        return self._remainder_set_and_cost(cell)[0]

    def _remainder_set_and_cost(self, cell: Cell, /) -> tuple[ConvexSet, int]:
        found, _, cost = self._remainder_sets_and_cost(cell)
        return found, cost

    def _remainder_sets_and_cost(
        self, cell: Cell, /
    ) -> tuple[ConvexSet, list[ConvexSet] | None, int]:
        """The estimate on the cell, and on the cell with each slab halved, from one set of samples.

        A halved cell, about the same center, is estimated from the
        samples of the whole that lie within it: nothing more is
        evaluated, and the estimate is what a search over cells chooses
        the slab to split by, not a claim about the half.
        """
        count = len(cell.directions)
        if count == 0 and self._across is None:
            raise ValueError(
                "A sampled remainder needs a cell with slabs to sample along, "
                "or perturbations to sample across them with."
            )
        if self._across is not None and not np.isfinite(cell.radius):
            raise ValueError(
                "Sampling across the slabs needs a cell of finite radius to "
                "scale the perturbations to."
            )
        space, data_space = self._forward.domain, self._forward.codomain
        linearization = self._forward.at(cell.center)
        _finite(data_space, linearization.value)
        evaluations = 1
        models, places = [], []
        for index, multiples in enumerate(self._slab_points(count)):
            model = cell.point(multiples * cell.half_widths)
            if self._across is not None:
                step = self._across[index % len(self._across)]
                # Its part along the slabs removed, and out to the radius.
                step = space.subtract(
                    step,
                    space.subtract(
                        cell.point(cell.offsets(space.add(cell.center, step))),
                        cell.center,
                    ),
                )
                along = space.norm(space.subtract(model, cell.center))
                room = max(cell.radius**2 - along**2, 0.0) ** 0.5
                size = space.norm(step)
                if size > 0.0 and room > 0.0:
                    model = space.axpy(room / size, step, model)
            if self._within is not None:
                model = self._within.project(model)
            models.append(model)
            places.append(multiples)
        forward = self._forward

        def departure_at(model: Any) -> Any:
            try:
                return _finite(data_space, _remainder(forward, linearization, model))
            except EvaluationError:
                # Where the operator cannot evaluate there is no model to
                # fit the data, and nothing for the remainder to bound.
                return None

        departures = parallel_map(departure_at, models, n_jobs=self._n_jobs)
        evaluations += len(models)
        coefficients, sizes, where = [], [], []
        for departure, multiples in zip(departures, places):
            if departure is None:
                continue
            coefficients.append(data_space.to_components(departure))
            sizes.append(float(data_space.norm(departure)))
            where.append(multiples)
        for model, predicted in self._kept:
            if not cell.contains(model):
                continue
            step = linearization.derivative(space.subtract(model, cell.center))
            departure = data_space.subtract(
                data_space.subtract(predicted, linearization.value), step
            )
            coefficients.append(data_space.to_components(departure))
            sizes.append(float(data_space.norm(departure)))
            where.append(cell.offsets(model) / cell.half_widths)
        if not coefficients:
            raise ValueError(
                "The forward operator evaluated at none of the sampled models."
            )
        coefficients, sizes = np.array(coefficients), np.array(sizes)
        where = np.abs(np.array(where).reshape(len(sizes), count))

        def estimate(kept: np.ndarray) -> ConvexSet:
            if not np.any(kept):
                kept = np.ones(len(sizes), dtype=bool)
            if self._shape == "ball":
                return Ball(data_space, radius=self._safety * float(sizes[kept].max()))
            seen = coefficients[kept]
            return Zonotope(
                data_space,
                [data_space.basis_vector(i) for i in range(data_space.dim)],
                lower=self._safety * np.minimum(seen.min(axis=0), 0.0),
                upper=self._safety * np.maximum(seen.max(axis=0), 0.0),
            )

        whole = estimate(np.ones(len(sizes), dtype=bool))
        halves = [estimate(where[:, index] <= 0.5 + 1e-12) for index in range(count)]
        return whole, halves, evaluations

    def curvature_bound(self, ball: Ball | Ellipsoid, /) -> "CurvatureBound | None":
        """``κ(λ)`` over a ball estimated at sampled models: not certified.

        The models are the ball's center, the center moved to the ball's
        boundary by each perturbation across, either way, and the models
        taken in by :meth:`including` that the ball holds: fixed for the
        ball, so the estimate is a fixed function of ``λ``. At each, the
        largest eigenvalue of ``−∇²(λ, F)`` is estimated by Lanczos
        iterations on Hessian-vector products,
        ``v -> −F''(m)[v, ·]* λ``, started from a perturbation; the largest
        over the models, times the safety factor, is the estimate. Lanczos
        reaches the extreme eigenvalue in few steps, from below, and needs
        no forward evaluation; the models are stored and each ``λ`` costs
        the Hessian-vector products alone. Nothing bounds the curvature
        between the models, and the estimate says so.

        Over an ellipsoid with its covariance ``C`` the perturbations are
        scaled out to its boundary, and the eigenvalue estimated is the
        largest of ``−∇²(λ, F)`` relative to the precision: Lanczos on
        ``v -> C (−F''(m)[v, ·]* λ)``, which is self-adjoint in the
        precision's inner product.

        Returns:
            The estimate, or None where the forward operator has no second
            derivative, no perturbations were given to sample across the
            ball with, or an ellipsoid is unbounded or has no covariance.
        """
        if self._across is None or not self._forward.has_second_derivative:
            return None
        space = self._forward.domain
        center = ball.center
        if isinstance(ball, Ball):
            radius = float(ball.radius)

            def size_of(step: Any) -> float:
                return float(space.norm(step)) / radius

        elif ball.is_bounded and ball.covariance is not None:

            def size_of(step: Any) -> float:
                return float(
                    np.sqrt(max(space.inner_product(ball.precision(step), step), 0.0))
                )

        else:
            return None
        points, starts = [center], [self._across[0]]
        for step in self._across:
            size = size_of(step)
            if size == 0.0:
                continue
            for sign in (1.0, -1.0):
                points.append(space.axpy(sign / size, step, space.copy(center)))
                starts.append(step)
        for model, _ in self._kept:
            if ball.contains(model, rtol=0.0):
                points.append(model)
                starts.append(self._across[0])
        return _SampledCurvature(
            ball,
            self._forward,
            points,
            starts,
            safety=self._safety,
            n_jobs=self._n_jobs,
        )


# --------------------------------------------------------------------- #
#                         Curvature over a ball                          #
# --------------------------------------------------------------------- #


_CURVATURE_STEPS = 20
"""The Lanczos steps an estimate of the curvature at a sampled model takes."""


def _ball_cell(ball: Ball) -> Cell:
    """A ball as a cell about its own center, with no slabs."""
    return Cell(ball.domain, ball.center, ball=ball)


def _in_the_metric_of(ellipsoid: Ellipsoid) -> tuple[HilbertSpace, LinearOperator]:
    """The ellipsoid's space with its precision as the inner product, and the inclusion's adjoint.

    In the inner product ``(x, P y)`` the ellipsoid
    ``(m − m_0, P (m − m_0)) <= 1`` is the unit ball about its center. The
    vectors are the same, and the map taking a vector of the new space to
    itself in the old has the covariance as its adjoint:
    ``(x, y) == (x, P C y)``.
    """
    space = ellipsoid.domain
    weighted = MassWeightedSpace(
        space, ellipsoid.precision, mass_solver=ellipsoid.covariance
    )
    return weighted, ellipsoid.covariance


class CurvatureBound(ABC):
    """A bound ``κ(λ)`` on how far ``(λ, F)`` curves downward over a ball of models.

    For a vector ``λ`` of the data space, ``κ(λ)`` is at least zero and at
    least the largest eigenvalue of ``−∇²(λ, F)(m)``, taken in the model
    space's own metric, at every model ``m`` of the ball. With ``m_0`` and
    ``r`` the ball's center and radius, it makes
    ``(c, m) − (λ, F(m)) + (κ / 2)(r² − |m − m_0|²)`` concave over the
    ball and no smaller than ``(c, m) − (λ, F(m))`` there: the concave
    overestimator that a certificate of global optimality, and a dual
    convexified over the ball, are built on.

    The curvature is positively homogeneous in ``λ``, and so is the bound:
    it is worked out for the direction of ``λ`` and scaled by its norm, so
    that ``κ(s λ) == s κ(λ)`` for ``s >= 0`` holds exactly. ``certified``
    says whether it is proved for the operator in exact arithmetic or
    estimated, as the remainder claim it comes from is.

    Over an ellipsoid ``(m − m_0, P (m − m_0)) <= 1`` the eigenvalue is
    taken relative to the precision, ``−∇²(λ, F)(m) <= κ(λ) P``, and the
    concave function is
    ``(c, m) − (λ, F(m)) + (κ / 2)(1 − (m − m_0, P (m − m_0)))``: the same
    statement on the model space with ``P`` as its metric, where the
    ellipsoid is the unit ball.
    """

    def __init__(
        self,
        ball: Ball | Ellipsoid,
        data_space: HilbertSpace,
        /,
        *,
        certified: bool,
    ) -> None:
        """
        Args:
            ball: the ball of the model space the bound holds over, or the
                ellipsoid.
            data_space: the forward operator's codomain, where ``λ`` lies.
            certified: whether the bound is proved, in exact arithmetic.
        """
        self._ball = ball
        self._data_space = data_space
        self._certified = bool(certified)
        # A copy of the last multiplier asked about, its direction and the
        # bound there, which a subgradient asked for next is worked out
        # from.
        self._last: tuple[Any, Any, float] | None = None

    @property
    def ball(self) -> Ball | Ellipsoid:
        """The ball of the model space the bound holds over, or the ellipsoid."""
        return self._ball

    @property
    def certified(self) -> bool:
        """Whether the bound is proved, in exact arithmetic, as opposed to estimated."""
        return self._certified

    def __call__(self, multiplier: Any, /) -> float:
        """``κ(λ)``, at least zero, and infinite where the claim it comes from bounds nothing at ``λ``.

        Args:
            multiplier: ``λ``, a vector of the data space.
        """
        size = float(self._data_space.norm(multiplier))
        if size == 0.0:
            return 0.0
        _, value = self._at_unit(multiplier, size)
        if np.isnan(value):
            # A bound that could not be worked out, as from a claimed range
            # that is not finite, bounds nothing.
            return float("inf")
        return size * max(0.0, value)

    def subgradient(self, multiplier: Any, /) -> Any:
        """A subgradient of ``κ`` at ``λ``: a vector ``s`` with ``κ(λ') >= κ(λ) + (s, λ' − λ)`` for every ``λ'``.

        What a minimization over ``λ`` of a bound built on ``κ`` needs of
        it, and meaningful where ``κ`` is convex, as the bounds of this
        module are. The bound before it is clipped at zero is positively
        homogeneous, so its subgradients at ``λ`` are those at the
        direction of ``λ``; where it is clipped, and at the origin, zero is
        one. Where the bound is not finite it has none, and zero is
        returned.

        Args:
            multiplier: ``λ``, a vector of the data space.

        Returns:
            The subgradient, a vector of the data space.

        Raises:
            TypeError: if the bound has no subgradient to give.
        """
        size = float(self._data_space.norm(multiplier))
        if size == 0.0:
            return self._data_space.zero()
        unit, value = self._at_unit(multiplier, size)
        if not np.isfinite(value) or value <= 0.0:
            return self._data_space.zero()
        return self._unit_subgradient(unit)

    def _at_unit(self, multiplier: Any, size: float) -> tuple[Any, float]:
        """The direction of a multiplier and the unclipped bound there, kept for the next call at the same multiplier.

        The same by value: what is kept is a copy, so a multiplier changed
        in place since is another multiplier.
        """
        space = self._data_space
        if self._last is not None:
            apart = space.subtract(multiplier, self._last[0])
            if float(space.squared_norm(apart)) == 0.0:
                return self._last[1], self._last[2]
        unit = space.scale(1.0 / size, multiplier)
        self._last = (space.copy(multiplier), unit, float(self._unit_value(unit)))
        return self._last[1], self._last[2]

    @abstractmethod
    def _unit_value(self, unit: Any) -> float:
        """The bound at a multiplier of unit norm, before it is clipped at zero."""

    def _unit_subgradient(self, unit: Any) -> Any:
        """A subgradient of the unclipped bound at a multiplier of unit norm."""
        raise TypeError(
            f"{type(self).__name__} gives no subgradient of its bound, which a "
            "minimization over the data multiplier needs."
        )

    @staticmethod
    def from_curvature_set(
        ball: Ball, curvature_set: ConvexSet, /, *, certified: bool
    ) -> "CurvatureBound":
        """``κ(λ) == h_Y(−λ) / r²`` from a set ``Y`` holding ``F''(m)[δ, δ]`` over the ball.

        Valid when ``Y`` holds the second derivative's value at every
        model of the ball in every direction ``δ`` with ``|δ| <= r``, as
        :meth:`RemainderBound.curvature_set` returns it: for ``|δ| == r``,
        ``(δ, −∇²(λ, F)(m) δ) == (−λ, F''(m)[δ, δ]) <= h_Y(−λ)``. Convex in
        ``λ``, as a support function is.

        Args:
            ball: the ball of the model space.
            curvature_set: ``Y``, a convex set of the data space with a
                support function.
            certified: whether ``Y`` is proved to hold those values.
        """
        return _SetCurvature(ball, curvature_set, certified=certified)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(certified={self._certified})"


class _SetCurvature(CurvatureBound):
    """``h_Y(−λ) / r²`` for a curvature set ``Y``."""

    def __init__(
        self, ball: Ball, curvature_set: ConvexSet, /, *, certified: bool
    ) -> None:
        super().__init__(ball, curvature_set.domain, certified=certified)
        self._support = curvature_set.support_function()

    def _unit_value(self, unit: Any) -> float:
        negated = self._data_space.negative(unit)
        return float(self._support(negated)) / float(self._ball.radius) ** 2

    def _unit_subgradient(self, unit: Any) -> Any:
        # The set's point farthest along −λ, negated: the support function's
        # subgradient carried through the change of sign.
        negated = self._data_space.negative(unit)
        return self._data_space.scale(
            -1.0 / float(self._ball.radius) ** 2, self._support.subgradient(negated)
        )


class _NodeCurvature(CurvatureBound):
    """``λ_max(Cᵀ diag(γ) C)``, ``γ_q == max(−ω_q lo_q, −ω_q hi_q)`` with ``ω`` the weights of ``λ``."""

    def __init__(
        self,
        ball: Ball | Ellipsoid,
        data_space: HilbertSpace,
        weights: Callable[[Any], np.ndarray],
        low: np.ndarray,
        high: np.ndarray,
        factor: np.ndarray,
        /,
        *,
        combine: Callable[[np.ndarray], Any],
        certified: bool,
    ) -> None:
        super().__init__(ball, data_space, certified=certified)
        self._weights = weights
        self._combine = combine
        self._low, self._high = low, high
        self._factor = factor

    def _coefficients(self, unit: Any) -> tuple[np.ndarray, np.ndarray]:
        """Each ``γ_q`` at a multiplier, and its slope in the weight ``ω_q``.

        Where a claimed range is not finite a coefficient may not be
        either. A functional of no weight, or one that is zero, adds
        nothing whatever its range, and its coefficient is zero. One that
        is undefined bounds nothing and is plus infinity. One of minus
        infinity, from a range both of whose ends are infinite, is
        replaced by zero, which it lies below.
        """
        omega = self._weights(unit)
        with np.errstate(invalid="ignore", over="ignore"):
            below, above = -omega * self._low, -omega * self._high
            coefficients = np.maximum(below, above)
            slopes = np.where(below >= above, -self._low, -self._high)
        silent = (omega == 0.0) | ~np.any(self._factor != 0.0, axis=1)
        coefficients = np.where(silent, 0.0, coefficients)
        coefficients = np.where(np.isnan(coefficients), np.inf, coefficients)
        coefficients = np.where(coefficients == -np.inf, 0.0, coefficients)
        return coefficients, slopes

    def _matrix(self, unit: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """``Cᵀ diag(γ) C`` at a multiplier, and the slope of each ``γ_q`` in its weight; None where a coefficient is infinite."""
        coefficients, slopes = self._coefficients(unit)
        if not np.all(np.isfinite(coefficients)):
            return None
        factor = self._factor
        matrix = factor.T @ (coefficients[:, None] * factor)
        return 0.5 * (matrix + matrix.T), slopes

    def _unit_value(self, unit: Any) -> float:
        if self._factor.shape[1] == 0:
            return 0.0
        found = self._matrix(unit)
        if found is None:
            # A functional whose curvature the claim does not bound above
            # at this weight: no eigenvalue bounds the sum.
            return float("inf")
        return float(np.linalg.eigvalsh(found[0])[-1])

    def _unit_subgradient(self, unit: Any) -> Any:
        # The largest eigenvalue's derivative in each γ_q is the square of
        # the leading eigenvector's part along that functional, and γ_q is
        # the larger of two linear functions of the weight ω_q.
        found = None if self._factor.shape[1] == 0 else self._matrix(unit)
        if found is None:
            return self._data_space.zero()
        matrix, slopes = found
        _, vectors = np.linalg.eigh(matrix)
        along = (self._factor @ vectors[:, -1]) ** 2
        return self._combine(slopes * along)


class _SampledCurvature(CurvatureBound):
    """The largest Lanczos estimate of ``λ_max(−∇²(λ, F))`` over stored models, widened."""

    def __init__(
        self,
        ball: Ball | Ellipsoid,
        forward: Operator,
        points: Sequence[Any],
        starts: Sequence[Any],
        /,
        *,
        safety: float,
        n_jobs: int | None = None,
    ) -> None:
        super().__init__(ball, forward.codomain, certified=False)
        self._forward = forward
        # The space the eigenvalue is taken in: the model space, or for an
        # ellipsoid the model space in the metric of its precision, where
        # the covariance takes a vector paired against to its representer.
        self._space: HilbertSpace = forward.domain
        self._lift: LinearOperator | None = None
        if not isinstance(ball, Ball):
            self._space, self._lift = _in_the_metric_of(ball)
        self._points = tuple(points)
        self._starts = tuple(starts)
        self._safety = float(safety)
        self._n_jobs = n_jobs
        # The Hessian-vector products spent so far.
        self.applications = 0
        # The direction last asked about, with the model the estimate was
        # largest at and the Ritz vector there.
        self._worst: tuple[Any, Any, Any] | None = None

    @property
    def points(self) -> tuple[Any, ...]:
        """The models the curvature is estimated at."""
        return self._points

    def _at(self, point: Any, start: Any, unit: Any) -> tuple[float, Any, int]:
        """The Lanczos estimate of the largest eigenvalue of ``−∇²(λ, F)`` at one model, its Ritz vector, and the Hessian-vector products it took."""
        space, forward, lift = self._space, self._forward, self._lift
        negated = self._data_space.negative(unit)
        count = 0

        def apply(vector: Any) -> Any:
            nonlocal count
            count += 1
            curved = forward.second_derivative(point, vector).adjoint(negated)
            return curved if lift is None else lift(curved)

        operator = LinearOperator.self_adjoint(space, apply)
        if float(space.norm(start)) == 0.0:
            start = space.subtract(point, self._ball.center)
            if float(space.norm(start)) == 0.0:
                return float("-inf"), None, 0
        steps = min(_CURVATURE_STEPS, space.dim)
        basis, matrix = lanczos_tridiagonalize(operator, start, steps)
        values, vectors = np.linalg.eigh(matrix)
        ritz = space.zero()
        for coefficient, vector in zip(vectors[:, -1], basis):
            ritz = space.axpy(float(coefficient), vector, ritz)
        return float(values[-1]), ritz, count

    def _unit_value(self, unit: Any) -> float:
        def estimate(pair: tuple[Any, Any]) -> tuple[float, Any, int] | None:
            try:
                return self._at(*pair, unit)
            except EvaluationError:
                # No model where the operator cannot be evaluated.
                return None

        pairs = list(zip(self._points, self._starts))
        estimates = parallel_map(estimate, pairs, n_jobs=self._n_jobs)
        largest, worst = float("-inf"), None
        for (point, _), found in zip(pairs, estimates):
            if found is None:
                continue
            value, ritz, count = found
            self.applications += count
            if np.isfinite(value) and value > largest:
                largest, worst = value, (unit, point, ritz)
        if worst is None:
            raise ValueError(
                "The curvature could be estimated at none of the sampled models."
            )
        self._worst = worst
        return self._safety * largest

    def _unit_subgradient(self, unit: Any) -> Any:
        # The estimate is the Ritz vector's Rayleigh quotient at the worst
        # model, ``(−λ, F''(m)[v, v])``, linear in λ with the vector held.
        if self._worst is None or self._worst[0] is not unit:
            self._unit_value(unit)
        _, point, ritz = self._worst
        self.applications += 1
        curved = self._forward.second_derivative(point, ritz)(ritz)
        return self._data_space.scale(-self._safety, curved)


def _finite(space: HilbertSpace, vector: Any, /) -> Any:
    """A vector of the forward operator's codomain, or an evaluation error where it is not finite.

    A value with an infinite or undefined component, or one too large for
    its norm to be represented, is no prediction: the operator is taken to
    have failed at the model, as if it had raised
    :class:`~pygeoinf.algebra.operators.EvaluationError` itself.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        size = space.norm(vector)
    if not np.isfinite(size):
        raise EvaluationError(
            "The forward operator returned a value that is not finite."
        )
    return vector


def _checked(forward: Operator) -> Operator:
    """The forward operator, raising an evaluation error where its value is not finite.

    What a search sees in place of the operator: a line search backs off
    from a model where the value overflows, as it does from one the
    operator refuses, instead of carrying an infinite misfit into its
    arithmetic.
    """
    data_space = forward.codomain

    def value(model: Any) -> Any:
        return _finite(data_space, forward(model))

    def linearize(model: Any) -> Linearization:
        local = forward.at(model)
        _finite(data_space, local.value)
        return local

    return Operator.from_callables(
        forward.domain,
        data_space,
        value,
        derivative=forward.derivative,
        second_derivative=forward.second_derivative
        if forward.has_second_derivative
        else None,
        linearize=linearize,
    )


def _finite_gradient(misfit: Functional, /) -> Functional:
    """The misfit of the data, raising an evaluation error where its gradient is not finite.

    The gradient is the forward operator's derivative, adjoint, applied to
    the gradient of the noise set's level at the residual, and it can
    overflow where the misfit does not: the derivative is larger than the
    value, or its product with a large residual is. A gradient too large
    for its norm to be represented is taken as one that is not finite, as
    a value is by the forward operator's own check. A search then backs off
    from the model, as from one where the value is not finite, instead of
    carrying infinities into its arithmetic and into the solves with the
    model space's metric.
    """
    space = misfit.domain

    def linearize(model: Any) -> QuadraticModel:
        local = misfit.at(model)
        with np.errstate(over="ignore", invalid="ignore"):
            size = space.norm(local.gradient)
        if not np.isfinite(size):
            raise EvaluationError(
                "The forward operator's derivative gives the misfit of the "
                "data a gradient that is not finite, or too large for its "
                "norm to be represented, at this model."
            )
        return local

    return Functional.from_callables(
        space,
        misfit,
        linearize=linearize,
        hessian=misfit.hessian if misfit.has_hessian else None,
    )


def _remainder(forward: Operator, linearization: Linearization, model: Any) -> Any:
    """``F(m) − F(m_K) − F'(m_K)(m − m_K)`` at a model."""
    space, data_space = forward.domain, forward.codomain
    step = linearization.derivative(space.subtract(model, linearization.point))
    return data_space.subtract(
        data_space.subtract(forward(model), linearization.value), step
    )


def _product_set(space: HilbertSpace, parts: Sequence[ConvexSet]) -> ConvexSet:
    """The product of convex sets, one per summand of a direct sum."""
    supports = [part.support_function() for part in parts]
    return ConvexSet.from_support_function(
        space,
        lambda y: float(sum(h(block) for h, block in zip(supports, y))),
        maximizer=lambda y: tuple(
            part.support_maximizer(block) for part, block in zip(parts, y)
        ),
        membership=lambda x, rtol: all(
            part.contains(block, rtol=rtol) for part, block in zip(parts, x)
        ),
    )


def _grown(noise: Ball, remainder: ConvexSet) -> ConvexSet:
    """A noise ball plus a remainder set: every error plus every remainder."""
    space = noise.domain
    if isinstance(remainder, Ball):
        return Ball(
            space,
            radius=noise.radius + remainder.radius,
            center=space.add(noise.center, remainder.center),
        )
    if not remainder.has_projection:
        raise TypeError(
            "A remainder set must be a ball or carry a projection, which is "
            "how membership of its sum with the noise ball is decided."
        )
    ball_support, set_support = noise.support_function(), remainder.support_function()

    def membership(x: Any, rtol: float) -> bool:
        offset = space.subtract(x, noise.center)
        distance = space.norm(space.subtract(offset, remainder.project(offset)))
        return bool(distance <= noise.radius * (1.0 + rtol))

    return ConvexSet.from_support_function(
        space,
        lambda y: float(ball_support(y)) + float(set_support(y)),
        maximizer=lambda y: space.add(
            noise.support_maximizer(y), remainder.support_maximizer(y)
        ),
        membership=membership,
    )


def _shrunk(noise: Ball, remainder: ConvexSet, margin: float) -> Ball | None:
    """A ball of errors that stay in the noise ball whatever remainder is added, or None.

    The remainder set lies in a ball of radius ``rho`` about ``z``; an error
    within ``radius − rho`` of ``center + z`` then stays within ``radius``
    of the center when any remainder is taken from it. A further fraction
    ``margin`` of the radius is given up, so that a model on the boundary
    to a solver's tolerance is inside.
    """
    space = noise.domain
    bound = remainder if isinstance(remainder, Ball) else remainder.bounding_ball()
    radius = noise.radius * (1.0 - margin) - bound.radius
    if radius <= 0.0:
        return None
    return Ball(space, radius=radius, center=space.add(noise.center, bound.center))


def _slab_constraints(cell: Cell, margin: float) -> tuple[Functional, ...]:
    """Each slab of a cell, shrunk by a margin, as a functional held at or below zero.

    ``((u, m − center) / w)^2 − 1 + margin``: smooth, convex, and scaled so
    that the margin is the same fraction of the level as the two sets' is.
    """
    space, center = cell.domain, cell.center

    def build(direction: Any, half_width: float) -> Functional:
        offset = float(space.inner_product(direction, center))
        scale = 1.0 / half_width**2

        def gap(model: Any) -> float:
            return float(space.inner_product(direction, model)) - offset

        return Functional.from_callables(
            space,
            lambda model: scale * gap(model) ** 2 - 1.0 + margin,
            gradient=lambda model: space.scale(2.0 * scale * gap(model), direction),
            hessian=lambda model: LinearOperator.self_adjoint(
                space,
                lambda v: space.scale(
                    2.0 * scale * float(space.inner_product(direction, v)), direction
                ),
            ),
        )

    return tuple(
        build(direction, float(half_width))
        for direction, half_width in zip(cell.directions, cell.half_widths)
    )


@dataclass(frozen=True)
class CellSupportResult(SupportResult):
    """The support of a nonlinear feasible set's part in one cell, from both sides.

    ``value`` bounds the property, along the direction, of every feasible
    model of the cell, given the remainder claim, and is minus infinity for
    a cell shown to hold none. ``inner`` is attained by ``extremal_model``,
    a model of the cell checked to lie in the prior and fit the data, and
    is minus infinity when the cell exhibited none.
    """

    certified: bool = True
    """Whether ``value`` is proved, in exact arithmetic, to bound the
    property: the remainder claim it rests on was certified, and the
    constraint set's support function, which the bound reads, is in closed
    form. An estimated claim leaves ``value`` an estimate, however well the
    optimization behind it converged, and so does a constraint set whose
    support is computed numerically, by an optimization of its level
    function, which may stop short of the supremum. The rounding of the
    floating-point computation is not bounded; there is no directed
    rounding."""
    refuted: bool = False
    """Whether a model evaluated in the cell had a remainder outside the
    claimed set. The claim is then false and ``value`` bounds nothing."""
    repairs: int = 0
    """How many times the remainder claim was enlarged to hold checked
    models that contradicted it, and the bound solved again. A repaired
    claim is contradicted by no model that was checked; it is an estimate
    still."""
    remainder: RemainderBound | None = None
    """The remainder claim ``value`` rests on: the one given, or that one
    with the models that contradicted it taken in."""

    def __repr__(self) -> str:
        return (
            f"CellSupportResult(value={self.value:.6g}, inner={self.inner:.6g}, "
            f"certified={self.certified}, refuted={self.refuted}, "
            f"repairs={self.repairs}, converged={self.converged})"
        )


def _departs(
    forward: Operator,
    linearization: Linearization,
    claimed: ConvexSet,
    model: Any,
    predicted: Any,
) -> bool:
    """Whether a model's remainder lies outside a claimed set.

    Outside by more than the rounding of the three terms the remainder is
    the difference of: ``F(m)``, ``F(m_K)`` and ``F'(m_K)(m − m_K)``.
    """
    space, data_space = forward.domain, forward.codomain
    step = linearization.derivative(space.subtract(model, linearization.point))
    departure = data_space.subtract(
        data_space.subtract(predicted, linearization.value), step
    )
    excess = data_space.norm(data_space.subtract(departure, claimed.project(departure)))
    scale = max(
        data_space.norm(predicted),
        data_space.norm(linearization.value),
        data_space.norm(step),
    )
    return bool(excess > 1e-9 * scale)


def _enlarged(
    remainder: RemainderBound, models: Sequence[Any]
) -> RemainderBound | None:
    """A remainder claim with some models taken in, or None where it cannot take them."""
    taken: list[Any] = []
    for model in models:
        if any(model is other for other in taken):
            continue
        remainder = remainder.including(model)
        if remainder is None:
            return None
        taken.append(model)
    return remainder


def _independent_gram(gram: np.ndarray) -> bool:
    """Whether vectors with a given Gram matrix count as linearly independent.

    Decided on the Gram matrix of the vectors scaled to unit norm: its
    least eigenvalue must reach ``1e-10``. The test a :class:`Cell` puts to
    its slab directions.
    """
    sizes = np.sqrt(np.diag(gram))
    if not np.all(sizes > 0.0):
        return False
    return bool(
        np.linalg.eigvalsh(gram / np.outer(sizes, sizes)).min() >= _INDEPENDENCE
    )


_SPAN_SHARE = 1e-8
"""The squared distance of a vector from the span of those already chosen, as a share of its squared norm, below which it is taken to lie in that span."""


def _independent(space: HilbertSpace, vectors: Sequence[Any]) -> list[Any]:
    """A largest independent subset of some vectors, the most significant first.

    Greedy, by what is left of each vector's squared norm once the chosen
    ones are projected out, worked out from the vectors' Gram matrix. What
    is left of a vector in the span of those chosen is rounding, about
    ``1e-16`` of its squared norm, so a vector counts as outside the span
    only where ``1e-8`` of its squared norm is left: a distance from the
    span of ``1e-4`` of its norm, well clear of the rounding. The subset is
    then put to the test a :class:`Cell` puts to its slab directions, and
    the last chosen is dropped until it passes, so that a cell can always
    be cut along what is returned.
    """
    vectors = list(vectors)
    gram = np.array([[space.inner_product(a, b) for b in vectors] for a in vectors])
    gram = gram.reshape(len(vectors), len(vectors))
    sizes = np.diag(gram).copy()
    left = sizes.copy()
    chosen: list[int] = []
    factor = np.zeros((0, len(vectors)))
    for _ in range(min(len(vectors), space.dim)):
        relative = np.where(sizes > 0.0, left / np.where(sizes > 0.0, sizes, 1.0), 0.0)
        relative[chosen] = 0.0
        candidates = np.where(relative > _SPAN_SHARE)[0]
        if candidates.size == 0:
            break
        pick = int(candidates[np.argmax(left[candidates])])
        row = (gram[pick] - factor[:, pick] @ factor) / np.sqrt(left[pick])
        factor = np.vstack([factor, row])
        left = np.maximum(left - row**2, 0.0)
        chosen.append(pick)
    while chosen and not _independent_gram(gram[np.ix_(chosen, chosen)]):
        chosen.pop()
    return [vectors[index] for index in chosen]


def _extent(subset: ConvexSet) -> float:
    """The size of a remainder set: its radius, as a ball or about its midpoint."""
    return float(subset.radius)


def _bounds_something(subset: ConvexSet) -> bool:
    """Whether a remainder set is of finite size.

    One that is not, as a claimed range that overflows gives, holds every
    remainder and bounds nothing: the claim says nothing of its cell.
    """
    return bool(np.isfinite(_extent(subset)))


_OVERFLOWED = (np.linalg.LinAlgError, FloatingPointError, OverflowError)
"""What a dual solve raises when a remainder set is finite and its size is beyond what the solve's arithmetic holds, a claimed range short of overflowing: the claim then says nothing usable of its cell, as one that is not finite does."""


@dataclass(frozen=True)
class CellRecord:
    """One cell a search over cells examined, and what became of it."""

    cell: Cell
    value: float
    """The outer value of the feasible set's part in the cell, given the
    remainder claim; minus infinity for a cell shown to hold no model that
    fits."""
    status: str
    """``"empty"``: shown to hold no feasible model. ``"pruned"``: its outer
    value is no larger than a value already attained, or, in a support
    query, its tightening showed it to hold no feasible model that reaches
    the value attained when it was cut, which is then its value.
    ``"split"``: replaced by its two halves. ``"live"``: still standing when
    the search stopped, so part of the outer description."""


@dataclass(frozen=True)
class BranchSupportResult(CellSupportResult):
    """The support of a nonlinear feasible set from both sides, by a search over cells.

    ``value`` is the largest outer value over the cells that were neither
    shown empty nor split, and bounds the support of the whole set, given
    the remainder claim; ``inner`` is attained by ``extremal_model``, a
    checked model. ``converged`` says the two met to the tolerance asked
    and no checked model contradicted the claim: a result marked
    ``refuted`` is never converged. A search that stopped at its budget
    returns the bracket it had.

    The cells left standing or pruned hold every feasible model whose
    property along the direction reaches ``inner``, given the claim: the
    tightening of a cell keeps only the models that could beat the value
    attained when it was cut, and that value is never above ``inner``.

    ``certificate`` is the dual certificate of one cell, the live cell with
    the largest outer value, and bounds that cell's part of the set alone.
    ``value`` is a maximum over cells, pruned ones among them, and no single
    certificate bounds it: it rests on the cells' values together. The
    certificate is None when no cell is live, or when the top one could
    not be linearized and stands at the value of the cell it was cut from.
    """

    cells: tuple[CellRecord, ...] = ()
    """Every cell examined, in the order it was bounded."""
    history: tuple[tuple[int, float, float], ...] = ()
    """``(cells examined, outer value, inner value)`` after each split."""
    searches: int = 0
    """How many local searches were run for the inner value."""

    @property
    def live(self) -> tuple[CellRecord, ...]:
        """The cells still standing: together they hold every feasible model the search could not rule out, as beyond the claim or unable to beat the value attained."""
        return tuple(record for record in self.cells if record.status == "live")

    def __repr__(self) -> str:
        return (
            f"BranchSupportResult(value={self.value:.6g}, inner={self.inner:.6g}, "
            f"cells={len(self.cells)}, certified={self.certified}, "
            f"refuted={self.refuted}, repairs={self.repairs}, "
            f"converged={self.converged})"
        )


@dataclass(frozen=True)
class BranchInclusionResult(InclusionResult):
    """Whether a value is in a nonlinear feasible set, decided by a search over cells where it can be.

    Three outcomes. A ``fitting_model`` with a ``level`` at or below the
    prior's own proves the value **inside**: the model fits the data, lies
    in the prior and has the property. A ``lower_bound`` of plus infinity
    proves it **outside**, given the remainder claim: every cell of a cover
    of the prior was shown to hold no model with the property that fits.
    Otherwise the search stopped at its budget and nothing is decided, with
    ``level`` infinite and ``lower_bound`` minus infinity.
    """

    certified: bool = True
    """Whether an exclusion is proved in exact arithmetic: the remainder
    claim it rests on was certified and the constraint set's support
    function is in closed form, as for :attr:`CellSupportResult.certified`."""
    cells: tuple[CellRecord, ...] = ()
    """Every cell examined. ``"empty"`` here means shown to hold no fitting
    model with the property; a record's ``value`` is not used."""
    searches: int = 0
    """How many local searches were run for a model with the property."""

    def __repr__(self) -> str:
        if self.fitting_model is not None:
            verdict = "inside"
        elif self.lower_bound == float("inf"):
            verdict = "outside"
        else:
            verdict = "undecided"
        return (
            f"BranchInclusionResult({verdict}, cells={len(self.cells)}, "
            f"certified={self.certified})"
        )


@dataclass(frozen=True)
class OptimalitySupportResult(CellSupportResult):
    """The support of a nonlinear feasible set from both sides, by a certificate after local searches.

    ``inner`` is attained by ``extremal_model``, the best checked model the
    searches found; ``value`` bounds the support of the whole set, given
    the curvature bound it rests on, and is the least of the bounds
    worked out at the searches' models and multipliers. ``converged`` says
    the bracket closed: the two are within the tolerance asked, the claim
    was not contradicted, and on an estimated claim searches from several
    starts agreed. ``certificate`` is the data multiplier the least bound
    was worked out with.

    The bracket closes when the prior's multiplier at a search's answer is
    at least the curvature bound at its data multiplier and the search
    reached stationarity: the answer is then the global maximizer.
    """

    prior_multiplier: float = float("nan")
    """``μ``: the constraint set's multiplier at the model the bound was
    worked out at, with the stationarity ``T* q == F'(m)* λ + μ (m − m_0)``,
    or not a number where the search gave none."""
    curvature: float = float("nan")
    """``κ(λ)`` at that search's own data multiplier, which ``μ`` is
    compared with: the bracket closes when ``μ >= κ(λ)``."""
    scale: float = 1.0
    """The factor the search's data multiplier was scaled by to lower the
    bound; ``certificate`` is the scaled multiplier."""
    searches: int = 0
    """How many local searches the bracket rests on, counting once those
    that began from one start, and a result given twice."""

    def __repr__(self) -> str:
        return (
            f"OptimalitySupportResult(value={self.value:.6g}, inner={self.inner:.6g}, "
            f"prior_multiplier={self.prior_multiplier:.4g}, "
            f"curvature={self.curvature:.4g}, certified={self.certified}, "
            f"refuted={self.refuted}, converged={self.converged})"
        )


@dataclass(frozen=True)
class ConvexifiedSupportResult(OptimalitySupportResult):
    """The support of a nonlinear feasible set from both sides, by local searches and a dual convexified over the constraint set.

    As :class:`OptimalitySupportResult`, with ``value`` the least bound
    met: over the searches' own certificates, and over every data
    multiplier and model the minimization of the convexified dual worked a
    bound out at. Each of those is an outer value in its own right, so
    ``value`` does not rest on the minimization having finished, nor on
    the concave maximizations inside it. ``certificate`` is the data
    multiplier of the least bound.

    Where the searches' certificates closed the bracket the minimization is
    not run: ``iterations`` is zero and the result is the certificate's.
    ``prior_multiplier``, ``curvature`` and ``scale`` are the certificate's
    in either case, and say why it did or did not close.
    """

    iterations: int = 0
    """How many data multipliers the convexified dual was bounded at."""
    inner_iterations: int = 0
    """The steps the concave maximizations over the constraint set took, over all those multipliers."""
    dual_evaluations: int = 0
    """Evaluations of the forward operator in the minimization, which
    ``evaluations`` includes."""
    derivative_applications: int = 0
    """Applications of the adjoint of the forward operator's derivative in
    the minimization: one per step of a concave maximization."""
    hessian_applications: int = 0
    """Applications of the forward operator's second derivative in the
    minimization: those of the concave maximizations, and those a sampled
    curvature bound spent at each multiplier."""
    first_value: float = float("inf")
    """The bound before the minimization: the least of the searches' own,
    which it began from, or, in a result per search, that search's own."""
    dual_curvature: float = float("nan")
    """``κ(λ)`` at the multiplier of the least bound the minimization
    found, or not a number where it was not run."""
    upward_curvature: float = 0.0
    """The largest curvature upward that a concave maximization met in the
    function the curvature bound makes concave, as a share of the bound; zero where none was. More than rounding contradicts the curvature
    bound, and the result is then marked refuted."""

    def __repr__(self) -> str:
        return (
            f"ConvexifiedSupportResult(value={self.value:.6g}, inner={self.inner:.6g}, "
            f"iterations={self.iterations}, certified={self.certified}, "
            f"refuted={self.refuted}, converged={self.converged})"
        )


_MOST_SWEEPS = 2
"""The most sweeps of tightening a search over cells gives a cell before it is bounded."""

_SWEEP_TOLERANCE = 1e-6
"""The finest relative gap a search over cells asks of a tightening's solves."""

_PRICE_SHARE = 0.75
"""The share of a cell's gap the remainder's part in its bound must make up for the certificate to choose the split."""

_SPLIT_REACH = 0.25
"""How far from a slab's middle a cell may be cut, as a fraction of its half-width."""


class BranchAndPrune:
    """The support of a nonlinear feasible set from both sides, by splitting cells.

    The constraint set is covered by cells, each the set cut by slabs along
    the directions the forward operator curves in. A cell's outer value is
    the support of the linearized problem on it with the noise set grown by
    the cell's remainder set, so the largest over a cover bounds the whole
    set; a checked model gives a value from inside. The search starts from
    one cell as wide as the constraint set and repeatedly takes the cell
    with the largest outer value, runs a local search kept in it unless it
    already holds the best model found, and splits it in two. A cell is
    dropped when the linearized problem on it has no feasible model, or
    when its outer value is no larger than a value already attained. It
    stops when the largest outer value is within the tolerance of the best
    attained one, or at its budget of cells, and returns the bracket either
    way.

    **Tightening.** Before a cell is bounded its slabs can be cut back to
    what its feasible models reach
    (:meth:`NonlinearFeasiblePropertySet.tightened_cell`): where the data
    pin a direction, that does at once what halving the slab would take
    many cells to do. In a support query only the models that could beat
    the best value attained matter, and the tightening keeps only those,
    the property along the direction entering it as one more datum held at
    or above that value. A sweep over ``k`` slabs costs ``2 k`` support
    solves, as many as ``k`` splits, each of which bounds two halves and
    halves one slab. So a sweep pays for itself when it narrows the slabs
    as much as ``k`` halvings would, to half on average as a geometric
    mean, or shows the cell holds nothing. By default the first cell is
    swept, and swept a second time if the first sweep paid, before it is
    bounded; a cell cut from another is swept so when the last sweep
    among the cells it descends from paid, or when the splits made since
    that sweep have cost as many solves as a sweep, ``k`` of them. A cell
    is bounded after two sweeps at most, since a bound may close the
    search, which no further sweep would pay for.

    **Splitting.** The bound of a cell has the term ``h_Z(−λ)``, the
    remainder set's support at the part ``λ`` of the cell's dual
    certificate in the data space: the remainder's part in the bound.
    Where that part makes up three quarters or more of the gap between the
    bound and the value attained, the cell is split along the slab whose
    halving, with ``λ`` held, lowers it most, which needs no further solve,
    at the offset of the outer set's extremal model along the slab, kept
    within the middle quarter of the slab so that neither part is a
    sliver. Where it does not, the bound is held up by what the
    certificate puts no weight on, such as a datum whose remainder is too
    wide to bound anything until a slab is narrowed, and the cell is cut
    at the middle of the slab whose halving shrinks the remainder set
    most; so it is where the cell has no certificate.

    **Parallel work.** ``n_jobs`` workers bound the two halves of a split
    side by side, run the support solves of a tightening sweep of the
    first cell, and run the local searches and bound the halves of the
    ``batch`` cells taken from the top together. Every cell is bounded on
    what was known when it was cut, so the result does not depend on
    ``n_jobs``, only the time it takes. It does depend on ``batch``, which
    changes the order cells are taken in.

    The outer value is as good as the remainder claim, and the result says
    whether that was certified. A checked model beyond the outer value, or
    one whose remainder lies outside its cell's claimed set, contradicts
    the claim. Where the bound can be enlarged, which an estimate from
    samples can (:meth:`RemainderBound.including`), those models are taken
    in and the search is run again from the best model found, every cell
    bounded afresh on the larger claim, until no checked model contradicts
    it; the result counts the repairs and carries the claim it ends on.
    Otherwise, or when the repairs run out, the result is marked refuted,
    and is not reported converged wherever its two values stand: an outer
    value on a claim shown false bounds nothing.

    A cell is linearized about its center. Where the forward operator
    cannot be evaluated there, or returns a value that is not finite, it is
    linearized about another model of the cell, the best checked model if
    the cell holds it or the constraint set's center clipped to the cell's
    slabs, on the cell widened along its slabs to be centered there, which
    holds the cell. Where no such model evaluates either, the cell keeps
    the outer value of the cell it was cut from, which holds it, or its own
    reach along the direction where that is smaller, and is split in its
    turn: a cell is dropped only on a proof, so the cells left standing
    always cover every feasible model the claim allows that can reach the
    value attained. A cell whose claimed remainder set is not finite, as a
    claimed range that overflows over a wide cell gives, is treated the
    same way: the claim says nothing of it, it is neither tightened nor
    bounded by its data, and it is split along the slab whose halving
    leaves the smallest finite set.

    A cell's dual starts from its parent's certificate. A start of that
    kind can stall a bundle method at a point that is not the minimum,
    where a kink of the cost hides the descent, and the cell then keeps its
    parent's value however small it is; a cell whose value is no smaller
    than its parent's is solved again from the origin.

    The number of cells needed grows exponentially with the number of
    directions that are both curved enough to need narrow slabs and left
    wide by the data, so the method is for problems where those are few.
    """

    name = "branch"

    def __init__(
        self,
        remainder: RemainderBound,
        /,
        *,
        directions: Sequence[Any] | None = None,
        rtol: float = 1e-3,
        max_cells: int = 200,
        tighten: int | str = "auto",
        search: "LocalSearch | None" = None,
        max_repairs: int = 4,
        batch: int = 1,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            remainder: the claim about the forward operator over a cell.
            directions: the model-space directions to cut slabs along; the
                remainder bound's own, where it names them, if omitted. A
                largest independent subset is used, and a direction whose
                slab the remainder set does not depend on is left out.
            rtol: the gap between the outer and the inner value at which
                the search stops, relative to the constraint set's width
                along the direction.
            max_cells: the budget of cells to bound.
            tighten: which cells to tighten before they are bounded, by
                sweeps of
                :meth:`NonlinearFeasiblePropertySet.tightened_cell`.
                ``"auto"``, the default: the first cell, and the cells the
                count of support solves says it pays on, as above.
                ``"root"``: the first cell alone, swept as under
                ``"auto"``. A number: as many sweeps for every cell, each
                after the first only if the one before narrowed a slab by
                a twentieth; zero for no tightening.
            search: the local search run in a cell for the inner value; the
                default :class:`LocalSearch` if omitted.
            max_repairs: how many times at most to enlarge a remainder
                claim that checked models contradict and search again;
                zero to report such a claim refuted as it stands.
            batch: how many cells to take from the top at once in a support
                query, searched in and split side by side; one by default,
                a best-first search. A larger batch keeps more workers busy,
                and may split cells a best-first search would have pruned.
            n_jobs: worker processes for the work on cells that does not
                depend on other cells; see above. Serial by default.

        Raises:
            ValueError: if no directions are given and the remainder bound
                names none, ``tighten`` is neither a number of sweeps nor
                ``"auto"`` or ``"root"``, or ``batch`` is below one.
        """
        if directions is None:
            directions = remainder.slab_directions()
        if directions is None:
            raise ValueError(
                "The remainder bound names no directions to cut slabs along; "
                "pass directions=."
            )
        if isinstance(tighten, str):
            if tighten not in ("auto", "root"):
                raise ValueError(
                    'tighten is "auto", "root" or a number of sweeps, got '
                    f"{tighten!r}."
                )
        else:
            tighten = int(tighten)
            if tighten < 0:
                raise ValueError("The number of sweeps must not be negative.")
        if int(batch) < 1:
            raise ValueError("A batch is one cell or more.")
        self._remainder = remainder
        self._directions = tuple(directions)
        self._rtol = float(rtol)
        self._max_cells = int(max_cells)
        self._tighten = tighten
        self._search = search
        self._max_repairs = int(max_repairs)
        self._batch = int(batch)
        self._n_jobs = n_jobs

    @property
    def remainder(self) -> RemainderBound:
        """The claim about the forward operator over a cell."""
        return self._remainder

    def root(self, feasible: "NonlinearFeasiblePropertySet", /) -> Cell:
        """The first cell: the constraint set, with a slab as wide as its reach along each direction.

        Args:
            feasible: the set.

        Returns:
            The cell, about the constraint set's center, cut along the
            directions the remainder set depends on.

        Raises:
            TypeError: if the constraint set has no support function to
                read its reach from.
            ValueError: if the constraint set is unbounded along a
                direction.
        """
        return self._root(feasible, _PerCell(self._remainder))

    def _root(
        self, feasible: "NonlinearFeasiblePropertySet", claims: RemainderBound
    ) -> Cell:
        space = feasible.model_space
        center = feasible._default_start()
        chosen = _independent(space, self._directions)
        widths = [feasible._half_reach(direction, center) for direction in chosen]
        cell = feasible.cell(center, directions=chosen, half_widths=widths)
        # A slab the remainder set does not narrow with is not worth its
        # row in every cell's problem. Where the set is not finite over the
        # whole constraint set, nothing is told of any slab and each is
        # kept.
        try:
            base = _extent(claims.remainder_set(cell))
            keep = []
            for index in range(len(chosen)):
                if not np.isfinite(base):
                    keep.append(index)
                    continue
                thin = np.array(widths, dtype=float)
                thin[index] *= 1e-3
                trial = feasible.cell(center, directions=chosen, half_widths=thin)
                if _extent(claims.remainder_set(trial)) < base * (1.0 - 1e-12):
                    keep.append(index)
        except EvaluationError:
            # A claim that evaluates the operator where it cannot be: every
            # slab is kept.
            keep = list(range(len(chosen)))
        if len(keep) == len(chosen):
            return cell
        return feasible.cell(
            center,
            directions=[chosen[index] for index in keep],
            half_widths=[widths[index] for index in keep],
        )

    def _sweeps(self, count: int, lineage: tuple[bool, int] | None) -> tuple[int, str]:
        """How many sweeps of tightening a cell of ``count`` slabs gets, and what ends them early.

        ``lineage`` is None for the first cell. For a cell cut from another
        it is that cell's: whether the last sweep among the cells it
        descends from paid, and how many splits have been made since.
        """
        tighten = self._tighten
        if count == 0:
            return 0, "pays"
        if not isinstance(tighten, str):
            return tighten, "narrows"
        if lineage is None:
            return _MOST_SWEEPS, "pays"
        paid, since = lineage
        if tighten == "auto" and (paid or since + 1 >= count):
            return _MOST_SWEEPS, "pays"
        return 0, "pays"

    @staticmethod
    def _halves(
        claims: "_PerCell", about: Cell, halves: list[ConvexSet] | None
    ) -> list[ConvexSet]:
        """The remainder sets of a cell with each slab halved, as given or worked out."""
        if halves is not None:
            return halves
        return [
            claims.remainder_set(about._halved(index))
            for index in range(len(about.directions))
        ]

    def _split_index(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        cell: Cell,
        root: Cell,
        claims: "_PerCell",
        *,
        about: Cell | None = None,
        claimed: ConvexSet | None = None,
        halves: list[ConvexSet] | None = None,
    ) -> int:
        """The slab whose halving shrinks the remainder set most; the relatively widest on a tie.

        The sets are those of ``about``, a cell that holds this one and was
        linearized in its place, where they are known; the cell's own
        otherwise. Where the cell's set is not finite, the slab whose
        halving leaves the smallest finite set, and the relatively widest
        where none does.
        """
        relatively = int(np.argmax(cell.half_widths / root.half_widths))
        about = cell if about is None else about
        try:
            if claimed is None:
                claimed = claims.remainder_set(about)
                halves = claims.halved_sets(about)
            base = _extent(claimed)
            extents = np.array(
                [_extent(half) for half in self._halves(claims, about, halves)]
            )
        except EvaluationError:
            return relatively
        finite = np.isfinite(extents)
        if not np.isfinite(base):
            if finite.any():
                return int(np.argmin(np.where(finite, extents, np.inf)))
            return relatively
        gains = np.where(finite, base - extents, -np.inf)
        if gains.max() > 1e-12 * base:
            return int(np.argmax(gains))
        return relatively

    def _split(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        entry: dict[str, Any],
        root: Cell,
        claims: "_PerCell",
        attained: float,
    ) -> tuple[int, float]:
        """The slab to split a bounded cell along, and the offset from its center to cut at.

        The remainder's part in the cell's bound, at its certificate, is
        ``h_Z(−λ)``; what halving a slab takes from it, at that ``λ``, comes
        off the bound as far as the linearization is unchanged, with no
        further solve. Where that part makes up at least three quarters of
        the gap between the bound and the value attained, the slab whose
        halving lowers it most is cut, at the offset of the outer set's
        extremal model kept within the slab's middle quarter. Where it makes
        up less, what holds the bound up is what the certificate puts no
        weight on: a datum whose remainder is so wide that it bounds
        nothing, which halving a slab can bring into play, or the
        linearization itself. The cell is then cut at the middle of the
        slab whose halving shrinks the remainder set most, as it is where
        there is no certificate.
        """
        cell, about = entry["cell"], entry["about"]
        multiplier, claimed = entry["multiplier"], entry["claimed"]
        if multiplier is None or claimed is None:
            return self._split_index(feasible, cell, root, claims), 0.0
        halves = self._halves(claims, about, entry["halves"])
        negated = feasible.data_space.negative(multiplier)
        price = float(claimed.support_function()(negated))
        gap = entry["value"] - attained
        if not price >= _PRICE_SHARE * gap:
            index = self._split_index(
                feasible,
                cell,
                root,
                claims,
                about=about,
                claimed=claimed,
                halves=halves,
            )
            return index, 0.0
        removed = np.array(
            [price - float(half.support_function()(negated)) for half in halves]
        )
        if not (removed.max() > 0.0 and removed.max() > 1e-12 * abs(price)):
            index = self._split_index(
                feasible,
                cell,
                root,
                claims,
                about=about,
                claimed=claimed,
                halves=halves,
            )
            return index, 0.0
        index = int(np.argmax(removed))
        offset = 0.0
        if entry["extremal"] is not None:
            offset = float(cell.offsets(entry["extremal"])[index])
        reach = _SPLIT_REACH * float(cell.half_widths[index])
        return index, float(np.clip(offset, -reach, reach))

    @staticmethod
    def _parts(
        feasible: "NonlinearFeasiblePropertySet", cell: Cell, index: int, offset: float
    ) -> list[Cell]:
        """The two cells a cell is cut into, across one slab at an offset from its center."""
        width = float(cell.half_widths[index])
        parts = []
        for low, high in ((-width, offset), (offset, width)):
            offsets = np.zeros(len(cell.directions))
            offsets[index] = 0.5 * (low + high)
            widths = cell.half_widths.copy()
            widths[index] = 0.5 * (high - low)
            parts.append(
                feasible.cell(
                    cell.point(offsets), directions=cell.directions, half_widths=widths
                )
            )
        return parts

    @staticmethod
    def _linearized(
        feasible: "NonlinearFeasiblePropertySet", cell: Cell, best: Any
    ) -> tuple[Cell, Linearization | None]:
        """A cell that holds the given one and the operator linearized about its center.

        The cell itself where the operator evaluates at its center.
        Otherwise the first of the best checked model, where the cell holds
        it, and the constraint set's center clipped to the cell's slabs at
        which the operator evaluates becomes the center, the slabs widened
        by its offsets so that the new cell holds the old. None for the
        linearization where neither evaluates.
        """
        forward = feasible._evaluated
        try:
            return cell, forward.at(cell.center)
        except EvaluationError:
            pass
        candidates = []
        if best is not None and cell.contains(best, rtol=0.0):
            candidates.append(best)
        middle = cell.offsets(feasible._default_start())
        widths = cell.half_widths
        candidates.append(cell.point(np.clip(middle, -widths, widths)))
        for model in candidates:
            try:
                linearization = forward.at(model)
            except EvaluationError:
                continue
            widened = feasible.cell(
                model,
                directions=cell.directions,
                half_widths=widths + np.abs(cell.offsets(model)),
            )
            return widened, linearization
        return cell, None

    def _claims_for(self, job: dict[str, Any]) -> "_PerCell":
        """The claim for one cell's work, holding the cell's set where it was already found."""
        claims = _PerCell(self._remainder)
        known = job["known"]
        if known is not None:
            claims._sets[id(job["cell"])] = known
        return claims

    def _tighten_job(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        job: dict[str, Any],
        claims: "_PerCell",
        incumbent: tuple[Any, float] | None,
        dual_tolerance: float,
        outcome: dict[str, Any],
    ) -> tuple[Cell | None, tuple[bool, int]]:
        """A job's cell tightened as its plan says, and the lineage it passes on."""
        cell, lineage = job["cell"], job["lineage"]
        if not job["sweeps"]:
            if lineage is None:
                return cell, (False, 0)
            paid, since = lineage
            return cell, (paid, since + 1)
        narrowed, paid, _, spent = feasible._tightened(
            cell,
            claims,
            sweeps=job["sweeps"],
            # A slab cut back a little less than it might be costs nothing
            # in soundness, and the solves need not be finer than this.
            rtol=max(dual_tolerance, _SWEEP_TOLERANCE),
            incumbent=incumbent,
            n_jobs=self._n_jobs,
            until=job["until"],
        )
        outcome["evaluations"] += spent
        return narrowed, (paid, 0)

    def _assess(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        job: dict[str, Any],
        dual_tolerance: float,
    ) -> dict[str, Any]:
        """Tighten a cell and bound it: the work on one cell that needs nothing of the others.

        Done on what was known when the cell was cut: ``job["best"]`` and
        ``job["attained"]``, the best checked model and its value then.
        """
        space = feasible.model_space
        ball = feasible._noise_ball()
        pulled = feasible.property_operator.adjoint(direction)
        claims = self._claims_for(job)
        attained, cap = job["attained"], job["cap"]
        outcome: dict[str, Any] = {
            "evaluations": 0,
            "unconverged": 0,
            "status": "bounded",
        }
        incumbent = None if attained == float("-inf") else (direction, attained)
        cell, lineage = self._tighten_job(
            feasible, job, claims, incumbent, dual_tolerance, outcome
        )
        if cell is None:
            # No feasible model, or with the cut none that reaches the value
            # attained.
            outcome["status"] = "beaten" if incumbent is not None else "empty"
            outcome["evaluations"] += claims.evaluations
            return outcome

        def solve(linear: FeasiblePropertySet, start: Any) -> SupportResult:
            """A cell's dual, from a start.

            A short run first: a cell with no feasible model, or none worth
            having, shows itself in a few steps, by a certificate of
            emptiness or a value below the one attained, and any certificate
            bounds. Only a cell still in play is run out.
            """
            result = linear.support_result(
                direction,
                via=Dual(tolerance=dual_tolerance, max_iterations=40, start=start),
            )
            outcome["evaluations"] += int(result.evaluations)
            if not result.converged and result.value > attained:
                result = linear.support_result(
                    direction,
                    via=Dual(tolerance=dual_tolerance, start=result.certificate),
                )
                outcome["evaluations"] += int(result.evaluations)
            return result

        about, linearization = self._linearized(feasible, cell, job["best"])
        claimed, halves = None, None
        if linearization is not None:
            claimed, halves, _ = claims._remainder_sets_and_cost(about)
            if not _bounds_something(claimed):
                # The claim says nothing of the cell, which stands as one
                # the operator could not be linearized on.
                about, linearization, claimed, halves = cell, None, None, None
        entry: dict[str, Any] = {
            "cell": cell,
            "about": about,
            "lineage": lineage,
            "rows": None,
            "certificate": None,
            "multiplier": None,
            "extremal": None,
            "linearization": None,
            "claimed": None,
            "halves": None,
        }
        result = None
        if linearization is not None:
            linearization = feasible._held(linearization)
            rows = feasible._active_slabs(about)
            # A parent's certificate starts its halves, where they have
            # the same rows and so the same space of certificates.
            warm = job["warm"][0] if job["warm"] and job["warm"][1] == rows else None
            linear = feasible._cell_set(about, linearization, _grown(ball, claimed))
            try:
                result = solve(linear, warm)
                if warm is not None and result.value >= cap:
                    # A start at the parent's certificate can stall where a
                    # kink hides the descent; the origin is tried as well.
                    cold = solve(linear, linear.structure.data_space.zero())
                    if cold.value < result.value:
                        result = cold
            except _Unbounded:
                outcome["status"] = "empty"
                outcome["evaluations"] += claims.evaluations
                return outcome
            except _OVERFLOWED:
                result = None
            if result is not None and np.isnan(result.value):
                result = None
        if result is None:
            # No model of the cell evaluates, or the remainder set claimed
            # over it is not finite, or is too large for a bound to be
            # worked out with. The cell it was cut from holds it, and that
            # cell's value bounds it; so does the cell's own reach along
            # the direction, data or none.
            along = float(space.inner_product(pulled, cell.center))
            entry["about"] = cell
            entry["value"] = min(cap, along + cell.half_width(pulled))
        else:
            # A dual that stopped at its budget still certifies its value,
            # by weak duality; it is only a looser bound than it might be.
            outcome["unconverged"] = 0 if result.converged else 1
            certificate = result.certificate
            entry.update(
                rows=rows,
                value=float(result.value),
                certificate=certificate,
                # The slab rows, where there are any, follow the data in the
                # certificate.
                multiplier=certificate[0] if rows else certificate,
                extremal=result.extremal_model,
                linearization=linearization,
                claimed=claimed,
                halves=halves,
            )
        outcome["entry"] = entry
        outcome["evaluations"] += claims.evaluations
        return outcome

    def support(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
        /,
    ) -> BranchSupportResult:
        """The support in a direction, from both sides.

        Args:
            feasible: the set, whose noise set must be a ball.
            direction: the direction in the property space.
            start: a model to run the first local search from, or None for
                the set's fitting model, where a search finds one.

        Returns:
            The bracket, the cells examined, and the bracket's history:
            those of the last search, where a contradicted claim was
            repaired and the search run again, with the evaluations and
            the local searches of them all.

        Raises:
            TypeError: if the noise set is not a ball, or the constraint
                set has no support function.
            ValueError: if the property operator's adjoint annihilates the
                direction, or the constraint set is unbounded along a slab
                direction.
        """
        return self._support(feasible, direction, start)

    def _support(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
        /,
        *,
        cap: float = float("inf"),
        incumbent: Any = None,
        contradicted: bool = False,
        against: Sequence[Any] = (),
    ) -> BranchSupportResult:
        """:meth:`support`, with what was found before it: an outer value, a checked model, a contradiction.

        ``cap`` bounds the support of the whole set on the same claim, as a
        certificate of global optimality's outer value does, and caps the
        first cell's value; it is dropped when the claim is enlarged, which
        it rests on as it stood. ``incumbent``, a checked model, stands in
        for the first local search.

        ``contradicted`` says the claim was already shown false, and
        ``against`` holds the models that showed it, where there are any.
        A claim that can take them in is enlarged before the first cell is
        bounded, which counts as a repair, and no cap is kept. Where it
        cannot, or there is no model to take in, the search runs on the
        claim as it stands, for the value it attains, and its result is
        marked refuted and not converged.
        """
        method, repairs, evaluations, searches = self, 0, 0, 0
        standing = False
        if contradicted:
            cap = float("inf")
            enlarged = None
            if against and self._max_repairs > 0:
                try:
                    enlarged = _enlarged(self._remainder, against)
                except EvaluationError:
                    enlarged = None
            if enlarged is None:
                standing = True
            else:
                method = copy.copy(self)
                method._remainder = enlarged
                repairs = 1
        first = True
        while True:
            result, found = method._bracket(
                feasible,
                direction,
                start,
                cap=cap if first else float("inf"),
                incumbent=incumbent if first else None,
            )
            first = False
            evaluations += int(result.evaluations)
            searches += int(result.searches)
            if not found or repairs >= self._max_repairs:
                break
            enlarged = _enlarged(method._remainder, found)
            if enlarged is None:
                break
            method = copy.copy(method)
            method._remainder = enlarged
            repairs += 1
            if result.extremal_model is not None:
                start = result.extremal_model
        message = result.message
        if repairs:
            message += (
                f"; the remainder claim was enlarged {repairs} time(s) to hold "
                "the models that contradicted it"
            )
        if standing:
            message = (
                "the remainder claim was contradicted before the search over "
                "cells, and could not be enlarged to hold what contradicted "
                "it, so the outer value bounds nothing; the search over cells "
                f"ended with: {message}"
            )
        return replace(
            result,
            converged=bool(result.converged and not standing),
            refuted=bool(result.refuted or standing),
            evaluations=evaluations,
            searches=searches,
            message=message,
            repairs=repairs,
            remainder=method._remainder,
        )

    def _bracket(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
        *,
        cap: float = float("inf"),
        incumbent: Any = None,
    ) -> tuple[BranchSupportResult, list[Any]]:
        """One search over cells on the claim as it stands, and the checked models that contradict it."""
        space, data_space = feasible.model_space, feasible.data_space
        forward, prior, noise = (
            feasible._evaluated,
            feasible.prior,
            feasible.noise,
        )
        feasible._noise_ball()
        pulled = feasible.property_operator.adjoint(direction)
        if space.norm(pulled) == 0.0:
            raise ValueError("The direction is annihilated by the property operator.")
        reach = feasible._reach(pulled)
        search = self._search or LocalSearch()
        claims = _PerCell(self._remainder)
        # Any certificate bounds, so a cell's dual is solved only as far as
        # the gap asked of the whole search makes worth while.
        dual_tolerance = max(1e-10, 1e-2 * self._rtol)
        best, attained, refuted = None, float("-inf"), False
        evaluations, searches, unconverged = 0, 0, 0
        against: list[Any] = []

        def offer(model: Any, entry: dict[str, Any] | None) -> None:
            """Check a model, test the claim on it where it lies in a cell, and keep it if it is the best."""
            nonlocal best, attained, refuted, evaluations
            if model is None or not prior.contains(model, rtol=0.0):
                return
            try:
                predicted = forward(model)
            except EvaluationError:
                return
            evaluations += 1
            if (
                entry is not None
                and entry["linearization"] is not None
                and entry["cell"].contains(model, rtol=0.0)
            ):
                if _departs(
                    forward, entry["linearization"], entry["claimed"], model, predicted
                ):
                    refuted = True
                    against.append(model)
            along = float(space.inner_product(pulled, model))
            fits = noise.contains(
                data_space.subtract(feasible.data, predicted), rtol=0.0
            )
            if fits and along > attained:
                best, attained = model, along

        if incumbent is not None:
            offer(incumbent, None)
        else:
            origin = start
            if origin is None:
                fitting = feasible.fitting_result().fitting_model
                if fitting is not None and prior.contains(fitting, rtol=0.0):
                    origin = fitting
            if origin is not None:
                first = search.support(feasible, direction, origin)
                evaluations += int(first.evaluations)
                searches += 1
                offer(first.extremal_model, None)

        root = self._root(feasible, claims)
        records: list[list[Any]] = []
        heap: list[tuple[float, int, int, dict[str, Any]]] = []
        history: list[tuple[int, float, float]] = []
        pruned = float("-inf")

        def job_for(
            cell: Cell, parent: dict[str, Any] | None, cap: float
        ) -> dict[str, Any]:
            """What a cell is bounded on: its parent's lineage and certificate, and the best model so far."""
            lineage = None if parent is None else parent["lineage"]
            sweeps, until = self._sweeps(len(cell.directions), lineage)
            known = claims._sets.get(id(cell))
            return {
                "cell": cell,
                "cap": cap,
                "lineage": lineage,
                "sweeps": sweeps,
                "until": until,
                "warm": None
                if parent is None
                else (parent["certificate"], parent["rows"]),
                "best": best,
                "attained": attained,
                "known": known if known is not None and known[0] is cell else None,
            }

        def assess(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return parallel_map(
                lambda job: self._assess(feasible, direction, job, dual_tolerance),
                jobs,
                n_jobs=self._n_jobs,
            )

        def file(job: dict[str, Any], outcome: dict[str, Any]) -> None:
            """File a bounded cell as empty, pruned or live."""
            nonlocal pruned, evaluations, unconverged
            evaluations += int(outcome["evaluations"])
            unconverged += int(outcome["unconverged"])
            if outcome["status"] == "empty":
                records.append([job["cell"], float("-inf"), "empty"])
                return
            if outcome["status"] == "beaten":
                # Nothing in the cell reaches the value attained when it
                # was cut, which bounds it.
                pruned = max(pruned, job["attained"])
                records.append([job["cell"], job["attained"], "pruned"])
                return
            entry = outcome["entry"]
            # A half is linearized about its own center, so its bound is
            # not nested in its parent's; both hold, and the smaller is kept.
            entry["value"] = min(entry["value"], job["cap"])
            offer(entry["extremal"], entry)
            cell = entry["cell"]
            if entry["value"] <= attained:
                pruned = max(pruned, entry["value"])
                records.append([cell, entry["value"], "pruned"])
                return
            records.append([cell, entry["value"], "live"])
            heapq.heappush(
                heap, (-entry["value"], len(records), len(records) - 1, entry)
            )

        first_job = job_for(root, None, float(cap))
        file(first_job, assess([first_job])[0])
        converged = False
        message = "the budget of cells was reached"
        while True:
            if not heap:
                converged, message = True, "every cell was shown empty or pruned"
                break
            upper = max(-heap[0][0], pruned)
            if upper - attained <= self._rtol * reach:
                converged, message = True, "the outer and inner values met"
                break
            if len(records) + 2 > self._max_cells:
                break
            taken = []
            while (
                heap
                and len(taken) < self._batch
                and len(records) + 2 * (len(taken) + 1) <= self._max_cells
            ):
                taken.append(heapq.heappop(heap))
            # The cells with the most to offer: look in each for a better
            # model, unless the best one so far is already its own.
            looked, looks = [], []
            for _, _, _, entry in taken:
                cell = entry["cell"]
                if best is None or not cell.contains(best):
                    origin = entry["extremal"]
                    if origin is None or not cell.contains(origin):
                        origin = cell.center
                    looked.append(entry)
                    looks.append((cell, origin))
            found = parallel_map(
                lambda look: search.support(feasible, direction, look[1], cell=look[0]),
                looks,
                n_jobs=self._n_jobs,
            )
            for entry, result in zip(looked, found):
                evaluations += int(result.evaluations)
                searches += 1
                offer(result.extremal_model, entry)
            splits, stalled = [], False
            for _, _, index, entry in taken:
                cell = entry["cell"]
                if entry["value"] <= attained:
                    pruned = max(pruned, entry["value"])
                    records[index][2] = "pruned"
                    continue
                if not cell.directions:
                    heapq.heappush(heap, (-entry["value"], index, index, entry))
                    stalled = True
                    continue
                split, offset = self._split(feasible, entry, root, claims, attained)
                records[index][2] = "split"
                splits.append(
                    [
                        job_for(part, entry, entry["value"])
                        for part in self._parts(feasible, cell, split, offset)
                    ]
                )
            outcomes = assess([job for jobs in splits for job in jobs])
            for position, jobs in enumerate(splits):
                for job, outcome in zip(
                    jobs, outcomes[2 * position : 2 * position + 2]
                ):
                    file(job, outcome)
                history.append(
                    (
                        len(records),
                        max([pruned] + [-item[0] for item in heap]),
                        attained,
                    )
                )
            if stalled:
                message = "the cell has no slabs to split"
                break

        value = max([pruned] + [-item[0] for item in heap])
        if attained > value + 1e-9 * reach:
            # A checked model beyond the outer value: the claim is false.
            refuted = True
            against.append(best)
        if unconverged:
            message += (
                f"; {unconverged} cell bounds are from dual solves stopped at "
                "their budget, which bound all the same"
            )
        if np.isfinite(cap):
            message += (
                f"; the first cell's value was held at or below {cap:.6g}, an "
                "outer value already found on the same claim"
            )
        if refuted:
            # A bracket on a claim shown false has not closed, wherever its
            # two values stand.
            converged = False
            message = (
                "a checked model contradicts the remainder claim, so the "
                "outer value bounds nothing; the search over cells ended "
                f"with: {message}"
            )
        result = BranchSupportResult(
            value=float(value),
            inner=attained,
            converged=bool(converged),
            algorithm=self.name,
            evaluations=evaluations + claims.evaluations,
            certificate=heap[0][3]["certificate"] if heap else None,
            extremal_model=best,
            message=message,
            certified=feasible._certifies(self._remainder),
            refuted=refuted,
            cells=tuple(CellRecord(*record) for record in records),
            history=tuple(history),
            searches=searches,
        )
        return result, against

    def _assess_membership(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        value: Any,
        job: dict[str, Any],
        dual_tolerance: float,
    ) -> dict[str, Any]:
        """Tighten a cell and decide whether its linearized problem holds a model with the property.

        The tightening has no cut by an attained value: membership needs
        every feasible model with the property, however it compares.

        A cell none of whose models the operator evaluates at has no
        remainder set, and is shown to hold none only where the value lies
        beyond the cell's own reach along a property row. So is a cell
        whose claimed remainder set is not finite.
        """
        space, property_space = feasible.model_space, feasible.domain
        ball = feasible._noise_ball()
        claims = self._claims_for(job)
        outcome: dict[str, Any] = {"evaluations": 0, "status": "live"}
        cell, lineage = self._tighten_job(
            feasible, job, claims, None, dual_tolerance, outcome
        )
        if cell is None:
            outcome["status"] = "empty"
            outcome["evaluations"] += claims.evaluations
            return outcome
        outcome.update(
            cell=cell, about=cell, claimed=None, halves=None, lineage=lineage
        )
        about, linearization = self._linearized(feasible, cell, None)
        claimed, halves = None, None
        if linearization is not None:
            claimed, halves, _ = claims._remainder_sets_and_cost(about)
            if not _bounds_something(claimed):
                linearization = None
        if linearization is None:
            rows, _ = feasible._property_rows()
            beyond = any(
                abs(
                    float(
                        property_space.inner_product(
                            property_space.basis_vector(i), value
                        )
                    )
                    - float(space.inner_product(row, cell.center))
                )
                > cell.half_width(row)
                for i, row in enumerate(rows)
            )
            if beyond:
                outcome["status"] = "empty"
            outcome["evaluations"] += claims.evaluations
            return outcome
        outcome.update(about=about, claimed=claimed, halves=halves)
        linear = feasible._cell_set(
            about, feasible._held(linearization), _grown(ball, claimed), pin=value
        )
        for budget in (40, 300):
            try:
                result = linear.feasibility_result(
                    via=Dual(tolerance=dual_tolerance, max_iterations=budget)
                )
            except _OVERFLOWED:
                # Nothing shown of the cell, which stays in play.
                break
            outcome["evaluations"] += int(result.evaluations)
            if result.level == float("inf"):
                outcome["status"] = "empty"
                break
            if result.converged:
                break
        outcome["evaluations"] += claims.evaluations
        return outcome

    def inclusion(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        value: Any,
        start: Any,
        /,
    ) -> BranchInclusionResult:
        """Whether a property value is in the set: a model that has it, or a cover that excludes it.

        A local search looks for a fitting model with the property, first
        from ``start`` and then in each cell taken up whose remainder set
        is smaller than the noise set. A cell is dropped
        when the linearized problem on it, with the noise set grown by the
        remainder set and the property held at the value, has no feasible
        model; a cell that cannot be dropped is split, at the middle of
        the slab whose halving shrinks its remainder set most. The value is
        proved inside by a model, and outside when no cell is left. Cells
        are tightened as for :meth:`support`, without the cut by an
        attained value, and ``n_jobs`` workers handle the two halves of a
        split side by side; ``batch`` is not used.

        Args:
            feasible: the set, whose noise set must be a ball.
            value: the property value.
            start: a model to run the first local search from, or None for
                the set's fitting model, where a search finds one.

        Returns:
            The verdict, with the model or the cells behind it.

        Raises:
            TypeError: if the noise set is not a ball, the constraint set
                has no support function, or the property space has no
                coordinate map.
        """
        _require_property_coordinates(feasible.domain, "Membership")
        prior = feasible.prior
        ball = feasible._noise_ball()
        search = self._search or LocalSearch()
        claims = _PerCell(self._remainder)
        dual_tolerance = max(1e-10, 1e-2 * self._rtol)
        evaluations, searches = 0, 0
        records: list[list[Any]] = []

        def finish(
            model: Any, level: float, excluded: bool, message: str
        ) -> BranchInclusionResult:
            return BranchInclusionResult(
                level=level,
                lower_bound=float("inf") if excluded else float("-inf"),
                converged=bool(model is not None or excluded),
                algorithm=self.name,
                evaluations=evaluations + claims.evaluations,
                fitting_model=model,
                message=message,
                certified=feasible._certifies(self._remainder),
                cells=tuple(CellRecord(*record) for record in records),
                searches=searches,
            )

        def look(origin: Any, cell: Cell | None) -> InclusionResult | None:
            """A local search for a model with the property; the result if it proves membership."""
            nonlocal evaluations, searches
            found = search.inclusion(feasible, value, origin, cell=cell)
            evaluations += int(found.evaluations)
            searches += 1
            if found.fitting_model is not None and found.level <= feasible.level:
                return found
            return None

        origin = start
        if origin is None:
            fitting = feasible.fitting_result().fitting_model
            if fitting is not None and prior.contains(fitting, rtol=0.0):
                origin = fitting
        if origin is not None:
            found = look(origin, None)
            if found is not None:
                return finish(
                    found.fitting_model, found.level, False, "a model has the property"
                )

        root = self._root(feasible, claims)
        heap: list[tuple[float, int, int, dict[str, Any]]] = []

        def job_for(cell: Cell, parent: dict[str, Any] | None) -> dict[str, Any]:
            lineage = None if parent is None else parent["lineage"]
            sweeps, until = self._sweeps(len(cell.directions), lineage)
            known = claims._sets.get(id(cell))
            return {
                "cell": cell,
                "lineage": lineage,
                "sweeps": sweeps,
                "until": until,
                "known": known if known is not None and known[0] is cell else None,
            }

        def assess(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return parallel_map(
                lambda job: self._assess_membership(
                    feasible, value, job, dual_tolerance
                ),
                jobs,
                n_jobs=self._n_jobs,
            )

        def file(job: dict[str, Any], outcome: dict[str, Any]) -> None:
            nonlocal evaluations
            evaluations += int(outcome["evaluations"])
            if outcome["status"] == "empty":
                records.append([job["cell"], float("-inf"), "empty"])
                return
            records.append([outcome["cell"], float("nan"), "live"])
            claimed = outcome["claimed"]
            extent = float("inf") if claimed is None else _extent(claimed)
            heapq.heappush(heap, (-extent, len(records), len(records) - 1, outcome))

        first_job = job_for(root, None)
        file(first_job, assess([first_job])[0])
        while heap and len(records) + 2 <= self._max_cells:
            _, _, index, outcome = heapq.heappop(heap)
            cell, claimed = outcome["cell"], outcome["claimed"]
            # A search in the cell is worth its cost once the remainder is
            # below the noise, where the linearized problem that could not
            # be shown empty is close to the real one.
            if claimed is not None and _shrunk(ball, claimed, 0.0) is not None:
                found = look(cell.center, cell)
                if found is not None:
                    return finish(
                        found.fitting_model,
                        found.level,
                        False,
                        "a model has the property",
                    )
            if not cell.directions:
                heapq.heappush(heap, (0.0, index, index, outcome))
                break
            split = self._split_index(
                feasible,
                cell,
                root,
                claims,
                about=outcome["about"],
                claimed=claimed,
                halves=outcome["halves"],
            )
            records[index][2] = "split"
            jobs = [
                job_for(part, outcome)
                for part in self._parts(feasible, cell, split, 0.0)
            ]
            for job, result in zip(jobs, assess(jobs)):
                file(job, result)
        if not heap:
            return finish(
                None,
                float("inf"),
                True,
                "no cell holds a fitting model with the property, given the "
                "remainder claim",
            )
        return finish(
            None,
            float("inf"),
            False,
            "the budget of cells was reached with the value neither found nor "
            "excluded",
        )

    def __repr__(self) -> str:
        return f"BranchAndPrune(rtol={self._rtol}, max_cells={self._max_cells})"


# --------------------------------------------------------------------- #
#                             Local search                               #
# --------------------------------------------------------------------- #


def _not_begun(refusal: EvaluationError | None, /) -> str:
    """What a search that could not begin says: the forward operator's
    refusal at the last place it was to begin, in the refusal's words."""
    message = (
        "the forward operator could not be evaluated where the search was to begin"
    )
    return message if refusal is None else f"{message}: {refusal}"


class LocalSearch:
    """Feasible models by constrained local optimization, holding tuning only.

    Each probe is a smooth constrained problem on the model space, solved by
    the method of multipliers
    (:class:`~pygeoinf.numerics.optimization.AugmentedLagrangian`) over an
    unconstrained optimizer: the two sets enter through their level
    functions, the noise set's composed with the residual ``d − F(m)``.
    Constraints are scaled by their levels, so the tolerances are relative
    and the same problem in other units stops at the same model.

    A method of multipliers stops within a tolerance of its constraints, on
    either side of them, and a model that misses the noise set by that much
    is not a model of the feasible set. So the search runs against both sets
    shrunk by ``margin``, a fraction of their levels larger than the
    tolerance, and its answer is then **checked**: the model is in the
    prior, and ``d − F(m)`` is in the noise set, by the sets' own membership
    tests at no tolerance. Only a model that passes is reported, and the
    best of the checked models met on the way is the answer, so a search
    that stalls still returns what it proved. The cost of the margin is an
    answer short of the local optimum by about that fraction.

    The answer is local. It depends on where the search starts, and a
    different start may reach a different part of the set.
    """

    name = "local"

    def __init__(
        self,
        /,
        *,
        optimizer: Optimizer | None = None,
        tolerance: float = 1e-6,
        margin: float = 1e-5,
        rtol: float = 1e-8,
        penalty: float = 10.0,
        max_iterations: int = 30,
    ) -> None:
        """
        Args:
            optimizer: the unconstrained method for the inner solves. L-BFGS
                with 500 iterations by default; a Newton method is usable
                when the forward operator carries a second derivative and
                the sets' level functions their Hessians.
            tolerance: the constraint violation at which a search may stop,
                relative to each set's level.
            margin: how far inside each set the search aims, as a fraction
                of the set's level. It must exceed the tolerance, so that a
                converged search ends strictly inside.
            rtol: the gradient tolerance the last inner solve must meet,
                relative to the terms that cancel at a stationary point.
            penalty: the augmented Lagrangian's initial penalty.
            max_iterations: the budget of multiplier updates; each inner
                solve has the optimizer's own.

        Raises:
            ValueError: if the margin does not exceed the tolerance.
        """
        if margin <= tolerance:
            raise ValueError(
                f"The margin ({margin}) must exceed the tolerance ({tolerance}): "
                "a search that stops within the tolerance of a set shrunk by "
                "less than that may stop outside the set itself."
            )
        self._optimizer = optimizer or LBFGS(max_iterations=500)
        self._tolerance = float(tolerance)
        self._margin = float(margin)
        self._rtol = float(rtol)
        self._penalty = float(penalty)
        self._max_iterations = int(max_iterations)

    @property
    def margin(self) -> float:
        """How far inside each set the search aims, as a fraction of its level."""
        return self._margin

    @property
    def tolerance(self) -> float:
        """The relative constraint violation at which a search may stop."""
        return self._tolerance

    def _method(
        self,
        /,
        *,
        equalities: Sequence[Functional] = (),
        inequalities: Sequence[Functional] = (),
    ) -> AugmentedLagrangian:
        return AugmentedLagrangian(
            self._optimizer,
            equalities=equalities,
            inequalities=inequalities,
            penalty=self._penalty,
            tolerance=self._tolerance,
            rtol=self._rtol,
            max_iterations=self._max_iterations,
        )

    # ----------------------------------------------------------------- #
    #                               Probes                               #
    # ----------------------------------------------------------------- #

    def support(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
        /,
        *,
        cell: Cell | None = None,
    ) -> SupportResult:
        """The farthest checked model in a direction that a search from ``start`` finds.

        The search opens with one step of the linearized problem: where the
        problem linearized about ``start`` has a feasible set, that set's
        extremal model in the direction is where the constrained
        optimization begins. It is the answer itself for a linear forward
        operator and near it for a nearly linear one, and it puts the
        optimization on the boundary it will work along rather than in the
        interior, where a first step is set by the objective alone.

        Args:
            feasible: the set.
            direction: the direction in the property space.
            start: the model to search from. It need not be feasible; when
                it is, the answer is at least its own property value.
            cell: a cell to keep the search in, each slab a further
                constraint, shrunk by the margin as the two sets are. The
                answer is then a model of the cell, and the linearized
                first step is not taken, since it knows nothing of the
                cell.

        Returns:
            The result: ``inner`` is the property value, along the
            direction, of ``extremal_model``, a checked model of the
            feasible set, or minus infinity when the search met none.
            ``value``, the outer bound, is infinite: a search from inside
            bounds nothing from outside. ``converged`` says the search
            reached a constrained stationary point, which makes the answer
            a local maximum's and no more. ``certificate`` is the noise
            constraint's multiplier as a vector of the data space, the
            local counterpart of a dual certificate, and ``multipliers``
            those of the prior and the noise constraints.

        Raises:
            ValueError: if the property operator's adjoint annihilates the
                direction.
        """
        space = feasible.model_space
        pulled = feasible.property_operator.adjoint(direction)
        size = space.norm(pulled)
        if size == 0.0:
            raise ValueError("The direction is annihilated by the property operator.")
        # Minimize the negated property, in units of the prior's reach
        # along the direction where the prior can say what that is.
        reach = feasible._reach(pulled)
        objective = LinearFunctional.from_representer(
            space, space.scale(-1.0 / reach, pulled)
        )
        constraints = feasible._constraints(self._margin)
        stepped = None
        if cell is None:
            stepped = feasible._linearized_step(direction, start)
        else:
            constraints += _slab_constraints(cell, self._margin)
        # Where the forward operator cannot be evaluated a search cannot
        # begin; the next place is tried, a cell's center last.
        origins = [stepped, start] + ([] if cell is None else [cell.center])
        result, refusal = self._begun(
            self._method(inequalities=constraints), objective, origins
        )

        def along(model: Any) -> float:
            return float(space.inner_product(pulled, model))

        def checked(model: Any) -> bool:
            if cell is not None and not cell.contains(model, rtol=0.0):
                return False
            return feasible.is_feasible(model)

        found = None if result is None else result.minimizer
        best, inner = None, float("-inf")
        for candidate in (start, stepped, found):
            if candidate is None:
                continue
            if checked(candidate) and along(candidate) > inner:
                best, inner = candidate, along(candidate)
        if result is None:
            return SupportResult(
                value=float("inf"),
                inner=inner,
                converged=False,
                algorithm=self.name,
                evaluations=0,
                extremal_model=best,
                message=_not_begun(refusal),
            )
        at_result = best is result.minimizer
        message = result.message
        if best is None:
            message += "; no model met on the search passed the feasibility check"
        elif not at_result:
            message += "; the search did not improve on a feasible model it began with"
        return SupportResult(
            value=float("inf"),
            inner=inner,
            converged=bool(result.converged and at_result),
            algorithm=self.name,
            evaluations=int(result.evaluations),
            certificate=feasible._certificate(
                result.minimizer, float(result.inequality_multipliers[1]) * reach
            ),
            extremal_model=best,
            multipliers=tuple(
                float(multiplier) * reach
                for multiplier in result.inequality_multipliers[:2]
            ),
            message=message,
        )

    @staticmethod
    def _begun(
        method: AugmentedLagrangian, objective: Functional, origins: Sequence[Any]
    ) -> tuple[Any, EvaluationError | None]:
        """The method's result from the first origin the forward operator evaluates at, or None with the last refusal met."""
        refusal = None
        for origin in origins:
            if origin is None:
                continue
            try:
                return method.minimize(objective, origin), None
            except EvaluationError as error:
                refusal = error
        return None, refusal

    def feasibility(
        self, feasible: "NonlinearFeasiblePropertySet", start: Any, /
    ) -> InclusionResult:
        """The fitting model closest to the prior's center that a search from ``start`` finds.

        Minimizes the prior's level function over the models that fit the
        data, the nonlinear counterpart of the linear set's fitting model.

        Args:
            feasible: the set.
            start: the model to search from.

        Returns:
            The result: ``level`` is the prior's level function at
            ``fitting_model``, a model checked to fit the data, so a level
            within the prior's own proves the feasible set non-empty.
            ``level`` is infinite when the search met no model that fits,
            which proves nothing: ``lower_bound`` is minus infinity
            throughout, a local search having nothing to say from below.
        """
        return self._least_level(feasible, start, through=None)

    def inclusion(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        value: Any,
        start: Any,
        /,
        *,
        cell: Cell | None = None,
    ) -> InclusionResult:
        """The model with a given property closest to the prior's center, from ``start``.

        Minimizes the prior's level function over the models that fit the
        data and have the property ``value``. The property is held exactly
        rather than as a constraint: the search runs over the models
        ``m_p + N z``, with ``m_p`` the smallest model with the property and
        ``N`` the projector onto the property operator's kernel, so that
        every model it meets has the property and only the fit to the data
        is left to the method of multipliers.

        Args:
            feasible: the set.
            value: the property value.
            start: the model to search from; its projection onto the models
                with the property is where the search begins.
            cell: a cell to keep the search in, each slab a further
                constraint.

        Returns:
            The result: ``level`` is the prior's level function at
            ``fitting_model``, which fits the data and has the property, so
            a level within the prior's own proves the value is in the set.
            A larger or an infinite level proves nothing.

        Raises:
            TypeError: if the property space has no coordinate map.
        """
        _require_property_coordinates(feasible.domain, "Membership")
        return self._least_level(
            feasible, start, through=feasible._with_property(value), cell=cell
        )

    def _least_level(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        start: Any,
        /,
        *,
        through: AffineOperator | None,
        cell: Cell | None = None,
    ) -> InclusionResult:
        prior_level = feasible._prior_level
        objective = _rescaled(prior_level, 1.0 / _scale_of(feasible.level), 0.0)
        constraints = feasible._constraints(self._margin)[1:]
        if cell is not None:
            constraints += _slab_constraints(cell, self._margin)
        if through is not None:
            objective = objective @ through
            constraints = tuple(constraint @ through for constraint in constraints)
        origins = [start] + ([] if cell is None else [cell.center])
        result, refusal = self._begun(
            self._method(inequalities=constraints), objective, origins
        )
        best, level = None, float("inf")
        for candidate in (start, None if result is None else result.minimizer):
            if candidate is None:
                continue
            if through is not None:
                candidate = through(candidate)
            if cell is not None and not cell.contains(candidate, rtol=0.0):
                continue
            if feasible.fits(candidate) and float(prior_level(candidate)) < level:
                best, level = candidate, float(prior_level(candidate))
        if result is None:
            return InclusionResult(
                level=level,
                lower_bound=float("-inf"),
                converged=False,
                algorithm=self.name,
                evaluations=0,
                fitting_model=best,
                message=_not_begun(refusal),
            )
        message = result.message
        if best is None:
            message += (
                "; no model met on the search passed the check, which does "
                "not show that none exists"
            )
        return InclusionResult(
            level=level,
            lower_bound=float("-inf"),
            converged=bool(result.converged and best is not None),
            algorithm=self.name,
            evaluations=int(result.evaluations),
            fitting_model=best,
            message=message,
        )

    def __repr__(self) -> str:
        return f"LocalSearch(tolerance={self._tolerance}, margin={self._margin})"


# --------------------------------------------------------------------- #
#                  A certificate of global optimality                    #
# --------------------------------------------------------------------- #


_AUDIT_SHARE = 1e-9

_START_SHARE = 0.75
"""How far from a constraint set's center toward its boundary the first of the starts spread over it lie, as a share of the radius."""

_SPREAD_LEVELS = 12
"""How many times the distances of the starts spread over a constraint set are refined before there are no more to give."""

_DRAWN_STEPS = 20
"""How many doublings of one unit of rounding a model on a constraint set's boundary is drawn toward the center by, at most, before it is given up as outside."""
"""How far beyond an outer value, relative to the prior's width along the direction, a checked model must lie to contradict it."""


class OptimalityCertificate:
    """An outer value on the support from one evaluation after a local search.

    For a ball ``|m − m_0| <= r`` as the constraint set, write
    ``c == T* q`` for the direction ``q``, ``ψ(m) == (c, m) − (λ, F(m))``
    for a data multiplier ``λ``, and let ``κ(λ)`` bound the curvature of
    ``(λ, F)`` over the ball (:class:`CurvatureBound`). Then
    ``Φ == ψ + (κ / 2)(r² − |m − m_0|²)`` is concave on the ball and no
    smaller than ``ψ`` there, so with ``g == ∇Φ(m̂)`` at any model ``m̂`` of
    the ball, weak duality gives

        ``h(q) <= (λ, d) + h_noise(−λ) + Φ(m̂) + r |g| + (g, m_0 − m̂)``

    for the support ``h(q)`` of the whole feasible set, whatever ``F`` is.
    The bound holds for every ``λ`` and every ``m̂`` of the ball; it needs
    the forward operator's value and derivative at ``m̂`` and nothing more.
    It exceeds ``(c, m̂)`` by three terms that are each at least zero for a
    model that fits: the fit's slack against the noise set at ``λ``, the
    added term at ``m̂``, which vanishes on the ball's boundary, and the
    part of ``g`` the ball can still climb along, which vanishes when
    ``c == F'(m̂)* λ + κ (m̂ − m_0)``. At a local maximizer found by
    :class:`LocalSearch`, with its multipliers ``λ`` and ``μ`` and the
    stationarity ``c == F'(m̂)* λ + μ (m̂ − m_0)``, the bound therefore
    meets the attained value when ``μ >= κ(λ)``: the local maximizer is the
    global one, as the problem is concave about it once the prior's
    multiplier outweighs the data term's curvature. Where ``μ < κ(λ)`` the
    bound is still valid, and looser.

    The coefficient used is ``κ(λ)`` itself and not ``max(μ, κ(λ))``: the
    bound does not decrease as the coefficient grows, so the least valid
    one is the best, and the two agree on the ball's boundary. With
    ``rescale``, the data multiplier is also scaled by the factor that
    minimizes the bound, a one-dimensional problem in closed form, since
    ``κ`` and the noise set's support function are positively homogeneous;
    every factor gives a valid bound, and the unscaled one is among those
    compared.

    The value is certified when the curvature bound is and the noise set's
    support function is in closed form. Every search's checked model
    audits the bound: one beyond it contradicts the claim the curvature
    bound came from, and the result is marked refuted. On an estimated
    claim the bracket is not reported closed after a single search, since
    one search gives a wrong estimate one chance to be contradicted:
    searches from ``agreement`` different starts must find the same value
    first. Two starts within ``rtol`` of the constraint set's radius of
    each other are one start, and count once; so does a result given
    twice. The bound reported is the least over the searches, each being
    valid, and the value attained the greatest.

    The constraint set is a ball, or a bounded ellipsoid
    ``(m − m_0, P (m − m_0)) <= 1`` given with its covariance. The
    ellipsoid is the unit ball of the model space with ``P`` as its inner
    product, and the problem is posed there: the same models and
    multipliers, with the curvature bound, the prior's multiplier and the
    gradient's norm in that metric. The covariance is what takes a
    gradient to its representer in that metric, so the bound is worked out
    with it and is only as exact as the covariance is the precision's
    inverse: a certified value over an ellipsoid rests on the two being
    inverse to rounding, which is the caller's to see to. A relative error
    in the covariance moves an outer value by about as much, as a share of
    the set's width, and the ellipsoid's constructor lets one of up to
    ``1e-6`` pass. The model reported is checked against the
    ellipsoid as given, by its own membership test at no tolerance: a
    model of the unit ball that the ellipsoid's own test puts outside by
    the rounding of the two norms is drawn toward the center by the least
    amount that passes, and the value attained is that model's. Only a
    remainder claim that bounds the curvature over the set is taken
    (:meth:`RemainderBound.curvature_bound`); :class:`BranchAndPrune` takes
    the other sets and claims.
    """

    name = "optimality"

    def __init__(
        self,
        remainder: RemainderBound,
        /,
        *,
        search: LocalSearch | None = None,
        rtol: float = 1e-3,
        agreement: int = 3,
        starts: Sequence[Any] | None = None,
        rescale: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            remainder: the claim about the forward operator, which bounds
                its curvature over the constraint set.
            search: the local search; the default :class:`LocalSearch` if
                omitted.
            rtol: the gap between the outer and the inner value at which
                the bracket counts as closed, relative to the constraint
                set's width along the direction, as for
                :class:`BranchAndPrune`.
            agreement: how many searches from different starts must agree,
                to within that gap, before a bracket on an estimated claim
                counts as closed.
            starts: models the further searches on an estimated claim
                start from, after the start a probe is given; none by
                default. Starts are kept different: one within ``rtol`` of
                the constraint set's radius of a start already taken is
                passed over. Whatever is then short of ``agreement`` is
                made up by models spread over the constraint set, in a
                fixed order: three quarters of the way from its center to
                its boundary along the direction, then against it, then
                along and against each direction across it in turn, these
                being the parts of the space's basis vectors orthogonal to
                the directions before; then the center, and the same
                directions at a half, a quarter and further fractions of
                the radius. A probe given no start begins from the set's
                fitting model, which a search from the center found, so
                the center is not among the first of the others.
            rescale: whether to scale each search's data multiplier to the
                factor that minimizes the bound.
            n_jobs: worker processes for the searches on an estimated
                claim, which are independent. Serial by default.

        Raises:
            ValueError: if ``agreement`` is below one.
        """
        if int(agreement) < 1:
            raise ValueError("At least one search must agree with itself.")
        self._remainder = remainder
        self._search = search
        self._rtol = float(rtol)
        self._agreement = int(agreement)
        self._starts = None if starts is None else tuple(starts)
        self._rescale = bool(rescale)
        self._n_jobs = n_jobs
        self._kept: tuple[Any, CurvatureBound | None] | None = None

    @property
    def remainder(self) -> RemainderBound:
        """The claim the curvature bound comes from."""
        return self._remainder

    def curvature(
        self, feasible: "NonlinearFeasiblePropertySet", /
    ) -> CurvatureBound | None:
        """The claim's curvature bound over the set's constraint set, or None where there is none.

        None when the constraint set is neither a ball nor a bounded
        ellipsoid with its covariance, or the claim says nothing of the
        curvature over it. Worked out once per constraint set.
        """
        prior = feasible.prior
        if feasible._over_a_ball() is None:
            return None
        if self._kept is None or self._kept[0] is not prior:
            self._kept = (prior, self._remainder.curvature_bound(prior))
        return self._kept[1]

    def accepts(self, feasible: "NonlinearFeasiblePropertySet", /) -> bool:
        """Whether a certificate can be worked out for the set.

        It needs a ball as the constraint set, or a bounded ellipsoid with
        its covariance, a noise set with a support function, and a
        curvature bound from the claim.
        """
        return (
            _computes_support(feasible.noise) and self.curvature(feasible) is not None
        )

    def _required(self, feasible: "NonlinearFeasiblePropertySet") -> CurvatureBound:
        if feasible._over_a_ball() is None:
            raise TypeError(
                "A certificate of global optimality is built over a ball, or "
                "a bounded ellipsoid given with its covariance; the "
                f"constraint set is a {type(feasible.prior).__name__}. "
                "BranchAndPrune takes any constraint set with a support "
                "function."
            )
        if not _computes_support(feasible.noise):
            raise TypeError(
                "The noise set has no support function, which the certificate "
                "reads at the data multiplier."
            )
        curvature = self.curvature(feasible)
        if curvature is None:
            raise TypeError(
                "The remainder claim gives no bound on the curvature over the "
                "constraint set; BranchAndPrune uses its remainder sets instead."
            )
        return curvature

    def _certifies(
        self, feasible: "NonlinearFeasiblePropertySet", curvature: CurvatureBound
    ) -> bool:
        """Whether a bound is proved: the curvature bound is, and the noise set's support is in closed form."""
        noise = feasible.noise
        return bool(
            curvature.certified
            and isinstance(noise, ConvexSet)
            and noise.has_support_function
        )

    def _apart(
        self, feasible: "NonlinearFeasiblePropertySet", first: Any, second: Any
    ) -> bool:
        """Whether two starts are different ones: farther apart than ``rtol`` of the constraint set's radius."""
        space = feasible.model_space
        distance = float(space.norm(space.subtract(first, second)))
        return distance > self._rtol * float(feasible.prior.radius)

    @staticmethod
    def _spread(feasible: "NonlinearFeasiblePropertySet", pulled: Any) -> Iterator[Any]:
        """Models spread over a ball, in a fixed order, for searches to start from.

        At a share of the radius from the center, along the direction,
        against it, and along and against each direction across it in
        turn: the parts of the space's basis vectors orthogonal to the
        directions before, worked out as they are wanted. Then the center,
        and the same directions at the fractions of the radius that halve
        the gaps left, level by level.
        """
        space, prior = feasible.model_space, feasible.prior
        center, radius = prior.center, float(prior.radius)
        axes = [space.scale(1.0 / float(space.norm(pulled)), pulled)]
        taken = 0

        def axis(index: int) -> Any | None:
            """The axis of a given index, or None when the basis is used up."""
            nonlocal taken
            while len(axes) <= index and taken < space.dim:
                vector = space.basis_vector(taken)
                taken += 1
                size = float(space.norm(vector))
                for other in axes:
                    weight = float(space.inner_product(other, vector))
                    vector = space.axpy(-weight, other, vector)
                left = float(space.norm(vector))
                if size > 0.0 and left > 1e-8 * size:
                    axes.append(space.scale(1.0 / left, vector))
            return axes[index] if index < len(axes) else None

        def shell(fraction: float) -> Iterator[Any]:
            index = 0
            while (along := axis(index)) is not None:
                for sign in (1.0, -1.0):
                    yield space.axpy(
                        sign * fraction * radius, along, space.copy(center)
                    )
                index += 1

        yield from shell(_START_SHARE)
        yield center
        for level in range(1, _SPREAD_LEVELS + 1):
            for numerator in range(2**level - 1, 0, -2):
                fraction = numerator / 2**level
                if fraction != _START_SHARE:
                    yield from shell(fraction)

    def _origins(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        start: Any,
        count: int,
    ) -> list[Any]:
        """``count`` different models to search from.

        The given start, or without one the set's fitting model, where a
        search finds one in the constraint set; then the further starts
        given at construction; then models spread over the constraint set.
        One too near a start already taken is passed over, so every search
        that is counted starts somewhere else. With nothing given and no
        fitting model, the constraint set's center comes first.
        """
        prior = feasible.prior
        if start is None:
            fitting = feasible.fitting_result().fitting_model
            if fitting is not None and prior.contains(fitting, rtol=0.0):
                start = fitting
        given = [] if start is None else [start]
        given += list(self._starts or ())
        if not given:
            given = [prior.center]
        origins: list[Any] = []
        for model in itertools.chain(given, self._spread(feasible, pulled)):
            if len(origins) >= count:
                break
            if all(self._apart(feasible, model, other) for other in origins):
                origins.append(model)
        return origins

    def support(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
        /,
    ) -> OptimalitySupportResult:
        """The support in a direction, from both sides: a local search and its certificate.

        Args:
            feasible: the set, whose constraint set must be a ball or a
                bounded ellipsoid with its covariance.
            direction: the direction in the property space.
            start: the model the first search starts from, or None for the
                set's fitting model, where a search finds one, and the
                constraint set's center otherwise.

        Returns:
            The bracket, with the multipliers it was worked out from.

        Raises:
            TypeError: if the constraint set is neither, the noise set has
                no support function, or the claim gives no curvature bound.
            ValueError: if the property operator's adjoint annihilates the
                direction.
        """
        return self._supported(feasible, direction, start)[0]

    def _supported(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        start: Any,
    ) -> tuple[OptimalitySupportResult, bool, list[Any]]:
        """:meth:`support`, with what an algorithm that goes on from it needs to know.

        Returns:
            The bracket; whether its outer value may stand as a bound for
            others to use, being on a claim that was not contradicted and
            either certified or estimated with the searches in agreement;
            and the models that contradicted the claim, where it was
            contradicted by any.
        """
        curvature = self._required(feasible)
        feasible = feasible._over_a_ball()
        space = feasible.model_space
        pulled = feasible.property_operator.adjoint(direction)
        if space.norm(pulled) == 0.0:
            raise ValueError("The direction is annihilated by the property operator.")
        count = 1 if self._certifies(feasible, curvature) else self._agreement
        search = self._search or LocalSearch()
        origins = self._origins(feasible, pulled, start, count)
        found = parallel_map(
            lambda origin: search.support(feasible, direction, origin),
            origins,
            n_jobs=self._n_jobs,
        )
        return self._combined(feasible, direction, curvature, found, origins)

    def certify(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        found: SupportResult | Sequence[SupportResult],
        /,
    ) -> OptimalitySupportResult:
        """The certificate of searches already run, without searching again.

        Each search's model and multipliers give a bound, at one evaluation
        of the forward operator and its derivative; the least of them is
        the outer value and the greatest checked value the inner one. A
        model outside the constraint set is replaced by its projection onto
        it, and a missing multiplier by zero, which leaves the bound valid.

        The starts of the searches are not known here, and on an estimated
        claim the caller answers for their being different; a result given
        more than once is counted once.

        Args:
            feasible: the set, whose constraint set must be a ball or a
                bounded ellipsoid with its covariance.
            direction: the direction in the property space.
            found: results of :meth:`LocalSearch.support`, or any results
                with a model and a data multiplier.

        Returns:
            The bracket.

        Raises:
            TypeError: as for :meth:`support`.
        """
        curvature = self._required(feasible)
        if isinstance(found, SupportResult):
            found = [found]
        return self._combined(
            feasible._over_a_ball(), direction, curvature, list(found), None
        )[0]

    @staticmethod
    def _attained(
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        model: Any,
        local: Linearization | None,
    ) -> tuple[float, Any, int]:
        """The value a model attains, the model as checked, and the evaluations spent; minus infinity and None for a model that is not feasible.

        The check is the one every reported model passes: the constraint
        set as it was given holds the model and the noise set its residual,
        by their own tests at no tolerance. A model of the ball the problem
        is posed over can fail the test of the set as given by rounding
        alone: an ellipsoid's quadratic form and the norm of its metric
        are two computations of one number, and a projection onto a
        boundary lands within rounding of it on either side. Such a model
        is drawn toward the center, by one unit of rounding and then by
        twice as much again until the set holds it, and it is the model
        drawn in, evaluated afresh, that is checked and reported.

        ``local`` is the forward operator at the model, where it has been
        evaluated there.
        """
        space, data_space = feasible.model_space, feasible.data_space
        given = feasible if feasible._posed_from is None else feasible._posed_from
        center = feasible.prior.center
        offset = space.subtract(model, center)
        unit = float(np.finfo(float).eps)
        shrinks = [0.0] + [unit * 2.0**step for step in range(_DRAWN_STEPS)]
        spent = 0
        for shrink in shrinks:
            candidate = model
            if shrink > 0.0:
                candidate = space.axpy(1.0 - shrink, offset, space.copy(center))
            if not given.prior.contains(candidate, rtol=0.0):
                continue
            if shrink == 0.0 and local is not None:
                predicted = local.value
            else:
                try:
                    predicted = feasible._evaluated(candidate)
                except EvaluationError:
                    break
                spent += 1
            residual = data_space.subtract(feasible.data, predicted)
            if feasible.noise.contains(residual, rtol=0.0):
                return float(space.inner_product(pulled, candidate)), candidate, spent
            break
        return float("-inf"), None, spent

    def _bound(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        curvature: CurvatureBound,
        found: SupportResult,
        start: Any,
    ) -> dict[str, Any]:
        """The bound at one search's model and multipliers, and what it was worked out from.

        ``start`` is where the search started, or None where that is not
        known.
        """
        space, data_space = feasible.model_space, feasible.data_space
        prior = feasible.prior
        center, radius = prior.center, float(prior.radius)
        model = found.extremal_model
        multiplier = found.certificate
        if model is None:
            # Any model of the ball serves; without a checked one, the
            # bound has nothing to stand next to.
            model = center
        model = prior.project(model)
        if multiplier is None:
            multiplier = data_space.zero()
        evaluations = int(found.evaluations)
        try:
            local = feasible._evaluated.at(model)
            evaluations += 1
        except EvaluationError:
            local, multiplier = None, data_space.zero()
        offset = space.subtract(model, center)
        squared = float(space.squared_norm(offset))
        inner, checked = float("-inf"), None
        if local is not None:
            inner, checked, spent = self._attained(feasible, pulled, model, local)
            evaluations += spent
        slope, tilt = 0.0, space.zero()
        claimed = 0.0
        if local is not None and float(data_space.norm(multiplier)) > 0.0:
            claimed = float(curvature(multiplier))
            usable = bool(np.isfinite(claimed))
            if usable:
                residual = data_space.subtract(feasible.data, local.value)
                fit = float(data_space.inner_product(multiplier, residual)) + float(
                    _support_of(feasible.noise)(data_space.negative(multiplier))
                )
                # The gradient of Φ at the model is c − s v, for the
                # multiplier scaled by s.
                steep = space.axpy(
                    claimed, offset, local.derivative.adjoint(multiplier)
                )
                rise = (
                    fit
                    + 0.5 * claimed * (radius**2 - squared)
                    + float(space.inner_product(steep, offset))
                )
                usable = bool(np.isfinite(rise) and np.isfinite(space.norm(steep)))
            if usable:
                slope, tilt = rise, steep
            else:
                # A curvature bound that is not finite, or so large that
                # the bound's terms are not, bounds nothing at this
                # multiplier. The bound at no multiplier, which is the
                # constraint set's own, needs none.
                multiplier = data_space.zero()
        base = float(space.inner_product(pulled, center))

        def bound(scale: float) -> float:
            # The gradient's norm formed as a vector, which keeps its digits
            # where the bracket closes and the gradient nearly vanishes.
            gradient = space.axpy(-scale, tilt, space.copy(pulled))
            return base + scale * slope + radius * float(space.norm(gradient))

        scales = [1.0]
        if self._rescale:
            scales += [
                0.0,
                *_minimizing_scales(
                    slope,
                    radius,
                    float(space.squared_norm(pulled)),
                    float(space.inner_product(pulled, tilt)),
                    float(space.squared_norm(tilt)),
                ),
            ]
        values = [bound(scale) for scale in scales]
        chosen = int(np.argmin(values))
        mu = float("nan")
        if found.multipliers is not None and squared > 0.0:
            normal = feasible._prior_level.gradient(model)
            mu = (
                float(found.multipliers[0])
                / _scale_of(feasible.level)
                * float(space.inner_product(normal, offset))
                / squared
            )
        return {
            "value": float(values[chosen]),
            "inner": inner,
            "model": checked,
            "multiplier": data_space.scale(scales[chosen], multiplier),
            "unscaled": multiplier,
            "at": model,
            "multipliers": found.multipliers,
            "prior_multiplier": mu,
            "curvature": claimed,
            "scale": float(scales[chosen]),
            "evaluations": evaluations,
            "start": start,
            "source": found,
        }

    def _counted(
        self, feasible: "NonlinearFeasiblePropertySet", bounds: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """The bounds of different searches: one per result and one per start.

        A result met a second time, or a search whose start is known and
        is one a search already counted began from, adds no search to those
        that agree.
        """
        counted: list[dict[str, Any]] = []
        for bound in bounds:
            repeated = any(
                bound["source"] is other["source"]
                or (
                    bound["start"] is not None
                    and other["start"] is not None
                    and not self._apart(feasible, bound["start"], other["start"])
                )
                for other in counted
            )
            if not repeated:
                counted.append(bound)
        return counted

    def _verdicts(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        curvature: CurvatureBound,
        bounds: list[dict[str, Any]],
    ) -> tuple[float, bool, int, bool, int]:
        """The prior's width along the direction, whether the bounds are proved, how many different searches agree, whether that is enough, and how many different searches there are."""
        reach = feasible._reach(pulled)
        certified = self._certifies(feasible, curvature)
        counted = self._counted(feasible, bounds)
        # The value to agree on is the best of every search; the searches
        # that must agree on it are the different ones.
        top = max(
            (bound["inner"] for bound in bounds if bound["model"] is not None),
            default=float("-inf"),
        )
        attained = [bound["inner"] for bound in counted if bound["model"] is not None]
        agreeing = sum(top - value <= self._rtol * reach for value in attained)
        enough = certified or (
            agreeing >= self._agreement and agreeing == len(attained)
        )
        return reach, certified, agreeing, enough, len(counted)

    def _combined(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        curvature: CurvatureBound,
        found: Sequence[SupportResult],
        starts: Sequence[Any] | None,
    ) -> tuple[OptimalitySupportResult, bool, list[Any]]:
        """One bracket from several searches: the least bound and the best checked model.

        With it, whether the outer value may stand for others to use, and
        the models that contradicted the claim, as :meth:`_supported`
        returns them.
        """
        pulled = feasible.property_operator.adjoint(direction)
        if starts is None:
            starts = [None] * len(found)
        bounds = [
            self._bound(feasible, pulled, curvature, result, start)
            for result, start in zip(found, starts)
        ]
        lowered, bounds = self._lowered(
            feasible, direction, pulled, curvature, bounds, further=True
        )
        reach, certified, agreeing, enough, searches = self._verdicts(
            feasible, pulled, curvature, bounds
        )
        best = max(bounds, key=lambda bound: bound["inner"])
        result = self._result(
            lowered,
            value=lowered["value"],
            inner=best["inner"],
            model=best["model"],
            reach=reach,
            certified=certified,
            agreeing=agreeing,
            enough=enough,
            searches=searches,
            evaluations=sum(bound["evaluations"] for bound in bounds),
        )
        against: list[Any] = []
        if result.refuted:
            if best["inner"] > lowered["value"] + _AUDIT_SHARE * reach:
                against.append(best["model"])
            against += self._contradicting(lowered)
        return result, bool(enough and not result.refuted), against

    def _contradicting(self, bound: dict[str, Any]) -> list[Any]:
        """The models, other than checked ones beyond the outer value, at which what went on from the searches contradicted the claim: here none."""
        return []

    def _lowered(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        pulled: Any,
        curvature: CurvatureBound,
        bounds: list[dict[str, Any]],
        *,
        further: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The bound a bracket reports, and the searches' bounds it rests on.

        Here the least of the searches' own. An algorithm that goes on
        from them returns a lower one, and with ``further`` may add
        searches of its own to the list.
        """
        return min(bounds, key=lambda bound: bound["value"]), bounds

    def _each(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        found: Sequence[SupportResult],
        starts: Sequence[Any] | None,
    ) -> tuple[OptimalitySupportResult, ...]:
        """A bracket per search, each audited by the checked models of them all.

        ``starts`` are the models the searches began from, in their order,
        or None where they are not known: searches from one start count
        once toward the agreement an estimated claim needs.
        """
        curvature = self._required(feasible)
        feasible = feasible._over_a_ball()
        pulled = feasible.property_operator.adjoint(direction)
        if starts is None:
            starts = [None] * len(found)
        bounds = [
            self._bound(feasible, pulled, curvature, result, start)
            for result, start in zip(found, starts)
        ]
        reach, certified, agreeing, enough, searches = self._verdicts(
            feasible, pulled, curvature, bounds
        )
        top = max(bounds, key=lambda bound: bound["inner"])
        lowered, _ = self._lowered(
            feasible, direction, pulled, curvature, bounds, further=False
        )
        results = []
        for bound in bounds:
            if "run" in lowered:
                # What went on from the searches bounds the whole set, and
                # stands in each result where it is lower than the
                # search's own bound.
                own = bound["value"]
                bound = {**bound, "run": lowered["run"], "first": own}
                if lowered["value"] < own:
                    bound.update(
                        value=lowered["value"], multiplier=lowered["multiplier"]
                    )
            results.append(
                self._result(
                    bound,
                    value=bound["value"],
                    inner=bound["inner"],
                    model=bound["model"],
                    reach=reach,
                    certified=certified,
                    agreeing=agreeing,
                    enough=enough,
                    searches=searches,
                    evaluations=bound["evaluations"],
                    against=top["inner"],
                )
            )
        return tuple(results)

    def _result(
        self,
        bound: dict[str, Any],
        *,
        value: float,
        inner: float,
        model: Any,
        reach: float,
        certified: bool,
        agreeing: int,
        enough: bool,
        searches: int,
        evaluations: int,
        against: float | None = None,
    ) -> OptimalitySupportResult:
        """The result for a bound, audited by the best value attained."""
        best = inner if against is None else max(inner, against)
        refuted = best > value + _AUDIT_SHARE * reach
        closed = value - inner <= self._rtol * reach
        if refuted:
            message = (
                "a checked model lies beyond the outer value, which contradicts "
                "the curvature bound it rests on"
            )
        elif closed and enough:
            message = "the outer and inner values met"
        elif closed:
            message = (
                f"the outer and inner values met, but on an estimated claim "
                f"{self._agreement} searches from different starts must agree "
                f"first, and {agreeing} of {searches} did"
            )
        elif bound["prior_multiplier"] < bound["curvature"]:
            message = (
                "the prior's multiplier is below the curvature bound at the "
                "data multiplier, so the local maximum is not shown global"
            )
        else:
            message = "the search stopped short of stationarity"
        result = OptimalitySupportResult(
            value=float(value),
            inner=float(inner),
            converged=bool(closed and enough and not refuted),
            algorithm=self.name,
            evaluations=int(evaluations),
            certificate=bound["multiplier"],
            extremal_model=model,
            multipliers=bound["multipliers"],
            message=message,
            certified=certified,
            refuted=bool(refuted),
            remainder=self._remainder,
            prior_multiplier=float(bound["prior_multiplier"]),
            curvature=float(bound["curvature"]),
            scale=float(bound["scale"]),
            searches=int(searches),
        )
        return self._finished(result, bound, closed=bool(closed), enough=bool(enough))

    def _finished(
        self,
        result: OptimalitySupportResult,
        bound: dict[str, Any],
        *,
        closed: bool,
        enough: bool,
    ) -> OptimalitySupportResult:
        """The result as the algorithm reports it: here, as it was put together."""
        return result

    def __repr__(self) -> str:
        return f"OptimalityCertificate(rtol={self._rtol}, agreement={self._agreement})"


def _minimizing_scales(
    slope: float, radius: float, cc: float, cv: float, vv: float
) -> list[float]:
    """The factor ``s >= 0`` minimizing ``s p + r |c − s v|``, where there is a finite one.

    With ``|c − s v|^2 == vv (s − s*)^2 + e^2``, ``s* == cv / vv``, the
    derivative ``p + r √vv t / √(t^2 + e^2 / vv)`` at ``t == s − s*``
    vanishes at ``t == ρ ε / √(1 − ρ^2)``, ``ρ == −p / (r √vv)``,
    ``ε == e / √vv``, when ``|ρ| < 1``; otherwise the function is monotone
    and the least is at zero, which is compared anyway.
    """
    if not vv > 0.0 or not radius > 0.0:
        return []
    centered = cv / vv
    spread = max(cc - cv * centered, 0.0) / vv
    ratio = -slope / (radius * np.sqrt(vv))
    if not abs(ratio) < 1.0:
        return []
    found = centered + ratio * np.sqrt(spread) / np.sqrt(1.0 - ratio**2)
    return [float(found)] if found > 0.0 and np.isfinite(found) else []


_KRYLOV_RTOL = 1e-4
"""The residual, relative to the right-hand side, at which a step of a concave maximization stops its Krylov iteration."""

_FIRST_STEP = 0.1
"""The first step of a minimization over the data multiplier, as a fraction of the multiplier it starts from."""

_UPWARD_SHARE = 1e-8
"""The curvature upward, as a share of the largest curvature met, beyond which a function claimed concave is taken to contradict the claim."""


class _Stopped(Exception):
    """Raised inside a minimization of the convexified dual that has nothing more to do: its bound has met the value attained, the curvature bound it rests on was contradicted, or that bound is not finite at the multiplier it came to."""


class _ConvexifiedCost:
    """The dual convexified over a ball, bounded at one data multiplier after another.

    At a multiplier ``λ`` the concave function
    ``Φ(m) == (c, m) − (λ, F(m)) + (κ(λ) / 2)(r² − |m − m_0|²)`` is
    maximized over the ball by Newton steps, each the maximizer over the
    ball of the quadratic model at the iterate, found matrix-free on a
    Krylov space, and each followed along the segment to it as far as
    ``Φ`` increases. Every iterate ``m_k`` gives the bound
    ``Φ(m_k) + r |g_k| + (g_k, m_0 − m_k)`` on the supremum, and the least
    of them is kept; the last iterate gives a value below the supremum and
    a subgradient in ``λ``, a cut that lies under the dual.
    """

    def __init__(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        curvature: CurvatureBound,
        /,
        *,
        model: Any,
        tolerance: float,
        max_iterations: int,
        floor: float,
        close: float,
    ) -> None:
        self._feasible = feasible
        self._pulled = pulled
        self._curvature = curvature
        self._model = model
        self._tolerance = float(tolerance)
        self._max_iterations = int(max_iterations)
        self._floor = float(floor)
        self._close = float(close)
        self._noise = _support_of(feasible.noise)
        self._last: tuple[Any, float, Any] | None = None
        self.best: dict[str, Any] | None = None
        self.iterations = 0
        self.inner_iterations = 0
        self.evaluations = 0
        self.derivative_applications = 0
        self.hessian_applications = 0
        self.upward = 0.0
        # The model the largest curvature upward was met at.
        self.upward_at: Any = None
        # Whether the minimization came to a multiplier at which the
        # curvature bound is not finite, where the dual bounds nothing.
        self.unbounded = False

    def _hessian(
        self, local: Linearization, multiplier: Any, kappa: float
    ) -> LinearOperator:
        """``−∇²Φ`` at a model: the curvature of ``(λ, F)`` there with ``κ`` added."""
        space, forward = self._feasible.model_space, self._feasible._evaluated

        def apply(vector: Any) -> Any:
            self.hessian_applications += 1
            curved = forward.second_derivative(local.point, vector).adjoint(multiplier)
            return space.axpy(kappa, vector, curved)

        return LinearOperator.self_adjoint(space, apply)

    def _overflowed(self) -> None:
        """Stop at a multiplier where the dual gives no finite bound: the curvature bound is not finite there, or so large that the concave function's terms are not."""
        self.unbounded = True
        raise _Stopped

    def _maximized(
        self, multiplier: Any, kappa: float
    ) -> tuple[Any, Any, float, float] | None:
        """The concave maximization at a multiplier: the last model, the forward value there, ``Φ`` there, and the least bound on its supremum."""
        feasible = self._feasible
        space, data_space = feasible.model_space, feasible.data_space
        prior, forward = feasible.prior, feasible._evaluated
        center, radius = prior.center, float(prior.radius)
        pulled = self._pulled

        def value_at(local: Linearization) -> float:
            offset = space.subtract(local.point, center)
            return (
                float(space.inner_product(pulled, local.point))
                - float(data_space.inner_product(multiplier, local.value))
                + 0.5 * kappa * (radius**2 - float(space.squared_norm(offset)))
            )

        local = None
        for origin in (self._model, center):
            self.evaluations += 1
            try:
                local = forward.at(origin)
                break
            except EvaluationError:
                continue
        if local is None:
            return None
        value = value_at(local)
        least = float("inf")
        for iteration in range(self._max_iterations + 1):
            model = local.point
            offset = space.subtract(model, center)
            self.derivative_applications += 1
            gradient = space.subtract(pulled, local.derivative.adjoint(multiplier))
            gradient = space.axpy(-kappa, offset, gradient)
            gap = radius * float(space.norm(gradient)) - float(
                space.inner_product(gradient, offset)
            )
            if not (np.isfinite(gap) and np.isfinite(value)):
                self._overflowed()
            least = min(least, value + max(gap, 0.0))
            if gap <= self._tolerance or iteration == self._max_iterations:
                break
            self.inner_iterations += 1
            hessian = self._hessian(local, multiplier, kappa)
            rhs = gradient
            if float(space.norm(offset)) > 0.0:
                rhs = space.add(gradient, hessian(offset))
            if not np.isfinite(space.norm(rhs)):
                self._overflowed()
            # The step is the minimizer over the ball within a Krylov
            # space, which need not be the minimizer over the ball. It is
            # used as a proposal only: the bound comes from the gradient at
            # each iterate, whatever the iterate, and a step is taken only
            # as far as the function itself increases. A negative Ritz
            # value is a curvature the operator does have, so what it shows
            # of the claim is sound; a positive one shows nothing, and
            # nothing is drawn from it.
            solved = lanczos_trust_region(hessian, rhs, radius, rtol=_KRYLOV_RTOL)
            top = max(
                kappa, abs(solved.highest_curvature), abs(solved.lowest_curvature)
            )
            if top > 0.0 and -solved.lowest_curvature / top > self.upward:
                self.upward = -solved.lowest_curvature / top
                self.upward_at = model
            step = space.subtract(space.add(center, solved.step), model)
            # The first-order gain along the segment, below which a
            # shorter step cannot be told from rounding in the value.
            gain = float(space.inner_product(gradient, step))
            resolved = 1e-14 * max(abs(value), radius * float(space.norm(pulled)))
            length, moved = 1.0, None
            while length * gain > resolved:
                trial = space.axpy(length, step, space.copy(model))
                try:
                    self.evaluations += 1
                    there = forward.at(trial)
                except EvaluationError:
                    length *= 0.5
                    continue
                reached = value_at(there)
                if reached > value:
                    moved = (there, reached)
                    break
                length *= 0.5
            if moved is None:
                break
            local, value = moved
        self._model = local.point
        return local.point, local.value, value, least

    def at(self, multiplier: Any, /) -> tuple[float, Any]:
        """A value below the convexified dual at a multiplier, and a subgradient making it a cut.

        The bound at the multiplier, which lies above the dual, is kept in
        ``best`` where it is the least so far.

        Args:
            multiplier: ``λ``, a vector of the data space.

        Returns:
            The value the concave maximization reached, with the terms that
            do not depend on the model, and the subgradient in ``λ`` at the
            model it reached.

        Raises:
            EvaluationError: if the forward operator can be evaluated
                neither where the maximization was to start nor at the
                constraint set's center.
        """
        feasible, curvature = self._feasible, self._curvature
        space, data_space = feasible.model_space, feasible.data_space
        if self._last is not None:
            # A minimizer asks for the value and the subgradient at one
            # multiplier in turn, and may copy it between the two.
            apart = data_space.subtract(multiplier, self._last[0])
            if self._last[0] is multiplier or data_space.squared_norm(apart) == 0.0:
                return self._last[1], self._last[2]
        prior = feasible.prior
        # An estimate of the curvature from sampled models spends
        # second-derivative applications of its own at each multiplier.
        before = getattr(curvature, "applications", 0)
        kappa = float(curvature(multiplier))
        if not np.isfinite(kappa):
            # No concave function to maximize here: the dual is not finite
            # at this multiplier and gives no bound and no cut.
            self._overflowed()
        slope = curvature.subgradient(multiplier)
        self.hessian_applications += getattr(curvature, "applications", 0) - before
        negated = data_space.negative(multiplier)
        fit = float(data_space.inner_product(multiplier, feasible.data)) + float(
            self._noise(negated)
        )
        found = self._maximized(multiplier, kappa)
        self.iterations += 1
        if found is None:
            raise EvaluationError(
                "The forward operator could be evaluated at neither the start "
                "of a concave maximization nor the constraint set's center."
            )
        model, predicted, value, least = found
        offset = space.subtract(model, prior.center)
        slack = 0.5 * (float(prior.radius) ** 2 - float(space.squared_norm(offset)))
        cut = data_space.subtract(feasible.data, self._noise.subgradient(negated))
        cut = data_space.subtract(cut, predicted)
        cut = data_space.axpy(max(slack, 0.0), slope, cut)
        if self.best is None or fit + least < self.best["value"]:
            self.best = {
                "value": fit + least,
                "multiplier": data_space.copy(multiplier),
                "model": model,
                "kappa": kappa,
            }
        self._last = (multiplier, fit + value, cut)
        if (
            self.best["value"] - self._floor <= self._close
            or self.upward > _UPWARD_SHARE
        ):
            raise _Stopped
        return self._last[1], self._last[2]


class ConvexifiedDual(OptimalityCertificate):
    """An outer value on the support by minimizing a dual convexified over the constraint set.

    For a ball ``|m − m_0| <= r`` as the constraint set and any data
    multiplier ``λ``, weak duality bounds the support ``h(q)`` of the whole
    feasible set by

        ``(λ, d) + h_noise(−λ) + sup over the ball of (c, m) − (λ, F(m))``,

    ``c == T* q``, whatever ``F`` is; only the supremum is hard, its
    function not being concave. With ``κ(λ)`` a bound on the curvature of
    ``(λ, F)`` over the ball (:class:`CurvatureBound`),
    ``Φ_λ(m) == (c, m) − (λ, F(m)) + (κ(λ) / 2)(r² − |m − m_0|²)`` is
    concave on the ball and no smaller there, so its supremum, which a
    local method finds, bounds the other, and

        ``D(λ) == (λ, d) + h_noise(−λ) + sup over the ball of Φ_λ``

    bounds the support for every ``λ``. ``D`` is convex where ``κ`` is, and
    is minimized over ``λ``.

    Neither solve has to finish. A concave function lies under its
    tangents, so any model ``m_k`` of the ball bounds the supremum by
    ``Φ_λ(m_k) + r |g_k| + (g_k, m_0 − m_k)``, ``g_k == ∇Φ_λ(m_k)``, and
    every pair of a multiplier and a model met on the way gives an outer
    value: the one reported is the least of them, never the minimizer's
    own estimate of the minimum.

    This is where :class:`OptimalityCertificate` goes on from. That
    certificate is the bound above at a local search's own multiplier and
    model, one evaluation, and it meets the attained value where the
    constraint set's multiplier outweighs ``κ(λ)``. Where it does not, the
    maximizer of ``Φ_λ`` lies inside the ball and the multiplier that
    serves the search's model is no longer the best one: the minimization
    starts from the certificate's multiplier and the search's model and
    lowers the bound as far as the convexification allows. That limit can
    stay above the support: the dual's own gap, which no multiplier closes
    and a search over cells does.

    The concave maximization takes Newton steps, each to the maximizer over
    the ball of the quadratic model at the iterate, found on a Krylov space
    from applications of the second derivative alone
    (:func:`~pygeoinf.numerics.optimization.lanczos_trust_region`); nothing
    is assembled. It stops on the gap between its bound and its value. The
    minimization over ``λ`` is a proximal bundle method, the dual being
    nonsmooth where ``κ`` is; its cuts are taken at the value the
    maximization reached, under the dual, with the subgradient at the
    model it reached, so that an early stop inside costs accuracy in the
    cut and not validity anywhere.

    The standing of the value, the audit by checked models and the
    agreement asked of an estimated claim are the certificate's. A
    concave maximization also tests the claim directly: a direction in
    which ``Φ_λ`` curves upward at a model of the ball contradicts the
    curvature bound, and marks the result refuted. Only the directions a
    step's Krylov space holds are tested, so finding none proves nothing.

    Where the curvature bound is not finite at a multiplier, as a claimed
    range that overflows gives, the dual bounds nothing there and the
    minimization stops, with the least bound met before: at the worst the
    certificate's own.

    The constraint set is a ball or a bounded ellipsoid given with its
    covariance, as for the certificate, and with the same reliance on the
    covariance being the precision's inverse to rounding; the forward
    operator must carry a second derivative, and the remainder claim must
    bound the curvature over the set.
    """

    name = "convexified"

    def __init__(
        self,
        remainder: RemainderBound,
        /,
        *,
        search: LocalSearch | None = None,
        rtol: float = 1e-3,
        agreement: int = 3,
        starts: Sequence[Any] | None = None,
        rescale: bool = True,
        tolerance: float = 1e-5,
        max_iterations: int = 100,
        inner_iterations: int = 20,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            remainder: the claim about the forward operator, which bounds
                its curvature over the constraint set.
            search: the local search; the default :class:`LocalSearch` if
                omitted.
            rtol: the gap between the outer and the inner value at which
                the bracket counts as closed, relative to the constraint
                set's width along the direction. The minimization stops as
                soon as its bound is that close to the value attained.
            agreement: how many searches from different starts must agree
                before a bracket on an estimated claim counts as closed.
            starts: models the further searches on an estimated claim
                start from, made up to ``agreement`` different starts by
                models spread over the constraint set, as for
                :class:`OptimalityCertificate`.
            rescale: whether each search's data multiplier is scaled to
                the factor that minimizes its own bound, which is where
                the minimization then starts.
            tolerance: the bundle method's gap at which the minimization
                over the data multiplier stops, relative to the constraint
                set's width along the direction. Each concave maximization
                stops at a tenth of it.
            max_iterations: the most data multipliers the dual is bounded
                at, each a concave maximization.
            inner_iterations: the most steps a concave maximization takes.
            n_jobs: worker processes for the searches on an estimated
                claim. Serial by default.

        Raises:
            ValueError: if ``agreement`` or a budget is below one.
        """
        super().__init__(
            remainder,
            search=search,
            rtol=rtol,
            agreement=agreement,
            starts=starts,
            rescale=rescale,
            n_jobs=n_jobs,
        )
        if int(max_iterations) < 1 or int(inner_iterations) < 1:
            raise ValueError("A budget must be at least one iteration.")
        self._tolerance = float(tolerance)
        self._max_iterations = int(max_iterations)
        self._inner_iterations = int(inner_iterations)

    def accepts(self, feasible: "NonlinearFeasiblePropertySet", /) -> bool:
        """Whether the convexified dual can be minimized for the set.

        As for the certificate, and the forward operator must carry a
        second derivative, which the concave maximization applies.
        """
        return bool(
            feasible.forward_operator.has_second_derivative
            and super().accepts(feasible)
        )

    def _required(self, feasible: "NonlinearFeasiblePropertySet") -> CurvatureBound:
        curvature = super()._required(feasible)
        if not feasible.forward_operator.has_second_derivative:
            raise TypeError(
                "The forward operator carries no second derivative, which the "
                "concave maximization inside the convexified dual applies; "
                "OptimalityCertificate needs the derivative alone."
            )
        return curvature

    def minimize(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        /,
        *,
        multiplier: Any = None,
        model: Any = None,
    ) -> ConvexifiedSupportResult:
        """The convexified dual minimized from a given multiplier, with no local search.

        An outer value alone, from any start: ``inner`` is attained only
        where the model the last concave maximization ended at happens to
        be feasible, and is minus infinity otherwise.

        Args:
            feasible: the set, whose constraint set must be a ball or a
                bounded ellipsoid with its covariance.
            direction: the direction in the property space.
            multiplier: the data multiplier to start from; zero if omitted,
                where the bound is the constraint set's own.
            model: the model the first concave maximization starts from;
                the constraint set's center if omitted.

        Returns:
            The bound, with the counts of the minimization.

        Raises:
            TypeError: as for :meth:`support`.
            ValueError: if the property operator's adjoint annihilates the
                direction.
        """
        curvature = self._required(feasible)
        feasible = feasible._over_a_ball()
        space, data_space = feasible.model_space, feasible.data_space
        pulled = feasible.property_operator.adjoint(direction)
        if space.norm(pulled) == 0.0:
            raise ValueError("The direction is annihilated by the property operator.")
        prior = feasible.prior
        if multiplier is None:
            multiplier = data_space.zero()
        reach = feasible._reach(pulled)
        alone = float(space.inner_product(pulled, prior.center)) + 0.5 * reach
        run = self._minimized(
            feasible,
            pulled,
            curvature,
            multiplier=multiplier,
            model=prior.center if model is None else model,
            length=float(data_space.norm(multiplier)),
            floor=float("-inf"),
            reach=reach,
        )
        bound = {
            "value": alone,
            "multiplier": data_space.zero(),
            "multipliers": None,
            "prior_multiplier": float("nan"),
            "curvature": float("nan"),
            "scale": 1.0,
        }
        inner, checked, spent = float("-inf"), None, 0
        if run is not None:
            bound["run"] = run
            if run["value"] < alone:
                bound.update(value=run["value"], multiplier=run["multiplier"])
            inner, checked, spent = self._attained(feasible, pulled, run["model"], None)
        return self._result(
            bound,
            value=bound["value"],
            inner=inner,
            model=checked,
            reach=reach,
            certified=self._certifies(feasible, curvature),
            agreeing=0,
            enough=self._certifies(feasible, curvature),
            searches=0,
            evaluations=spent,
        )

    def _lowered(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        direction: Any,
        pulled: Any,
        curvature: CurvatureBound,
        bounds: list[dict[str, Any]],
        *,
        further: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The least of the searches' bounds, lowered by the minimization where the bracket is open.

        Where the minimization leaves the bracket open, the model its
        concave maximization ended at is where the convexified problem puts
        the maximizer, and with ``further`` a local search from it is run:
        a search that had stopped at a local maximum short of the global
        one is overtaken there, and the new answer's own certificate is one
        more bound.
        """
        least = min(bounds, key=lambda bound: bound["value"])
        best = max(bounds, key=lambda bound: bound["inner"])
        reach = feasible._reach(pulled)
        inner = best["inner"]
        closed = least["value"] - inner <= self._rtol * reach
        contradicted = inner > least["value"] + _AUDIT_SHARE * reach
        if closed or contradicted:
            return least, bounds
        run = self._minimized(
            feasible,
            pulled,
            curvature,
            multiplier=least["multiplier"],
            model=least["at"] if best["model"] is None else best["model"],
            length=float(feasible.data_space.norm(least["unscaled"])),
            floor=inner,
            reach=reach,
        )
        if run is None:
            return least, bounds
        lowered = {**least, "run": run, "first": least["value"]}
        if run["value"] < least["value"]:
            lowered.update(value=run["value"], multiplier=run["multiplier"])
        still_open = lowered["value"] - inner > self._rtol * reach
        if further and still_open and run["upward"] <= _UPWARD_SHARE:
            search = self._search or LocalSearch()
            again = self._bound(
                feasible,
                pulled,
                curvature,
                search.support(feasible, direction, run["model"]),
                run["model"],
            )
            bounds = [*bounds, again]
            if again["value"] < lowered["value"]:
                lowered = {**again, "run": run, "first": least["value"]}
        return lowered, bounds

    def _contradicting(self, bound: dict[str, Any]) -> list[Any]:
        """The model at which a concave maximization met curvature upward, where one did."""
        run = bound.get("run")
        if run is None or run["upward_at"] is None:
            return []
        return [run["upward_at"]] if run["upward"] > _UPWARD_SHARE else []

    def _minimized(
        self,
        feasible: "NonlinearFeasiblePropertySet",
        pulled: Any,
        curvature: CurvatureBound,
        *,
        multiplier: Any,
        model: Any,
        length: float,
        floor: float,
        reach: float,
    ) -> dict[str, Any] | None:
        """The minimization from a multiplier and a model: the least bound met and what it cost, or None where it met none, the forward operator not evaluating to begin or the curvature bound not being finite at the first multiplier."""
        from ..numerics.convex import ProximalBundleMethod

        space, data_space = feasible.model_space, feasible.data_space
        prior = feasible.prior
        cost = _ConvexifiedCost(
            feasible,
            pulled,
            curvature,
            model=prior.project(model),
            tolerance=0.1 * self._tolerance * reach,
            max_iterations=self._inner_iterations,
            floor=floor,
            close=self._rtol * reach,
        )
        # The dual's values lie within the constraint set's width of its
        # center's property; measured from the width below it they are of
        # the width's size, which is then what the bundle's relative
        # tolerance is relative to.
        shift = reach - float(space.inner_product(pulled, prior.center))
        functional = Functional.from_callables(
            data_space,
            lambda certificate: cost.at(certificate)[0] + shift,
            gradient=lambda certificate: cost.at(certificate)[1],
        )
        finished = False
        try:
            _, slope = cost.at(multiplier)
            steep = float(data_space.norm(slope))
            # A first step of a fraction of the multiplier's own size along
            # the subgradient; with no multiplier to measure by, the step
            # that takes the linearization down by the width.
            first = _FIRST_STEP * length if length > 0.0 else reach / max(steep, 1e-300)
            if steep == 0.0 or 0.5 * steep * first <= self._tolerance * reach:
                # The decrease that step could make is within the
                # tolerance: the start is the minimum as far as the
                # tolerance tells. A bundle method given so flat a start
                # takes its weight for too heavy and steps far away.
                finished = True
            elif self._max_iterations > 1:
                weight = steep / first
                method = ProximalBundleMethod(
                    weight=weight,
                    tolerance=self._tolerance,
                    max_iterations=self._max_iterations - 1,
                )
                finished = bool(
                    method.minimize(
                        functional,
                        multiplier,
                        subgradient=lambda certificate: cost.at(certificate)[1],
                    ).converged
                )
        except _Stopped:
            finished = not cost.unbounded
        except EvaluationError:
            pass
        if cost.best is None:
            return None
        return {
            **cost.best,
            "finished": finished,
            "unbounded": cost.unbounded,
            "upward_at": cost.upward_at,
            "iterations": cost.iterations,
            "inner_iterations": cost.inner_iterations,
            "evaluations": cost.evaluations,
            "derivative_applications": cost.derivative_applications,
            "hessian_applications": cost.hessian_applications,
            "upward": cost.upward,
        }

    def _finished(
        self,
        result: OptimalitySupportResult,
        bound: dict[str, Any],
        *,
        closed: bool,
        enough: bool,
    ) -> ConvexifiedSupportResult:
        """The certificate's result with the minimization's bound, counts and verdict."""
        fields = {name: getattr(result, name) for name in result.__dataclass_fields__}
        run = bound.get("run")
        if run is None:
            return ConvexifiedSupportResult(**fields, first_value=result.value)
        upward = run["upward"] > _UPWARD_SHARE
        if upward:
            fields["refuted"], fields["converged"] = True, False
            fields["message"] = (
                "the function the curvature bound makes concave curved upward "
                "at a model of the constraint set, which contradicts the bound"
            )
        elif not result.refuted and not closed:
            if run["unbounded"]:
                fields["message"] = (
                    "the minimization of the convexified dual came to a data "
                    "multiplier at which the curvature bound is not finite, "
                    "where the dual bounds nothing, and stopped with the "
                    "least bound met before"
                )
            elif not run["finished"]:
                fields["message"] = (
                    "the minimization of the convexified dual stopped at its "
                    "budget with the bracket open"
                )
            elif result.extremal_model is None:
                fields["message"] = (
                    "the convexified dual was minimized to its tolerance; no "
                    "checked model stands against the bound"
                )
            else:
                fields["message"] = (
                    "the convexified dual was minimized to its tolerance and "
                    "stays above the value attained: the dual's own gap over "
                    "the whole constraint set, or a maximum no search has "
                    "found, which a search over cells tells apart"
                )
        fields["evaluations"] = int(result.evaluations) + int(run["evaluations"])
        return ConvexifiedSupportResult(
            **fields,
            iterations=int(run["iterations"]),
            inner_iterations=int(run["inner_iterations"]),
            dual_evaluations=int(run["evaluations"]),
            derivative_applications=int(run["derivative_applications"]),
            hessian_applications=int(run["hessian_applications"]),
            first_value=float(bound.get("first", result.value)),
            dual_curvature=float(run["kappa"]),
            upward_curvature=float(run["upward"]),
        )

    def __repr__(self) -> str:
        return (
            f"ConvexifiedDual(rtol={self._rtol}, tolerance={self._tolerance}, "
            f"max_iterations={self._max_iterations})"
        )


class NonlinearFeasiblePropertySet(Subset):
    """``T({m in prior : d − F(m) in noise})`` for a nonlinear ``F``, known by its points.

    The property values of every model that lies in a convex constraint set
    and fits the data, through a nonlinear forward operator, to within a
    convex noise set. The set lives in the property space and is in general
    neither convex nor connected. Its **support** in a direction is the
    supremum of the direction's inner product over the set, which is the
    support of its convex hull and describes the set only that far.

    Without a remainder claim every probe here answers from inside, through
    a :class:`LocalSearch`: it exhibits a model, checked by evaluating the
    forward operator to lie in the prior and fit the data, and reports what
    that model proves. A support result's ``inner`` is attained and its
    ``value``, the outer bound, is infinite; an inclusion result's
    ``level`` is attained and its ``lower_bound`` is minus infinity. An
    answer is local to its start: :meth:`support_results` runs one search
    per start, and the spread of their answers is the first sign of a set
    in several parts.

    .. code-block:: python

        feasible = NonlinearFeasiblePropertySet(F, T, prior, data, noise=noise)
        feasible.fitting_model()                 # some model that fits
        feasible.support_result(direction)       # the farthest found, checked
        feasible.support_results(direction, starts)
        feasible.support_sweep(directions, n_jobs=4)  # one search per direction
        feasible.inclusion_result(value)         # a proof of membership, or none
        feasible.linearized(model)               # the linearized problem's convex set
        feasible.support_result(direction, via=OptimalityCertificate(remainder))
        feasible.support_result(direction, via=ConvexifiedDual(remainder))

    Both sets must carry a level function with a gradient, which is how they
    enter a smooth search; a ball and an ellipsoid do. Exact data are not
    taken: a noise set that is a single point leaves a search no interior to
    work in, and a small ball about it is the alternative.

    Given a remainder claim, the set also answers from outside, and
    :meth:`support_result` with no algorithm named goes as far as it must
    to close the bracket: a local search; the certificate of global
    optimality at its answer (:class:`OptimalityCertificate`), which closes
    the bracket at one further evaluation when the problem is concave about
    the search's answer; where it does not, the dual convexified over the
    constraint set, minimized from the certificate's multiplier
    (:class:`ConvexifiedDual`); and where the bracket is still open, a
    search over cells (:class:`BranchAndPrune`). The least outer value so
    far caps that search's first cell only where it could have stood as an
    answer itself: on a certified claim, or on an estimated one with the
    searches from different starts in agreement, and never on a claim
    that was contradicted. A contradiction met on the way is kept: the
    claim is enlarged to hold what contradicted it, where it can be, and
    the result counts that among its repairs; where it cannot, the result
    is marked refuted. ``via=`` names any one of the algorithms instead.
    """

    def __init__(
        self,
        forward: Operator,
        property_operator: LinearOperator,
        prior: ConvexSet | SublevelSet,
        data: Any,
        /,
        *,
        noise: ConvexSet | SublevelSet,
        solver: LinearSolver | None = None,
        dense_limit: int = 256,
        remainder: RemainderBound | None = None,
        branch: "BranchAndPrune | None" = None,
    ) -> None:
        """
        Args:
            forward: ``F``, the forward operator, with a derivative.
            property_operator: ``T``, the property operator, acting on the
                model space.
            prior: the constraint set on the model space: a convex set, or
                a ``SublevelSet`` of a convex functional, taken as convex
                on the caller's word.
            data: the observations.
            noise: the confidence set on the data space, likewise.
            solver: how the linearized sets invert the operators they
                build; conjugate gradients by default.
            dense_limit: the largest data dimension at which the operator
                linearized on a cell is held as a matrix. Assembling it
                costs one application of the derivative's adjoint per
                datum, and a cell's dual applies the operator and its
                adjoint some hundreds of times, so with a few hundred data
                or fewer the matrix is the cheaper route.
            remainder: a claim about how far the forward operator departs
                from its linearization, certified or estimated, which the
                probes named by no algorithm use to bound the set from
                outside. Without one they answer from inside alone.
            branch: the search over cells those probes fall back on where
                a certificate of global optimality leaves the bracket open;
                ``BranchAndPrune(remainder)`` with its defaults if omitted.
                A claim whose slab directions are many, such as one for a
                function under line integrals, wants one cut along a few
                chosen directions. Its claim is the remainder claim, which
                may then be omitted.

        Raises:
            ValueError: if an operator or a set is on the wrong space, the
                noise set is a single point, or the search over cells rests
                on a claim other than the remainder claim.
            TypeError: if the forward operator carries no derivative, a set
                is not convex or has no level function with a gradient, or
                the claim is not a remainder bound.
        """
        super().__init__(property_operator.codomain)
        if not forward.has_derivative:
            raise TypeError("The forward operator must carry a derivative.")
        if property_operator.domain != forward.domain:
            raise ValueError("The property operator must act on the model space.")
        for subset, space, name in (
            (prior, forward.domain, "constraint"),
            (noise, forward.codomain, "noise"),
        ):
            if not isinstance(subset, (ConvexSet, SublevelSet)):
                raise TypeError(
                    f"The {name} set must be a ConvexSet, or a SublevelSet of "
                    "a convex functional."
                )
            if subset.domain != space:
                raise ValueError(f"The {name} set lies in the wrong space.")
            if not subset.has_smooth_level_function:
                raise TypeError(
                    f"The {name} set must carry a level function with a "
                    "gradient to enter a local search; a ball and an "
                    "ellipsoid do."
                )
        if _is_point(noise):
            raise ValueError(
                "Exact data are not taken: a noise set that is a single point "
                "leaves a local search no interior. Use a small ball about it."
            )
        if remainder is not None and not isinstance(remainder, RemainderBound):
            raise TypeError("The remainder claim must be a RemainderBound.")
        if branch is not None:
            if remainder is None:
                remainder = branch.remainder
            elif branch.remainder is not remainder:
                raise ValueError(
                    "The search over cells must rest on the remainder claim, "
                    "whose certificate's outer value caps it."
                )
        self._remainder = remainder
        self._branch = branch
        self._forward = forward
        # What every evaluation here goes through: a value that is not
        # finite is a model the operator cannot evaluate.
        self._evaluated = _checked(forward)
        self._property_operator = property_operator
        self._prior = prior
        self._noise = noise
        self._data = data
        self._solver = solver
        self._dense_limit = int(dense_limit)
        self._prior_level = prior.level_function()
        self._noise_level = noise.level_function()
        self._cache: dict[Any, Any] = {}
        # The set as it was given, where this one is that set posed anew
        # over a ball: its constraint set is the one a reported model is
        # checked against.
        self._posed_from: NonlinearFeasiblePropertySet | None = None

    # ----------------------------------------------------------------- #
    #                              Structure                             #
    # ----------------------------------------------------------------- #

    @property
    def forward_operator(self) -> Operator:
        """``F``, the forward operator."""
        return self._forward

    @property
    def property_operator(self) -> LinearOperator:
        """``T``, the property operator."""
        return self._property_operator

    @property
    def prior(self) -> ConvexSet | SublevelSet:
        """The constraint set on the model space."""
        return self._prior

    @property
    def noise(self) -> ConvexSet | SublevelSet:
        """The confidence set on the data space."""
        return self._noise

    @property
    def data(self) -> Any:
        """The observations."""
        return self._data

    @property
    def model_space(self) -> HilbertSpace:
        """The model space, which ``F`` and ``T`` act on."""
        return self._forward.domain

    @property
    def data_space(self) -> HilbertSpace:
        """The data space."""
        return self._forward.codomain

    @property
    def level(self) -> float:
        """The prior's own level, which an inclusion result's level is read against."""
        return float(self._prior.level)

    @property
    def remainder(self) -> RemainderBound | None:
        """The claim the probes named by no algorithm bound the set from outside with, if one was given."""
        return self._remainder

    def with_data(self, data: Any, /) -> "NonlinearFeasiblePropertySet":
        """The set for other data, on the same operators, sets and claim."""
        return NonlinearFeasiblePropertySet(
            self._forward,
            self._property_operator,
            self._prior,
            data,
            noise=self._noise,
            solver=self._solver,
            dense_limit=self._dense_limit,
            remainder=self._remainder,
            branch=self._branch,
        )

    @property
    def has_membership(self) -> bool:
        """False: membership is proved by exhibiting a model, and not otherwise decided."""
        return False

    def contains(self, x: Any, /, *, rtol: float = 1e-9) -> bool:
        """Not decided by a search from inside.

        Args:
            x: a property value.
            rtol: unused.

        Raises:
            NotImplementedError: always. A model with the property proves
                membership and the lack of one proves nothing;
                :meth:`inclusion_result` reports which was found.
        """
        raise NotImplementedError(
            "Membership of a nonlinear feasible set is proved by a model and "
            "not decided without one; inclusion_result() reports what a local "
            "search found."
        )

    # ----------------------------------------------------------------- #
    #                         Checks by evaluation                       #
    # ----------------------------------------------------------------- #

    def residual(self, model: Any, /) -> Any:
        """``d − F(m)``, the part of the data a model leaves to the noise.

        Raises:
            EvaluationError: if the forward operator cannot be evaluated at
                the model, or returns a value that is not finite.
        """
        return self.data_space.subtract(self._data, self._evaluated(model))

    def fits(self, model: Any, /) -> bool:
        """Whether a model's residual lies in the noise set, by evaluating ``F``.

        Decided by the noise set's own membership test at no tolerance. A
        model the forward operator cannot evaluate, or at which it returns a
        value that is not finite, fits nothing.
        """
        try:
            residual = self.residual(model)
        except EvaluationError:
            return False
        return bool(self._noise.contains(residual, rtol=0.0))

    def is_feasible(self, model: Any, /) -> bool:
        """Whether a model lies in the prior and fits the data, by evaluation.

        The check every reported model has passed: both sets' own membership
        tests at no tolerance, the noise set's on ``d − F(m)``.
        """
        return bool(self._prior.contains(model, rtol=0.0)) and self.fits(model)

    # ----------------------------------------------------------------- #
    #                         Pieces of a search                         #
    # ----------------------------------------------------------------- #

    def _over_a_ball(self) -> "NonlinearFeasiblePropertySet | None":
        """This set with a ball as its constraint set, where it can be posed so.

        Itself over a ball. Over a bounded ellipsoid
        ``(m − m_0, P (m − m_0)) <= 1`` given with its covariance, the same
        set posed on the model space with ``P`` as its inner product, where
        the ellipsoid is the unit ball about ``m_0``: the same vectors, the
        same forward and property operators with their adjoints taken in
        the new metric, and so the same feasible models and property
        values. None for any other constraint set.

        The adjoints in the new metric are taken through the covariance,
        as the precision's inverse. What is worked out on the set posed so
        is exact as far as the two are inverse to each other, which is to
        rounding for a certified value to be one. The two sets' membership
        tests can also differ by rounding on the boundary, and a model is
        reported only once the set as given holds it.
        """
        prior = self._prior
        if isinstance(prior, Ball):
            return self
        if not (
            isinstance(prior, Ellipsoid)
            and prior.is_bounded
            and prior.covariance is not None
        ):
            return None

        def build() -> NonlinearFeasiblePropertySet:
            weighted, lift = _in_the_metric_of(prior)
            inclusion = LinearOperator.from_callables(
                weighted, self.model_space, lambda vector: vector, adjoint=lift
            )
            posed = NonlinearFeasiblePropertySet(
                self._forward @ inclusion,
                self._property_operator @ inclusion,
                Ball(weighted, radius=1.0, center=prior.center),
                self._data,
                noise=self._noise,
                solver=self._solver,
                dense_limit=self._dense_limit,
            )
            posed._posed_from = self
            return posed

        if "over a ball" not in self._cache:
            self._cache["over a ball"] = build()
        return self._cache["over a ball"]

    def _reach(self, pulled: Any) -> float:
        """The prior's width along a model-space direction, or the direction's norm."""
        space = self.model_space
        if _computes_support(self._prior):
            support = _support_of(self._prior)
            width = float(support(pulled)) + float(support(space.negative(pulled)))
            if np.isfinite(width) and width > 0.0:
                return width
        return float(space.norm(pulled))

    def _half_reach(self, vector: Any, center: Any) -> float:
        """The largest ``|(v, m − center)|`` over the prior, from its support function."""
        space = self.model_space
        if not _computes_support(self._prior):
            raise TypeError(
                "The constraint set must have a support function to read its "
                "reach along a slab direction from."
            )
        support = _support_of(self._prior)
        offset = float(space.inner_product(vector, center))
        reach = max(
            float(support(vector)) - offset,
            float(support(space.negative(vector))) + offset,
        )
        if not np.isfinite(reach) or reach <= 0.0:
            raise ValueError("The constraint set is unbounded along a slab direction.")
        return reach

    def _constraints(self, margin: float) -> tuple[Functional, Functional]:
        """The two sets, shrunk by a margin, as functionals held at or below zero."""

        def build() -> tuple[Functional, Functional]:
            data_space = self.data_space
            prior_scale = _scale_of(self.level)
            noise_scale = _scale_of(float(self._noise.level))
            flip = AffineOperator(
                LinearOperator.identity(data_space) * (-1.0), self._data
            )
            misfit = _finite_gradient(self._noise_level @ (flip @ self._evaluated))
            return (
                _rescaled(
                    self._prior_level,
                    1.0 / prior_scale,
                    self.level / prior_scale - margin,
                ),
                _rescaled(
                    misfit,
                    1.0 / noise_scale,
                    float(self._noise.level) / noise_scale - margin,
                ),
            )

        key = ("constraints", margin)
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def _certificate(self, model: Any, multiplier: float) -> Any:
        """The noise constraint's multiplier as a vector of the data space.

        At a constrained stationary point ``T*q == F'(m)* λ`` plus a normal
        to the prior, with ``−λ`` a normal to the noise set at the
        residual: the multiplier times the gradient of the noise set's
        scaled level function there.
        """
        data_space = self.data_space
        gradient = self._noise_level.gradient(self.residual(model))
        return data_space.scale(
            -multiplier / _scale_of(float(self._noise.level)), gradient
        )

    def _property_rows(self) -> tuple[list[Any], list[float]]:
        """``T* e_i`` for the property space's basis, and the prior's width along each."""
        if "rows" not in self._cache:
            space = self.domain
            rows = [
                self._property_operator.adjoint(space.basis_vector(i))
                for i in range(space.dim)
            ]
            self._cache["rows"] = (rows, [self._reach(row) for row in rows])
        return self._cache["rows"]

    def _with_property(self, value: Any) -> AffineOperator:
        """``z -> m_p + N z``: the models whose property is ``value``, parameterized by the model space.

        ``m_p`` is the smallest model with the property and ``N`` the
        orthogonal projector onto the property operator's kernel, both in
        the model space's metric, through the Gram matrix of the rows
        ``T* e_i``.
        """
        space, property_space = self.model_space, self.domain
        rows, _ = self._property_rows()
        if "gram" not in self._cache:
            self._cache["gram"] = np.array(
                [[space.inner_product(a, b) for b in rows] for a in rows]
            )
        gram = self._cache["gram"]

        def combine(right: np.ndarray) -> Any:
            weights = np.linalg.lstsq(gram, right, rcond=None)[0]
            out = space.zero()
            for weight, row in zip(weights, rows):
                out = space.axpy(float(weight), row, out)
            return out

        def project(vector: Any) -> Any:
            along = np.array([space.inner_product(row, vector) for row in rows])
            return space.subtract(vector, combine(along))

        offsets = np.array(
            [
                property_space.inner_product(property_space.basis_vector(i), value)
                for i in range(property_space.dim)
            ]
        )
        return AffineOperator(
            LinearOperator.self_adjoint(space, project), combine(offsets)
        )

    def _default_start(self) -> Any:
        prior = self._prior
        if isinstance(prior, (Ball, Ellipsoid)):
            return prior.center
        return self.model_space.zero()

    # ----------------------------------------------------------------- #
    #                               Probes                               #
    # ----------------------------------------------------------------- #

    def fitting_result(
        self, /, *, start: Any = None, via: LocalSearch | None = None
    ) -> InclusionResult:
        """The fitting model closest to the prior's center that a local search finds.

        Args:
            start: the model to search from; the prior's center, or the
                zero model for a prior without one, if omitted.
            via: the search, with its own tuning; the default
                :class:`LocalSearch` if omitted.

        Returns:
            The result; see :meth:`LocalSearch.feasibility`.
        """
        default = start is None and via is None
        if default and "fitting" in self._cache:
            return self._cache["fitting"]
        result = (via or LocalSearch()).feasibility(
            self, self._default_start() if start is None else start
        )
        if default:
            self._cache["fitting"] = result
        return result

    def fitting_model(
        self, /, *, start: Any = None, via: LocalSearch | None = None
    ) -> Any:
        """A model in the prior that fits the data, found by a local search.

        Args:
            start: the model to search from; see :meth:`fitting_result`.
            via: the search; the default :class:`LocalSearch` if omitted.

        Returns:
            The model, checked to lie in the prior and fit the data.

        Raises:
            ValueError: if the search found no such model, which does not
                show the feasible set empty: another start may find one.
        """
        result = self.fitting_result(start=start, via=via)
        model = result.fitting_model
        if model is None or not self._prior.contains(model, rtol=0.0):
            raise ValueError(
                "The local search found no model inside the prior set that "
                f"fits the data ({result.message}). That does not show the "
                "feasible set empty; another start may find one."
            )
        return model

    def linearized(self, model: Any, /) -> FeasiblePropertySet:
        """The feasible property set of the problem linearized about a model.

        The convex set built on the derivative ``A == F'(m*)`` with the data
        shifted to ``d − F(m*) + A m*``, the constraint and noise sets as
        they are: exact for the linearized problem, and neither inside nor
        outside the real one.

        Args:
            model: ``m*``, the linearization point.
        """
        return self._linearized(self._evaluated.at(model))

    def _linearized(self, linearization: Linearization) -> FeasiblePropertySet:
        data_space = self.data_space
        derivative = self._held(linearization).derivative
        structure = FeasibleStructure(
            derivative,
            self._property_operator,
            self._prior,
            noise=self._noise,
            solver=self._solver,
        )
        shifted = data_space.add(
            data_space.subtract(self._data, linearization.value),
            derivative(linearization.point),
        )
        return FeasiblePropertySet.from_structure(structure, shifted)

    def _linearized_step(self, direction: Any, model: Any) -> Any | None:
        """The extremal model, in a direction, of the problem linearized about a model.

        None when the linearized set is empty or exhibits no model, as it
        may be about a model that does not fit, or when the forward
        operator cannot be evaluated at the model.
        """
        try:
            return self.linearized(model).support_result(direction).extremal_model
        except (ValueError, ConvergenceError, EvaluationError):
            return None

    def support_result(
        self,
        direction: Any,
        /,
        *,
        start: Any = None,
        via: "LocalSearch | OptimalityCertificate | BranchAndPrune | None" = None,
    ) -> SupportResult:
        """The support in a direction: from inside by a local search, or from both sides.

        With no algorithm named and no remainder claim held, one
        :class:`LocalSearch`, whose answer is a checked model and no bound
        from outside. With a claim held, as far along four steps as the
        bracket needs to close: the local search; its certificate of global
        optimality, where the constraint set is a ball or an ellipsoid with
        its covariance and the claim bounds the curvature over it; the
        dual convexified over the constraint set, minimized from the
        certificate's multiplier, where the forward operator also carries a
        second derivative; and a search over cells on the claim where the
        bracket is still open, starting from the best model. A step the
        problem does not admit is passed over: the certificate for another
        constraint set, the convexified dual without a second derivative,
        the search over cells for a claim that names no slab directions,
        where none was given at construction, or a noise set that is not a
        ball.

        The least outer value of the steps before caps the search over
        cells only where it could have stood as an answer: the claim is
        certified, or it is estimated and the searches from different
        starts agreed, and nothing contradicted it. An outer value on an
        estimated claim whose searches disagreed is not passed on, since it
        would close at once a bracket the certificate itself withheld; the
        search over cells then runs with its own audit and repairs. A
        contradiction of the claim met at any step is not lost either.
        Where the claim can take in what contradicted it
        (:meth:`RemainderBound.including`), the search over cells runs on
        the claim so enlarged and its result counts that among its
        ``repairs``; where it cannot, the search runs for the value it
        attains and the result is marked ``refuted`` and not converged.

        The convexified dual is not passed over where the certificate's
        bound was poor: its cost is a budget of concave maximizations, small
        against a search over cells, and its bound caps that search, which
        matters whenever the search stops at its own budget.

        ``via=`` names one algorithm: a :class:`LocalSearch` with its own
        tuning, an :class:`OptimalityCertificate`, a
        :class:`ConvexifiedDual`, or a :class:`BranchAndPrune`, which
        returns a bracket on the support of the whole set as good as the
        remainder claim it is given.

        Args:
            direction: the direction in the property space.
            start: the model to search from; :meth:`fitting_model` if
                omitted.
            via: the algorithm; see above.

        Returns:
            The result, with ``inner`` attained by ``extremal_model``.
            ``value`` is infinite from a local search, and the outer bound
            otherwise; see :meth:`LocalSearch.support`,
            :meth:`OptimalityCertificate.support`, which
            :class:`ConvexifiedDual` shares, and
            :meth:`BranchAndPrune.support`.

        Raises:
            ValueError: if a local search is given no start and no fitting
                model is found to start from.
        """
        if isinstance(via, (BranchAndPrune, OptimalityCertificate)):
            return via.support(self, direction, start)
        if via is None and self._remainder is not None:
            return self._cascade(direction, start)
        origin = self.fitting_model() if start is None else start
        return (via or LocalSearch()).support(self, direction, origin)

    def _searches_over_cells(self) -> bool:
        """Whether a search over cells on the held claim is possible here."""
        return (
            self._remainder is not None
            and (
                self._branch is not None
                or self._remainder.slab_directions() is not None
            )
            and isinstance(self._noise, Ball)
            and _computes_support(self._prior)
        )

    def _cascade(self, direction: Any, start: Any) -> SupportResult:
        """A local search, its certificate, the convexified dual, and a search over cells, as far as the bracket needs."""
        claim = self._remainder
        certificate: OptimalityCertificate = ConvexifiedDual(claim)
        if not certificate.accepts(self):
            certificate = OptimalityCertificate(claim)
        origin = start
        if origin is None:
            fitting = self.fitting_result().fitting_model
            if fitting is not None and self._prior.contains(fitting, rtol=0.0):
                origin = fitting
        first: SupportResult | None = None
        stands, against = False, []
        if certificate.accepts(self):
            first, stands, against = certificate._supported(self, direction, origin)
            if first.converged:
                return first
        elif origin is not None:
            first = LocalSearch().support(self, direction, origin)
        if not self._searches_over_cells():
            if first is not None:
                return first
            return LocalSearch().support(self, direction, self.fitting_model())
        incumbent = None if first is None else first.extremal_model
        branch = self._branch or BranchAndPrune(claim)
        # An outer value caps the search over cells only where it could
        # have stood as the answer; a contradiction of the claim goes with
        # the search, to be repaired there or reported.
        result = branch._support(
            self,
            direction,
            origin if incumbent is None else incumbent,
            cap=first.value if stands else float("inf"),
            incumbent=incumbent,
            contradicted=isinstance(first, CellSupportResult) and first.refuted,
            against=against,
        )
        if first is None:
            return result
        earlier = first.searches if isinstance(first, OptimalitySupportResult) else 1
        return replace(
            result,
            evaluations=int(result.evaluations) + int(first.evaluations),
            searches=int(result.searches) + int(earlier),
        )

    def support_results(
        self,
        direction: Any,
        starts: Sequence[Any],
        /,
        *,
        via: "LocalSearch | OptimalityCertificate | None" = None,
        n_jobs: int | None = None,
    ) -> tuple[SupportResult, ...]:
        """One local search per start, in a direction, each with its certificate where there is one.

        The largest ``inner`` among them is the best bound from inside, and
        answers that differ by more than the searches' tolerance come from
        different local maxima, often different parts of the set.

        With an :class:`OptimalityCertificate`, or with none named and a
        remainder claim held that admits one, each search's answer is
        certified as well: each result's outer value is its own search's,
        every one is audited by the checked models of them all, and on an
        estimated claim a bracket counts as closed only when as many of the
        searches as the certificate asks agree, those from starts within
        the certificate's tolerance of one another, relative to the
        constraint set's radius, counting as one. A :class:`ConvexifiedDual`
        goes on where a bracket is open: its minimization is run once, from
        the least of the searches' bounds, and its bound, which is of the
        whole set, stands in every result whose own was higher, with the
        minimization's counts.

        Args:
            direction: the direction in the property space.
            starts: the models to search from.
            via: the search, or the certificate and its search; the default
                :class:`LocalSearch` if omitted, certified where a claim is
                held.
            n_jobs: worker processes for the searches, which are
                independent. Serial by default.

        Returns:
            The results, in the order of the starts.
        """
        certificate = None
        if isinstance(via, OptimalityCertificate):
            certificate = via
        elif via is None and self._remainder is not None:
            certificate = OptimalityCertificate(self._remainder)
            if not certificate.accepts(self):
                certificate = None
        if certificate is not None:
            search = certificate._search or LocalSearch()
        else:
            search = via or LocalSearch()
        found = tuple(
            parallel_map(
                lambda start: search.support(self, direction, start),
                starts,
                n_jobs=n_jobs,
            )
        )
        if certificate is None:
            return found
        return certificate._each(self, direction, found, tuple(starts))

    def support_sweep(
        self,
        directions: Sequence[Any],
        /,
        *,
        start: Any = None,
        via: "LocalSearch | OptimalityCertificate | BranchAndPrune | None" = None,
        n_jobs: int | None = None,
    ) -> SweepResult:
        """The support in many directions, one :meth:`support_result` each.

        Args:
            directions: the directions in the property space, in the order
                the results are wanted.
            start: the model each search starts from; see
                :meth:`support_result`.
            via: the algorithm, as for :meth:`support_result`; with none
                named, a local search, or the steps that bracket the set
                where a remainder claim is held.
            n_jobs: worker processes over the directions, which are
                independent. Serial by default. A search over cells asked
                for workers of its own runs serially inside one.

        Returns:
            The results, in the order of the directions.
        """
        directions = tuple(directions)
        if start is None:
            # Found once here, and carried to the workers, rather than once
            # in every one.
            if isinstance(via, (BranchAndPrune, OptimalityCertificate)) or (
                via is None and self._remainder is not None
            ):
                self.fitting_result()
            else:
                start = self.fitting_model()
        results = parallel_map(
            lambda direction: self.support_result(direction, start=start, via=via),
            directions,
            n_jobs=n_jobs,
        )
        return SweepResult(directions, tuple(results))

    def inclusion_result(
        self,
        value: Any,
        /,
        *,
        start: Any = None,
        via: "LocalSearch | BranchAndPrune | None" = None,
    ) -> InclusionResult:
        """Whether a property value is in the set: proved by a model, or excluded by a cover.

        By default one :class:`LocalSearch` for the model with the property
        closest to the prior's center: a ``level`` at or below
        :attr:`level` proves the value is in the set, by the
        ``fitting_model`` that has it, and anything else proves nothing.
        ``via=BranchAndPrune(remainder)`` can also prove the value outside,
        by a cover of the prior none of whose cells holds a fitting model
        with the property, given the remainder claim.

        Args:
            value: the property value.
            start: the model to search from; :meth:`fitting_model` if
                omitted.
            via: a :class:`LocalSearch` with its own tuning, or a
                :class:`BranchAndPrune`; the default local search if
                omitted.

        Returns:
            The result; see :meth:`LocalSearch.inclusion` and
            :meth:`BranchAndPrune.inclusion`.

        Raises:
            TypeError: if the property space has no coordinate map.
            ValueError: if a local search is given no start and no fitting
                model is found.
        """
        if isinstance(via, BranchAndPrune):
            return via.inclusion(self, value, start)
        origin = self.fitting_model() if start is None else start
        return (via or LocalSearch()).inclusion(self, value, origin)

    # ----------------------------------------------------------------- #
    #                          The set on a cell                         #
    # ----------------------------------------------------------------- #

    def cell(
        self,
        center: Any,
        /,
        *,
        directions: Sequence[Any] = (),
        half_widths: Sequence[float] | None = None,
        radius: float | None = None,
    ) -> Cell:
        """A cell about a model, held in the prior where the prior is a ball.

        Args:
            center: the model the cell is about.
            directions: the vectors the slabs are taken along.
            half_widths: the half-width of each slab; the prior's reach
                from the center along each direction if omitted, so that
                the cell is the whole prior, cut nowhere yet.
            radius: a bound on the distance of a model of the cell from the
                center, if one is known. A ball prior is the cell's
                :attr:`Cell.ball`, which bounds it across its slabs by the
                prior's own radius wherever its center lies along them.

        Returns:
            The cell.

        Raises:
            TypeError: if the half-widths are left to the prior and it has
                no support function to read its reach from.
            ValueError: if the prior is unbounded along a direction whose
                half-width is left to it.
        """
        space = self.model_space
        if half_widths is None:
            half_widths = [
                self._half_reach(direction, center) for direction in directions
            ]
        return Cell(
            space,
            center,
            directions=directions,
            half_widths=half_widths,
            radius=float("inf") if radius is None else float(radius),
            ball=self._prior if isinstance(self._prior, Ball) else None,
        )

    def _noise_ball(self) -> Ball:
        if not isinstance(self._noise, Ball):
            raise TypeError(
                "The sets on a cell are built for a noise set that is a ball; "
                f"this one is a {type(self._noise).__name__}."
            )
        return self._noise

    def _held(self, linearization: Linearization) -> Linearization:
        """A linearization with its derivative held as a matrix, where the data are few enough.

        Assembled through the adjoint, one application per datum. The
        linearization returned goes with the cell it was made for, to every
        probe of that cell, so that cells handled side by side each keep
        their own.
        """
        derivative = linearization.derivative
        data_space = self.data_space
        if not isinstance(data_space, CoordinateSpace) or not isinstance(
            self.model_space, CoordinateSpace
        ):
            return linearization
        if data_space.dim > self._dense_limit:
            return linearization
        return Linearization(
            linearization.point,
            linearization.value,
            derivative.adjoint.assembled().adjoint,
        )

    def _active_slabs(self, cell: Cell) -> list[int]:
        """The slabs of a cell that cut the prior: those narrower than its reach along them."""
        if not _computes_support(self._prior):
            return list(range(len(cell.directions)))
        return [
            index
            for index, (direction, half_width) in enumerate(
                zip(cell.directions, cell.half_widths)
            )
            if half_width < self._half_reach(direction, cell.center)
        ]

    def _cell_set(
        self,
        cell: Cell,
        linearization: Linearization,
        noise: ConvexSet,
        *,
        pin: Any = None,
        property_operator: LinearOperator | None = None,
        incumbent: tuple[Any, float] | None = None,
    ) -> FeasiblePropertySet:
        """The linearized problem on a cell, with a given noise set.

        ``linearization`` is the operator's about the cell's center, held
        as :meth:`_held` holds it. With ``pin``, a property value, the
        models are further held to have that property exactly: the set is
        then empty exactly when no model of the linearized problem on the
        cell has it. With ``incumbent``, a direction ``q`` of the property
        space and a value ``v`` attained along it, the models are held to
        ``(q, T m) >= v``: only those can beat the value in a support query
        along ``q``. A membership query asks after every model with its
        property, beaten or not, so the two are refused together. With
        ``property_operator``, the set is that operator's image of the same
        models, in place of the property's.

        Raises:
            ValueError: if both ``pin`` and ``incumbent`` are given.
        """
        if pin is not None and incumbent is not None:
            raise ValueError(
                "A cut by an attained value serves a support query only; a "
                "membership query, which pins the property, cannot use it."
            )
        image = (
            self._property_operator if property_operator is None else property_operator
        )
        data_space = self.data_space
        derivative = linearization.derivative
        shifted = data_space.add(
            data_space.subtract(self._data, linearization.value),
            derivative(linearization.point),
        )
        operators, parts, observed = [derivative], [noise], [shifted]
        # The slabs enter as data: the rows (u_j, m) observed at the
        # center's values to within the half-widths. A slab the prior
        # already implies is left out.
        space = self.model_space
        active = self._active_slabs(cell)
        if active:
            chosen = [cell.directions[index] for index in active]
            frame = EuclideanSpace(len(active))

            def value(model: Any) -> np.ndarray:
                return np.array([space.inner_product(u, model) for u in chosen])

            def adjoint(weights: np.ndarray) -> Any:
                out = space.zero()
                for weight, direction in zip(weights, chosen):
                    out = space.axpy(float(weight), direction, out)
                return out

            rows = LinearOperator.from_callables(space, frame, value, adjoint=adjoint)
            operators.append(rows)
            parts.append(
                Zonotope(
                    frame,
                    [frame.basis_vector(j) for j in range(len(active))],
                    lower=-cell.half_widths[active],
                    upper=cell.half_widths[active],
                )
            )
            observed.append(rows(cell.center))
        if pin is not None:
            # The property enters as data too, observed without error.
            operators.append(self._property_operator)
            parts.append(Ball(self.domain, radius=0.0))
            observed.append(pin)
        if incumbent is not None:
            # The property along the direction enters as a datum observed at
            # the attained value, with an error that puts it between that
            # value and the prior's reach.
            along, attained = incumbent
            pulled = self._property_operator.adjoint(along)
            top = float(_support_of(self._prior)(pulled))
            if np.isfinite(top) and np.isfinite(attained):
                line = EuclideanSpace(1)
                operators.append(
                    LinearOperator.from_callables(
                        space,
                        line,
                        lambda model: np.array([space.inner_product(pulled, model)]),
                        adjoint=lambda weights: space.scale(float(weights[0]), pulled),
                    )
                )
                parts.append(
                    Zonotope(
                        line,
                        [line.basis_vector(0)],
                        lower=[min(float(attained) - top, 0.0)],
                        upper=[0.0],
                    )
                )
                observed.append(np.array([float(attained)]))
        if len(operators) == 1:
            structure = FeasibleStructure(
                derivative,
                image,
                self._prior,
                noise=noise,
                solver=self._solver,
            )
            return FeasiblePropertySet.from_structure(structure, shifted)
        forward = ColumnLinearOperator(operators)
        structure = FeasibleStructure(
            forward,
            image,
            self._prior,
            noise=_product_set(forward.codomain, parts),
            solver=self._solver,
        )
        return FeasiblePropertySet.from_structure(structure, tuple(observed))

    def tightened_cell(
        self,
        cell: Cell,
        remainder: RemainderBound,
        /,
        *,
        sweeps: int = 3,
        rtol: float = 1e-6,
        incumbent: tuple[Any, float] | None = None,
        n_jobs: int | None = None,
    ) -> Cell | None:
        """A cell's slabs narrowed to what its feasible models can reach.

        Along each slab direction ``u_j`` the values ``(u_j, m)`` over the
        feasible models of the cell lie within the support, either way, of
        the cell's outer set seen through the slab rows; a slab wider than
        that holds nothing feasible in the excess and is cut back, the
        cell recentred on what is left. A narrower cell has a smaller
        remainder set, hence a smaller outer set, so the cut can be
        repeated. Nothing feasible is lost, given the remainder claim, and
        no cell is added: where the data pin a direction this does at once
        what halving the slab would take many cells to do.

        A sweep is two support solves per slab, each started from the
        origin, so that they are independent of one another and of the
        order they run in.

        Args:
            cell: the cell.
            remainder: the claim about the forward operator over a cell.
            sweeps: how many times at most to go over the slabs; a sweep
                that narrows no slab by a twentieth is the last.
            rtol: the tolerance of the support solves, as a relative gap.
            incumbent: for a support query, a direction ``q`` of the
                property space and a value ``v`` already attained along it.
                The cell is then narrowed to the models with
                ``(q, T m) >= v``, the only ones that can beat the value;
                the models it loses are feasible ones that cannot. Not for
                a membership query, which needs every feasible model with
                a property value however it compares.
            n_jobs: worker processes over a sweep's support solves. Serial
                by default.

        Returns:
            The narrowed cell, or None when the cell's outer set is empty:
            the cell holds no feasible model, given the claim, or with an
            ``incumbent`` none that reaches the value. A cell whose center
            the forward operator cannot be evaluated at is returned as far
            as it was narrowed before it was centered there.

        Raises:
            TypeError: if the noise set is not a ball.
        """
        return self._tightened(
            cell,
            remainder,
            sweeps=sweeps,
            rtol=rtol,
            incumbent=incumbent,
            n_jobs=n_jobs,
            until="narrows",
        )[0]

    def _tightened(
        self,
        cell: Cell,
        remainder: RemainderBound,
        /,
        *,
        sweeps: int,
        rtol: float,
        incumbent: tuple[Any, float] | None,
        n_jobs: int | None,
        until: str,
    ) -> tuple[Cell | None, bool, int, int]:
        """The tightening, with what it cost and whether its last sweep paid.

        ``until`` decides when to stop short of ``sweeps``: ``"narrows"``
        after a sweep that narrows no slab by a twentieth, ``"pays"`` after
        one that does not pay for itself. A sweep over ``k`` slabs costs
        ``2 k`` support solves, as many as ``k`` splits of a cell, each of
        which costs the bounds of two halves and halves one slab. A sweep
        that narrows the slabs by the factors ``r_j`` has done the work of
        ``sum_j log2(1 / r_j)`` such splits, and pays when that is at least
        ``k``: when it narrows the slabs to half on average, as a geometric
        mean. A sweep that shows the cell empty pays.

        Returns:
            The cell, or None for one shown empty; whether the last sweep
            paid; the support solves made; the evaluations of the solves.
        """
        ball = self._noise_ball()
        count = len(cell.directions)
        solves, evaluations, paid = 0, 0, False
        if count == 0:
            return cell, paid, solves, evaluations
        frame = EuclideanSpace(count)
        tasks = [(index, sign) for index in range(count) for sign in (1.0, -1.0)]
        workers = resolve_jobs(n_jobs)
        for _ in range(sweeps):
            try:
                linearization = self._held(self._evaluated.at(cell.center))
            except EvaluationError:
                break
            claimed = remainder.remainder_set(cell)
            if not _bounds_something(claimed):
                # A remainder set that is not finite lets the data cut
                # nothing back.
                break
            linear = self._cell_set(
                cell,
                linearization,
                _grown(ball, claimed),
                property_operator=cell.row_operator(),
                incumbent=incumbent,
            )
            origin = linear.structure.data_space.zero()

            def reach(task: tuple[int, float]) -> tuple[float, int] | None:
                """The outer set's support along a slab row, or None for an empty set."""
                index, sign = task
                try:
                    result = linear.support_result(
                        frame.scale(sign, frame.basis_vector(index)),
                        via=Dual(tolerance=rtol, start=origin),
                    )
                except _Unbounded:
                    return None
                except _OVERFLOWED:
                    # Nothing learned of this side of the slab, which
                    # stays where it is.
                    return float("inf"), 0
                if np.isnan(result.value):
                    return float("inf"), int(result.evaluations)
                return float(result.value), int(result.evaluations)

            if workers > 1:
                found = parallel_map(reach, tasks, n_jobs=workers)
            else:
                found = []
                for task in tasks:
                    found.append(reach(task))
                    if found[-1] is None:
                        break
            solves += len(found)
            if any(item is None for item in found):
                # The dual's certificate of emptiness.
                return None, True, solves, evaluations
            evaluations += sum(spent for _, spent in found)
            at_center = np.array(
                [
                    self.model_space.inner_product(u, cell.center)
                    for u in cell.directions
                ]
            )
            values = np.array([value for value, _ in found]).reshape(count, 2)
            high = np.minimum(at_center + cell.half_widths, values[:, 0])
            low = np.maximum(at_center - cell.half_widths, -values[:, 1])
            if np.any(low > high + 1e-9 * cell.half_widths):
                return None, True, solves, evaluations
            high = np.maximum(high, low)
            halves = np.maximum(0.5 * (high - low), 1e-9 * cell.half_widths)
            narrowed = float(np.min(halves / cell.half_widths))
            paid = float(np.sum(np.log2(cell.half_widths / halves))) >= count
            cell = self.cell(
                cell.point(0.5 * (high + low) - at_center),
                directions=cell.directions,
                half_widths=halves,
            )
            if (until == "pays" and not paid) or (until != "pays" and narrowed > 0.95):
                break
        return cell, paid, solves, evaluations

    def outer_set(
        self, cell: Cell, remainder: RemainderBound, /
    ) -> FeasiblePropertySet:
        """A convex set holding the property of every feasible model of a cell.

        The feasible property set of the problem linearized about the
        cell's center, on the prior cut by the cell's slabs, with the noise
        set grown by the remainder set: a feasible model of the cell has a
        linearized residual that is an error plus a remainder. The set is
        as good as the remainder claim; with a certified claim it contains
        the property of every feasible model of the cell, and an empty one
        shows the cell holds none.

        Args:
            cell: the cell.
            remainder: the claim about the forward operator over the cell.

        Returns:
            The set, with every probe of a linear feasible property set.

        Raises:
            TypeError: if the noise set is not a ball.
            ValueError: if the remainder set claimed over the cell is not
                finite, as a claimed range that overflows gives: the claim
                says nothing of the cell, and the noise set grown by it is
                no set to solve with. The cell's own reach then bounds it,
                as :meth:`cell_support_result` reports.
        """
        claimed = remainder.remainder_set(cell)
        if not _bounds_something(claimed):
            raise ValueError(
                "The remainder set claimed over the cell is not finite, so "
                "the claim says nothing of the cell and there is no outer "
                "set to build on it. A smaller cell, or a claim that is "
                "finite over this one, gives one."
            )
        noise = _grown(self._noise_ball(), claimed)
        return self._cell_set(cell, self._held(self._evaluated.at(cell.center)), noise)

    def inner_set(
        self,
        cell: Cell,
        remainder: RemainderBound,
        /,
        *,
        margin: float = 1e-5,
    ) -> FeasiblePropertySet | None:
        """A convex set of property values that feasible models of a cell attain.

        The linearized problem on the cell with the noise set shrunk by the
        remainder set: a model whose linearized residual stays in the noise
        set whatever remainder is taken from it fits the data through the
        real operator. With a true remainder claim every model of this set
        is feasible, so the set lies inside the nonlinear one; with a false
        one it need not, and a model taken from it is still to be checked.

        Args:
            cell: the cell.
            remainder: the claim about the forward operator over the cell.
            margin: a further fraction of the noise radius given up, so
                that a model on the set's boundary to a solver's tolerance
                is inside.

        Returns:
            The set, or None when the remainder set leaves nothing of the
            noise set: the cell is too large for the claim to say anything
            from inside.

        Raises:
            TypeError: if the noise set is not a ball.
        """
        noise = _shrunk(self._noise_ball(), remainder.remainder_set(cell), margin)
        if noise is None:
            return None
        return self._cell_set(cell, self._held(self._evaluated.at(cell.center)), noise)

    def cell_support_result(
        self,
        direction: Any,
        cell: Cell,
        remainder: RemainderBound,
        /,
        *,
        via: LocalSearch | None = None,
        max_repairs: int = 8,
    ) -> CellSupportResult:
        """The support, in a direction, of the feasible set's part in one cell, from both sides.

        The outer value is the support of :meth:`outer_set`. The inner value
        is attained by a checked model of the cell: the answer of a local
        search kept in the cell, begun from the outer set's extremal model,
        or that model itself where it happens to fit. Every model evaluated
        in the cell also tests the remainder claim: a remainder outside the
        claimed set contradicts it.

        A contradicted claim is repaired where the bound can be enlarged,
        which an estimate from samples can
        (:meth:`RemainderBound.including`): the models that contradict it
        are taken in, the outer value is found again on the larger claim,
        and its extremal model is checked in turn, until no checked model
        contradicts the claim. The local search is run once, since it reads
        the forward operator and not the claim. The result counts the
        repairs and carries the claim it ends on. Where the bound cannot be
        enlarged, or the repairs run out, the result is marked refuted.

        Args:
            direction: the direction in the property space.
            cell: the cell.
            remainder: the claim about the forward operator over the cell.
            via: the local search; the default :class:`LocalSearch` if
                omitted.
            max_repairs: how many times at most to enlarge a contradicted
                claim; zero to report it refuted as it stands.

        The outer value is found by :class:`~pygeoinf.geometry.feasible.Dual`,
        whose every certificate bounds and whose certificate of emptiness is
        the only thing that shows a cell empty. Where the remainder set
        claimed over the cell is not finite, as a claimed range that
        overflows gives, or is too large for a bound to be worked out with,
        the claim says nothing of the cell, and the outer value is the
        cell's own reach along the direction, as in a search over cells:
        a bound that rests on no claim, and is not converged.

        Returns:
            The result; ``value`` is minus infinity when the outer set is
            empty.

        Raises:
            TypeError: if the noise set is not a ball.
            EvaluationError: if the forward operator cannot be evaluated at
                the cell's center, or returns a value there that is not
                finite.
        """
        space, data_space = self.model_space, self.data_space
        ball = self._noise_ball()
        linearization = self._held(self._evaluated.at(cell.center))
        pulled = self._property_operator.adjoint(direction)
        checked: list[tuple[Any, Any]] = []
        searched, repairs, evaluations = None, 0, 0

        def check(model: Any) -> None:
            """Evaluate a model of the cell and the prior, and keep it with its prediction."""
            if model is None:
                return
            if not (
                cell.contains(model, rtol=0.0) and self._prior.contains(model, rtol=0.0)
            ):
                return
            try:
                checked.append((model, self._evaluated(model)))
            except EvaluationError:
                return

        while True:
            claimed, cost = remainder._remainder_set_and_cost(cell)
            evaluations += int(cost)
            outer = None
            if _bounds_something(claimed):
                try:
                    outer = self._cell_set(
                        cell, linearization, _grown(ball, claimed)
                    ).support_result(direction, via=Dual())
                except _Unbounded:
                    return CellSupportResult(
                        value=float("-inf"),
                        inner=float("-inf"),
                        converged=True,
                        algorithm="cell",
                        evaluations=evaluations,
                        certified=self._certifies(remainder),
                        message="no model of the cell fits the data, given the remainder claim",
                        remainder=remainder,
                    )
                except _OVERFLOWED:
                    outer = None
                if outer is not None and np.isnan(outer.value):
                    outer = None
            if outer is not None:
                evaluations += int(outer.evaluations)
                check(outer.extremal_model)
            if searched is None:
                start = None if outer is None else outer.extremal_model
                if start is None or not cell.contains(start):
                    start = cell.center
                searched = (via or LocalSearch()).support(
                    self, direction, start, cell=cell
                )
                evaluations += int(searched.evaluations)
                check(searched.extremal_model)
            if outer is None:
                # The claim says nothing of the cell, and the value rests
                # on none: no model contradicts it.
                against = []
                break
            against = [
                model
                for model, predicted in checked
                if _departs(self._forward, linearization, claimed, model, predicted)
            ]
            if not against or repairs >= max_repairs:
                break
            enlarged = _enlarged(remainder, against)
            if enlarged is None:
                break
            remainder, repairs = enlarged, repairs + 1

        best, attained = None, float("-inf")
        for model, predicted in checked:
            fits = self._noise.contains(
                data_space.subtract(self._data, predicted), rtol=0.0
            )
            along = float(space.inner_product(pulled, model))
            if fits and along > attained:
                best, attained = model, along
        if outer is None:
            reach = float(space.inner_product(pulled, cell.center)) + cell.half_width(
                pulled
            )
            return CellSupportResult(
                value=max(reach, attained),
                inner=attained,
                converged=False,
                algorithm="cell",
                evaluations=evaluations,
                extremal_model=best,
                message="the remainder set claimed over the cell is not finite, "
                "or is too large for a bound to be worked out with: the claim "
                "says nothing of the cell, and the outer value is the cell's "
                "own reach along the direction",
                certified=True,
                repairs=repairs,
                remainder=remainder,
            )
        message = outer.message
        if repairs:
            message += (
                f"; the remainder claim was enlarged {repairs} time(s) to hold "
                "checked models that contradicted it"
            )
        if against:
            message += "; a model of the cell has a remainder outside the claimed set"
        return CellSupportResult(
            value=float(outer.value),
            inner=attained,
            converged=bool(outer.converged),
            algorithm="cell",
            evaluations=evaluations,
            certificate=outer.certificate,
            extremal_model=best,
            message=message,
            certified=self._certifies(remainder),
            refuted=bool(against),
            repairs=repairs,
            remainder=remainder,
        )

    def _certifies(self, remainder: RemainderBound) -> bool:
        """Whether an outer value on a claim is proved, in exact arithmetic.

        The claim must be certified, and the constraint set's support
        function, which the cell's dual reads, in closed form: one computed
        by an optimization of a level function can stop short of the
        supremum, and a bound read from it is an estimate.
        """
        prior = self._prior
        return bool(
            remainder.certified
            and isinstance(prior, ConvexSet)
            and prior.has_support_function
        )

    def __repr__(self) -> str:
        return (
            f"NonlinearFeasiblePropertySet(dim={self.domain.dim}, "
            f"prior={self._prior!r}, noise={self._noise!r})"
        )
