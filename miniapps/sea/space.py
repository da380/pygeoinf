"""Sobolev spaces of the sea, backed by MFEM through the extension.

``SeaSpace`` is a ``HilbertSpace`` with no coordinates whose vectors are the
extension's ``Field`` objects: a function's degree-of-freedom values, or the
load ``b`` of the representer ``G^-1 b``, or both. Every operation is one
call into C++, which holds the finite element space, the mass and stiffness
matrices of ``A = 1 + l_s^2 Laplacian`` (natural condition) and the rational
functions of ``A`` that give the inner product.

``H^s`` with ``1 < s < 3/2`` has the inner product ``(A^s u, v)`` in ``L^2``:
the finite element space is a genuine subspace of it, a value at a point is
bounded on it, and it carries no boundary condition. ``L^2`` (order zero)
has the mass matrix as its Gram matrix; it is the space white noise is drawn
from for a prior's factor.

A representer made by an adjoint is held as its load until something reads
its values: the library's data-space products apply the Gram operator to it
straight away, and get the load back with no solve. With ``lazy=False`` the
space computes every Riesz map and Gram product the library asks for, as a
backend that knew nothing of the shortcut would.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
from numpy.random import Generator

from pygeoinf.algebra.operators import LinearOperator
from pygeoinf.algebra.spaces import EuclideanSpace, HilbertSpace, resolve_rng

from .native import mfemfields as mf
from .rational import fractional_power, identity, operator_top

__all__ = [
    "SeaSpace",
    "space_of",
    "sobolev_space",
    "lebesgue_space",
    "point_evaluation",
    "point_norms",
    "PlotGrid",
]


class SeaSpace(HilbertSpace):
    """``H^s`` or ``L^2`` of a domain of the coastal mesh, over the extension's
    vectors, with no coordinates.

    Attributes:
        native: the extension's ``SobolevSpace``.
        family: the operator family its inner product is built on.
        domain: the extension's ``Domain`` (the sea, its interior, the torus).
        hierarchy: the mesh hierarchy the space lives on, its finest level.
        description: what the space is, for printing.
    """

    def __init__(
        self,
        native: Any,
        family: Any,
        domain: Any,
        hierarchy: Any,
        /,
        *,
        description: str,
    ) -> None:
        """
        Args:
            native: the extension's ``SobolevSpace``.
            family: the operator family it is built on.
            domain: its domain.
            hierarchy: its hierarchy.
            description: what it is, for printing.
        """
        self.native = native
        self.family = family
        self.domain = domain
        self.hierarchy = hierarchy
        self.description = description

    @property
    def dim(self) -> int:
        """The number of degrees of freedom of the domain."""
        return self.native.dim

    @property
    def is_function_space(self) -> bool:
        """True: the space discretizes functions on the sea."""
        return True

    @property
    def order(self) -> float:
        """The Sobolev order, zero for ``L^2``."""
        return self.native.order

    def _key(self) -> Hashable:
        return ("SeaSpace", id(self.native))

    def __repr__(self) -> str:
        return f"SeaSpace({self.description}, dim={self.dim})"

    def zero(self) -> Any:
        """A new zero vector."""
        return self.native.zero()

    def copy(self, x: Any) -> Any:
        """An independent copy."""
        return self.native.copy(x)

    def inner_product(self, x: Any, y: Any) -> float:
        """``(x, y)`` in the space's metric: free when either is held as a load."""
        return float(self.native.inner(x, y))

    def axpy(self, a: float, x: Any, y: Any) -> Any:
        """``y += a x`` in place, and return ``y``."""
        self.native.axpy(float(a), x, y)
        return y

    def scale_inplace(self, a: float, x: Any) -> Any:
        """``x *= a`` in place, and return ``x``."""
        self.native.scale(float(a), x)
        return x

    def random(self, *, rng: Generator | None = None) -> Any:
        """Independent standard normal values; only a seed crosses to C++."""
        return self.native.random(int(resolve_rng(rng).integers(2**63)))

    def white_noise(self, *, rng: Generator | None = None) -> Any:
        """White noise in the space's own inner product, covariance ``G^-1``
        in values: the finite element white noise (a load of covariance
        ``M``) through ``A^(-s/2) M^-1``, or ``M^-1`` alone in ``L^2``."""
        return self.native.white_noise(int(resolve_rng(rng).integers(2**63)))

    def values(self, x: Any) -> np.ndarray:
        """A vector's degree-of-freedom values, computed if it is held as a load."""
        return self.native.values(x)

    def from_values(self, values: Any) -> Any:
        """The vector with these degree-of-freedom values."""
        return self.native.from_values(np.ascontiguousarray(values, dtype=float))

    def from_load(self, load: Any) -> Any:
        """The representer of the functional ``x -> load . values(x)``."""
        return self.native.from_load(np.ascontiguousarray(load, dtype=float))


def _family(hierarchy: Any, domain: Any, length: float) -> Any:
    return mf.OperatorFamily(hierarchy, domain, float(length))


def sobolev_space(
    hierarchy: Any,
    /,
    *,
    order: float,
    length: float,
    domain: Any = None,
    lazy: bool = True,
    rational_rtol: float = 1e-9,
    solver_rtol: float = 1e-12,
    threads: int = 1,
) -> SeaSpace:
    """``H^s`` of a domain, ``1 < s < 3/2``, with inner product ``(A^s u, v)``.

    The Riesz map is ``rho(A) A^-1 M^-1`` with ``rho ~ x^-(s - 1)`` on the
    spectrum of ``A``, the Gram product its exact reciprocal ``(M + K)
    rho^-1(A)``, and white noise ``r(A) M^-1 xi`` with ``r ~ x^(-s/2)``.

    Args:
        hierarchy: the mesh hierarchy.
        order: ``s``.
        length: the space's own length ``l_s`` in km.
        domain: the domain, the sea by default.
        lazy: hold representers as their loads.
        rational_rtol: the rational approximations' relative error.
        solver_rtol: every solve's relative residual.
        threads: OpenMP threads for the shifted solves.

    Returns:
        The space.

    Raises:
        ValueError: for an order outside ``(1, 3/2)``.
    """
    if not 1.0 < order < 1.5:
        raise ValueError(
            f"The order must lie strictly between 1 and 3/2, got {order}: above 1 a "
            "value at a point is bounded, and below 3/2 the space carries no boundary "
            "condition and contains the finite element space."
        )
    domain = mf.Domain.SEA if domain is None else domain
    family = _family(hierarchy, domain, length)
    upper = operator_top(family)
    rho = fractional_power(order - 1.0, upper, rtol=rational_rtol)
    noise = fractional_power(order / 2.0, upper, rtol=rational_rtol)
    native = mf.SobolevSpace(
        family,
        float(order),
        rho.reciprocal().native(),
        rho.rational.native(),
        noise.rational.native(),
        rtol=solver_rtol,
        lazy=lazy,
    )
    native.set_threads(int(threads))
    return SeaSpace(
        native,
        family,
        domain,
        hierarchy,
        description=f"H^{order:g}, l_s = {length:g} km, spectrum in [1, {upper:.3g}]",
    )


def lebesgue_space(
    hierarchy: Any,
    /,
    *,
    domain: Any = None,
    family: Any = None,
    lazy: bool = True,
    solver_rtol: float = 1e-12,
) -> SeaSpace:
    """``L^2`` of a domain, the mass matrix its Gram matrix; built on a given
    family (a prior's, whose white noise it carries) or a plain one."""
    domain = mf.Domain.SEA if domain is None else domain
    family = _family(hierarchy, domain, 1.0) if family is None else family
    one = identity().native()
    native = mf.SobolevSpace(family, 0.0, one, one, one, rtol=solver_rtol, lazy=lazy)
    return SeaSpace(native, family, domain, hierarchy, description="L^2")


def point_evaluation(space: SeaSpace, points: Any, /) -> LinearOperator:
    """The values at points, from the space to a Euclidean space: rows of
    basis-function values; the adjoint makes the representer of the
    weighted point loads, held as its load when the space is lazy.

    Raises:
        ValueError: if a point lies outside the space's domain (on land).
    """
    points = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 2))
    located = mf.PointSet(space.hierarchy, space.domain, points)
    missing = np.flatnonzero(located.found() == 0)
    if missing.size:
        raise ValueError(
            f"{missing.size} of the points lie outside the domain, the first at "
            f"{tuple(points[missing[0]])} km."
        )
    data = EuclideanSpace(len(points))

    def apply(x: Any) -> np.ndarray:
        return located.evaluate(space.values(x))

    def adjoint(y: Any) -> Any:
        return space.from_load(located.adjoint(np.ascontiguousarray(y, dtype=float)))

    return LinearOperator.from_callables(space, data, apply, adjoint=adjoint)


def point_norms(space: SeaSpace, points: Any, /) -> np.ndarray:
    """The norm of the value at each point, as a functional on the space:
    ``sqrt(e_p . G^-1 e_p)``, the norm of its representer."""
    evaluation = point_evaluation(space, points)
    norms = []
    for k in range(evaluation.codomain.dim):
        unit = np.zeros(evaluation.codomain.dim)
        unit[k] = 1.0
        representer = evaluation.adjoint(unit)
        norms.append(np.sqrt(space.inner_product(representer, representer)))
    return np.array(norms)


class PlotGrid:
    """A regular grid of points over the map, for figures: the values of a
    space's vectors at the grid's points in its domain, NaN elsewhere.

    Attributes:
        x: the grid's x coordinates, km.
        y: its y coordinates, km.
    """

    def __init__(
        self, space: SeaSpace, lengths: Sequence[float], /, *, spacing: float
    ) -> None:
        """
        Args:
            space: the space whose vectors are drawn.
            lengths: the map's periods, km.
            spacing: the grid's spacing, km.
        """
        self.x = np.arange(0.5 * spacing, lengths[0], spacing)
        self.y = np.arange(0.5 * spacing, lengths[1], spacing)
        xx, yy = np.meshgrid(self.x, self.y)
        points = np.ascontiguousarray(np.column_stack([xx.ravel(), yy.ravel()]))
        self._space = space
        self._located = mf.PointSet(space.hierarchy, space.domain, points)
        self._found = self._located.found().reshape(xx.shape) > 0

    @property
    def found(self) -> np.ndarray:
        """Where the grid's points lie in the domain."""
        return self._found

    def __call__(self, x: Any) -> np.ndarray:
        """The vector's values on the grid, NaN outside the domain."""
        values = self._located.evaluate(self._space.values(x)).reshape(
            self._found.shape
        )
        return np.where(self._found, values, np.nan)

    def from_values(self, values: Any) -> np.ndarray:
        """The same for degree-of-freedom values given as an array."""
        grid = self._located.evaluate(np.ascontiguousarray(values, dtype=float))
        return np.where(self._found, grid.reshape(self._found.shape), np.nan)


def space_of(
    domain: Any, scale: Any, /, *, lazy: bool | None = None, part: Any = None
) -> SeaSpace:
    """The scale's ``H^s`` of a map's sea, or of another part of it (the
    whole torus, for a field drawn over land too)."""
    return sobolev_space(
        domain.hierarchy,
        order=scale.space_order,
        length=scale.space_length,
        domain=part,
        lazy=scale.lazy if lazy is None else lazy,
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )
