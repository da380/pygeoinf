"""
Pointwise arithmetic on the pairing space, shared by the couplings and the
stages.

The pairing space is a :class:`~pygeoinf.algebra.spaces.HilbertModule`, whose
fields multiply pointwise, or a Euclidean space, whose components are taken
as point values. Where its inner product is the ``L2`` one, multiplication
by a field is self-adjoint. An adjoint is then the product itself, and no
operator needs building for it, which matters in the inner loops of the
free energy's gradient.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..algebra.operators import LinearOperator
from ..algebra.spaces import EuclideanSpace, HilbertModule, HilbertSpace


def pointwise(space: HilbertSpace, function: Callable, x: Any, /) -> Any:
    """``function`` applied at every point of a field."""
    if isinstance(space, HilbertModule):
        return space.apply_pointwise(function, x)
    return np.asarray(function(np.asarray(x)), dtype=float)


def multiply(space: HilbertSpace, x: Any, y: Any, /) -> Any:
    """The pointwise product of two fields."""
    if isinstance(space, HilbertModule):
        return space.multiply(x, y)
    return np.asarray(x) * np.asarray(y)


def multiplication(space: HilbertSpace, f: Any, /) -> LinearOperator:
    """Multiplication by a field, with its adjoint."""
    if isinstance(space, HilbertModule):
        return space.multiplication_operator(f)
    values = np.asarray(f, dtype=float)
    return LinearOperator.self_adjoint(space, lambda x: values * x)


def is_lebesgue(space: HilbertSpace, /) -> bool:
    """Whether multiplication is self-adjoint on the space: a Euclidean
    space, or a module of Sobolev order zero."""
    if isinstance(space, EuclideanSpace):
        return True
    return isinstance(space, HilbertModule) and getattr(space, "order", None) == 0.0


def multiplication_adjoint(space: HilbertSpace, f: Any, a: Any, /) -> Any:
    """``M_f* a``: the product itself where multiplication is self-adjoint,
    through the operator otherwise."""
    if is_lebesgue(space):
        return multiply(space, f, a)
    return multiplication(space, f).adjoint(a)
