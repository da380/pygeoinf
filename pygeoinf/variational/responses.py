"""
The pointwise responses of a displacement: the function ``sigma`` in the
force ``sigma(W u + b)``.

A response is a function of one real variable, applied at every point of a
field. It comes with its first two derivatives and a bound on the first. The
bound certifies the family's contraction. The derivatives are what the free
energy's gradient is built from, so none of them is approximated.

Every response vanishes at zero, so a stage whose coupling and offset are
zero is the identity map.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = ["LinearResponse", "Response", "TanhResponse"]


class Response(ABC):
    """A function of one real variable, applied pointwise, with its first two
    derivatives.

    A subclass supplies the function, its first and second derivatives on
    arrays, and :attr:`lipschitz`. The function must vanish at zero.
    """

    @property
    @abstractmethod
    def lipschitz(self) -> float:
        """A bound on ``|sigma'|`` over the whole line."""

    @abstractmethod
    def value(self, t: np.ndarray, /) -> np.ndarray:
        """``sigma(t)``, elementwise."""

    @abstractmethod
    def derivative(self, t: np.ndarray, /) -> np.ndarray:
        """``sigma'(t)``, elementwise."""

    @abstractmethod
    def second_derivative(self, t: np.ndarray, /) -> np.ndarray:
        """``sigma''(t)``, elementwise."""

    @property
    def is_linear(self) -> bool:
        """Whether ``sigma''`` vanishes identically, so that the second-order
        terms of the gradient can be skipped."""
        return False

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class LinearResponse(Response):
    """``sigma(t) == t``.

    A stage with this response is affine, so the transported reference stays
    Gaussian. This is the Gaussian member of every family, and the one a
    linear problem's posterior is reached with.
    """

    @property
    def lipschitz(self) -> float:
        """One."""
        return 1.0

    @property
    def is_linear(self) -> bool:
        """True."""
        return True

    def value(self, t: np.ndarray, /) -> np.ndarray:
        """``t``."""
        return np.array(t, dtype=float)

    def derivative(self, t: np.ndarray, /) -> np.ndarray:
        """One, everywhere."""
        return np.ones_like(t, dtype=float)

    def second_derivative(self, t: np.ndarray, /) -> np.ndarray:
        """Zero, everywhere."""
        return np.zeros_like(t, dtype=float)


class TanhResponse(Response):
    """``sigma(t) == tanh(t)``: bounded, odd, and of slope one at zero.

    Near zero the stage behaves like the linear one. Far from zero the force
    is bounded, so one stage displaces the model by at most a fixed multiple
    of the reference's scale.
    """

    @property
    def lipschitz(self) -> float:
        """One, the slope at zero."""
        return 1.0

    def value(self, t: np.ndarray, /) -> np.ndarray:
        """``tanh(t)``."""
        return np.tanh(t)

    def derivative(self, t: np.ndarray, /) -> np.ndarray:
        """``1 - tanh(t)^2``."""
        return 1.0 - np.tanh(t) ** 2

    def second_derivative(self, t: np.ndarray, /) -> np.ndarray:
        """``-2 tanh(t) (1 - tanh(t)^2)``."""
        h = np.tanh(t)
        return -2.0 * h * (1.0 - h * h)
