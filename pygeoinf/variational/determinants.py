"""
The Fredholm determinants of the stages, ``log det(I + A)`` with
``A == K R``, and their gradients.

``A`` is the stage's derivative minus the identity: ``K`` applied to the
force's derivative ``R``, an operator from the model space to its dual. It is
trace class, it is not self-adjoint, and the family's construction bounds
its norm by the contraction ``rho < 1``. Both routes here rest on writing a
trace against the reference's covariance as a pairing,
``tr(K B) == E <B xi, xi>`` for ``xi ~ N(0, K)``.

* :class:`ExactDeterminant` takes ``xi_i`` with ``K == sum xi_i (xi_i, .)``
  exactly, from the dense covariance. Then ``det(I + A)`` is
  ``det(I + <R xi_j, xi_i>)``, a determinant as small as the model space
  (Sylvester's identity).
* :class:`ProjectedDeterminant` keeps the leading ``xi_i``, ordered by
  their variance in the pairing space, until what is left out of
  ``log det(I + A)`` is below a tolerance. The response is applied in the
  pairing space, so a direction the reference hardly moves there hardly
  enters the determinant.
* :class:`SeriesDeterminant` takes draws of the reference as Hutchinson
  probes and sums
  ``log det(I + A) == sum_k (-1)^(k+1) tr(A^k) / k``, truncated where the
  contraction makes the remainder negligible.

Each returns its value together with the pairs ``(c_i, w_i, v_i)`` that
represent its gradient: the derivative of the value is
``sum_i c_i <dR w_i, v_i>``, with ``dR`` the change of the force's
derivative. The stage turns these pairs into gradients in its parameters
and its position. For the exact route, ``v_i == xi_i`` and
``w_i == (I + A)^-1 xi_i``, which is ``tr((I + A)^-1 dA)``. For the series,
the pairs differentiate the truncated estimate itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
from numpy.random import Generator

from ..algebra.spaces import CoordinateSpace

__all__ = [
    "ExactDeterminant",
    "LogDeterminant",
    "ProjectedDeterminant",
    "SeriesDeterminant",
]


class LogDeterminant(ABC):
    """How a stage's ``log det(I + A)`` is computed: the probes drawn once per
    draw and stage, and the value with its gradient's pairs at those probes.

    A fit draws the probes once and keeps them, so that the free energy it
    minimizes is one deterministic function of the parameters.
    """

    @abstractmethod
    def probes(self, family: Any, /, *, rng: Generator | None = None) -> list[Any]:
        """The probes for one stage at one draw.

        Args:
            family: the :class:`~pygeoinf.variational.transport.TransportFamily`.
            rng: the generator.

        Returns:
            The probe vectors, of the model space.
        """

    @abstractmethod
    def evaluate(
        self, stage: Any, probes: Sequence[Any], /, *, gradient: bool
    ) -> tuple[float, list[tuple[float, Any, Any]]]:
        """``log det(I + A)`` for a stage at a position, and the pairs
        ``(c_i, w_i, v_i)`` its gradient ``sum_i c_i <dR w_i, v_i>`` is
        assembled from.

        Args:
            stage: the stage evaluated at its position.
            probes: what :meth:`probes` drew.
            gradient: whether the pairs are wanted; empty otherwise.

        Returns:
            The value and the pairs.
        """

    @property
    def is_exact(self) -> bool:
        """Whether the value is the determinant itself, not an estimate."""
        return False


class ExactDeterminant(LogDeterminant):
    """``log det(I + A)`` to rounding, by Sylvester's identity on a factor of
    the covariance.

    With ``K == sum_i xi_i (xi_i, .)`` it is ``log det(I + B)`` for the small
    matrix ``B_ij == <R xi_j, xi_i>``. Its gradient's pairs are
    ``w_i == sum_j xi_j ((I + B)^-1)_ji`` with unit weights. It costs one
    application of ``R`` per column of the factor, and the factor is formed
    once from the dense covariance. So it suits a small model space, and is
    the route the series is checked against.
    """

    @property
    def is_exact(self) -> bool:
        """True."""
        return True

    def probes(self, family: Any, /, *, rng: Generator | None = None) -> list[Any]:
        """The columns of the covariance's factor, the same at every draw.

        Args:
            family: the transport family.
            rng: unused; the probes are not random.

        Returns:
            The vectors ``xi_i``.
        """
        return family.covariance_columns()

    def evaluate(
        self, stage: Any, probes: Sequence[Any], /, *, gradient: bool
    ) -> tuple[float, list[tuple[float, Any, Any]]]:
        """``log det(I + B)``, and its pairs.

        Args:
            stage: the stage evaluated at its position.
            probes: the columns of the covariance's factor.
            gradient: whether the pairs are wanted.

        Returns:
            The value and the pairs.

        Raises:
            ValueError: if the determinant is not positive, which the
                family's contraction excludes.
        """
        return _sylvester(stage, probes, gradient=gradient)

    def __repr__(self) -> str:
        return "ExactDeterminant()"


class ProjectedDeterminant(LogDeterminant):
    """``log det(I + A)`` by Sylvester's identity on the covariance's leading
    directions in the pairing space.

    The force's derivative is ``R == a c J* M W J``, so
    ``|<R x, y>| <= (rho / k) ||J x||_H ||J y||_H`` with ``k`` the
    covariance's norm on the pairing space. Take the factor of the
    covariance whose columns ``xi_i`` are orthogonal there, ordered by their
    variances ``||J xi_i||_H^2``, and keep the first ``r``. With ``tau`` the
    variance of the rest, the determinant left out is that of a Schur
    complement whose trace norm is at most
    ``rho tau / ((1 - rho) k)``, which to first order bounds the error in
    ``log det(I + A)``. The rank is the least that keeps this bound under
    *tolerance*.

    For a prior smoother than its pairing space, ``tau`` falls fast with the
    rank and does not depend on the discretization, so the cost is a fixed
    number of applications of ``R`` per stage and draw, and the value and
    gradient are deterministic. It is the exact determinant of a projected
    stage, and its gradient is that determinant's exact gradient.

    Args:
        tolerance: the bound on the error, in nats, per stage.
        rank: the number of directions kept, in place of the tolerance.

    Raises:
        ValueError: for a tolerance that is not positive, or a rank below
            one.
    """

    def __init__(self, /, *, tolerance: float = 1e-3, rank: int | None = None) -> None:
        if not tolerance > 0.0:
            raise ValueError(f"The tolerance is positive, got {tolerance}.")
        if rank is not None and rank < 1:
            raise ValueError(f"At least one direction is kept, got {rank}.")
        self._tolerance = float(tolerance)
        self._rank = None if rank is None else int(rank)

    def rank(self, family: Any, /) -> int:
        """The number of directions kept for a family.

        Args:
            family: the transport family.

        Returns:
            The given rank, at most the number of directions, or the least
            ``r`` with ``rho tau_r / ((1 - rho) k) <= tolerance``.
        """
        variances = family.covariance_variances()
        if self._rank is not None:
            return min(self._rank, len(variances))
        rho, norm = family.contraction, family.covariance_norm
        tails = np.append(np.cumsum(variances[::-1])[::-1], 0.0)
        bounds = rho * tails / ((1.0 - rho) * norm)
        return max(1, int(np.argmax(bounds <= self._tolerance)))

    def error_bound(self, family: Any, /) -> float:
        """The bound ``rho tau / ((1 - rho) k)`` at the rank kept.

        Args:
            family: the transport family.

        Returns:
            The bound, in nats, per stage.
        """
        variances = family.covariance_variances()
        tail = float(np.sum(variances[self.rank(family):]))
        rho = family.contraction
        return rho * tail / ((1.0 - rho) * family.covariance_norm)

    def probes(self, family: Any, /, *, rng: Generator | None = None) -> list[Any]:
        """The leading columns of the covariance's factor, the same at every
        draw.

        Args:
            family: the transport family.
            rng: unused; the probes are not random.

        Returns:
            The vectors ``xi_i`` kept.
        """
        return family.covariance_columns()[: self.rank(family)]

    def evaluate(
        self, stage: Any, probes: Sequence[Any], /, *, gradient: bool
    ) -> tuple[float, list[tuple[float, Any, Any]]]:
        """``log det(I + B)`` on the directions kept, and its pairs.

        Args:
            stage: the stage evaluated at its position.
            probes: the directions kept.
            gradient: whether the pairs are wanted.

        Returns:
            The value and the pairs.

        Raises:
            ValueError: if the determinant is not positive.
        """
        return _sylvester(stage, probes, gradient=gradient)

    def __repr__(self) -> str:
        if self._rank is not None:
            return f"ProjectedDeterminant(rank={self._rank})"
        return f"ProjectedDeterminant(tolerance={self._tolerance})"


class SeriesDeterminant(LogDeterminant):
    """``log det(I + A)`` by its power series, with draws of the reference as
    Hutchinson probes.

    ``tr(A^k) == E <R A^(k-1) xi, xi>`` for ``xi ~ N(0, K)``. So each probe
    costs one application of ``R`` and one of ``K`` per term. The estimate is
    unbiased for the truncated series. Its gradient is the exact derivative of
    the estimate at its probes, not an estimate of the derivative, so that a
    fit's objective and its gradient agree. Its pairs are
    ``((K R*)^(i-1) xi, sum_m c_(i+m-1) A^(m-1) xi)``, which costs the
    adjoints too and doubles the work. Because ``|tr(A^k)| <= rho^(k-1) ||A||_1``, the
    truncation's own error is at most
    ``||A||_1 rho^N / ((N + 1)(1 - rho))``. Unless the number of terms is
    given, it is the smallest that keeps this under *rtol* times
    ``||A||_1``.

    Args:
        probes: draws of the reference per stage and draw.
        terms: the number of terms; set from the contraction and *rtol* if
            omitted.
        rtol: the truncation's error relative to ``||A||_1``, when the
            number of terms is set from it.

    Raises:
        ValueError: for fewer than one probe or term, or a tolerance outside
            ``(0, 1)``.
    """

    def __init__(
        self, /, *, probes: int = 1, terms: int | None = None, rtol: float = 1e-6
    ) -> None:
        if probes < 1:
            raise ValueError(f"A series needs at least one probe, got {probes}.")
        if terms is not None and terms < 1:
            raise ValueError(f"A series needs at least one term, got {terms}.")
        if not 0.0 < rtol < 1.0:
            raise ValueError(f"The tolerance lies in (0, 1), got {rtol}.")
        self._probes = int(probes)
        self._terms = None if terms is None else int(terms)
        self._rtol = float(rtol)

    def terms(self, contraction: float, /) -> int:
        """The number of terms summed at a contraction.

        Args:
            contraction: ``rho``.

        Returns:
            The given number, or the smallest ``N`` with
            ``rho^N / ((N + 1)(1 - rho)) <= rtol``.
        """
        if self._terms is not None:
            return self._terms
        count = 1
        while contraction**count / ((count + 1) * (1.0 - contraction)) > self._rtol:
            count += 1
        return count

    def probes(self, family: Any, /, *, rng: Generator | None = None) -> list[Any]:
        """Centered draws of the reference.

        Args:
            family: the transport family.
            rng: the generator.

        Returns:
            The probes.
        """
        reference = family.reference
        return [reference.fluctuation(rng=rng) for _ in range(self._probes)]

    def evaluate(
        self, stage: Any, probes: Sequence[Any], /, *, gradient: bool
    ) -> tuple[float, list[tuple[float, Any, Any]]]:
        """The truncated series at the probes, and its pairs.

        Args:
            stage: the stage evaluated at its position.
            probes: the reference's draws.
            gradient: whether the pairs are wanted.

        Returns:
            The value and the pairs.
        """
        space = stage.model_space
        terms = self.terms(stage.contraction)
        weight = 1.0 / len(probes)
        coefficients = [(1.0 if k % 2 else -1.0) / k for k in range(1, terms + 1)]
        total = 0.0
        pairs = []
        for xi in probes:
            powers = [xi]
            for k in range(terms):
                image = stage.force_derivative(powers[k])
                total += coefficients[k] * space.inner_product(image, xi)
                if k + 1 < terms:
                    powers.append(stage.covariance(image))
            if not gradient:
                continue
            # The k-th term holds R k times; its derivative is the sum over
            # which one varies, <dR (K R)^(m-1) xi, (K R*)^(i-1) xi> with
            # i + m == k + 1. Grouped by i, each group is one pair.
            left = xi
            for i in range(terms):
                right = space.zero()
                for m in range(terms - i):
                    right = space.axpy(coefficients[i + m], powers[m], right)
                pairs.append((weight, right, left))
                if i + 1 < terms:
                    left = stage.covariance(stage.force_derivative_adjoint(left))
        return weight * total, pairs

    def __repr__(self) -> str:
        terms = "auto" if self._terms is None else self._terms
        return f"SeriesDeterminant(probes={self._probes}, terms={terms})"


def _sylvester(
    stage: Any, columns: Sequence[Any], /, *, gradient: bool
) -> tuple[float, list[tuple[float, Any, Any]]]:
    """``log det(I + B)`` with ``B_ij == <R xi_j, xi_i>``, and its pairs
    ``(1, sum_j xi_j ((I + B)^-1)_ji, xi_i)``.

    Raises:
        ValueError: if the determinant is not positive.
    """
    space = stage.model_space
    count = len(columns)
    images = [stage.force_derivative(xi) for xi in columns]
    coordinates = isinstance(space, CoordinateSpace)
    if coordinates:
        # One transform per vector and one Gram application, in place of an
        # inner product, two transforms, per entry.
        factor = np.column_stack([space.to_components(xi) for xi in columns])
        mapped = np.column_stack([space.to_components(r) for r in images])
        pairings = factor.T @ space.apply_gram_to_columns(mapped)
    else:
        pairings = np.array(
            [[space.inner_product(images[j], columns[i]) for j in range(count)]
             for i in range(count)]
        )
    matrix = np.identity(count) + pairings
    sign, value = np.linalg.slogdet(matrix)
    if not sign > 0.0:
        raise ValueError(
            "A stage's determinant is not positive, which its contraction "
            "excludes: the covariance norm it was certified with is too small."
        )
    if not gradient:
        return float(value), []
    inverse = np.linalg.inv(matrix)
    if coordinates:
        moved = factor @ inverse
        return float(value), [
            (1.0, space.from_components(moved[:, i]), xi)
            for i, xi in enumerate(columns)
        ]
    pairs = []
    for i, xi in enumerate(columns):
        w = space.zero()
        for j, other in enumerate(columns):
            w = space.axpy(float(inverse[j, i]), other, w)
        pairs.append((1.0, w, xi))
    return float(value), pairs
