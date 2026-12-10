"""Fractional powers of the SPDE's operators by rational approximation.

Every fractional power the app applies is ``A^-beta`` with ``0 < beta < 1``
and ``A = M^-1 (M + K)``, whose spectrum lies in ``[1, upper]``. On that
interval ``x^-beta`` is approximated by SciPy's AAA algorithm on
logarithmically spaced samples, and the result is written in partial
fractions,

    r(x) = c + sum_i w_i / (x + s_i),

so that ``r(A) u = c u + sum_i w_i ((1 + s_i) M + K)^-1 M u``: one shifted
elliptic solve per term, all independent. The approximation is accepted only
if every pole is real and negative (each shift positive, each shifted
operator positive definite), every weight positive and the constant
non-negative (so that ``r(A)`` is positive definite), and its largest
relative error on a grid twenty times denser than the samples is within the
tolerance asked for.

The reciprocal ``1 / r`` is written in partial fractions too, from the zeros
of ``r``: the space's Gram product and Riesz map are ``1 / rho`` and ``rho``
of one approximation ``rho``, and so exact inverses of each other.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as splinalg
from scipy.interpolate import AAA

from .native import mfemfields as mf

__all__ = [
    "Rational",
    "FractionalPower",
    "fractional_power",
    "identity",
    "operator_top",
]


@dataclasses.dataclass(frozen=True)
class Rational:
    """``c + sum_i w_i / (x + s_i)``.

    Attributes:
        constant: ``c``.
        weights: the ``w_i``.
        shifts: the ``s_i``.
    """

    constant: float
    weights: tuple[float, ...] = ()
    shifts: tuple[float, ...] = ()

    def __call__(self, x: Any) -> np.ndarray:
        """The function's values at *x*."""
        x = np.asarray(x, dtype=float)
        value = np.full_like(x, self.constant)
        for w, s in zip(self.weights, self.shifts):
            value = value + w / (x + s)
        return value

    @property
    def terms(self) -> int:
        """The number of shifted solves one application costs."""
        return len(self.weights)

    def native(self) -> Any:
        """The extension's ``Rational``."""
        return mf.Rational(self.constant, list(self.weights), list(self.shifts))


def identity() -> Rational:
    """The constant one: an integer power has no rational part."""
    return Rational(1.0)


@dataclasses.dataclass(frozen=True)
class FractionalPower:
    """``x^-beta`` on ``[1, upper]``, by a rational function.

    Attributes:
        beta: the exponent's magnitude, in ``(0, 1)``.
        upper: the top of the interval.
        rational: the approximation in partial fractions.
        zeros: its zeros, all real and negative.
        error: its largest relative error over the interval.
    """

    beta: float
    upper: float
    rational: Rational
    zeros: tuple[float, ...]
    error: float

    def reciprocal(self) -> Rational:
        """``1 / r`` in partial fractions, ``1 / c + sum_j d_j / (x - z_j)``.

        Raises:
            ValueError: if the constant is not positive, so that ``1 / r``
                is not a proper rational function.
        """
        c = self.rational.constant
        if not c > 0.0:
            raise ValueError(
                "The approximation has no positive constant term, so its "
                "reciprocal is not a sum of shifted inverses."
            )
        w = np.asarray(self.rational.weights)
        s = np.asarray(self.rational.shifts)
        zeros = np.asarray(self.zeros, dtype=float)
        if len(zeros) != len(s):
            raise ValueError(
                "The approximation has as many zeros as poles only if c > 0."
            )

        def value(x: np.ndarray) -> np.ndarray:
            return c + np.sum(w / (x[:, None] + s), axis=1)

        def slope(x: np.ndarray) -> np.ndarray:
            return -np.sum(w / (x[:, None] + s) ** 2, axis=1)

        # Each zero refined by Newton's method on r itself; then the residue
        # of 1 / r at a simple zero z is 1 / r'(z).
        for _ in range(8):
            zeros = zeros - value(zeros) / slope(zeros)
        weights = 1.0 / slope(zeros)
        result = Rational(
            1.0 / c, tuple(float(d) for d in weights), tuple(float(-z) for z in zeros)
        )
        grid = np.geomspace(1.0, self.upper, 20001)
        defect = float(np.max(np.abs(result(grid) * self.rational(grid) - 1.0)))
        if not (
            np.all(np.isfinite(result.weights)) and np.all(np.isfinite(result.shifts))
        ):
            raise ValueError(
                "The reciprocal's partial fractions are not finite: Newton's method "
                "did not settle on the approximation's zeros."
            )
        if not defect <= 1e-10:
            raise ValueError(
                f"The reciprocal's partial fractions are off by {defect:.1e}; the "
                "approximation is too badly conditioned to invert term by term."
            )
        return result


def fractional_power(
    beta: float, upper: float, /, *, rtol: float = 1e-9
) -> FractionalPower:
    """``x^-beta`` on ``[1, upper]`` to a relative error of at most *rtol*.

    AAA, on 4000 logarithmically spaced samples, gives a rational function in
    barycentric form, ``N(x) / D(x)`` with ``N = sum_j w_j f_j / (x - z_j)``
    and ``D = sum_j w_j / (x - z_j)``. Its partial fractions, which the
    operators apply, are taken from that form exactly: each pole refined by
    Newton's method on ``D``, its residue ``N(p) / D'(p)``, and the constant
    the value at infinity, ``sum_j w_j f_j / sum_j w_j``. (The residues SciPy
    reports leave the partial fractions off by up to ``1e-7`` where the
    function is small.) The error measured, guarded and reported is the
    partial fractions', on a grid twenty times denser than the samples.

    AAA's tolerance runs from a tenth of *rtol* down to ``1e-14``; an
    iterate is a candidate only if it passes every guard, and the first
    candidate within *rtol*, the one with fewest terms, is taken. The
    partial fractions' error has a floor near ``1e-10`` that tighter AAA
    tolerances do not lower (measured up to ``6e-10`` for exponents near
    one and spectra up to ``1e6``), hence the default of ``1e-9``, far
    below any discretization error. The result depends only on *beta*,
    *upper* and *rtol*.

    Args:
        beta: the exponent's magnitude, in ``(0, 1)``.
        upper: the top of the operator's spectrum, at least one.
        rtol: the largest relative error accepted.

    Returns:
        The approximation.

    Raises:
        ValueError: for an exponent outside ``(0, 1)``, an interval that does
            not start at one, or no candidate within *rtol*: every iterate
            had a pole not real and negative, a weight not positive, a
            negative constant or a non-finite term, or an error above *rtol*.
    """
    if not 0.0 < beta < 1.0:
        raise ValueError(f"The exponent must lie in (0, 1), got {beta}.")
    if not (np.isfinite(upper) and upper >= 1.0):
        raise ValueError(
            f"The spectrum's top must be finite and at least one, got {upper}."
        )
    if not 0.0 < rtol < 1.0:
        raise ValueError(f"rtol must lie in (0, 1), got {rtol}.")
    upper = max(float(upper), 1.0 + 1e-6)
    samples = np.geomspace(1.0, upper, 4000)
    dense = np.geomspace(1.0, upper, 80001)
    exact = dense**-beta
    where = f"x^-{beta:g} on [1, {upper:.4g}]"
    tolerances = [rtol / 10.0]
    while tolerances[-1] > 1.5e-14:
        tolerances.append(tolerances[-1] / 10.0)
    best: tuple | None = None
    for tolerance in tolerances:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            approximation = AAA(samples, samples**-beta, rtol=tolerance, max_terms=100)
        poles = approximation.poles()
        if np.max(np.abs(poles.imag), initial=0.0) > 1e-8 * np.max(
            np.abs(poles), initial=1.0
        ):
            continue
        constant, residues, poles = _partial_fractions(approximation, poles.real)
        if not (
            np.all(np.isfinite(residues))
            and np.all(np.isfinite(poles))
            and np.isfinite(constant)
            and np.all(poles < 0.0)
            and np.all(residues > 0.0)
            and constant >= -1e-12
        ):
            continue
        approximated = constant + np.sum(residues / (dense[:, None] - poles), axis=1)
        error = float(np.max(np.abs(approximated - exact) / exact))
        if not np.isfinite(error):
            continue
        candidate = (error, constant, residues, poles, approximation.roots().real)
        if best is None or error < best[0] or error <= rtol:
            best = candidate
        if error <= rtol:
            break
    if best is None:
        raise ValueError(
            f"No approximation of {where} passed the guards: every AAA iterate had a "
            "complex or non-negative pole, a weight that is not positive, a negative "
            "constant or a non-finite term."
        )
    error, constant, residues, poles, zeros = best
    if not error <= rtol:
        raise ValueError(
            f"The best approximation of {where} reaches a relative error of {error:.1e}, "
            f"above the {rtol:.0e} asked for."
        )
    rational = Rational(
        max(constant, 0.0),
        tuple(float(w) for w in residues),
        tuple(float(-p) for p in poles),
    )
    return FractionalPower(
        beta=float(beta),
        upper=upper,
        rational=rational,
        zeros=tuple(float(z) for z in np.sort(zeros)),
        error=error,
    )


def _partial_fractions(
    approximation: Any, poles: np.ndarray, /
) -> tuple[float, np.ndarray, np.ndarray]:
    """The constant, residues and poles of an AAA approximation, from its
    barycentric form: the poles refined by Newton's method on the
    denominator, the residues ``N(p) / D'(p)``, the constant its value at
    infinity."""
    z = np.asarray(approximation.support_points).real
    f = np.asarray(approximation.support_values).real
    w = np.asarray(approximation.weights).real
    for _ in range(10):
        denominator = np.sum(w / (poles[:, None] - z), axis=1)
        slope = -np.sum(w / (poles[:, None] - z) ** 2, axis=1)
        poles = poles - denominator / slope
    slope = -np.sum(w / (poles[:, None] - z) ** 2, axis=1)
    residues = np.sum(w * f / (poles[:, None] - z), axis=1) / slope
    constant = float(np.sum(w * f) / np.sum(w))
    return constant, residues, poles


def operator_top(family: Any, /, *, margin: float = 1.02) -> float:
    """An upper bound on the spectrum of ``A = M^-1 (M + K)`` of a family.

    The largest eigenvalue of the generalized problem ``K v = lambda M v`` on
    the finest level, by SciPy's Lanczos iteration from a fixed start on the
    matrices the family exports, plus one, times a margin for the
    iteration's tolerance, rounded up to three significant figures.
    """
    (mi, mj, mv), (ki, kj, kv) = family.matrices()
    n = len(mi) - 1
    mass = sparse.csr_matrix(
        (mv, mj.astype(np.int64), mi.astype(np.int64)), shape=(n, n)
    )
    stiffness = sparse.csr_matrix(
        (kv, kj.astype(np.int64), ki.astype(np.int64)), shape=(n, n)
    )
    factor = splinalg.splu(mass.tocsc())
    inverse = splinalg.LinearOperator((n, n), matvec=factor.solve)
    # A fixed start, so that the same family always gives the same bound.
    start = 1.0 + 0.5 * np.sin(0.7 * np.arange(n) + 0.3)
    top = splinalg.eigsh(
        stiffness,
        k=1,
        M=mass,
        Minv=inverse,
        which="LA",
        tol=1e-8,
        v0=start,
        return_eigenvectors=False,
    )
    bound = (1.0 + float(top[0])) * margin
    # Rounded up to three significant figures: still a bound, and the same
    # for families whose spectra differ only in their last bits.
    digits = 10.0 ** (np.floor(np.log10(bound)) - 2.0)
    return float(np.ceil(bound / digits) * digits)
