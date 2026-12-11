"""Matérn priors on the space of the sea, by the SPDE method.

The field solves ``A^((nu + 1) / 2) u = eta W`` with ``A = 1 - div(Theta
grad)`` (``Theta = l^2 I`` when isotropic) and ``W`` white noise in ``L^2``.
Its covariance in components is ``eta^2 A^-(nu + 1) M^-1``, and

    eta = sigma sqrt(4 pi nu) (det Theta)^(1/4)

makes its pointwise standard deviation ``sigma`` in the plane, with the
Matérn correlation ``2^(1 - nu) / Gamma(nu) (r / l)^nu K_nu(r / l)``. Each
power is an integer part, by repeated solves, and a rational part.

The operator ``A`` carries the coast's condition, which is what the coastal
treatments differ in:

- ``"neumann"``, the natural condition, on the sea;
- ``"robin"``, ``n.Theta.n (c / l_n + kappa / 2) u`` on the coast, ``kappa``
  the coast's curvature seen from the sea;
- ``"dirichlet"``, zero on the coast, on the sea's interior degrees of
  freedom;
- ``"extension"``, the field of the whole torus, continents filled,
  restricted to the sea.

With a coast tensor (``coast.py``) in place of ``l^2 I`` the field
follows the coast; its factor is then ``eta P_w A^-(nu + 1)/2``, ``P_w`` the
``L^2`` projection of multiplication by ``w = (det Theta)^(1/4) / l``,
which restores the pointwise variance a varying ``Theta`` changes, and its
covariance ``L L*``.

The measure is a library ``GaussianMeasure`` on the space, given its
covariance ``Q = Sigma G`` and its factor ``L = eta A^-(nu + 1)/2`` from
``L^2`` of the prior's own domain, whose adjoint is ``eta A^-alpha M^-1 R^T
G``: both read the load ``G x``, which a representer already is.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from pygeoinf.algebra.operators import LinearOperator
from pygeoinf.probability.gaussian import GaussianMeasure
from pygeoinf.traits import Traits

from .native import mfemfields as mf
from .rational import Rational, fractional_power, identity, operator_top
from .space import SeaSpace, lebesgue_space

__all__ = ["COASTS", "Prior", "matern", "prior_of", "correlation", "half_distance"]

COASTS = ("neumann", "robin", "dirichlet", "extension")


@dataclasses.dataclass(frozen=True)
class Prior:
    """A Matérn prior and what it was built from.

    Attributes:
        measure: the library measure on the space.
        coast: the coastal treatment.
        length: ``l`` in km.
        smoothness: ``nu``.
        std: ``sigma``, the pointwise standard deviation in the plane.
        eta: the amplitude of the SPDE.
        upper: the top of ``A``'s spectrum.
        covariance_terms: shifted solves in one covariance application,
            integer part and rational part.
        factor_terms: the same for the factor.
        native: the extension's prior.
        white: the ``L^2`` space the factor's white noise is drawn from.
    """

    measure: GaussianMeasure
    coast: str
    length: float
    smoothness: float
    std: float
    eta: float
    upper: float
    covariance_terms: int
    factor_terms: int
    native: Any
    white: SeaSpace


def _power(exponent: float, upper: float, rtol: float) -> tuple[int, Rational]:
    """``x^-exponent`` as an integer power and a rational part."""
    whole = math.floor(exponent + 1e-12)
    fraction = exponent - whole
    if fraction < 1e-12:
        return whole, identity()
    return whole, fractional_power(fraction, upper, rtol=rtol).rational


def matern(
    space: SeaSpace,
    /,
    *,
    length: float,
    smoothness: float,
    std: float,
    coast: str = "robin",
    tensor: tuple[float, float, float] | None = None,
    coast_tensor: Any = None,
    robin_constant: float = 0.7,
    rational_rtol: float = 1e-9,
    solver_rtol: float = 1e-12,
    threads: int = 1,
) -> Prior:
    """A Matérn prior on the space.

    Args:
        space: the space of the sea, ``H^s``.
        length: ``l`` in km, when isotropic.
        smoothness: ``nu``, above the space's order (the covariance is trace
            class on ``H^s`` exactly when ``nu > s``).
        std: the pointwise standard deviation in the plane.
        coast: the coastal treatment, one of ``COASTS``.
        tensor: a constant ``Theta`` as ``(xx, xy, yy)`` in km^2, in place of
            ``l^2 I``; ``length`` is then not used, the Robin coefficient's
            length being the cross-shore one, ``sqrt(n.Theta.n)``.
        coast_tensor: the extension's ``CoastTensor``, in place of ``l^2 I``
            or a constant tensor, on the sea (not the extension, which has no
            coast); ``length`` must be the tensor's own. The weight
            ``(det Theta)^(1/4) / l`` on the factor makes the variance
            ``std^2`` exactly where ``Theta`` is constant; where it varies
            within a correlation distance the variance is only near it
            (the random-fields app's part C measures how near).
        robin_constant: ``c`` in the Robin coefficient.
        rational_rtol: the rational approximations' relative error.
        solver_rtol: every solve's relative residual.
        threads: OpenMP threads for the shifted solves.

    Returns:
        The prior.

    Raises:
        ValueError: for an unknown coast, a smoothness at or below the
            space's order, or a non-positive length or deviation.
    """
    if coast not in COASTS:
        raise ValueError(f"The coast is one of {COASTS}, got {coast!r}.")
    if coast_tensor is not None:
        if coast == "extension":
            raise ValueError(
                "A coast-following tensor belongs to a field of the sea; the extension "
                "is a field of the whole torus, with no coast to follow."
            )
        if tensor is not None:
            raise ValueError("Give a constant tensor or a coast tensor, not both.")
        if abs(float(length) - coast_tensor.length) > 1e-9 * coast_tensor.length:
            raise ValueError(
                f"The length {length:g} km is not the coast tensor's own "
                f"{coast_tensor.length:g} km, which its weight is built on."
            )
    if not smoothness > space.order:
        raise ValueError(
            f"The smoothness must exceed the space's order {space.order:g} for the "
            f"covariance to be trace class on it, got {smoothness:g}."
        )
    if not (
        math.isfinite(length) and math.isfinite(std) and math.isfinite(smoothness)
    ) or not (length > 0.0 and std > 0.0):
        raise ValueError(
            "The length and the standard deviation must be positive and finite, and "
            "the smoothness finite."
        )
    domain = {
        "neumann": mf.Domain.SEA,
        "robin": mf.Domain.SEA,
        "dirichlet": mf.Domain.SEA_INTERIOR,
        "extension": mf.Domain.TORUS,
    }[coast]
    misses = coast_tensor.potential_misses() if coast_tensor is not None else 0
    family = mf.OperatorFamily(
        space.hierarchy,
        domain,
        float(length),
        robin=coast == "robin",
        robin_constant=float(robin_constant),
        tensor=tensor,
        coast_tensor=coast_tensor,
    )
    if coast_tensor is not None and coast_tensor.potential_misses() > misses:
        raise RuntimeError(
            f"The coast tensor was asked for {coast_tensor.potential_misses() - misses} "
            "points of the sea it could not locate, and fell back to l^2 I there."
        )
    upper = operator_top(family)
    covariance_power, covariance_rational = _power(
        smoothness + 1.0, upper, rational_rtol
    )
    factor_power, factor_rational = _power(
        (smoothness + 1.0) / 2.0, upper, rational_rtol
    )
    if tensor is None:
        determinant = float(length) ** 4
    else:
        xx, xy, yy = tensor
        determinant = xx * yy - xy * xy
    eta = float(std) * math.sqrt(4.0 * math.pi * smoothness) * determinant**0.25
    white = lebesgue_space(
        space.hierarchy, domain=domain, family=family, lazy=space.native.lazy
    )
    native = mf.MaternPrior(
        space.native,
        white.native,
        family,
        eta,
        covariance_power,
        covariance_rational.native(),
        factor_power,
        factor_rational.native(),
        rtol=solver_rtol,
        weight=coast_tensor,
    )
    native.set_threads(int(threads))
    definite = Traits.SELF_ADJOINT | (
        Traits.POSITIVE_SEMIDEFINITE
        if coast == "dirichlet"
        else Traits.POSITIVE_DEFINITE
    )
    covariance = LinearOperator.self_adjoint(space, native.covariance, traits=definite)
    factor = LinearOperator.from_callables(
        white, space, native.factor, adjoint=native.factor_adjoint
    )
    measure = GaussianMeasure(space, covariance=covariance, covariance_factor=factor)
    return Prior(
        measure=measure,
        coast=coast,
        length=float(length),
        smoothness=float(smoothness),
        std=float(std),
        eta=eta,
        upper=upper,
        # A weighted prior's covariance is L L*: two factors and two mass solves.
        covariance_terms=(
            covariance_power + covariance_rational.terms
            if coast_tensor is None
            else 2 * (factor_power + factor_rational.terms) + 2
        ),
        factor_terms=factor_power + factor_rational.terms,
        native=native,
        white=white,
    )


def correlation(distance: Any, /, *, length: float, smoothness: float) -> np.ndarray:
    """The Matérn correlation ``2^(1 - nu) / Gamma(nu) (r / l)^nu K_nu(r / l)``,
    one at zero distance."""
    from scipy.special import gamma, kv

    r = np.asarray(distance, dtype=float) / float(length)
    out = np.ones_like(r)
    nonzero = r > 0.0
    out[nonzero] = (
        2.0 ** (1.0 - smoothness)
        / gamma(smoothness)
        * r[nonzero] ** smoothness
        * kv(smoothness, r[nonzero])
    )
    return out


def prior_of(space: SeaSpace, scale: Any, /, **options: Any) -> Prior:
    """The scale's Matérn prior on a space, any setting overridden by name."""
    settings = dict(
        length=scale.length,
        smoothness=scale.smoothness,
        std=scale.std,
        robin_constant=scale.robin_constant,
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )
    settings.update(options)
    return matern(space, **settings)


def half_distance(*, length: float, smoothness: float) -> float:
    """The distance at which the Matérn correlation falls to one half, km."""
    from scipy.optimize import brentq

    return float(
        brentq(
            lambda r: correlation(np.array([r]), length=length, smoothness=smoothness)[
                0
            ]
            - 0.5,
            1e-6 * length,
            50.0 * length,
        )
    )
