"""The certified claim: the frequencies' remainder over a cell, and their
curvature over a constraint set, proved from the structure of the discrete
eigenproblem.

The set part's forward operator is ``G(m) = F(P m) / sigma``: the
frequencies of the model's projection ``P`` onto the perturbations that keep
the mantle's mass and moment of inertia, each divided by its datum's error
standard deviation. Everything here rests on one structure: the stiffness
and the mass of each degree are sums of positive semidefinite pieces, one
per node of an element, each scaled by ``s = 1 + u`` at its node, ``u`` the
field's value there,

    K(s) = sum_q s_q K_q,        M(s') = sum_q s'_q M_q.

**Nodal bounds.** ``u`` at a node is a linear functional of the model. Over
a cell its departure from the center's value is at most the cell's
half-width along the functional's representer, and over an ellipsoid at
most the ellipsoid's reach along it; each node's scale ``s`` is thereby
held in an interval ``[s_lo, s_hi]`` over the cell, and the change ``v_q``
of ``u`` along the segment from the center to any model of the cell is at
most ``|v_q| <= a_q``.

**Eigenvalue enclosures.** ``K(s_lo) <= K(s) <= K(s_hi)`` and likewise the
mass in the order of quadratic forms, so by Courant-Fischer every eigenvalue
of every model of the cell lies between those of two bounding models, the
stiffness low and the mass high below, the reverse above:
``lambda_j(K(s_lo), M(s'_hi)) <= lambda_j <= lambda_j(K(s_hi), M(s'_lo))``.
Two eigen solves per degree.

**The second derivative.** With ``A_h = K_h - lambda_n M_h`` and
``M``-normalized eigenvectors,

    lambda_n''[h, h] = 2 sum_(j != n) (w_j A_h w_n)^2 / (lambda_n - lambda_j)
                       - 2 lambda_n'[h] (w_n M_h w_n).

The pieces are positive semidefinite, so by the Cauchy-Schwarz inequality
for each, with ``eta = max_q a_q / s_q`` over the shear nodes and likewise
``eta'`` over the density nodes,

    |w_j K_h w_n| <= eta sqrt(lambda_j lambda_n),    |w_j M_h w_n| <= eta',
    sum_j (w_j K_h w_n)^2 / lambda_j <= eta^2 lambda_n,
    sum_j (w_j M_h w_n)^2 <= eta'^2,

and the sum over the modes above ``n`` is at most
``2 lambda_n [eta^2 / (1 - lambda_n / lambda_(n+1)) + eta'^2 lambda_n /
(lambda_(n+1) - lambda_n)]``, the sum over the modes below at most
``2 lambda_n [eta^2 lambda_(n-1) + eta'^2 lambda_n] / (lambda_n -
lambda_(n-1))``, and ``|lambda_n'[h]| <= (eta + eta') lambda_n``: bounds that
do not depend on the mesh, in terms of the enclosures of three eigenvalues.
The frequency ``f = c sqrt(lambda)`` has
``f'' = c [lambda'' / (2 sqrt(lambda)) - lambda'^2 / (4 lambda^(3/2))]``, and
the remainder is ``int_0^1 (1 - t) f''[h, h] dt``, between half the least
and half the largest value of ``f''[h, h]`` on the segment.

A datum whose gaps the enclosures cannot keep open is bounded by nothing:
its interval is infinite. The claim is certified in exact arithmetic, like
the library's own.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pygeoinf.geometry.convex import Ball, Ellipsoid, Zonotope
from pygeoinf.geometry.nonlinear import Cell, CurvatureBound, RemainderBound

from .toroidal import Mantle, to_mhz

__all__ = ["CertifiedRemainder"]

_C = float(to_mhz(1.0))


def _second_derivative_interval(
    low: np.ndarray, high: np.ndarray, n: int, eta: float, eta_rho: float, /
) -> tuple[float, float]:
    """Bounds on ``f''[h, h]``, in mHz, for mode ``n`` of a degree, from
    enclosures ``low <= lambda_j <= high`` of its eigenvalues, ``j`` up to
    ``n + 1``, and the relative sizes ``eta``, ``eta_rho`` of the direction
    at the nodes. Infinite where a gap is not kept open."""
    lam_lo, lam_hi = low[n], high[n]
    if not lam_lo > 0.0:
        return -np.inf, np.inf
    up = low[n + 1] - lam_hi
    if not up > 0.0:
        return -np.inf, np.inf
    above = (
        2.0 * lam_hi * (eta**2 / (1.0 - lam_hi / low[n + 1]) + eta_rho**2 * lam_hi / up)
    )
    below = 0.0
    if n > 0:
        down = lam_lo - high[n - 1]
        if not down > 0.0:
            return -np.inf, np.inf
        below = 2.0 * lam_hi * (eta**2 * high[n - 1] + eta_rho**2 * lam_hi) / down
    first = (eta + eta_rho) * lam_hi
    mass = 2.0 * first * eta_rho
    second_lo = -2.0 * above - mass
    second_hi = 2.0 * below + mass
    root = np.sqrt(lam_lo)
    f_hi = _C * second_hi / (2.0 * root)
    f_lo = _C * (second_lo / (2.0 * root) - first**2 / (4.0 * lam_lo * root))
    return float(f_lo), float(f_hi)


class _BoxCurvature(CurvatureBound):
    """``kappa(lambda) = sum_i max(-lambda_i lo_i, -lambda_i hi_i)`` from
    bounds ``lo_i <= g_i''[h, h] <= hi_i`` over a constraint set, for unit
    ``h`` in its metric."""

    def __init__(self, ball, data_space, low: np.ndarray, high: np.ndarray, /) -> None:
        super().__init__(ball, data_space, certified=True)
        self._low, self._high = np.asarray(low), np.asarray(high)

    def _unit_value(self, unit: Any) -> float:
        weights = np.asarray(self._data_space.to_components(unit))
        with np.errstate(invalid="ignore"):
            terms = np.maximum(-weights * self._low, -weights * self._high)
        terms = np.where(weights == 0.0, 0.0, terms)
        if np.any(np.isnan(terms)):
            return float("inf")
        return float(np.sum(terms))

    def _unit_subgradient(self, unit: Any) -> Any:
        weights = np.asarray(self._data_space.to_components(unit))
        with np.errstate(invalid="ignore"):
            pick = np.where(
                -weights * self._low >= -weights * self._high, -self._low, -self._high
            )
        pick = np.where(np.isfinite(pick), pick, 0.0)
        return self._data_space.from_components(pick)


class CertifiedRemainder(RemainderBound):
    """The certified claim for ``G(m) = F(P m) / sigma``.

    Args:
        spaces: the problem's spaces.
        modes: the data's modes, as ``(n, l)``.
        projection: ``P`` on the model space's components.
        sigma: each datum's divisor, its error standard deviation, in mHz.
        data_space: ``G``'s codomain.
        within: the constraint set, an ellipsoid with its covariance, that
            every model the claim is asked about lies in: its reach along a
            node's functional bounds the node's value where a cell's own
            half-width does not.
    """

    def __init__(
        self,
        spaces: Any,
        modes,
        projection: np.ndarray,
        sigma: np.ndarray,
        data_space: Any,
        /,
        *,
        within: Ellipsoid,
    ) -> None:
        super().__init__(certified=True)
        self._spaces = spaces
        self._mantle: Mantle = spaces.mantle
        self._modes = tuple((int(n), int(ell)) for n, ell in modes)
        self._sigma = np.asarray(sigma, dtype=float)
        self._data_space = data_space
        self._within = within
        dim = spaces.field.dim
        nodes = spaces.evaluation.shape[0]
        rows = np.zeros((2 * nodes, 2 * dim))
        rows[:nodes, :dim] = spaces.evaluation
        rows[nodes:, dim:] = spaces.evaluation
        # Each node's value of each field as a functional of the model.
        self._rows = rows @ projection
        self._nodes = nodes
        model = spaces.model
        self._gram_inverse = np.linalg.inv(model.gram_matrix())
        self._representers = self._rows @ self._gram_inverse
        self._degrees = sorted({ell for _, ell in self._modes})
        self._count = {
            ell: 2 + max(n for n, m in self._modes if m == ell) for ell in self._degrees
        }
        self._center_reach = self.reach(within)
        self.evaluations = 0

    # -- nodal bounds ----------------------------------------------------

    def reach(self, constraint: Ball | Ellipsoid, /) -> tuple[np.ndarray, np.ndarray]:
        """Each node's value's center and largest departure over a ball or
        an ellipsoid with its covariance."""
        model = self._spaces.model
        center = model.to_components(constraint.center)
        if isinstance(constraint, Ball):
            spread = float(constraint.radius) * np.sqrt(
                np.einsum("ij,ij->i", self._rows, self._representers)
            )
        else:
            covariance = (
                self._gram_inverse
                @ constraint.covariance.matrix(form="galerkin")
                @ self._gram_inverse
            )
            spread = np.sqrt(
                np.einsum("ij,jk,ik->i", self._rows, covariance, self._rows)
            )
        return self._rows @ center, spread

    def _cell_bounds(self, cell: Cell, /) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The center's nodal values and, over the cell within the
        constraint set, each node's least and largest value: the cell's
        half-width along each node's functional, and the constraint set's
        reach along it where the cell's center lies in the set."""
        model = self._spaces.model
        center = self._rows @ model.to_components(cell.center)
        vectors = [model.from_components(v) for v in self._representers]
        directions = cell.directions
        pairings = np.array(
            [[model.inner_product(d, v) for d in directions] for v in vectors]
        ).reshape(len(vectors), len(directions))
        sizes = np.array([model.norm(v) for v in vectors])
        rests = cell._rests(vectors, pairings)
        half = np.asarray(cell.bounds_along(pairings, sizes, rests=rests), dtype=float)
        low, high = center - half, center + half
        # Within the constraint set too, where the center is: the segment
        # from it to any model of the cell within the set then is as well.
        if self._within.contains(cell.center, rtol=0.0):
            middle, spread = self._center_reach
            low = np.maximum(low, middle - spread)
            high = np.minimum(high, middle + spread)
        return center, low, high

    # -- enclosures and intervals ----------------------------------------

    def _enclosures(self, low_u: np.ndarray, high_u: np.ndarray, /) -> dict | None:
        """Each degree's eigenvalues between the two bounding models, or
        None where a bounding scale is not positive."""
        n = self._nodes
        shape = self._mantle.shape
        s_lo, s_hi = 1.0 + low_u, 1.0 + high_u
        if not (np.all(s_lo > 0.0) and np.all(np.isfinite(s_hi))):
            return None
        mu_lo, mu_hi = s_lo[:n].reshape(shape), s_hi[:n].reshape(shape)
        rho_lo, rho_hi = s_lo[n:].reshape(shape), s_hi[n:].reshape(shape)
        found = {}
        for ell in self._degrees:
            count = self._count[ell]
            below = self._mantle.modes(ell, count, mu_lo, rho_hi)
            above = self._mantle.modes(ell, count, mu_hi, rho_lo)
            self.evaluations += 2
            found[ell] = (
                np.array([m.omega2 for m in below]),
                np.array([m.omega2 for m in above]),
            )
        return found

    def _intervals(
        self, enclosures: dict | None, eta: float, eta_rho: float, /
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each datum's bounds on ``g''[h, h]``."""
        count = len(self._modes)
        if enclosures is None or not (np.isfinite(eta) and np.isfinite(eta_rho)):
            return np.full(count, -np.inf), np.full(count, np.inf)
        low, high = np.empty(count), np.empty(count)
        for i, (n, ell) in enumerate(self._modes):
            lo, hi = _second_derivative_interval(*enclosures[ell], n, eta, eta_rho)
            low[i], high[i] = lo / self._sigma[i], hi / self._sigma[i]
        return low, high

    def _etas(self, change: np.ndarray, s_low: np.ndarray, /) -> tuple[float, float]:
        n = self._nodes
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(s_low > 0.0, change / s_low, np.inf)
        return float(np.max(ratio[:n])), float(np.max(ratio[n:]))

    # -- the claim -------------------------------------------------------

    def remainder_set(self, cell: Cell, /) -> Zonotope:
        """The box of the data's remainders over the cell: for each datum,
        half the least and half the largest value its second derivative
        takes along a segment from the center within the cell."""
        center, low_u, high_u = self._cell_bounds(cell)
        change = np.maximum(high_u - center, center - low_u)
        eta, eta_rho = self._etas(change, 1.0 + low_u)
        enclosures = self._enclosures(low_u, high_u)
        low, high = self._intervals(enclosures, eta, eta_rho)
        space = self._data_space
        return Zonotope(
            space,
            [space.basis_vector(i) for i in range(space.dim)],
            lower=np.minimum(0.5 * low, 0.0),
            upper=np.maximum(0.5 * high, 0.0),
        )

    def curvature_bound(self, ball: Ball | Ellipsoid, /) -> CurvatureBound | None:
        """``kappa(lambda)`` over a ball or an ellipsoid with its covariance,
        in its own metric: per datum, bounds on ``g''[h, h]`` for every
        model of the set and every ``h`` of unit size in that metric, added
        up with the multiplier's signs."""
        if isinstance(ball, Ellipsoid) and (
            ball.covariance is None or not ball.is_bounded
        ):
            return None
        middle, spread = self.reach(ball)
        if isinstance(ball, Ball):
            unit = spread / float(ball.radius)
        else:
            unit = spread
        low_u, high_u = middle - spread, middle + spread
        eta, eta_rho = self._etas(unit, 1.0 + low_u)
        low, high = self._intervals(self._enclosures(low_u, high_u), eta, eta_rho)
        return _BoxCurvature(ball, self._data_space, low, high)
