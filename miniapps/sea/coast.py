"""The coast potential and the coast-following tensor.

The potential solves ``(1 + L_c^2 Laplacian) psi = 0``, the Laplacian the
positive one, ``-div grad``, in the sea with
``psi = 1`` on every coast: one elliptic solve on the sea's interior degrees
of freedom, lifted by the coast's. Near a straight coast it is
``exp(-d / L_c)``, ``d`` the distance from the coast; where two coasts are
near, as in a strait, their influences add, and the gradient, normal to each
coast at the coast, shrinks between them instead of turning over.

The tensor ``Theta = l^2 I + (l_along^2 - l^2) L_c^2 (grad^perp psi)(grad^perp
psi)^T`` has the cross-shore length ``l`` everywhere and the along-shore
length ``l_along`` at a straight coast, returning to ``l^2 I`` offshore.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from .native import mfemfields as mf

__all__ = ["CoastField", "coast_field"]


@dataclasses.dataclass(frozen=True)
class CoastField:
    """The coast potential and the tensor built on it.

    Attributes:
        potential: the extension's ``SeaFunction`` of ``psi``.
        tensor: the extension's ``CoastTensor``.
        values: ``psi`` on the sea's degrees of freedom.
        length: the cross-shore length ``l``, km.
        along: the along-shore length at a straight coast, km.
        band: ``L_c``, km.
    """

    potential: Any
    tensor: Any
    values: np.ndarray
    length: float
    along: float
    band: float


def coast_field(
    hierarchy: Any,
    /,
    *,
    length: float,
    along: float,
    band: float,
    solver_rtol: float = 1e-12,
) -> CoastField:
    """The coast potential of a map and its tensor.

    Args:
        hierarchy: the mesh hierarchy, its finest level the working one.
        length: the cross-shore length ``l``, km.
        along: the along-shore length at a straight coast, at least ``l``.
        band: ``L_c``, the width of the coastal band, km.
        solver_rtol: the solve's relative residual.

    Returns:
        The potential and the tensor.
    """
    fine = hierarchy.levels - 1
    sea = mf.OperatorFamily(hierarchy, mf.Domain.SEA, float(band))
    interior = mf.OperatorFamily(hierarchy, mf.Domain.SEA_INTERIOR, float(band))
    sea_dofs = np.asarray(hierarchy.dofs(fine, mf.Domain.SEA))
    interior_dofs = np.asarray(hierarchy.dofs(fine, mf.Domain.SEA_INTERIOR))
    inside = np.searchsorted(sea_dofs, interior_dofs)
    psi = np.ones(len(sea_dofs))
    psi[inside] = 0.0
    lifted = sea.mass(psi) + sea.stiffness(psi)
    solver = mf.ShiftedSolver(interior, 0.0, rtol=solver_rtol)
    values, _, _ = solver.solve(np.ascontiguousarray(-lifted[inside]))
    psi[inside] = values
    potential = mf.SeaFunction(hierarchy, psi)
    tensor = mf.CoastTensor(potential, float(length), float(along), float(band))
    return CoastField(
        potential=potential,
        tensor=tensor,
        values=psi,
        length=float(length),
        along=float(along),
        band=float(band),
    )
