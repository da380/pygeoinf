"""The coastal domain and the maps the exact checks use.

The main map is a channel 3200 km by 2000 km, periodic east to west, with a
land strip 400 km wide across the seam to north and south, so that its
straight coasts lie at y = 200 and y = 1800 km; a west continent with a
headland to the south-east and a bay to the north-west, an east continent
whose coast comes within 100 km of the north coast, and a circular island
between them. The test maps are the bare torus, the channel alone, and the
torus with the island alone. Each is built by the extension as a periodic
mesh with cubed-sphere blocks about the continents, and a hierarchy of
refinements on it for multigrid.

A scale here is any object with the fields read from it: ``geometry_order``
for a map, ``refinements`` and ``order`` for its hierarchy. Each app's scale
has them.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from .native import mfemfields as mf

__all__ = [
    "Domain",
    "build",
    "main_layout",
    "bare_layout",
    "channel_layout",
    "island_layout",
    "ISLAND_RADIUS",
    "WEST",
    "EAST",
    "ISLAND",
    "block_center",
    "coast_point",
]

# The design grid of the main map: cells of 100 km.
CELL = 100.0
NX, NY = 32, 20
LAND_ROWS = (0, 1, 18, 19)
ISLAND_RADIUS = 130.0
# The blocks of the main map, by index in its layout.
WEST, EAST, ISLAND = 0, 1, 2
# The land core's size in each block, as a fraction of the largest it may be:
# large, so that the core's cells are not much smaller than the coast's, which
# keeps multigrid on the whole torus (the extension) near its rate on the sea.
CORE = 0.85


def _coast(radius: float, bumps: tuple[tuple[float, float, float], ...] = ()) -> Any:
    return mf.Coast(radius, [mf.Bump(*bump) for bump in bumps])


def main_layout(scale: Any, /) -> Any:
    """The main map."""
    west = mf.Block(
        1,
        4,
        12,
        _coast(320.0, ((140.0, -0.35 * math.pi, 0.3), (-110.0, 0.6 * math.pi, 0.45))),
        core=CORE,
    )
    east = mf.Block(18, 6, 12, _coast(380.0, ((120.0, 0.5 * math.pi, 0.5),)), core=CORE)
    island = mf.Block(
        14, 8, 4, _coast(ISLAND_RADIUS), land_layers=1, sea_layers=2, core=CORE
    )
    return mf.Layout(
        cell=CELL,
        nx=NX,
        ny=NY,
        land_rows=list(LAND_ROWS),
        blocks=[west, east, island],
        geometry_order=scale.geometry_order,
    )


def bare_layout(scale: Any, /, *, cells: int = 16) -> Any:
    """A bare torus of ``cells`` by ``cells`` design cells: no land at all."""
    return mf.Layout(cell=CELL, nx=cells, ny=cells, geometry_order=scale.geometry_order)


def channel_layout(scale: Any, /) -> Any:
    """The main map's channel with no continents: two straight coasts."""
    return mf.Layout(
        cell=CELL,
        nx=NX,
        ny=NY,
        land_rows=list(LAND_ROWS),
        geometry_order=scale.geometry_order,
    )


def island_layout(scale: Any, /, *, cells: int = 24) -> Any:
    """A torus of ``cells`` by ``cells`` design cells with the island alone at
    its center."""
    half = cells // 2
    island = mf.Block(
        half - 2,
        half - 2,
        4,
        _coast(ISLAND_RADIUS),
        land_layers=1,
        sea_layers=2,
        core=CORE,
    )
    return mf.Layout(
        cell=CELL,
        nx=cells,
        ny=cells,
        blocks=[island],
        geometry_order=scale.geometry_order,
    )


@dataclasses.dataclass(frozen=True)
class Domain:
    """A map, its coarse mesh and its hierarchy.

    Attributes:
        layout: the map.
        coarse: its coarse mesh.
        hierarchy: the levels of refinement for multigrid, the finest the
            working one.
    """

    layout: Any
    coarse: Any
    hierarchy: Any

    @property
    def lengths(self) -> tuple[float, float]:
        """The torus's periods in km."""
        return (self.layout.length_x, self.layout.length_y)


def build(layout: Any, scale: Any, /, *, refinements: int | None = None) -> Domain:
    """The coarse mesh of a map and its hierarchy at the scale's resolution, or
    at the refinements given."""
    coarse = mf.CoarseMesh(layout)
    levels = scale.refinements if refinements is None else refinements
    hierarchy = mf.Hierarchy(coarse, levels, scale.order)
    return Domain(layout=layout, coarse=coarse, hierarchy=hierarchy)


def block_center(layout: Any, index: int, /) -> tuple[float, float]:
    """The center of a block of a map, km."""
    block = layout.blocks[index]
    return ((block.i0 + 0.5 * block.n) * CELL, (block.j0 + 0.5 * block.n) * CELL)


def coast_point(
    layout: Any, index: int, theta: float, /, *, offset: float = 0.0
) -> tuple[float, float]:
    """The point of a block's coast at angle *theta* from its center, moved
    *offset* km further out along the same ray (into the sea)."""
    cx, cy = block_center(layout, index)
    radius = layout.blocks[index].coast.r(theta) + offset
    return (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
