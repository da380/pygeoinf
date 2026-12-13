"""Where the instruments are: tide gauges at the coasts and altimetry tracks
across the sea, on the main map.

Gauges sit just off the coasts, at places taken in a fixed order (the bay,
the headland, the island, each continent and both straight coasts first), so
that any count covers the places that matter before it adds more. Tracks are
straight, ascending and descending at a fixed angle to the x axis, wrapping
in x, evenly spaced, and sampled at a fixed spacing along track wherever they
cross the sea.
"""

from __future__ import annotations

import math

import numpy as np

from . import domain as dm
from .native import mfemfields as mf

__all__ = [
    "GAUGE_OFFSET",
    "NORTH",
    "SOUTH",
    "TRACK_ANGLE",
    "gauge_points",
    "track_points",
]

# How far off the coast a gauge sits, km.
GAUGE_OFFSET = 2.0
# The tracks' angle to the x axis, degrees.
TRACK_ANGLE = 60.0
# The south and north coasts' y, km: the top of the southern land rows and
# the bottom of the northern ones.
SOUTH = dm.CELL * (max(row for row in dm.LAND_ROWS if row < dm.NY // 2) + 1)
NORTH = dm.CELL * min(row for row in dm.LAND_ROWS if row >= dm.NY // 2)


def _gauge_places(main: dm.Domain, /) -> list[tuple[float, float]]:
    """Every gauge place, in the order they are taken."""
    width = main.lengths[0]
    on = dm.coast_point
    layout = main.layout
    pi = math.pi
    places = [
        on(layout, dm.WEST, 0.6 * pi, offset=GAUGE_OFFSET),  # the bay
        on(layout, dm.WEST, -0.35 * pi, offset=GAUGE_OFFSET),  # the headland
        on(layout, dm.ISLAND, 0.0, offset=GAUGE_OFFSET),
        on(layout, dm.EAST, pi, offset=GAUGE_OFFSET),
        on(layout, dm.WEST, 0.0, offset=GAUGE_OFFSET),
        (0.5 * width, SOUTH + GAUGE_OFFSET),
        (0.5 * width, NORTH - GAUGE_OFFSET),
        on(layout, dm.EAST, -0.5 * pi, offset=GAUGE_OFFSET),
        on(layout, dm.WEST, pi, offset=GAUGE_OFFSET),
        (0.125 * width, SOUTH + GAUGE_OFFSET),
        (0.875 * width, NORTH - GAUGE_OFFSET),
        on(layout, dm.ISLAND, pi, offset=GAUGE_OFFSET),
        on(layout, dm.EAST, 0.5 * pi, offset=GAUGE_OFFSET),
        on(layout, dm.WEST, 0.5 * pi, offset=GAUGE_OFFSET),
        (0.875 * width, SOUTH + GAUGE_OFFSET),
        (0.125 * width, NORTH - GAUGE_OFFSET),
        on(layout, dm.EAST, 0.0, offset=GAUGE_OFFSET),
        on(layout, dm.WEST, -0.75 * pi, offset=GAUGE_OFFSET),
        on(layout, dm.ISLAND, 0.5 * pi, offset=GAUGE_OFFSET),
        on(layout, dm.ISLAND, -0.5 * pi, offset=GAUGE_OFFSET),
        (0.3125 * width, SOUTH + GAUGE_OFFSET),
        (0.6875 * width, NORTH - GAUGE_OFFSET),
        on(layout, dm.EAST, -0.75 * pi, offset=GAUGE_OFFSET),
        on(layout, dm.WEST, 0.25 * pi, offset=GAUGE_OFFSET),
    ]
    return [(x % width, y) for x, y in places]


def gauge_points(main: dm.Domain, count: int, /) -> np.ndarray:
    """The first *count* gauge places, km.

    Raises:
        ValueError: for a count below one or above the places there are.
    """
    places = _gauge_places(main)
    if not 1 <= count <= len(places):
        raise ValueError(f"The gauges number from 1 to {len(places)}, got {count}.")
    return np.array(places[:count])


def track_points(main: dm.Domain, count: int, spacing: float, /) -> list[np.ndarray]:
    """*count* tracks, half ascending and half descending (the odd one
    ascending), each sampled every *spacing* km along track from the south
    coast to the north, sea points only.

    Raises:
        ValueError: for a negative count or a spacing that is not positive.
    """
    if count < 0 or not spacing > 0.0:
        raise ValueError(
            f"The tracks need a count of at least zero and a positive spacing, got "
            f"{count} and {spacing}."
        )
    width = main.lengths[0]
    angle = math.radians(TRACK_ANGLE)
    along = np.arange(0.5 * spacing, (NORTH - SOUTH) / math.sin(angle), spacing)
    ascending = (count + 1) // 2
    descending = count // 2
    starts = [(1, (k + 0.5) * width / ascending) for k in range(ascending)]
    starts += [(-1, (k + 0.25) * width / descending) for k in range(descending)]
    tracks = []
    for sign, x0 in starts:
        points = np.column_stack(
            [
                (x0 + sign * along * math.cos(angle)) % width,
                SOUTH + along * math.sin(angle),
            ]
        )
        located = mf.PointSet(
            main.hierarchy, mf.Domain.SEA, np.ascontiguousarray(points)
        )
        tracks.append(points[located.found() > 0])
    return tracks
