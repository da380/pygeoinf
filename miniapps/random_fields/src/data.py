"""The observations: tide gauges, altimetry tracks, the two regional
averages, and the synthetic truth they observe.

Gauges sit just off the coasts, at places taken in a fixed order (the bay,
the headland, the island, each continent and both straight coasts first), so
that any count covers the places that matter before it adds more. Tracks are
straight, ascending and descending at a fixed angle to the x axis, wrapping
in x, evenly spaced, and sampled at a fixed spacing along track wherever they
cross the sea. The two instruments are two forward problems, each with its
own Gaussian noise on its own Euclidean data space, joined by the library
into one.

The truth is a draw of a prior, by one generator of its own, so every part
that asks for it gets the same field and the same data.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from pygeoinf.algebra.operators import LinearOperator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.inference.problem import LinearForwardProblem
from pygeoinf.probability.gaussian import GaussianMeasure

from . import domain as dm
from .native import mfemfields as mf
from .space import SeaSpace, point_evaluation

__all__ = [
    "GAUGE_OFFSET",
    "TRACK_ANGLE",
    "Region",
    "Observations",
    "gauge_points",
    "track_points",
    "observations",
    "regions",
    "region_average",
    "truth_and_data",
]

# How far off the coast a gauge sits, km.
GAUGE_OFFSET = 2.0
# The tracks' angle to the x axis, degrees.
TRACK_ANGLE = 60.0
# The regional averages' radius, km.
REGION_RADIUS = 40.0
# How far the open-water region's center is from any coast, at least, km.
CLEAR = 200.0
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


@dataclasses.dataclass(frozen=True)
class Region:
    """A disc of the sea whose average is a property of interest.

    Attributes:
        name: what it is.
        center: its center, km.
        radius: its radius, km.
        points: the quadrature points, km.
        weights: their weights, summing to one.
    """

    name: str
    center: tuple[float, float]
    radius: float
    points: np.ndarray
    weights: np.ndarray


def _disc(name: str, center: tuple[float, float], radius: float, /) -> Region:
    """A disc's midpoint rule on a polar grid: a central disc of radius
    ``R / 12``, five rings of width ``R / 6`` and an outer ring of ``R / 12``,
    each ring's points in proportion to its circumference and weighted by
    its area; exact for constants and linear functions."""
    rings = 6
    points, weights = (
        [np.asarray(center, dtype=float)],
        [math.pi * (0.5 * radius / rings) ** 2],
    )
    for k in range(1, rings + 1):
        inner = (k - 0.5) * radius / rings
        outer = min((k + 0.5) * radius / rings, radius)
        middle = 0.5 * (inner + outer)
        count = 6 * k
        for j in range(count):
            theta = 2.0 * math.pi * (j + 0.5 * (k % 2)) / count
            points.append(
                np.array(
                    [
                        center[0] + middle * math.cos(theta),
                        center[1] + middle * math.sin(theta),
                    ]
                )
            )
            weights.append(math.pi * (outer**2 - inner**2) / count)
    weights = np.array(weights)
    return Region(name, center, radius, np.array(points), weights / weights.sum())


def regions(main: dm.Domain, tracks: list[np.ndarray], /) -> list[Region]:
    """The two regions: a disc in the bay, and a disc of open water in the
    southern channel, its center 250 km north of the south coast, at least
    ``CLEAR`` km from any coast and as far from every track's samples as
    that allows."""
    bay = dm.coast_point(
        main.layout, dm.WEST, 0.6 * math.pi, offset=REGION_RADIUS + 20.0
    )
    width = main.lengths[0]
    xs = np.arange(0.0, width, 10.0)
    candidates = np.column_stack([xs, np.full_like(xs, SOUTH + 250.0)])
    # Every point of the disc of radius CLEAR about a candidate in the sea,
    # tested on rings every 25 km.
    keep = np.ones(len(candidates), dtype=bool)
    for radius in np.arange(25.0, CLEAR + 1.0, 25.0):
        for theta in np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False):
            ring = candidates + radius * np.array([math.cos(theta), math.sin(theta)])
            ring[:, 0] %= width
            located = mf.PointSet(
                main.hierarchy, mf.Domain.SEA, np.ascontiguousarray(ring)
            )
            keep &= located.found() > 0
    candidates = candidates[keep]
    if not len(candidates):
        raise ValueError(f"No open water lies {CLEAR:g} km from every coast.")
    samples = np.vstack(tracks) if tracks else np.empty((0, 2))
    if len(samples):
        gaps = np.abs(candidates[:, None, :] - samples[None, :, :])
        gaps[..., 0] = np.minimum(gaps[..., 0], width - gaps[..., 0])
        distance = np.sqrt((gaps**2).sum(axis=-1)).min(axis=1)
        open_water = candidates[distance.argmax()]
    else:
        open_water = candidates[len(candidates) // 2]
    return [
        _disc("the bay", bay, REGION_RADIUS),
        _disc(
            "open water", (float(open_water[0]), float(open_water[1])), REGION_RADIUS
        ),
    ]


def region_average(space: SeaSpace, region: Region, /) -> LinearOperator:
    """The average over a region, from the space to the real line: the
    quadrature's weights on the values at its points."""
    evaluation = point_evaluation(space, region.points)
    weights = LinearOperator.from_matrix(
        evaluation.codomain,
        EuclideanSpace(1),
        region.weights[None, :],
        form="components",
    )
    return weights @ evaluation


@dataclasses.dataclass(frozen=True)
class Observations:
    """The data's design and its forward problem.

    Attributes:
        gauges: the gauges' points, km.
        tracks: each track's points, km.
        problem: the joint forward problem of the two instruments.
        gauge_std: the gauges' noise standard deviation, m.
        track_std: the tracks' noise standard deviation, m.
    """

    gauges: np.ndarray
    tracks: list[np.ndarray]
    problem: LinearForwardProblem
    gauge_std: float
    track_std: float

    @property
    def points(self) -> np.ndarray:
        """Every datum's point, gauges first, km: the order of the data
        space's components."""
        return np.vstack([self.gauges, *self.tracks])

    @property
    def count(self) -> int:
        """The number of data."""
        return len(self.points)


def observations(
    space: SeaSpace, gauges: np.ndarray, tracks: list[np.ndarray], scale: Any, /
) -> Observations:
    """The two instruments on a space: each a point evaluation with its own
    isotropic Gaussian noise on its Euclidean data space, joined into one
    problem whose errors are independent between them."""
    instruments = []
    sets = [(gauges, scale.gauge_noise)]
    if tracks:
        sets.append((np.vstack(tracks), scale.track_noise))
    for points, std in sets:
        evaluation = point_evaluation(space, points)
        noise = GaussianMeasure.from_standard_deviation(evaluation.codomain, float(std))
        instruments.append(LinearForwardProblem(evaluation, error=noise))
    return Observations(
        gauges=gauges,
        tracks=tracks,
        problem=(
            LinearForwardProblem.from_direct_sum(instruments)
            if len(instruments) > 1
            else instruments[0]
        ),
        gauge_std=float(scale.gauge_noise),
        track_std=float(scale.track_noise),
    )


def truth_and_data(
    prior: Any, observed: Observations, scale: Any, /
) -> tuple[Any, Any]:
    """The truth, a draw of *prior*, and the data it gives with noise, from
    a generator of their own: the same in every part."""
    rng = np.random.default_rng([scale.seed, ord("t")])
    truth = prior.measure.sample(rng=rng)
    return truth, observed.problem.synthetic_data(truth, rng=rng)
