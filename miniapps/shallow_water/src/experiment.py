"""The model on the main map and its measures, the same in every part.

The height's law is the random-fields app's coast-following prior: Robin at
the coast, its correlations longer along the shore than across it. The
wind's is that app's extension prior, the field of the whole torus
restricted to the sea, of unit variance everywhere: the atmosphere does not
see the coast. Both are scaled by the amplitude.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from . import domain as dm
from .coast import CoastField, coast_field
from .priors import Prior, matern
from .scale import Scale
from .space import SeaSpace, space_of
from .water import Physics, Water

__all__ = ["Setup", "physics_of", "setup"]


@dataclasses.dataclass(frozen=True)
class Setup:
    """The map, the model and its measures.

    Attributes:
        main: the main map at the scale's resolution.
        space: the space each field lives in.
        field: the coast potential and tensor.
        water: the model.
        height: the initial height's prior, at the scale's amplitude.
        wind: the wind stress's law in each component, at the amplitude.
        initial: the initial state's law: the height, its balanced transports
            and the wind (no wind when the scale has none).
    """

    main: dm.Domain
    space: SeaSpace
    field: CoastField
    water: Water
    height: Prior
    wind: Prior
    initial: Any


def physics_of(scale: Scale, /) -> Physics:
    """The model's constants at the scale."""
    return Physics(
        coriolis=scale.coriolis,
        friction=1.0 / scale.friction_time,
        deep=scale.deep,
        coast=scale.coast,
        wind_time=scale.wind_time,
        cfl=scale.cfl,
        offset=scale.offset,
    )


def setup(scale: Scale, /) -> Setup:
    """The scale's model and measures."""
    main = dm.build(dm.main_layout(scale), scale)
    space = space_of(main, scale)
    field = coast_field(
        main.hierarchy,
        length=scale.length,
        along=scale.along_length,
        band=scale.coastal_band,
        solver_rtol=scale.solver_rtol,
    )
    water = Water(main.hierarchy, space, field.values, physics_of(scale))
    solves = dict(
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )
    height = matern(
        space,
        length=scale.length,
        smoothness=scale.smoothness,
        std=scale.amplitude * scale.height_std,
        coast="robin",
        coast_tensor=field.tensor,
        robin_constant=scale.robin_constant,
        **solves,
    )
    wind = matern(
        space,
        length=scale.wind_length,
        smoothness=scale.wind_smoothness,
        std=scale.amplitude * scale.wind_std,
        coast="extension",
        **solves,
    )
    wind_law = wind.measure if scale.wind else 0.0 * wind.measure
    initial = water.initial_measure(height.measure, wind_law)
    return Setup(
        main=main,
        space=space,
        field=field,
        water=water,
        height=height,
        wind=wind,
        initial=initial,
    )
