"""The synthetic experiment parts D and E share: the main map at the scale's
resolution, the truth's prior, the observations, the truth and the data.

The truth is a draw of the coast-following Robin prior at the scale's
length, smoothness and standard deviation, read as sea-level anomaly in
metres; the data are its values at the gauges and along the tracks, with
each instrument's noise.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from . import data as dt
from . import domain as dm
from . import places
from .coast import CoastField, coast_field
from .priors import Prior, prior_of
from .scale import Scale
from .space import SeaSpace, space_of

__all__ = ["Experiment", "experiment"]


@dataclasses.dataclass(frozen=True)
class Experiment:
    """The map, the truth and the data.

    Attributes:
        main: the main map at the scale's resolution.
        space: its ``H^s``.
        field: the coast potential and tensor.
        prior: the truth's prior, the coast-following Robin prior.
        gauges: the gauges' points, km.
        tracks: each track's points, km.
        observed: the observations on this space.
        truth: the truth, a vector of the space.
        data: the data, a vector of the observations' data space.
    """

    main: dm.Domain
    space: SeaSpace
    field: CoastField
    prior: Prior
    gauges: np.ndarray
    tracks: list[np.ndarray]
    observed: dt.Observations
    truth: Any
    data: Any


def experiment(scale: Scale, /) -> Experiment:
    """The scale's experiment, the same in every part."""
    main = dm.build(dm.main_layout(scale), scale)
    space = space_of(main, scale)
    field = coast_field(
        main.hierarchy,
        length=scale.length,
        along=scale.along_length,
        band=scale.coastal_band,
        solver_rtol=scale.solver_rtol,
    )
    prior = prior_of(space, scale, coast="robin", coast_tensor=field.tensor)
    gauges = places.gauge_points(main, scale.gauges)
    tracks = places.track_points(main, scale.tracks, scale.track_spacing)
    observed = dt.observations(space, gauges, tracks, scale)
    truth, data = dt.truth_and_data(prior, observed, scale)
    return Experiment(
        main=main,
        space=space,
        field=field,
        prior=prior,
        gauges=gauges,
        tracks=tracks,
        observed=observed,
        truth=truth,
        data=data,
    )
