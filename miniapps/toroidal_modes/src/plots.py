"""Figures the parts share: radial profiles that break at every layer
boundary, with radius upward, and the depth ranges of the properties."""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import plt  # noqa: F401 - the backend is chosen there

__all__ = ["profile_axes", "plot_field", "plot_band", "range_bars", "nodal_density"]


def profile_axes(ax: Any, experiment: Any, /, *, label: bool = True) -> None:
    """Radius upward, from the core-mantle boundary to the surface, with a
    faint line at every layer boundary."""
    mantle = experiment.spaces.mantle
    for radius in mantle.boundaries[1:-1] / 1e3:
        ax.axhline(radius, color="0.85", lw=0.6, zorder=0)
    if label:
        ax.set_ylabel("radius (km)")
    ax.set_ylim(mantle.cmb / 1e3, mantle.radius / 1e3)


def plot_field(
    ax: Any, experiment: Any, components: np.ndarray, /, **style: Any
) -> None:
    """A field, in per cent, element by element so that the line breaks at
    every boundary."""
    mantle = experiment.spaces.mantle
    values = experiment.spaces.nodal(components)
    label = style.pop("label", None)
    for e in range(values.shape[0]):
        ax.plot(
            100.0 * values[e],
            mantle.r[e] / 1e3,
            label=label if e == 0 else None,
            **style,
        )


def plot_band(
    ax: Any,
    experiment: Any,
    center: np.ndarray,
    spread: np.ndarray,
    /,
    **style: Any,
) -> None:
    """A field's center plus and minus a spread, both nodal, in per cent, as
    a shaded band, element by element."""
    mantle = experiment.spaces.mantle
    label = style.pop("label", None)
    for e in range(center.shape[0]):
        ax.fill_betweenx(
            mantle.r[e] / 1e3,
            100.0 * (center[e] - spread[e]),
            100.0 * (center[e] + spread[e]),
            label=label if e == 0 else None,
            lw=0,
            **style,
        )


def range_bars(ax: Any, experiment: Any, values: np.ndarray, /, **style: Any) -> None:
    """A field's four depth averages, in per cent, as vertical bars over
    their ranges."""
    radii = experiment.scale.property_radii
    label = style.pop("label", None)
    for k, ((bottom, top), value) in enumerate(zip(zip(radii[:-1], radii[1:]), values)):
        ax.plot(
            [100.0 * value] * 2,
            [bottom, top],
            label=label if k == 0 else None,
            **style,
        )


def nodal_density(experiment: Any, weights: np.ndarray, /) -> np.ndarray:
    """A functional's weights on the nodal values of a field as a density
    per unit volume, nodal: each weight over the node's volume."""
    mantle = experiment.spaces.mantle
    volume = 4.0 * np.pi * mantle.r**2 * mantle.weights
    return np.asarray(weights).reshape(mantle.shape) / volume
