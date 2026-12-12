"""The scale: every setting of a run, with a quick and a full preset.

Every field is an option of the scripts' command line, of its own name. The
window and the cadence are the same at both presets; the full one has four
times the grid points and initial wavelets as short as a few hundredths of
the circle, the quick one longer wavelets that 64 points resolve.
"""

from __future__ import annotations

import dataclasses

__all__ = ["Scale", "QUICK", "FULL"]


@dataclasses.dataclass(frozen=True)
class Scale:
    """A run's settings.

    Lengths are in units of the circle's circumference, times in units of a
    circuit at the mean wave speed, one.

    Attributes:
        name: the preset's name.
        seed: the seed of every generator.
        points: the grid points around the circle.
        space_length: the length scale of the spaces' Sobolev metrics: a
            floor on roughness, kept short.
        speed_space_order: the order s of the space H^s the log wave speed
            lives in, above 1/2 so that its point values exist.
        speed_std: the prior's pointwise standard deviation of the log wave
            speed.
        speed_correlation: where the log wave speed's prior correlation
            falls to 1/e.
        speed_smoothness: the smoothness nu of the log wave speed's prior;
            its order in the space's metric is nu + 1/2.
        wave_correlation: where the initial displacement's prior correlation
            falls to 1/e: short wavelets, which a speed error shifts by a
            cycle.
        wave_smoothness: the smoothness nu of the initial displacement's
            prior; its order in the space's metric is nu + 1/2.
        max_speed: the largest wave speed a run accepts. The time step is
            stable up to it, and a run whose speed exceeds it anywhere is
            refused.
        cfl: the time step as a fraction of leapfrog's stability bound at
            the largest speed.
        cadence: the time between analyses.
        window: the record's length.
        receivers: the receivers' positions around the circle.
        noise_fraction: the data's error standard deviation, as a fraction
            of the displacement's prior standard deviation at a point.
        dispersion_speed: the constant wave speed part A measures leapfrog's
            dispersion at.
        taylor_steps: the steps of part A's Taylor tests, falling.
        timing_repeats: how many times part A times each kind of run.
        draws: the draws part A measures each prior's correlation from.
    """

    name: str
    seed: int
    points: int
    space_length: float
    speed_space_order: float
    speed_std: float
    speed_correlation: float
    speed_smoothness: float
    wave_correlation: float
    wave_smoothness: float
    max_speed: float
    cfl: float
    cadence: float
    window: float
    receivers: tuple[float, ...]
    noise_fraction: float
    dispersion_speed: float
    taylor_steps: tuple[float, ...]
    timing_repeats: int
    draws: int


FULL = Scale(
    name="full",
    seed=2026,
    points=256,
    space_length=0.01,
    speed_space_order=1.0,
    speed_std=0.15,
    speed_correlation=0.1,
    speed_smoothness=2.0,
    wave_correlation=0.04,
    wave_smoothness=2.0,
    max_speed=2.0,
    cfl=0.8,
    cadence=0.01,
    window=2.0,
    receivers=(0.06, 0.19, 0.37, 0.46, 0.71, 0.84),
    noise_fraction=0.05,
    dispersion_speed=1.0,
    taylor_steps=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4),
    timing_repeats=3,
    draws=2000,
)
QUICK = dataclasses.replace(
    FULL,
    name="quick",
    points=64,
    space_length=0.02,
    wave_correlation=0.08,
)
