"""The scale: every setting of a run, with a quick and a full preset.

Every field is an option of the scripts' command line, of its own name. The
window and the cadence are the same at both presets; the full one has twice
the grid points and initial wavelets as short as a few hundredths of the
circle, the quick one longer wavelets that 64 points resolve. Both are small
enough that every method, the ones with dense covariances included, runs in
minutes.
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
        n_jobs: the workers, processes, of part B's grid of speeds.
        grid_points: the points of part B's grid of speeds over the prior,
            four standard deviations each side.
        zoom_points: the points of each finer grid part B lays around the
            best speed so far, one spacing of the grid before each side.
        zoom_resolution: the spacing part B resolves each posterior to, as a
            fraction of its standard deviation.
        members: the ensemble's size.
        large_members: the size of part D's large ensemble, several times
            the state's dimension.
        inflation: the ensemble's multiplicative inflation of every forecast.
        snapshot_times: the times part B shows the exact posterior of the
            speed at.
        map_iterations: the most Newton iterations of part C's search for
            the mode.
        map_cg_iterations: the most conjugate-gradient iterations of each
            Newton step's solve, preconditioned by the prior's covariance.
        map_ftol: the search stops when an iteration lowers the objective by
            no more than this fraction of it.
        laplace_rank: the directions the data inform that part C's Laplace
            Gaussian keeps.
        chains: part C's chains, each in a process of its own.
        samples: the steps each chain keeps.
        burn_in: the steps each chain takes first and discards, its step
            adapting towards an acceptance of 0.65.
        hmc_step: the Hamiltonian step each chain starts from.
        hmc_length: the leapfrog steps of a Hamiltonian trajectory.
        thin: a chain stores its whole state every this many kept steps.
        speed_inflation: part D's remedy for the collapse of the log speed's
            spread: the factor its anomalies alone are multiplied by after
            every analysis.
        walk_std: part D's other remedy: the standard deviation the log
            speed's random walk adds in a unit of time, at every point.
        cadences: part E's times between analyses, each assimilating the
            readings up to the next.
        mda_steps: the analyses of part E's iterated smoother, each of the
            whole record with its errors' variances multiplied by as many.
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
    n_jobs: int
    grid_points: int
    zoom_points: int
    zoom_resolution: float
    members: int
    large_members: int
    inflation: float
    snapshot_times: tuple[float, ...]
    map_iterations: int
    map_cg_iterations: int
    map_ftol: float
    laplace_rank: int
    chains: int
    samples: int
    burn_in: int
    hmc_step: float
    hmc_length: int
    thin: int
    speed_inflation: float
    walk_std: float
    cadences: tuple[float, ...]
    mda_steps: int


FULL = Scale(
    name="full",
    seed=2026,
    points=128,
    space_length=0.01,
    speed_space_order=1.0,
    speed_std=0.15,
    speed_correlation=0.1,
    speed_smoothness=2.0,
    wave_correlation=0.04,
    wave_smoothness=2.0,
    max_speed=2.0,
    cfl=0.8,
    cadence=0.02,
    window=2.0,
    receivers=(0.06, 0.19, 0.37, 0.46, 0.71, 0.84),
    noise_fraction=0.05,
    dispersion_speed=1.0,
    taylor_steps=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4),
    timing_repeats=3,
    draws=2000,
    n_jobs=8,
    grid_points=25,
    zoom_points=21,
    zoom_resolution=0.5,
    members=200,
    large_members=1600,
    inflation=1.0,
    snapshot_times=(0.02, 0.04, 0.1, 0.3, 1.0, 2.0),
    map_iterations=40,
    map_cg_iterations=100,
    map_ftol=1e-4,
    laplace_rank=300,
    chains=4,
    samples=300,
    burn_in=100,
    hmc_step=0.25,
    hmc_length=5,
    thin=10,
    speed_inflation=1.02,
    walk_std=0.005,
    cadences=(0.02, 0.1, 0.5),
    mda_steps=4,
)
QUICK = dataclasses.replace(
    FULL,
    name="quick",
    points=64,
    space_length=0.02,
    wave_correlation=0.08,
    members=100,
    large_members=800,
    laplace_rank=192,
    samples=150,
    burn_in=50,
)
