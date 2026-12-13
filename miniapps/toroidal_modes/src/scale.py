"""The scale: every setting of a run, with a quick and a full preset.

Every field is an option of the scripts' command line, of its own name. The
presets differ in the data alone, the degrees and the band's top; the
spectral-element mesh is fixed in :mod:`src.toroidal` and is not a setting.
Lengths are in km, frequencies in mHz.
"""

from __future__ import annotations

import dataclasses

__all__ = ["Scale", "QUICK", "FULL"]


@dataclasses.dataclass(frozen=True)
class Scale:
    """A run's settings.

    Attributes:
        name: the preset's name.
        seed: the seed of every generator.
        degrees: the angular degrees observed.
        band: the band's top, in mHz: the modes of the degrees observed
            whose frequencies in the observed record lie below it are the
            data.
        noise_fraction: each datum's error standard deviation, as a fraction
            of the mode's frequency on the reference.
        modes: the basis functions kept in each layer of the model space,
            from the core-mantle boundary up: D'', the lower mantle, its top
            (5600-5701 km), the transition zone's two layers, the layer above
            it, the low-velocity zone, the lid, the two crustal layers.
        space_order: the Sobolev order of every layer of the model space,
            above one half so that its point values exist.
        space_length: the length scale of the model space's metric, in km:
            a floor on roughness, kept short; a layer thinner than four of
            it takes a quarter of its thickness.
        prior_order: the order of the priors' Sobolev measure on each layer,
            in the model space's metric.
        shear_std: the shear modulus prior's pointwise standard deviation,
            as a fraction of the reference.
        density_std: the density prior's pointwise standard deviation, as a
            fraction of the reference.
        correlation: where the priors' correlation falls to 1/e, in km,
            measured from the middle of the lower mantle.
        jump_fraction: none for layers independent under the priors, so
            that a field may jump freely at every boundary; otherwise each
            field's prior is conditioned on its jump at every boundary being
            zero to within this fraction of its pointwise standard
            deviation, which correlates the layers and ties the thin ones to
            their neighbors; the set part's ellipsoid is the ambient one of
            that prior.
        property_radii: the radii, in km, bounding the depth ranges whose
            averages are the properties, each a union of layers.
        draws: the draws part A shows and measures the priors' correlations
            with.
        taylor_steps: the steps of part A's Taylor table, in units of a
            draw of the prior.
        timing_repeats: how many times part A times each evaluation.
        n_jobs: workers over the degrees in every evaluation of the
            frequencies, their derivative and their second derivative.
        map_iterations: the most Gauss-Newton iterations of part B's search
            for the MAP model.
        map_cg_iterations: the most conjugate-gradient iterations of each
            Gauss-Newton step's solve, preconditioned by the prior's
            covariance.
        map_ftol: the search stops when an iteration lowers the objective by
            no more than this fraction of it.
        bg_alpha: the Backus-Gilbert estimator's trade-off between resolution
            and noise; at one, with the prior's covariance as the weight on
            the models, it is the linearized problem's posterior mean.
        chains: part C's chains, each in a process of its own.
        samples: the steps each chain keeps.
        burn_in: the steps each chain takes first and discards, its step
            adapting towards an acceptance of 0.65.
        hmc_step: the Hamiltonian step each chain starts from.
        hmc_length: the leapfrog steps of a Hamiltonian trajectory.
        set_level: the probability of the noise ball and of the prior's
            ambient ellipsoid in part D.
        sampled_samples: the models part D's estimated claim samples in a
            cell beyond the ends of its slabs.
        sampled_safety: the factor the estimated claim widens what it saw
            by.
        set_jobs: worker processes over part D's support solves.
        fan_directions: the directions of the fan each region's linearized
            set is drawn by.
    """

    name: str
    seed: int
    degrees: tuple[int, ...]
    band: float
    noise_fraction: float
    modes: tuple[int, ...]
    space_order: float
    space_length: float
    prior_order: float
    shear_std: float
    density_std: float
    correlation: float
    jump_fraction: float | None
    property_radii: tuple[float, ...]
    draws: int
    taylor_steps: tuple[float, ...]
    timing_repeats: int
    n_jobs: int | None
    map_iterations: int
    map_cg_iterations: int
    map_ftol: float
    bg_alpha: float
    chains: int
    samples: int
    burn_in: int
    hmc_step: float
    hmc_length: int
    set_level: float
    sampled_samples: int
    sampled_safety: float
    set_jobs: int
    fan_directions: int


FULL = Scale(
    name="full",
    seed=2026,
    degrees=tuple(range(2, 41)),
    band=5.0,
    noise_fraction=1e-3,
    modes=(4, 24, 4, 4, 5, 5, 4, 4, 3, 3),
    space_order=1.0,
    space_length=50.0,
    prior_order=2.0,
    shear_std=0.02,
    density_std=0.01,
    correlation=400.0,
    jump_fraction=None,
    property_radii=(3480.0, 3630.0, 5701.0, 5971.0, 6346.6),
    draws=6,
    taylor_steps=(1.0, 0.3, 0.1, 0.03, 0.01),
    timing_repeats=3,
    n_jobs=None,
    map_iterations=30,
    map_cg_iterations=200,
    map_ftol=1e-8,
    bg_alpha=1.0,
    chains=4,
    samples=600,
    burn_in=200,
    hmc_step=0.5,
    hmc_length=5,
    set_level=0.95,
    sampled_samples=8,
    sampled_safety=2.0,
    set_jobs=4,
    fan_directions=24,
)
QUICK = dataclasses.replace(
    FULL,
    name="quick",
    degrees=tuple(range(2, 21)),
    band=3.0,
    samples=300,
    burn_in=100,
)
