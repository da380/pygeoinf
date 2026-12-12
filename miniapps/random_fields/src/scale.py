"""The app's scale: the resolution, the space, the prior and the numerics, two
presets of it, and every field a command-line option of every script."""

from __future__ import annotations

import dataclasses

__all__ = ["Scale", "QUICK", "FULL"]


@dataclasses.dataclass(frozen=True)
class Scale:
    """One size of the app and its settings.

    Attributes:
        name: the preset's name, for the printed headings.
        seed: the seed of every part's draws.
        refinements: uniform refinements of the coarse mesh, whose design
            cells are 100 km, each halving the elements' size; the main lever
            on the cost.
        order: the finite elements' polynomial order.
        geometry_order: the polynomial order of the curved coasts.
        threads: OpenMP threads for the independent shifted solves; about
            four is the useful most on a laptop.
        lazy: hold a representer as its load until its values are needed, so
            that the space's Gram product and Riesz map, which cancel in
            every data-space product, are never computed there; with
            --no-lazy the backend computes every one the library asks for.
        space_order: the order s of the space H^s, in (1, 3/2).
        space_length: the space's own length l_s in km, a floor on roughness.
        rational_rtol: the relative error of every rational approximation.
        solver_rtol: the relative residual of every elliptic solve.
        length: the prior's length l in km; its correlation distance is
            about sqrt(8 nu) l.
        smoothness: the prior's smoothness nu, above the space's order.
        std: the prior's pointwise standard deviation in the open sea, m.
        robin_constant: c in the Robin coefficient c / l + kappa / 2.
        samples: draws of each prior for its sampled standard-deviation
            map; the map's relative error is about 1 / sqrt(2 samples).
        plot_spacing: the spacing of the grid the maps are drawn on, km.
        along_length: the coast-following prior's along-shore length at a
            straight coast, km.
        coastal_band: the width L_c of the coastal band it follows, km.
        gauges: the number of tide gauges, at most 24.
        tracks: the number of altimetry tracks, half ascending and half
            descending.
        track_spacing: the spacing of the samples along a track, km.
        gauge_noise: the gauges' noise standard deviation, m.
        track_noise: the tracks' noise standard deviation, m.
        rank: the directions the low-rank posterior keeps, those the data
            inform most; at most the number of data.
        evidence_lengths: the prior lengths l of the evidence's grid, km.
        evidence_smoothness: the smoothness values nu of the evidence's grid.
        evidence_refinements: the refinements of the mesh the evidence is
            computed on, at most the working mesh's; the truth and the data
            are always the working mesh's.
    """

    name: str
    seed: int
    refinements: int
    order: int
    geometry_order: int
    threads: int
    lazy: bool
    space_order: float
    space_length: float
    rational_rtol: float
    solver_rtol: float
    length: float
    smoothness: float
    std: float
    robin_constant: float
    samples: int
    plot_spacing: float
    along_length: float
    coastal_band: float
    gauges: int
    tracks: int
    track_spacing: float
    gauge_noise: float
    track_noise: float
    rank: int
    evidence_lengths: tuple[float, ...]
    evidence_smoothness: tuple[float, ...]
    evidence_refinements: int


QUICK = Scale(
    name="quick",
    seed=2026,
    refinements=1,
    order=2,
    geometry_order=3,
    threads=4,
    lazy=True,
    space_order=1.25,
    space_length=25.0,
    rational_rtol=1e-9,
    solver_rtol=1e-12,
    length=100.0,
    smoothness=2.5,
    std=0.1,
    robin_constant=0.7,
    samples=60,
    plot_spacing=20.0,
    along_length=250.0,
    coastal_band=150.0,
    gauges=12,
    tracks=4,
    track_spacing=140.0,
    gauge_noise=0.02,
    track_noise=0.03,
    rank=30,
    evidence_lengths=(80.0, 120.0),
    evidence_smoothness=(2.0, 3.0),
    evidence_refinements=1,
)
FULL = dataclasses.replace(
    QUICK,
    name="full",
    refinements=2,
    samples=150,
    plot_spacing=10.0,
    gauges=20,
    tracks=8,
    track_spacing=80.0,
    rank=40,
    evidence_lengths=(60.0, 80.0, 100.0, 120.0),
    evidence_smoothness=(1.5, 2.0, 2.5, 3.0),
)
