"""The scale: every setting of a run, with a quick and a full preset.

Every field is an option of the scripts' command line, of its own name.
Both presets run on the map's coarse mesh: the quick one with a day of
analyses, the full one with more gauges and tracks and the whole window.
The model and its measures are otherwise the same at both;
``--refinements 1`` refines the mesh once, at four times the unknowns and
twice the steps.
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
        refinements: uniform refinements of the coarse mesh.
        order: the finite elements' polynomial order, continuous and DG.
        geometry_order: the polynomial order of the curved coasts.
        threads: the threads of the space's own solves: one, since they run
            inside the library's thread pool.
        n_jobs: the workers of the library's loops, on threads.
        lazy: hold representers as their loads.
        space_order: the order s of the space H^s the fields live in.
        space_length: the space's own length l_s, km.
        rational_rtol: the rational approximations' relative error.
        solver_rtol: the solves' relative residual.
        length: the height prior's cross-shore length l, km.
        smoothness: the height prior's smoothness nu, above 9/4.
        along_length: its along-shore length at a straight coast, km.
        coastal_band: the width L_c of the coastal band it follows, km.
        robin_constant: c in the height prior's Robin coefficient.
        height_std: the height's pointwise standard deviation at an
            amplitude of one, m.
        wind_length: the wind's length l, km.
        wind_smoothness: the wind's smoothness nu.
        wind_std: the wind stress's pointwise standard deviation in each
            component at an amplitude of one, Pa.
        wind_time: the wind's correlation time T_w, s.
        wind: whether the wind blows; without it the state evolves freely.
        amplitude: the factor on the initial height and on the wind stress.
            Three by default: over the window the nonlinear model's height
            then departs from the linear option's by about a tenth, with
            surges near a tenth of the coast's depth (part A measures it).
        coriolis: f, per second.
        friction_time: the damping time 1/r of the bottom friction, s.
        deep: the depth at rest offshore, m.
        coast: the depth at rest at the coast, m.
        cfl: the time step as a fraction of the stability limit.
        offset: the quadrature's order beyond 2p.
        cadence: the time between analyses, s.
        window: the record's length, s.
        filter_analyses: the analyses, from the window's start, that the
            ensemble filters run over.
        gauges: the number of tide gauges.
        tracks: the number of altimetry tracks.
        track_spacing: the spacing of a track's samples, km.
        gauge_noise: the gauges' error standard deviation, m.
        track_noise: the tracks' error standard deviation, m.
        members: the ensemble's size.
        inflation: the ensemble's multiplicative inflation.
        localization_length: the localization's length, km.
        amplitudes: the amplitudes part A compares the two models at.
        plot_spacing: the figures' grid spacing, km.
        arrow_spacing: the spacing of an animation's arrows, km.
        animation_start: where an animation starts: "draw", a draw of the
            initial state's law, or "bump", a bump of water at the south
            coast, at rest.
        animation_hours: an animation's length, hours.
        frame_minutes: the time between an animation's frames, minutes.
        frames_per_second: an animation's frame rate.
        animation_dpi: an animation's pixels an inch of its 10 by 6 inch
            figure: 100 gives 1000 by 600 pixels, 200 twice that each way.
        animation_spacing: the height's sampling in an animation, km, or
            None for once a pixel.
        animation_format: "gif"; "webp", every colour kept and a far
            smaller file; "png", lossless; or "mp4", which needs ffmpeg.
        animation_form: the filter's form the filter's animation shows,
            "stochastic" or "square_root".
        analysis_hold: the frames the filter's animation holds each forecast
            and each analysis for.
        animation_error: whether the filter's animation adds the estimate's
            error to the truth, the estimate and its uncertainty.
    """

    name: str
    seed: int
    refinements: int
    order: int
    geometry_order: int
    threads: int
    n_jobs: int
    lazy: bool
    space_order: float
    space_length: float
    rational_rtol: float
    solver_rtol: float
    length: float
    smoothness: float
    along_length: float
    coastal_band: float
    robin_constant: float
    height_std: float
    wind_length: float
    wind_smoothness: float
    wind_std: float
    wind_time: float
    wind: bool
    amplitude: float
    coriolis: float
    friction_time: float
    deep: float
    coast: float
    cfl: float
    offset: int
    cadence: float
    window: float
    filter_analyses: int
    gauges: int
    tracks: int
    track_spacing: float
    gauge_noise: float
    track_noise: float
    members: int
    inflation: float
    localization_length: float
    amplitudes: tuple[float, ...]
    plot_spacing: float
    arrow_spacing: float
    animation_start: str
    animation_hours: float
    frame_minutes: float
    frames_per_second: int
    animation_dpi: int
    animation_spacing: float | None
    animation_format: str
    animation_form: str
    analysis_hold: int
    animation_error: bool


QUICK = Scale(
    name="quick",
    seed=2026,
    refinements=0,
    order=2,
    geometry_order=3,
    threads=1,
    n_jobs=8,
    lazy=True,
    space_order=1.25,
    space_length=25.0,
    rational_rtol=1e-9,
    solver_rtol=1e-12,
    length=100.0,
    smoothness=2.5,
    along_length=250.0,
    coastal_band=150.0,
    robin_constant=0.7,
    height_std=0.1,
    wind_length=300.0,
    wind_smoothness=2.5,
    wind_std=0.1,
    wind_time=86400.0,
    wind=True,
    amplitude=3.0,
    coriolis=1.0e-4,
    friction_time=3.0 * 86400.0,
    deep=200.0,
    coast=25.0,
    cfl=0.5,
    offset=3,
    cadence=6.0 * 3600.0,
    window=3.0 * 86400.0,
    filter_analyses=4,
    gauges=12,
    tracks=4,
    track_spacing=140.0,
    gauge_noise=0.02,
    track_noise=0.03,
    members=20,
    inflation=1.05,
    localization_length=300.0,
    amplitudes=(1.0, 3.0, 10.0, 30.0),
    plot_spacing=20.0,
    arrow_spacing=100.0,
    animation_start="draw",
    animation_hours=48.0,
    frame_minutes=15.0,
    frames_per_second=8,
    animation_dpi=100,
    animation_spacing=None,
    animation_format="gif",
    animation_form="stochastic",
    analysis_hold=8,
    animation_error=False,
)
FULL = dataclasses.replace(
    QUICK,
    name="full",
    filter_analyses=12,
    gauges=20,
    tracks=8,
    track_spacing=80.0,
    members=20,
    plot_spacing=10.0,
)
