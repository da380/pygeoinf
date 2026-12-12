"""An animation of the ensemble filter: the truth and the estimate side by
side, the members' mean, with its uncertainty, the members' standard
deviation, on a logarithmic scale, through the analyses;
``--animation-error`` adds the estimate's error, the mean less the truth.

Part B's filter runs on part B's truth and record, through the library's
stepwise interface, which keeps the initial ensemble and every analysis.
The members of each are then run through the interval after it, cut into
frames: the mean moves with the dynamics and the spread grows. At each
analysis two frames are held, the forecast with the data arriving, marked
on the maps, and the analysis, the nudge the data give the members. The
truth runs alongside, from the same states the record was drawn along.
The members run through an interval end where the filter's forecast does
(the means agree to rounding, the spreads in the ratio of the inflation),
and the script prints both.

Not one of the parts: ``python animate_filter.py --quick`` writes
``results/quick/filter_stochastic.gif``. ``--animation-form square_root``
animates the other form, up to its last analysis before a member's run
breaks, as one does over the window; ``--filter-analyses`` sets how many
analyses, ``--frame-minutes`` the time between frames, ``--analysis-hold``
how long each forecast and analysis frame is held; the resolution and the
format as for ``animate.py``. It runs the filter afresh, as part B does: at the quick
scale the localized form takes about 5 minutes.
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src.common import (
    LAND,
    draw_land,
    frame_map,
    land_polygons,
    on_threads,
    parse,
    part_rng,
)
from src.experiment import setup
from src.filtering import FORMS, assimilate, ensemble_filter, localization
from src.movie import every, run_through, spacing, writer
from src.observing import record
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid
from src.water import HOUR

# The colour maps of the height, the error and the spread.
COLORMAPS = ("RdBu_r", "BrBG_r", "Purples")

# The maps, row by row, without the estimate's error and with it; the
# figure's size, inches, for each; and a map's width in either.
LAYOUTS = {
    False: (("truth", "mean", "std"),),
    True: (("truth", "mean"), ("error", "std")),
}
SIZES = {False: (16.0, 4.6), True: (13.0, 7.0)}
MAP_WIDTH = 5.0


@dataclasses.dataclass(frozen=True)
class Frame:
    """One frame: its time, h, what it shows (``"run"``, ``"forecast"`` or
    ``"analysis"``), the truth's height and the members' heights on the
    space's degrees of freedom, and the points observed, km, at a forecast
    or an analysis."""

    hour: float
    kind: str
    truth: np.ndarray
    members: np.ndarray
    observed: np.ndarray | None = None


def _height(space: Any, x: tuple, /) -> np.ndarray:
    return np.array(space.values(x[0]))


def _heights(space: Any, ensemble: Any, /) -> np.ndarray:
    return np.array([_height(space, x) for x in ensemble.members])


def _path(water: Any, x: tuple, steps: int, pieces: int, /) -> list[np.ndarray]:
    """A state run through an interval: its height after each piece."""
    u, tau = water.dg(x)
    return [
        water.native.project(v)[0] for v in run_through(water, u, tau, steps, pieces)
    ]


def frames(scale: Scale, s: Any, /) -> tuple[list[Frame], dict]:
    """The filter's frames, and the checks of its members' runs."""
    r = record(s, scale, linear=False)
    count = min(scale.filter_analyses, len(r.times))
    problem = r.first(count)
    truth = problem.simulate(s.initial, rng=part_rng(scale.seed, "t"))
    water, space = s.water, s.space
    with on_threads():
        taper, _ = localization(scale, s)
        state = ensemble_filter(scale, s, problem, scale.animation_form, taper).start()
        initial = state.measure
        clock = time.perf_counter()
        result, broke = assimilate(state, truth.data)
        filtered = time.perf_counter() - clock
        if not result.analyses:
            raise RuntimeError(
                "There is no analysis to animate: "
                + (f"the first forecast broke ({broke})." if broke else "no data.")
            )
        pieces = every(scale, water)
        out = [
            Frame(
                0.0,
                "run",
                _height(space, truth.initial_state),
                _heights(space, initial),
            )
        ]
        means, ratios, truths = [], [], []
        earlier, starts, truth_start = (
            problem.start,
            initial.members,
            truth.initial_state,
        )
        for k, t in enumerate(result.times):
            steps = water.steps(t - earlier)
            paths = Parallel(n_jobs=scale.n_jobs)(
                delayed(_path)(water, x, steps, pieces) for x in (*starts, truth_start)
            )
            runs, truth_run = np.array(paths[:-1]), paths[-1]
            for j in range(len(truth_run) - 1):
                hour = (earlier + min((j + 1) * pieces, steps) * water.dt) / HOUR
                out.append(Frame(hour, "run", truth_run[j], runs[:, j]))
            forecast = _heights(space, result.forecasts[k])
            analysis = _heights(space, result.analyses[k])
            truth_now = _height(space, truth.states[k])
            ended = runs[:, -1]
            means.append(np.max(np.abs(forecast.mean(0) - ended.mean(0))))
            ratios.append(np.median(forecast.std(0) / ended.std(0)))
            truths.append(np.max(np.abs(truth_now - truth_run[-1])))
            observed = r.points(k)
            for kind, members in (("forecast", forecast), ("analysis", analysis)):
                out.append(Frame(t / HOUR, kind, truth_now, members, observed))
            earlier, starts, truth_start = (
                t,
                result.analyses[k].members,
                truth.states[k],
            )
    checks = {
        "filter_time": filtered,
        "mean_gap": float(max(means)),
        "spread_ratio": (float(min(ratios)), float(max(ratios))),
        "truth_gap": float(max(truths)),
        "analyses": len(result.analyses),
        "planned": count,
        "broke": broke,
    }
    return out, checks


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Make the animation and write it; return where, with the checks of the
    members' runs against the filter's forecasts."""
    started = time.perf_counter()
    if scale.animation_form not in FORMS:
        raise ValueError(
            f"The filter's form is one of {', '.join(FORMS)}, not "
            f"{scale.animation_form!r}."
        )
    title = FORMS[scale.animation_form]
    print(f"An animation of the ensemble filter, {title} ({scale.name} scale)")
    shown = COLORMAPS if scale.animation_error else (COLORMAPS[0], COLORMAPS[2])
    write = writer(scale, colormaps=shown, extra=(LAND,))
    s = setup(scale)
    shots, checks = frames(scale, s)
    print(
        f"  {checks['analyses']} analyses of {scale.members} members, the filter "
        f"{checks['filter_time']:.0f} s; the members run through each interval "
        f"against the filter's forecast: the means {checks['mean_gap']:.1e} m "
        f"apart, the spreads in the ratio {checks['spread_ratio'][0]:.4f} to "
        f"{checks['spread_ratio'][1]:.4f} (the inflation {scale.inflation}); the "
        f"truth's run against its record {checks['truth_gap']:.1e} m"
    )
    if checks["broke"] is not None:
        print(
            f"  the animation ends at analysis {checks['analyses']} of "
            f"{checks['planned']}: "
            f"the forecast after it broke ({checks['broke']})"
        )
    sampling = spacing(scale, s.main.lengths, MAP_WIDTH)
    grid = PlotGrid(s.space, s.main.lengths, spacing=sampling)

    def fields(shot: Frame) -> dict[str, np.ndarray]:
        truth = grid.from_values(shot.truth)
        members = np.array([grid.from_values(m) for m in shot.members])
        mean = members.mean(axis=0)
        return {
            "truth": truth,
            "mean": mean,
            "std": members.std(axis=0, ddof=1),
            "error": mean - truth,
        }

    first, last = fields(shots[0]), fields(shots[-1])
    height = float(np.nanpercentile(np.abs(first["truth"]), 99.5))
    spread = float(np.nanpercentile(first["std"], 99.5))
    # The spread falls by an order of magnitude or more over the analyses:
    # on a logarithmic scale, from the start's down to the last analysis's.
    floor = min(float(np.nanpercentile(last["std"], 1.0)), 0.1 * spread)
    # Each map's title, colour map and scale, and the colour bar it shares.
    panels = {
        "truth": ("the truth", COLORMAPS[0], Normalize(-height, height), "height (m)"),
        "mean": (
            "the estimate: the members' mean",
            COLORMAPS[0],
            Normalize(-height, height),
            "height (m)",
        ),
        "std": (
            "its uncertainty: the members' standard deviation",
            COLORMAPS[2],
            LogNorm(floor, spread),
            "standard deviation (m), logarithmic",
        ),
        "error": (
            "the estimate's error",
            COLORMAPS[1],
            Normalize(-spread, spread),
            "error (m)",
        ),
    }
    rows = LAYOUTS[scale.animation_error]
    size = SIZES[scale.animation_error]
    fig, table = plt.subplots(
        len(rows), len(rows[0]), figsize=size, layout="constrained", squeeze=False
    )
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - 0.45 / size[1]))
    axes = {key: table[i, j] for i, row in enumerate(rows) for j, key in enumerate(row)}
    extent = (0.0, s.main.lengths[0], 0.0, s.main.lengths[1])
    land = land_polygons(s.main.coarse)
    images, marks = {}, []
    for key, ax in axes.items():
        name, cmap, norm, _ = panels[key]
        images[key] = ax.imshow(
            first[key], origin="lower", extent=extent, cmap=cmap, norm=norm
        )
        draw_land(ax, land)
        frame_map(ax, s.main.lengths)
        ax.set_title(name, loc="left")
        marks.append(
            ax.scatter(
                [], [], s=9, c="#111111", edgecolors="white", linewidths=0.4, zorder=4
            )
        )
    shared: dict[str, list] = {}
    for key in axes:
        shared.setdefault(panels[key][3], []).append(key)
    for label, keys in shared.items():
        bar = fig.colorbar(
            images[keys[0]],
            ax=[axes[key] for key in keys],
            label=label,
            location="right" if scale.animation_error else "bottom",
            shrink=0.85 if scale.animation_error else 0.6,
            aspect=25,
        )
        if isinstance(images[keys[0]].norm, LogNorm):
            # Ones, twos and fives of each decade, in plain numbers.
            bar.locator = LogLocator(subs=(1.0, 2.0, 5.0))
            bar.formatter = FuncFormatter(lambda value, _: f"{value:g}")
            bar.ax.xaxis.set_minor_formatter(NullFormatter())
            bar.ax.yaxis.set_minor_formatter(NullFormatter())
            bar.update_ticks()
    heading = fig.text(0.01, 0.975, "", ha="left", va="center", fontsize=13)
    sequence = [
        k
        for k, shot in enumerate(shots)
        for _ in range(scale.analysis_hold if shot.kind != "run" else 1)
    ]

    def show(n: int) -> list:
        shot = shots[sequence[n]]
        now = fields(shot)
        for key, image in images.items():
            image.set_data(now[key])
        points = shot.observed if shot.observed is not None else np.zeros((0, 2))
        for mark in marks:
            mark.set_offsets(points)
        what = {
            "run": "the members run on",
            "forecast": f"the forecast, {len(points)} data arriving",
            "analysis": f"the analysis of {len(points)} data",
        }[shot.kind]
        heading.set_text(
            f"shallow_water: the ensemble filter, {title} ({scale.name}) at "
            f"{shot.hour:.1f} h: {what}"
        )
        return [*images.values(), *marks, heading]

    movie = animation.FuncAnimation(fig, show, frames=len(sequence), blit=False)
    path = outdir / f"filter_{scale.animation_form}.{scale.animation_format}"
    movie.save(path, writer=write, dpi=scale.animation_dpi)
    plt.close(fig)
    print(
        f"  {len(sequence)} frames, the forecast and the analysis each held for "
        f"{scale.analysis_hold}; the fields sampled every {sampling:.1f} km; the "
        f"whole {time.perf_counter() - started:.0f} s; "
        f"{path.stat().st_size / 2**20:.1f} MB written to {path}"
    )
    return {**checks, "path": path, "frames": len(sequence)}


def main() -> None:
    """Make the animation from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
