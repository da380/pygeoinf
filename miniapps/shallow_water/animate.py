"""An animation of the sea: the nonlinear model run, its height in colour and
its currents as arrows.

The run starts from a draw of the initial state's law, a height from the
coast-following prior with its transports in geostrophic balance and a wind
(or, with ``--animation-start bump``, from a bump of water at the south
coast, at rest), and runs the nonlinear model as the record's truth runs:
the wind decaying through each interval and renewed at every analysis by a
fresh draw of its law, ``sqrt(1 - a^2)`` times one. Every frame projects the
DG field onto the state space, the height and the transports there, and the
currents are the transports over the depth.

Not one of the parts: ``python animate.py --quick`` writes
``results/quick/animation.gif``, 1000 by 600 pixels, by Pillow, which
matplotlib has. ``--animation-dpi`` sets the resolution, the layout kept
(200 gives 2000 by 1200), and the height is sampled once a pixel unless
``--animation-spacing`` says otherwise. A GIF has 256 colours a frame and
grows large at high resolution; ``--animation-format webp`` (or ``png``,
lossless and larger) keeps every colour in a far smaller file, and ``mp4``
needs ffmpeg. The length, the time between frames, the frame rate and where
it starts are options of the scale, as is every other setting.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from src.common import LAND, draw_land, frame_map, land_polygons, parse, part_rng
from src.experiment import setup
from src.movie import spacing, writer
from src.native import mfemfields as mf
from src.places import SOUTH
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid
from src.water import HOUR

# The bump of water an animation may start from: at the south coast, km, m.
BUMP = (1600.0, SOUTH + 30.0, 80.0, 1.0)

# The figure's size, inches, and the map's width in it.
SIZE = (10.0, 6.0)
MAP_WIDTH = 8.0


def _start(scale: Scale, s: Any, rng: Any, /) -> tuple[np.ndarray, np.ndarray]:
    """The DG state and the wind the run starts from."""
    water = s.water
    if scale.animation_start == "bump":
        top = s.main.hierarchy.levels - 1
        xy = np.asarray(s.main.hierarchy.dof_positions(top, mf.Domain.SEA))
        squared = (xy[:, 0] - BUMP[0]) ** 2 + (xy[:, 1] - BUMP[1]) ** 2
        eta = BUMP[3] * np.exp(-squared / (2.0 * BUMP[2] ** 2))
        zero = np.zeros_like(eta)
        return water.native.copy_in(eta, zero, zero), np.zeros(2 * len(eta))
    if scale.animation_start != "draw":
        raise ValueError(
            "The animation starts from 'draw' or 'bump', not "
            f"{scale.animation_start!r}."
        )
    return water.dg(s.initial.sample(rng=rng))


def frames(scale: Scale, s: Any, /) -> tuple[list[float], list[tuple]]:
    """The run's frames: the hour of each, and the height and the two
    transports on the state space's degrees of freedom."""
    water, native = s.water, s.water.native
    rng = part_rng(scale.seed, "m")
    u, tau = _start(scale, s, rng)
    every = max(1, round(scale.frame_minutes * 60.0 / water.dt))
    interval = every * water.dt
    count = int(scale.animation_hours * HOUR / interval)
    decay = math.exp(-interval / scale.wind_time)
    fresh = math.sqrt(1.0 - water.decay(scale.cadence) ** 2)
    hours, states = [0.0], [native.project(u)]
    t, renewed = 0.0, 0
    for _ in range(count):
        u = native.run(u, every, water.dt, tau)
        t += interval
        tau = decay * tau
        if scale.wind and int(t // scale.cadence) > renewed:
            renewed = int(t // scale.cadence)
            kick = [s.space.values(s.wind.measure.sample(rng=rng)) for _ in range(2)]
            tau = tau + fresh * np.concatenate(kick)
        hours.append(t / HOUR)
        states.append(native.project(u))
    return hours, states


def run(scale: Scale, /, *, outdir: pathlib.Path) -> pathlib.Path:
    """Make the animation and write it; return where."""
    started = time.perf_counter()
    print(f"An animation of the sea ({scale.name} scale)")
    write = writer(scale, colormaps=("RdBu_r",), extra=(LAND,))
    s = setup(scale)
    hours, states = frames(scale, s)
    computed = time.perf_counter() - started
    depth = scale.deep - (scale.deep - scale.coast) * s.field.values
    sampling = spacing(scale, s.main.lengths, MAP_WIDTH)
    grid = PlotGrid(s.space, s.main.lengths, spacing=sampling)
    arrows = PlotGrid(s.space, s.main.lengths, spacing=scale.arrow_spacing)
    heights = [grid.from_values(eta) for eta, _, _ in states]
    currents = [
        (arrows.from_values(qx / depth), arrows.from_values(qy / depth))
        for _, qx, qy in states
    ]
    limit = float(np.nanpercentile(np.abs(np.array(heights)), 99.5))
    speed = float(np.nanpercentile([np.hypot(*c) for c in currents], 99.5))
    extent = (0.0, s.main.lengths[0], 0.0, s.main.lengths[1])

    fig, ax = plt.subplots(figsize=SIZE, constrained_layout=True)
    image = ax.imshow(
        heights[0],
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    xx, yy = np.meshgrid(arrows.x, arrows.y)
    quiver = ax.quiver(
        xx,
        yy,
        *currents[0],
        color="#333333",
        scale=speed * 25.0,
        width=0.0025,
    )
    ax.quiverkey(quiver, 0.88, 1.03, speed, f"{speed:.2f} m/s", labelpos="E")
    draw_land(ax, land_polygons(s.main.coarse))
    frame_map(ax, s.main.lengths)
    fig.colorbar(image, ax=ax, shrink=0.8, label="height (m)")
    title = ax.set_title("", loc="left")

    def show(k: int) -> tuple:
        image.set_data(heights[k])
        quiver.set_UVC(*currents[k])
        title.set_text(f"shallow_water: the sea at {hours[k]:.1f} h ({scale.name})")
        return image, quiver, title

    movie = animation.FuncAnimation(fig, show, frames=len(heights), blit=False)
    path = outdir / f"animation.{scale.animation_format}"
    movie.save(path, writer=write, dpi=scale.animation_dpi)
    plt.close(fig)
    print(
        f"  {len(heights)} frames over {hours[-1]:.0f} h, one every "
        f"{60 * (hours[1] - hours[0]):.0f} min, {SIZE[0] * scale.animation_dpi:.0f} "
        f"by {SIZE[1] * scale.animation_dpi:.0f} pixels, the height sampled every "
        f"{sampling:.1f} km: the run {computed:.0f} s, the whole "
        f"{time.perf_counter() - started:.0f} s; {path.stat().st_size / 2**20:.1f} "
        f"MB written to {path}"
    )
    return path


def main() -> None:
    """Make the animation from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
