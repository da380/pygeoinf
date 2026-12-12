"""What the app's animations share: the writer of a format, the sampling a
resolution asks for, and a run of the model cut into frames."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

import matplotlib
import matplotlib.animation as animation
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from .scale import Scale

# The formats Pillow writes, and the one ffmpeg does.
PILLOW = ("gif", "webp", "png")
FFMPEG = "mp4"


# The greys a GIF's palette keeps for text, edges and arrows, black to white.
GREYS = 32


def palette(colormaps: Sequence[str], extra: Sequence[str], /) -> Image.Image:
    """A GIF's 256 colours: each colour map's in equal shares, the extra
    colours and a ramp of greys."""
    fixed = [to_rgb(colour) for colour in extra]
    share = (256 - GREYS - len(fixed)) // max(1, len(colormaps))
    levels = np.linspace(0.0, 1.0, share)
    colours = [
        np.repeat(np.linspace(0.0, 1.0, GREYS)[:, None], 3, axis=1),
        np.reshape(fixed, (-1, 3)),
        *(matplotlib.colormaps[name](levels)[:, :3] for name in colormaps),
    ]
    table = np.round(255.0 * np.vstack(colours)).astype(np.uint8)
    table = np.vstack([table, np.zeros((256 - len(table), 3), np.uint8)])
    image = Image.new("P", (1, 1))
    image.putpalette(table.ravel().tolist())
    return image


def quantized(frame: Image.Image, colours: Image.Image, /) -> Image.Image:
    """A frame with every pixel the nearest colour of a palette, exactly:
    Pillow's own search is approximate, and takes white, for one, to the
    palest colour of a map beside it. Each of the frame's distinct colours
    is matched once."""
    table = np.reshape(colours.getpalette()[: 3 * 256], (-1, 3)).astype(np.int32)
    rgb = np.asarray(frame.convert("RGB"), dtype=np.int32)
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    unique, inverse = np.unique(packed, return_inverse=True)
    distinct = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], axis=1)
    nearest = np.empty(len(unique), dtype=np.uint8)
    for start in range(0, len(unique), 4096):
        chunk = distinct[start : start + 4096, None, :] - table[None, :, :]
        nearest[start : start + 4096] = np.argmin((chunk**2).sum(axis=2), axis=1)
    image = Image.fromarray(nearest[inverse.reshape(-1)].reshape(rgb.shape[:2]), "P")
    image.putpalette(colours.getpalette())
    return image


class _PaletteWriter(animation.PillowWriter):
    """Pillow's writer with every frame quantized, undithered, to one palette:
    a GIF's colour maps then keep their own colours, frame after frame,
    where a palette made for each frame takes from the commonest colours
    and moves between frames."""

    def __init__(self, colours: Image.Image, /, *, fps: int) -> None:
        super().__init__(fps=fps)
        self._palette = colours

    def grab_frame(self, **savefig_kwargs: Any) -> None:
        super().grab_frame(**savefig_kwargs)
        self._frames[-1] = quantized(self._frames[-1], self._palette)


def writer(
    scale: Scale,
    /,
    *,
    colormaps: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> animation.AbstractMovieWriter:
    """The writer of the scale's format, refused before any run if it
    cannot be written. A GIF is written with one palette of the figure's
    colour maps and its extra colours, where these are given."""
    if scale.animation_format == "gif" and colormaps:
        colours = palette(colormaps, extra)
        return _PaletteWriter(colours, fps=scale.frames_per_second)
    if scale.animation_format in PILLOW:
        return animation.PillowWriter(fps=scale.frames_per_second)
    if scale.animation_format == FFMPEG:
        if not animation.writers.is_available("ffmpeg"):
            raise RuntimeError(
                "An mp4 needs ffmpeg on the path; --animation-format gif, webp "
                "or png needs nothing beyond matplotlib."
            )
        return animation.FFMpegWriter(fps=scale.frames_per_second)
    raise ValueError(
        f"The animation is one of {', '.join((*PILLOW, FFMPEG))}, not "
        f"{scale.animation_format!r}."
    )


def spacing(scale: Scale, lengths: Any, width: float, /) -> float:
    """The fields' sampling, km: the scale's, or once a pixel of a map
    *width* inches wide."""
    if scale.animation_spacing is not None:
        return scale.animation_spacing
    return lengths[0] / (width * scale.animation_dpi)


def every(scale: Scale, water: Any, /) -> int:
    """The model's steps between two frames."""
    return max(1, round(scale.frame_minutes * 60.0 / water.dt))


def run_through(
    water: Any, u: np.ndarray, tau: np.ndarray, steps: int, every: int, /
) -> Iterator[np.ndarray]:
    """A run of *steps* of the model, from a DG state and a wind, cut into
    pieces of *every* steps: each piece's DG state in turn, the last after
    *steps* exactly. The wind decays over each piece as over the whole run,
    so the pieces are the run, but for rounding."""
    done = 0
    while done < steps:
        count = min(every, steps - done)
        u = water.native.run(u, count, water.dt, tau)
        tau = math.exp(-count * water.dt / water.physics.wind_time) * tau
        done += count
        yield u
