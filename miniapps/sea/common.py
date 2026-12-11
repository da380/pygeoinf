"""What the apps' part scripts share: the command line built from a scale,
where a run writes, one generator per part, and the figures' map drawing.

Each part writes its own figures, titled with the app and the part; maps
draw x across and y up the page in km, with the land filled from the coarse
mesh's land elements. A run writes under ``results/`` in the directory of
the app whose scale it was given.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import inspect
import os
import pathlib
import re
import sys
import typing
from typing import Any, Iterator, Sequence

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import threadpoolctl  # noqa: E402

# The scale's fields that are not command-line options.
FIXED = frozenset({"name"})


def _field_help(kind: type, /) -> dict[str, str]:
    """Each field's line under ``Attributes:`` in a dataclass's docstring."""
    found: dict[str, str] = {}
    name, inside = None, False
    for line in (inspect.getdoc(kind) or "").splitlines():
        if line.strip() == "Attributes:":
            inside = True
        elif inside and (match := re.match(r" {4}(\w+): (.*)", line)):
            name = match[1]
            found[name] = match[2].strip()
        elif inside and name and line.startswith(" " * 8):
            found[name] += " " + line.strip()
        elif inside and line.strip():
            break
    return found


# The types a tuple's items are read as, a bool before the int it is.
_ITEMS = (bool, int, float, str)


def _reader(hint: Any, value: Any, /) -> dict[str, Any]:
    """How a field of a given annotation and preset value is read from the
    command line: a flag pair for a bool, one or more values for a tuple,
    ``none`` for an optional field's ``None``, else the type itself. A
    tuple's items are of its annotation's type, or of its preset's first
    item's where the annotation does not say."""
    if hint is bool:
        return {"action": argparse.BooleanOptionalAction}
    arguments = typing.get_args(hint)
    if typing.get_origin(hint) is tuple:
        item = arguments[0] if arguments[0] in _ITEMS else type(value[0])
        item = next((kind for kind in _ITEMS if issubclass(item, kind)), str)
        return {"type": item, "nargs": "+", "metavar": item.__name__}
    if type(None) in arguments:
        (inner,) = (a for a in arguments if a is not type(None))

        def optional(text: str) -> Any:
            return None if text.lower() == "none" else inner(text)

        optional.__name__ = inner.__name__
        return {"type": optional, "metavar": f"{inner.__name__}|none"}
    return {"type": hint, "metavar": hint.__name__}


def _shown(value: Any, /) -> str:
    """A preset's value as ``--help`` shows it: a tuple as its items, a long
    one cut short."""
    if not isinstance(value, tuple):
        return str(value)
    items = [str(item) for item in value]
    if len(items) > 12:
        items = items[:4] + ["...", items[-1], f"({len(items)} values)"]
    return " ".join(items)


def parse(
    description: str,
    /,
    *,
    quick: Any,
    full: Any,
    fixed: frozenset[str] = FIXED,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """The command line every script takes, built from the scale's dataclass.

    ``--quick`` or ``--full`` (the default) picks a preset; then every field
    of the scale but those in *fixed* is an option named after it
    (``noise_std`` is ``--noise-std``), typed by its annotation, its default
    the chosen preset's value, and its help the field's line in the
    dataclass's docstring. The options given are applied to the preset by
    :func:`dataclasses.replace`. ``--outdir`` says where the figures go.

    Args:
        description: what ``--help`` prints first, a script's docstring.
        quick: the quick preset.
        full: the full preset, of the same dataclass.
        fixed: the fields that are not options.
        argv: the arguments, or ``None`` for the command line's own.

    Returns:
        The parsed arguments, with ``scale`` the preset with the options
        applied and ``outdir`` the directory, made.
    """
    choice = argparse.ArgumentParser(add_help=False)
    presets = choice.add_mutually_exclusive_group()
    presets.add_argument("--quick", action="store_true", help="the quick scale")
    presets.add_argument(
        "--full", action="store_true", help="the full scale (the default)"
    )
    preset = quick if choice.parse_known_args(argv)[0].quick else full
    parser = argparse.ArgumentParser(
        description=description,
        parents=[choice],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--outdir",
        type=pathlib.Path,
        default=None,
        help="where the figures go (default: results/, results/quick/ at the "
        "quick scale)",
    )
    group = parser.add_argument_group(
        f"the scale, each default the {preset.name} preset's"
    )
    hints = typing.get_type_hints(type(preset))
    helps = _field_help(type(preset))
    for field in dataclasses.fields(preset):
        if field.name in fixed:
            continue
        value = getattr(preset, field.name)
        action = group.add_argument(
            "--" + field.name.replace("_", "-"),
            dest=field.name,
            default=value,
            help=helps.get(field.name, field.name).rstrip(".").replace("%", "%%"),
            **_reader(hints[field.name], value),
        )
        if "%(default)" not in action.help:
            action.help += f" (default: {_shown(value)})".replace("%", "%%")
    arguments = parser.parse_args(argv)
    changes = {
        field.name: getattr(arguments, field.name)
        for field in dataclasses.fields(preset)
        if field.name not in fixed
    }
    for name, value in changes.items():
        if isinstance(getattr(preset, name), tuple):
            changes[name] = tuple(value)
    arguments.scale = dataclasses.replace(preset, **changes)
    arguments.outdir = output_directory(arguments.quick, arguments.outdir, scale=preset)
    return arguments


def results_directory(scale: Any, /) -> pathlib.Path:
    """``results/`` in the directory of the app whose scale this is: beside
    the package that defines the scale's class."""
    module = sys.modules[type(scale).__module__]
    return pathlib.Path(module.__file__).resolve().parents[1] / "results"


def output_directory(
    quick: bool, outdir: pathlib.Path | None, /, *, scale: Any
) -> pathlib.Path:
    """The app's ``results/`` (:func:`results_directory`) at the full scale
    and its ``quick/`` at the quick one, unless a directory is given; made if
    it is not there. The app is looked up only when no directory is given."""
    if outdir is None:
        results = results_directory(scale)
        outdir = results / "quick" if quick else results
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


@contextlib.contextmanager
def on_threads() -> Iterator[None]:
    """The library's loops on threads, joblib's threading backend, with BLAS
    and OpenMP held to one thread inside them: the extension's objects
    cannot be pickled for processes, and a thread pool of BLAS in each of
    several workers would contend for the cores."""
    with (
        joblib.parallel_config(backend="threading"),
        threadpoolctl.threadpool_limits(limits=1),
    ):
        yield


def part_rng(seed: int, part: str) -> np.random.Generator:
    """One generator per part, so a part gives the same answer run alone or in order."""
    return np.random.default_rng([seed, ord(part)])


def save(fig: Any, path: pathlib.Path, /, *, title: str) -> None:
    """Title the figure, write it and close it; nothing is shown on screen."""
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"figure written to {path}")


# The colors of land and of the coast's edges on every map.
LAND = "#d8c9a8"


def land_polygons(coarse: Any, /, *, samples: int = 12) -> np.ndarray:
    """The coarse mesh's land elements as polygons, each element's four
    curved edges sampled."""
    outlines = coarse.outlines(samples)
    attributes = coarse.attributes()
    return outlines[attributes == 2].reshape(-1, 4 * samples, 2)


def draw_land(ax: Any, polygons: np.ndarray, /) -> None:
    """Fill the land on a map axis."""
    from matplotlib.collections import PolyCollection

    ax.add_collection(
        PolyCollection(
            polygons, facecolors=LAND, edgecolors=LAND, linewidths=0.6, zorder=3
        )
    )


def frame_map(
    ax: Any, lengths: Sequence[float], /, *, box: Sequence[float] | None = None
) -> None:
    """Equal axes in km over the whole map or a box ``(x0, x1, y0, y1)``."""
    ax.set_aspect("equal")
    if box is None:
        ax.set_xlim(0.0, lengths[0])
        ax.set_ylim(0.0, lengths[1])
    else:
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def tidy(ax: Any, /) -> None:
    """A recessive frame and grid for a line chart."""
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
