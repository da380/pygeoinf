"""
The shallow-water mini-app keeps working.

``miniapps/shallow_water`` runs shallow water on the coastal sea by
discontinuous Galerkin in MFEM, its derivative and adjoint in C++, as a
state space of five fields of the random-fields app's ``H^{5/4}``, and
assimilates a record of tide gauges and altimetry tracks with the package's
ensemble Kalman filter, on the mini-apps' shared coastal code in
``miniapps/sea`` (whose own pieces, the model's runs and transposes among
them and its operators' adjoints, ``test_miniapp_sea.py`` tests). Here every
part runs once through its own entry point at a setting smaller than the
quick scale, a few analyses with a few data and a small ensemble, and what
it shows is asserted.

The extension needs MFEM, which ``miniapps/install_mfem.py`` builds, and
``miniapps/sea/build.py`` builds the extension; without both the tests skip
and say so. Everything here is slow.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.machinery
import math
import pathlib
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.slow

MINIAPP = pathlib.Path(__file__).resolve().parents[1] / "miniapps" / "shallow_water"
SEA = MINIAPP.parent / "sea"
MODULES = (
    "src.native",
    "src.scale",
    "src.water",
    "src.experiment",
    "src.observing",
    "src.common",
    "src.filtering",
    "src.movie",
)
SCRIPTS = ("model", "ensemble", "animate", "animate_filter", "run_all")
FIGURES = (
    "model_depth",
    "model_gap",
    "model_kelvin",
    "ensemble_stochastic",
    "ensemble_square_root",
)
HOUR = 3600.0


def _forget() -> None:
    """Drop the app's names, and any other app's of the same names. The
    extension, a top-level module, stays."""
    for name in list(sys.modules):
        if name == "src" or name.startswith("src.") or name in SCRIPTS:
            del sys.modules[name]


def _module(name: str):
    sys.path.insert(0, str(MINIAPP))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(MINIAPP))


@pytest.fixture(scope="module")
def app():
    """The mini-app's modules and scripts, keyed by their last names."""
    if not (SEA / "cpp" / "water" / "shallow.cpp").exists():
        pytest.skip(f"The mini-app's shared code is not at {SEA}.")
    if importlib.machinery.PathFinder.find_spec("mfemfields", [str(SEA)]) is None:
        pytest.skip(
            "The MFEM extension is not built: run python miniapps/install_mfem.py, "
            "then python miniapps/sea/build.py."
        )
    _forget()
    try:
        modules = {name.split(".")[-1]: _module(name) for name in MODULES + SCRIPTS}
    except ImportError as error:
        _forget()
        pytest.skip(f"The MFEM extension is built but does not import: {error}")
    yield modules
    _forget()


def test_every_field_of_the_scale_is_an_option(app, tmp_path):
    scale = app["scale"]
    arguments = app["common"].parse(
        "",
        quick=scale.QUICK,
        full=scale.FULL,
        argv=["--quick", "--outdir", str(tmp_path)],
    )
    assert arguments.scale == scale.QUICK
    arguments = app["common"].parse(
        "",
        quick=scale.QUICK,
        full=scale.FULL,
        argv=["--members", "7", "--no-wind", "--outdir", str(tmp_path)],
    )
    assert arguments.scale == dataclasses.replace(scale.FULL, members=7, wind=False)


def test_a_run_writes_beside_the_app(app):
    common, scale = app["common"], app["scale"]
    assert common.results_directory(scale.QUICK) == MINIAPP / "results"


@pytest.fixture(scope="module")
def scale(app):
    """Smaller than the quick scale: two analyses, four gauges and one track
    sampled sparsely, a small ensemble."""
    return dataclasses.replace(
        app["scale"].QUICK,
        window=2 * 6 * HOUR,
        amplitudes=(1.0, 3.0),
        filter_analyses=2,
        gauges=4,
        tracks=1,
        track_spacing=400.0,
        members=6,
        n_jobs=4,
    )


@pytest.fixture(scope="module")
def results(app, scale, tmp_path_factory):
    outdir = tmp_path_factory.mktemp("figures")
    return {
        "a": app["model"].run(scale, outdir=outdir),
        "b": app["ensemble"].run(scale, outdir=outdir),
        "outdir": outdir,
    }


def test_a_the_model(results):
    a = results["a"]
    assert a["rest"] == 0.0
    assert a["raised"] < 1e-12
    assert a["loop"] < 1e-13
    # This app's derivative is second order; MFEM's own is first.
    assert all(b < 0.02 * c for c, b in zip(a["taylor"], a["taylor"][1:]))
    assert all(b > 0.05 * c for c, b in zip(a["mfem_taylor"], a["mfem_taylor"][1:]))
    assert a["mass"] < 1e-12
    assert a["energy"] < 1.0 and a["energy_rise"] <= 0.0
    assert a["derivative"] < 1e-5
    assert a["adjoint_tangent"] < 1e-9 and a["adjoint_linear"] < 1e-9
    assert a["at_rest"] < 1e-12
    # Two propagators are one, but for what the projection drops.
    assert 0.0 < a["composition"] < 0.05
    assert a["threads"]
    gaps = [max(a["gap"][amplitude]["gaps"]) for amplitude in (1.0, 3.0)]
    assert 0.0 < gaps[0] < gaps[1]


def test_b_the_ensemble_filter(results):
    b = results["b"]
    # The taper's prior as discretized, its variance near one, divided by it.
    assert abs(b["correlation_variance"] - 1.0) < 0.1
    for form in ("stochastic", "square_root"):
        score = b[form]
        assert score["broke"] is None
        assert len(score["errors"]) == 2
        assert all(math.isfinite(e) and e > 0.0 for e in score["errors"])
        assert all(spread > 0.0 for spread in score["spreads"])
        assert 0.0 <= score["coverage"] <= 1.0
        # The analysis narrows the forecast: its spread at the points is the
        # smaller at every analysis.
        for forecast, analysis in zip(score["forecasts"], score["analyses"]):
            assert np.sqrt(np.mean(analysis[1] ** 2)) < np.sqrt(
                np.mean(forecast[1] ** 2)
            )


class _Breaking:
    """A started filter whose forecast to the second datum raises."""

    def __init__(self, error: Exception) -> None:
        self.error, self.analyzed = error, []

    def analyze(self, datum):
        if len(self.analyzed) == 1:
            raise self.error
        self.analyzed.append(datum)

    def result(self):
        return tuple(self.analyzed)


def test_a_filter_whose_member_runs_dry_ends_at_the_analysis_before(app):
    error = app["native"].mfemfields.ModelBreak(
        "The sea ran dry: a depth of -0.1 m, at a depth at rest of 25 m."
    )
    result, broke = app["filtering"].assimilate(_Breaking(error), ["a", "b", "c"])
    assert result == ("a",)
    assert broke == str(error)


def test_a_filter_raises_errors_other_than_the_models_break(app):
    with pytest.raises(RuntimeError, match="singular"):
        app["filtering"].assimilate(_Breaking(RuntimeError("singular")), ["a", "b"])


def test_a_run_that_leaves_the_models_range_raises_its_break(app, scale):
    """A height far below the depth at rest runs the sea dry at once, and a
    state that is not a number is caught at the run's end if not before."""
    s = app["experiment"].setup(scale)
    native, n = s.water.native, s.water.native.sea_size
    break_ = app["native"].mfemfields.ModelBreak
    assert issubclass(break_, RuntimeError)
    dry = native.copy_in(np.full(n, -1000.0), np.zeros(n), np.zeros(n))
    with pytest.raises(break_, match="ran dry"):
        native.run(dry, 1, s.water.dt)
    broken = native.copy_in(np.zeros(n), np.zeros(n), np.zeros(n))
    broken[-1] = np.nan
    with pytest.raises(break_, match="not a number"):
        native.run(broken, 1, s.water.dt)


def test_the_figures_were_written(results):
    for name in FIGURES:
        assert (results["outdir"] / f"{name}.png").exists()


@pytest.mark.parametrize("start", ["draw", "bump"])
def test_an_animation_is_written(app, scale, tmp_path, start):
    from PIL import Image

    short = dataclasses.replace(
        scale, animation_start=start, animation_hours=2.0, frame_minutes=60.0
    )
    path = app["animate"].run(short, outdir=tmp_path)
    assert path == tmp_path / "animation.gif"
    with Image.open(path) as movie:
        assert movie.n_frames == 3


def test_a_gif_keeps_its_colour_maps_colours(app):
    """Every colour of the maps the palette is made from is in it, to the
    rounding of eight bits, besides black, white and the extra colour."""
    import matplotlib

    colours = app["movie"].palette(("RdBu_r", "Purples"), ("#d8c9a8",))
    table = np.reshape(colours.getpalette()[: 3 * 256], (-1, 3))
    for name in ("RdBu_r", "Purples"):
        for end in (0.0, 1.0):
            colour = np.round(255 * np.array(matplotlib.colormaps[name](end)[:3]))
            assert np.min(np.abs(table - colour).sum(axis=1)) == 0
    for colour in ((0, 0, 0), (255, 255, 255), (0xD8, 0xC9, 0xA8)):
        assert np.min(np.abs(table - colour).sum(axis=1)) == 0


def test_a_frame_takes_the_nearest_colours_of_its_palette(app):
    """Exactly: every colour of the palette stays itself, white beside the
    palest colour of a map among them."""
    from PIL import Image

    colours = app["movie"].palette(("RdBu_r", "Purples"), ("#d8c9a8",))
    table = np.reshape(colours.getpalette()[: 3 * 256], (-1, 3)).astype(np.uint8)
    frame = Image.fromarray(table[None, :, :], "RGB")
    back = np.asarray(app["movie"].quantized(frame, colours).convert("RGB"))
    assert np.array_equal(back[0], table)


@pytest.mark.parametrize("error", [False, True])
def test_the_filter_is_animated_along_its_own_path(app, scale, tmp_path, error):
    """The members run through each interval end at the filter's forecast:
    the same mean, the spread in the ratio of the inflation; and the truth's
    run at its record. In a row of three maps, and in four with the error."""
    from PIL import Image

    short = dataclasses.replace(
        scale, frame_minutes=180.0, analysis_hold=1, animation_error=error
    )
    out = app["animate_filter"].run(short, outdir=tmp_path)
    assert out["path"] == tmp_path / "filter_stochastic.gif"
    assert out["mean_gap"] < 1e-9
    assert out["spread_ratio"] == pytest.approx((short.inflation,) * 2, rel=1e-9)
    assert out["truth_gap"] < 1e-9
    # The start, a frame inside each six-hour interval, and the forecast and
    # the analysis at each of the two analyses.
    assert out["frames"] == 1 + 2 * 1 + 2 * 2
    with Image.open(out["path"]) as movie:
        assert movie.n_frames == out["frames"]


def test_run_all_runs_every_part_in_order(app, scale, monkeypatch, tmp_path):
    order = []
    for part, name in (("a", "model"), ("b", "ensemble")):
        monkeypatch.setattr(
            app[name], "run", lambda scale, outdir, part=part: order.append(part)
        )
    out = app["run_all"].run_all(scale, outdir=tmp_path)
    assert order == ["a", "b"]
    assert set(out) == {"a", "b"}
