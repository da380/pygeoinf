"""
The random-fields mini-app keeps working.

``miniapps/random_fields`` builds Matérn priors by the SPDE method on a
coastal MFEM mesh, as library measures on the Sobolev space ``H^{5/4}`` of
the sea, a ``HilbertSpace`` with no coordinates backed by MFEM through a
nanobind extension. The pieces are tested on small meshes: the map and its
guards, the space and its white noise, the rational approximations and their
guards, the bare torus against the library's exact measure on the periodic
box, and the threads' bit-for-bit claim. Then the quick scale is built
through the scripts' own command line, every part runs once at it, each
through its own entry point, and what it shows is asserted.

The extension needs MFEM, which ``miniapps/install_mfem.py`` builds, and the
app's ``build.py`` builds the extension; without both the tests skip and say
so. Everything here is slow.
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

from pygeoinf import testing

pytestmark = pytest.mark.slow

MINIAPP = pathlib.Path(__file__).resolve().parents[1] / "miniapps" / "random_fields"
# The app's modules, in the package ``src``, and its part scripts, which
# import each other and the package by their plain names. Other mini-apps
# use the same names.
MODULES = (
    "src.native",
    "src.scale",
    "src.domain",
    "src.rational",
    "src.space",
    "src.priors",
    "src.coast",
    "src.data",
    "src.experiment",
    "src.common",
)
SCRIPTS = ("ladder", "boundary", "anisotropy", "posterior", "evidence", "run_all")
FIGURES = (
    "ladder_mesh",
    "ladder_torus",
    "ladder_rational",
    "boundary_std",
    "boundary_profiles",
    "boundary_headland",
    "anisotropy_field",
    "anisotropy_draws",
    "anisotropy_places",
    "posterior_data",
    "posterior_fields",
    "posterior_regions",
    "posterior_low_rank",
    "evidence",
)


def _forget() -> None:
    """Drop the app's names, and any other app's of the same names."""
    for name in list(sys.modules):
        if name == "src" or name.startswith("src.") or name in SCRIPTS:
            del sys.modules[name]


def _module(name: str):
    """One of the mini-app's modules or scripts, imported by name with the
    app's directory on the path for the duration, as a script run there
    would find it."""
    sys.path.insert(0, str(MINIAPP))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(MINIAPP))


@pytest.fixture(scope="module")
def app():
    """The mini-app's modules and scripts, keyed by their last names."""
    if not (MINIAPP / "cpp" / "bindings.cpp").exists():
        pytest.skip(f"The mini-app is not at {MINIAPP}.")
    spec = importlib.machinery.PathFinder.find_spec(
        "mfemfields", [str(MINIAPP / "src")]
    )
    if spec is None:
        pytest.skip(
            "The MFEM extension is not built: run python miniapps/install_mfem.py, "
            "then python miniapps/random_fields/build.py."
        )
    _forget()
    try:
        modules = {name.split(".")[-1]: _module(name) for name in MODULES + SCRIPTS}
    except ImportError as error:
        _forget()
        pytest.skip(f"The MFEM extension is built but does not import: {error}")
    yield modules
    _forget()


@pytest.fixture(scope="module")
def quick(app):
    """The quick preset."""
    return app["scale"].QUICK


@pytest.fixture(scope="module")
def bare(app, quick):
    """A small bare torus at no refinement, its space and its isotropic
    Neumann prior."""
    dm = app["domain"]
    domain = dm.build(dm.bare_layout(quick, cells=8), quick, refinements=0)
    space = app["space"].space_of(domain, quick)
    prior = app["priors"].prior_of(space, quick, coast="neumann")
    return domain, space, prior


class TestTheMap:
    def test_the_main_map_passes_its_guards(self, app, quick):
        dm = app["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        ratio, _, _, _, coast_error, _ = main.coarse.quality()
        # Well clear of the guards, which refuse below 0.05 and above 1 km.
        assert ratio > 0.3
        assert coast_error < 0.05
        mf = app["native"].mfemfields
        sea = main.hierarchy.size(main.hierarchy.levels - 1, mf.Domain.SEA)
        torus = main.hierarchy.size(main.hierarchy.levels - 1, mf.Domain.TORUS)
        assert 0 < sea < torus

    @staticmethod
    def _layout(mf, dm, quick, bump):
        coast = mf.Coast(250.0, [mf.Bump(*bump)])
        return mf.Layout(
            cell=dm.CELL,
            nx=dm.NX,
            ny=dm.NY,
            land_rows=list(dm.LAND_ROWS),
            blocks=[mf.Block(8, 4, 12, coast, core=dm.CORE)],
            geometry_order=quick.geometry_order,
        )

    def test_a_bump_too_narrow_for_the_cells_is_refused(self, app, quick):
        dm, mf = app["domain"], app["native"].mfemfields
        # A headland far narrower than a cell: the cubic coast misses it.
        layout = self._layout(mf, dm, quick, (150.0, 0.0, 0.05))
        with pytest.raises(ValueError, match="too narrow"):
            mf.CoarseMesh(layout)
        # Wider, the same headland is accepted.
        mf.CoarseMesh(self._layout(mf, dm, quick, (150.0, 0.0, 0.3)))

    def test_a_coast_beyond_its_block_is_refused(self, app, quick):
        dm, mf = app["domain"], app["native"].mfemfields
        with pytest.raises(ValueError, match="edge of its block"):
            self._layout(mf, dm, quick, (450.0, 0.0, 0.3))

    def test_a_map_with_no_sea_is_refused(self, app, quick):
        mf = app["native"].mfemfields
        layout = mf.Layout(
            cell=100.0,
            nx=4,
            ny=4,
            land_rows=[0, 1, 2, 3],
            geometry_order=quick.geometry_order,
        )
        with pytest.raises(ValueError, match="no sea"):
            mf.CoarseMesh(layout)


class TestTheSpace:
    def test_the_axioms_hold(self, bare, rng):
        _, space, prior = bare
        assert testing.check_space(space, rng=rng, measure=prior.measure).worst < 1e-11

    def test_white_noise_is_white(self, bare, rng):
        _, space, _ = bare
        report = testing.check_white_noise(space, rng=rng, samples=2000, rtol=0.2)
        assert report.worst < 0.2

    def test_the_gram_product_and_the_riesz_map_are_inverses(self, bare, rng):
        _, space, _ = bare
        x = space.random(rng=rng)
        back = space.from_load(space.native.load(x))
        values = space.values(x)
        assert np.linalg.norm(space.values(back) - values) < 1e-10 * np.linalg.norm(
            values
        )

    def test_point_evaluation_has_its_adjoint(self, app, bare, rng):
        _, space, prior = bare
        evaluation = app["space"].point_evaluation(
            space, [(130.0, 270.0), (500.0, 40.0)]
        )
        report = testing.check_operator(evaluation, rng=rng, measure=prior.measure)
        assert report.worst < 1e-10

    def test_a_point_on_land_is_refused(self, app, quick):
        dm = app["domain"]
        channel = dm.build(dm.channel_layout(quick), quick, refinements=0)
        space = app["space"].space_of(channel, quick)
        with pytest.raises(ValueError, match="outside the domain"):
            app["space"].point_evaluation(space, [(100.0, 100.0)])

    def test_the_order_must_bound_values_and_admit_the_elements(self, app, bare):
        domain, _, _ = bare
        for order in (1.0, 1.5):
            with pytest.raises(ValueError):
                app["space"].sobolev_space(domain.hierarchy, order=order, length=25.0)

    def test_a_prior_must_be_trace_class(self, app, bare, quick):
        _, space, _ = bare
        with pytest.raises(ValueError, match="trace class"):
            app["priors"].prior_of(space, quick, smoothness=1.2)


class TestTheRationals:
    @pytest.mark.parametrize("beta", [0.125, 0.25, 0.5, 0.75, 0.875])
    @pytest.mark.parametrize("upper", [1e2, 1e4, 1e6])
    def test_the_guards_and_the_error_hold(self, app, beta, upper):
        power = app["rational"].fractional_power(beta, upper, rtol=1e-9)
        rational = power.rational
        assert power.error <= 1e-9
        assert rational.constant >= 0.0
        assert all(w > 0.0 for w in rational.weights)
        assert all(s > 0.0 for s in rational.shifts)
        grid = np.geomspace(1.0, upper, 5001)
        assert np.max(np.abs(rational(grid) * grid**beta - 1.0)) <= 1e-9

    def test_the_reciprocal_is_exact(self, app):
        power = app["rational"].fractional_power(0.25, 1e4)
        reciprocal = power.reciprocal()
        grid = np.geomspace(1.0, 1e4, 5001)
        assert np.max(np.abs(reciprocal(grid) * power.rational(grid) - 1.0)) < 1e-10

    @pytest.mark.parametrize("beta", [0.0, 1.0, -0.5])
    def test_an_exponent_outside_the_unit_interval_is_refused(self, app, beta):
        with pytest.raises(ValueError):
            app["rational"].fractional_power(beta, 100.0)


class TestTheTorus:
    @pytest.mark.parametrize("anisotropic", [False, True])
    def test_the_prior_is_the_exact_measure_on_the_box(self, app, quick, anisotropic):
        """The bare torus at the ladder's coarsest mesh, against the
        library's exact measure on the periodic box: the covariance along
        three rays, within the discretization's error there."""
        dm, ladder = app["domain"], app["ladder"]
        bare = dm.build(
            dm.bare_layout(quick, cells=ladder.BARE_CELLS), quick, refinements=0
        )
        space = app["space"].space_of(bare, quick)
        tensor = ladder.tensor_of(*ladder.ANISOTROPY) if anisotropic else None
        prior = app["priors"].prior_of(space, quick, coast="neumann", tensor=tensor)
        rays, _ = ladder.rays_from(ladder.CENTER)
        evaluation = app["space"].point_evaluation(space, rays)
        column = ladder.covariance_column(prior.measure, evaluation)
        theta = tensor or (quick.length**2, 0.0, quick.length**2)
        exact = ladder.exact_torus(
            bare.lengths, rays, eta=prior.eta, smoothness=quick.smoothness, tensor=theta
        )
        assert np.max(np.abs(column - exact)) / exact[0] < 1e-2


class TestThreads:
    def test_a_covariance_is_the_same_bit_for_bit_on_any_number_of_threads(
        self, app, quick, rng
    ):
        dm = app["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        answers = []
        x = None
        for threads in (1, 4):
            scale = dataclasses.replace(quick, threads=threads)
            space = app["space"].space_of(main, scale)
            prior = app["priors"].prior_of(space, scale, coast="robin")
            if x is None:
                x = space.values(space.random(rng=rng))
            answers.append(space.values(prior.measure.covariance(space.from_values(x))))
        assert np.array_equal(answers[0], answers[1])


class TestTheData:
    def test_the_quadrature_averages_over_the_disc(self, app):
        region = app["data"]._disc("disc", (300.0, 400.0), 40.0)
        center = region.weights @ region.points
        assert np.allclose(center, (300.0, 400.0), rtol=0.0, atol=1e-10)
        # The mean of r^2 over a disc is R^2 / 2; the midpoint rule in r is
        # within a few per cent of it, as it would not be with rings
        # weighted by anything but their areas.
        squared = ((region.points - center) ** 2).sum(axis=1)
        assert region.weights @ squared == pytest.approx(0.5 * 40.0**2, rel=0.02)

    def test_the_instruments_take_any_count(self, app, quick):
        dm, data = app["domain"], app["data"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        space = app["space"].space_of(main, quick)
        for gauges, tracks in ((1, 0), (24, 3)):
            observed = data.observations(
                space,
                data.gauge_points(main, gauges),
                data.track_points(main, tracks, quick.track_spacing),
                quick,
            )
            assert observed.problem.data_space.dim == observed.count
        with pytest.raises(ValueError):
            data.gauge_points(main, 25)


def test_every_field_of_the_scale_is_an_option(app, tmp_path):
    scale = app["scale"]
    arguments = app["common"].parse(
        "",
        quick=scale.QUICK,
        full=scale.FULL,
        argv=[
            "--gauges",
            "8",
            "--evidence-lengths",
            "70",
            "90",
            "--no-lazy",
            "--outdir",
            str(tmp_path),
        ],
    )
    assert arguments.scale == dataclasses.replace(
        scale.FULL, gauges=8, evidence_lengths=(70.0, 90.0), lazy=False
    )
    assert arguments.outdir == tmp_path


# --------------------------------------------------------------------- #
#                  Every part at the quick scale, by script              #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def scale(app, tmp_path_factory):
    """The quick preset, built through the scripts' own command line with
    options given at their preset values."""
    quick = app["scale"].QUICK
    arguments = app["common"].parse(
        "the quick scale",
        quick=quick,
        full=app["scale"].FULL,
        argv=[
            "--quick",
            "--refinements",
            str(quick.refinements),
            "--rank",
            str(quick.rank),
            "--outdir",
            str(tmp_path_factory.mktemp("random_fields_options")),
        ],
    )
    assert arguments.scale == quick
    return arguments.scale


@pytest.fixture(scope="module")
def results(app, scale, tmp_path_factory):
    """Every part at the quick scale, once, each through its own entry point."""
    outdir = tmp_path_factory.mktemp("random_fields")
    parts = {
        "a": "ladder",
        "b": "boundary",
        "c": "anisotropy",
        "d": "posterior",
        "e": "evidence",
    }
    return {
        part: app[name].run(scale, outdir=outdir) for part, name in parts.items()
    }, outdir


def test_a_the_ladder(results):
    part = results[0]["a"]
    assert part["identity"] < 1e-10
    assert all(worst < 1e-10 for worst in part["checks"].values())
    assert part["statistical"]["white_noise"] < 0.2
    assert part["statistical"]["measure"] < 4.0
    assert part["second_route"] < 1e-8
    # The value at a point: bounded in H^s, rising slowly to the plane's
    # value from below, and growing like 1 / h in L^2.
    norms = np.array(part["point_norms"])
    sobolev, lebesgue = norms[:, 1], norms[:, 2]
    rising, growing = sobolev[1:] / sobolev[:-1], lebesgue[1:] / lebesgue[:-1]
    assert np.all(rising > 1.0) and np.all(np.diff(rising) < 0.0)
    assert np.all(sobolev < part["point_limit"])
    assert sobolev[-1] > 0.5 * part["point_limit"]
    assert np.all(growing > 1.9) and np.all(rising < growing - 0.5)
    # The bare torus against the exact measure, falling with refinement.
    for name in ("isotropic", "anisotropic"):
        errors = [error for kind, _, _, error in part["torus"] if kind == name]
        assert errors == sorted(errors, reverse=True)
        assert errors[-1] < 1e-3
    # The shortcut saves solves.
    assert part["costs"][True][0] < 0.6 * part["costs"][False][0]
    assert part["lazy_agreement"] < 1e-11


def test_b_the_boundary(app, results):
    part = results[0]["b"]
    straight = part["straight"]
    assert straight["neumann"][0] == pytest.approx(2.0, abs=1e-3)
    assert straight["dirichlet"][0] == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(straight["extension"], 1.0, atol=1e-3)
    # The Robin condition damps: half the variance at a straight coast.
    assert straight["robin"][0] == pytest.approx(0.5, abs=0.02)
    for coast, (ratio, reference) in part["island"].items():
        assert np.max(np.abs(ratio - reference)) < 1e-3, coast
    low, high = part["extension_variance"]
    assert 0.99 < low <= high < 1.01
    # The extension correlates straight through the headland; Robin goes
    # round it.
    across = part["across_headland"]
    assert across["extension"] > 5.0 * across["robin"] > 0.0


def test_c_the_coast_following_prior(results):
    part = results[0]["c"]
    places = part["places"]
    for name in ("straight coast", "headland"):
        assert places[name]["stretch"] > 1.5, name
        assert places[name]["stretch"] < places[name]["nominal"], name
    assert places["open sea"]["stretch"] == pytest.approx(1.0, abs=0.1)
    assert not math.isfinite(places["island"]["following"][0])
    following = part["offshore_variance"]["coast-following"]
    assert 0.8 < np.median(following) < 1.0
    low, high = part["along_lengths"]
    assert low < 250.0 < high


def test_d_the_posterior(results):
    part = results[0]["d"]
    rms, size = part["mean_error"]
    assert rms < 0.7 * size
    prior_std, posterior_std = part["std"]
    assert np.nanmedian(posterior_std) < 0.8 * np.nanmedian(prior_std)
    assert part["coverage"] > 0.85
    eigenvalues, kept, ratio = part["low_rank"]
    spectrum = part["spectrum"]
    assert np.allclose(eigenvalues, spectrum[: len(eigenvalues)], rtol=1e-2)
    assert 0.0 < kept < 1.0
    assert ratio >= 1.0 - 0.15
    for name, (truth, values) in part["regions"].items():
        prior_sd = values["prior"][1]
        posterior_expectation, posterior_sd = values["posterior"]
        assert posterior_sd < prior_sd, name
        assert values["low rank"][1] >= posterior_sd - 1e-12, name
        assert abs(posterior_expectation - truth) < 4.0 * posterior_sd, name


def test_e_the_evidence(results):
    part = results[0]["e"]
    for total, misfit, volume in list(part["terms"].values()) + list(
        part["compared"].values()
    ):
        assert math.isfinite(total)
        # The total is -(misfit + log det S + n log 2 pi) / 2, n the data.
        n = (-2.0 * total - misfit - volume) / math.log(2.0 * math.pi)
        assert n == pytest.approx(part["count"], rel=1e-9)
    # At the truth's length and smoothness, the truth's own family and the
    # extension, both near stationary at the coast, ahead of the isotropic
    # Robin and Neumann priors, which distort the variance there.
    compared = {name: value[0] for name, value in part["compared"].items()}
    for near in ("coast-following Robin", "extension"):
        for far in ("isotropic Robin", "isotropic Neumann"):
            assert compared[near] > compared[far], (near, far)


def test_the_figures_were_written(results):
    outdir = results[1]
    for name in FIGURES:
        assert (outdir / f"{name}.png").exists(), name


def test_run_all_runs_every_part_in_order(app, scale, monkeypatch, tmp_path):
    """The parts' runs replaced by records of their calls: run_all calls
    each once, in order, with the scale and the directory it was given."""
    calls = []
    for name in ("ladder", "boundary", "anisotropy", "posterior", "evidence"):

        def record(given, /, *, outdir, name=name):
            calls.append((name, given, outdir))
            return name

        monkeypatch.setattr(app[name], "run", record)
    answers = app["run_all"].run_all(scale, outdir=tmp_path)
    assert [call[0] for call in calls] == [
        "ladder",
        "boundary",
        "anisotropy",
        "posterior",
        "evidence",
    ]
    assert all(call[1] is scale and call[2] == tmp_path for call in calls)
    assert answers == {
        "a": "ladder",
        "b": "boundary",
        "c": "anisotropy",
        "d": "posterior",
        "e": "evidence",
    }
