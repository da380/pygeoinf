"""
The mini-apps' shared coastal code keeps working.

``miniapps/sea`` holds what the apps on the coastal sea share: the map and
its mesh, the Sobolev space ``H^{5/4}`` of the sea backed by MFEM through a
nanobind extension, the rational approximations of fractional powers, the
Matérn priors by the SPDE method, and the gauge and track places. The apps
load these modules into their own package, ``src``; here they are loaded
into a package of that name holding nothing else. The pieces are tested on
small meshes: the map and its guards, the space and its white noise, the
rational approximations and their guards, the places, and the threads'
bit-for-bit claim.

The extension needs MFEM, which ``miniapps/install_mfem.py`` builds, and
``miniapps/sea/build.py`` builds the extension; without both the tests skip
and say so. Everything here is slow.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.machinery
import pathlib
import sys
import types

import numpy as np
import pytest

from pygeoinf import testing

pytestmark = pytest.mark.slow

SEA = pathlib.Path(__file__).resolve().parents[1] / "miniapps" / "sea"

# The shared modules, loaded as the apps load them, into a package ``src``.
MODULES = (
    "native",
    "domain",
    "rational",
    "space",
    "priors",
    "coast",
    "places",
    "water",
)


@dataclasses.dataclass(frozen=True)
class Scale:
    """The fields the shared modules read from an app's scale, at the
    random-fields app's quick values."""

    refinements: int = 1
    order: int = 2
    geometry_order: int = 3
    threads: int = 4
    lazy: bool = True
    space_order: float = 1.25
    space_length: float = 25.0
    rational_rtol: float = 1e-9
    solver_rtol: float = 1e-12
    length: float = 100.0
    smoothness: float = 2.5
    std: float = 0.1
    robin_constant: float = 0.7


def _forget() -> None:
    """Drop the package ``src`` and its modules, which other apps' tests use
    under the same names. The extension, a top-level module, stays."""
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


@pytest.fixture(scope="module")
def sea():
    """The shared modules, keyed by their names."""
    if not (SEA / "cpp" / "bindings.cpp").exists():
        pytest.skip(f"The shared code is not at {SEA}.")
    if importlib.machinery.PathFinder.find_spec("mfemfields", [str(SEA)]) is None:
        pytest.skip(
            "The MFEM extension is not built: run python miniapps/install_mfem.py, "
            "then python miniapps/sea/build.py."
        )
    _forget()
    package = types.ModuleType("src")
    package.__path__ = [str(SEA)]
    sys.modules["src"] = package
    try:
        modules = {name: importlib.import_module(f"src.{name}") for name in MODULES}
    except ImportError as error:
        _forget()
        pytest.skip(f"The MFEM extension is built but does not import: {error}")
    yield modules
    _forget()


@pytest.fixture(scope="module")
def quick():
    """The settings the shared modules read."""
    return Scale()


@pytest.fixture(scope="module")
def bare(sea, quick):
    """A small bare torus at no refinement, its space and its isotropic
    Neumann prior."""
    dm = sea["domain"]
    domain = dm.build(dm.bare_layout(quick, cells=8), quick, refinements=0)
    space = sea["space"].space_of(domain, quick)
    prior = sea["priors"].prior_of(space, quick, coast="neumann")
    return domain, space, prior


class TestTheMap:
    def test_the_main_map_passes_its_guards(self, sea, quick):
        dm = sea["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        ratio, _, _, _, coast_error, _ = main.coarse.quality()
        # Well clear of the guards, which refuse below 0.05 and above 1 km.
        assert ratio > 0.3
        assert coast_error < 0.05
        mf = sea["native"].mfemfields
        sea_size = main.hierarchy.size(main.hierarchy.levels - 1, mf.Domain.SEA)
        torus = main.hierarchy.size(main.hierarchy.levels - 1, mf.Domain.TORUS)
        assert 0 < sea_size < torus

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

    def test_a_bump_too_narrow_for_the_cells_is_refused(self, sea, quick):
        dm, mf = sea["domain"], sea["native"].mfemfields
        # A headland far narrower than a cell: the cubic coast misses it.
        layout = self._layout(mf, dm, quick, (150.0, 0.0, 0.05))
        with pytest.raises(ValueError, match="too narrow"):
            mf.CoarseMesh(layout)
        # Wider, the same headland is accepted.
        mf.CoarseMesh(self._layout(mf, dm, quick, (150.0, 0.0, 0.3)))

    def test_a_coast_beyond_its_block_is_refused(self, sea, quick):
        dm, mf = sea["domain"], sea["native"].mfemfields
        with pytest.raises(ValueError, match="edge of its block"):
            self._layout(mf, dm, quick, (450.0, 0.0, 0.3))

    def test_a_map_with_no_sea_is_refused(self, sea, quick):
        mf = sea["native"].mfemfields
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

    def test_point_evaluation_has_its_adjoint(self, sea, bare, rng):
        _, space, prior = bare
        evaluation = sea["space"].point_evaluation(
            space, [(130.0, 270.0), (500.0, 40.0)]
        )
        report = testing.check_operator(evaluation, rng=rng, measure=prior.measure)
        assert report.worst < 1e-10

    def test_a_point_on_land_is_refused(self, sea, quick):
        dm = sea["domain"]
        channel = dm.build(dm.channel_layout(quick), quick, refinements=0)
        space = sea["space"].space_of(channel, quick)
        with pytest.raises(ValueError, match="outside the domain"):
            sea["space"].point_evaluation(space, [(100.0, 100.0)])

    def test_the_order_must_bound_values_and_admit_the_elements(self, sea, bare):
        domain, _, _ = bare
        for order in (1.0, 1.5):
            with pytest.raises(ValueError):
                sea["space"].sobolev_space(domain.hierarchy, order=order, length=25.0)

    def test_a_prior_must_be_trace_class(self, sea, bare, quick):
        _, space, _ = bare
        with pytest.raises(ValueError, match="trace class"):
            sea["priors"].prior_of(space, quick, smoothness=1.2)


class TestTheRationals:
    @pytest.mark.parametrize("beta", [0.125, 0.25, 0.5, 0.75, 0.875])
    @pytest.mark.parametrize("upper", [1e2, 1e4, 1e6])
    def test_the_guards_and_the_error_hold(self, sea, beta, upper):
        power = sea["rational"].fractional_power(beta, upper, rtol=1e-9)
        rational = power.rational
        assert power.error <= 1e-9
        assert rational.constant >= 0.0
        assert all(w > 0.0 for w in rational.weights)
        assert all(s > 0.0 for s in rational.shifts)
        grid = np.geomspace(1.0, upper, 5001)
        assert np.max(np.abs(rational(grid) * grid**beta - 1.0)) <= 1e-9

    def test_the_reciprocal_is_exact(self, sea):
        power = sea["rational"].fractional_power(0.25, 1e4)
        reciprocal = power.reciprocal()
        grid = np.geomspace(1.0, 1e4, 5001)
        assert np.max(np.abs(reciprocal(grid) * power.rational(grid) - 1.0)) < 1e-10

    @pytest.mark.parametrize("beta", [0.0, 1.0, -0.5])
    def test_an_exponent_outside_the_unit_interval_is_refused(self, sea, beta):
        with pytest.raises(ValueError):
            sea["rational"].fractional_power(beta, 100.0)


class TestThePlaces:
    def test_any_count_of_gauges_up_to_the_places_there_are(self, sea, quick):
        dm, places = sea["domain"], sea["places"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        assert places.gauge_points(main, 24).shape == (24, 2)
        with pytest.raises(ValueError):
            places.gauge_points(main, 25)
        with pytest.raises(ValueError):
            places.gauge_points(main, 0)

    def test_the_tracks_lie_in_the_sea(self, sea, quick):
        dm, places = sea["domain"], sea["places"]
        mf = sea["native"].mfemfields
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        tracks = places.track_points(main, 3, 140.0)
        assert len(tracks) == 3
        for track in tracks:
            located = mf.PointSet(
                main.hierarchy, mf.Domain.SEA, np.ascontiguousarray(track)
            )
            assert len(track) > 0
            assert np.all(located.found() > 0)
        assert places.track_points(main, 0, 140.0) == []
        with pytest.raises(ValueError):
            places.track_points(main, 2, 0.0)


class TestThreads:
    def test_a_covariance_is_the_same_bit_for_bit_on_any_number_of_threads(
        self, sea, quick, rng
    ):
        dm = sea["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        answers = []
        x = None
        for threads in (1, 4):
            scale = dataclasses.replace(quick, threads=threads)
            space = sea["space"].space_of(main, scale)
            prior = sea["priors"].prior_of(space, scale, coast="robin")
            if x is None:
                x = space.values(space.random(rng=rng))
            answers.append(space.values(prior.measure.covariance(space.from_values(x))))
        assert np.array_equal(answers[0], answers[1])

    def test_calls_on_threads_at_once_are_the_calls_one_at_a_time(
        self, sea, quick, rng
    ):
        """The space's Gram products and Riesz maps and a prior's covariance,
        factor and factor's adjoint, called from eight threads at once, give
        what they give one call at a time, bit for bit: each solve leases its
        own work vectors, and a field is changed only with the GIL held."""
        from concurrent.futures import ThreadPoolExecutor

        dm = sea["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        space = sea["space"].space_of(main, quick)
        prior = sea["priors"].prior_of(space, quick, coast="robin")
        native, covariance = space.native, prior.measure.covariance
        factor = prior.measure.covariance_factor
        values = [space.values(space.random(rng=rng)) for _ in range(16)]

        def calls(x):
            field = space.from_values(x)
            load = native.load(space.from_values(x))
            back = native.values(space.from_load(load))
            noise = factor.adjoint(field)
            return (
                load,
                back,
                space.values(covariance(field)),
                space.values(factor(noise)),
                np.asarray(native.inner(field, field)),
            )

        serial = [calls(x) for x in values]
        with ThreadPoolExecutor(max_workers=8) as pool:
            threaded = list(pool.map(calls, values))
        for one, other in zip(serial, threaded, strict=True):
            for a, b in zip(one, other, strict=True):
                assert np.array_equal(a, b)

    def test_one_field_read_from_threads_at_once_is_computed_alike(
        self, sea, quick, rng
    ):
        """A field held as its load alone, its values asked for from eight
        threads at once: every thread gets the values one call would."""
        from concurrent.futures import ThreadPoolExecutor

        dm = sea["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        space = sea["space"].space_of(main, quick)
        native = space.native
        load = native.load(space.random(rng=rng))
        expected = native.values(space.from_load(load))
        shared = space.from_load(load)
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = list(pool.map(lambda _: native.values(shared), range(8)))
        for answer in answers:
            assert np.array_equal(answer, expected)

    def test_a_write_during_another_threads_solve_is_not_lost(self, sea, quick, rng):
        """One thread solves for a field's values, the GIL released, while
        another scales the field or adds into it: the field ends as the
        writes made it, its values and its load still one vector, and two
        sums into one field both land."""
        import threading
        import time

        dm = sea["domain"]
        main = dm.build(dm.main_layout(quick), quick, refinements=0)
        space = sea["space"].space_of(main, quick)
        native = space.native
        load = native.load(space.random(rng=rng))
        other = space.values(space.random(rng=rng))

        def overlapping(first, second):
            started = threading.Event()

            def run():
                started.set()
                first()

            worker = threading.Thread(target=run)
            worker.start()
            started.wait()
            time.sleep(0.002)
            second()
            worker.join()

        for _ in range(5):
            x, z = space.from_load(load), space.from_load(load)
            overlapping(lambda: native.values(x), lambda: native.scale(2.0, x))
            held = native.values(x)
            assert np.allclose(held, native.values(space.from_load(native.load(x))))
            assert np.allclose(held, 2.0 * native.values(z), rtol=1e-12, atol=0.0)

            y, z = space.from_load(load), space.from_load(load)
            u = space.from_values(other)
            overlapping(lambda: native.axpy(1.0, u, y), lambda: native.axpy(1.0, z, y))
            expected = space.from_load(load)
            native.axpy(1.0, u, expected)
            native.axpy(1.0, z, expected)
            assert np.allclose(
                native.values(y), native.values(expected), rtol=1e-10, atol=0.0
            )


def _sparse(arrays, n):
    import scipy.sparse as sparse

    indptr, indices, data = arrays
    return sparse.csr_matrix(
        (data, indices.astype(int), indptr.astype(int)), shape=(n, n)
    )


def _taylor(f, jacobian, u, v):
    """The remainders of f's first-order expansion at u along v, relative to
    f(u), for steps falling by tens."""
    base = f(u)
    return [
        np.linalg.norm(f(u + eps * v) - base - eps * (jacobian @ v))
        / np.linalg.norm(base)
        for eps in (1e-2, 1e-3, 1e-4)
    ]


@pytest.fixture(scope="module")
def bare_water(sea, quick):
    """Shallow water on a small bare torus, the depth at rest varying with a
    made-up coast potential, and a smooth state on it."""
    dm, mf = sea["domain"], sea["native"].mfemfields
    domain = dm.build(dm.bare_layout(quick, cells=8), quick, refinements=0)
    top = domain.hierarchy.levels - 1
    xy = np.asarray(domain.hierarchy.dof_positions(top, mf.Domain.SEA))
    x, y = (xy / np.asarray(domain.lengths)).T
    psi = 0.5 + 0.4 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
    water = mf.ShallowWater(domain.hierarchy, np.ascontiguousarray(psi))
    u = water.copy_in(
        0.5 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
        30.0 * np.cos(2 * np.pi * y + 0.3),
        20.0 * np.sin(2 * np.pi * x - 0.7),
    )
    return water, u


@pytest.fixture(scope="module")
def main_water(sea, quick):
    """Shallow water on the main map at no refinement, its depth at rest from
    the coast potential, and a bump of water off the south coast."""
    dm, mf = sea["domain"], sea["native"].mfemfields
    main = dm.build(dm.main_layout(quick), quick, refinements=0)
    coast = sea["coast"].coast_field(
        main.hierarchy, length=100.0, along=250.0, band=150.0
    )
    water = mf.ShallowWater(main.hierarchy, np.ascontiguousarray(coast.values))
    top = main.hierarchy.levels - 1
    xy = np.asarray(main.hierarchy.dof_positions(top, mf.Domain.SEA))
    bump = np.exp(-(((xy[:, 0] - 800.0) ** 2 + (xy[:, 1] - 400.0) ** 2) / 12800.0))
    return water, xy, water.copy_in(0.4 * bump, 3.0 * bump, -2.0 * bump)


class TestTheShallowWater:
    @pytest.mark.parametrize("sources", [False, True])
    def test_the_tabulated_residual_is_mfems_integrator(
        self, bare_water, main_water, rng, sources
    ):
        """The residual from the geometry tabulated once is the residual by
        MFEM's integrator, transformations recomputed at every point, on a
        bare torus and on the main map with its coasts, at a smooth state and
        at a rough one: the same arithmetic in the same order, equal bit for
        bit where the compiler contracts neither into fused multiply-adds,
        and to rounding wherever it does."""
        for water, u in (
            (bare_water[0], bare_water[1]),
            (main_water[0], main_water[2]),
        ):
            rough = u + 0.05 * np.abs(u).max() * rng.standard_normal(water.size)
            for state in (u, rough):
                ours = water.residual(state, sources=sources)
                theirs = water.residual(state, sources=sources, by_mfem=True)
                assert np.max(np.abs(ours - theirs)) <= 1e-14 * np.max(np.abs(theirs))

    def test_the_loop_is_mfems_nonlinear_form_on_a_sea_alone(self, bare_water):
        water, u = bare_water
        theirs = water.reference_residual(u)
        assert np.linalg.norm(water.residual(u, sources=False) - theirs) <= (
            1e-13 * np.linalg.norm(theirs)
        )

    def test_the_derivative_is_exact(self, bare_water, rng):
        water, u = bare_water
        v = 0.01 * np.abs(u).max() * rng.standard_normal(water.size)
        jacobian = _sparse(water.gradient(u, sources=True), water.size)
        remainders = _taylor(lambda w: water.residual(w), jacobian, u, v)
        # Second order: a hundredfold fall for each tenfold step.
        assert all(b < 0.02 * a for a, b in zip(remainders, remainders[1:]))

    def test_the_derivative_is_exact_at_the_coasts(self, main_water, rng):
        """The walls' derivative too, through the mirror state."""
        water, _, u = main_water
        v = 0.01 * np.abs(u).max() * rng.standard_normal(water.size)
        jacobian = _sparse(water.gradient(u, sources=True), water.size)
        remainders = _taylor(lambda w: water.residual(w), jacobian, u, v)
        assert all(b < 0.02 * a for a, b in zip(remainders, remainders[1:]))

    def test_a_state_of_the_wrong_size_is_refused(self, main_water):
        water, _, _ = main_water
        for method in (water.mass, water.energy, water.rate):
            with pytest.raises(ValueError):
                method(np.ones(water.size // 2))

    def test_mfems_own_rusanov_derivative_is_first_order(self, bare_water, rng):
        """MFEM's RusanovFlux::Grad, assembled by its HyperbolicFormIntegrator,
        is not the derivative of the residual: the remainder falls only in
        proportion to the step. The day it does, this app's flux may be
        dropped for MFEM's."""
        water, u = bare_water
        v = 0.01 * np.abs(u).max() * rng.standard_normal(water.size)
        theirs = _sparse(water.reference_gradient(u, mfem_rusanov=True), water.size)
        remainders = _taylor(lambda w: water.residual(w, sources=False), theirs, u, v)
        assert all(b > 0.05 * a for a, b in zip(remainders, remainders[1:]))

    def test_a_lake_at_rest_stays_at_rest(self, main_water):
        water, xy, _ = main_water
        n = len(xy)
        assert np.all(water.rate(np.zeros(water.size)) == 0.0)
        level = water.copy_in(np.full(n, 0.3), np.zeros(n), np.zeros(n))
        assert np.abs(water.rate(level)).max() < 1e-12

    def test_the_coasts_keep_the_mass_and_lose_energy(self, main_water):
        water, xy, u = main_water
        mass, energy = water.mass(u), water.energy(u)
        after = water.run(u, 30, 60.0)
        assert abs(water.mass(after) - mass) < 1e-13 * abs(mass)
        assert water.energy(after) < energy

    def test_copying_in_and_projecting_back_returns_a_field(self, main_water):
        water, xy, _ = main_water
        eta = np.exp(-(((xy[:, 0] - 900.0) ** 2 + (xy[:, 1] - 700.0) ** 2) / 16200.0))
        back = water.project(water.copy_in(eta, 2.0 * eta, -eta))
        for field, expected in zip(back, (eta, 2.0 * eta, -eta)):
            assert np.abs(field - expected).max() < 1e-12

    def test_a_run_leaves_its_input_alone(self, main_water):
        water, _, u = main_water
        before = u.copy()
        water.run(u, 3, 60.0)
        assert np.array_equal(u, before)

    def test_runs_on_threads_are_the_serial_runs_bit_for_bit(self, main_water):
        import threading

        water, xy, u = main_water
        wind = np.concatenate(
            [0.2 * np.cos(xy[:, 1] / 300.0), 0.1 * np.sin(xy[:, 0] / 400.0)]
        )
        starts = [u * (1.0 + 0.1 * k) for k in range(4)]
        serial = [water.run(s, 10, 60.0, wind) for s in starts]
        threaded = [None] * len(starts)

        def work(k):
            threaded[k] = water.run(starts[k], 10, 60.0, wind)

        threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert all(np.array_equal(a, b) for a, b in zip(serial, threaded))


def _close(first, second):
    """The difference of two numbers relative to the larger."""
    return abs(first - second) / max(abs(first), abs(second))


@pytest.fixture(scope="module")
def runs(main_water):
    """A state, a wind and directions for both, smooth, on the main map."""
    water, xy, u = main_water
    n = water.sea_size

    def bump(cx, cy, r):
        return np.exp(-(((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2) / (2 * r**2)))

    tau = np.concatenate([0.3 * bump(1200, 900, 400), -0.2 * bump(1500, 1000, 500)])
    du = water.copy_in(0.1 * bump(1000, 600, 80), 3 * bump(1100, 700, 90), np.zeros(n))
    dtau = np.concatenate([0.05 * bump(1400, 800, 300), 0.04 * bump(1300, 900, 300)])
    return water, u, tau, du, dtau


class TestTheRuns:
    """The runs and their transposes, over seven steps: not a whole number
    of the adjoint's checkpoint spacing."""

    STEPS, DT = 7, 60.0

    def test_copying_in_projecting_and_the_balance_have_their_transposes(
        self, runs, rng
    ):
        water, _, _, du, _ = runs
        n = water.sea_size
        fields = [rng.standard_normal(n) for _ in range(3)]
        left = water.copy_in(*fields) @ du
        assert (
            _close(
                left, sum(f @ g for f, g in zip(fields, water.copy_in_transpose(du)))
            )
            < 1e-13
        )
        projected = water.project(du)
        assert (
            _close(
                sum(p @ f for p, f in zip(projected, fields)),
                du @ water.project_transpose(*fields),
            )
            < 1e-12
        )
        qx, qy = water.balance(fields[0])
        back = water.balance_transpose(fields[1], fields[2])
        assert _close(qx @ fields[1] + qy @ fields[2], fields[0] @ back) < 1e-12

    def test_the_linear_run_has_its_transpose(self, runs, rng):
        water, _, _, du, dtau = runs
        end = water.linear_run(du, self.STEPS, self.DT, dtau)
        v = rng.standard_normal(water.size) * (np.abs(du) > 0)
        back, taubar = water.linear_run_transpose(v, self.STEPS, self.DT)
        assert _close(end @ v, du @ back + dtau @ taubar) < 1e-12

    def test_the_linear_option_is_the_tangent_at_rest(self, runs):
        water, _, _, du, dtau = runs
        rest = np.zeros(water.size)
        _, tangent = water.tangent_run(
            rest, du, self.STEPS, self.DT, np.zeros_like(dtau), dtau
        )
        linear = water.linear_run(du, self.STEPS, self.DT, dtau)
        assert np.abs(tangent - linear).max() < 1e-12 * np.abs(linear).max()

    def test_the_tangent_is_the_runs_derivative(self, runs):
        water, u, tau, du, dtau = runs
        base = water.run(u, self.STEPS, self.DT, tau)
        _, tangent = water.tangent_run(u, du, self.STEPS, self.DT, tau, dtau)
        remainders = [
            np.linalg.norm(
                water.run(u + eps * du, self.STEPS, self.DT, tau + eps * dtau)
                - base
                - eps * tangent
            )
            for eps in (1e-1, 1e-2, 1e-3)
        ]
        assert all(b < 0.02 * a for a, b in zip(remainders, remainders[1:]))

    def test_the_adjoint_run_is_the_tangent_transposed(self, runs, rng):
        water, u, tau, du, dtau = runs
        v = rng.standard_normal(water.size) * (np.abs(u) > 0)
        for steps in (1, self.STEPS):
            _, tangent = water.tangent_run(u, du, steps, self.DT, tau, dtau)
            back, taubar = water.adjoint_run(u, v, steps, self.DT, tau)
            assert _close(tangent @ v, du @ back + dtau @ taubar) < 1e-12

    def test_two_runs_are_one_run(self, runs):
        """The wind decays through a run from its value at the start."""
        water, u, tau, _, _ = runs
        whole = water.run(u, self.STEPS, self.DT, tau)
        decay = np.exp(-3 * self.DT / 86400.0)
        half = water.run(water.run(u, 3, self.DT, tau), 4, self.DT, decay * tau)
        assert np.abs(whole - half).max() < 1e-12 * np.abs(whole).max()

    def test_tangents_and_adjoints_on_threads_are_the_serial_ones(self, runs):
        import threading

        water, u, tau, du, dtau = runs
        work = [
            lambda: water.tangent_run(u, du, 3, self.DT, tau, dtau),
            lambda: water.adjoint_run(u, du, 3, self.DT, tau),
            lambda: water.linear_run(du, 3, self.DT, dtau),
            lambda: water.linear_run_transpose(du, 3, self.DT),
        ]
        serial = [job() for job in work]
        threaded = [None] * len(work)

        def run(k):
            threaded[k] = work[k]()

        threads = [threading.Thread(target=run, args=(k,)) for k in range(len(work))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for one, other in zip(serial, threaded):
            one = one if isinstance(one, tuple) else (one,)
            other = other if isinstance(other, tuple) else (other,)
            assert all(np.array_equal(a, b) for a, b in zip(one, other))


@pytest.fixture(scope="module")
def state_model(sea, quick, main_water):
    """The library's state space and propagators on the main map at no
    refinement, with an isotropic height prior and the wind's."""
    dm = sea["domain"]
    main = dm.build(dm.main_layout(quick), quick, refinements=0)
    space = sea["space"].space_of(main, quick)
    coast = sea["coast"].coast_field(
        main.hierarchy, length=100.0, along=250.0, band=150.0
    )
    water = sea["water"].Water(
        main.hierarchy, space, coast.values, sea["water"].Physics()
    )
    priors = sea["priors"]
    height = priors.matern(space, length=100.0, smoothness=2.5, std=0.3)
    wind = priors.matern(
        space, length=300.0, smoothness=2.5, std=0.3, coast="extension"
    )
    return water, water.initial_measure(height.measure, wind.measure)


class TestTheStateSpace:
    def test_the_linear_propagators_adjoint_is_in_the_states_metric(
        self, state_model, rng
    ):
        water, initial = state_model
        report = testing.check_operator(
            water.linear_propagator(3600.0), rng=rng, measure=initial, trials=2
        )
        assert report.worst < 1e-9

    def test_the_derivatives_adjoint_is_too(self, state_model, rng):
        water, initial = state_model
        x = initial.sample(rng=rng)
        derivative = water.propagator(3600.0).derivative(x)
        report = testing.check_operator(derivative, rng=rng, measure=initial, trials=2)
        assert report.worst < 1e-9

    def test_the_balance_has_its_adjoint(self, sea, state_model, rng):
        water, _ = state_model
        height = sea["priors"].matern(
            water.space, length=100.0, smoothness=2.5, std=0.3
        )
        report = testing.check_operator(
            water.balance(), rng=rng, measure=height.measure, trials=2
        )
        assert report.worst < 1e-9

    def test_the_multiplication_has_its_adjoint(self, state_model, rng):
        water, initial = state_model
        multiplication = water.multiplication(initial.sample(rng=rng))
        report = testing.check_operator(
            multiplication, rng=rng, measure=initial, trials=2
        )
        assert report.worst < 1e-9

    def test_the_copied_correlation_is_self_adjoint(self, sea, state_model, rng):
        water, initial = state_model
        correlation = sea["priors"].matern(
            water.space, length=300.0, smoothness=2.5, std=1.0, coast="extension"
        )
        copied = water.copies(correlation.measure.covariance)
        report = testing.check_operator(copied, rng=rng, measure=initial, trials=2)
        assert report.worst < 1e-9
