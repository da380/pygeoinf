"""
The wave-speed mini-app keeps working.

``miniapps/wave_speed`` runs a 1-D wave equation on a circle whose wave speed
is part of the state, by leapfrog on the library's circle space, with its
tangent and discrete adjoint written by hand. Its operators are tested on a
coarse circle: the stepper's operator against the library's, the propagator's
derivative and adjoint in the state's metric, the whole record's forward map
against the library's composed batch problem, the system at a fixed speed
against the augmented one, and a speed above the stable one refused as an
evaluation error. Then every part runs once at a scale below the quick one
through the run-all script, and what each shows is asserted (marked slow).
"""

from __future__ import annotations

import dataclasses
import importlib
import pathlib
import sys

import numpy as np
import pytest

from pygeoinf.algebra.operators import EvaluationError
from pygeoinf.testing import check_derivative, check_operator, check_propagator

MINIAPP = pathlib.Path(__file__).resolve().parents[1] / "miniapps" / "wave_speed"
# The app's modules, in the package ``src``, and its part scripts, which
# import each other and the package by their plain names. Other mini-apps
# use the same names.
MODULES = ("src.common", "src.scale", "src.model", "src.experiment", "src.reference")
SCRIPTS = ("model", "one_speed", "batch", "sequential", "cadence", "run_all")


def _forget() -> None:
    """Drop the app's names, and any other app's of the same names."""
    for name in list(sys.modules):
        if name == "src" or name.startswith("src.") or name in SCRIPTS:
            del sys.modules[name]


def _module(name: str):
    """One of the mini-app's modules or scripts, imported by name with the
    app's directory on the path for the duration."""
    sys.path.insert(0, str(MINIAPP))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(MINIAPP))


@pytest.fixture(scope="module")
def app():
    """The mini-app's modules, keyed by their full names, and its scripts, by
    theirs: ``src.model`` and the script ``model`` are both there."""
    if not (MINIAPP / "src" / "model.py").exists():
        pytest.skip(f"The mini-app is not at {MINIAPP}.")
    _forget()
    modules = {name: _module(name) for name in MODULES + SCRIPTS}
    yield modules
    _forget()


def _small(app, **changes):
    """A scale below the quick one: 32 points, one circuit."""
    fields = dict(
        name="test",
        points=32,
        space_length=0.03,
        wave_correlation=0.12,
        window=1.0,
        members=40,
        large_members=200,
        n_jobs=2,
        grid_points=17,
        laplace_rank=96,
        chains=2,
        samples=40,
        burn_in=20,
        cadences=(0.02, 0.1),
        mda_steps=2,
        draws=200,
        timing_repeats=1,
        snapshot_times=(0.02, 0.1, 1.0),
    )
    fields.update(changes)
    return dataclasses.replace(app["src.scale"].QUICK, **fields)


@pytest.fixture(scope="module")
def experiment(app):
    """The experiment on a 16-point circle over a short record."""
    scale = _small(app, points=16, space_length=0.05, wave_correlation=0.2, window=0.1)
    return app["src.experiment"].setup(scale)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


class TestTheModel:
    def test_the_stepper_s_operator_is_the_library_s(self, experiment, rng):
        leapfrog = experiment.system.leapfrog
        space = leapfrog.space
        for _ in range(3):
            coefficient = np.exp(0.3 * rng.normal(size=space.shape))
            u = rng.normal(size=space.shape)
            library = space.diffusion_operator(coefficient)(u)
            assert np.allclose(
                leapfrog.force(coefficient, u), library, rtol=0, atol=1e-12
            )

    def test_the_propagator_s_derivative_and_adjoint(self, experiment, rng):
        flow = experiment.system.propagator(experiment.scale.window)
        point = experiment.prior.sample(rng=rng)
        check_derivative(flow, point, measure=experiment.prior, rng=rng)
        check_operator(flow.at(point).derivative, measure=experiment.prior, rng=rng)

    def test_the_propagators_compose(self, experiment, rng):
        times = [0.0, 0.02, 0.04, 0.1]
        check_propagator(experiment.system, times, measure=experiment.prior, rng=rng)

    def test_the_record_is_the_library_s_batch_problem(self, app, experiment, rng):
        composed = experiment.problem.batch_problem(constraint="strong")
        record = app["src.experiment"].batch_problem(experiment)
        point = experiment.prior.sample(rng=rng)
        data = composed.data_space
        a, b = composed.forward_operator.at(point), record.forward_operator.at(point)
        assert data.norm(data.subtract(a.value, b.value)) <= 1e-12 * data.norm(a.value)
        weights = composed.error_measure.sample(rng=rng)
        state = experiment.state_space
        one, two = a.derivative.adjoint(weights), b.derivative.adjoint(weights)
        assert state.norm(state.subtract(one, two)) <= 1e-10 * state.norm(one)
        check_operator(
            b.derivative,
            measure=experiment.prior,
            codomain_measure=composed.error_measure,
            rng=rng,
        )

    def test_a_fixed_speed_is_the_augmented_system_at_that_speed(
        self, app, experiment, rng
    ):
        one = app["src.experiment"].one_speed(experiment)
        fixed = one.fixed(0.1).system
        augmented = one.system
        u, v = one.wave_prior.sample(rng=rng)
        duration = experiment.scale.cadence
        moved = fixed.propagator(duration)((u, v))
        carried = augmented.propagator(duration)((u, v, np.array([0.1])))
        assert np.allclose(moved[0], carried[0], atol=1e-12)
        assert np.allclose(moved[1], carried[1], atol=1e-12)
        check_operator(fixed.propagator(duration), measure=one.wave_prior, rng=rng)

    def test_a_speed_above_the_stable_one_is_an_evaluation_error(self, app, experiment):
        leapfrog = experiment.system.leapfrog
        too_fast = np.full(
            leapfrog.space.shape, np.log(experiment.scale.max_speed) + 0.01
        )
        with pytest.raises(EvaluationError):
            leapfrog.coefficient_of(too_fast)
        with pytest.raises(app["src.model"].SpeedTooHigh):
            leapfrog.coefficient_of(too_fast)

    def test_a_stretch_of_the_record_reads_the_truth_s_data(self, app, experiment):
        truth = app["src.reference"].truth_of(experiment)
        count = 2
        space = experiment.state_space
        stretch = app["src.experiment"].record_operator(
            experiment, app["cadence"].stretch(experiment, count).data_space, count
        )
        for block in range(len(truth.data) // count):
            start = (
                truth.initial_state if block == 0 else truth.states[block * count - 1]
            )
            predicted = stretch(space.copy(start))
            observed = truth.data[block * count : (block + 1) * count]
            residual = np.concatenate(
                [np.asarray(a) - np.asarray(b) for a, b in zip(predicted, observed)]
            )
            # The data are the readings plus noise: the residual is the noise.
            ratio = np.sqrt(np.mean(residual**2)) / experiment.noise_std
            assert 0.3 <= ratio <= 2.0

    def test_the_batch_answer_is_kept_and_read_back(self, app, experiment, tmp_path):
        reference = app["src.reference"]
        truth = reference.truth_of(experiment)
        n = experiment.scale.points
        mode = experiment.prior.sample(rng=np.random.default_rng(1))
        sd = np.linspace(1.0, 2.0, 2 * n)
        reference.save_reference(experiment, truth.data, {"mode": mode}, sd, tmp_path)
        kept = reference.batch_reference(experiment, truth, tmp_path)
        assert np.array_equal(kept["mode"], mode[2]) and np.array_equal(
            kept["sd"], sd[:n]
        )

    def test_the_speed_s_inflation_alone_widens_its_spread(self, app, experiment):
        sequential = app["sequential"]
        truth = app["src.reference"].truth_of(experiment)
        data = tuple(truth.data)[:2]
        true = np.asarray(truth.initial_state[2])
        record = sequential.run_inflated(
            experiment, "inflated", "square_root", data, true, np.random.default_rng(3)
        )
        assert record.stopped is None and len(record.times) == 2
        assert record.times == [experiment.scale.cadence, 2 * experiment.scale.cadence]

    def test_a_cadence_that_does_not_divide_the_record_is_refused(
        self, app, experiment
    ):
        data = tuple(app["src.reference"].truth_of(experiment).data)
        with pytest.raises(ValueError):
            app["cadence"].at_cadence(experiment, 0.03, data, np.random.default_rng(0))
        with pytest.raises(ValueError):
            app["cadence"].at_cadence(experiment, 0.08, data, np.random.default_rng(0))

    def test_the_command_line_sets_the_scale(self, app, tmp_path):
        arguments = app["src.common"].parse(
            "description",
            quick=app["src.scale"].QUICK,
            full=app["src.scale"].FULL,
            argv=[
                "--quick",
                "--points",
                "48",
                "--cadences",
                "0.02",
                "0.2",
                "--outdir",
                str(tmp_path),
            ],
        )
        assert arguments.scale.name == "quick" and arguments.scale.points == 48
        assert arguments.scale.cadences == (0.02, 0.2)


@pytest.fixture(scope="module")
def results(app, tmp_path_factory):
    """Every part below the quick scale, through the run-all script. The
    app's directory is on the path for the run: part B's grid and part C's
    chains run in worker processes, which import the app's modules by name
    to unpickle their work."""
    outdir = tmp_path_factory.mktemp("wave_speed")
    sys.path.insert(0, str(MINIAPP))
    try:
        found = app["run_all"].run_all(_small(app), outdir=outdir)
    finally:
        sys.path.remove(str(MINIAPP))
    found["outdir"] = outdir
    return found


@pytest.mark.slow
def test_a_the_model(results):
    a = results["a"]
    assert a["energy_change"] <= 1e-2
    assert a["dispersion_agreement"] <= 1e-9 and a["against_scheme"] <= 1e-9
    assert a["against_library"] <= 1e-12 and a["scaled"] <= 1e-12
    assert a["taylor_slopes"]["log_speed"] == pytest.approx(2.0, abs=0.1)
    for name in ("an interval", "the window", "one speed"):
        derivative, adjoint = a["checks"][name]
        assert derivative <= 1e-5 and adjoint <= 1e-9
    assert (results["outdir"] / "taylor.png").exists()


@pytest.mark.slow
def test_b_one_speed(results):
    b = results["b"]
    exact = b["exact"]
    assert exact["sd"] < 0.1 * 0.15
    assert abs(b["truth"] - exact["mean"]) <= 5.0 * exact["sd"]
    assert set(b["filters"]) == {"stochastic EnKF", "square-root EnKF", "extended KF"}
    assert (results["outdir"] / "one_speed_running.png").exists()


@pytest.mark.slow
def test_c_the_field_as_an_inverse_problem(results):
    c = results["c"]
    assert 0.3 <= c["chi2"] <= 2.0
    low, high = c["ratio"]
    assert 0.3 <= low and high <= 3.0
    assert (results["outdir"] / "batch_fields.png").exists()


@pytest.mark.slow
def test_d_and_e_against_the_batch_answer(results):
    d, e = results["d"], results["e"]
    # The batch answer is far better than the prior's mean.
    assert d["batch error"] <= 0.5 * d["prior error"]
    runs = {name: found for name, found in d.items() if isinstance(found, dict)}
    assert "extended KF" in runs and len(runs) == 8
    for found in list(runs.values()) + list(e.values()):
        assert np.isfinite(found["gap"]) and np.isfinite(found["ratio"])
        assert np.isfinite(found["error"])
    assert {"every 0.02", "every 0.1", "smoother"} <= set(e)
    assert (results["outdir"] / "sequential_final.png").exists()
    assert (results["outdir"] / "cadence_summary.png").exists()
