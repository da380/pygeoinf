"""
The toroidal-modes mini-app keeps working.

``miniapps/toroidal_modes`` computes the toroidal free oscillations of a radial
mantle by spectral elements and wraps them as a forward operator on two layered
spaces of radial profiles, the mantle's shear modulus and density. Its pieces
are tested on the quick scale: PREM's published frequencies recovered, the
derivative and second derivative against finite differences, the constraint
that keeps the mantle's mass and moment of inertia, the refusals, the degrees
on threads, the fundamental modes' concavity along the shear modulus, and the
certified claim's box and curvature bound against what they bound. Then every
part runs once at a scale below the quick one through the run-all script, and
what each shows is asserted (marked slow).
"""

from __future__ import annotations

import dataclasses
import importlib
import pathlib
import sys

import numpy as np
import pytest

from pygeoinf.algebra.operators import EvaluationError
from pygeoinf.geometry.nonlinear import Cell
from pygeoinf.testing import check_derivative, check_operator, check_second_derivative

from .conftest import app_on_the_path

pytest.importorskip("planetmodel")

MINIAPP = pathlib.Path(__file__).resolve().parents[1] / "miniapps" / "toroidal_modes"
# The app's modules, in the package ``src``, and its part scripts, which
# import each other and the package by their plain names. Other mini-apps
# use the same names.
MODULES = (
    "src.scale",
    "src.toroidal",
    "src.problem",
    "src.experiment",
    "src.claim",
    "src.setting",
)
SCRIPTS = ("model", "point", "bayesian", "sets", "run_all")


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
    """The mini-app's modules, keyed by their full names, and its scripts,
    by theirs."""
    if not (MINIAPP / "src" / "toroidal.py").exists():
        pytest.skip(f"The mini-app is not at {MINIAPP}.")
    _forget()
    modules = {name: _module(name) for name in MODULES + SCRIPTS}
    yield modules
    _forget()


@pytest.fixture(scope="module")
def experiment(app):
    return app["src.experiment"].setup(app["src.scale"].QUICK, quiet=True)


@pytest.fixture
def rng():
    return np.random.default_rng(11)


class TestTheModel:
    def test_prem_s_published_frequencies(self, app):
        for _, _, f, published in app["model"].published_check():
            assert abs(f - published) <= 2e-5 * published

    def test_the_derivatives_and_the_adjoint(self, experiment, rng):
        forward, prior = experiment.forward, experiment.prior
        point = experiment.conditioning(prior.sample(rng=rng))
        step = 1e-2 * experiment.draw_size()
        check_derivative(forward, point, rng=rng, measure=prior, step=step, rtol=1e-6)
        check_second_derivative(
            forward, point, rng=rng, measure=prior, step=step, rtol=1e-5
        )
        check_operator(forward.derivative(point), rng=rng, measure=prior)

    def test_the_constraint_is_kept(self, experiment, rng):
        spaces = experiment.spaces
        for projection in (experiment.conditioning, experiment.cutting):
            model = projection(experiment.prior.sample(rng=rng))
            _, density = spaces.split(model)
            assert np.max(np.abs(experiment.constraint @ density)) < 1e-14
            again = projection(model)
            assert np.allclose(
                spaces.model.to_components(again),
                spaces.model.to_components(model),
                rtol=0.0,
                atol=1e-14,
            )
        _, density = spaces.split(experiment.truth)
        assert np.max(np.abs(experiment.constraint @ density)) < 1e-14

    def test_what_the_operator_refuses(self, app, experiment):
        problem = app["src.problem"]
        spaces = experiment.spaces
        with pytest.raises(ValueError, match="twice"):
            problem.Forward(spaces, [(0, 2), (0, 2)])
        with pytest.raises(ValueError, match="rigid rotation"):
            problem.Forward(spaces, [(0, 1)])
        dim = spaces.field.dim
        crushed = spaces.join(
            np.zeros(dim),
            -2.0
            * np.linalg.lstsq(
                spaces.evaluation, np.ones(spaces.evaluation.shape[0]), rcond=None
            )[0],
        )
        with pytest.raises(EvaluationError):
            experiment.forward(crushed)

    def test_the_degrees_on_threads(self, app, experiment, rng):
        spaces = experiment.spaces
        threaded = app["src.problem"].Forward(spaces, experiment.modes, n_jobs=3)
        point = experiment.prior.sample(rng=rng)
        assert np.array_equal(threaded.value(point), experiment.solver.value(point))

    def test_the_fundamentals_are_concave_along_the_shear_modulus(
        self, experiment, rng
    ):
        spaces = experiment.spaces
        fundamental = np.array([n == 0 for n, _ in experiment.modes])
        for _ in range(5):
            shear, _ = spaces.split(experiment.prior.sample(rng=rng))
            direction = spaces.join(shear, np.zeros(spaces.field.dim))
            curvature = experiment.forward.second_derivative(
                experiment.truth, direction
            )(direction)
            assert np.all(np.asarray(curvature)[fundamental] <= 0.0)


class TestTheOptions:
    def test_correlated_layers(self, app, experiment, rng):
        """The priors conditioned on small jumps: fewer effective
        parameters, small jumps in their draws, and a projection that keeps
        the mass and moment and is orthogonal in the set part's metric."""
        scale = dataclasses.replace(app["src.scale"].QUICK, jump_fraction=0.1)
        correlated = app["src.experiment"].setup(scale, quiet=True)
        problem = app["src.problem"]
        spaces = correlated.spaces
        for name in ("shear_prior", "density_prior"):
            fewer = problem.effective_parameters(spaces, getattr(correlated, name))
            more = problem.effective_parameters(spaces, getattr(experiment, name))
            assert fewer < 0.8 * more
        rows = problem.jump_rows(spaces)
        draws = np.array(
            [
                rows
                @ spaces.field.to_components(correlated.shear_prior.sample(rng=rng))
                for _ in range(50)
            ]
        )
        assert np.std(draws) < 0.2 * scale.shear_std
        dim = spaces.field.dim
        metric = problem.set_metric(spaces, scale)[dim:, dim:]
        cut = correlated.cutting.matrix(form="components")[dim:, dim:]
        assert np.max(np.abs(correlated.constraint @ cut)) < 1e-12
        assert np.allclose(
            metric @ cut, cut.T @ metric, rtol=0.0, atol=1e-8 * np.abs(metric).max()
        )

    def test_data_the_mesh_does_not_hold_are_refused(self, app):
        scale = dataclasses.replace(app["src.scale"].QUICK, noise_fraction=1e-14)
        with pytest.raises(ValueError, match="fixed mesh"):
            app["src.experiment"].setup(scale, quiet=True)


class TestTheCertifiedClaim:
    @pytest.fixture(scope="class")
    def problem(self, app, experiment):
        return app["src.setting"].set_problem(experiment, level=0.95)

    def test_its_box_holds_the_remainders(self, experiment, problem, rng):
        space = experiment.model_space
        size = experiment.draw_size()
        for radius in (0.3, 0.03):
            center = space.scale(
                0.5, experiment.conditioning(experiment.prior.sample(rng=rng))
            )
            cell = Cell(space, center, radius=radius * size)
            box = problem.claim.remainder_set(cell)
            lower, upper = np.asarray(box.lower), np.asarray(box.upper)
            assert np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
            local = problem.forward.at(center)
            for _ in range(5):
                step = experiment.prior.sample(rng=rng)
                step = space.scale(
                    radius * size * rng.uniform() / space.norm(step), step
                )
                remainder = (
                    problem.forward(space.add(center, step))
                    - local.value
                    - local.derivative(step)
                )
                assert np.all(lower <= remainder) and np.all(remainder <= upper)

    def test_its_curvature_bound_holds(self, experiment, problem, rng):
        """``-(lambda, g''(m)[h, h]) <= kappa(lambda)`` at models of the
        ellipsoid, for ``h`` of unit size in its metric."""
        space, ellipsoid = experiment.model_space, problem.prior
        bound = problem.claim.curvature_bound(ellipsoid)
        assert bound.certified
        finite = np.isfinite(bound._low) & np.isfinite(bound._high)
        for _ in range(3):
            model = space.scale(
                0.5, experiment.conditioning(experiment.prior.sample(rng=rng))
            )
            assert ellipsoid.contains(model)
            step = experiment.prior.sample(rng=rng)
            step = space.scale(
                1.0
                / np.sqrt(
                    ellipsoid.mahalanobis_squared(space.add(ellipsoid.center, step))
                ),
                step,
            )
            curvature = np.asarray(problem.forward.second_derivative(model, step)(step))
            multiplier = np.where(finite, rng.standard_normal(finite.size), 0.0)
            assert -multiplier @ curvature <= bound(multiplier) * (1.0 + 1e-12)


def _small(app, **changes):
    """A scale below the quick one: twelve degrees, a lower band, short
    chains, two workers."""
    fields = dict(
        name="test",
        degrees=tuple(range(2, 13)),
        band=2.5,
        draws=2,
        timing_repeats=1,
        chains=2,
        samples=60,
        burn_in=40,
        set_jobs=2,
        sampled_samples=4,
        fan_directions=8,
    )
    fields.update(changes)
    return dataclasses.replace(app["src.scale"].QUICK, **fields)


@pytest.fixture(scope="module")
def results(app, tmp_path_factory):
    """Every part below the quick scale, through the run-all script. The
    chains of part C and the support solves of part D run in worker
    processes, which import the app's modules by name to unpickle their
    work."""
    outdir = tmp_path_factory.mktemp("toroidal_modes")
    with app_on_the_path(MINIAPP):
        found = app["run_all"].run_all(_small(app), outdir=outdir)
    found["outdir"] = outdir
    return found


@pytest.mark.slow
def test_a_the_model(results):
    a = results["a"]
    assert a["published"] <= 2e-5
    checks = a["checks"]
    assert checks["derivative"] <= 1e-6 and checks["second derivative"] <= 1e-5
    assert checks["adjoint"] <= 1e-12
    assert a["kept"] <= 1e-14
    shear = a["concavity"]["the shear modulus alone"]
    assert shear["fundamentals positive"] == 0
    assert a["priors"]["correlation_length"]["shear"] == pytest.approx(400.0, rel=0.02)


@pytest.mark.slow
def test_b_point(results):
    b = results["b"]
    assert b["chi2 map"] < b["chi2 reference"]
    assert b["chi2 map"] < 2.0
    assert b["kept"] <= 1e-14
    assert b["bg against linear"] <= 1e-8


@pytest.mark.slow
def test_c_measure(results):
    c = results["c"]
    assert c["rhat"] < 1.2
    ratio = c["sampled sd"] / c["laplace sd"]
    assert np.all((ratio > 0.6) & (ratio < 1.6))
    assert np.all(c["laplace sd"] <= c["prior sd"] * (1.0 + 1e-9))


@pytest.mark.slow
def test_d_set(results):
    d = results["d"]
    assert d["certified holds truth"]
    assert d["looseness"]["held"]
    # Every value the estimated run's searches attained, at checked models
    # of the feasible set, lies within the certified bounds.
    lower, upper = d["certified outer"]
    low_seen, high_seen = d["estimated attained"]
    assert np.all(lower <= low_seen + 1e-12) and np.all(high_seen <= upper + 1e-12)
    assert all(
        (results["outdir"] / name).exists()
        for name in ("d_brackets.png", "d_regions.png")
    )
