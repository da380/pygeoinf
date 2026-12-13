"""Shared fixtures and example spaces for the v2 test suite.

**Threads.** The suite runs with the BLAS and OpenMP thread pools capped,
by :func:`_cap_threads` below, at ``PYGEOINF_TEST_THREADS`` (default two).
Sixteen BLAS threads on a laptop make a seconds-long test swamp the
machine for no gain, and a test that measures iteration counts or wall
time should not depend on how many cores the runner has. A test that needs
more threads, or exactly one, says so with ``threadpool_limits`` of its
own; a test of the worker pools (``n_jobs``) sets its own
``inner_max_num_threads``, which wins over this cap inside the workers.
The same rule applies to anything run by hand next to the suite: one heavy
job at a time, with ``OMP_NUM_THREADS`` set, so that two runs do not
contend for the same cores and inflate each other's timings.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
from fractions import Fraction
from typing import Hashable, Iterator

import numpy as np
import pytest
from numpy.random import default_rng

from pygeoinf.algebra.spaces import (
    ArrayVectorMixin,
    CoordinateSpace,
    DiagonalMetricSpace,
)

SEED = 20260826


def _restart_workers() -> None:
    """Stop joblib's worker processes, which it otherwise keeps between
    calls, so that the next call that needs them starts new ones."""
    from joblib.externals.loky import get_reusable_executor

    get_reusable_executor().shutdown(wait=True)


@contextlib.contextmanager
def app_on_the_path(directory: pathlib.Path) -> Iterator[None]:
    """A mini-app's directory on the path for the duration, with joblib's
    worker processes started afresh within it.

    A worker unpickles an app's work by importing the app's modules by
    their plain names, from the path the worker was started with. joblib
    keeps its workers between calls, so workers an earlier test started
    cannot import them, and workers started here hold the app's modules
    under names (``src``, ``model``) that other apps use too: they are
    stopped on entry and on exit.
    """
    _restart_workers()
    sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        sys.path.remove(str(directory))
        _restart_workers()


def spd_matrix(rng, n: int, *, shift: float | None = None) -> np.ndarray:
    """A random symmetric positive definite matrix, ``R R^T + n I`` by
    default: well conditioned, so that a test of the metric handling is not
    a test of floating point."""
    root = rng.normal(size=(n, n))
    return root @ root.T + (n if shift is None else shift) * np.identity(n)


def spd_operator(space, rng, *, scale: float = 1.0):
    """A random self-adjoint positive definite operator with a stored
    Galerkin matrix, ``scale`` times :func:`spd_matrix`."""
    from pygeoinf.algebra.operators import LinearOperator
    from pygeoinf.traits import Traits

    return LinearOperator.from_matrix(
        space,
        space,
        scale * spd_matrix(rng, space.dim),
        traits=Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE,
        form="galerkin",
    )


def nonsymmetric(space, rng):
    """A well-conditioned operator with no symmetry to exploit, and its matrix."""
    from pygeoinf.algebra.operators import LinearOperator

    size = space.dim
    matrix = rng.normal(size=(size, size)) + 4.0 * np.identity(size)
    return LinearOperator.from_matrix(space, space, matrix, form="components"), matrix


def positive_definite(space, rng):
    """A random positive definite operator, matrix-free on purpose: nothing
    can read a stored matrix off it."""
    from pygeoinf.algebra.operators import LinearOperator
    from pygeoinf.traits import Traits

    matrix = spd_matrix(rng, space.dim)
    return LinearOperator.self_adjoint(
        space,
        lambda x: space.solve_gram(matrix @ space.to_components(x)),
        traits=Traits.POSITIVE_DEFINITE,
    )


@pytest.fixture
def rng():
    return default_rng(SEED)


@pytest.fixture(scope="session", autouse=True)
def _cap_threads():
    """Cap the BLAS and OpenMP pools for the whole session; see the module
    docstring. ``PYGEOINF_TEST_THREADS=0`` lifts the cap."""
    limit = int(os.environ.get("PYGEOINF_TEST_THREADS", "2"))
    if limit <= 0:
        yield
        return
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=limit):
        yield


@pytest.fixture(autouse=True)
def _close_figures():
    """Every test ends with no open figures, so none leaks into the next.

    The examples and tutorials are run whole and leave their figures open,
    and the sibling package ``pygeoinf`` draws on ``plt.gca()``: a figure
    left over from here fails its tests, which run after these. pyplot is
    touched only if something has already imported it.
    """
    yield
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        plt.close("all")


class WeightedSpace(ArrayVectorMixin, DiagonalMetricSpace[np.ndarray]):
    """A non-orthonormal coordinate space, for exercising the Gram matrix.

    Vectors are their own component arrays, so nothing but the metric
    distinguishes this from a Euclidean space of the same dimension. That is
    what makes it a useful test: on an orthonormal basis every derivative/
    gradient confusion is invisible.
    """

    def __init__(self, metric_values: np.ndarray) -> None:
        super().__init__(metric_values)

    def _key(self) -> Hashable:
        return tuple(self.metric_values.tolist())

    def to_components(self, x: np.ndarray) -> np.ndarray:
        return x

    def from_components(self, c: np.ndarray) -> np.ndarray:
        return c


class DenseMetricSpace(ArrayVectorMixin, CoordinateSpace[np.ndarray]):
    """A coordinate space with a full, non-diagonal Gram matrix.

    Exercises the generic ``CoordinateSpace`` paths — the dense Cholesky in
    ``white_noise_components`` in particular — which the diagonal and
    orthonormal subclasses bypass.
    """

    def __init__(self, gram: np.ndarray) -> None:
        from scipy.linalg import cho_factor

        self._gram = np.asarray(gram, dtype=float)
        self._chol = np.linalg.cholesky(self._gram)
        # Factorized once: with a fresh ``np.linalg.solve`` per call,
        # ``solve_gram_to_columns`` at dimension 2000 would be 2000 full
        # solves, hours, and the fixture would be useless for measuring
        # anything the metric enters.
        self._factor = cho_factor(self._gram)

    @property
    def dim(self) -> int:
        return self._gram.shape[0]

    def _key(self) -> Hashable:
        return tuple(self._gram.ravel().tolist())

    def to_components(self, x: np.ndarray) -> np.ndarray:
        return x

    def from_components(self, c: np.ndarray) -> np.ndarray:
        return c

    def apply_gram(self, c: np.ndarray) -> np.ndarray:
        return self._gram @ c

    def solve_gram(self, c: np.ndarray) -> np.ndarray:
        from scipy.linalg import cho_solve

        # Components that are not finite pass through, as they do through
        # the metric of every space of the library, for the library's own
        # checks to meet.
        return cho_solve(self._factor, c, check_finite=False)

    def apply_gram_to_columns(self, columns: np.ndarray, /) -> np.ndarray:
        return self._gram @ columns

    def solve_gram_to_columns(self, columns: np.ndarray, /) -> np.ndarray:
        from scipy.linalg import cho_solve

        return cho_solve(self._factor, columns, check_finite=False)

    def gram_matrix(self) -> np.ndarray:
        return self._gram.copy()

    def gram_diagonal(self) -> np.ndarray:
        return np.diagonal(self._gram).copy()


def make_weighted_space() -> WeightedSpace:
    return WeightedSpace(np.array([1.0, 4.0, 9.0, 0.25]))


def make_dense_metric_space(dim: int = 3) -> DenseMetricSpace:
    """A space whose Gram matrix is dense, at any dimension.

    The size is a parameter so this can stand in for
    :func:`make_weighted_space` wherever a test fixes a dimension -- which is
    what the metric rule needs, since only a non-diagonal Gram distinguishes
    metric-correct code from code that merely agrees with the components.

    Built from a lower-triangular root with a strong diagonal, so the Gram is
    positive definite and well conditioned: the point of the fixture is that
    the metric is not diagonal, not that floating point is hard.

    The off-diagonal is scaled by ``1 / sqrt(dim)``. Without that the root's
    strict lower triangle grows like ``sqrt(dim)`` against a unit diagonal and
    the Gram stops being positive definite in floating point: measured
    condition numbers were 6e5 at dim 100 and 6e13 at dim 300, and
    ``cholesky`` failed at 500 -- so every dense-metric test above a few
    hundred dimensions was testing roundoff. With the scaling the condition
    number is about 3 at every size up to 3000.
    """
    if dim == 3:
        # The original, kept exactly so tests written against it do not move.
        root = np.array(
            [[1.0, 0.0, 0.0], [0.4, 1.2, 0.0], [-0.3, 0.5, 0.9]],
        )
        return DenseMetricSpace(root @ root.T)
    generator = np.random.default_rng(20260828)
    root = np.eye(dim) + (0.3 / np.sqrt(dim)) * np.tril(
        generator.standard_normal((dim, dim)), -1
    )
    return DenseMetricSpace(root @ root.T)


def _fractions(vector) -> list[Fraction]:
    """A vector's components as rationals: floats as the rationals they
    are, and rationals as given."""
    if isinstance(vector, (list, tuple)) and all(
        isinstance(value, Fraction) for value in vector
    ):
        return list(vector)
    return [Fraction(float(value)) for value in np.asarray(vector, float).ravel()]


def _exact_form(gram, matrix, vector: list[Fraction]) -> Fraction:
    """``y^T G P y`` on the stored floats, with no rounding."""
    count = len(vector)
    image = [
        sum(Fraction(float(matrix[i, j])) * vector[j] for j in range(count))
        for i in range(count)
    ]
    return sum(
        vector[i] * Fraction(float(gram[i, j])) * image[j]
        for i in range(count)
        for j in range(count)
    )


def exact_level(subset, point) -> Fraction:
    """The level of a point in a ball or an ellipsoid, in rational arithmetic.

    Evaluated on the floats the set holds, its precision as a component
    matrix, its center and the Gram matrix of its space, each taken as the
    rational number it is. Whether the level is at most one is then a fact
    about the stored set, not about a rounded evaluation of it.
    """
    space = subset.domain
    precision = np.array(subset.precision.matrix(form="components"), float)
    offset = [a - b for a, b in zip(_fractions(point), _fractions(subset.center))]
    return _exact_form(space.gram_matrix(), precision, offset)


def exact_misfit_level(error_set, observe, data, point) -> Fraction:
    """The level, in an observation's error set, of the error a state would
    need to have produced the data: ``d - H x`` formed with no rounding from
    the floats of the data, the state and the matrix of ``H``."""
    state, datum = _fractions(point), _fractions(data)
    residual = [
        datum[i]
        - sum(Fraction(float(observe[i, j])) * state[j] for j in range(len(state)))
        for i in range(len(datum))
    ]
    space = error_set.domain
    precision = np.array(error_set.precision.matrix(form="components"), float)
    offset = [a - b for a, b in zip(residual, _fractions(error_set.center))]
    return _exact_form(space.gram_matrix(), precision, offset)


def lens_extreme_point(center, shape, observe, data, offset, error, direction):
    """The point furthest along a direction among the states of one
    ellipsoid that fit data to within another, to rounding.

    The states are ``c + y`` with ``y^T S^-1 y <= 1`` and
    ``r^T E^-1 r <= 1`` for ``r = d - e - H (c + y)``, on components. The
    furthest point of the ellipsoid of one weight is found in closed form,
    and the weight bisected until that point is on both boundaries; where
    one constraint alone binds, its own furthest point is the answer.
    Returns None where the two sets do not meet at the weights tried.
    """
    prior = np.linalg.inv(shape)
    weighted = np.linalg.solve(error, observe)
    seen = observe.T @ weighted
    lag = data - offset - observe @ center

    def point(log_odds: float):
        theta = 1.0 / (1.0 + np.exp(-log_odds))
        rest = 1.0 / (1.0 + np.exp(log_odds))
        family = theta * prior + rest * seen
        try:
            middle = np.linalg.solve(family, rest * (weighted.T @ lag))
            along = np.linalg.solve(family, direction)
        except np.linalg.LinAlgError:
            return None
        misfit = lag - observe @ middle
        budget = 1.0 - (
            theta * middle @ prior @ middle
            + rest * misfit @ np.linalg.solve(error, misfit)
        )
        reach = direction @ along
        if not (budget > 0.0 and reach > 0.0):
            return None
        y = middle + np.sqrt(budget / reach) * along
        misfit = lag - observe @ y
        levels = float(y @ prior @ y), float(misfit @ np.linalg.solve(error, misfit))
        return (y, *levels) if np.all(np.isfinite(levels)) else None

    low, high = -40.0, 40.0
    ends = point(low), point(high)
    if ends[1] is not None and ends[1][2] <= 1.0:
        return center + ends[1][0]
    if ends[0] is not None and ends[0][1] <= 1.0:
        return center + ends[0][0]
    for _ in range(200):
        middle = 0.5 * (low + high)
        found = point(middle)
        # The prior's level above the error's, or a family the error set
        # alone leaves singular: the weight on the prior is too small.
        if found is None or found[1] > found[2]:
            low = middle
        else:
            high = middle
    found = point(high)
    return None if found is None else center + found[0]


def values(space, *fields):
    """Grid values of one or more fields, for comparing with plain numpy.

    A sphere's vectors are ``SHGrid`` objects, so ``np.allclose(a, b)`` on two
    of them raises rather than comparing. Where a test is checking numbers
    against an independently computed array this is the honest unwrapping;
    where it is checking two vectors of the same space against each other,
    ``space.norm(space.subtract(a, b))`` says it better.
    """
    unwrapped = [space.grid_values(field) for field in fields]
    return unwrapped[0] if len(unwrapped) == 1 else unwrapped


def coastlines_are_cached() -> bool:
    """True when cartopy already has the Natural Earth land shapefile on disk.

    A test that needs the coastlines skips when it is not, rather than
    downloading on a fresh runner: a network fetch inside the suite is slow,
    may fail, and is not what the test is checking.
    """
    try:
        from cartopy.io import shapereader
    except ImportError:
        return False
    import unittest.mock

    with unittest.mock.patch("cartopy.io.Downloader.acquire_resource") as blocked:
        blocked.side_effect = AssertionError("would download")
        try:
            shapereader.natural_earth(
                resolution="110m", category="physical", name="land"
            )
        except Exception:
            return False
    return True


def joblib_cloudpickle():
    """The pickler joblib ships work to its workers with: a package of its
    own that joblib depends on from 1.6, and a copy carried inside joblib
    before that. A test of what a worker receives pickles with this."""
    try:
        import cloudpickle
    except ImportError:
        from joblib.externals import cloudpickle
    return cloudpickle
