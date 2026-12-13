"""The set-membership filter, against references that share none of its code.

The filter makes one claim: provided the initial state, every input and
every error lie in their sets, the state lies in every set it returns. That
is tested directly, over records drawn inside the bounds, on them, and at
the corners that push the state furthest; and each step is tested against a
reference of its own, written here in plain linear algebra on components:
points of an ellipsoid pushed through the propagator, sums of points of two
ellipsoids, points of an intersection, and a scan over the one-parameter
family an analysis is chosen from.

The state, input and data spaces have dense Gram matrices throughout, where
an adjoint is not a transpose and the trace of a covariance is not the trace
of its matrix of components. In the references a set is held as its center
and the matrix ``S`` of ``{c + y : y^T S^-1 y <= 1}`` on components, so that
the covariance operator has the component matrix ``S G``. No tolerance is
absolute: each is relative to the quantity compared, or is on a level
function, which has no units.
"""

import copy
import pickle
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import eigh, expm
from scipy.optimize import brentq

import pygeoinf as gi
from pygeoinf.algebra.direct_sum import RowOperator
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    DrivenSystem,
    DynamicalSystem,
    Filter,
    InconsistentDataError,
    LinearAutonomousSystem,
    SetMembershipFilter,
    SetMembershipResult,
    SetMembershipState,
    StochasticSystem,
)
from pygeoinf.geometry import Ball, Ellipsoid, HalfSpace
from pygeoinf.geometry.feasible import EllipsoidResult
from pygeoinf.inference import ForwardProblem, LinearForwardProblem
from pygeoinf.numerics.solvers import CGSolver, SpectralFamilySolver
from pygeoinf.traits import Traits

from .conftest import (
    DenseMetricSpace,
    exact_level,
    exact_misfit_level,
    lens_extreme_point,
    make_dense_metric_space,
    spd_matrix,
)
from .doubles import Opaque, OpaqueSpace

CRITERIA = ("trace", "volume")
DEFINITE = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE

#: What rounding may add to a level function, whose value on a set's
#: boundary is one whatever the units.
ROUNDING = 1.0e-9


# --------------------------------------------------------------------- #
#                      References, on components                         #
# --------------------------------------------------------------------- #


def operator(domain, codomain, matrix):
    return LinearOperator.from_matrix(domain, codomain, matrix, form="components")


def ellipsoid(space, shape, center=None):
    """The set ``{c + y : y^T S^-1 y <= 1}`` of components as an Ellipsoid:
    its covariance operator has the component matrix ``S G``."""
    matrix = shape @ space.gram_matrix()
    return Ellipsoid(
        space,
        LinearOperator.from_matrix(
            space, space, np.linalg.inv(matrix), form="components", traits=DEFINITE
        ),
        center=center,
        covariance=LinearOperator.from_matrix(
            space, space, matrix, form="components", traits=DEFINITE
        ),
    )


def shape_of(subset):
    """The matrix ``S`` of an ellipsoid, read back from its covariance."""
    space = subset.domain
    matrix = subset.covariance.matrix(form="components")
    return matrix @ np.linalg.inv(space.gram_matrix())


def level(center, shape, point):
    """``y^T S^-1 y``: at most one inside, one on the boundary."""
    offset = point - center
    return float(offset @ np.linalg.solve(shape, offset))


def boundary_points(shape, rng, count):
    """Offsets from the center to points of the boundary, one a row."""
    directions = rng.standard_normal((count, shape.shape[0]))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return directions @ np.linalg.cholesky(shape).T


def furthest(shape, direction):
    """The offset to the point furthest along a direction, given by the
    components of the functional it defines."""
    return shape @ direction / np.sqrt(direction @ shape @ direction)


def metric_trace(space, shape):
    """The trace of the covariance operator: the sum of the squared
    semi-axes in the space's own inner product."""
    return float(np.trace(shape @ space.gram_matrix()))


def log_volume(shape):
    """The logarithm of the volume, up to a constant of the dimension."""
    return 0.5 * float(np.linalg.slogdet(shape)[1])


def size(space, shape, criterion):
    return metric_trace(space, shape) if criterion == "trace" else log_volume(shape)


def assert_close(found, expected, rtol):
    found, expected = np.asarray(found, float), np.asarray(expected, float)
    assert np.linalg.norm(found - expected) <= rtol * np.linalg.norm(expected)


def weighted(theta, center, shape, observe, data, offset, error):
    """The ellipsoid of one weight, from its definition.

    Every state of ``{y^T S^-1 y <= 1}`` about *center* whose residual
    ``d - H x - e`` lies in ``{r^T R^-1 r <= 1}`` satisfies ``theta`` times
    the first form plus ``1 - theta`` times the second ``<= 1``. Completing
    the square gives the center, the shape and the budget left.
    """
    weight = np.linalg.solve(error, observe)
    normal = theta * np.linalg.inv(shape) + (1.0 - theta) * observe.T @ weight
    shifted = data - observe @ center - offset
    right = (1.0 - theta) * weight.T @ shifted
    move = np.linalg.solve(normal, right)
    used = (1.0 - theta) * shifted @ np.linalg.solve(error, shifted) - right @ move
    return center + move, (1.0 - used) * np.linalg.inv(normal), 1.0 - used


class Bounded:
    """A stable linear system on a dense metric, with an input through an
    operator and five observations at uneven intervals, every unknown in an
    ellipsoid with a center of its own.

    The same system can be built in other units: ``state_units`` and its
    companions rescale the components of each space and its Gram matrix
    with them, so that the spaces are the same Hilbert spaces in another
    basis, and ``scale`` multiplies every length, the Gram matrices left as
    they are.
    """

    start = 0.2
    times = (0.5, 1.3, 1.6, 2.4, 2.5)
    generator = np.array([[-0.6, 1.0, 0.0], [-1.0, -0.4, 0.3], [0.2, 0.0, -0.9]])

    def __init__(
        self, *, state_units=None, input_units=None, data_units=None, scale=1.0
    ):
        rng = np.random.default_rng(41)
        dx = np.ones(3) if state_units is None else np.asarray(state_units, float)
        dw = np.ones(2) if input_units is None else np.asarray(input_units, float)
        dd = np.ones(2) if data_units is None else np.asarray(data_units, float)
        self.state_units, self.data_units, self.scale = dx, dd, scale

        def regrammed(gram, units):
            return DenseMetricSpace(gram / np.outer(units, units))

        self.space = regrammed(make_dense_metric_space(3).gram_matrix(), dx)
        self.input_space = regrammed(make_dense_metric_space(2).gram_matrix(), dw)
        self.data_space = regrammed(spd_matrix(rng, 2, shift=1.0), dd)
        self.gram = self.space.gram_matrix()

        self.enter = (dx[:, None] * rng.standard_normal((3, 2))) / dw
        self.observe = [
            (dd[:, None] * rng.standard_normal((2, 3))) / dx for _ in self.times
        ]
        self.prior_shape = (
            scale**2 * np.outer(dx, dx) * (0.3 * spd_matrix(rng, 3, shift=1.0))
        )
        self.prior_center = scale * dx * np.array([1.0, -0.5, 0.3])
        self.input_shape = (
            scale**2 * np.outer(dw, dw) * (0.05 * spd_matrix(rng, 2, shift=1.0))
        )
        self.input_center = scale * dw * np.array([0.1, -0.2])
        self.error_shapes = [
            scale**2 * np.outer(dd, dd) * (0.02 * spd_matrix(rng, 2, shift=1.0))
            for _ in self.times
        ]
        self.error_centers = [
            scale * dd * (0.05 * rng.standard_normal(2)) for _ in self.times
        ]

        self.system = LinearAutonomousSystem(self.space, propagator=self.propagator)
        self.driven = AdditiveDrivenSystem(
            self.system,
            input_operator=operator(self.input_space, self.space, self.enter),
        )
        self.prior = ellipsoid(self.space, self.prior_shape, self.prior_center)
        self.input_set = ellipsoid(
            self.input_space, self.input_shape, self.input_center
        )
        self.error_sets = [
            ellipsoid(self.data_space, shape, center)
            for shape, center in zip(self.error_shapes, self.error_centers)
        ]
        self.problem = self.problem_with(self.error_sets)

    def problem_with(self, error_sets, *, system=None, process_error="own"):
        observations = [
            (
                time,
                LinearForwardProblem(
                    operator(self.space, self.data_space, observe), error=error
                ),
            )
            for time, observe, error in zip(self.times, self.observe, error_sets)
        ]
        return AssimilationProblem(
            self.driven if system is None else system,
            observations,
            process_error=self.input_set if process_error == "own" else process_error,
            start=self.start,
        )

    def flow(self, duration):
        """The propagator's matrix on components."""
        units = self.state_units
        return (units[:, None] * expm(self.generator * duration)) / units

    def propagator(self, duration):
        return operator(self.space, self.space, self.flow(duration))

    @property
    def durations(self):
        return np.diff((self.start, *self.times))

    def filter(self, **knobs):
        return SetMembershipFilter(self.problem, self.prior, **knobs)

    def record(self, rng, kind, /, *, error_factor=1.0, only=None):
        """A true trajectory and its data, every unknown within its bound.

        ``"inside"`` draws each unknown uniformly within its ellipsoid and
        ``"boundary"`` puts each on the boundary of its own. ``"corner+"``
        and ``"corner-"`` take the initial state and every input to the
        points of their boundaries that together carry the final state
        furthest along the direction the system damps least over the
        record, one way and the other: the true state then ends on the
        boundary of the set of states the bounds allow. *error_factor*
        puts the error of observation *only*, or of every observation,
        that many times as far out as its bound's boundary.
        """
        dims = (3, 2, 2)

        def radius(dim):
            return 1.0 if kind != "inside" else rng.uniform() ** (1.0 / dim)

        def draw(shape, dim):
            return radius(dim) * boundary_points(shape, rng, 1)[0]

        flows = [self.flow(duration) for duration in self.durations]
        if kind.startswith("corner"):
            sign = 1.0 if kind.endswith("+") else -1.0
            total = np.linalg.multi_dot([*reversed(flows), np.identity(3)])
            carried = np.linalg.svd(total)[0][:, 0]
            pulls = []
            for flow in reversed(flows):
                pulls.append(self.enter.T @ carried)
                carried = flow.T @ carried
            pulls.reverse()
            state = self.prior_center + sign * furthest(self.prior_shape, carried)
            inputs = [
                self.input_center + sign * furthest(self.input_shape, pull)
                for pull in pulls
            ]
        else:
            state = self.prior_center + draw(self.prior_shape, dims[0])
            inputs = [
                self.input_center + draw(self.input_shape, dims[1]) for _ in flows
            ]
        states, data = [], []
        for index, (flow, observe) in enumerate(zip(flows, self.observe)):
            state = flow @ state + self.enter @ inputs[index]
            factor = error_factor if only in (None, index) else 1.0
            error = self.error_centers[index] + factor * (
                boundary_points(self.error_shapes[index], rng, 1)[0]
                if factor != 1.0 or kind != "inside"
                else draw(self.error_shapes[index], dims[2])
            )
            states.append(state)
            data.append(observe @ state + error)
        return states, data


@pytest.fixture(scope="module")
def setting():
    return Bounded()


def still(space):
    """A system that leaves the state where it is."""
    return DynamicalSystem(
        space, propagator=lambda t, s: LinearOperator.identity(space)
    )


class One:
    """One observation of a state in an ellipsoid, with nothing before it:
    the analysis step alone, on dense metrics."""

    def __init__(self, state_dim, data_dim, /, *, seed=5, error_scale=1.0):
        rng = np.random.default_rng(seed)
        self.space = make_dense_metric_space(state_dim)
        self.data_space = DenseMetricSpace(spd_matrix(rng, data_dim, shift=1.0))
        self.shape = 0.4 * spd_matrix(rng, state_dim, shift=1.0)
        self.center = rng.standard_normal(state_dim)
        self.observe = rng.standard_normal((data_dim, state_dim))
        self.error = error_scale**2 * 0.05 * spd_matrix(rng, data_dim, shift=1.0)
        self.offset = error_scale * 0.02 * rng.standard_normal(data_dim)
        self.prior = ellipsoid(self.space, self.shape, self.center)

    def datum(self, state_fraction, error_fraction):
        """Data from a state that far out toward the forecast's boundary,
        with an error that far out toward its own."""
        state = self.center + state_fraction * furthest(
            self.shape, np.ones(self.space.dim)
        )
        error = error_fraction * furthest(self.error, np.ones(self.data_space.dim))
        return self.observe @ state + self.offset + error

    def edge(self, gap, /, *, direction=None):
        """Data placed against the edge of what the bounds allow, and the
        state they single out there.

        At a *gap* of zero the forecast set and the states that fit the
        data touch, at one state; a negative gap is the fraction by which
        the two overlap, minus one putting the data where the forecast's
        center predicts them, and a positive gap the fraction by which
        they miss.
        """
        if direction is None:
            direction = np.ones(self.data_space.dim)
        direction = np.asarray(direction, float)
        seen = self.observe @ self.shape @ self.observe.T
        reach = furthest(seen, direction) + furthest(self.error, direction)
        data = self.observe @ self.center + self.offset + (1.0 + gap) * reach
        contact = self.center + furthest(self.shape, self.observe.T @ direction)
        return data, contact

    def problem(self, error=None):
        error_set = (
            ellipsoid(self.data_space, self.error, self.offset)
            if error is None
            else error
        )
        observation = LinearForwardProblem(
            operator(self.space, self.data_space, self.observe), error=error_set
        )
        return AssimilationProblem(still(self.space), [(0.0, observation)])

    def error_set(self):
        return ellipsoid(self.data_space, self.error, self.offset)

    def state(self, state_fraction):
        """The state :meth:`datum` takes its data from."""
        return self.center + state_fraction * furthest(
            self.shape, np.ones(self.space.dim)
        )

    def analyze(self, data, /, **knobs):
        return SetMembershipFilter(self.problem(), self.prior, **knobs)([data])

    def weighted(self, theta, data):
        return weighted(
            theta,
            self.center,
            self.shape,
            self.observe,
            data,
            self.offset,
            self.error,
        )

    def intersection(self, data, rng, count):
        """Points of the forecast set whose residual lies in the error
        set, by rejection from points inside it and on its boundary."""
        dim = self.space.dim
        offsets = boundary_points(self.shape, rng, count)
        radii = rng.uniform(size=count) ** (1.0 / dim)
        radii[: count // 4] = 1.0
        points = self.center + radii[:, None] * offsets
        residuals = data - points @ self.observe.T - self.offset
        misfits = np.einsum(
            "ij,ij->i", residuals, np.linalg.solve(self.error, residuals.T).T
        )
        return points[misfits <= 1.0]


SHAPES = [(2, 1), (2, 2), (3, 2)]


# --------------------------------------------------------------------- #
#                                Containment                             #
# --------------------------------------------------------------------- #


def escapes(result, states):
    """The first set of a result the true state is outside of, or None."""
    for index, state in enumerate(states):
        for name, sets in (
            ("forecast", result.forecasts),
            ("analysis", result.analyses),
        ):
            if (
                index < len(sets)
                and sets[index].mahalanobis_squared(state) > 1.0 + ROUNDING
            ):
                return name, index
    return None


class TestTheTruthIsInEverySet:
    """The one claim, over records within the bounds, and its failure
    outside them."""

    KINDS = ("inside",) * 3 + ("boundary",) * 3 + ("corner+", "corner-")

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_within_the_bounds(self, setting, criterion):
        rng = np.random.default_rng(7)
        membership = setting.filter(criterion=criterion)
        for kind in self.KINDS:
            states, data = setting.record(rng, kind)
            result = membership(data)
            assert len(result.analyses) == len(setting.times)
            assert result.converged
            assert escapes(result, states) is None, kind

    @pytest.mark.slow
    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_within_the_bounds_over_many_records(self, setting, criterion):
        rng = np.random.default_rng(8)
        membership = setting.filter(criterion=criterion)
        for index in range(150):
            states, data = setting.record(rng, ("inside", "boundary")[index % 2])
            assert escapes(membership(data), states) is None, index

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_a_corner_ends_on_the_edge_of_what_the_bounds_allow(
        self, setting, criterion
    ):
        """With error sets too wide to cut anything, the sets are the
        forecasts alone, and the corner record ends at the furthest state
        the bounds allow in its direction: the last set reaches it and
        does not stop short."""
        wide = [
            ellipsoid(setting.data_space, 1e8 * shape, center)
            for shape, center in zip(setting.error_shapes, setting.error_centers)
        ]
        membership = SetMembershipFilter(
            setting.problem_with(wide), setting.prior, criterion=criterion
        )
        states, data = setting.record(np.random.default_rng(9), "corner+")
        result = membership(data)
        assert escapes(result, states) is None
        np.testing.assert_allclose(result.weights, 1.0, rtol=1e-9)

    def test_an_error_beyond_its_bound_by_a_little_loses_the_truth(self, setting):
        """The control. Every error twice as far out as its bound, and the
        record taken one observation at a time until something happens. In
        every record something does: the guarantee does not outlive its
        premise. What happens first is nearly always that the true state
        is outside a set the filter returned, with nothing said, because
        the data still meet the forecast set; a refusal comes first only
        now and then."""
        rng = np.random.default_rng(10)
        membership = setting.filter()
        events = []
        for _ in range(8):
            states, data = setting.record(rng, "boundary", error_factor=2.0)
            state, event = membership.start(), None
            for truth, datum in zip(states, data):
                try:
                    analysis = state.analyze(datum)
                except InconsistentDataError:
                    event = "refused"
                    break
                if analysis.mahalanobis_squared(truth) > 1.0 + ROUNDING:
                    event = "escaped"
                    break
            events.append(event)
        assert None not in events
        assert events.count("escaped") >= 6

    def test_an_error_far_beyond_its_bound_is_refused(self, setting):
        """One error thirty times as far out as its bound: no state of the
        forecast set can have produced the data, and the filter says so at
        that observation."""
        rng = np.random.default_rng(11)
        membership = setting.filter()
        for _ in range(8):
            _, data = setting.record(rng, "boundary", error_factor=30.0, only=2)
            with pytest.raises(InconsistentDataError) as refusal:
                membership(data)
            assert refusal.value.index == 2


# --------------------------------------------------------------------- #
#                                The forecast                            #
# --------------------------------------------------------------------- #


class TestTheForecast:
    def test_with_no_input_it_is_the_image(self, setting):
        """No input set and no observations: every set is the image of the
        prior under the propagator, and points of the prior's boundary land
        on its boundary."""
        problem = AssimilationProblem(setting.system, [], start=setting.start)
        membership = SetMembershipFilter(problem, setting.prior)
        times = (0.5, 1.7, 4.0)
        result = membership([], output_times=times)
        assert result.times == () and result.analyses == ()
        offsets = boundary_points(setting.prior_shape, np.random.default_rng(1), 200)
        for time, forecast in zip(times, result.outputs):
            flow = setting.flow(time - setting.start)
            assert_close(forecast.center, flow @ setting.prior_center, 1e-12)
            assert_close(shape_of(forecast), flow @ setting.prior_shape @ flow.T, 1e-11)
            for offset in offsets:
                point = flow @ (setting.prior_center + offset)
                assert forecast.mahalanobis_squared(point) == pytest.approx(
                    1.0, rel=1e-10
                )

    def summands(self, setting, time):
        flow = setting.flow(time - setting.start)
        first = flow @ setting.prior_shape @ flow.T
        second = setting.enter @ setting.input_shape @ setting.enter.T
        center = flow @ setting.prior_center + setting.enter @ setting.input_center
        return flow, first, second, center

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_it_contains_every_sum_of_points(self, setting, criterion):
        """Sums of a point of the image and a point of the input's image,
        both on their boundaries: at random, and the pairs furthest out
        along a common direction, which are the boundary of the sum."""
        time = 1.1
        forecast = setting.filter(criterion=criterion).start().forecast(time)
        flow, first, second, center = self.summands(setting, time)
        rng = np.random.default_rng(2)
        states = boundary_points(setting.prior_shape, rng, 300) @ flow.T
        inputs = boundary_points(setting.input_shape, rng, 300) @ setting.enter.T
        extreme = [
            furthest(first, direction) + furthest(second, direction)
            for direction in rng.standard_normal((300, 3))
        ]
        worst = max(
            forecast.mahalanobis_squared(center + offset)
            for offset in [*(states + inputs), *extreme]
        )
        assert worst <= 1.0 + 1e-12
        # It touches the sum: among three hundred directions one comes
        # within a thousandth of the boundary. And it is not the sum: in
        # others its boundary is beyond every pair of points.
        assert worst > 1.0 - 1e-3
        shape = shape_of(forecast)
        beyond = [
            np.sqrt(direction @ shape @ direction)
            - np.sqrt(direction @ first @ direction)
            - np.sqrt(direction @ second @ direction)
            for direction in rng.standard_normal((300, 3))
        ]
        assert min(beyond) >= -1e-12 * np.sqrt(np.trace(shape))
        assert max(beyond) > 1e-3 * np.sqrt(np.trace(shape))

    def test_the_trace_criterion_against_its_closed_form(self, setting):
        """The smallest trace over the family is ``(sqrt(tr A) + sqrt(tr
        B))^2``, the traces those of the operators, and the ellipsoid
        touches the sum where the two summands' widths are in that ratio."""
        time = 1.1
        forecast = setting.filter(criterion="trace").start().forecast(time)
        _, first, second, center = self.summands(setting, time)
        space = setting.space
        traces = metric_trace(space, first), metric_trace(space, second)
        ratio = np.sqrt(traces[0] / traces[1])
        shape = shape_of(forecast)
        assert_close(shape, (1 + 1 / ratio) * first + (1 + ratio) * second, 1e-11)
        assert metric_trace(space, shape) == pytest.approx(
            (np.sqrt(traces[0]) + np.sqrt(traces[1])) ** 2, rel=1e-11
        )
        assert_close(forecast.center, center, 1e-12)

        # A direction in which the summands' squared widths are in the
        # ratio of the traces: between the two ends of the pencil's range.
        _, vectors = eigh(second, first)

        def defect(mix):
            direction = (1 - mix) * vectors[:, 0] + mix * vectors[:, -1]
            return (
                direction @ second @ direction * traces[0]
                - direction @ first @ direction * traces[1]
            )

        mix = brentq(defect, 0.0, 1.0, xtol=1e-15, rtol=1e-15)
        direction = (1 - mix) * vectors[:, 0] + mix * vectors[:, -1]
        reach = np.sqrt(direction @ first @ direction) + np.sqrt(
            direction @ second @ direction
        )
        vector = np.linalg.solve(setting.gram, direction)
        found = forecast.support_function()(vector) - direction @ center
        assert found == pytest.approx(reach, rel=1e-9)
        # And in another it stands off the sum.
        other = vectors[:, -1]
        apart = (
            np.sqrt(other @ shape @ other)
            - np.sqrt(other @ first @ other)
            - np.sqrt(other @ second @ other)
        )
        assert apart > 1e-3 * np.sqrt(other @ shape @ other)

    def test_the_volume_criterion_against_a_scan(self, setting):
        """The smallest volume over the family, by a scan over its
        parameter; and smaller than the trace criterion's."""
        time = 1.1
        state = setting.filter(criterion="volume").start()
        forecast = state.forecast(time)
        _, first, second, _ = self.summands(setting, time)
        scan = min(
            log_volume((1 + 1 / p) * first + (1 + p) * second)
            for p in np.exp(np.linspace(-8.0, 8.0, 16001))
        )
        found = log_volume(shape_of(forecast))
        assert scan - 1e-5 <= found <= scan + 1e-9
        by_trace = setting.filter(criterion="trace").start().forecast(time)
        assert found < log_volume(shape_of(by_trace)) - 1e-4
        assert metric_trace(setting.space, shape_of(by_trace)) < metric_trace(
            setting.space, shape_of(forecast)
        ) * (1 - 1e-4)

    def test_a_known_input_moves_the_image(self, setting):
        """An input set of no radius is a known input: the image, moved."""
        known = Ball(setting.input_space, radius=0.0, center=setting.input_center)
        problem = setting.problem_with(setting.error_sets, process_error=known)
        forecast = SetMembershipFilter(problem, setting.prior).start().forecast(1.1)
        flow, first, _, center = self.summands(setting, 1.1)
        assert_close(forecast.center, center, 1e-12)
        assert_close(shape_of(forecast), first, 1e-11)

    def test_an_input_added_to_the_state(self, setting):
        """A plain system given a set on its own state space: the input is
        added as it is."""
        added = 0.07 * spd_matrix(np.random.default_rng(3), 3, shift=1.0)
        problem = AssimilationProblem(
            setting.system,
            [],
            process_error=ellipsoid(setting.space, added),
            start=setting.start,
        )
        forecast = SetMembershipFilter(problem, setting.prior).start().forecast(1.1)
        _, first, _, _ = self.summands(setting, 1.1)
        space = setting.space
        ratio = np.sqrt(metric_trace(space, first) / metric_trace(space, added))
        assert_close(
            shape_of(forecast), (1 + 1 / ratio) * first + (1 + ratio) * added, 1e-11
        )

    def test_an_evolution_given_whole(self, setting):
        """A driven system that is not the additive class, its evolution a
        linear operator on the pair: the same forecast."""
        enter = operator(setting.input_space, setting.space, setting.enter)
        whole = DrivenSystem(
            setting.space,
            input_space=setting.input_space,
            evolution=lambda t, s: RowOperator([setting.propagator(t - s), enter]),
        )
        problem = setting.problem_with(setting.error_sets, system=whole)
        found = SetMembershipFilter(problem, setting.prior).start().forecast(1.1)
        expected = setting.filter().start().forecast(1.1)
        assert_close(shape_of(found), shape_of(expected), 1e-12)
        assert_close(found.center, expected.center, 1e-12)

    def test_what_a_forecast_costs(self, setting):
        """The propagator and its adjoint once for each dimension of the
        state, and the propagator once more for the center."""
        counts = {"forward": 0, "adjoint": 0}

        def counted(duration):
            inner = setting.propagator(duration)

            def value(x):
                counts["forward"] += 1
                return inner(x)

            def adjoint(y):
                counts["adjoint"] += 1
                return inner.adjoint(y)

            return LinearOperator.from_callables(
                setting.space, setting.space, value, adjoint=adjoint
            )

        system = AdditiveDrivenSystem(
            LinearAutonomousSystem(setting.space, propagator=counted),
            input_operator=operator(setting.input_space, setting.space, setting.enter),
        )
        problem = setting.problem_with(setting.error_sets, system=system)
        state = SetMembershipFilter(problem, setting.prior).start()
        counts.update(forward=0, adjoint=0)
        state.forecast(1.1)
        assert counts == {"forward": 4, "adjoint": 3}


# --------------------------------------------------------------------- #
#                                The analysis                            #
# --------------------------------------------------------------------- #


@pytest.fixture(
    scope="module", params=SHAPES, ids=lambda shape: f"{shape[0]}x{shape[1]}"
)
def one(request):
    return One(*request.param)


class TestTheAnalysis:
    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_it_contains_the_intersection(self, one, criterion):
        data = one.datum(0.6, 0.5)
        analysis = one.analyze(data, criterion=criterion).analyses[0]
        points = one.intersection(data, np.random.default_rng(4), 6000)
        assert len(points) > 100
        assert max(analysis.mahalanobis_squared(point) for point in points) <= (
            1.0 + ROUNDING
        )

    def test_every_weight_bounds_the_intersection(self, one):
        """What the docstring rests the enclosure on: the ellipsoid of any
        weight contains the intersection, converged or not."""
        data = one.datum(0.6, 0.5)
        points = one.intersection(data, np.random.default_rng(4), 6000)
        for theta in (0.02, 0.3, 0.7, 0.98):
            center, shape, budget = one.weighted(theta, data)
            assert budget > 0.0
            assert max(level(center, shape, point) for point in points) <= 1 + 1e-12

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_it_is_the_family_member_at_its_weight(self, one, criterion):
        data = one.datum(0.6, 0.5)
        result = one.analyze(data, criterion=criterion)
        (theta,) = result.weights
        assert 0.0 < theta < 1.0
        center, shape, _ = one.weighted(theta, data)
        assert_close(result.analyses[0].center, center, 1e-9)
        assert_close(shape_of(result.analyses[0]), shape, 1e-9)

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_it_is_the_smallest_of_its_family(self, one, criterion):
        """A scan over the weight, each member from its definition: the
        size found is the smallest to a part in a thousand."""
        data = one.datum(0.6, 0.5)
        found = size(
            one.space,
            shape_of(one.analyze(data, criterion=criterion).analyses[0]),
            criterion,
        )
        sizes = []
        for log_odds in np.linspace(-25.0, 25.0, 20001):
            theta = 1.0 / (1.0 + np.exp(-log_odds))
            if not 0.0 < theta < 1.0:
                continue
            _, shape, budget = one.weighted(theta, data)
            if budget > 0.0:
                sizes.append(size(one.space, shape, criterion))
        scan = min(sizes)
        if criterion == "trace":
            assert scan * (1 - 1e-5) <= found <= scan * (1 + 1e-3)
        else:
            # Half the log-determinant: a part in a thousand of the volume.
            assert scan - 1e-5 <= found <= scan + 1e-3

    def test_the_center_moves_as_a_kalman_update(self, one):
        """With covariances ``S / theta`` and ``R / (1 - theta)`` the
        center is the Kalman analysis of the forecast's center, and the
        shape the Kalman covariance scaled by one less the weighted size of
        the innovation."""
        data = one.datum(0.6, 0.5)
        result = one.analyze(data)
        (theta,) = result.weights
        forecast, error = one.shape / theta, one.error / (1.0 - theta)
        innovation_shape = one.observe @ forecast @ one.observe.T + error
        gain = forecast @ one.observe.T @ np.linalg.inv(innovation_shape)
        innovation = data - one.observe @ one.center - one.offset
        used = innovation @ np.linalg.solve(innovation_shape, innovation)
        assert 0.0 < used < 1.0
        analysis = result.analyses[0]
        assert_close(analysis.center, one.center + gain @ innovation, 1e-9)
        assert_close(
            shape_of(analysis),
            (1.0 - used) * (forecast - gain @ one.observe @ forecast),
            1e-9,
        )

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_data_near_the_edge_leave_a_smaller_set(self, one, criterion):
        """Unlike a covariance, the set depends on the data: those that
        agree with the forecast's center leave more than those nearly
        beyond what the bounds allow."""
        middle = one.analyze(one.edge(-1.0)[0], criterion=criterion)
        edge = one.analyze(one.edge(-0.1)[0], criterion=criterion)
        assert middle.levels[0] == 0.0
        assert 0.5 < edge.levels[0] < 1.0
        for measure in (metric_trace, lambda space, shape: np.exp(log_volume(shape))):
            assert measure(one.space, shape_of(edge.analyses[0])) < 0.5 * measure(
                one.space, shape_of(middle.analyses[0])
            )

    def test_the_level_reported(self, one):
        """The smallest value of the forecast's level function over the
        states that fit the data. The minimizer of that level plus a
        multiple of the misfit is one linear solve, its misfit falls as
        the multiple grows, and the multiple at which it is one gives the
        constrained minimum."""
        data, _ = one.edge(-0.3)
        found = one.analyze(data).levels[0]
        weight = np.linalg.solve(one.error, one.observe)
        shifted = data - one.observe @ one.center - one.offset

        def fitted(log_multiple):
            multiple = np.exp(log_multiple)
            normal = np.linalg.inv(one.shape) + multiple * one.observe.T @ weight
            move = np.linalg.solve(normal, multiple * weight.T @ shifted)
            residual = shifted - one.observe @ move
            return move, residual @ np.linalg.solve(one.error, residual)

        root = brentq(lambda x: fitted(x)[1] - 1.0, -30.0, 30.0, xtol=1e-13)
        move, _ = fitted(root)
        expected = move @ np.linalg.solve(one.shape, move)
        assert 0.2 < expected < 1.0
        assert found == pytest.approx(expected, rel=1e-5)

    def test_what_an_analysis_reports(self, one):
        result = one.analyze(one.datum(0.6, 0.5))
        assert isinstance(result, SetMembershipResult)
        (report,) = result.analysis_results
        assert isinstance(report, EllipsoidResult)
        assert report.algorithm == "s_procedure" and report.criterion == "trace"
        assert report.ellipsoid is result.analyses[0]
        assert "checked against the support" in report.message
        assert 5 <= report.evaluations <= 40
        assert result.converged is True
        assert isinstance(result.analyses[0], Ellipsoid)
        assert result.analyses[0].covariance is not None
        assert "1 observation times" in repr(result)

    def test_another_solver(self, one):
        """The knob reaches the solves: a solver that counts the families
        it is handed is handed them, and conjugate gradients on the
        weighted family give the same set."""
        data = one.datum(0.6, 0.5)
        default = one.analyze(data).analyses[0]

        class Counting(SpectralFamilySolver):
            families = 0

            def for_family(self, base, shift):
                Counting.families += 1
                return super().for_family(base, shift)

        counted = one.analyze(data, solver=Counting(rtol=0.0)).analyses[0]
        assert Counting.families > 0
        assert same_set(counted, default)
        iterative = one.analyze(data, solver=CGSolver(rtol=1e-12)).analyses[0]
        assert_close(shape_of(iterative), shape_of(default), 1e-6)
        assert_close(iterative.center, default.center, 1e-6)


# --------------------------------------------------------------------- #
#                                   Units                                #
# --------------------------------------------------------------------- #


class TestUnits:
    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_other_units_the_same_sets(self, setting, criterion):
        """Each component of the state, the input and the data in a unit
        of its own, the inner products carried along: the same sets."""
        other = Bounded(
            state_units=(1e3, 1e-2, 7.0),
            input_units=(0.2, 5e2),
            data_units=(3e-3, 40.0),
        )
        units = other.state_units
        for kind in ("inside", "boundary"):
            _, data = setting.record(np.random.default_rng(12), kind)
            _, moved = other.record(np.random.default_rng(12), kind)
            assert_close(moved[0], other.data_units * data[0], 1e-9)
            first = setting.filter(criterion=criterion)(data)
            second = other.filter(criterion=criterion)(moved)
            np.testing.assert_allclose(second.levels, first.levels, rtol=1e-6)
            np.testing.assert_allclose(second.weights, first.weights, rtol=1e-6)
            for name in ("forecasts", "analyses"):
                for here, there in zip(getattr(first, name), getattr(second, name)):
                    assert_close(there.center / units, here.center, 1e-6)
                    assert_close(
                        shape_of(there) / np.outer(units, units), shape_of(here), 1e-6
                    )

    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize("scale", [1e-6, 1e5])
    def test_a_change_of_scale_scales_the_sets(self, setting, criterion, scale):
        """Every length multiplied by one factor: the sets by the same,
        and the levels and the weights, which have no units, unchanged."""
        other = Bounded(scale=scale)
        _, data = setting.record(np.random.default_rng(13), "inside")
        _, moved = other.record(np.random.default_rng(13), "inside")
        first = setting.filter(criterion=criterion)(data)
        second = other.filter(criterion=criterion)(moved)
        np.testing.assert_allclose(second.levels, first.levels, rtol=1e-6)
        np.testing.assert_allclose(second.weights, first.weights, rtol=1e-6)
        for here, there in zip(first.analyses, second.analyses):
            assert_close(there.center / scale, here.center, 1e-6)
            assert_close(shape_of(there) / scale**2, shape_of(here), 1e-6)

    def test_the_volume_does_not_depend_on_the_inner_product(self, setting):
        """The same components under another inner product on the state
        space: the volume criterion's sets have the same volume, to the
        accuracy of the weight; the trace criterion's are other sets."""
        gram = spd_matrix(np.random.default_rng(14), 3, shift=0.3)
        other = Bounded()
        other.space = DenseMetricSpace(gram)
        other.gram = gram
        other.system = LinearAutonomousSystem(other.space, propagator=other.propagator)
        other.driven = AdditiveDrivenSystem(
            other.system,
            input_operator=operator(other.input_space, other.space, other.enter),
        )
        other.prior = ellipsoid(other.space, other.prior_shape, other.prior_center)
        other.problem = other.problem_with(other.error_sets)
        _, data = setting.record(np.random.default_rng(15), "inside")
        volumes = {}
        for criterion in CRITERIA:
            first = setting.filter(criterion=criterion)(data)
            second = other.filter(criterion=criterion)(data)
            volumes[criterion] = [
                log_volume(shape_of(there)) - log_volume(shape_of(here))
                for here, there in zip(first.analyses, second.analyses)
            ]
        assert max(np.abs(volumes["volume"])) < 2e-3
        assert max(np.abs(volumes["trace"])) > 2e-2


# --------------------------------------------------------------------- #
#                                   Limits                               #
# --------------------------------------------------------------------- #


class TestLimits:
    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize("width", [30.0, 1e4])
    def test_an_error_set_that_cuts_nothing(self, criterion, width):
        """Every state of the forecast set predicts the data within the
        error set: the analysis is the forecast, to rounding, at a weight
        of one."""
        one = One(3, 2, error_scale=width)
        data = one.datum(0.5, 0.1)
        result = one.analyze(data, criterion=criterion)
        assert result.weights[0] == pytest.approx(1.0, rel=1e-9)
        assert result.levels[0] == 0.0
        assert_close(result.analyses[0].center, one.center, 1e-9)
        assert_close(shape_of(result.analyses[0]), one.shape, 1e-9)

    @staticmethod
    def allowed(one, result):
        """What the analysis allows of the data, against the error set:
        the eigenvalues of ``H S H^T R^-1``, one where the two agree."""
        shape = shape_of(result.analyses[0])
        return np.sort(
            np.linalg.eigvals(
                one.observe @ shape @ one.observe.T @ np.linalg.inv(one.error)
            ).real
        )

    def accurate(self, state_dim, data_dim, criterion, error_scale):
        one = One(state_dim, data_dim, error_scale=error_scale)
        return self.allowed(one, one.analyze(one.datum(0.2, 0.3), criterion=criterion))

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_accurate_data_of_the_whole_state(self, criterion):
        """As many data as state variables: the set closes onto the error
        set under either criterion."""
        np.testing.assert_allclose(self.accurate(3, 3, criterion, 1e-3), 1.0, rtol=1e-2)

    def test_accurate_data_of_part_of_the_state_by_volume(self):
        """Two data of three variables: what is allowed of the data is the
        error set widened by ``sqrt(3 / 2)``."""
        np.testing.assert_allclose(self.accurate(3, 2, "volume", 1e-3), 1.5, rtol=1e-2)

    def test_accurate_data_of_part_of_the_state_by_trace(self):
        """The trace criterion does not close onto the error set: what it
        allows of the data narrows as the square root of the error's
        width, so against the error set it widens as the error shrinks."""
        coarse = self.accurate(3, 2, "trace", 1e-2)
        fine = self.accurate(3, 2, "trace", 1e-5)
        assert coarse.min() > 10.0
        # The squared width allowed, over the error's squared: as one over
        # the error's width, a thousandfold here.
        exponents = np.log(fine / coarse) / np.log(1000.0)
        np.testing.assert_allclose(exponents, 1.0, rtol=0.05)


# --------------------------------------------------------------------- #
#                            Inconsistent data                           #
# --------------------------------------------------------------------- #


class TestInconsistentData:
    def test_refused_at_the_observation_and_the_run_left_there(self, setting):
        states, data = setting.record(np.random.default_rng(16), "inside")
        wrong = [datum.copy() for datum in data]
        wrong[3] = wrong[3] + 40.0 * np.sqrt(np.diag(setting.error_shapes[3]))
        membership = setting.filter()
        with pytest.raises(InconsistentDataError, match="Observation 3, at time 2.4"):
            membership(wrong)

        state = membership.start()
        for datum in wrong[:3]:
            state.analyze(datum)
        before = state.ellipsoid
        with pytest.raises(InconsistentDataError) as refusal:
            state.analyze(wrong[3])
        error = refusal.value
        assert isinstance(error, ValueError)
        assert (error.index, error.time) == (3, setting.times[3])
        assert error.level > 1.0
        assert "initial set, an input set or an error set" in str(error)
        # Nothing was assimilated, and the right data still are.
        assert state.count == 3 and state.time == setting.times[2]
        assert state.ellipsoid is before
        analysis = state.analyze(data[3])
        assert analysis.mahalanobis_squared(states[3]) <= 1.0 + ROUNDING

    def test_data_no_state_at_all_predicts(self):
        """Two readings of one quantity that differ by more than their
        errors allow: no state fits, inside the forecast set or out."""
        space, data_space = make_dense_metric_space(3), EuclideanSpace(2)
        observe = np.array([[1.0, 0.5, -0.2], [1.0, 0.5, -0.2]])
        problem = AssimilationProblem(
            still(space),
            [
                (
                    0.0,
                    LinearForwardProblem(
                        operator(space, data_space, observe),
                        error=Ball(data_space, radius=0.1),
                    ),
                )
            ],
        )
        membership = SetMembershipFilter(problem, Ball(space, radius=2.0))
        assert membership([np.array([0.3, 0.35])]).levels[0] < 1.0
        with pytest.raises(InconsistentDataError) as refusal:
            membership([np.array([0.3, 0.9])])
        assert refusal.value.level == np.inf

    def test_data_no_state_predicts_once_the_errors_center_is_taken_off(self):
        """The same two readings with an error set about a center of its
        own: which data no state can have produced moves with it."""
        space, data_space = make_dense_metric_space(3), EuclideanSpace(2)
        observe = np.array([[1.0, 0.5, -0.2], [1.0, 0.5, -0.2]])
        error = Ball(data_space, radius=0.1, center=np.array([0.0, 0.55]))
        problem = AssimilationProblem(
            still(space),
            [
                (
                    0.0,
                    LinearForwardProblem(
                        operator(space, data_space, observe), error=error
                    ),
                )
            ],
        )
        membership = SetMembershipFilter(problem, Ball(space, radius=2.0))
        assert membership([np.array([0.3, 0.9])]).levels[0] < 1.0
        with pytest.raises(InconsistentDataError) as refusal:
            membership([np.array([0.3, 0.35])])
        assert refusal.value.level == np.inf

    def touching(self, gap):
        """Data for which the forecast set and the states that fit them
        touch at one state, moved apart by a fraction *gap* of the
        distance between their centers; and that state."""
        one = One(3, 2)
        return (one, *one.edge(gap, direction=(0.6, -0.8)))

    def test_sets_that_overlap_a_little(self):
        one, data, contact = self.touching(-1e-4)
        result = one.analyze(data)
        assert 0.99 < result.levels[0] < 1.0
        assert result.analyses[0].mahalanobis_squared(contact) <= 1.0 + ROUNDING

    def test_sets_that_miss_by_a_little(self):
        one, data, _ = self.touching(1e-4)
        with pytest.raises(InconsistentDataError) as refusal:
            one.analyze(data)
        assert 1.0 < refusal.value.level < 1.01

    @pytest.mark.parametrize("seed", [5, 6, 7])
    @pytest.mark.parametrize("gap", [-1e-9, 0.0, 1e-9])
    def test_sets_that_touch(self, gap, seed):
        """Within the tolerance of the decision any of three answers is
        given, and each is what the docstring says it is: a refusal as
        inconsistent at a level of one; a refusal by name that is not
        called inconsistent data; or an ellipsoid, small beside the
        forecast set, that holds the state the two sets share."""
        one = One(3 if seed == 5 else 2, 2 if seed != 7 else 1, seed=seed)
        direction = (0.6, -0.8)[: one.data_space.dim]
        data, contact = one.edge(gap, direction=direction)
        try:
            result = one.analyze(data)
        except InconsistentDataError as refusal:
            assert refusal.level == pytest.approx(1.0, rel=1e-5)
            return
        except ValueError as refusal:
            assert "observation 0, at time 0, could not bound" in str(refusal)
            return
        assert result.levels[0] == pytest.approx(1.0, rel=1e-5)
        analysis = result.analyses[0]
        assert metric_trace(one.space, shape_of(analysis)) < 1e-5 * metric_trace(
            one.space, one.shape
        )
        if gap < 0.0:
            # The state both sets hold, a hair inside each.
            inside = one.center + (1.0 + gap) * (contact - one.center)
            assert exact_level(one.prior, inside) <= 1
            assert exact_misfit_level(one.error_set(), one.observe, data, inside) <= 1
            assert exact_level(analysis, inside) <= 1

    def test_a_miss_the_search_resolves_is_refused(self):
        """A part in a million beyond touching: inconsistent, and said so
        at a level that far above one."""
        one, data, _ = self.touching(1e-6)
        with pytest.raises(InconsistentDataError) as refusal:
            one.analyze(data)
        assert 1.0 + 1e-7 < refusal.value.level < 1.0 + 1e-4

    def test_a_search_that_finds_no_state_where_one_fits(self, monkeypatch):
        """Data a state within the bounds produced, and a search that
        reports that no state fits, as it can where the error set is many
        orders narrower than the forecast set: whether it does there depends
        on the rounding of the machine, so the report is put in its place.
        A state fits; the refusal says the question was not decided, not
        that the data contradict the bounds."""
        from types import SimpleNamespace

        from pygeoinf.geometry.feasible import FeasiblePropertySet

        def nowhere(self, *, via=None):
            return SimpleNamespace(level=float("inf"))

        monkeypatch.setattr(FeasiblePropertySet, "feasibility_result", nowhere)
        one = One(2, 1, seed=6)
        with pytest.raises(
            ValueError, match="could not be decided.*one\\s+exists"
        ) as refusal:
            one.analyze(one.datum(0.2, 0.3))
        assert not isinstance(refusal.value, InconsistentDataError)

    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_an_error_set_twelve_orders_narrower_than_the_forecast_set(self):
        """Data a state within the bounds produced. The analysis bounds the
        states that fit, or refuses by name and not as inconsistent data:
        which, under this strain, depends on the rounding of the machine."""
        one = One(2, 1, seed=6, error_scale=1e-12)
        data = one.datum(0.2, 0.3)
        try:
            result = one.analyze(data)
        except InconsistentDataError:
            raise
        except ValueError as refusal:
            assert "could not be decided" in str(refusal) or "could not bound" in str(
                refusal
            )
            return
        assert result.levels[0] <= 1.0 + ROUNDING

    def test_data_too_large_for_their_rounding_to_tell(self):
        """Two readings of one quantity that agree to all sixteen digits,
        at a size beside which the error set is nothing: whether they
        differ by more than their errors allow is below the rounding of
        the readings, and the refusal is of the question, not of the
        data."""
        space, data_space = make_dense_metric_space(3), EuclideanSpace(2)
        observe = np.array([[1.0, 0.5, -0.2], [1.0, 0.5, -0.2]])
        problem = AssimilationProblem(
            still(space),
            [
                (
                    0.0,
                    LinearForwardProblem(
                        operator(space, data_space, observe),
                        error=Ball(data_space, radius=1e-3),
                    ),
                )
            ],
        )
        membership = SetMembershipFilter(problem, Ball(space, radius=1e20))
        apart = np.array([1e18, 1e18 * (1.0 + 4.0 * np.finfo(float).eps)])
        with pytest.raises(
            ValueError, match="could not be decided.*cannot tell.*known to"
        ) as refusal:
            membership([apart])
        assert not isinstance(refusal.value, InconsistentDataError)

    def test_sets_the_analysis_finds_apart_are_inconsistent(self, monkeypatch):
        """The search takes the sets as meeting, and the analysis's own
        inequality has no state satisfy it: the data are refused as
        inconsistent, as if the search had said so."""
        from pygeoinf.geometry.feasible import SProcedure, _NoCommonModel

        one, data, _ = self.touching(-1e-3)

        def none(self, *args):
            raise _NoCommonModel("No model satisfies both constraints.")

        monkeypatch.setattr(SProcedure, "_enclosing_budget", none)
        with pytest.raises(InconsistentDataError) as refusal:
            one.analyze(data)
        assert refusal.value.index == 0 and 0.99 < refusal.value.level < 1.0

    def test_a_refusal_copies_and_pickles(self):
        refusal = InconsistentDataError(3, 1.5, 1.25)
        for other in (copy.copy(refusal), pickle.loads(pickle.dumps(refusal))):
            assert type(other) is InconsistentDataError
            assert (other.index, other.time, other.level) == (3, 1.5, 1.25)
            assert str(other) == str(refusal)


# --------------------------------------------------------------------- #
#                       Stepping, outputs and times                      #
# --------------------------------------------------------------------- #


def same_set(first, second):
    return np.array_equal(shape_of(first), shape_of(second)) and np.array_equal(
        first.center, second.center
    )


def holds_closely(held, given):
    """The set as the filter holds it against the set it was given: the
    same center, and a shape that is the given one widened by the allowance
    for its own rounding, and by no more than that."""
    if not np.array_equal(held.center, given.center):
        return False
    ratio = shape_of(held) / shape_of(given)
    return bool(np.all(ratio >= 1.0 - 1e-13) and np.all(ratio <= 1.0 + 1e-11))


class TestTheOnlineInterface:
    @pytest.fixture(scope="class")
    def run(self, setting):
        states, data = setting.record(np.random.default_rng(17), "inside")
        return states, data, setting.filter()(data)

    def test_it_is_a_sibling_of_a_filter(self, setting):
        membership = setting.filter()
        assert not isinstance(membership, Filter)
        assert membership.problem is setting.problem
        assert membership.prior is setting.prior
        assert membership.criterion == "trace" and membership.n_jobs is None
        assert "criterion='trace'" in repr(membership)

    def test_stepping_by_hand(self, setting, run):
        _, data, result = run
        state = setting.filter().start()
        assert isinstance(state, SetMembershipState)
        assert state.time == setting.start and state.count == 0
        # The prior as the filter holds it: the same set, about a center
        # of its own.
        assert holds_closely(state.ellipsoid, setting.prior)
        assert state.ellipsoid.center is not setting.prior.center
        assert state.forecast(state.time) is state.ellipsoid
        for index, datum in enumerate(data):
            assert state.next_time == setting.times[index]
            ahead = state.forecast(state.next_time)
            analysis = state.analyze(datum)
            assert state.ellipsoid is analysis
            assert state.time == setting.times[index] and state.count == index + 1
            assert same_set(ahead, result.forecasts[index])
            assert same_set(analysis, result.analyses[index])
        assert state.next_time is None
        stepped = state.result()
        assert stepped.times == result.times == setting.times
        assert stepped.levels == result.levels
        assert stepped.weights == result.weights
        assert "5 observations assimilated" in repr(state)
        with pytest.raises(ValueError, match="no next one"):
            state.analyze(data[-1])

    def test_a_forecast_asked_for_is_the_one_assimilated(self, setting, run):
        _, data, _ = run
        state = setting.filter().start()
        ahead = state.forecast(state.next_time)
        state.analyze(data[0])
        assert state.result().forecasts[0] is ahead

    def test_the_first_few_data(self, setting, run):
        _, data, result = run
        part = setting.filter()(data[:2])
        assert part.times == setting.times[:2]
        assert same_set(part.analyses[-1], result.analyses[1])

    def test_output_times_do_not_change_the_run(self, setting, run):
        _, data, result = run
        times = (9.0, 0.2, 1.3, 0.35, 2.45, 2.5)
        other = setting.filter()(data, output_times=times)
        assert other.output_times == times
        assert result.output_times == () and result.outputs == ()
        for name in ("forecasts", "analyses"):
            for here, there in zip(getattr(result, name), getattr(other, name)):
                assert same_set(here, there)
        assert other.levels == result.levels and other.weights == result.weights
        # At an observation time the analysis; before the first, a
        # forecast from the prior; between two, from the analysis before.
        assert holds_closely(other.outputs[1], setting.prior)
        assert other.outputs[2] is other.analyses[1]
        assert other.outputs[5] is other.analyses[4]
        state = setting.filter().start()
        assert same_set(other.outputs[3], state.forecast(0.35))
        for datum in data[:4]:
            state.analyze(datum)
        assert same_set(other.outputs[4], state.forecast(2.45))
        state.analyze(data[4])
        assert same_set(other.outputs[0], state.forecast(9.0))

    def test_the_truth_is_in_an_output_set(self, setting):
        """A forecast to a time between two observations holds the state
        the system passes through there, for an input within its bound
        over each part of the interval."""
        rng = np.random.default_rng(18)
        states, data = setting.record(rng, "boundary")
        state = setting.filter().start()
        state.analyze(data[0])
        between = states[0]
        between = setting.flow(0.4) @ between + setting.enter @ (
            setting.input_center + boundary_points(setting.input_shape, rng, 1)[0]
        )
        assert state.forecast(0.9).mahalanobis_squared(between) <= 1.0 + ROUNDING

    @pytest.mark.parametrize("time", [float("nan"), float("inf"), 0.1])
    def test_a_forecast_refuses_a_time(self, setting, time):
        state = setting.filter().start()
        with pytest.raises(ValueError, match="A forecast runs"):
            state.forecast(time)

    def test_a_forecast_refuses_a_time_before_the_last_data(self, setting, run):
        _, data, _ = run
        state = setting.filter().start()
        state.analyze(data[0])
        with pytest.raises(ValueError, match="runs forward in time"):
            state.forecast(0.4)

    @pytest.mark.parametrize("time", [float("nan"), float("inf"), -float("inf")])
    def test_an_output_time_that_is_not_finite(self, setting, run, time):
        _, data, _ = run
        with pytest.raises(ValueError, match="finite times|precedes the start"):
            setting.filter()(data, output_times=[1.0, time])

    def test_an_output_time_before_the_start(self, setting, run):
        _, data, _ = run
        with pytest.raises(ValueError, match="precedes the start time"):
            setting.filter()(data, output_times=[0.1])

    def test_more_data_than_observations(self, setting, run):
        _, data, _ = run
        with pytest.raises(ValueError, match="5 observations and 6 data"):
            setting.filter()([*data, data[0]])

    def test_an_operator_that_works_in_place(self, setting, run):
        """A propagator that overwrites the vector it is given: no set
        handed out before is moved by it, and the prior is not."""
        _, data, result = run

        def in_place(duration):
            flow = setting.flow(duration)

            def value(x):
                x[:] = flow @ x
                return x

            return LinearOperator.from_callables(
                setting.space,
                setting.space,
                value,
                adjoint=setting.propagator(duration).adjoint,
            )

        system = AdditiveDrivenSystem(
            LinearAutonomousSystem(setting.space, propagator=in_place),
            input_operator=operator(setting.input_space, setting.space, setting.enter),
        )
        problem = setting.problem_with(setting.error_sets, system=system)
        center = setting.prior_center.copy()
        other = SetMembershipFilter(problem, setting.prior)(data)
        assert np.array_equal(setting.prior.center, center)
        for name in ("forecasts", "analyses"):
            for here, there in zip(getattr(result, name), getattr(other, name)):
                assert_close(there.center, here.center, 1e-9)
                assert_close(shape_of(there), shape_of(here), 1e-9)

    def test_n_jobs_changes_nothing(self, setting, run):
        _, data, result = run
        other = setting.filter(n_jobs=2)(data[:2])
        for here, there in zip(result.analyses, other.analyses):
            assert_close(shape_of(there), shape_of(here), 1e-12)
            assert_close(there.center, here.center, 1e-12)


class TestOtherSpaces:
    def test_input_and_data_spaces_with_no_coordinates(self):
        """Only the state space is asked for coordinates: the input and
        the data may be vectors that do no arithmetic."""
        rng = np.random.default_rng(19)
        space = make_dense_metric_space(3)
        gram = space.gram_matrix()
        data_weights, input_weights = np.array([1.0, 2.0]), np.array([0.5, 3.0])
        data_space, input_space = OpaqueSpace(data_weights), OpaqueSpace(input_weights)
        observe, enter = rng.standard_normal((2, 3)), rng.standard_normal((3, 2))
        flow = expm(0.5 * Bounded.generator)
        seen = LinearOperator.from_callables(
            space,
            data_space,
            lambda x: Opaque(observe @ x),
            adjoint=lambda y: np.linalg.solve(
                gram, observe.T @ (data_weights * y.data)
            ),
        )
        entered = LinearOperator.from_callables(
            input_space,
            space,
            lambda w: enter @ w.data,
            adjoint=lambda x: Opaque(enter.T @ (gram @ x) / input_weights),
        )
        system = AdditiveDrivenSystem(
            LinearAutonomousSystem(
                space, propagator=lambda duration: operator(space, space, flow)
            ),
            input_operator=entered,
        )
        problem = AssimilationProblem(
            system,
            [(0.5, LinearForwardProblem(seen, error=Ball(data_space, radius=0.3)))],
            process_error=Ball(input_space, radius=0.2),
        )
        prior = Ball(space, radius=1.0)
        result = SetMembershipFilter(problem, prior)([Opaque(np.array([0.4, -0.1]))])
        # The balls as ellipsoids of components: radius^2 times the inverse
        # of each space's Gram matrix.
        prior_shape = np.linalg.inv(gram)
        input_shape = 0.2**2 * np.diag(1.0 / input_weights)
        error_shape = 0.3**2 * np.diag(1.0 / data_weights)
        first, second = flow @ prior_shape @ flow.T, enter @ input_shape @ enter.T
        ratio = np.sqrt(metric_trace(space, first) / metric_trace(space, second))
        forecast = (1 + 1 / ratio) * first + (1 + ratio) * second
        assert_close(shape_of(result.forecasts[0]), forecast, 1e-11)
        center, shape, _ = weighted(
            result.weights[0],
            np.zeros(3),
            forecast,
            observe,
            np.array([0.4, -0.1]),
            np.zeros(2),
            error_shape,
        )
        assert_close(result.analyses[0].center, center, 1e-9)
        assert_close(shape_of(result.analyses[0]), shape, 1e-9)

    def test_an_observation_at_the_start(self, setting):
        """No interval before the first observation: the prior itself is
        its forecast."""
        one = One(3, 2)
        result = one.analyze(one.datum(0.4, 0.2))
        assert holds_closely(result.forecasts[0], one.prior)


# --------------------------------------------------------------------- #
#                                 Refusals                               #
# --------------------------------------------------------------------- #


class Cubed(Operator):
    """A map that is not linear."""

    def __init__(self, domain, codomain=None):
        super().__init__(domain, domain if codomain is None else codomain)

    def _value(self, x):
        return x[: self.codomain.dim] ** 3


def gaussian(space, scale=1.0):
    return gi.GaussianMeasure.from_covariance_matrix(
        space, scale * np.identity(space.dim), form="galerkin"
    )


class TestWhatIsRefused:
    def test_a_measure_for_the_prior(self, setting):
        with pytest.raises(TypeError, match="The prior is a measure.*KalmanFilter"):
            SetMembershipFilter(setting.problem, gaussian(setting.space))

    def test_a_measure_for_the_process_uncertainty(self, setting):
        problem = setting.problem_with(
            setting.error_sets, process_error=gaussian(setting.input_space)
        )
        with pytest.raises(
            TypeError, match="process uncertainty from 0.2 to 0.5 is a measure.*Kalman"
        ):
            SetMembershipFilter(problem, setting.prior)

    def test_a_measure_for_an_error(self, setting):
        errors = [
            *setting.error_sets[:2],
            gaussian(setting.data_space),
            *setting.error_sets[3:],
        ]
        with pytest.raises(
            TypeError, match="error of observation 2 is a measure.*KalmanFilter"
        ):
            SetMembershipFilter(setting.problem_with(errors), setting.prior)

    def test_a_set_that_is_no_ellipsoid(self, setting):
        def half(space):
            return HalfSpace(space, space.basis_vector(0), offset=1.0)

        with pytest.raises(TypeError, match="The prior is a HalfSpace.*Ball or an"):
            SetMembershipFilter(setting.problem, half(setting.space))
        problem = setting.problem_with(
            setting.error_sets, process_error=half(setting.input_space)
        )
        with pytest.raises(TypeError, match="process uncertainty.*is a HalfSpace"):
            SetMembershipFilter(problem, setting.prior)
        errors = [half(setting.data_space), *setting.error_sets[1:]]
        with pytest.raises(TypeError, match="error of observation 0 is a HalfSpace"):
            SetMembershipFilter(setting.problem_with(errors), setting.prior)

    def test_an_ellipsoid_without_its_covariance(self, setting):
        def bare(subset):
            return Ellipsoid(subset.domain, subset.precision, center=subset.center)

        with pytest.raises(ValueError, match="The prior is an ellipsoid given by"):
            SetMembershipFilter(setting.problem, bare(setting.prior))
        problem = setting.problem_with(
            setting.error_sets, process_error=bare(setting.input_set)
        )
        with pytest.raises(ValueError, match="process uncertainty.*precision alone"):
            SetMembershipFilter(problem, setting.prior)
        errors = [*setting.error_sets[:4], bare(setting.error_sets[4])]
        with pytest.raises(ValueError, match="error of observation 4.*covariance="):
            SetMembershipFilter(setting.problem_with(errors), setting.prior)

    def test_a_prior_on_another_space(self, setting):
        with pytest.raises(ValueError, match="The prior lies on"):
            SetMembershipFilter(setting.problem, Ball(setting.input_space))

    def test_a_prior_that_is_a_point(self, setting):
        with pytest.raises(ValueError, match="The prior is flat"):
            SetMembershipFilter(setting.problem, Ball(setting.space, radius=0.0))

    def test_a_flat_prior(self, setting):
        """An ellipsoid whose covariance has no extent in one direction,
        whatever its precision claims."""
        shape = setting.prior_shape.copy()
        crushed = shape - np.outer(shape[:, 0], shape[:, 0]) / shape[0, 0]
        matrix = (crushed + 1e-15 * shape) @ setting.gram
        flat = Ellipsoid.__new__(Ellipsoid)
        flat.__dict__.update(setting.prior.__dict__)
        flat._covariance = LinearOperator.from_matrix(
            setting.space, setting.space, matrix, form="components", traits=DEFINITE
        )
        with pytest.raises(ValueError, match="The prior is flat.*cannot both"):
            SetMembershipFilter(setting.problem, flat)

    def test_exact_data(self, setting):
        observe = operator(setting.space, setting.data_space, setting.observe[0])
        for error in (None, Ball(setting.data_space, radius=0.0)):
            problem = AssimilationProblem(
                setting.system, [(0.5, LinearForwardProblem(observe, error=error))]
            )
            with pytest.raises(ValueError, match="Observation 0 has no error.*Exact"):
                SetMembershipFilter(problem, setting.prior)

    def test_inputs_with_no_set(self, setting):
        problem = setting.problem_with(setting.error_sets, process_error=None)
        with pytest.raises(ValueError, match="no set for them.*process_error"):
            SetMembershipFilter(problem, setting.prior)

    def test_a_nonlinear_system(self, setting):
        system = DynamicalSystem(
            setting.space, propagator=lambda t, s: Cubed(setting.space)
        )
        problem = AssimilationProblem(system, setting.problem.observations)
        with pytest.raises(TypeError, match="not all of this problem's are linear"):
            SetMembershipFilter(problem, setting.prior)

    def test_a_nonlinear_observation(self, setting):
        observation = ForwardProblem(
            Cubed(setting.space, setting.data_space), error=setting.error_sets[0]
        )
        problem = AssimilationProblem(setting.system, [(0.5, observation)])
        with pytest.raises(TypeError, match="not all of this problem's are linear"):
            SetMembershipFilter(problem, setting.prior)

    def test_a_nonlinear_evolution_to_an_output_time(self, setting):
        """A system that is linear over the intervals of the record and
        not over another: refused where the forecast is asked for."""

        def propagator(t, s):
            return setting.propagator(t - s) if t <= 2.5 else Cubed(setting.space)

        system = DynamicalSystem(setting.space, propagator=propagator)
        problem = AssimilationProblem(
            system, setting.problem.observations, start=setting.start
        )
        state = SetMembershipFilter(problem, setting.prior).start()
        assert isinstance(state.forecast(1.0), Ellipsoid)
        with pytest.raises(TypeError, match="from 0.2 to 3 is not linear"):
            state.forecast(3.0)

    def test_a_process_uncertainty_that_changes_kind(self, setting):
        """A set over the intervals of the record and a measure over
        another: refused where that forecast is asked for."""

        def process_error(t, s):
            return setting.input_set if t <= 2.5 else gaussian(setting.input_space)

        problem = setting.problem_with(setting.error_sets, process_error=process_error)
        state = SetMembershipFilter(problem, setting.prior).start()
        with pytest.raises(TypeError, match="from 0.2 to 3 is a measure"):
            state.forecast(3.0)

    def test_a_stochastic_system(self, setting):
        system = StochasticSystem(setting.space, sample=lambda state, t, s, rng: state)
        problem = AssimilationProblem(system, setting.problem.observations)
        with pytest.raises(TypeError, match="StochasticSystem offers only draws"):
            SetMembershipFilter(problem, setting.prior)

    def test_a_state_space_with_no_coordinates(self):
        space = OpaqueSpace(np.array([1.0, 2.0]))
        problem = AssimilationProblem(still(space), [])
        with pytest.raises(TypeError, match="coordinate map"):
            SetMembershipFilter(problem, Ball(space))

    def test_an_unknown_criterion(self, setting):
        with pytest.raises(ValueError, match="'trace' or 'volume'; got 'area'"):
            setting.filter(criterion="area")

    def test_a_propagator_that_loses_a_direction(self, setting):
        """The image of the prior under a projection is flat. With no
        input it is refused, by name, before anything is inverted; an
        input set that reaches the lost direction makes a set of it."""
        projection = np.identity(3)
        projection[2, 2] = 0.0
        system = DynamicalSystem(
            setting.space,
            propagator=lambda t, s: operator(setting.space, setting.space, projection),
        )
        state = SetMembershipFilter(
            AssimilationProblem(system, []), setting.prior
        ).start()
        with pytest.raises(
            ValueError, match="forecast set at time 1 is flat.*takes some direction"
        ):
            state.forecast(1.0)

        filled = AssimilationProblem(
            system, [], process_error=Ball(setting.space, radius=0.1)
        )
        forecast = SetMembershipFilter(filled, setting.prior).start().forecast(1.0)
        point = projection @ (
            setting.prior_center + furthest(setting.prior_shape, np.ones(3))
        )
        assert forecast.mahalanobis_squared(point) < 1.0

    def test_a_propagator_that_overflows(self, setting):
        system = DynamicalSystem(
            setting.space,
            propagator=lambda t, s: operator(
                setting.space, setting.space, np.full((3, 3), np.inf)
            ),
        )
        state = SetMembershipFilter(
            AssimilationProblem(system, []), setting.prior
        ).start()
        with np.errstate(invalid="ignore"):
            with pytest.raises(ValueError, match="not finite"):
                state.forecast(1.0)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_data_that_are_not_finite(self, setting, bad):
        _, data = setting.record(np.random.default_rng(20), "inside")
        data[1] = np.array([data[1][0], bad])
        state = setting.filter().start()
        state.analyze(data[0])
        with np.errstate(invalid="ignore"):
            with pytest.raises(
                ValueError, match="data of observation 1, at time 1.3, are not finite"
            ) as refusal:
                state.analyze(data[1])
        assert not isinstance(refusal.value, InconsistentDataError)
        assert state.count == 1

    def test_a_solver_too_loose_to_decide(self):
        """The feasible set refuses a search whose solver cannot resolve
        the error set; the filter says which observation, and passes the
        report on."""
        one = One(3, 2)
        with pytest.raises(
            ValueError, match="observation 0.*could not be decided.*tolerance"
        ) as refusal:
            one.analyze(one.edge(0.5)[0], solver=CGSolver(rtol=0.5))
        assert not isinstance(refusal.value, InconsistentDataError)

    def test_an_observation_that_is_not_finite(self):
        """An observation operator with a value that is not a number: the
        search cannot run, and the refusal says at which observation."""
        one = One(3, 2)
        observe = one.observe.copy()
        observe[0, 0] = np.nan
        observation = LinearForwardProblem(
            operator(one.space, one.data_space, observe),
            error=ellipsoid(one.data_space, one.error, one.offset),
        )
        problem = AssimilationProblem(still(one.space), [(0.0, observation)])
        with np.errstate(invalid="ignore"):
            with pytest.raises(
                ValueError, match="observation 0.*could not be decided"
            ) as refusal:
                SetMembershipFilter(problem, one.prior)([one.datum(0.3, 0.3)])
        assert not isinstance(refusal.value, InconsistentDataError)

    def test_an_error_set_too_narrow_for_the_solves(self):
        """Six orders narrower than the forecast set, with a direction of
        the state unobserved, under the volume criterion: refused by name,
        with the feasible set's own report, and not returned wrong."""
        one = One(3, 2, error_scale=1e-6)
        with pytest.raises(
            ValueError,
            match="observation 0, at time 0, could not bound.*flat or "
            "indefinite.*many orders\\s+narrower",
        ):
            one.analyze(one.datum(0.2, 0.3), criterion="volume")


# --------------------------------------------------------------------- #
#          The guarantee where the arithmetic is under strain           #
# --------------------------------------------------------------------- #


def pulled_inside(point, anchor, inside):
    """The point drawn toward an interior anchor by the least of a ladder
    of fractions that makes it a point of the set, by a test that does not
    round; None if none does."""
    for fraction in (0.0, *(10.0**power for power in range(-15, -3))):
        candidate = anchor + (1.0 - fraction) * (point - anchor)
        if inside(candidate):
            return candidate
    return None


def extreme_states(one, data, analysis, anchor, rng):
    """States of the forecast set that fit the data, furthest along the
    analysis's own axes and along other directions, each certified in
    rational arithmetic to satisfy both bounds as the sets hold them."""
    error_set = one.error_set()

    def inside(point):
        return (
            exact_level(one.prior, point) <= 1
            and exact_misfit_level(error_set, one.observe, data, point) <= 1
        )

    assert inside(anchor)
    matrix = np.array(analysis.precision.matrix(form="components"), float)
    axes = np.linalg.eigh(one.space.gram_matrix() @ matrix)[1]
    directions = [sign * axes[:, k] for k in range(one.space.dim) for sign in (1, -1)]
    directions += list(rng.standard_normal((6, one.space.dim)))
    states = [anchor]
    for direction in directions:
        extreme = lens_extreme_point(
            one.center, one.shape, one.observe, data, one.offset, one.error, direction
        )
        if extreme is not None:
            point = pulled_inside(extreme, anchor, inside)
            if point is not None:
                states.append(point)
    return states


class TestTheGuaranteeUnderStrain:
    """States the bounds allow, found another way and certified in rational
    arithmetic on the floats the sets hold, against the sets returned:
    where the data nearly contradict the bounds, where the error set is
    narrow beside the forecast set, and where the forecast set is thin."""

    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize("seed", [5, 6])
    @pytest.mark.parametrize("gap", [-1e-3, -1e-5, -1e-7])
    def test_data_near_the_edge_of_consistency(self, gap, seed, criterion):
        one = One(3 if seed == 5 else 2, 2, seed=seed)
        data, contact = one.edge(gap, direction=(0.6, -0.8))
        result = one.analyze(data, criterion=criterion)
        analysis = result.analyses[0]
        anchor = one.center + (1.0 + gap) * (contact - one.center)
        states = extreme_states(
            one, data, analysis, anchor, np.random.default_rng(seed)
        )
        assert len(states) >= 5
        for state in states:
            assert exact_level(analysis, state) <= 1

    @pytest.mark.parametrize(
        "criterion, orders", [("trace", 3), ("trace", 5), ("trace", 7), ("volume", 3)]
    )
    @pytest.mark.parametrize("seed", [5, 8])
    def test_an_error_set_orders_narrower(self, seed, criterion, orders):
        """Two data of three state variables: the analysis is long where
        the data say nothing and thin where they bind, and still holds the
        furthest states that fit."""
        one = One(3, 2, seed=seed, error_scale=10.0**-orders)
        data = one.datum(0.7, 0.5)
        analysis = one.analyze(data, criterion=criterion).analyses[0]
        states = extreme_states(
            one, data, analysis, one.state(0.7), np.random.default_rng(seed)
        )
        assert len(states) >= 5
        for state in states:
            assert exact_level(analysis, state) <= 1

    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize("contraction", [1e-2, 1e-4])
    def test_a_thin_forecast(self, contraction, criterion):
        """A propagator that takes the state nearly to nothing, and an
        input along one direction: the forecast set is a needle, and holds
        the points of the sum it bounds, each formed without rounding."""
        space, input_space = EuclideanSpace(3), EuclideanSpace(1)
        rng = np.random.default_rng(0)
        flow = contraction * np.linalg.qr(rng.standard_normal((3, 3)))[0]
        enter = np.array([[1.0], [0.3], [-0.2]])
        system = AdditiveDrivenSystem(
            DynamicalSystem(
                space, propagator=lambda t, s: operator(space, space, flow)
            ),
            input_operator=operator(input_space, space, enter),
        )
        problem = AssimilationProblem(
            system, [], process_error=Ball(input_space, radius=1.0)
        )
        forecast = (
            SetMembershipFilter(problem, Ball(space, radius=1.0), criterion=criterion)
            .start()
            .forecast(1.0)
        )
        precision = np.array(forecast.precision.matrix(form="components"), float)
        starts = [s * a for a in np.linalg.eigh(precision)[1].T for s in (1.0, -1.0)]
        starts += list(rng.standard_normal((20, 3)))
        tested = 0
        for functional in starts:
            # The point of the sum the forecast's level is largest at.
            for _ in range(40):
                state = flow.T @ functional
                state /= np.linalg.norm(state)
                push = 1.0 if enter[:, 0] @ functional >= 0.0 else -1.0
                functional = precision @ (flow @ state + enter[:, 0] * push)
            state = [Fraction(float(v)) for v in (1.0 - 1e-13) * state]
            push = Fraction(push * (1.0 - 1e-13))
            if sum(v * v for v in state) > 1:
                continue
            tested += 1
            image = [
                sum(Fraction(float(flow[i, j])) * state[j] for j in range(3))
                + Fraction(float(enter[i, 0])) * push
                for i in range(3)
            ]
            assert exact_level(forecast, image) <= 1
        assert tested >= 20

    def test_a_forecast_too_thin_to_hold(self):
        """Thinner still: refused, with the time and what makes it so."""
        space, input_space = EuclideanSpace(3), EuclideanSpace(1)
        flow = 3e-6 * np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))[0]
        system = AdditiveDrivenSystem(
            DynamicalSystem(
                space, propagator=lambda t, s: operator(space, space, flow)
            ),
            input_operator=operator(input_space, space, [[1.0], [0.3], [-0.2]]),
        )
        problem = AssimilationProblem(
            system, [], process_error=Ball(input_space, radius=1.0)
        )
        state = SetMembershipFilter(
            problem, Ball(space, radius=1.0), criterion="volume"
        ).start()
        with pytest.raises(
            ValueError, match="forecast set at time 1 .*too thin.*beside what the input"
        ):
            state.forecast(1.0)

    def test_a_set_thin_along_a_coordinate(self):
        """Thin along a coordinate, which the filter's own test takes for
        a unit and lets by: the ellipsoid cannot be held, and the refusal
        of that is passed on with the set and the time it is of."""
        space = EuclideanSpace(2)

        def squeezed(width):
            return LinearAutonomousSystem(
                space,
                propagator=lambda duration: operator(
                    space, space, np.diag([1.0, width])
                ),
            )

        state = SetMembershipFilter(
            AssimilationProblem(squeezed(1e-7), [], start=0.0), Ball(space, radius=1.0)
        ).start()
        with pytest.raises(
            ValueError,
            match="forecast set at time 1 could not be held as an ellipsoid.*"
            "The ellipsoid is flat.*takes some direction",
        ):
            state.forecast(1.0)
        covariance = np.diag([1.0, 1e-14])
        flat = Ellipsoid(
            space,
            LinearOperator.from_matrix(
                space,
                space,
                np.linalg.inv(covariance),
                form="components",
                traits=DEFINITE,
            ),
            covariance=LinearOperator.from_matrix(
                space, space, covariance, form="components", traits=DEFINITE
            ),
        )
        with pytest.raises(
            ValueError,
            match="The prior could not be held as an ellipsoid.*The ellipsoid is flat",
        ):
            SetMembershipFilter(AssimilationProblem(squeezed(1.0), [], start=0.0), flat)

    @pytest.mark.parametrize("ratio, held", [(1e-8, True), (1e-10, False)])
    def test_how_thin_a_set_is_carried(self, ratio, held):
        """A prior whose shortest axis is a ten-thousandth of its longest,
        along no coordinate, is carried; one of a hundred-thousandth is
        refused by name."""
        space = make_dense_metric_space(3)
        turn = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]
        prior = ellipsoid(space, turn @ np.diag([1.0, 0.5, ratio]) @ turn.T)
        problem = AssimilationProblem(still(space), [])
        if held:
            assert holds_closely_to(
                SetMembershipFilter(problem, prior).start().ellipsoid, prior, 1e-5
            )
        else:
            with pytest.raises(ValueError, match="The prior is flat, or too thin"):
                SetMembershipFilter(problem, prior)

    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize("decades, held", [(1, True), (2, True), (3, False)])
    def test_a_set_eccentric_in_the_inner_product(self, decades, held, criterion):
        """Components of one kind, and an inner product that weighs them
        decades apart: the set is long and thin in that inner product. At
        two decades each way it is analyzed and holds the truth; at three
        the filter does not carry it, and says so of the prior."""
        one = One(3, 2)
        weights = 10.0 ** (decades * np.array([-1.0, 0.0, 1.0]))
        one.space = DenseMetricSpace(
            one.space.gram_matrix() * np.outer(weights, weights)
        )
        one.prior = ellipsoid(one.space, one.shape, one.center)
        data = one.datum(0.6, 0.5)
        if held:
            analysis = one.analyze(data, criterion=criterion).analyses[0]
            assert exact_level(analysis, one.state(0.6)) <= 1
            return
        with pytest.raises(ValueError, match="The prior is flat, or too thin"):
            one.analyze(data, criterion=criterion)

    def test_a_short_ellipsoid_is_caught_by_the_check(self, monkeypatch):
        """The analysis's size made wrong, as a solve gone wrong would
        make it: at half its radius it does not reach the set along its
        axes, and it is refused, with the observation named."""
        from pygeoinf.geometry.feasible import SProcedure

        one = One(3, 2)
        data = one.datum(0.6, 0.5)
        one.analyze(data)
        budget = SProcedure._enclosing_budget
        monkeypatch.setattr(
            SProcedure,
            "_enclosing_budget",
            lambda self, *args: 0.25 * budget(self, *args),
        )
        with pytest.raises(ValueError, match="observation 0.*falls short of the set"):
            one.analyze(data)


def holds_closely_to(held, given, rtol):
    """The set as held against the set given, to a relative tolerance."""
    if not np.array_equal(held.center, given.center):
        return False
    first, second = shape_of(held), shape_of(given)
    return bool(np.linalg.norm(first - second) <= rtol * np.linalg.norm(second))


# --------------------------------------------------------------------- #
#                         Over a long record                            #
# --------------------------------------------------------------------- #


class Plane:
    """A plane whose second coordinate nothing bounds: the first is damped
    and read, the second is neither, and the input pushes both."""

    flow = np.diag([0.9, 1.0])
    push = 0.1
    read = 0.1

    def __init__(self, steps):
        self.space, self.data_space = EuclideanSpace(2), EuclideanSpace(1)
        self.steps = steps
        system = AdditiveDrivenSystem(
            DynamicalSystem(
                self.space,
                propagator=lambda t, s: operator(
                    self.space,
                    self.space,
                    np.linalg.matrix_power(self.flow, int(round(t - s))),
                ),
            )
        )
        observe = operator(self.space, self.data_space, [[1.0, 0.0]])
        self.problem = AssimilationProblem(
            system,
            [
                (
                    float(k),
                    LinearForwardProblem(
                        observe, error=Ball(self.data_space, radius=self.read)
                    ),
                )
                for k in range(1, steps + 1)
            ],
            process_error=Ball(self.space, radius=self.push),
        )

    def run(self, criterion):
        """The half-widths of each analysis along the two coordinates, and
        the largest level the truth has in any, the input always at its
        bound along the unobserved coordinate."""
        state = SetMembershipFilter(
            self.problem, Ball(self.space, radius=1.0), criterion=criterion
        ).start()
        rng = np.random.default_rng(0)
        truth, widths, worst = np.array([0.5, 0.5]), [], 0.0
        for _ in range(self.steps):
            truth = self.flow @ truth + self.push * np.array([0.0, 1.0])
            data = np.array([truth[0] + self.read * rng.uniform(-1.0, 1.0)])
            analysis = state.analyze(data)
            worst = max(worst, analysis.mahalanobis_squared(truth))
            widths.append(np.sqrt(np.diag(shape_of(analysis))))
        return np.array(widths), worst


# With a direction the data do not see, the family has a member that is
# singular, at a multiplier of zero. The support solves of the analysis's
# check visit it, and the default solver sets it aside with a warning.
@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
class TestOverARecord:
    def test_the_trace_keeps_a_direction_nothing_bounds(self):
        """Two hundred steps: the truth is in every set, and the width
        along the coordinate neither data nor dynamics bound stays within
        a quarter of the most the bounds allow, one more push at each
        step."""
        plane = Plane(200)
        widths, worst = plane.run("trace")
        assert worst <= 1.0 + ROUNDING
        allowed = 1.0 + plane.push * np.arange(1, 201)
        assert np.all(widths[:, 1] <= 1.25 * allowed)
        assert widths[-1, 1] > 0.9 * allowed[-1]

    def test_the_volume_inflates_it(self):
        """The same record under the volume criterion: the set is the
        narrower along the coordinate the data bound, and along the other
        it grows by a factor at every step, a thousand times what the
        bounds allow within twenty."""
        plane = Plane(20)
        by_volume, worst = plane.run("volume")
        by_trace, _ = plane.run("trace")
        assert worst <= 1.0 + ROUNDING
        assert np.all(by_volume[5:, 0] < 0.5 * by_trace[5:, 0])
        growth = by_volume[1:, 1] / by_volume[:-1, 1]
        assert np.all(growth > 1.2)
        assert by_volume[-1, 1] > 500.0 * (1.0 + plane.push * 20)

    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_errors_at_their_bounds_along_the_shortest_axis(self, setting, criterion):
        """At every observation the error is put on the boundary of its
        set, where it moves the data furthest along the image of the
        forecast set's shortest axis, one way and then the other; the
        inputs are on their boundaries. The truth stays in every set."""
        rng = np.random.default_rng(23)
        state = setting.filter(criterion=criterion).start()
        truth = setting.prior_center + boundary_points(setting.prior_shape, rng, 1)[0]
        for index, (time, duration) in enumerate(zip(setting.times, setting.durations)):
            push = (
                setting.input_center + boundary_points(setting.input_shape, rng, 1)[0]
            )
            truth = setting.flow(duration) @ truth + setting.enter @ push
            forecast = state.forecast(time)
            assert level(forecast.center, shape_of(forecast), truth) <= 1.0 + ROUNDING
            shortest = eigh(shape_of(forecast))[1][:, 0]
            seen = setting.observe[index] @ shortest
            sign = 1.0 if index % 2 == 0 else -1.0
            error = setting.error_centers[index] + sign * furthest(
                setting.error_shapes[index],
                np.linalg.solve(setting.error_shapes[index], seen),
            )
            analysis = state.analyze(setting.observe[index] @ truth + error)
            assert level(analysis.center, shape_of(analysis), truth) <= 1.0 + ROUNDING


# --------------------------------------------------------------------- #
#                     What is passed on, and what kept                  #
# --------------------------------------------------------------------- #


class TestWhatIsPassedOn:
    def test_the_solvers_of_the_observations_are_not_read(self, setting):
        """A problem whose observations carry solvers, of any kind and one
        that would fail if it were called: they are for the analyses of the
        filters that condition a measure, and the sets are the same sets."""

        def never(operator):
            raise AssertionError("an observation's solver was asked for")

        _, data = setting.record(np.random.default_rng(17), "inside")
        plain = setting.problem
        solvers = [never, gi.CholeskySolver(), None, gi.ModelSpace(None), never]
        carried = AssimilationProblem(
            plain.system,
            [
                (time, forward) if solver is None else (time, forward, solver)
                for (time, forward), solver in zip(plain.observations, solvers)
            ],
            process_error=setting.input_set,
            start=setting.start,
        )
        assert carried.solvers == tuple(solvers)
        mine = SetMembershipFilter(carried, setting.prior)(data)
        theirs = SetMembershipFilter(plain, setting.prior)(data)
        for first, second in zip(mine.analyses, theirs.analyses):
            assert same_set(first, second)

    def test_the_criterion_is_reported(self, setting):
        _, data = setting.record(np.random.default_rng(17), "inside")
        for criterion in CRITERIA:
            assert setting.filter(criterion=criterion)(data[:1]).criterion == criterion

    def test_an_analysis_that_did_not_converge_is_reported(self, setting, monkeypatch):
        """One analysis of five whose weight search ran out: the record's
        ``converged`` is False, where each of the others is True."""
        from pygeoinf.geometry.feasible import FeasiblePropertySet

        _, data = setting.record(np.random.default_rng(17), "inside")
        assert setting.filter()(data).converged
        made = FeasiblePropertySet.outer_ellipsoid_result
        calls = []

        def second_fails(self, **knobs):
            calls.append(knobs)
            result = made(self, **knobs)
            return replace(result, converged=False) if len(calls) == 2 else result

        monkeypatch.setattr(FeasiblePropertySet, "outer_ellipsoid_result", second_fails)
        result = setting.filter(n_jobs=2)(data)
        assert [each.converged for each in result.analysis_results] == [
            True,
            False,
            True,
            True,
            True,
        ]
        assert not result.converged
        # The workers asked for are those the analysis is given.
        assert all(knobs["n_jobs"] == 2 for knobs in calls)

    def test_a_level_that_is_not_a_number(self, setting, monkeypatch):
        from pygeoinf.geometry.feasible import FeasiblePropertySet

        _, data = setting.record(np.random.default_rng(17), "inside")
        found = FeasiblePropertySet.feasibility_result
        monkeypatch.setattr(
            FeasiblePropertySet,
            "feasibility_result",
            lambda self, **knobs: replace(found(self, **knobs), level=float("nan")),
        )
        with pytest.raises(
            ValueError, match="observation 0.*could not be decided.*not numbers"
        ) as refusal:
            setting.filter()(data)
        assert not isinstance(refusal.value, InconsistentDataError)

    def test_a_covariance_that_overflows(self, setting):
        """A propagator so large that the forecast's covariance is not
        finite while its center, the image of the origin, is."""
        space = setting.space
        system = LinearAutonomousSystem(
            space, propagator=lambda duration: operator(space, space, 1e200 * np.eye(3))
        )
        prior = ellipsoid(space, setting.prior_shape, np.zeros(3))
        state = SetMembershipFilter(
            AssimilationProblem(system, [], start=0.0), prior
        ).start()
        with np.errstate(over="ignore", invalid="ignore"):
            with pytest.raises(
                ValueError, match="forecast set at time 1 has a covariance.*not finite"
            ):
                state.forecast(1.0)

    def test_operators_that_work_in_place(self, setting):
        """An input operator and observations that overwrite the vectors
        they are given: the same run, and neither the center of the input
        set nor that of any set handed out is moved."""
        _, data = setting.record(np.random.default_rng(17), "inside")
        result = setting.filter()(data)

        def in_place(domain, codomain, matrix):
            matrix = np.asarray(matrix, float)

            def value(x):
                image = matrix @ x
                x[:] = np.nan
                return image

            def adjoint(y):
                pure = operator(domain, codomain, matrix).adjoint(y.copy())
                y[:] = np.nan
                return pure

            return LinearOperator.from_callables(
                domain, codomain, value, adjoint=adjoint
            )

        system = AdditiveDrivenSystem(
            setting.system,
            input_operator=in_place(setting.input_space, setting.space, setting.enter),
        )
        observations = [
            (
                time,
                LinearForwardProblem(
                    in_place(setting.space, setting.data_space, observe), error=error
                ),
            )
            for time, observe, error in zip(
                setting.times, setting.observe, setting.error_sets
            )
        ]
        problem = AssimilationProblem(
            system, observations, process_error=setting.input_set, start=setting.start
        )
        center = setting.input_center.copy()
        other = SetMembershipFilter(problem, setting.prior)(data)
        assert np.array_equal(setting.input_set.center, center)
        for name in ("forecasts", "analyses"):
            for here, there in zip(getattr(result, name), getattr(other, name)):
                assert np.all(np.isfinite(there.center))
                assert_close(there.center, here.center, 1e-9)
                assert_close(shape_of(there), shape_of(here), 1e-9)

    def test_data_of_the_wrong_shape(self, setting):
        with pytest.raises(
            ValueError, match=r"observation 0.*shape \(3,\).*shape \(2,\)"
        ):
            setting.filter()([np.zeros(3)])

    def test_a_record_is_refused_before_a_run_is_started(self, setting, monkeypatch):
        """Too many data, or an output time before the start: refused
        without the filter's ``start`` being asked for anything."""
        _, data = setting.record(np.random.default_rng(17), "inside")
        membership = setting.filter()

        def never():
            raise AssertionError("start() was called")

        monkeypatch.setattr(membership, "start", never)
        with pytest.raises(ValueError, match="5 observations and 6 data"):
            membership([*data, data[0]])
        with pytest.raises(ValueError, match="precedes the start"):
            membership(data, output_times=[0.0])

        class Probe(Filter):
            problem = setting.problem

            def start(self):
                raise AssertionError("start() was called")

        with pytest.raises(ValueError, match="5 observations and 6 data"):
            Probe()([*data, data[0]])
