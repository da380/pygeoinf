"""
48. A set-membership filter: bounds in place of probabilities, and a set
that is certain to hold the state.

The filters of examples 45 to 47 are given measures and return measures. A
``SetMembershipFilter`` is given bounds. The state at the start lies in a
ball, the force over each interval is no larger than a given size, and the
error of each reading is no larger than another; nothing is said of how any
of them is distributed within its bound. What comes back at each time is an
ellipsoid that contains the state whenever those three bounds hold.

**The system** is a damped oscillator, its state a position and a velocity.
Over each interval between readings a constant force acts, unknown and
bounded, and each reading is of the position alone, with a bounded error.
Two families of records are run, twenty of each, from initial states drawn
uniformly in the initial ball.

In the first the force and the errors are drawn uniformly within their
bounds. In the second the errors are drawn so, and the force is at its
bound over every interval, pushing with the velocity the interval begins
with, so that it feeds the oscillation where a force of no pattern would as
often oppose it.

**Beside it is a Kalman filter** given Gaussians with the variances of
those uniform laws: a quarter of the squared radius for a disk, a third of
the squared half-width for an interval. Its answer is a measure, and its
ellipse of 95 % probability is drawn where the set-membership filter's
ellipse is.

What the figure and the numbers printed show:

* The true state is in every set of the set-membership filter, in both
  families. That is the guarantee, and it does not depend on how the
  unknowns are distributed within their bounds.
* The 95 % ellipse of the Kalman filter is smaller. With the unknowns
  drawn uniformly it is a sixth of the area of the set once both have
  settled, or a third of it under the other criterion below, and it holds
  the state about as often as it says: the share is printed, with the
  least of any one record. With the force at its bound the set is smaller,
  the ellipse a little under a quarter of it, and the ellipse holds the
  state at fewer than half of the times: the record is one the Gaussian
  model gives almost no probability, and one the bounds allow.
* The sets are conservative. A forecast is an ellipsoid about a sum of two
  ellipsoids and an analysis an ellipsoid about an intersection, each
  larger than what it bounds, and the excess is carried forward. The sets
  do not grow without limit here because each reading cuts the forecast
  down again.
* The two criteria give different sets, and the better one over a record
  is not decided by a step. Each ellipsoid is the smallest of its family
  by the criterion, for the set it was made from; here, with the position
  read and the velocity not, the sets chosen for the smallest area are
  smaller in every record, in area by about half and in the sum of their
  squared semi-axes as well, than the sets chosen for the smallest such
  sum. That sum adds a squared position to a squared velocity, so it
  depends on the units of the two; the area does not. The smaller area
  wins here because the oscillator turns position into velocity and back,
  so that the readings and the dynamics between them bound every direction
  of the state. In a direction neither bounds, the area criterion widens
  the set at every analysis and the sum of squared semi-axes, the filter's
  default, does not.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as pyplot
import numpy as np
from matplotlib.patches import Ellipse
from scipy.linalg import expm
from scipy.stats import chi2

from pygeoinf import GaussianMeasure, LinearForwardProblem, LinearOperator, plotting
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    DenseCovariance,
    KalmanFilter,
    LinearAutonomousSystem,
    SetMembershipFilter,
)
from pygeoinf.geometry import Ball

started = time.perf_counter()

# ---------------------------------------------------------------------------
# The oscillator, its bounds, and the two problems.
# ---------------------------------------------------------------------------

FREQUENCY, DAMPING = 2.0, 0.3
INTERVAL, COUNT = 0.4, 30
INITIAL_CENTER, INITIAL_RADIUS = np.array([1.0, 0.0]), 0.5
FORCE_BOUND, ERROR_BOUND = 0.6, 0.15
RECORDS = 20

plane, line = EuclideanSpace(2), EuclideanSpace(1)
generator = np.array([[0.0, 1.0], [-(FREQUENCY**2), -DAMPING]])
flow = expm(generator * INTERVAL)
# A constant force over an interval, integrated against the propagator.
push = np.linalg.solve(generator, (flow - np.identity(2)) @ np.array([0.0, 1.0]))
times = INTERVAL * np.arange(1, COUNT + 1)


def matrix_operator(domain, codomain, matrix):
    return LinearOperator.from_matrix(domain, codomain, matrix, form="components")


def propagator(duration):
    return matrix_operator(plane, plane, expm(generator * duration))


system = AdditiveDrivenSystem(
    LinearAutonomousSystem(plane, propagator=propagator),
    input_operator=matrix_operator(line, plane, push[:, None]),
)
position = matrix_operator(plane, line, np.array([[1.0, 0.0]]))


def problem_with(force, error):
    """The same oscillator and readings, with the force and the errors as
    sets or as measures."""
    observation = LinearForwardProblem(position, error=error)
    return AssimilationProblem(
        system, [(time_, observation) for time_ in times], process_error=force
    )


def gaussian(space, variance, expectation=None):
    return GaussianMeasure.from_covariance_matrix(
        space,
        variance * np.identity(space.dim),
        form="galerkin",
        expectation=expectation,
    )


bounded = problem_with(Ball(line, radius=FORCE_BOUND), Ball(line, radius=ERROR_BOUND))
initial_ball = Ball(plane, radius=INITIAL_RADIUS, center=INITIAL_CENTER)
membership = {
    criterion: SetMembershipFilter(bounded, initial_ball, criterion=criterion)
    for criterion in ("trace", "volume")
}

# Gaussians with the variances of uniform laws on the same bounds.
matched = problem_with(
    gaussian(line, FORCE_BOUND**2 / 3.0), gaussian(line, ERROR_BOUND**2 / 3.0)
)
kalman = KalmanFilter(
    matched,
    gaussian(plane, INITIAL_RADIUS**2 / 4.0, INITIAL_CENTER),
    covariance=DenseCovariance(),
)
QUANTILE = chi2.ppf(0.95, df=2)

# ---------------------------------------------------------------------------
# Records within the bounds.
# ---------------------------------------------------------------------------


def record(rng, family):
    """A true trajectory and its readings. The initial state and the errors
    are uniform within their bounds; the force is uniform within its own,
    or at its bound and pushing with the velocity."""
    angle = rng.uniform(0.0, 2.0 * np.pi)
    state = INITIAL_CENTER + INITIAL_RADIUS * np.sqrt(rng.uniform()) * np.array(
        [np.cos(angle), np.sin(angle)]
    )
    states, data = [], []
    for _ in times:
        if family == "uniform":
            force = rng.uniform(-FORCE_BOUND, FORCE_BOUND)
        else:
            force = FORCE_BOUND * (1.0 if state[1] >= 0.0 else -1.0)
        state = flow @ state + push * force
        states.append(state)
        data.append(state[:1] + rng.uniform(-ERROR_BOUND, ERROR_BOUND, size=1))
    return np.array(states), data


def shape_of(ellipsoid):
    """The matrix ``S`` of ``{c + y : y^T S^-1 y <= 1}``. The plane is
    Euclidean, so it is the covariance operator's matrix."""
    return ellipsoid.covariance.matrix(form="components")


def area(shape):
    return np.pi * np.sqrt(np.linalg.det(shape))


def squared_axes(shape):
    return np.trace(shape)


def within(center, shape, state):
    offset = state - center
    return offset @ np.linalg.solve(shape, offset) <= 1.0


rng = np.random.default_rng(48)
families = ("uniform", "force at its bound")
runs = {family: [] for family in families}
for family in families:
    for _ in range(RECORDS):
        states, data = record(rng, family)
        sets = membership["trace"](data).analyses
        laws = kalman(data).analyses
        runs[family].append(
            {
                "states": states,
                "data": np.array(data)[:, 0],
                "centers": np.array([one.center for one in sets]),
                "shapes": np.array([shape_of(one) for one in sets]),
                "means": np.array([law.expectation for law in laws]),
                "credible": np.array(
                    [
                        QUANTILE * law.covariance.matrix(form="components")
                        for law in laws
                    ]
                ),
            }
        )

print(
    f"A damped oscillator, {COUNT} readings of its position, {RECORDS} records of "
    "each family."
)
print(
    f"Bounds: initial state within {INITIAL_RADIUS} of "
    f"({INITIAL_CENTER[0]:g}, {INITIAL_CENTER[1]:g}), "
    f"force within {FORCE_BOUND}, error within {ERROR_BOUND}.\n"
)
print("share of the times at which the true state is inside,")
print("over all records, with the least of any one record in brackets:")
print("                         set-membership       Kalman, 95 % ellipse")
for family in families:
    inside = {"centers": [], "means": []}
    for run in runs[family]:
        for centers, shapes in (("centers", "shapes"), ("means", "credible")):
            inside[centers].append(
                np.mean(
                    [
                        within(center, shape, state)
                        for center, shape, state in zip(
                            run[centers], run[shapes], run["states"]
                        )
                    ]
                )
            )
    cells = "".join(
        f"{np.mean(inside[key]):12.3f} ({np.min(inside[key]):.3f})"
        for key in ("centers", "means")
    )
    print(f"  {family:20s}{cells}")

print("\narea of the set at the last ten readings, mean over the records,")
print("with the least and the greatest of the records in brackets:")
for family in families:
    for name, key in (("set-membership", "shapes"), ("Kalman, 95 %", "credible")):
        areas = np.array(
            [np.mean([area(shape) for shape in run[key][-10:]]) for run in runs[family]]
        )
        print(
            f"  {family:20s}{name:16s}{areas.mean():8.3f} "
            f"({areas.min():.3f} to {areas.max():.3f})"
        )

# The two criteria, on the records of the first family.
sizes = {criterion: {"area": [], "squared axes": []} for criterion in membership}
for run in runs["uniform"]:
    data = [np.array([value]) for value in run["data"]]
    for criterion, one in membership.items():
        shapes = (
            run["shapes"]
            if criterion == "trace"
            else [shape_of(each) for each in one(data).analyses]
        )
        sizes[criterion]["area"].append([area(shape) for shape in shapes])
        sizes[criterion]["squared axes"].append(
            [squared_axes(shape) for shape in shapes]
        )
print("\nthe two criteria, uniform records: mean over the readings and records,")
print("with the least and the greatest of the records in brackets:")
print("  criterion      sum of squared semi-axes        area")
for criterion in membership:
    cells = ""
    for measure in ("squared axes", "area"):
        per_record = np.mean(sizes[criterion][measure], axis=1)
        cells += (
            f"{per_record.mean():10.3f} ({per_record.min():.3f} to "
            f"{per_record.max():.3f})"
        )
    print(f"  {criterion:10s}{cells}")
smaller = {
    measure: np.mean(
        np.mean(sizes["trace"][measure], axis=1)
        < np.mean(sizes["volume"][measure], axis=1)
    )
    for measure in ("squared axes", "area")
}
print(
    f"  the trace criterion has the smaller sum in {smaller['squared axes']:.0%} of "
    f"the records and the smaller area in {smaller['area']:.0%}"
)

# ---------------------------------------------------------------------------
# The figure.
# ---------------------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#1f2328", "#6b7280"
figure, axes = pyplot.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
for axis in axes.flat:
    axis.grid(color="#e5e7eb", linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def outline(axis, center, shape, **style):
    """The boundary of ``{c + y : y^T S^-1 y <= 1}`` in the plane."""
    values, vectors = np.linalg.eigh(shape)
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    axis.add_patch(
        Ellipse(
            center,
            2.0 * np.sqrt(values[-1]),
            2.0 * np.sqrt(values[0]),
            angle=angle,
            fill=False,
            **style,
        )
    )


shown = runs["force at its bound"][0]
axis = axes[0, 0]
picks = (0, 2, 4, 7)
middle = np.mean(shown["centers"][list(picks)], axis=0)
for pick in picks:
    center, shape = shown["centers"][pick], shown["shapes"][pick]
    outline(axis, center, shape, color=BLUE, lw=1.6)
    outline(
        axis,
        shown["means"][pick],
        shown["credible"][pick],
        color=ORANGE,
        lw=1.4,
        linestyle="--",
    )
    # Named beside its set, on the side away from the others.
    away = center - middle
    along = int(abs(away[1]) > abs(away[0]))
    step = np.zeros(2)
    step[along] = np.sign(away[along])
    axis.annotate(
        f"t = {times[pick]:.1f}",
        center + step * np.sqrt(np.diag(shape)),
        xytext=tuple(6 * step),
        textcoords="offset points",
        ha=("right", "center", "left")[int(step[0]) + 1],
        va=("top", "center", "bottom")[int(step[1]) + 1],
        fontsize=9,
        color=INK,
    )
axis.plot(*shown["states"][: picks[-1] + 1].T, color=MUTED, lw=0.8)
axis.plot(
    *shown["states"][list(picks)].T,
    "o",
    color=INK,
    markersize=5,
    label="the true state",
)
axis.plot([], [], color=BLUE, lw=1.6, label="set-membership: the state is inside")
axis.plot([], [], color=ORANGE, lw=1.4, linestyle="--", label="Kalman: 95 % ellipse")
# Room below the sets for the legend, and above them for a label: two
# points that are not drawn, which the limits then take in.
low, high = axis.dataLim.intervaly
axis.plot(
    np.full(2, np.mean(axis.dataLim.intervalx)),
    [low - 0.3 * (high - low), high + 0.08 * (high - low)],
    linestyle="none",
)
axis.set_aspect("equal", adjustable="datalim")
axis.set_xlabel("position")
axis.set_ylabel("velocity")
axis.set_title("Force at its bound: the sets at four of the readings")
axis.legend(fontsize=8, loc="lower left")


def bands(axis, run, title):
    """The position against time: the interval the set allows, and the
    Kalman filter's 95 % interval for the position alone."""
    half = np.sqrt(run["shapes"][:, 0, 0])
    axis.fill_between(
        times,
        run["centers"][:, 0] - half,
        run["centers"][:, 0] + half,
        color=BLUE,
        alpha=0.22,
        linewidth=0,
        label="set-membership: the position is inside",
    )
    # The ellipse of 95 % in the plane, seen along the position, is wider
    # than the 95 % interval of the position, whose half-width is this.
    deviation = np.sqrt(run["credible"][:, 0, 0] / QUANTILE)
    for sign in (-1.0, 1.0):
        axis.plot(
            times,
            run["means"][:, 0] + sign * 1.96 * deviation,
            color=ORANGE,
            lw=1.4,
            linestyle="--",
            label="Kalman: 95 % interval" if sign < 0 else None,
        )
    axis.plot(times, run["states"][:, 0], color=INK, lw=1.2, label="the true position")
    axis.plot(times, run["data"], ".", color=MUTED, markersize=5, label="the readings")
    axis.set_xlabel("time")
    axis.set_ylabel("position")
    axis.set_title(title)
    axis.legend(fontsize=8, loc="upper right", ncols=2)


bands(axes[0, 1], runs["uniform"][0], "Unknowns uniform within their bounds")
bands(axes[1, 0], shown, "Force at its bound, pushing with the velocity")
low = min(axes[0, 1].get_ylim()[0], axes[1, 0].get_ylim()[0])
high = max(axes[0, 1].get_ylim()[1], axes[1, 0].get_ylim()[1])
for axis in (axes[0, 1], axes[1, 0]):
    axis.set_ylim(low, high + 0.25 * (high - low))

axis = axes[1, 1]
for criterion, color, style, marker in (
    ("trace", BLUE, "-", "o"),
    ("volume", AQUA, "-.", "^"),
):
    axis.plot(
        times,
        np.mean(sizes[criterion]["area"], axis=0),
        color=color,
        linestyle=style,
        marker=marker,
        markersize=4,
        lw=1.6,
        label=f"set-membership, smallest {criterion}",
    )
axis.plot(
    times,
    np.mean([[area(s) for s in run["credible"]] for run in runs["uniform"]], axis=0),
    color=ORANGE,
    linestyle="--",
    marker="s",
    markersize=4,
    lw=1.4,
    label="Kalman: 95 % ellipse",
)
axis.set_ylim(0.0, 1.4)
axis.set_xlabel("time")
axis.set_ylabel("area of the set in the plane")
axis.set_title(f"The size of the set, mean over {RECORDS} uniform records")
axis.legend(fontsize=8, loc="upper right")
figure.suptitle(
    "A set-membership filter: a set certain to hold the state, beside a "
    "credible ellipse"
)

print(f"\none figure drawn, in {time.perf_counter() - started:.0f} s")

plotting.show()
