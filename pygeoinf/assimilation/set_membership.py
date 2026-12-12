r"""
The set-membership filter: a linear system whose unknowns are bounded, and a
set that is certain to hold its state.

Nothing here has a probability. The state at the start time is known to lie
in an ellipsoid, the input of each interval in another, and the error of
each observation in a third; a ball is an ellipsoid. A
:class:`SetMembershipFilter` then gives, at each time, an ellipsoid that
contains the state **whenever every one of those bounds holds**. It
alternates two steps, as a Kalman filter does. With ``Phi`` the propagator
over an interval, ``B`` its input operator, ``H`` an observation, and
``E(c, C)`` the ellipsoid ``{x : (C^-1 (x - c), x - c) <= 1}``,

.. code-block:: text

    forecast   the state is in  Phi E(c, C) + B E(w, Q),  a Minkowski sum
    analysis   the state is in  E_f  and in  {x : d - H x in E(e, R)}

**The forecast.** The image of an ellipsoid under ``Phi`` is the ellipsoid
``E(Phi c, Phi C Phi*)``, and it is exact but for rounding. The sum of two ellipsoids is not
an ellipsoid. It lies in ``E(Phi c + B w, (1 + 1/p) Phi C Phi* + (1 + p) B Q
B*)`` for every ``p > 0``, and :func:`~pygeoinf.geometry.convex.sum_of_ellipsoids`
takes the ``p`` that makes that ellipsoid smallest by the filter's
criterion: in closed form for the trace, the sum of the squared semi-axes,
and by a scalar minimization for the volume. That ellipsoid touches the sum
in some directions and stands off it in the rest: it is an outer bound, not
the sum. With no input the forecast is the image alone.

**The analysis.** The states of the forecast set that predict the data to
within the error set are a feasible set, that of
:class:`~pygeoinf.geometry.feasible.FeasiblePropertySet` with the forecast
set as its constraint and the state itself as the property, and the analysis
is that class's outer ellipsoid for two quadratic sets, by its
:class:`~pygeoinf.geometry.feasible.SProcedure`. For a weight ``theta`` in
``(0, 1)`` every such state satisfies the one inequality ``theta (C^-1 (x -
c), x - c) + (1 - theta)(R^-1 (d - H x - e), d - H x - e) <= 1``, which is an
ellipsoid, and the weight is taken that makes it smallest by the criterion.
So the analysis is the smallest of a one-parameter family of ellipsoids that
each contain the intersection, and is again an outer bound. The weight is
found to a hundredth in the logarithm of ``theta / (1 - theta)``, about
which the criterion is stationary, so the size of the ellipsoid differs
from the family's smallest only at second order in that. Where the error
set is so wide that every state of the forecast set predicts the data within it, the
smallest of the family is the forecast set itself, at a weight of one, and
the analysis is the forecast to rounding.

**What is exact, what is certified and what is not.** The image is exact
in what it is, and held as a matrix that is computed. The ellipsoid of a sum and the ellipsoid of an intersection each contain
their set for *any* weight, so the enclosure does not rest on either
minimization having converged. An analysis whose weight search did not
converge is reported (:attr:`SetMembershipResult.converged`) and costs only
size; the forecast's search under the volume criterion reports nothing, and
costs only size likewise. Every ellipsoid is computed, and each is sized
for that. A forecast's, image or sum, and the prior's as the filter holds
it, are widened about their centers by an allowance for the rounding of
their own spectrum: a few units in the last place times the ratio of the
largest squared semi-axis to the smallest. The analysis takes its size from the weighted
inequality at the center it actually computed: the value of the weighted
sum there, formed as its two squares so that nothing cancels, and its
gradient there, which bounds how far a state that fits can lie from that
center whatever the error of the solve. Each is widened by an allowance for
the rounding of its own evaluation, a few units in the last place of the
terms that enter it. The feasible set then compares the ellipsoid with
points of the intersection along its longest and its shortest axis, which
guards the solves behind its shape in those four directions and certifies
nothing in the others.

Because every forecast after the first input, and every analysis, is an
outer bound, **every later set is an outer bound** of the states the bounds
allow, and the excess is carried forward. What becomes of it over a record
depends on the criterion, and is said below.

**The set is not a credible set.** It is a guaranteed enclosure under hard
bounds: it says where the state can be, and nothing of where it is likely
to be. Its center obeys a recursion of the Kalman filter's form, with the
covariances ``C / theta`` and ``R / (1 - theta)`` in place of a forecast and
an error covariance and the weight chosen afresh at every analysis. Its size
does not. A Kalman filter's covariance is the same whatever the data are;
here the ellipsoid of weight ``theta`` is scaled by one less the weighted
size of the innovation, so data that agree with the forecast's center leave
a larger set than data near the edge of what the bounds allow, and data
beyond that edge leave none.

**Inconsistent data.** When no state of the forecast set predicts the data
to within the error set, the record contradicts the bounds: the initial
set, an input set or an error set does not hold of what produced the data,
or the model is not the one that did. The analysis is then refused with an
:class:`InconsistentDataError` that names the observation; no set is
returned. The decision is the feasible set's own: the smallest value of the
forecast set's level function over the states that fit the data, found by a
one-dimensional root find, is compared with one, the value on the forecast
set's boundary, and the set is empty when it is more than ``1e-8`` above.
That value is reported for every analysis
(:attr:`SetMembershipResult.levels`): zero where the forecast's center fits
the data, and close to one where the data nearly contradict the bounds. A
value of infinity says that no state at all, in the forecast set or out of
it, predicts the data to within the error set; the filter asks that again
of the data alone before it refuses, and where a state does fit, or the
data are too large beside the error set for their own rounding to tell, it
reports that the search could not decide, by a ``ValueError`` that is not
an :class:`InconsistentDataError`.

The root find resolves the value to about its own tolerance, so two sets
that touch, or that overlap or miss by less than about ``1e-7`` in it, may
be taken either way. Taken as apart, they are refused as inconsistent.
Taken as meeting, they go to the analysis, whose own inequality then
decides. Where the weighted sum is above one at every state, the data are
refused as inconsistent after all. Where at the computed center it is
within its rounding of one, the analysis is refused by a ``ValueError``
that says the sets meet in less than the arithmetic resolves; so it is
where the feasible set's check, to a tolerance of its own, finds a point of
the set that the ellipsoid does not reach. Otherwise an ellipsoid is
returned, small beside the forecast set, and it holds whatever the two sets
share, as every other analysis does. Data that miss by less
than the root find resolves can so be given a set: it bounds an
intersection that is empty, and no state that satisfies the bounds lies
outside it, there being none.

**An accurate observation and the two criteria.** With more state variables
than data, a single weight cannot make the ellipsoid thin where the data
bind and keep it bounded where they do not: as ``theta`` falls the first
improves and the second is lost. The volume criterion still lets the set
collapse onto the error set in the observed directions: for ``m``
independent data of ``n`` state variables, as the error set shrinks, what
the analysis allows of the data is the error set widened by ``sqrt(n /
m)``. The trace criterion trades the two against each other, and what it
allows of the data narrows only as the square root of the error's width.
With as many independent data as state variables there is nothing to
trade, and under either criterion the analysis closes onto the error set.

**A direction nothing bounds, and why the trace is the default.** The
volume criterion gives the smaller set where the data and the dynamics
between them bound every direction of the state. A direction that neither
bounds it inflates: an analysis that narrows the observed directions gives
the forecast set a weight ``theta`` below one, and where the data say
nothing the family's ellipsoid is the forecast's widened by up to ``1 /
sqrt(theta)``. The volume criterion accepts that for the sake of the
product of the semi-axes at every analysis, and its ellipsoid about a sum
does the like at every forecast, so over a record the set grows
geometrically in that direction, and ends too thin to carry, when the
forecast or the analysis is refused. The trace criterion pays for a long
axis in proportion to its square, and keeps the set near the width the
bounds allow in that direction for as long as the record runs.

**How narrow an error set can be.** Against a narrow error set the
analysis is long where the data say nothing and thin where they bind. It is
carried as a precision and a covariance, and the two cannot both be held
once its squared semi-axes span more than about ten orders; the root find
behind the consistency decision gives out for error sets some eight orders
narrower than the forecast set. With a direction of the state unobserved
the span is the square of the ratio of the two sets' widths under the
volume criterion, which is therefore the first to stop, at four to five
orders. An analysis past what the arithmetic holds is refused, by a
``ValueError`` that names the observation and carries the feasible set's
own report: that its ellipsoid is flat or too thin to hold, that the two
sets meet in less than the arithmetic resolves, or that the consistency of
the data could not be decided. The same refusals meet a forecast set whose
extent differs by that many orders between directions of the state space's
inner product, as one the dynamics have all but collapsed in a component,
or one whose components carry units the inner product does not. An analysis
that is returned is covered by the bound above, however narrow the error
set.

**Cost.** The filter holds each ellipsoid's covariance as a matrix on the
state space, as :func:`~pygeoinf.geometry.convex.sum_of_ellipsoids` and the
feasible set's ellipsoid both do. With ``n`` the dimension of the state
space, a forecast applies the propagator, its adjoint and the covariance
``n`` times each and the propagator once more for the center; for a system
with an input it applies the input operator, its adjoint and the input
set's covariance ``n`` times each as well; and it takes the spectrum of an
``n`` by ``n`` matrix, after a scalar minimization over such matrices under
the volume criterion. An analysis finds the consistency value by a root
find, each step a solve of dimension ``n``; solves ``n + 1`` systems of
dimension ``n`` at each weight its search visits, of which there are tens;
and ends with one more solve for the gradient and four support values for
the check, each a root find of its own. It is a filter for a state space of
tens of dimensions, and it needs coordinates on it. The input spaces and
the data spaces need none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from ..algebra.operators import LinearOperator, require_coordinates
from ..algebra.spaces import HilbertSpace
from ..geometry.convex import _ROUNDING, Ball, Ellipsoid, sum_of_ellipsoids
from ..geometry.feasible import (
    EllipsoidResult,
    FeasiblePropertySet,
    Search,
    _NoCommonModel,
)
from ..numerics.solvers import LinearSolver, ModelSpace, SpectralFamilySolver
from ..probability.base import ProbabilityMeasure
from ..traits import Traits
from .kalman import _run_record
from .problem import AssimilationProblem
from .systems import AdditiveDrivenSystem, DynamicalSystem, _forward_interval

__all__ = [
    "InconsistentDataError",
    "SetMembershipFilter",
    "SetMembershipResult",
    "SetMembershipState",
]

Criterion = Literal["trace", "volume"]

#: The smallest eigenvalue of an ellipsoid's covariance, each basis vector
#: scaled by the half-width the ellipsoid has along it, as a fraction of the
#: largest, at or below which the filter does not carry the ellipsoid: its
#: extent in one direction is then under a hundred-thousandth of its extent
#: in another, and a precision and a covariance of that spread, each
#: rounded, stop inverting one another to the accuracy an ellipsoid asks.
_FLAT = 1.0e-10


class InconsistentDataError(ValueError):
    """An observation that no state within the bounds can have produced.

    Raised by an analysis whose forecast set and whose data, with their
    error set, share no state. One of the bounds the filter was given does
    not hold of the record, or the system or the observation is not the one
    that produced it.

    Attributes:
        index: which observation of the problem, counted from zero.
        time: its time.
        level: the smallest value of the forecast set's level function over
            the states that predict the data to within the error set. A
            state of the forecast set has at most one; infinity when no
            state at all predicts the data that closely.
    """

    def __init__(self, index: int, time: float, level: float, /) -> None:
        """
        Args:
            index: which observation of the problem, counted from zero.
            time: its time.
            level: the smallest value of the forecast set's level function
                over the states that fit the data.
        """
        self.index = int(index)
        self.time = float(time)
        self.level = float(level)
        super().__init__(
            f"Observation {self.index}, at time {self.time:g}, is inconsistent "
            "with the bounds: no state of the forecast set predicts its data "
            "to within the error set. The smallest value the forecast set's "
            "level function takes over the states that do is "
            f"{self.level:.9g}, and a state of the set has at most 1. The "
            "record violates a bound: the initial set, an input set or an "
            "error set up to this observation does not hold of what produced "
            "the data, or the system or an observation is not the one that "
            "did."
        )

    def __reduce__(self) -> tuple[Any, tuple[int, float, float]]:
        """What rebuilds it: the class and its three arguments, so that it
        copies, pickles and crosses a process pool."""
        return type(self), (self.index, self.time, self.level)


@dataclass(frozen=True, eq=False)
class SetMembershipResult:
    """What a set-membership filter made of a record.

    Every set is an :class:`~pygeoinf.geometry.convex.Ellipsoid` on the
    state space, carrying its covariance, and contains the state at its
    time provided the initial set, every input set and every error set
    hold. None is a credible set, and there is no evidence.

    Attributes:
        times: the observation times assimilated.
        forecasts: the set at each of those times given the data before it.
        analyses: the set at each of those times given the data up to and
            including it.
        analysis_results: for each analysis, what the feasible set's
            ellipsoid route reported of it: the weight ``theta`` it gave
            the forecast set against the data, whether the search for that
            weight converged, and how the ellipsoid was checked against the
            set it bounds.
        levels: for each observation, the smallest value of the forecast
            set's level function over the states that predict its data to
            within its error set. Zero where the forecast's center does;
            one where the two sets only touch. How much of what the
            forecast allowed the data used up.
        criterion: what each ellipsoid was made smallest in.
        output_times: the further times a set was asked for.
        outputs: the set at each of those, given the data at or before it:
            the analysis at an observation time, and otherwise a forecast
            from the last analysis before it.
    """

    times: tuple[float, ...]
    forecasts: tuple[Ellipsoid, ...]
    analyses: tuple[Ellipsoid, ...]
    analysis_results: tuple[EllipsoidResult, ...]
    levels: tuple[float, ...]
    criterion: str
    output_times: tuple[float, ...] = ()
    outputs: tuple[Ellipsoid, ...] = ()

    @property
    def weights(self) -> tuple[float, ...]:
        """The weight each analysis gave the forecast set against the data.

        One where the data cut nothing off the forecast set, and the
        analysis is the forecast; toward zero where the data decide the
        set.
        """
        return tuple(float(result.weight) for result in self.analysis_results)

    @property
    def converged(self) -> bool:
        """Whether every analysis found the smallest ellipsoid of its family.

        An analysis whose weight search ran out of its budget still
        contains the states the bounds allow, since every weight's
        ellipsoid does; it is larger than it need be.
        """
        return all(result.converged for result in self.analysis_results)

    def __repr__(self) -> str:
        return (
            f"SetMembershipResult({len(self.times)} observation times, "
            f"criterion {self.criterion!r})"
        )


def _bound(subset: Any, space: HilbertSpace, what: str, /) -> Ball | Ellipsoid:
    """A bound, once it is known to be one this filter can carry.

    Args:
        subset: what was given as the bound.
        space: the space it has to lie on.
        what: what it bounds, to open a refusal: ``"The prior"``.

    Returns:
        *subset*, a ball or an ellipsoid carrying its covariance.

    Raises:
        TypeError: if it is a measure, or a set that is neither a ball nor
            an ellipsoid.
        ValueError: if it lies on another space, or is an ellipsoid given
            by its precision alone.
    """
    if isinstance(subset, ProbabilityMeasure):
        raise TypeError(
            f"{what} is a measure ({type(subset).__name__}). A set-membership "
            "filter takes bounds: a Ball or an Ellipsoid the unknown is "
            "certain to lie in. A KalmanFilter takes Gaussian measures."
        )
    if not isinstance(subset, (Ball, Ellipsoid)):
        raise TypeError(
            f"{what} is a {type(subset).__name__}. A set-membership filter "
            "takes a Ball or an Ellipsoid, the sets whose images, sums and "
            "intersections it bounds by an ellipsoid."
        )
    if subset.domain != space:
        raise ValueError(f"{what} lies on {subset.domain!r}, not on {space!r}.")
    if isinstance(subset, Ellipsoid) and subset.covariance is None:
        raise ValueError(
            f"{what} is an ellipsoid given by its precision alone. The filter "
            "carries covariances through the propagators and the input "
            "operators: build it with Ellipsoid(..., covariance=)."
        )
    return subset


def _image_covariance(
    operator: LinearOperator | None,
    subset: Ball | Ellipsoid,
    /,
    *,
    n_jobs: int | None,
) -> np.ndarray:
    """The covariance of the image of a ball or an ellipsoid under an
    operator, ``A C A*``, as a component matrix on the operator's codomain;
    of the set itself when there is no operator."""
    covariance = subset.covariance
    if operator is not None:
        covariance = operator @ covariance @ operator.adjoint
    return np.array(covariance.matrix(form="components", n_jobs=n_jobs), dtype=float)


def _require_interior(
    space: HilbertSpace, matrices: Sequence[np.ndarray], what: str, why: str, /
) -> None:
    """Refuse an ellipsoid that is flat, before its covariance is inverted.

    The test is made on the sum of the covariances given, which is flat
    exactly when the smallest ellipsoid about their Minkowski sum is. Its
    Galerkin matrix is scaled to unit diagonal, each basis vector by the
    half-width the ellipsoid has along it, so that the answer is the same
    whatever the units of the state's components; the ellipsoid is
    refused when the smallest eigenvalue of that matrix is no more than
    ``1e-10`` of the largest.

    Args:
        space: the space the ellipsoid lies on.
        matrices: component matrices of the covariances whose sum is
            tested.
        what: the ellipsoid, to open the refusal.
        why: what makes it flat and what to do, to close it.

    Raises:
        ValueError: if a covariance has an entry that is not finite, or the
            sum has no extent in some direction, or too little beside its
            extent in another.
    """
    total = sum(matrices)
    if not np.all(np.isfinite(total)):
        raise ValueError(
            f"{what} has a covariance with entries that are not finite: a "
            "propagator, an input operator or a bound has overflowed or is "
            "not a number."
        )
    galerkin = space.gram_matrix() @ total
    galerkin = 0.5 * (galerkin + galerkin.T)
    widths = np.diag(galerkin)
    if np.all(widths > 0.0):
        roots = np.sqrt(widths)
        eigenvalues = np.linalg.eigvalsh(galerkin / np.outer(roots, roots))
        if eigenvalues[0] > _FLAT * eigenvalues[-1]:
            return
    raise ValueError(
        f"{what} is flat, or too thin to carry: its extent in some direction "
        "of the state space is nothing, or under a hundred-thousandth of its "
        "extent in another, where a precision and a covariance cannot both "
        f"be held. {why}"
    )


def _shielded(operator: LinearOperator, /) -> LinearOperator:
    """The operator, handed a copy of whatever it is applied to.

    One that works in place then overwrites the copy, and not the center of
    a set already handed out or a vector a solve is still using.
    """
    domain, codomain = operator.domain, operator.codomain
    return LinearOperator.from_callables(
        domain,
        codomain,
        lambda x: operator(domain.copy(x)),
        adjoint=lambda y: operator.adjoint(codomain.copy(y)),
    )


def _least_misfit(
    forward: LinearOperator, error: Ball | Ellipsoid, data: Any, /
) -> tuple[float, float]:
    """The least any state leaves of the data's error, and how well that is
    known.

    The minimum over every state ``x`` of the error set's norm of ``d - H
    x``, the root of its level function, by the normal equations on the
    state space's basis: at most one exactly when some state, in the
    forecast set or not, predicts the data to within the error set. With it
    comes the rounding of the difference it is the norm of, a few units in
    the last place of the data and of the prediction in the same norm.
    """
    space, data_space = forward.domain, forward.codomain
    precision = error.precision

    def norm(vector: Any) -> float:
        return float(
            np.sqrt(max(data_space.inner_product(precision(vector), vector), 0.0))
        )

    images = [forward(space.basis_vector(j)) for j in range(space.dim)]
    weighted = [precision(image) for image in images]
    centered = data_space.subtract(data, error.center)
    target = precision(centered)
    normal = np.array(
        [[data_space.inner_product(a, b) for b in weighted] for a in images]
    )
    moment = np.array([data_space.inner_product(a, target) for a in images])
    if not (np.all(np.isfinite(normal)) and np.all(np.isfinite(moment))):
        return float("nan"), float("nan")
    scale = np.sqrt(np.where(np.diag(normal) > 0.0, np.diag(normal), 1.0))
    solution = np.linalg.lstsq(
        normal / np.outer(scale, scale), moment / scale, rcond=None
    )[0]
    fitted = data_space.zero()
    for image, value in zip(images, solution / scale):
        fitted = data_space.add(fitted, data_space.scale(float(value), image))
    resolution = (
        _ROUNDING * float(np.finfo(float).eps) * (norm(centered) + norm(fitted))
    )
    return norm(data_space.subtract(centered, fitted)), resolution


def _matrix_operator(space: HilbertSpace, matrix: np.ndarray, /) -> LinearOperator:
    """A covariance on the state space, from its component matrix."""
    return LinearOperator.from_matrix(
        space,
        space,
        matrix,
        form="components",
        traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
    )


def _transition(
    problem: AssimilationProblem, t: float, s: float, /
) -> tuple[LinearOperator, LinearOperator | None, Ball | Ellipsoid | None]:
    """The propagator from ``s`` to ``t``, the operator the input enters
    through, and the set the input lies in; None twice for a system with no
    input."""
    propagator = problem.propagator(t, s)
    if not isinstance(propagator, LinearOperator):
        raise TypeError(
            f"The evolution from {s:g} to {t:g} is not linear "
            f"({type(propagator).__name__}); a set-membership filter carries "
            "an ellipsoid through linear evolutions only."
        )
    if not problem.is_driven:
        return propagator, None, None
    system = problem.system
    if isinstance(system, DynamicalSystem):
        enter = LinearOperator.identity(problem.state_space)
    elif isinstance(system, AdditiveDrivenSystem):
        enter = system.input_operator(t, s)
    else:
        evolution = problem.evolution(t, s)
        enter = evolution @ evolution.domain.inclusion(1)
    bound = _bound(
        problem.process_error(t, s),
        enter.domain,
        f"The process uncertainty from {s:g} to {t:g}",
    )
    return propagator, enter, bound


@dataclass(frozen=True, eq=False)
class _Cycle:
    """One observation assimilated."""

    time: float
    forecast: Ellipsoid
    result: EllipsoidResult
    level: float


class SetMembershipState:
    """A set-membership filter part of the way through a record.

    It holds the ellipsoid the state is known to lie in given the
    observations assimilated so far, and is advanced one observation at a
    time by :meth:`analyze`. The counterpart of a
    :class:`~pygeoinf.assimilation.kalman.FilterState` for a filter whose
    answers are sets: it has no measure and no evidence.
    """

    def __init__(self, membership: "SetMembershipFilter", /) -> None:
        """
        Args:
            membership: the filter this is a run of.
        """
        self._filter = membership
        self._ellipsoid = membership._initial
        self._time = membership.problem.start
        self._cycles: list[_Cycle] = []
        self._ahead: tuple[float, Ellipsoid] | None = None

    @property
    def time(self) -> float:
        """The time of the last observation assimilated, or the start time."""
        return self._time

    @property
    def ellipsoid(self) -> Ellipsoid:
        """The set the state at :attr:`time` lies in, given the data so far."""
        return self._ellipsoid

    @property
    def count(self) -> int:
        """How many observations have been assimilated."""
        return len(self._cycles)

    @property
    def next_time(self) -> float | None:
        """The time of the next observation, or None when there is none."""
        times = self._filter.problem.times
        return times[self.count] if self.count < len(times) else None

    def _step(self, t: float, /) -> Ellipsoid:
        """The forecast at ``t``; kept, so that a forecast asked for and
        then assimilated is made once."""
        if t == self._time:
            return self._ellipsoid
        if self._ahead is None or self._ahead[0] != t:
            self._ahead = (t, self._advance(t))
        return self._ahead[1]

    def _advance(self, t: float, /) -> Ellipsoid:
        """The ellipsoid about the states reachable at ``t``, a later time."""
        membership = self._filter
        problem = membership.problem
        space = problem.state_space
        n_jobs = membership.n_jobs
        current = self._ellipsoid
        propagator, enter, bound = _transition(problem, t, self._time)
        # The operators are handed copies: one that works in place must not
        # reach the center of a set already handed out.
        center = propagator(space.copy(current.center))
        if bound is not None:
            center = space.add(center, enter(enter.domain.copy(bound.center)))
        # Asked before a covariance is assembled: what assembles it need not
        # survive a value that is not finite, nor say what it met.
        if not np.isfinite(space.squared_norm(center)):
            raise ValueError(
                f"The center of the forecast set at time {t:g} is not finite: "
                "the propagator, the input operator or the center of the "
                "input set has overflowed or is not a number."
            )
        matrices = [_image_covariance(propagator, current, n_jobs=n_jobs)]
        if bound is not None:
            matrices.append(_image_covariance(enter, bound, n_jobs=n_jobs))
        what = f"The forecast set at time {t:g}"
        why = (
            f"The propagator from {self._time:g} takes some direction of the "
            "state to nothing, or to nothing beside what the input set adds "
            "in another, and no input set restores it; the next step needs a "
            "set with an interior of comparable extent in every direction."
        )
        _require_interior(space, matrices, what, why)
        # A summand with no extent, the image of a point, is left out by the
        # sum, and the sum of what remains, if it is one ellipsoid, is that
        # ellipsoid.
        try:
            return sum_of_ellipsoids(
                space,
                [_matrix_operator(space, matrix) for matrix in matrices],
                center=center,
                criterion=membership.criterion,
            )
        except ValueError as error:
            raise ValueError(
                f"{what} could not be held as an ellipsoid. The sum of "
                f"ellipsoids reports: {error} {why}"
            ) from error

    def forecast(self, t: float, /) -> Ellipsoid:
        """The set the state at a time lies in, given the data so far.

        The image of the current set under the propagator over the whole
        interval, and, for a system with an input, the smallest ellipsoid
        of its family about the sum of that image and the image of the
        interval's input set. Exact without an input; an outer bound with
        one. The state is not advanced: any number of times may be asked
        for.

        Args:
            t: the time forecast to, no earlier than :attr:`time`.

        Returns:
            The ellipsoid at ``t``; :attr:`ellipsoid` itself when ``t`` is
            :attr:`time`.

        Raises:
            ValueError: if ``t`` is not a finite number, or precedes
                :attr:`time`; if the interval's input set lies on another
                space or is an ellipsoid without a covariance; or if the
                forecast set is flat or too thin to carry, as under a
                propagator that takes a direction to nothing, or to nothing
                beside what the input adds in another, with no input set to
                restore it.
            TypeError: if the evolution over the interval is not linear, or
                its process uncertainty is a measure or a set that is
                neither a ball nor an ellipsoid.
        """
        t, _ = _forward_interval("A forecast", t, self._time)
        return self._step(t)

    def analyze(self, data: Any, /) -> Ellipsoid:
        """Assimilate the next observation, and advance to its time.

        The forecast set at the observation's time is intersected with the
        states that predict the data to within the observation's error set,
        and the smallest ellipsoid of the feasible set's family about that
        intersection is returned. When the intersection is empty the state
        is left where it was.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The ellipsoid the state at that time lies in, given the data up
            to and including it.

        Raises:
            InconsistentDataError: if no state of the forecast set predicts
                the data to within the error set.
            ValueError: if every observation has been assimilated; if the
                data are not a vector of the data space, or not finite; if
                the forecast set is flat or too thin to carry; if the
                feasible set cannot decide whether the data are consistent;
                or if its ellipsoid is too thin to hold, or the two sets
                meet in less than the arithmetic resolves.
        """
        membership = self._filter
        problem = membership.problem
        index = self.count
        if index >= len(problem.times):
            raise ValueError(
                f"All {len(problem.times)} observations of the problem have "
                "been assimilated; there is no next one."
            )
        time = problem.times[index]
        forecast = self._step(time)
        forward_problem = problem.forward_problems[index]
        data_space = forward_problem.data_space
        expected = np.shape(data_space.zero())
        if isinstance(data_space.zero(), np.ndarray) and np.shape(data) != expected:
            raise ValueError(
                f"The data of observation {index}, at time {time:g}, have "
                f"shape {np.shape(data)}, and a vector of its data space has "
                f"shape {expected}."
            )
        if not np.isfinite(data_space.squared_norm(data)):
            raise ValueError(
                f"The data of observation {index}, at time {time:g}, are not finite."
            )
        # The observation is handed copies: one that works in place must
        # not reach the center of the forecast set.
        forward = _shielded(forward_problem.forward_operator)
        feasible = FeasiblePropertySet(
            forward,
            LinearOperator.identity(problem.state_space),
            forecast,
            data,
            noise=forward_problem.error,
            solver=membership.solver,
        )
        # The search the ellipsoid route makes for itself, so that the one
        # root find serves both.
        search = Search(solver=ModelSpace(None))
        undecided = (
            f"Whether the data of observation {index}, at time {time:g}, are "
            "consistent with the bounds could not be decided"
        )
        try:
            level = float(feasible.feasibility_result(via=search).level)
        except ValueError as error:
            raise ValueError(
                f"{undecided}. The feasible set's search reports: {error}"
            ) from error
        if np.isnan(level):
            raise ValueError(
                f"{undecided}: the observation or its error set gives values "
                "that are not numbers."
            )
        if np.isinf(level):
            # The search found no state at all that fits the data. That is
            # asked again of the data alone, where it can be answered.
            misfit, resolution = _least_misfit(forward, forward_problem.error, data)
            if not misfit > 1.0 + resolution:
                raise ValueError(
                    f"{undecided}. The feasible set's search found no state "
                    "that predicts the data to within the error set, and one "
                    "exists, or the arithmetic cannot tell: the least any "
                    "state leaves of the error is "
                    f"{misfit:.6g} of the error set's radius, known to "
                    f"{resolution:.2g}. The search fails this way where the "
                    "error set is many orders narrower than the forecast "
                    "set or than the data themselves."
                )
            raise InconsistentDataError(index, time, level)
        if feasible.is_empty(via=search):
            raise InconsistentDataError(index, time, level)
        try:
            result = feasible.outer_ellipsoid_result(
                criterion=membership.criterion,
                via="s_procedure",
                n_jobs=membership.n_jobs,
            )
        except _NoCommonModel as error:
            raise InconsistentDataError(index, time, level) from error
        except ValueError as error:
            raise ValueError(
                f"The analysis of observation {index}, at time {time:g}, "
                "could not bound the states that fit the data by an "
                f"ellipsoid. The feasible set's ellipsoid reports: {error} "
                "Among the causes in a filter: an error set many orders "
                "narrower than the forecast set; a forecast set and data "
                "that barely meet; a forecast set whose extent in the state "
                "space's inner product differs by many orders between "
                "directions, as one the dynamics have all but collapsed in "
                "a component or one whose components have units the inner "
                "product does not carry. A report that the set is empty is "
                "at odds with the search that found it not to be, which "
                "happens under the same strains."
            ) from error
        self._cycles.append(_Cycle(time, forecast, result, level))
        self._ellipsoid, self._time, self._ahead = result.ellipsoid, time, None
        return result.ellipsoid

    def result(self) -> SetMembershipResult:
        """What has been assimilated so far, as a :class:`SetMembershipResult`."""
        cycles = self._cycles
        return SetMembershipResult(
            times=tuple(cycle.time for cycle in cycles),
            forecasts=tuple(cycle.forecast for cycle in cycles),
            analyses=tuple(cycle.result.ellipsoid for cycle in cycles),
            analysis_results=tuple(cycle.result for cycle in cycles),
            levels=tuple(cycle.level for cycle in cycles),
            criterion=self._filter.criterion,
        )

    def __repr__(self) -> str:
        return (
            f"SetMembershipState(time {self._time:g}, {self.count} observations "
            "assimilated)"
        )


class SetMembershipFilter:
    """The set-membership filter of a linear problem with ellipsoidal bounds.

    A sequential estimator whose answer at each time is a set: an ellipsoid
    that contains the state provided the initial state lies in the prior
    set, the input of every interval in its set, and the error of every
    observation in its set. It is called on a record, and stepped by hand
    through :meth:`start`, as a
    :class:`~pygeoinf.assimilation.kalman.Filter` is, and is not one: a
    filter's answers are measures.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: Ball | Ellipsoid,
        /,
        *,
        criterion: Criterion = "trace",
        solver: LinearSolver | None = None,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            problem: the system, the set its inputs lie in and its
                observations, every evolution and observation linear. The
                process uncertainty and every observation's error are
                balls, or ellipsoids carrying their covariances; a system
                with no input has no process uncertainty.
            prior: the set the state at the start time lies in, a ball or
                an ellipsoid carrying its covariance, on the state space.
            criterion: what every ellipsoid is made smallest in, among
                those of its family: ``"trace"``, the sum of its squared
                semi-axes in the state space's inner product, or
                ``"volume"``. The trace depends on that inner product, and
                so on the relative units of the state's components where
                they are not of one kind; the volume does not. The volume
                gives the smaller set where the data and the dynamics
                between them bound every direction of the state, and
                inflates a direction that neither bounds by a factor at
                each analysis, so that over a record the set grows
                geometrically there; the trace keeps it near the width the
                bounds allow.
            solver: how the analysis inverts the systems of its weighted
                family, ``theta C^-1 + (1 - theta) H* R^-1 H`` on the state
                space. By default a
                :class:`~pygeoinf.numerics.solvers.SpectralFamilySolver`
                that drops no direction, which diagonalizes the family once
                for an analysis and then answers at every weight: the state
                space is small enough for a matrix on it, and the search
                visits tens of weights. It is the only solver used: one an
                observation of the problem carries is for another system,
                the normal equations of a filter that conditions a measure,
                and is not read here.
            n_jobs: workers for the applications of the propagator and of
                the input operator that assemble a forecast's covariance,
                and for the independent solves of an analysis. Serial by
                default; see :mod:`pygeoinf.parallel`.

        Raises:
            TypeError: if the system is a stochastic one, or an evolution
                or an observation is not linear; if the prior, the process
                uncertainty or an observation's error is a measure, for
                which there is the Kalman filter, or a set that is neither
                a ball nor an ellipsoid; or if the state space has no
                coordinates.
            ValueError: if a set lies on the wrong space or is an ellipsoid
                without a covariance; if the prior is flat, a ball of no
                radius included; if the system has inputs and the problem
                no set for them; if an observation has no error or one of
                no radius, which is exact data; or if the criterion is
                neither of the two.
        """
        if criterion not in ("trace", "volume"):
            raise ValueError(
                f"The criterion is 'trace' or 'volume'; got {criterion!r}."
            )
        space = problem.state_space
        if problem.is_stochastic:
            raise TypeError(
                "A set-membership filter carries an ellipsoid through the "
                "propagator and the input operator of a linear system, and a "
                "StochasticSystem offers only draws of the next state. Pose "
                "the system as an AdditiveDrivenSystem, its input confined to "
                "a set."
            )
        require_coordinates(space)
        prior = _bound(prior, space, "The prior")
        if problem.is_driven and not problem.has_process_error:
            raise ValueError(
                "The system has inputs and the problem no set for them, so "
                "nothing bounds the states it can reach: give the problem a "
                "process_error, a Ball or an Ellipsoid on the input space."
            )
        if not problem.is_linear:
            raise TypeError(
                "A set-membership filter carries an ellipsoid through linear "
                "evolutions and linear observations, and not all of this "
                "problem's are linear. The image of an ellipsoid under any "
                "other map is no ellipsoid."
            )
        for index, forward_problem in enumerate(problem.forward_problems):
            exact = not forward_problem.has_error
            if not exact:
                error = _bound(
                    forward_problem.error,
                    forward_problem.data_space,
                    f"The error of observation {index}",
                )
                exact = isinstance(error, Ball) and error.radius == 0.0
            if exact:
                raise ValueError(
                    f"Observation {index} has no error, or an error set of no "
                    "radius. Exact data confine the state to a flat set, "
                    "which no ellipsoid on the state space is: give the "
                    "observation a Ball or an Ellipsoid its error lies in."
                )
        for t, s in problem.intervals:
            _transition(problem, t, s)
        self._problem = problem
        self._prior = prior
        self._criterion = criterion
        self._solver = SpectralFamilySolver(rtol=0.0) if solver is None else solver
        self._n_jobs = n_jobs
        matrix = _image_covariance(None, prior, n_jobs=n_jobs)
        why = (
            "A set with an interior of comparable extent in every direction "
            "is needed: a ball of positive radius, or an ellipsoid whose "
            "covariance is positive definite."
        )
        _require_interior(space, [matrix], "The prior", why)
        # The prior as the filter holds every set: an ellipsoid whose
        # covariance is a matrix, about a center of its own, widened by the
        # rounding of that matrix so that it holds the set as given.
        try:
            self._initial = sum_of_ellipsoids(
                space,
                [_matrix_operator(space, matrix)],
                center=space.copy(prior.center),
            )
        except ValueError as error:
            raise ValueError(
                "The prior could not be held as an ellipsoid. The sum of "
                f"ellipsoids reports: {error} {why}"
            ) from error

    @property
    def problem(self) -> AssimilationProblem:
        """The system, the sets its inputs lie in and its observations."""
        return self._problem

    @property
    def prior(self) -> Ball | Ellipsoid:
        """The set the state at the start time lies in, as given."""
        return self._prior

    @property
    def criterion(self) -> str:
        """What every ellipsoid is made smallest in: ``"trace"`` or
        ``"volume"``."""
        return self._criterion

    @property
    def solver(self) -> LinearSolver:
        """How the analysis inverts the systems of its weighted family."""
        return self._solver

    @property
    def n_jobs(self) -> int | None:
        """The workers for a forecast's operator applications and an
        analysis's solves; None for serial."""
        return self._n_jobs

    def start(self) -> SetMembershipState:
        """A new run of the filter, at the start time with no data.

        Returns:
            The state, holding the prior set as an ellipsoid whose
            covariance is a matrix.
        """
        return SetMembershipState(self)

    def __call__(
        self,
        data: Sequence[Any],
        /,
        *,
        output_times: Sequence[float] | None = None,
    ) -> SetMembershipResult:
        """Run over a record.

        Args:
            data: the data of the observations, in time order: one vector
                for each observation of the problem, or for the first few
                of them.
            output_times: further times at which the set is wanted, each a
                finite number no earlier than the start. The set returned
                for one rests on the data at or before it, so after the
                last data it is a forecast. Asking for them does not
                change the run.

        Returns:
            The forecasts, the analyses, what each analysis reported, and
            the outputs.

        Raises:
            InconsistentDataError: at the first observation whose data no
                state within the bounds can have produced.
            ValueError: if there are more data than observations, or an
                output time precedes the start or is not a finite number;
                or whatever :meth:`SetMembershipState.forecast` and
                :meth:`SetMembershipState.analyze` refuse.
        """
        return _run_record(self._problem, self.start, data, output_times)

    def __repr__(self) -> str:
        return f"SetMembershipFilter({self._problem!r}, criterion={self._criterion!r})"
