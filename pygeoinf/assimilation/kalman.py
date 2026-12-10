r"""
The Kalman filter and smoother: the exact sequential answer for a linear
system with Gaussian uncertainties.

**A filter is a kind of estimator of its own.** An estimator maps data to one
answer. A filter takes the data in time order, and its answer at each
observation time is conditioned on the data up to that time and no later: a
family of measures, each conditioned on different data. :class:`Filter` is
that kind. Called on a whole record it returns a :class:`FilterResult`; for
data that arrive one at a time, :meth:`Filter.start` returns a
:class:`FilterState` to be stepped by hand::

    kalman = KalmanFilter(problem, prior, covariance=DenseCovariance())
    result = kalman(data)                        # the whole record
    result.analyses[-1], result.log_evidence

    state = kalman.start()                       # or one observation at a time
    for datum in data:
        ahead = state.forecast(state.next_time)  # the law before the data
        state.analyze(datum)                     # and after them

:class:`KalmanFilter` alternates two steps. With ``Phi`` the propagator over
an interval, ``Q`` the covariance of what the forcing adds over it, ``H`` an
observation and ``R`` the covariance of its error,

.. code-block:: text

    forecast   m_f = Phi m_a,                  P_f = Phi P_a Phi* + Q
    analysis   m_a = m_f + G S^-1 (d - H m_f), P_a = P_f - G S^-1 G*,
               G = P_f H*,   S = H G + R

**The analysis is done in the data space.** ``S`` has the dimension of one
observation's data and is the only thing inverted. The other form of the
update inverts ``P_f``, a trace-class operator on a function space, whose
inverse is unbounded. The **evidence** of the record is accumulated from the
one-step predictions, ``log p(d) = sum_k log N(d_k; H_k m_f, S_k)``, each
term the density of an observation's data under what the filter predicted
for them.

``S`` has to be invertible. With an error whose covariance has full rank it
is. An observation with no error is taken where ``H P_f H*`` is invertible
by itself, and conditions the state on its data exactly. Where it is not,
because exact data repeat one another or the forecast already holds some
combination of them certain, the analysis is refused: ``S`` is tested
before it is factorized, with each datum scaled by its own standard
deviation so that the test is the same in any units, and is taken as
singular when the smallest eigenvalue of that matrix is no more than
``1e-12`` of the largest. Rounding would otherwise leave a factorization to
fail on some records and to divide by the residue on others.

How the covariance is held between steps is a choice the filter does not
make: see :mod:`pygeoinf.assimilation.covariance`.

**The smoother is an ordinary measure estimator.** :class:`KalmanSmoother`
maps the whole record to one measure, the law of the trajectory given all of
the data, a :class:`SmoothedTrajectory`. It runs the filter forward and then
a recursion backward, in the form of Bryson and Frazier: an adjoint vector
and an adjoint covariance are carried back through the adjoints of the
observations and of the propagators,

.. code-block:: text

    before the data at k     l~ = -H* S^-1 v + C* l^      L~ = H* S^-1 H + C* L^ C
    back over an interval    l^ = Phi* l~                  L^ = Phi* L~ Phi

with ``v`` the innovation, ``C = I - G S^-1 H``, and both zero after the last
data; and the smoothed law at a time is the forecast there corrected by
them,

.. code-block:: text

    m_s = m_f - P_f l~,          P_s = P_f - P_f L~ P_f.

Nothing is inverted but the ``S`` the filter already inverted. The form of
Rauch, Tung and Striebel gives the same law through ``P_a Phi* P_f^-1``, and
the inverse of a forecast covariance is what a function space does not have.
Every adjoint is the adjoint of an operator between Hilbert spaces, taken in
their own inner products; it is the transpose of a matrix only where the
basis is orthonormal.

On a linear problem with Gaussian measures all of this is exact, and equal to
the weak-constraint batch posterior of
:meth:`~pygeoinf.assimilation.problem.AssimilationProblem.batch_problem`:
that posterior pushed to the last state is the filter's last analysis, pushed
to the trajectory it is the smoother's answer, and its evidence is the
filter's.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Sequence

from ..algebra.direct_sum import DirectSum
from ..algebra.operators import LinearOperator, require_coordinates
from ..algebra.spaces import HilbertSpace
from ..inference.estimators import MeasureEstimator, _PushedMeasureEstimator
from ..probability.base import ProbabilityMeasure
from ..probability.gaussian import GaussianMeasure
from ..traits import Traits
from .covariance import CovarianceRepresentation, _Update
from .problem import AssimilationProblem
from .systems import AdditiveDrivenSystem, DynamicalSystem, _forward_interval

__all__ = [
    "Filter",
    "FilterResult",
    "FilterState",
    "KalmanFilter",
    "KalmanSmoother",
    "SmoothedTrajectory",
]

_CHOICES = (
    "ExactCovariance(), which compresses nothing and whose cost grows with "
    "the number of cycles; DenseCovariance(), a matrix assembled at every "
    "step; or LowRankCovariance(background, rank=...), a fixed background "
    "plus a departure of low rank"
)


@dataclass(frozen=True, eq=False)
class FilterResult:
    """What a filter made of a record.

    Attributes:
        times: the observation times assimilated.
        forecasts: the law of the state at each of those times given the
            data before it.
        analyses: the law at each of those times given the data up to and
            including it.
        log_evidence: the log density of the data assimilated, the sum of
            *log_evidence_increments*. It is the evidence of the record
            when the filter's covariance representation is exact. Under one
            that truncates, a
            :class:`~pygeoinf.assimilation.covariance.LowRankCovariance`
            at a rank that drops something, it is the evidence of a model
            with the covariances held: neither the evidence of the record
            nor a bound on it.
        log_evidence_increments: for each observation, the log density of
            its data under the filter's forecast of them, made with the
            covariance as it was held.
        output_times: the further times a law was asked for.
        outputs: the law of the state at each of those, given the data at or
            before it: the analysis at an observation time, and otherwise a
            forecast from the last analysis before it.
    """

    times: tuple[float, ...]
    forecasts: tuple[ProbabilityMeasure, ...]
    analyses: tuple[ProbabilityMeasure, ...]
    log_evidence: float
    log_evidence_increments: tuple[float, ...]
    output_times: tuple[float, ...] = ()
    outputs: tuple[ProbabilityMeasure, ...] = ()

    def __repr__(self) -> str:
        return (
            f"FilterResult({len(self.times)} observation times, "
            f"log evidence {self.log_evidence:.6g})"
        )


class FilterState(ABC):
    """A filter part of the way through a record.

    It holds the law of the state given the observations assimilated so far,
    and is advanced one observation at a time by :meth:`analyze`.
    """

    @property
    @abstractmethod
    def time(self) -> float:
        """The time of the last observation assimilated, or the start time."""

    @property
    @abstractmethod
    def measure(self) -> ProbabilityMeasure:
        """The law of the state at :attr:`time`, given the data so far."""

    @property
    @abstractmethod
    def count(self) -> int:
        """How many observations have been assimilated."""

    @property
    @abstractmethod
    def next_time(self) -> float | None:
        """The time of the next observation, or None when there is none."""

    @property
    @abstractmethod
    def log_evidence(self) -> float:
        """The log density of the data assimilated so far."""

    @abstractmethod
    def forecast(self, t: float, /) -> ProbabilityMeasure:
        """The law of the state at a time, given the data so far.

        The state is not advanced: any number of times may be asked for.

        Args:
            t: the time forecast to, no earlier than :attr:`time`.

        Returns:
            The law of the state at ``t``; :attr:`measure` itself when ``t``
            is :attr:`time`.
        """

    @abstractmethod
    def analyze(self, data: Any, /) -> ProbabilityMeasure:
        """Assimilate the next observation, and advance to its time.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The law of the state at that observation's time, given the data
            up to and including it.
        """

    @abstractmethod
    def result(self) -> FilterResult:
        """What has been assimilated so far, as a :class:`FilterResult`."""


class Filter(ABC):
    """A sequential estimator: data in time order, to a family of measures.

    A subclass says how one step is made, through the :class:`FilterState`
    its :meth:`start` returns. Calling the filter on a whole record is a
    loop over that state.
    """

    @property
    @abstractmethod
    def problem(self) -> AssimilationProblem:
        """The system, its process uncertainty and its observations."""

    @abstractmethod
    def start(self) -> FilterState:
        """A new run of the filter, at the start time with no data."""

    def __call__(
        self,
        data: Sequence[Any],
        /,
        *,
        output_times: Sequence[float] | None = None,
    ) -> FilterResult:
        """Run over a record.

        Args:
            data: the data of the observations, in time order: one vector
                for each observation of the problem, or for the first few
                of them.
            output_times: further times at which the law of the state is
                wanted, each a finite number no earlier than the start. The
                law returned for one is conditioned on the data at or
                before it, so after the last data it is a prediction.

        Returns:
            The forecasts, the analyses, the evidence and the outputs.

        Raises:
            ValueError: if there are more data than observations, or an
                output time precedes the start or is not a finite number.
        """
        problem = self.problem
        data = tuple(data)
        times = problem.times
        if len(data) > len(times):
            raise ValueError(
                f"The problem has {len(times)} observations and "
                f"{len(data)} data vectors were given."
            )
        wanted = [] if output_times is None else [float(time) for time in output_times]
        if any(time < problem.start for time in wanted):
            raise ValueError(
                f"An output time precedes the start time {problem.start:g}; "
                "a filter says nothing of the state before its prior."
            )
        # Asked before the record is run, and not at the forecast it would
        # reach last: a NaN is in no order with the observation times.
        for time in wanted:
            _forward_interval("A forecast", time, problem.start)
        pending = sorted(range(len(wanted)), key=wanted.__getitem__)
        outputs: list[ProbabilityMeasure | None] = [None] * len(wanted)
        state = self.start()
        for time, datum in zip(times, data):
            while pending and wanted[pending[0]] < time:
                index = pending.pop(0)
                outputs[index] = state.forecast(wanted[index])
            state.analyze(datum)
        for index in pending:
            outputs[index] = state.forecast(wanted[index])
        return replace(
            state.result(), output_times=tuple(wanted), outputs=tuple(outputs)
        )


def _transition(
    problem: AssimilationProblem, t: float, s: float, /
) -> tuple[LinearOperator, GaussianMeasure | None]:
    """The propagator from ``s`` to ``t`` and the law of what the input adds
    to the state over the interval; None for a system with no input."""
    propagator = problem.propagator(t, s)
    if not isinstance(propagator, LinearOperator):
        raise TypeError(
            f"The evolution from {s:g} to {t:g} is not linear "
            f"({type(propagator).__name__}); a Kalman filter carries a "
            "Gaussian through linear evolutions only."
        )
    if not problem.is_driven:
        return propagator, None
    noise = problem.process_error(t, s)
    if not isinstance(noise, GaussianMeasure):
        raise TypeError(
            "A Kalman filter needs a Gaussian measure for the process "
            f"uncertainty; over the interval from {s:g} to {t:g} it is a "
            f"{type(noise).__name__}."
        )
    if noise.covariance is None:
        raise ValueError(
            f"The process noise from {s:g} to {t:g} has no covariance "
            "operator; a forecast adds one to the covariance it carries."
        )
    system = problem.system
    if isinstance(system, DynamicalSystem):
        return propagator, noise
    if isinstance(system, AdditiveDrivenSystem):
        enter = system.input_operator(t, s)
        return propagator, noise if enter.is_identity else noise.push_forward(enter)
    evolution = problem.evolution(t, s)
    return propagator, noise.push_forward(evolution @ evolution.domain.inclusion(1))


@dataclass(frozen=True, eq=False)
class _Cycle:
    """One observation assimilated: the interval before it and the update."""

    time: float
    propagator: LinearOperator | None
    forecast: GaussianMeasure
    update: _Update
    analysis: GaussianMeasure


class _KalmanState(FilterState):
    """The Kalman filter after some of its observations."""

    def __init__(self, kalman: "KalmanFilter", /) -> None:
        self._filter = kalman
        self._initial = kalman.covariance._initial(kalman.prior)
        self._measure = self._initial
        self._time = kalman.problem.start
        self._cycles: list[_Cycle] = []
        self._ahead: tuple[float, LinearOperator | None, GaussianMeasure] | None = None

    @property
    def time(self) -> float:
        """The time of the last observation assimilated, or the start time."""
        return self._time

    @property
    def measure(self) -> GaussianMeasure:
        """The law of the state at :attr:`time`, given the data so far."""
        return self._measure

    @property
    def count(self) -> int:
        """How many observations have been assimilated."""
        return len(self._cycles)

    @property
    def next_time(self) -> float | None:
        """The time of the next observation, or None when there is none."""
        times = self._filter.problem.times
        return times[self.count] if self.count < len(times) else None

    @property
    def log_evidence(self) -> float:
        """The log density of the data assimilated so far."""
        return float(sum(cycle.update.log_evidence for cycle in self._cycles))

    def _step(self, t: float, /) -> tuple[LinearOperator | None, GaussianMeasure]:
        """The propagator to ``t`` and the forecast there; kept, so that a
        forecast asked for and then assimilated is made once."""
        if t == self._time:
            return None, self._measure
        if self._ahead is None or self._ahead[0] != t:
            self._ahead = (t, *self._advance(t))
        return self._ahead[1], self._ahead[2]

    def _advance(self, t: float, /) -> tuple[LinearOperator, GaussianMeasure]:
        """The operator that carries the covariance to ``t``, a later time,
        and the forecast there."""
        kalman = self._filter
        propagator, noise = _transition(kalman.problem, t, self._time)
        return propagator, kalman.covariance._forecast(self._measure, propagator, noise)

    def _condition(
        self, forecast: GaussianMeasure, index: int, data: Any, /
    ) -> _Update:
        """The analysis of a forecast with the data of one observation."""
        kalman = self._filter
        return _Update(
            forecast,
            kalman.problem.forward_problems[index],
            data,
            solver=kalman.solver,
            n_jobs=kalman.covariance.n_jobs,
        )

    def forecast(self, t: float, /) -> GaussianMeasure:
        """The law of the state at a time, given the data so far.

        Formed from the last analysis by one step over the whole interval,
        with that interval's propagator and process noise. The state is not
        advanced.

        Args:
            t: the time forecast to, no earlier than :attr:`time`.

        Returns:
            The Gaussian law of the state at ``t``, held as the filter's
            covariance representation holds it; :attr:`measure` itself when
            ``t`` is :attr:`time`.

        Raises:
            ValueError: if ``t`` is not a finite number, or precedes
                :attr:`time`.
            TypeError: if the evolution over the interval is not linear, or
                its process uncertainty not a Gaussian measure.
        """
        t, _ = _forward_interval("A forecast", t, self._time)
        return self._step(t)[1]

    def analyze(self, data: Any, /) -> GaussianMeasure:
        """Assimilate the next observation, and advance to its time.

        The forecast at the observation's time is conditioned on the data in
        the data-space form, and the log density of the data under the
        forecast of them is added to the evidence.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The Gaussian law of the state at that time, given the data up
            to and including it.

        Raises:
            ValueError: if every observation has been assimilated; or if
                ``S`` is singular, to rounding: the forecast and the error
                of the data together leave some combination of the data
                certain, as when exact data repeat one another.
        """
        kalman = self._filter
        problem = kalman.problem
        index = self.count
        if index >= len(problem.times):
            raise ValueError(
                f"All {len(problem.times)} observations of the problem have "
                "been assimilated; there is no next one."
            )
        time = problem.times[index]
        propagator, forecast = self._step(time)
        update = self._condition(forecast, index, data)
        analysis = kalman.covariance._analysis(update)
        self._cycles.append(_Cycle(time, propagator, forecast, update, analysis))
        self._measure, self._time, self._ahead = analysis, time, None
        return analysis

    def result(self) -> FilterResult:
        """What has been assimilated so far, as a :class:`FilterResult`."""
        cycles = self._cycles
        increments = tuple(float(cycle.update.log_evidence) for cycle in cycles)
        return FilterResult(
            times=tuple(cycle.time for cycle in cycles),
            forecasts=tuple(cycle.forecast for cycle in cycles),
            analyses=tuple(cycle.analysis for cycle in cycles),
            log_evidence=float(sum(increments)),
            log_evidence_increments=increments,
        )


class KalmanFilter(Filter):
    """The Kalman filter of a linear assimilation problem.

    Exact for linear evolutions and observations with a Gaussian prior,
    Gaussian process noise and Gaussian observation errors, up to what the
    covariance representation gives away. The observations' data spaces
    need coordinates; the state space needs none unless the representation
    does.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: GaussianMeasure,
        /,
        *,
        covariance: CovarianceRepresentation | None = None,
        solver: Any = None,
    ) -> None:
        """
        Args:
            problem: the system, its process uncertainty and its
                observations, every evolution and observation linear.
            prior: the Gaussian measure on the state at the start time.
            covariance: how the covariance is held between steps. Required,
                and with no default, because the choice trades cost against
                exactness and depends on the problem:
                :class:`~pygeoinf.assimilation.covariance.ExactCovariance`,
                :class:`~pygeoinf.assimilation.covariance.DenseCovariance`
                or
                :class:`~pygeoinf.assimilation.covariance.LowRankCovariance`.
            solver: how ``S = H P_f H* + R`` is inverted at each analysis: a
                :class:`~pygeoinf.numerics.solvers.LinearSolver`, or a
                callable taking the operator and returning one. ``S`` is
                assembled as a matrix on the data space in any case, since
                the vectors of ``P_f H*`` are kept, so the default is a
                Cholesky factorization of it. An ``S`` that is singular to
                rounding is refused at the analysis, whatever the solver.

        Raises:
            TypeError: if no covariance representation is given or it is not
                one; if the prior, the process uncertainty or an
                observation's error is not a Gaussian measure, a set among
                them; if an evolution or an observation is not linear; or
                if an observation's data space has no coordinates.
            ValueError: if the prior is not on the state space, the system
                has inputs and the problem no uncertainty for them, or the
                prior, a process noise or an observation's error is given by
                its precision alone and has no covariance operator.
        """
        if covariance is None:
            raise TypeError(
                "A Kalman filter needs to be told how to hold its covariance, "
                f"and there is no default. Pass covariance=: {_CHOICES}."
            )
        if not isinstance(covariance, CovarianceRepresentation):
            raise TypeError(
                "covariance= takes a covariance representation, not a "
                f"{type(covariance).__name__}: {_CHOICES}."
            )
        if not isinstance(prior, GaussianMeasure):
            raise TypeError(
                "The prior of a Kalman filter is a GaussianMeasure; got a "
                f"{type(prior).__name__}."
            )
        if prior.domain != problem.state_space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {problem.state_space!r}."
            )
        if prior.covariance is None:
            raise ValueError(
                "The prior has no covariance operator; a Kalman filter "
                "propagates one."
            )
        if problem.is_driven and not problem.has_process_error:
            raise ValueError(
                "The system has inputs and the problem no uncertainty for "
                "them, so nothing can be forecast: give the problem a "
                "process_error."
            )
        if not problem.is_linear:
            raise TypeError(
                "A Kalman filter carries a Gaussian through linear evolutions "
                "and linear observations, and not all of this problem's are "
                "linear. Its batch problem poses the same record for the "
                "estimators of a nonlinear problem."
            )
        for index, forward_problem in enumerate(problem.forward_problems):
            if forward_problem.has_error and not isinstance(
                forward_problem.error, GaussianMeasure
            ):
                raise TypeError(
                    f"Observation {index} carries a "
                    f"{type(forward_problem.error).__name__} as its error; a "
                    "Kalman filter needs a Gaussian measure. A set-valued "
                    "error calls for a set-valued answer."
                )
            if forward_problem.has_error and forward_problem.error.covariance is None:
                raise ValueError(
                    f"The error of observation {index} has no covariance "
                    "operator; the analysis adds one to the forecast's."
                )
            require_coordinates(forward_problem.data_space)
        for t, s in problem.intervals:
            _transition(problem, t, s)
        self._problem = problem
        self._prior = prior
        self._covariance = covariance
        self._solver = solver

    @property
    def problem(self) -> AssimilationProblem:
        """The system, its process uncertainty and its observations."""
        return self._problem

    @property
    def prior(self) -> GaussianMeasure:
        """The measure on the state at the start time."""
        return self._prior

    @property
    def covariance(self) -> CovarianceRepresentation:
        """How the covariance is held between steps."""
        return self._covariance

    @property
    def solver(self) -> Any:
        """How ``S`` is inverted at each analysis, as given; None for the
        default."""
        return self._solver

    def start(self) -> FilterState:
        """A new run of the filter, at the start time with no data.

        Returns:
            The state, holding the prior as the covariance representation
            holds it.
        """
        return _KalmanState(self)

    def __repr__(self) -> str:
        return f"KalmanFilter({self._problem!r}, {self._covariance!r})"


class _TrajectoryCovariance(LinearOperator):
    r"""The covariance of the smoothed trajectory, applied in two sweeps.

    For times ``j < k`` the smoothed states have cross-covariance
    ``A_j Psi_kj* (I - L~_k P_k)``, with ``P`` the forecast covariance at a
    time, ``A = C P`` the analysis covariance, ``L~`` the adjoint covariance
    before the data there, and ``Psi_kj`` the map carrying an analysis error
    at ``j`` to a forecast error at ``k``: a propagator, then alternately
    ``C`` and a propagator. Summed against a vector on every time, the terms
    from later times obey one backward recursion and those from earlier
    times one forward recursion, so an application costs one propagator and
    one adjoint for each interval, beside two applications each of the
    ``P``, ``A`` and ``L~`` of every time.
    """

    def __init__(
        self,
        domain: DirectSum,
        entries: Sequence[
            tuple[
                LinearOperator | None,
                LinearOperator,
                LinearOperator | None,
                LinearOperator,
                LinearOperator | None,
            ]
        ],
        /,
    ) -> None:
        """Each entry is ``(propagator into the time, P, L~, A, C)``, with
        None for a propagator or a ``C`` that is the identity and for an
        ``L~`` that is zero."""
        super().__init__(
            domain,
            domain,
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
        )
        self._entries = tuple(entries)

    def _value(self, y: tuple) -> tuple:
        space = self.domain.subspaces[0]
        entries = self._entries
        count = len(entries)

        def through(operator: LinearOperator | None, vector: Any) -> Any:
            return vector if operator is None else operator(vector)

        def back(operator: LinearOperator | None, vector: Any) -> Any:
            return vector if operator is None else operator.adjoint(vector)

        # u_k = (I - L~_k P_k) y_k.
        reduced = []
        for (_, before, adjoint, _, _), vector in zip(entries, y):
            if adjoint is None:
                reduced.append(vector)
            else:
                reduced.append(space.subtract(vector, adjoint(before(vector))))
        # b_j = Phi_{j+1}* (u_{j+1} + C_{j+1}* b_{j+1}), from the last time.
        later = [space.zero()] * count
        for index in range(count - 2, -1, -1):
            propagator, _, _, _, residual = entries[index + 1]
            carried = space.add(reduced[index + 1], back(residual, later[index + 1]))
            later[index] = back(propagator, carried)
        # f_j = Phi_j (C_{j-1} f_{j-1} + A_{j-1} y_{j-1}), from the first.
        earlier = [space.zero()]
        for index in range(1, count):
            _, _, _, after, residual = entries[index - 1]
            carried = space.add(through(residual, earlier[-1]), after(y[index - 1]))
            earlier.append(through(entries[index][0], carried))
        # (C y)_j = A_j b_j + f_j + P_j (u_j - L~_j f_j).
        images = []
        for index, (_, before, adjoint, after, _) in enumerate(entries):
            inner = reduced[index]
            if adjoint is not None:
                inner = space.subtract(inner, adjoint(earlier[index]))
            image = space.add(after(later[index]), earlier[index])
            images.append(space.add(image, before(inner)))
        return tuple(images)

    def _adjoint_value(self, y: tuple) -> tuple:
        return self._value(y)

    def __repr__(self) -> str:
        return f"TrajectoryCovariance({len(self._entries)} times)"


class SmoothedTrajectory(GaussianMeasure):
    """The law of a trajectory given the whole record.

    A Gaussian measure on the direct sum of one copy of the state space for
    each time, so it is pushed forward, projected and conditioned as any
    other. It is held as its **marginals**, the smoothed law of the state at
    each time, together with what the filter and the backward pass kept;
    from those the covariance between two times is applied without being
    stored, and an application of the whole covariance costs one propagator
    and one adjoint for each interval beside the marginals' own operators.

    The marginals are held as the smoother's covariance representation holds
    them. The joint law carries no factor and is not drawn from as it is.
    """

    def __init__(
        self,
        domain: DirectSum,
        times: Sequence[float],
        marginals: Sequence[GaussianMeasure],
        covariance: LinearOperator,
        filter_result: FilterResult,
        /,
    ) -> None:
        """
        Args:
            domain: the direct sum of one state space for each time.
            times: the times, increasing.
            marginals: the smoothed law of the state at each time.
            covariance: the covariance of the whole trajectory.
            filter_result: what the forward pass made of the record.
        """
        super().__init__(
            domain,
            expectation=tuple(marginal.expectation for marginal in marginals),
            covariance=covariance,
            unsafe=True,
        )
        self._times = tuple(float(time) for time in times)
        self._marginals = tuple(marginals)
        self._filter_result = filter_result

    @property
    def times(self) -> tuple[float, ...]:
        """The time of each state of the trajectory."""
        return self._times

    @property
    def marginals(self) -> tuple[GaussianMeasure, ...]:
        """The smoothed law of the state at each time."""
        return self._marginals

    @property
    def filter_result(self) -> FilterResult:
        """The forecasts and analyses of the forward pass."""
        return self._filter_result

    @property
    def log_evidence(self) -> float:
        """The log density of the record, from the forward pass."""
        return self._filter_result.log_evidence

    def marginal(self, key: int | str, /) -> GaussianMeasure:
        """The smoothed law of the state at one time.

        Args:
            key: which time, by position.

        Returns:
            The marginal, as it is held: nothing is computed.
        """
        return self._marginals[self.domain.index(key)]

    def __repr__(self) -> str:
        return f"SmoothedTrajectory({len(self._times)} times)"


class KalmanSmoother(MeasureEstimator):
    """The law of the trajectory of a linear system given a whole record.

    A :class:`KalmanFilter` run forward, then the backward recursion of
    Bryson and Frazier. The answer is the weak-constraint batch posterior of
    the same problem pushed to the trajectory, reached one observation at a
    time, at the cost the covariance representation sets, and with nothing
    inverted on the state space.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: GaussianMeasure,
        /,
        *,
        covariance: CovarianceRepresentation | None = None,
        solver: Any = None,
        include_start: bool = False,
    ) -> None:
        """
        Args:
            problem: the system, its process uncertainty and its
                observations, every evolution and observation linear.
            prior: the Gaussian measure on the state at the start time.
            covariance: how covariances are held, as for
                :class:`KalmanFilter`: required, and with no default.
            solver: how ``S`` is inverted at each analysis, as for
                :class:`KalmanFilter`.
            include_start: put the state at the start time first in the
                trajectory, before those at the observation times, as
                :meth:`~pygeoinf.assimilation.problem.AssimilationProblem.trajectory_operator`
                does.

        Raises:
            TypeError: whatever :class:`KalmanFilter` refuses.
            ValueError: whatever :class:`KalmanFilter` refuses, or a problem
                with no observations.
        """
        self._filter = KalmanFilter(
            problem, prior, covariance=covariance, solver=solver
        )
        if not problem.times:
            raise ValueError(
                "A smoother conditions a trajectory on a record, and this "
                "problem has no observations."
            )
        self._include_start = bool(include_start)
        count = len(problem.times) + self._include_start
        self._trajectory_space = DirectSum([problem.state_space] * count)
        self._data_space = DirectSum(
            [forward.data_space for forward in problem.forward_problems]
        )

    @property
    def filter(self) -> KalmanFilter:
        """The filter of the forward pass."""
        return self._filter

    @property
    def problem(self) -> AssimilationProblem:
        """The system, its process uncertainty and its observations."""
        return self._filter.problem

    @property
    def prior(self) -> GaussianMeasure:
        """The measure on the state at the start time."""
        return self._filter.prior

    @property
    def times(self) -> tuple[float, ...]:
        """The time of each state of the trajectory."""
        problem = self._filter.problem
        return ((problem.start,) if self._include_start else ()) + problem.times

    @property
    def data_space(self) -> HilbertSpace:
        """The direct sum of the observations' data spaces: the data space
        of the batch problem."""
        return self._data_space

    @property
    def property_space(self) -> HilbertSpace:
        """The direct sum of one state space for each time of the
        trajectory."""
        return self._trajectory_space

    def log_evidence(self, data: Sequence[Any], /) -> float:
        """The log density of a record: the forward pass alone.

        Args:
            data: the data of every observation, in time order.

        Returns:
            The sum of the log densities of the one-step predictions.

        Raises:
            ValueError: if the data are not one vector for each observation.
        """
        return self._run(data).log_evidence

    def _run(self, data: Sequence[Any], /) -> _KalmanState:
        data = tuple(data)
        times = self._filter.problem.times
        if len(data) != len(times):
            raise ValueError(
                f"A smoother takes the whole record: {len(times)} data "
                f"vectors, one for each observation, and {len(data)} were "
                "given."
            )
        state = self._filter.start()
        for datum in data:
            state.analyze(datum)
        return state

    def __call__(self, data: Sequence[Any], /) -> SmoothedTrajectory:
        """The law of the trajectory given the record.

        Args:
            data: the data of every observation, in time order: a vector of
                :attr:`data_space`.

        Returns:
            The smoothed trajectory, with its marginals and the evidence.

        Raises:
            ValueError: if the data are not one vector for each observation.
        """
        state = self._run(data)
        representation = self._filter.covariance
        space = self._filter.problem.state_space
        cycles = state._cycles

        # The backward pass. After the last data both adjoints are zero.
        vector: Any = None
        operator: LinearOperator | None = None
        marginals: list[GaussianMeasure] = []
        entries = []
        for index in range(len(cycles) - 1, -1, -1):
            cycle = cycles[index]
            update = cycle.update
            pulled = space.negative(update.pull_back(update.solved))
            vector = (
                pulled
                if vector is None
                else space.add(pulled, update.residual.adjoint(vector))
            )
            operator = representation._adjoint_analysis(operator, update)
            before = cycle.forecast.covariance
            expectation = space.subtract(cycle.forecast.expectation, before(vector))
            marginals.append(representation._smoothed(expectation, before, operator))
            entries.append(
                (cycle.propagator, before, operator, update.covariance, update.residual)
            )
            # Back over the interval before, unless nothing lies before it
            # that is wanted.
            if cycle.propagator is not None and (index > 0 or self._include_start):
                vector = cycle.propagator.adjoint(vector)
                operator = representation._adjoint_forecast(operator, cycle.propagator)
        if self._include_start:
            initial = state._initial
            before = initial.covariance
            expectation = space.subtract(initial.expectation, before(vector))
            marginals.append(representation._smoothed(expectation, before, operator))
            entries.append((None, before, operator, before, None))
        marginals.reverse()
        entries.reverse()
        return SmoothedTrajectory(
            self._trajectory_space,
            self.times,
            marginals,
            _TrajectoryCovariance(self._trajectory_space, entries),
            state.result(),
        )

    def push_forward(self, operator: LinearOperator, /) -> MeasureEstimator:
        """The estimator of a property of the trajectory.

        Args:
            operator: the property, a linear operator on the trajectory
                space.

        Returns:
            The estimator whose answer is the smoothed trajectory pushed
            through *operator*.
        """
        return _PushedMeasureEstimator(self, operator)

    def __repr__(self) -> str:
        return f"KalmanSmoother({self._filter.problem!r}, {self._filter.covariance!r})"
