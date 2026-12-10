r"""
The extended Kalman filter: the Kalman filter's two steps on a problem that
is not linear, each made with a derivative.

An evolution ``G`` or an observation ``H`` that is not linear does not carry
a Gaussian to a Gaussian. The extended filter carries one anyway, by
replacing each operator with its linearization about the expectation the
filter holds when it reaches it:

.. code-block:: text

    forecast   m_f = G(m_a, w0),               P_f = A P_a A* + B Q B*
    analysis   m_a = m_f + K (d - H(m_f) - e0), P_a = (I - K C) P_f,
               K = P_f C* S^-1,   S = C P_f C* + R

with ``A`` and ``B`` the derivatives of the evolution with respect to the
state and the input at ``(m_a, w0)``, ``C`` the derivative of the
observation at ``m_f``, ``w0`` and ``Q`` the expectation and the covariance
of the input, and ``e0`` and ``R`` those of the observation's error. The
expectation goes through the operators themselves, the covariance through
their derivatives, and each adjoint is the Hilbert adjoint of a derivative:
the adjoint model. The analysis is the Kalman filter's: the library's
linear Gaussian inversion of the observation linearized about the
forecast's expectation, with the forecast as its prior, solved as the
observation or the filter says and with nothing assembled. On a problem that
is linear every derivative is the operator and the filter is the Kalman
filter, to rounding.

The laws it returns are Gaussian, and they are approximations: the first
two moments of the true laws to first order in the spread of the state
about its expectation. Where the evolution bends over that spread, a
chaotic system observed too rarely for one, the covariance it reports is
too small, the filter trusts its forecast over the data, and it can lose
the state altogether. Nothing in its output says so. The evidence it
reports, where it is asked for one, is likewise that of the linearized
model, not the record's.

The covariance is held as a :class:`~pygeoinf.assimilation.kalman.KalmanFilter`
holds it, by a representation with no default; see
:mod:`pygeoinf.assimilation.covariance`. A forecast costs what it costs
there, in applications of the tangent-linear model and of its adjoint.
"""

from __future__ import annotations

from typing import Any

from ..algebra.operators import LinearOperator, Operator
from ..probability.gaussian import GaussianMeasure
from .covariance import (
    CovarianceRepresentation,
    LowRankCovariance,
    _Analysis,
    _evidence_at,
    _evidence_options,
    _evidence_seed,
    _guarded,
)
from .kalman import (
    _CHOICES,
    Filter,
    FilterState,
    _KalmanState,
    _observation_solver,
    _require_errors_for_evidence,
)
from .problem import AssimilationProblem, _require_solver
from .systems import AdditiveDrivenSystem, DynamicalSystem, LinearDynamicalSystem

__all__ = ["ExtendedKalmanFilter"]

_NOT_STATIONARY = (
    "LinearOperator: LowRankCovariance(stationary=True) claims that every "
    "forecast leaves its background unchanged, and the derivative of an "
    "evolution that is not linear changes with the state it is taken at, so "
    "no background is stationary under all of them. Use ExactCovariance(), "
    "DenseCovariance(), or a LowRankCovariance without the claim; or, for an "
    "evolution that is linear, give the system as a LinearDynamicalSystem "
    "or a LinearAutonomousSystem, which promise it."
)


def _claims_stationary(covariance: CovarianceRepresentation, /) -> bool:
    """Whether a representation claims a background no forecast changes."""
    return isinstance(covariance, LowRankCovariance) and covariance.is_stationary


def _promises_linear(problem: AssimilationProblem, /) -> bool:
    """Whether the system itself promises linear evolutions over every
    interval: a linear dynamical system, alone or with an additive input."""
    system = problem.system
    if isinstance(system, AdditiveDrivenSystem):
        system = system.system
    return isinstance(system, LinearDynamicalSystem)


def _noise(
    problem: AssimilationProblem, t: float, s: float, /
) -> GaussianMeasure | None:
    """The Gaussian process uncertainty of an interval; None for a system
    with no input."""
    if not problem.is_driven:
        return None
    noise = problem.process_error(t, s)
    if not isinstance(noise, GaussianMeasure):
        raise TypeError(
            "An extended Kalman filter needs a Gaussian measure for the "
            f"process uncertainty; over the interval from {s:g} to {t:g} it "
            f"is a {type(noise).__name__}."
        )
    if noise.covariance is None:
        raise ValueError(
            f"The process noise from {s:g} to {t:g} has no covariance "
            "operator; a forecast adds one to the covariance it carries."
        )
    return noise


def _evolution(problem: AssimilationProblem, t: float, s: float, /) -> Operator:
    """What is linearized over an interval: the propagator, where the input
    enters additively or there is none, and otherwise the evolution on the
    pair of state and input."""
    system = problem.system
    if isinstance(system, (DynamicalSystem, AdditiveDrivenSystem)):
        return problem.propagator(t, s)
    return problem.evolution(t, s)


def _linearized(
    problem: AssimilationProblem, t: float, s: float, expectation: Any, /
) -> tuple[LinearOperator, GaussianMeasure | None, Any]:
    """The derivative of the evolution from ``s`` to ``t`` with respect to
    the state, at the expectation given and the expectation of the input;
    the law of what the input adds through the derivative with respect to
    it, whose covariance is the one wanted; and the expectation evolved."""
    space = problem.state_space
    noise = _noise(problem, t, s)
    system = problem.system
    # The evolution is handed copies, and its derivative is applied to
    # copies: either may work in place, and the expectation is the law's
    # own.
    if isinstance(system, (DynamicalSystem, AdditiveDrivenSystem)):
        local = problem.propagator(t, s).at(space.copy(expectation))
        evolved = local.value
        if noise is not None and isinstance(system, AdditiveDrivenSystem):
            enter = system.input_operator(t, s)
            if not enter.is_identity:
                noise = noise.push_forward(_guarded(enter))
        if noise is not None and not noise.has_zero_expectation:
            evolved = space.add(evolved, noise.expectation)
        return _guarded(local.derivative), noise, evolved
    evolution = problem.evolution(t, s)
    pair = evolution.domain
    local = evolution.at(pair.copy((expectation, noise.expectation)))
    derivative = _guarded(local.derivative)
    return (
        derivative @ pair.inclusion(0),
        noise.push_forward(derivative @ pair.inclusion(1)),
        local.value,
    )


class _ExtendedState(_KalmanState):
    """The extended Kalman filter after some of its observations: the Kalman
    filter's state, its two steps made with derivatives."""

    def _advance(self, t: float, /) -> tuple[LinearOperator, GaussianMeasure]:
        kalman = self._filter
        measure = self._measure
        if _claims_stationary(kalman.covariance):
            # An interval the filter was not built over, to an output time
            # of a system that promises nothing: asked here, where it is
            # first met.
            evolution = _evolution(kalman.problem, t, self._time)
            if not isinstance(evolution, LinearOperator):
                raise TypeError(
                    f"The evolution from {self._time:g} to {t:g} is a "
                    f"{type(evolution).__name__} and not a {_NOT_STATIONARY}"
                )
        derivative, noise, evolved = _linearized(
            kalman.problem, t, self._time, measure.expectation
        )
        forecast = kalman.covariance._forecast(
            measure, derivative, noise, expectation=evolved
        )
        return derivative, forecast

    def _condition(
        self, forecast: GaussianMeasure, index: int, data: Any, /
    ) -> _Analysis:
        kalman = self._filter
        forward_problem = kalman.problem.forward_problems[index]
        solver = _observation_solver(kalman.problem, index, kalman.solver)
        # A copy: an observation may work in place, and the expectation
        # is the forecast's own.
        local = forward_problem.forward_operator.at(
            forecast.domain.copy(forecast.expectation)
        )
        return _Analysis(
            self._prior(forecast, solver),
            forward_problem,
            data,
            solver=solver,
            evidence=_evidence_at(kalman._evidence, kalman._evidence_seed, index),
            observe=local.derivative,
            predicted=local.value,
        )


class ExtendedKalmanFilter(Filter):
    """The extended Kalman filter of an assimilation problem.

    For a problem whose evolutions or observations are not linear, each
    carrying a derivative. The expectation is carried through the operators
    and the covariance through their derivatives at it, and what comes back
    is a Gaussian at each time that is exact only where the problem is
    linear, when the filter is the
    :class:`~pygeoinf.assimilation.kalman.KalmanFilter` to rounding.

    Every covariance representation of the Kalman filter applies but one. A
    :class:`~pygeoinf.assimilation.covariance.LowRankCovariance` with
    ``stationary=True`` claims that every forecast leaves its background
    where it is, which is a statement about one linear evolution; the
    derivative of an evolution that is not linear changes with the state it
    is taken at, no background is stationary under all of them, and the
    claim is refused. It is accepted where every evolution is linear and
    only the observations are not. That is decided from the system: one
    that promises linear propagators, a
    :class:`~pygeoinf.assimilation.systems.LinearDynamicalSystem` alone or
    with an additive input, is linear; any other is taken as linear when
    the problem has intervals between its observations and the evolution
    over every one of them is a linear operator. A system that promises
    nothing, in a problem with no interval to ask, is not known to be
    linear, and the claim is refused.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: GaussianMeasure,
        /,
        *,
        covariance: CovarianceRepresentation | None = None,
        solver: Any = None,
        evidence: Any = None,
    ) -> None:
        """
        Args:
            problem: the system, its process uncertainty and its
                observations, every evolution and every observation carrying
                a derivative.
            prior: the Gaussian measure on the state at the start time.
            covariance: how the covariance is held between steps, required
                and with no default, as for
                :class:`~pygeoinf.assimilation.kalman.KalmanFilter`:
                :class:`~pygeoinf.assimilation.covariance.ExactCovariance`,
                :class:`~pygeoinf.assimilation.covariance.DenseCovariance`,
                or
                :class:`~pygeoinf.assimilation.covariance.LowRankCovariance`
                without the claim of a stationary background unless the
                system's evolutions are linear.
            solver: how the linearized analysis of an observation that
                carries no solver of its own is solved, as for
                :class:`~pygeoinf.assimilation.kalman.KalmanFilter`:
                anything a linear Gaussian inversion takes, and by default
                its own default, conjugate gradients with nothing
                assembled. An ``S`` that is singular, or nearly, is not
                looked for, and what it does depends on the solver: see the
                notes of :mod:`pygeoinf.assimilation`.
            evidence: whether the evidence of the linearized model is
                computed, and how, as for
                :class:`~pygeoinf.assimilation.kalman.KalmanFilter`: not,
                by default; True for the inversion's defaults; or a mapping
                of the keyword arguments of its ``log_evidence``.

        Raises:
            TypeError: if no covariance representation is given or it is not
                one; if the prior, the process uncertainty or an
                observation's error is not a Gaussian measure, a set among
                them; if the system is a stochastic one, or an evolution or
                an observation carries no derivative; if a low-rank
                representation claims a stationary background and the
                system's evolution is not linear, or is not known to be; if
                the solver is a class, or not something the inversion takes
                as one; or if *evidence* is not one of the kinds above.
            ValueError: if the prior is not on the state space, the system
                has inputs and the problem no uncertainty for them, the
                prior, a process noise or an observation's error has no
                covariance operator, or an evidence is asked for and an
                observation has no error.
        """
        if covariance is None:
            raise TypeError(
                "An extended Kalman filter needs to be told how to hold its "
                f"covariance, and there is no default. Pass covariance=: {_CHOICES}."
            )
        if not isinstance(covariance, CovarianceRepresentation):
            raise TypeError(
                "covariance= takes a covariance representation, not a "
                f"{type(covariance).__name__}: {_CHOICES}."
            )
        if not isinstance(prior, GaussianMeasure):
            raise TypeError(
                "The prior of an extended Kalman filter is a GaussianMeasure; "
                f"got a {type(prior).__name__}."
            )
        if prior.domain != problem.state_space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {problem.state_space!r}."
            )
        if prior.covariance is None:
            raise ValueError(
                "The prior has no covariance operator; an extended Kalman "
                "filter propagates one."
            )
        if problem.is_stochastic:
            raise TypeError(
                "An extended Kalman filter linearizes the evolution, and a "
                "StochasticSystem offers only draws of the next state. An "
                "EnsembleKalmanFilter needs no more than those."
            )
        if problem.is_driven and not problem.has_process_error:
            raise ValueError(
                "The system has inputs and the problem no uncertainty for "
                "them, so nothing can be forecast: give the problem a "
                "process_error."
            )
        # A system that promises linear propagators is linear. One that
        # promises nothing is linear as far as its intervals show, and with
        # no interval to ask nothing shows it.
        linear = _promises_linear(problem) or bool(problem.intervals)
        for t, s in problem.intervals:
            _noise(problem, t, s)
            evolution = _evolution(problem, t, s)
            linear = linear and isinstance(evolution, LinearOperator)
            if not evolution.has_derivative:
                raise TypeError(
                    f"The evolution from {s:g} to {t:g} carries no derivative "
                    f"({type(evolution).__name__}), and an extended Kalman "
                    "filter carries its covariance through one. Give the "
                    "propagator its tangent-linear model and the adjoint of "
                    "it, or use an EnsembleKalmanFilter, which needs neither."
                )
        if not linear and _claims_stationary(covariance):
            raise TypeError(
                f"The evolution of this {type(problem.system).__name__} is "
                f"not known to be a {_NOT_STATIONARY}"
            )
        for index, forward_problem in enumerate(problem.forward_problems):
            if not forward_problem.forward_operator.has_derivative:
                raise TypeError(
                    f"Observation {index} carries no derivative "
                    f"({type(forward_problem.forward_operator).__name__}), "
                    "and an extended Kalman filter conditions through one. "
                    "An EnsembleKalmanFilter needs only the observation's "
                    "values."
                )
            if forward_problem.has_error and not isinstance(
                forward_problem.error, GaussianMeasure
            ):
                raise TypeError(
                    f"Observation {index} carries a "
                    f"{type(forward_problem.error).__name__} as its error; an "
                    "extended Kalman filter needs a Gaussian measure. A "
                    "set-valued error calls for a set-valued answer."
                )
            if forward_problem.has_error and forward_problem.error.covariance is None:
                raise ValueError(
                    f"The error of observation {index} has no covariance "
                    "operator; the analysis adds one to the forecast's."
                )
        self._evidence = _evidence_options(evidence)
        _require_errors_for_evidence(problem, self._evidence)
        self._evidence_seed = _evidence_seed(self._evidence, None)
        _require_solver("The filter's solver=", solver)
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
        """How the analysis of an observation that carries no solver of its
        own is solved, as given; None for the default."""
        return self._solver

    @property
    def evidence(self) -> dict[str, Any] | None:
        """The keyword arguments the evidence is computed with, none of
        them for the defaults; None when it is not computed."""
        return None if self._evidence is None else dict(self._evidence)

    def start(self) -> FilterState:
        """A new run of the filter, at the start time with no data.

        Returns:
            The state, holding the prior as the covariance representation
            holds it. Its forecasts and analyses are Gaussian, exact to
            first order in the spread of the state.
        """
        return _ExtendedState(self)

    def __repr__(self) -> str:
        return f"ExtendedKalmanFilter({self._problem!r}, {self._covariance!r})"
