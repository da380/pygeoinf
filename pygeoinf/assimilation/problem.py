"""
The assimilation problem: a system, what is not known about its evolution,
and observations of its state at a sequence of times.

An :class:`AssimilationProblem` holds three things:

* the **system**, a :class:`~pygeoinf.assimilation.systems.DynamicalSystem`
  or a :class:`~pygeoinf.assimilation.systems.DrivenSystem`, or a
  :class:`~pygeoinf.assimilation.kernels.StochasticSystem`, which is known
  only through draws of its transitions;
* the **process uncertainty**, for a system with inputs: a measure, or a
  set, on the input space of each interval between consecutive times;
* the **observations**, a sequence of ``(time, forward problem)`` pairs. Each
  forward problem maps the state at its time to data and carries its own
  error, as any :class:`~pygeoinf.inference.problem.ForwardProblem` does.

The prior on the state at the start time is not part of the problem. It is
given to whatever answers it, as it is to every estimator in the library.

Three things are done with the problem here. :meth:`AssimilationProblem.forecast`
carries a measure on the state from one time to a later one, as the
push-forward of the product of that measure and the process uncertainty
through the evolution. :meth:`AssimilationProblem.simulate` draws a
trajectory and its data from the joint law, so that a synthetic test does
not start from a known answer. And :meth:`AssimilationProblem.batch_problem`
poses the whole record as one forward problem, on which the library's
estimators run unchanged:

* under the **strong constraint** the unknown is the initial state ``x_0``,
  and the system is taken to evolve with no input;
* under the **weak constraint** the unknowns are the initial state and the
  input of every interval, ``(x_0, w_1, ..., w_n)`` on a direct sum, with
  prior the product of the initial prior and the process uncertainties
  (:meth:`AssimilationProblem.batch_prior`).

In both the data are ``d_k = H_k(x_k) + e_k`` with the states given
recursively, ``x_k = G_k(x_{k-1}, w_k)``. The forward operator computes the
trajectory in one sweep, one evolution for each interval; its derivative is
the tangent-linear sweep, and the derivative's adjoint a backward sweep
through the adjoints of the evolutions. For a linear system with Gaussian
measures the weak-constraint posterior is exact, and it is the answer a
sequential method on the same problem has to reproduce.

:meth:`AssimilationProblem.kernel` is the same evolution seen as a Markov
kernel: given a state, a draw of the next. Every system has one, a
stochastic system has nothing else, and it is all that an ensemble method
asks of a problem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from numpy.random import Generator

from ..algebra.direct_sum import BlockDiagonalOperator, DirectSum
from ..algebra.linearization import Linearization
from ..algebra.operators import LinearOperator, Operator
from ..algebra.spaces import HilbertSpace, resolve_rng
from ..geometry.sets import Subset
from ..inference.problem import ForwardProblem, LinearForwardProblem
from ..probability.base import ProbabilityMeasure, product
from .kernels import MarkovKernel, StochasticSystem
from .systems import (
    AdditiveDrivenSystem,
    DrivenSystem,
    DynamicalSystem,
    _forward_interval,
    _own,
)

__all__ = ["AssimilationProblem", "SimulatedTrajectory"]

Constraint = Literal["strong", "weak"]
Uncertainty = ProbabilityMeasure | Subset


@dataclass(frozen=True, eq=False)
class SimulatedTrajectory:
    """One draw of a trajectory and its data.

    Attributes:
        initial_state: the state at the start time.
        inputs: the input drawn for each interval, in order; empty for a
            system with none.
        states: the state at each observation time.
        data: the data at each observation time, a vector of the data space
            of :meth:`AssimilationProblem.batch_problem`.
        model: what the batch problem's unknown was in this draw: the tuple
            ``(x_0, w_1, ..., w_n)`` for a system with inputs, a vector of
            the weak-constraint model space, and the initial state alone
            for a system with none.
    """

    initial_state: Any
    inputs: tuple
    states: tuple
    data: tuple
    model: Any

    def __repr__(self) -> str:
        return f"SimulatedTrajectory({len(self.states)} observation times)"


class _TrajectoryOperator(Operator):
    """From the batch unknown to the states at the observation times.

    One sweep forward: each state is the evolution over one interval applied
    to the state before it and, when the system is driven, that interval's
    input. A step of ``None`` stands for an interval of no length, across
    which the state is unchanged. With *initial* set the state at the start
    time comes first. The derivative is the same sweep through the
    derivatives of the evolutions at the states the sweep passes through.
    """

    def __new__(
        cls,
        domain: HilbertSpace | None = None,
        state_space: HilbertSpace | None = None,
        steps: Sequence[Operator | None] | None = None,
        /,
        *_: Any,
    ) -> "_TrajectoryOperator":
        # The arguments are optional only so that unpickling, which creates
        # the instance bare and restores its state afterwards, can call this.
        if (
            cls is _TrajectoryOperator
            and steps is not None
            and all(step is None or isinstance(step, LinearOperator) for step in steps)
        ):
            return object.__new__(_LinearTrajectoryOperator)
        return object.__new__(cls)

    def __init__(
        self,
        domain: HilbertSpace,
        state_space: HilbertSpace,
        steps: Sequence[Operator | None],
        driven: bool,
        initial: bool,
        /,
    ) -> None:
        Operator.__init__(self, domain, self._set(state_space, steps, driven, initial))

    def _set(
        self,
        state_space: HilbertSpace,
        steps: Sequence[Operator | None],
        driven: bool,
        initial: bool,
    ) -> DirectSum:
        """Keep the parts, and return the codomain they give."""
        self._state_space = state_space
        self._steps = tuple(steps)
        self._driven = bool(driven)
        self._initial = bool(initial)
        return DirectSum([state_space] * (len(self._steps) + self._initial))

    @property
    def has_derivative(self) -> bool:
        """True only when every evolution carries a derivative."""
        return all(step is None or step.has_derivative for step in self._steps)

    def _sweep(self, model: Any, linearize: bool) -> tuple[tuple, list]:
        """The states, and with *linearize* the derivative of each step where
        the sweep passed through it, from one ``at()`` for each interval."""
        space = self._state_space
        state = model[0] if self._driven else model
        inputs = iter(model[1:]) if self._driven else iter(())
        # Copies, so that no state handed back is the caller's own vector,
        # or another entry of the same tuple: where the sweep repeats a
        # state, and where an evolution hands back the state or the input
        # it was given, as an identity propagator does.
        states = [space.copy(state)] if self._initial else []
        derivatives: list[LinearOperator | None] = []
        for step in self._steps:
            if step is None:
                state = space.copy(state)
                derivatives.append(None)
            else:
                given = (state, next(inputs)) if self._driven else (state,)
                point = given if self._driven else state
                if linearize:
                    local = step.at(point)
                    state = _own(space, local.value, *given)
                    derivatives.append(local.derivative)
                else:
                    state = _own(space, step(point), *given)
            states.append(state)
        return tuple(states), derivatives

    def _value(self, model: Any) -> tuple:
        return self._sweep(model, False)[0]

    def _linearize(self, model: Any) -> Linearization:
        states, derivatives = self._sweep(model, True)
        derivative = _LinearTrajectoryOperator(
            self.domain, self._state_space, derivatives, self._driven, self._initial
        )
        return Linearization(model, states, derivative)

    def _derivative(self, model: Any) -> LinearOperator:
        return self._linearize(model).derivative

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self._steps)} observation times)"


class _LinearTrajectoryOperator(_TrajectoryOperator, LinearOperator):
    """The trajectory operator of linear evolutions, with its adjoint.

    The adjoint is the backward sweep: an adjoint state starts at the last
    observation time, gathers the weight given to each state as it passes,
    and is carried back across each interval by the adjoint of that
    interval's evolution, which also returns what pairs with the interval's
    input. It costs one adjoint evolution for each interval.
    """

    # A linear operator is its own derivative, everywhere.
    _derivative = LinearOperator._derivative
    _linearize = LinearOperator._linearize
    has_derivative = LinearOperator.has_derivative

    def __init__(
        self,
        domain: HilbertSpace,
        state_space: HilbertSpace,
        steps: Sequence[LinearOperator | None],
        driven: bool,
        initial: bool,
        /,
    ) -> None:
        LinearOperator.__init__(
            self, domain, self._set(state_space, steps, driven, initial)
        )

    def _adjoint_value(self, weights: tuple) -> Any:
        space = self._state_space
        later = weights[1:] if self._initial else weights
        adjoint_state = space.zero()
        input_weights = []
        for step, weight in zip(reversed(self._steps), reversed(later)):
            adjoint_state = space.add(adjoint_state, weight)
            if step is not None and self._driven:
                adjoint_state, input_weight = step.adjoint(adjoint_state)
                input_weights.append(input_weight)
            elif step is not None:
                adjoint_state = step.adjoint(adjoint_state)
        if self._initial:
            adjoint_state = space.add(adjoint_state, weights[0])
        if not self._driven:
            return adjoint_state
        return (adjoint_state, *reversed(input_weights))


class AssimilationProblem:
    """A system, its process uncertainty, and observations at given times."""

    def __init__(
        self,
        system: DynamicalSystem | DrivenSystem | StochasticSystem,
        observations: Sequence[tuple[float, ForwardProblem]],
        /,
        *,
        process_error: (
            Uncertainty | Callable[[float, float], Uncertainty] | None
        ) = None,
        start: float = 0.0,
    ) -> None:
        """
        Args:
            system: what evolves the state. A
                :class:`~pygeoinf.assimilation.systems.DrivenSystem` has
                inputs. A
                :class:`~pygeoinf.assimilation.systems.DynamicalSystem` has
                none, unless a *process_error* is given with it: the input
                is then a vector of the state space added to the state at
                the end of each interval, ``x_t = Phi(t, s)(x_s) + w``. A
                :class:`~pygeoinf.assimilation.kernels.StochasticSystem`
                draws its own noise and takes no *process_error*.
            observations: ``(time, forward problem)`` pairs at strictly
                increasing times, none before *start*. Each forward
                problem's model space is the state space, and it carries the
                error of its own data. There may be none, for a problem that
                is only forecast or simulated.
            process_error: the uncertainty of the input over an interval, a
                measure or a set on that interval's input space: one, for
                every interval, or ``(t, s) -> uncertainty`` for the
                interval from ``s`` to ``t``. Without one the inputs of a
                driven system are plain unknowns, which the weak-constraint
                batch problem can still estimate and nothing can forecast.
            start: the time of the initial state, the one a prior is put on.

        Raises:
            TypeError: if the system is not one of the three kinds.
            ValueError: if *start* or an observation time is not a finite
                number, the observation times are not strictly increasing,
                one precedes *start*, a forward problem's model space is
                not the state space, or a stochastic system is given a
                *process_error*.
        """
        stochastic: StochasticSystem | None = None
        if isinstance(system, DrivenSystem):
            driven: DrivenSystem | None = system
        elif isinstance(system, DynamicalSystem):
            driven = None if process_error is None else AdditiveDrivenSystem(system)
        elif isinstance(system, StochasticSystem):
            driven, stochastic = None, system
            if process_error is not None:
                raise ValueError(
                    "A StochasticSystem draws its own noise, inside its "
                    "transitions, and takes no process_error. A system whose "
                    "noise is an input with a measure is a DrivenSystem."
                )
        else:
            raise TypeError(
                "An assimilation problem needs a DynamicalSystem, a "
                f"DrivenSystem or a StochasticSystem; got a "
                f"{type(system).__name__}."
            )
        self._system = system
        self._driven = driven
        self._stochastic = stochastic
        self._process_error = process_error
        self._start = float(start)
        if not math.isfinite(self._start):
            raise ValueError(
                f"The start time is {self._start:g}; it must be a finite number."
            )

        observations = [(float(time), problem) for time, problem in observations]
        previous = self._start
        for index, (time, problem) in enumerate(observations):
            # Asked first: a NaN compares false with everything, and would
            # pass for a time in order.
            if not math.isfinite(time):
                raise ValueError(
                    f"Observation {index} is at time {time:g}; every "
                    "observation time must be a finite number."
                )
            if time < previous or (index > 0 and time == previous):
                raise ValueError(
                    "The observation times must be strictly increasing and "
                    f"none may precede the start time {self._start:g}; "
                    f"observation {index} is at {time:g}, after {previous:g}."
                )
            if problem.model_space != system.state_space:
                raise ValueError(
                    f"Observation {index} is of {problem.model_space!r}, not "
                    f"of the state space {system.state_space!r}."
                )
            previous = time
        self._times = tuple(time for time, _ in observations)
        self._forward_problems = tuple(problem for _, problem in observations)
        self._step_cache: dict[bool, tuple[Operator | None, ...]] = {}

    # ----------------------------------------------------------------- #
    #                              Structure                            #
    # ----------------------------------------------------------------- #

    @property
    def system(self) -> DynamicalSystem | DrivenSystem | StochasticSystem:
        """The system, as given."""
        return self._system

    @property
    def state_space(self) -> HilbertSpace:
        """The space the state lives in."""
        return self._system.state_space

    @property
    def start(self) -> float:
        """The time of the initial state."""
        return self._start

    @property
    def times(self) -> tuple[float, ...]:
        """The observation times, increasing."""
        return self._times

    @property
    def forward_problems(self) -> tuple[ForwardProblem, ...]:
        """The forward problem observing the state at each observation time."""
        return self._forward_problems

    @property
    def observations(self) -> tuple[tuple[float, ForwardProblem], ...]:
        """The ``(time, forward problem)`` pairs, in time order."""
        return tuple(zip(self._times, self._forward_problems))

    @property
    def intervals(self) -> tuple[tuple[float, float], ...]:
        """The intervals the state evolves over, each as ``(t, s)``.

        Later time first, the order every method here takes two times in:
        from the start time to the first observation, then between
        consecutive observations. An observation at the start time itself is
        of the initial state and has no interval before it.
        """
        earlier = (self._start, *self._times[:-1])
        return tuple((t, s) for t, s in zip(self._times, earlier) if t > s)

    @property
    def is_driven(self) -> bool:
        """Whether the evolution takes an input."""
        return self._driven is not None

    @property
    def is_stochastic(self) -> bool:
        """Whether the system is known only through draws of its
        transitions, a
        :class:`~pygeoinf.assimilation.kernels.StochasticSystem`: it can be
        forecast, simulated and filtered by an ensemble, and has no
        propagator and no batch problem."""
        return self._stochastic is not None

    @property
    def has_process_error(self) -> bool:
        """Whether an uncertainty was given for the inputs."""
        return self._process_error is not None

    @property
    def is_linear(self) -> bool:
        """Whether every evolution between observation times, and every
        observation, is a linear operator: the case whose batch problem is a
        :class:`~pygeoinf.inference.problem.LinearForwardProblem`. False for
        a stochastic system, whose evolution is no operator at all."""
        if self._stochastic is not None:
            return False
        operators = [step for step in self._steps(self.is_driven) if step is not None]
        operators += [problem.forward_operator for problem in self._forward_problems]
        return all(isinstance(operator, LinearOperator) for operator in operators)

    def __repr__(self) -> str:
        kind = (
            "stochastic"
            if self.is_stochastic
            else "driven"
            if self.is_driven
            else "deterministic"
        )
        return (
            f"AssimilationProblem({self.state_space!r}, {kind}, "
            f"{len(self._times)} observation times)"
        )

    # ----------------------------------------------------------------- #
    #                     Evolution and its uncertainty                 #
    # ----------------------------------------------------------------- #

    def input_space(self, t: float, s: float, /) -> HilbertSpace:
        """The space of the input over the interval from ``s`` to ``t``.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The input space.

        Raises:
            ValueError: if the system has no inputs.
            TypeError: for a stochastic system, whose noise is not an input.
        """
        return self._require_driven("An input space").input_space(t, s)

    def evolution(self, t: float, s: float, /) -> Operator:
        """``G(t, s)``, taking the pair ``(x_s, w)`` to the state at ``t``.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The operator from the direct sum of the state space and the
            interval's input space to the state space.

        Raises:
            ValueError: if the system has no inputs; its evolution is then
                its propagator alone, :meth:`propagator`.
            TypeError: for a stochastic system, which has no evolution
                operator.
        """
        return self._require_driven("An evolution with an input").evolution(t, s)

    def propagator(self, t: float, s: float, /) -> Operator:
        """The evolution from ``s`` to ``t`` with no input.

        The system's propagator. For a driven system it is the evolution at
        a zero input, ``x -> G(t, s)(x, 0)``.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The operator on the state space.

        Raises:
            TypeError: for a stochastic system, which has no evolution with
                its noise taken out.
        """
        self._require_operators("A propagator")
        driven = self._driven
        if driven is None:
            return self._system.propagator(t, s)
        if isinstance(driven, AdditiveDrivenSystem):
            return driven.propagator(t, s)
        evolution = driven.evolution(t, s)
        return evolution @ evolution.domain.inclusion(0)

    def process_error(self, t: float, s: float, /) -> Uncertainty:
        """The uncertainty of the input over the interval from ``s`` to ``t``.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The measure or set, on the interval's input space.

        Raises:
            ValueError: if the problem was given none, or the one it was
                given does not live on the interval's input space.
        """
        given = self._process_error
        if given is None:
            raise ValueError(
                "This problem has no process uncertainty: give process_error "
                "to say how the inputs are distributed, or confined."
            )
        t, s = float(t), float(s)
        error = (
            given if isinstance(given, (ProbabilityMeasure, Subset)) else given(t, s)
        )
        expected = self._require_driven("A process uncertainty").input_space(t, s)
        domain = getattr(error, "domain", None)
        if domain is not None and domain != expected:
            raise ValueError(
                f"The process uncertainty lives on {domain!r}, not on the "
                f"input space {expected!r} of the interval from {s:g} to {t:g}."
            )
        return error

    def _require_operators(self, what: str, /) -> None:
        if self._stochastic is not None:
            raise TypeError(
                f"{what} needs the evolution as an operator, and a "
                "StochasticSystem offers only draws of the next state: it "
                "can be forecast, simulated and filtered by an ensemble. "
                "Pose the system as a DrivenSystem, its noise an input with "
                "a measure, for anything that linearizes it or solves for "
                "its inputs."
            )

    def _require_driven(self, what: str, /) -> DrivenSystem:
        self._require_operators(what)
        if self._driven is None:
            raise ValueError(
                f"{what} needs a system with inputs, and this one is "
                "deterministic: its evolution is its propagator alone."
            )
        return self._driven

    def kernel(self, t: float, s: float, /) -> MarkovKernel:
        """The evolution from ``s`` to ``t`` as a Markov kernel.

        Given the state at ``s``, a draw of the state at ``t``: the input of
        the interval is drawn from the process uncertainty and the evolution
        applied to the pair. For a deterministic system nothing is drawn and
        the kernel is the propagator; a stochastic system gives its own.
        ``problem.kernel(t, s) @ measure`` is then a forecast that samples,
        whatever the system, and :meth:`MarkovKernel.samples
        <pygeoinf.assimilation.kernels.MarkovKernel.samples>` carries an
        ensemble.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The kernel on the state space.

        Raises:
            ValueError: if either time is not a finite number, ``t``
                precedes ``s``, or the system has inputs and the problem no
                process uncertainty for them.
            TypeError: if the process uncertainty is a set.
        """
        t, s = _forward_interval("A kernel", t, s)
        space = self.state_space
        if t == s:
            # The kernel hands its function a copy, and that copy is the
            # state over no time.
            return MarkovKernel(space, lambda state, rng: state)
        if self._stochastic is not None:
            return self._stochastic.kernel(t, s)
        driven = self._driven
        if driven is None:
            propagator = self._system.propagator(t, s)
            return MarkovKernel(space, lambda state, rng: propagator(state))
        noise = self._process_measure(t, s)
        evolution = driven.evolution(t, s)

        def sample(state: Any, rng: Generator) -> Any:
            return evolution((state, noise.sample(rng=rng)))

        return MarkovKernel(space, sample)

    def _process_measure(self, t: float, s: float, /) -> ProbabilityMeasure:
        """The process uncertainty, when it is a measure."""
        error = self.process_error(t, s)
        if not isinstance(error, ProbabilityMeasure):
            raise TypeError(
                "A measure-valued process uncertainty is needed here; this "
                f"one is a set ({type(error).__name__}). A set bounds the "
                "reachable states, which is another kind of answer than a "
                "forecast measure or a draw."
            )
        return error

    # ----------------------------------------------------------------- #
    #                        Forecast and simulation                    #
    # ----------------------------------------------------------------- #

    def forecast(
        self, measure: ProbabilityMeasure, t: float, s: float, /
    ) -> ProbabilityMeasure:
        """The law of the state at ``t``, given its law at ``s``.

        The push-forward of the product of *measure* and the process
        uncertainty through the evolution, ``G(t, s) @ (mu (x) nu)``. For a
        deterministic system it is the push-forward through the propagator.
        The result is Gaussian, with its moments in closed form, when the
        evolution is linear and both measures are Gaussian; otherwise it is
        a measure that can be sampled, by drawing a state and an input and
        evolving them. For a stochastic system it is the image of *measure*
        under the system's kernel, which samples likewise.

        For an additive system the same law is formed as the sum of the
        independent images ``Phi @ mu`` and ``B @ nu``, which keeps whatever
        structure the two share: covariances diagonal in one basis add to a
        covariance diagonal in it, and the forecast can be drawn, and has a
        precision, as readily as the measure it came from.

        Args:
            measure: the law of the state at time ``s``.
            t: the time forecast to.
            s: the time forecast from.

        Returns:
            The law of the state at time ``t``; *measure* itself when the
            two times are equal.

        Raises:
            ValueError: if *measure* is not on the state space, either time
                is not a finite number, ``t`` precedes ``s``, or the system
                has inputs and the problem no process uncertainty for them.
            TypeError: if the process uncertainty is a set.
        """
        if measure.domain != self.state_space:
            raise ValueError(
                f"The measure lives on {measure.domain!r}, not on the state "
                f"space {self.state_space!r}."
            )
        t, s = _forward_interval("A forecast", t, s)
        if t == s:
            return measure
        if self._stochastic is not None:
            return self._stochastic.kernel(t, s).forecast(measure)
        driven = self._driven
        if driven is None:
            return measure.push_forward(self._system.propagator(t, s))
        noise = self._process_measure(t, s)
        if isinstance(driven, AdditiveDrivenSystem):
            carried = measure.push_forward(driven.propagator(t, s))
            input_operator = driven.input_operator(t, s)
            if not input_operator.is_identity:
                noise = noise.push_forward(input_operator)
            return carried + noise
        return product([measure, noise]).push_forward(driven.evolution(t, s))

    def simulate(
        self, prior: ProbabilityMeasure, /, *, rng: Generator | None = None
    ) -> SimulatedTrajectory:
        """One trajectory and its data, drawn from their joint law.

        The initial state is drawn from *prior*, the input of each interval
        from the process uncertainty, and the data at each observation time
        are the forward problem's prediction from the state there plus a
        draw of its error. Every draw is taken from the one generator, in
        time order.

        Args:
            prior: the measure on the state space the initial state is
                drawn from; any measure that can sample.
            rng: the generator to draw with.

        Returns:
            The initial state, the inputs, the states at the observation
            times and the data.

        Raises:
            ValueError: if *prior* is not on the state space, or the system
                has inputs and the problem no process uncertainty for them.
            TypeError: if the process uncertainty, or the error of an
                observation, is a set.
        """
        if prior.domain != self.state_space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {self.state_space!r}."
            )
        rng = resolve_rng(rng)
        if self._stochastic is not None:
            return self._simulate_draws(prior, rng)
        driven = self.is_driven
        steps = self._steps(driven)
        noises = iter(self._process_measure(t, s) for t, s in self.intervals if driven)

        space = self.state_space
        initial = prior.sample(rng=rng)
        state = space.copy(initial)
        inputs, states, data = [], [], []
        # Every state is a vector of its own, also where an evolution hands
        # back the state or the input it was given.
        for step, problem in zip(steps, self._forward_problems):
            if step is not None and driven:
                inputs.append(next(noises).sample(rng=rng))
                state = _own(space, step((state, inputs[-1])), state, inputs[-1])
            elif step is not None:
                state = _own(space, step(state), state)
            states.append(state)
            data.append(problem.synthetic_data(state, rng=rng))
        model = (initial, *inputs) if driven else initial
        return SimulatedTrajectory(
            initial, tuple(inputs), tuple(states), tuple(data), model
        )

    def _simulate_draws(
        self, prior: ProbabilityMeasure, rng: Generator, /
    ) -> SimulatedTrajectory:
        """A trajectory and its data from a stochastic system: each state a
        draw of the kernel from the one before."""
        space = self.state_space
        initial = prior.sample(rng=rng)
        state = space.copy(initial)
        states, data = [], []
        earlier = self._start
        for time, problem in zip(self._times, self._forward_problems):
            state = self.kernel(time, earlier).sample(state, rng=rng)
            states.append(state)
            data.append(problem.synthetic_data(state, rng=rng))
            earlier = time
        return SimulatedTrajectory(initial, (), tuple(states), tuple(data), initial)

    # ----------------------------------------------------------------- #
    #                           The batch problem                       #
    # ----------------------------------------------------------------- #

    def _steps(self, driven: bool, /) -> tuple[Operator | None, ...]:
        """The evolution before each observation: with its input, or
        without. ``None`` stands for an observation at the start time, which
        no interval precedes."""
        if driven not in self._step_cache:
            build = self.evolution if driven else self.propagator
            earlier = (self._start, *self._times[:-1])
            self._step_cache[driven] = tuple(
                build(t, s) if t > s else None for t, s in zip(self._times, earlier)
            )
        return self._step_cache[driven]

    def _weak(self, constraint: str, /) -> bool:
        """Whether a constraint is the weak one, having checked it is one of
        the two and that the weak one has inputs to estimate."""
        if constraint not in ("strong", "weak"):
            raise ValueError(
                f"The constraint is 'strong' or 'weak'; got {constraint!r}."
            )
        self._require_operators("A batch problem")
        if constraint == "weak" and not self.is_driven:
            raise ValueError(
                "The weak constraint estimates the inputs of the evolution "
                "with the initial state, and this system has none. Use the "
                "strong constraint, or give the problem a process_error."
            )
        return constraint == "weak"

    def trajectory_operator(
        self, /, *, constraint: Constraint, include_start: bool = False
    ) -> Operator:
        """From the batch unknown to the states at the observation times.

        Under the strong constraint it takes the initial state; under the
        weak, the tuple ``(x_0, w_1, ..., w_n)`` of the initial state and
        each interval's input, on a direct sum labeled ``initial_state``,
        ``input_1`` and so on. Either way it returns the tuple of states at
        the observation times, computed in one sweep. Composed with the
        projection onto one of them it reads a batch answer at that time:
        a posterior pushed through it is the smoothed law of that state.

        Args:
            constraint: ``"strong"``, the initial state alone, evolved with
                no input; or ``"weak"``, the initial state and the inputs.
            include_start: put the state at the start time first, before
                those at the observation times, so that the whole trajectory
                is read from one sweep.

        Returns:
            The operator, linear with an adjoint when every evolution is,
            and otherwise carrying a derivative when every evolution does.

        Raises:
            ValueError: if there are no observations, the constraint is
                neither of the two, or it is the weak one and the system has
                no inputs.
            TypeError: for a stochastic system, which has no evolution
                operator to sweep.
        """
        weak = self._weak(constraint)
        if not self._times:
            raise ValueError(
                "A trajectory is read at the observation times, and this "
                "problem has none."
            )
        space = self.state_space
        if weak:
            inputs = [self._driven.input_space(t, s) for t, s in self.intervals]
            labels = ["initial_state"] + [
                f"input_{index + 1}" for index in range(len(inputs))
            ]
            domain: HilbertSpace = DirectSum([space, *inputs], labels=labels)
        else:
            domain = space
        return _TrajectoryOperator(
            domain, space, self._steps(weak), weak, bool(include_start)
        )

    def batch_problem(self, /, *, constraint: Constraint) -> ForwardProblem:
        """The whole record as one forward problem.

        The model is the batch unknown of :meth:`trajectory_operator` and
        the data are the tuple of every observation's data, on the direct
        sum of their data spaces. The forward operator computes the
        trajectory and observes each state, and the error is the product of
        the observations' own, which are taken to be independent between
        times. Any estimator for a forward problem then applies: with the
        prior of :meth:`batch_prior` a linear problem with Gaussian measures
        has its exact posterior, whose evidence is that of the whole record,
        and a nonlinear one its maximum a posteriori estimate, which is the
        variational answer.

        Under the strong constraint a process uncertainty is ignored, the
        system being taken as exact. That is a modeling choice, and the
        resulting posterior is overconfident where the inputs matter.

        Args:
            constraint: ``"strong"`` for the initial state as the only
                unknown, or ``"weak"`` for the initial state and the inputs.

        Returns:
            The forward problem, a
            :class:`~pygeoinf.inference.problem.LinearForwardProblem` when
            every evolution and every observation is linear.

        Raises:
            ValueError: if there are no observations, the constraint is
                neither of the two, it is the weak one and the system has no
                inputs, or some observations carry an error and others none:
                joining them would present the noisy data as exact.
            TypeError: if an observation's error is a set, which has no
                product here, or the system is a stochastic one, which has
                no evolution operator.
        """
        trajectory = self.trajectory_operator(constraint=constraint)
        problems = self._forward_problems
        observe = BlockDiagonalOperator([p.forward_operator for p in problems])
        forward = observe @ trajectory

        carries_error = [problem.has_error for problem in problems]
        error = None
        if all(carries_error):
            sets = [
                index
                for index, problem in enumerate(problems)
                if not isinstance(problem.error, ProbabilityMeasure)
            ]
            if sets:
                raise TypeError(
                    f"Observations {sets} carry a set-valued error. The batch "
                    "problem joins the errors as a product measure, and a "
                    "product of sets is not provided; give each observation "
                    "an error measure."
                )
            error = product([problem.error_measure for problem in problems])
        elif any(carries_error):
            without = [index for index, has in enumerate(carries_error) if not has]
            raise ValueError(
                "Every observation needs an error, or none may have one: "
                f"observations {without} have none while the others do, and "
                "joining them would present noisy data as exact. Give the "
                "exact ones a small error measure."
            )
        if isinstance(forward, LinearOperator):
            return LinearForwardProblem(forward, error=error)
        return ForwardProblem(forward, error=error)

    def batch_prior(
        self, prior: ProbabilityMeasure, /, *, constraint: Constraint
    ) -> ProbabilityMeasure:
        """The prior on the batch unknown, from the prior on the initial state.

        Under the weak constraint it is the product of *prior* and the
        process uncertainty of every interval, independent of one another:
        Gaussian, with a block-diagonal covariance, when every factor is,
        and otherwise a product measure that samples. Under the strong
        constraint the unknown is the initial state and the prior is
        returned as given.

        Args:
            prior: the measure on the state at the start time.
            constraint: ``"strong"`` or ``"weak"``, as for
                :meth:`batch_problem`.

        Returns:
            The measure on the model space of the batch problem.

        Raises:
            ValueError: if *prior* is not on the state space, the constraint
                is neither of the two, it is the weak one and the system has
                no inputs, or the problem has no process uncertainty.
            TypeError: if the process uncertainty is a set, or the system
                is a stochastic one.
        """
        if prior.domain != self.state_space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {self.state_space!r}."
            )
        if not self._weak(constraint):
            return prior
        noises = [self._process_measure(t, s) for t, s in self.intervals]
        labels = ["initial_state"] + [
            f"input_{index + 1}" for index in range(len(noises))
        ]
        return product([prior, *noises], labels=labels)
