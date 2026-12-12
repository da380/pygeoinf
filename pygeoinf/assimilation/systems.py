"""
Dynamical systems: how a state evolves between two times.

Two kinds of system, and the difference is whether anything but the state
decides the evolution.

A :class:`DynamicalSystem` is deterministic. Between a time ``s`` and a later
time ``t`` the state is carried by the **propagator**,

    x_t = Phi(t, s)(x_s),        Phi(t, s): X -> X,

an operator on the state space, linear or not. Propagators compose,
``Phi(t, s) == Phi(t, r) Phi(r, s)``, and that rule is what
:func:`pygeoinf.testing.check_propagator` verifies. An
:class:`AutonomousSystem` has a propagator that depends on the elapsed time
alone, and the ``Linear`` variants promise
:class:`~pygeoinf.algebra.operators.LinearOperator` propagators, with
adjoints.

A :class:`DrivenSystem` takes an **input** as well: over an interval the
evolution is an operator on the direct sum of the state space and an input
space for that interval,

    x_t = G(t, s)(x_s, w),       G(t, s): X (+) W(t, s) -> X.

The input is whatever is not known about the evolution, made an explicit
argument: additive noise, an uncertain parameter, the increments a stochastic
integrator consumes. What is then done with it is the caller's choice. Given
a measure it is drawn, and the law of the state is pushed through ``G``;
confined to a set it bounds the reachable states; left as an unknown with a
norm it is estimated with the initial state. The system itself is the same
deterministic object in each case. :class:`AdditiveDrivenSystem` is the
common form ``G(x, w) = Phi x + B w``.

The composition rule is asked of a propagator only. With inputs it is not
automatic: the input of an exactly integrated stochastic equation over an
interval is one vector, and two consecutive intervals have two of them, not
one on a joined space. Nothing sequential needs it, since a filter steps
between consecutive observation times.

Times are plain floats and carry no unit. A system may refuse an interval it
cannot evolve over; a diffusion, for one, does not run backward.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Callable, Sequence

from ..algebra.direct_sum import DirectSum, RowOperator
from ..algebra.operators import LinearOperator, Operator
from ..algebra.spaces import HilbertSpace

__all__ = [
    "DynamicalSystem",
    "LinearDynamicalSystem",
    "AutonomousSystem",
    "LinearAutonomousSystem",
    "DrivenSystem",
    "AdditiveDrivenSystem",
]

#: How many propagators an autonomous system keeps, by elapsed time.
_KEPT = 64


def _forward_interval(what: str, t: float, s: float, /) -> tuple[float, float]:
    """The two times of an interval, once they are known to be finite and
    in order.

    Asked wherever a law or a draw is carried from ``s`` to ``t``, before
    anything is evolved. The finiteness is asked first: a NaN compares false
    with everything, and would pass for a time in order.

    Args:
        what: what is being carried, to open the refusal: ``"A forecast"``.
        t: the time evolved to.
        s: the time evolved from.

    Returns:
        ``(t, s)`` as floats.

    Raises:
        ValueError: if either time is not a finite number, or ``t``
            precedes ``s``.
    """
    t, s = float(t), float(s)
    if not (math.isfinite(t) and math.isfinite(s)):
        raise ValueError(f"{what} runs between two finite times; got {s:g} and {t:g}.")
    if t < s:
        raise ValueError(f"{what} runs forward in time; {t:g} precedes {s:g}.")
    return t, s


def _own(space: HilbertSpace, value: Any, /, *arguments: Any) -> Any:
    """A vector an evolution returned, as one of its own.

    An operator may hand back its argument unchanged, as the identity does.
    The states of a trajectory are handed out side by side, so one that is
    the very vector it was evolved from, or the input it was evolved with,
    is copied: no two of them are then one object, to be changed together
    by whoever updates one in place.
    """
    if any(value is argument for argument in arguments):
        return space.copy(value)
    return value


class DynamicalSystem:
    """A deterministic evolution on a state space, ``x_t = Phi(t, s)(x_s)``.

    Built from a function of the two times that returns the propagator, or
    subclassed with :meth:`_propagator` overridden. The propagator may be any
    :class:`~pygeoinf.algebra.operators.Operator` on the state space; one
    that carries a derivative gives the tangent-linear model and, through the
    derivative's adjoint, the adjoint model.
    """

    def __init__(
        self,
        state_space: HilbertSpace,
        /,
        *,
        propagator: Callable[[float, float], Operator] | None = None,
    ) -> None:
        """
        Args:
            state_space: the space the state lives in.
            propagator: ``(t, s) -> Phi(t, s)``, the operator carrying the
                state at time ``s`` to the state at time ``t``. Omitted by a
                subclass that overrides :meth:`_propagator`.
        """
        self._state_space = state_space
        self._propagator_function = propagator

    @property
    def state_space(self) -> HilbertSpace:
        """The space the state lives in."""
        return self._state_space

    @property
    def is_autonomous(self) -> bool:
        """Whether the propagator depends on the elapsed time alone."""
        return False

    def propagator(self, t: float, s: float, /) -> Operator:
        """``Phi(t, s)``, carrying the state at time ``s`` to that at ``t``.

        Args:
            t: the time evolved to.
            s: the time evolved from.

        Returns:
            The operator on the state space.

        Raises:
            NotImplementedError: if the system was given no propagator and
                does not override :meth:`_propagator`.
            ValueError: if what the system returns is not an operator on the
                state space.
            TypeError: from a linear system, if it is not a linear operator.
        """
        return self._checked(self._propagator(float(t), float(s)))

    def _propagator(self, t: float, s: float, /) -> Operator:
        """The propagator, unchecked. Subclasses override this."""
        if self._propagator_function is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no propagator and does not "
                "override _propagator."
            )
        return self._propagator_function(t, s)

    def _checked(self, operator: Operator, /) -> Operator:
        """The operator, once it is known to act on the state space."""
        space = self._state_space
        if operator.domain != space or operator.codomain != space:
            raise ValueError(
                f"A propagator acts on the state space {space!r}; this one "
                f"maps {operator.domain!r} to {operator.codomain!r}."
            )
        return operator

    def trajectory(self, state: Any, times: Sequence[float], /) -> list[Any]:
        """The states at a sequence of times, from the state at the first.

        Each state is carried to the next time by one propagator, so the
        cost is one application per time after the first.

        Args:
            state: the state at ``times[0]``.
            times: the times, in the order they are stepped through.

        Returns:
            The state at each time, the first being a copy of *state*. Each
            is a vector of its own, also where a propagator hands back the
            state it was given.

        Raises:
            ValueError: if no times are given.
        """
        times = [float(time) for time in times]
        if not times:
            raise ValueError("A trajectory needs at least one time.")
        space = self._state_space
        states = [space.copy(state)]
        for earlier, later in zip(times[:-1], times[1:]):
            evolved = self.propagator(later, earlier)(states[-1])
            states.append(_own(space, evolved, states[-1]))
        return states

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._state_space!r})"


class LinearDynamicalSystem(DynamicalSystem):
    """A dynamical system whose propagators are linear operators.

    The promise is checked on every propagator handed out, so that whatever
    relies on it (an adjoint, a closed-form Gaussian forecast) fails where
    the system is asked rather than where the operator is used.
    """

    def _checked(self, operator: Operator, /) -> LinearOperator:
        if not isinstance(operator, LinearOperator):
            raise TypeError(
                f"A {type(self).__name__} promises linear propagators, and "
                f"was given a {type(operator).__name__}. Build the operator "
                "as a LinearOperator, or use the nonlinear system."
            )
        return super()._checked(operator)


class AutonomousSystem(DynamicalSystem):
    """A system whose propagator depends on the elapsed time alone.

    ``Phi(t, s) == Phi(t - s)``, so :meth:`propagator` takes either the
    elapsed time or the two times. The operator for an elapsed time is built
    once and kept, so that a run over equally spaced times reuses one
    operator, and with it whatever that operator has cached.
    """

    def __init__(
        self,
        state_space: HilbertSpace,
        /,
        *,
        propagator: Callable[[float], Operator] | None = None,
    ) -> None:
        """
        Args:
            state_space: the space the state lives in.
            propagator: ``duration -> Phi(duration)``, the operator carrying
                a state forward by that elapsed time. Omitted by a subclass
                that overrides :meth:`_propagator`.
        """
        super().__init__(state_space)
        self._duration_function = propagator
        self._kept: OrderedDict[float, Operator] = OrderedDict()

    @property
    def is_autonomous(self) -> bool:
        """True: the propagator depends on the elapsed time alone."""
        return True

    def propagator(self, *times: float) -> Operator:
        """``Phi(duration)``, or ``Phi(t, s) == Phi(t - s)`` from two times.

        Args:
            times: the elapsed time, or the time evolved to followed by the
                time evolved from.

        Returns:
            The operator on the state space.

        Raises:
            TypeError: if neither one nor two times are given, or, from a
                linear system, if the propagator is not a linear operator.
            NotImplementedError: if the system was given no propagator and
                does not override :meth:`_propagator`.
            ValueError: if what the system returns is not an operator on the
                state space.
        """
        if len(times) == 1:
            duration = float(times[0])
        elif len(times) == 2:
            duration = float(times[0]) - float(times[1])
        else:
            raise TypeError(
                "An autonomous propagator takes the elapsed time, or the two "
                f"times (t, s); got {len(times)} arguments."
            )
        kept = self._kept
        if duration in kept:
            kept.move_to_end(duration)
            return kept[duration]
        operator = self._checked(self._propagator(duration))
        kept[duration] = operator
        if len(kept) > _KEPT:
            kept.popitem(last=False)
        return operator

    def _propagator(self, duration: float, /) -> Operator:
        """The propagator over an elapsed time, unchecked. Subclasses
        override this."""
        if self._duration_function is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no propagator and does not "
                "override _propagator."
            )
        return self._duration_function(duration)


class LinearAutonomousSystem(AutonomousSystem, LinearDynamicalSystem):
    """An autonomous system whose propagators are linear operators: a
    one-parameter semigroup ``Phi(duration)`` on the state space."""


class DrivenSystem:
    """An evolution that takes an input, ``x_t = G(t, s)(x_s, w)``.

    Over the interval from ``s`` to ``t`` the input ``w`` lives in an input
    space ``W(t, s)``, and the evolution is one operator on the direct sum
    ``X (+) W(t, s)``, whose vectors are pairs ``(x, w)``. The input space may
    differ from one interval to the next, as it does when the input is the
    set of increments a stochastic integrator takes over the interval.

    Built from functions of the two times, or subclassed with
    :meth:`_input_space` and :meth:`_evolution` overridden.
    """

    def __init__(
        self,
        state_space: HilbertSpace,
        /,
        *,
        input_space: HilbertSpace
        | Callable[[float, float], HilbertSpace]
        | None = None,
        evolution: Callable[[float, float], Operator] | None = None,
    ) -> None:
        """
        Args:
            state_space: the space the state lives in.
            input_space: the space of the input over an interval: one space,
                for every interval, or ``(t, s) -> W(t, s)``. Omitted by a
                subclass that overrides :meth:`_input_space`.
            evolution: ``(t, s) -> G(t, s)``, an operator from the direct
                sum of the state space and the interval's input space, in
                that order, to the state space. Omitted by a subclass that
                overrides :meth:`_evolution`.
        """
        self._state_space = state_space
        self._input_space_given = input_space
        self._evolution_function = evolution

    @property
    def state_space(self) -> HilbertSpace:
        """The space the state lives in."""
        return self._state_space

    def input_space(self, t: float, s: float, /) -> HilbertSpace:
        """``W(t, s)``, the space of the input over the interval.

        Args:
            t: the time evolved to.
            s: the time evolved from.

        Returns:
            The input space.

        Raises:
            NotImplementedError: if the system was given no input space and
                does not override :meth:`_input_space`.
        """
        return self._input_space(float(t), float(s))

    def _input_space(self, t: float, s: float, /) -> HilbertSpace:
        """The input space. Subclasses override this."""
        given = self._input_space_given
        if given is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no input space and does "
                "not override _input_space."
            )
        return given if isinstance(given, HilbertSpace) else given(t, s)

    def evolution(self, t: float, s: float, /) -> Operator:
        """``G(t, s)``, taking ``(x_s, w)`` to the state at time ``t``.

        Args:
            t: the time evolved to.
            s: the time evolved from.

        Returns:
            The operator from ``X (+) W(t, s)`` to the state space.

        Raises:
            NotImplementedError: if the system was given no evolution and
                does not override :meth:`_evolution`.
            ValueError: if what the system returns does not map the direct
                sum of the state space and the input space to the state
                space.
        """
        t, s = float(t), float(s)
        operator = self._evolution(t, s)
        expected = DirectSum([self._state_space, self._input_space(t, s)])
        if operator.domain != expected or operator.codomain != self._state_space:
            raise ValueError(
                f"An evolution maps {expected!r} to the state space "
                f"{self._state_space!r}; this one maps {operator.domain!r} to "
                f"{operator.codomain!r}."
            )
        return operator

    def _evolution(self, t: float, s: float, /) -> Operator:
        """The evolution, unchecked. Subclasses override this."""
        if self._evolution_function is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no evolution and does not "
                "override _evolution."
            )
        return self._evolution_function(t, s)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._state_space!r})"


class AdditiveDrivenSystem(DrivenSystem):
    """A system whose input enters additively, ``G(x, w) = Phi x + B w``.

    ``Phi`` is the propagator of a deterministic system, linear or not, and
    ``B`` a linear operator from the input space into the state space. With
    no ``B`` the input is a vector of the state space added to the state:
    the form an exactly integrated stochastic equation takes, where ``w`` is
    the accumulated effect of the noise over the interval.

    The evolution is a row operator on ``X (+) W``, linear, with an adjoint,
    exactly when the propagator is.
    """

    def __init__(
        self,
        system: DynamicalSystem,
        /,
        *,
        input_operator: (
            LinearOperator | Callable[[float, float], LinearOperator] | None
        ) = None,
    ) -> None:
        """
        Args:
            system: the deterministic system whose propagator carries the
                state.
            input_operator: ``B``, from the input space into the state
                space: one operator, for every interval, or
                ``(t, s) -> B(t, s)``. The identity on the state space if
                omitted.
        """
        super().__init__(system.state_space)
        self._system = system
        self._input_operator_given = input_operator

    @property
    def system(self) -> DynamicalSystem:
        """The deterministic system the input is added to."""
        return self._system

    def propagator(self, t: float, s: float, /) -> Operator:
        """``Phi(t, s)``: the evolution with no input.

        Args:
            t: the time evolved to.
            s: the time evolved from.

        Returns:
            The underlying system's propagator.
        """
        return self._system.propagator(t, s)

    def input_operator(self, t: float, s: float, /) -> LinearOperator:
        """``B(t, s)``, from the input space into the state space.

        Args:
            t: the time evolved to.
            s: the time evolved from.

        Returns:
            The operator; the identity on the state space when none was
            given.

        Raises:
            TypeError: if what was given is not a linear operator.
            ValueError: if it does not map into the state space.
        """
        given = self._input_operator_given
        if given is None:
            return LinearOperator.identity(self._state_space)
        operator = given if isinstance(given, LinearOperator) else given(t, s)
        if not isinstance(operator, LinearOperator):
            raise TypeError(
                "The input operator of an additive system is linear; got a "
                f"{type(operator).__name__}."
            )
        if operator.codomain != self._state_space:
            raise ValueError(
                f"The input operator maps into the state space "
                f"{self._state_space!r}; this one maps into "
                f"{operator.codomain!r}."
            )
        return operator

    def _input_space(self, t: float, s: float, /) -> HilbertSpace:
        return self.input_operator(t, s).domain

    def _evolution(self, t: float, s: float, /) -> Operator:
        return RowOperator([self.propagator(t, s), self.input_operator(t, s)])
