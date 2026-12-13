r"""
The Lorenz-96 system: a nonlinear test bed on a Euclidean space.

``n`` variables on a ring, each advected by its neighbors, damped and forced,

.. math::

    \frac{dx_i}{dt} = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F ,

with the indices taken around the ring. The quadratic term conserves energy,
the linear term dissipates it and the forcing ``F`` supplies it. At the
usual ``F = 8`` with forty variables the motion is chaotic, a small error
doubling in a few tenths of a time unit, which is why the system is the
standard first test of a filter for a nonlinear evolution.

:class:`Lorenz96` is the system as it is integrated: by the classical
fourth-order Runge-Kutta scheme with a fixed step. Its propagator over an
elapsed time is that many steps, an operator on the state space that carries
its derivative, the tangent-linear model, and the derivative's adjoint, each
applied matrix-free by a sweep through the stages of the steps. The
propagator is the discrete map and not the flow of the differential
equation: it composes exactly, and exists only for an elapsed time that is a
whole number of steps. An elapsed time is read as the whole number nearest
it when the two differ by no more than the rounding of the times it was
formed from, and is refused otherwise.

The state space is Euclidean, its components the variables themselves. It is
a finite-dimensional model and not the discretization of a field, so a
covariance that is a multiple of the identity is a legitimate one here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..algebra.linearization import Linearization
from ..algebra.operators import LinearOperator, Operator
from ..algebra.spaces import EuclideanSpace
from .systems import AutonomousSystem

__all__ = ["Lorenz96"]

#: How many units in the last place a count of steps may be from a whole
#: number and still be read as one. The units are those of the count, of one
#: step, or of the times the elapsed time is the difference of, counted in
#: steps, whichever is largest: the rounding of the division by the step and
#: of times formed by adding steps.
_ULPS = 8


def _tendency(x: np.ndarray, forcing: float, /) -> np.ndarray:
    """The right-hand side at a state."""
    return (
        (np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1)) * np.roll(x, 1, axis=-1)
        - x
        + forcing
    )


def _tangent(x: np.ndarray, dx: np.ndarray, /) -> np.ndarray:
    """The derivative of the right-hand side at ``x``, applied to ``dx``."""
    return (
        (np.roll(dx, -1) - np.roll(dx, 2)) * np.roll(x, 1)
        + (np.roll(x, -1) - np.roll(x, 2)) * np.roll(dx, 1)
        - dx
    )


def _tangent_transposed(x: np.ndarray, y: np.ndarray, /) -> np.ndarray:
    """The transpose of the derivative of the right-hand side at ``x``,
    applied to ``y``: each term of :func:`_tangent` moved to the variable
    it was read from."""
    weighted = y * np.roll(x, 1)
    return (
        np.roll(weighted, 1)
        - np.roll(weighted, -2)
        + np.roll(y * (np.roll(x, -1) - np.roll(x, 2)), -1)
        - y
    )


class _Lorenz96Flow(Operator):
    """A number of Runge-Kutta steps of the system, with their derivative.

    The value is the steps taken one after another. The derivative at a
    state keeps the four stage points of every step the value passed
    through; the tangent-linear model runs forward through them and its
    adjoint backward, each at the cost of the value.
    """

    def __init__(
        self, space: EuclideanSpace, forcing: float, step: float, steps: int, /
    ) -> None:
        super().__init__(space, space)
        self._forcing = forcing
        self._step = step
        self._steps = steps

    def _stages(self, x: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
        """The state after one step, and the step's four stage points."""
        forcing, h = self._forcing, self._step
        first = _tendency(x, forcing)
        at_second = x + 0.5 * h * first
        second = _tendency(at_second, forcing)
        at_third = x + 0.5 * h * second
        third = _tendency(at_third, forcing)
        at_fourth = x + h * third
        fourth = _tendency(at_fourth, forcing)
        after = x + (h / 6.0) * (first + 2.0 * second + 2.0 * third + fourth)
        return after, np.stack([x, at_second, at_third, at_fourth])

    def _value(self, x: np.ndarray) -> np.ndarray:
        state = np.array(x, dtype=float)
        for _ in range(self._steps):
            state, _ = self._stages(state)
        return state

    def _linearize(self, x: np.ndarray) -> Linearization:
        state = np.array(x, dtype=float)
        points = []
        for _ in range(self._steps):
            state, stages = self._stages(state)
            points.append(stages)
        h = self._step

        def tangent(dx: np.ndarray) -> np.ndarray:
            change = np.array(dx, dtype=float)
            for stages in points:
                first = _tangent(stages[0], change)
                second = _tangent(stages[1], change + 0.5 * h * first)
                third = _tangent(stages[2], change + 0.5 * h * second)
                fourth = _tangent(stages[3], change + h * third)
                change = change + (h / 6.0) * (
                    first + 2.0 * second + 2.0 * third + fourth
                )
            return change

        def adjoint(y: np.ndarray) -> np.ndarray:
            weight = np.array(y, dtype=float)
            for stages in reversed(points):
                # The adjoint of one step: the weight on each stage's
                # tendency, gathered from the last stage back to the first.
                on_fourth = (h / 6.0) * weight
                on_third = (h / 3.0) * weight
                on_second = (h / 3.0) * weight
                on_first = (h / 6.0) * weight
                pulled = _tangent_transposed(stages[3], on_fourth)
                weight = weight + pulled
                on_third = on_third + h * pulled
                pulled = _tangent_transposed(stages[2], on_third)
                weight = weight + pulled
                on_second = on_second + 0.5 * h * pulled
                pulled = _tangent_transposed(stages[1], on_second)
                weight = weight + pulled
                on_first = on_first + 0.5 * h * pulled
                weight = weight + _tangent_transposed(stages[0], on_first)
            return weight

        derivative = LinearOperator.from_callables(
            self.domain, self.domain, tangent, adjoint=adjoint
        )
        return Linearization(x, state, derivative)

    def __repr__(self) -> str:
        return f"Lorenz96Flow({self._steps} steps of {self._step:g})"


class Lorenz96(AutonomousSystem):
    r"""The Lorenz-96 system, integrated by fourth-order Runge-Kutta steps.

    ``dx_i/dt = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + forcing`` on a ring of
    ``dimension`` variables, a state being a vector of a Euclidean space.
    The propagator over an elapsed time is a whole number of steps of a
    fixed length, so it obeys the composition rule exactly, and it carries
    the tangent-linear model as its derivative and the adjoint model as the
    derivative's adjoint, both matrix-free. The constant state
    ``x_i = forcing`` is a fixed point, unstable at the usual forcing; a
    small perturbation of it and a spin-up of a few time units puts a state
    on the attractor.

    The system is deterministic. Model error enters through an
    :class:`~pygeoinf.assimilation.problem.AssimilationProblem`'s
    ``process_error``, as a vector added at the end of each interval.
    """

    def __init__(
        self, dimension: int, /, *, forcing: float = 8.0, step: float = 0.05
    ) -> None:
        """
        Args:
            dimension: the number of variables around the ring, at least
                four: each is coupled to two neighbors on one side and one
                on the other.
            forcing: the constant ``F``. The standard choice is 8, at
                which the motion is chaotic; at a forcing well below it the
                state settles and errors decay.
            step: the length of a Runge-Kutta step. The standard choice
                is 0.05, at which the scheme is stable for this system; its
                error falls as the fourth power of the step.

        Raises:
            ValueError: if the dimension is below four, or the forcing or
                the step is not finite, or the step not positive.
        """
        if int(dimension) != dimension or dimension < 4:
            raise ValueError(
                f"Lorenz-96 couples each variable to three others around a "
                f"ring, and needs at least four of them; got {dimension!r}."
            )
        forcing, step = float(forcing), float(step)
        if not np.isfinite(forcing):
            raise ValueError(f"The forcing is {forcing:g}; it must be finite.")
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError(
                f"The step is {step:g}; it must be a positive, finite length of time."
            )
        super().__init__(EuclideanSpace(int(dimension)))
        self._forcing = forcing
        self._step = step

    @property
    def forcing(self) -> float:
        """The constant forcing ``F``."""
        return self._forcing

    @property
    def step(self) -> float:
        """The length of a Runge-Kutta step."""
        return self._step

    def tendency(self, state: Any, /) -> np.ndarray:
        """The right-hand side of the equation at a state, ``dx/dt``.

        Args:
            state: a state.

        Returns:
            The rate of change of each variable.
        """
        return _tendency(np.asarray(state, dtype=float), self._forcing)

    def propagator(self, *times: float) -> Operator:
        """``Phi(duration)``, or ``Phi(t, s) == Phi(t - s)`` from two times:
        a whole number of Runge-Kutta steps.

        The elapsed time is read as the whole number of steps nearest it
        when it is that number to rounding, and refused otherwise. From two
        times the rounding allowed is that of the times themselves, a few
        units in their last place, so that times formed by adding steps are
        read as the steps they are however long the record, and two times
        that are equal to rounding are no time apart, whichever is the
        larger. From an elapsed time alone it is a few units in the last
        place of the count of steps, or of one step for a time shorter than
        that.

        Args:
            times: the elapsed time, or the time evolved to followed by the
                time evolved from.

        Returns:
            The operator on the state space; the identity over no time.

        Raises:
            TypeError: if neither one nor two times are given.
            ValueError: if the elapsed time is not finite, is not a whole
                number of steps, or runs backward.
        """
        if len(times) != 2:
            return super().propagator(*times)
        later, earlier = float(times[0]), float(times[1])
        steps = self._whole_steps(later - earlier, max(abs(later), abs(earlier)))
        return super().propagator(steps * self._step)

    def _propagator(self, duration: float, /) -> Operator:
        steps = self._whole_steps(duration, 0.0)
        if steps == 0:
            return LinearOperator.identity(self._state_space)
        return _Lorenz96Flow(self._state_space, self._forcing, self._step, steps)

    def _whole_steps(self, duration: float, largest: float, /) -> int:
        """The number of steps an elapsed time is.

        *largest* is the larger, in magnitude, of the two times the elapsed
        time is the difference of, and zero when it was given alone: the
        difference carries the rounding of the times, which a short
        interval late in a long record has far more of than its own.
        """
        duration, step = float(duration), self._step
        if not (math.isfinite(duration) and math.isfinite(largest)):
            raise ValueError(
                f"The elapsed time is {duration:g}; a propagator runs "
                "between two finite times."
            )
        count = duration / step
        steps = round(count)
        slack = _ULPS * np.finfo(float).eps * max(1.0, abs(count), largest / step)
        if abs(count - steps) > slack:
            raise ValueError(
                f"The elapsed time is {duration!r}, which is {count!r} "
                f"steps of {step:g}: the system is integrated in steps, and "
                "its propagator exists for a whole number of them and for "
                "nothing else. Put the observation times on the steps, or "
                "build the system with a step that divides the intervals."
            )
        if steps < 0:
            raise ValueError(
                f"The elapsed time is {duration:g}, a whole number of steps "
                "backward: the propagator runs forward in time, and the "
                "scheme has no inverse here."
            )
        return steps

    def __repr__(self) -> str:
        return (
            f"Lorenz96({self._state_space.dim}, forcing={self._forcing:g}, "
            f"step={self._step:g})"
        )
