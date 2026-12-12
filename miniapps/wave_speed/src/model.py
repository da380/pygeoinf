r"""The wave equation with its speed in the state: leapfrog on a circle, its
tangent and discrete adjoint, and the augmented system.

The equation is ``u_tt = (c^2 u_x)_x`` on a circle, with ``c = exp(theta)``.
Written with ``a = c^2`` and ``B(a) u = -(a u_x)_x``, the library's
divergence-form operator on the circle's ``L2`` space
(:meth:`~pygeoinf.symmetric_space.fourier.PeriodicBox.diffusion_operator`),
it is ``u_tt = -B(a) u``. ``B(a)`` is symmetric and semidefinite on the
grid, so the semi-discrete energy ``(|v|^2 + <u, B(a) u>) / 2`` with
``v = u_t`` is conserved.

**Time stepping.** Störmer-Verlet (leapfrog), explicit, second order,
symplectic and reversible, with a fixed step:

.. code-block:: text

    v <- v - dt/2 B(a) u;   u <- u + dt v;   v <- v - dt/2 B(a) u

Each step's last half kick is the next step's first, so a run costs one
application of ``B(a)`` a step. The loop applies it in the direct form
below, ``-(a u_x)_x`` from the Fourier derivative with the library's term
on the Nyquist cosine, which is the library's operator to rounding without
building one: part A checks the two agree. The step is stable while
``dt <= 2 / sqrt(lambda_max(B(a)))``, and ``lambda_max(B(a))`` is at most
``max(a)`` times the largest Laplacian eigenvalue, the Nyquist wavenumber
squared; :class:`Leapfrog` takes the largest speed its step is stable for,
and refuses a run whose speed exceeds it anywhere on the grid.

**The tangent and the adjoint.** ``B`` is linear in its coefficient, so the
change of ``B(a) u`` with the coefficient, in a direction ``b``, is
``C(u) b == B(b) u``, here in direct form from the derivative: ``-(b u_x)_x``
plus, on an even grid, the term the library's operator adds on the Nyquist
cosine, which the derivative annihilates. Its transpose takes ``w`` to the
grid product ``u_x w_x`` plus the same Nyquist term. The tangent runs the
steps forward with ``delta a = 2 a delta theta``; the adjoint runs the
transposed steps backward, on the trajectory kept whole.

**The state.** The augmented state is ``(u, v, theta)`` on a direct sum of
the circle's spaces, with ``theta`` constant in time: state augmentation,
which a filter learns the speed through. ``theta`` is a field of a circle
space on the same grid, or one number, a speed constant around the circle,
on a one-dimensional Euclidean space. :class:`WaveSpeedSystem` is the
system, and its propagator over a whole number of steps an operator on the
state space carrying its derivative, whose adjoint is taken in the state
space's own metric (:meth:`LinearOperator.from_formal_adjoint`).

The model is written for a circle: its derivative is the Fourier one, and
the Nyquist term is that of a single even axis.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import irfft, rfft

from pygeoinf import DirectSum, EuclideanSpace, LinearOperator, Linearization, Operator
from pygeoinf.algebra.operators import EvaluationError
from pygeoinf.assimilation import AutonomousSystem, LinearAutonomousSystem
from pygeoinf.symmetric_space.circle import Circle

__all__ = [
    "SpeedTooHigh",
    "Leapfrog",
    "Trajectory",
    "WaveSpeedSystem",
    "FixedSpeedSystem",
    "RecordOperator",
    "stable_step",
    "exact_constant_speed",
]

#: How many units in the last place a count of steps may be from a whole
#: number and still be read as one; see :meth:`WaveSpeedSystem.propagator`.
_ULPS = 8


class SpeedTooHigh(EvaluationError):
    """A run was asked for at a wave speed its time step is unstable at.

    An :class:`~pygeoinf.algebra.operators.EvaluationError`: the model
    cannot be evaluated at that point, which an optimizer's line search or
    trust region takes as a step too far and a sampler as a rejected
    proposal; a filter that meets it stops."""


def stable_step(
    space: Circle, max_speed: float, cfl: float, interval: float, /
) -> float:
    """The time step: the longest that divides *interval* into whole steps
    and is at most *cfl* times leapfrog's stability bound at *max_speed*.

    The bound is ``2 / (max_speed k_N)`` with ``k_N`` the largest wavenumber
    the grid holds, ``pi n / L`` for ``n`` points on a circumference ``L``.

    Args:
        space: the circle.
        max_speed: the largest wave speed the step must be stable at.
        cfl: the fraction of the bound, below one.
        interval: the time the steps must divide, the analyses' cadence.

    Returns:
        The step.
    """
    if not 0.0 < cfl < 1.0:
        raise ValueError(
            f"The fraction of the stability bound is {cfl:g}; it must be in (0, 1)."
        )
    nyquist = math.pi * space.shape[0] / space.lengths[0]
    bound = cfl * 2.0 / (max_speed * nyquist)
    return interval / math.ceil(interval / bound - 1e-9)


class Trajectory:
    """The displacement at every step of a run, and its derivative, kept
    for the tangent and the adjoint.

    Attributes:
        coefficient: ``a``, the squared wave speed on the grid.
        displacements: ``u`` at the start and after each step.
        gradients: ``u_x`` at each of those.
    """

    def __init__(self, coefficient: np.ndarray, /) -> None:
        self.coefficient = coefficient
        self.displacements: list[np.ndarray] = []
        self.gradients: list[np.ndarray] = []


class Leapfrog:
    """Leapfrog steps of ``u_tt = -B(a) u`` on a circle's grid, with the
    tangent and the discrete adjoint of a run.

    Vectors are grid arrays, the circle's own. ``B(a)`` is the library's
    divergence-form operator on the circle's ``L2`` space (:meth:`operator`),
    applied in the steps in direct form (:meth:`force`), the same operator
    to rounding; the products and transposes here are those of the grid,
    which for the ``L2`` space's inner product, the grid's quadrature, are
    its adjoints.
    """

    def __init__(self, space: Circle, step: float, max_speed: float, /) -> None:
        """
        Args:
            space: the circle, of any order: the grid is what is used.
            step: the time step.
            max_speed: the largest wave speed the step is stable at, which a
                run may not exceed.

        Raises:
            ValueError: if the step exceeds the stability bound at
                *max_speed*.
        """
        self.space = space.with_order(0.0)
        n, length = self.space.shape[0], self.space.lengths[0]
        self.step = float(step)
        self.max_speed = float(max_speed)
        bound = 2.0 / (self.max_speed * math.pi * n / length)
        if not 0.0 < self.step < bound:
            raise ValueError(
                f"A step of {self.step:g} is not stable at a speed of "
                f"{self.max_speed:g}: it must be below the bound there, "
                f"{bound:g}, at which the Nyquist mode grows."
            )
        # The derivative's symbol on the real FFT's half spectrum; zero at the
        # Nyquist wavenumber, whose cosine's derivative the grid cannot hold.
        symbol = 2j * math.pi * np.fft.rfftfreq(n, d=length / n)
        if n % 2 == 0:
            symbol[-1] = 0.0
            self._nyquist = (math.pi * n / length) ** 2
        else:
            self._nyquist = 0.0
        self._symbol = symbol
        self._n = n
        self._alternating = (-1.0) ** np.arange(n)

    # ------------------------------------------------------------------ #
    #                The operator and its coefficient                    #
    # ------------------------------------------------------------------ #

    def coefficient_of(self, log_speed: np.ndarray, /) -> np.ndarray:
        """``a = exp(2 theta)`` on the grid, refused above the largest speed.

        Raises:
            ValueError: if the log speed is not finite everywhere.
            SpeedTooHigh: if the speed exceeds the largest anywhere.
        """
        log_speed = np.asarray(log_speed, dtype=float)
        if not np.all(np.isfinite(log_speed)):
            raise ValueError(
                "The log wave speed is not finite everywhere: a speed of zero "
                "or of infinity, or a NaN."
            )
        largest = float(np.max(log_speed))
        if not largest <= math.log(self.max_speed):
            raise SpeedTooHigh(
                f"The wave speed reaches {math.exp(largest):.4g}, above the "
                f"{self.max_speed:g} the time step is stable at: a run there "
                "would grow without bound, and is refused. Raise the largest "
                "speed, which shortens the step."
            )
        return np.exp(2.0 * log_speed)

    def operator(self, coefficient: np.ndarray, /) -> LinearOperator:
        """``B(a)``, the library's divergence-form operator on the circle's
        ``L2`` space."""
        return self.space.diffusion_operator(coefficient)

    def derivative(self, u: np.ndarray, /) -> np.ndarray:
        """``u_x``, the Fourier derivative on the grid."""
        return irfft(self._symbol * rfft(u), n=self._n)

    def _nyquist_part(self, u: np.ndarray, /) -> float:
        """The grid's mean of ``u`` against the alternating signs: the
        Nyquist cosine's coefficient, to a factor."""
        return float(np.mean(self._alternating * u))

    def coefficient_action(
        self, b: np.ndarray, u: np.ndarray, /, *, gradient: np.ndarray | None = None
    ) -> np.ndarray:
        """``C(u) b == B(b) u``: the change of ``B(a) u`` with the
        coefficient, in direction *b*.

        Args:
            b: the coefficient's direction, on the grid.
            u: the displacement.
            gradient: ``u_x``, if already at hand.
        """
        gradient = self.derivative(u) if gradient is None else gradient
        result = -self.derivative(b * gradient)
        if self._nyquist:
            result += (
                self._nyquist
                * float(np.mean(b))
                * self._nyquist_part(u)
                * self._alternating
            )
        return result

    def coefficient_transpose(
        self,
        u: np.ndarray,
        w: np.ndarray,
        /,
        *,
        gradient: np.ndarray | None = None,
        weight_gradient: np.ndarray | None = None,
    ) -> np.ndarray:
        """``C(u)^T w``, the transpose of :meth:`coefficient_action` in its
        coefficient: ``u_x w_x`` on the grid, plus the Nyquist term.

        Args:
            u: the displacement.
            w: the weight on ``B(b) u``.
            gradient: ``u_x``, if already at hand.
            weight_gradient: ``w_x``, if already at hand.
        """
        gradient = self.derivative(u) if gradient is None else gradient
        if weight_gradient is None:
            weight_gradient = self.derivative(w)
        result = gradient * weight_gradient
        if self._nyquist:
            result += self._nyquist * self._nyquist_part(u) * self._nyquist_part(w)
        return result

    # ------------------------------------------------------------------ #
    #                          Runs                                      #
    # ------------------------------------------------------------------ #

    def force(
        self,
        coefficient: np.ndarray,
        u: np.ndarray,
        /,
        *,
        gradient: np.ndarray | None = None,
    ) -> np.ndarray:
        """``B(a) u`` in direct form, :meth:`coefficient_action` with the
        coefficient itself: the library's operator, without building it, at
        a fraction of its cost an application. Part A checks the two agree
        to rounding."""
        return self.coefficient_action(coefficient, u, gradient=gradient)

    def run(
        self,
        u: np.ndarray,
        v: np.ndarray,
        coefficient: np.ndarray,
        steps: int,
        /,
        *,
        keep: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, Trajectory | None]:
        """*steps* leapfrog steps from ``(u, v)`` at the coefficient ``a``.

        Args:
            u: the displacement.
            v: the velocity.
            coefficient: ``a``, already checked by :meth:`coefficient_of`.
            steps: how many steps.
            keep: keep the trajectory, for the tangent and the adjoint.

        Returns:
            The displacement and the velocity at the end, and the trajectory
            if it was kept.
        """
        half = 0.5 * self.step
        u = np.array(u, dtype=float)
        v = np.array(v, dtype=float)
        trajectory = Trajectory(coefficient) if keep else None
        gradient = self.derivative(u)
        force = self.force(coefficient, u, gradient=gradient)
        if keep:
            trajectory.displacements.append(u)
            trajectory.gradients.append(gradient)
        for _ in range(steps):
            v = v - half * force
            u = u + self.step * v
            gradient = self.derivative(u)
            force = self.force(coefficient, u, gradient=gradient)
            v = v - half * force
            if keep:
                trajectory.displacements.append(u)
                trajectory.gradients.append(gradient)
        return u, v, trajectory

    def _linear_force(
        self,
        coefficient: np.ndarray,
        du: np.ndarray,
        da: np.ndarray,
        u: np.ndarray,
        gradient: np.ndarray,
        /,
    ) -> np.ndarray:
        """``B(a) du + B(da) u``, the force's change, as one divergence:
        ``-(a du_x + da u_x)_x`` and the two Nyquist terms."""
        result = -self.derivative(coefficient * self.derivative(du) + da * gradient)
        if self._nyquist:
            parts = float(np.mean(coefficient)) * self._nyquist_part(du) + float(
                np.mean(da)
            ) * self._nyquist_part(u)
            result += self._nyquist * parts * self._alternating
        return result

    def tangent(
        self,
        trajectory: Trajectory,
        du: np.ndarray,
        dv: np.ndarray,
        da: np.ndarray,
        /,
        *,
        record: dict[int, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The run's derivative along ``(du, dv, da)``, with ``da`` the
        coefficient's direction: the steps linearized and run forward.

        *record*, if given, maps step indices (zero the start) to a function
        of the displacement's change there, whose value replaces the
        function in the mapping."""
        coefficient = trajectory.coefficient
        half = 0.5 * self.step
        us, gradients = trajectory.displacements, trajectory.gradients
        du = np.array(du, dtype=float)
        dv = np.array(dv, dtype=float)
        da = np.asarray(da, dtype=float)
        force = self._linear_force(coefficient, du, da, us[0], gradients[0])
        if record is not None and 0 in record:
            record[0] = record[0](du)
        for k in range(1, len(us)):
            dv = dv - half * force
            du = du + self.step * dv
            force = self._linear_force(coefficient, du, da, us[k], gradients[k])
            dv = dv - half * force
            if record is not None and k in record:
                record[k] = record[k](du)
        return du, dv

    def adjoint(
        self,
        trajectory: Trajectory,
        wu: np.ndarray,
        wv: np.ndarray,
        /,
        *,
        injections: dict[int, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The transpose of :meth:`tangent`: the weights ``(wu, wv)`` on the
        run's end state carried back to its start, and gathered on the
        coefficient.

        *injections*, if given, maps step indices (zero the start) to weights
        on the displacement there, added as the sweep passes them: the
        transpose of a tangent that reads the displacement along the way.

        Returns:
            The weights on the initial displacement, velocity and
            coefficient.
        """
        coefficient = trajectory.coefficient
        half = 0.5 * self.step
        us, gradients = trajectory.displacements, trajectory.gradients
        lu = np.array(wu, dtype=float)
        lv = np.array(wv, dtype=float)
        la = np.zeros(self._n)
        # Each step is a half kick with the force at its start, a drift and a
        # half kick with the force at its end. Transposed and in reverse, the
        # weight on a force, -dt/2 times the velocity's, is spread over u by
        # B, which is symmetric, and over a by C(u)^T. The velocity's weight
        # is the same at the end kick of one step and the start kick of the
        # step before, so each B and each C(u_k)^T is applied once, a whole
        # step's weight at once, half at the window's two ends; both take
        # the velocity weight's derivative, made once.
        injections = {} if injections is None else injections
        last = len(us) - 1
        if last == 0:
            # No steps: the run is the identity, whatever the coefficient.
            return lu + injections.get(0, 0.0), lv, la
        weight_gradient = self.derivative(lv)
        pushed = self.force(coefficient, lv, gradient=weight_gradient)
        la -= half * self.coefficient_transpose(
            us[last], lv, gradient=gradients[last], weight_gradient=weight_gradient
        )
        for k in range(last, 0, -1):
            if k in injections:
                lu = lu + injections[k]
            lu = lu - half * pushed
            lv = lv + self.step * lu
            weight_gradient = self.derivative(lv)
            pushed = self.force(coefficient, lv, gradient=weight_gradient)
            lu = lu - half * pushed
            weight = half if k == 1 else self.step
            la -= weight * self.coefficient_transpose(
                us[k - 1],
                lv,
                gradient=gradients[k - 1],
                weight_gradient=weight_gradient,
            )
        if 0 in injections:
            lu = lu + injections[0]
        return lu, lv, la

    def run_transposed(
        self, wu: np.ndarray, wv: np.ndarray, coefficient: np.ndarray, steps: int, /
    ) -> tuple[np.ndarray, np.ndarray]:
        """The transpose of :meth:`run` at a fixed coefficient, which is
        linear in ``(u, v)``: the weights on the end state carried back to
        the start, the steps transposed and in reverse. No trajectory is
        needed, since the coefficient does not move."""
        half = 0.5 * self.step
        lu = np.array(wu, dtype=float)
        lv = np.array(wv, dtype=float)
        pushed = self.force(coefficient, lv)
        for _ in range(steps):
            lu = lu - half * pushed
            lv = lv + self.step * lu
            pushed = self.force(coefficient, lv)
            lu = lu - half * pushed
        return lu, lv

    def energy(self, u: np.ndarray, v: np.ndarray, coefficient: np.ndarray, /) -> float:
        """``(|v|^2 + <u, B(a) u>) / 2`` in the ``L2`` inner product, which
        leapfrog keeps bounded with no drift."""
        space = self.space
        return 0.5 * (
            space.inner_product(v, v)
            + space.inner_product(u, self.operator(coefficient)(u))
        )


def exact_constant_speed(
    space: Circle, u: np.ndarray, v: np.ndarray, speed: float, time: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """The semi-discrete equation's exact solution at a constant speed, mode
    by mode: each Fourier component oscillates at ``omega = c sqrt(lambda)``,
    the constant mode drifts at its velocity.

    Args:
        space: the circle.
        u: the initial displacement.
        v: the initial velocity.
        speed: the wave speed ``c``.
        time: the time elapsed.

    Returns:
        The displacement and the velocity at that time.
    """
    base = space.with_order(0.0)
    cu, cv = base.to_components(u), base.to_components(v)
    omega = speed * np.sqrt(base.laplacian_eigenvalues)
    moving = omega > 0.0
    cosine, sine = np.cos(omega * time), np.sin(omega * time)
    u_end = np.where(moving, cu * cosine, cu + cv * time)
    v_end = np.where(moving, cv * cosine, cv)
    safe = np.where(moving, omega, 1.0)
    u_end = u_end + np.where(moving, cv * sine / safe, 0.0)
    v_end = v_end - np.where(moving, cu * safe * sine, 0.0)
    return base.from_components(u_end), base.from_components(v_end)


# ---------------------------------------------------------------------- #
#                        The augmented system                            #
# ---------------------------------------------------------------------- #


def _extension(parameters: Any, grid: Circle, /) -> LinearOperator:
    """The log speed on the grid from the state's speed summand, in ``L2``:
    the identity from a circle, the constant field from one number."""
    if isinstance(parameters, EuclideanSpace):

        def constant(s: np.ndarray) -> np.ndarray:
            return np.full(grid.shape, float(s[0]))

        def total(w: np.ndarray) -> np.ndarray:
            return np.array([grid.inner_product(np.ones(grid.shape), w)])

        return LinearOperator.from_callables(parameters, grid, constant, adjoint=total)
    return LinearOperator.identity(grid)


class _AugmentedFlow(Operator):
    """A whole number of leapfrog steps of the augmented state
    ``(u, v, theta) -> (u_n, v_n, theta)``, with its derivative."""

    def __init__(self, space: DirectSum, leapfrog: Leapfrog, steps: int, /) -> None:
        super().__init__(space, space)
        self._leapfrog = leapfrog
        self._steps = int(steps)
        grid = leapfrog.space
        parameters = space.subspace(2)
        base_parameters = (
            parameters
            if isinstance(parameters, EuclideanSpace)
            else parameters.with_order(0.0)
        )
        self._base = DirectSum([grid, grid, base_parameters], labels=space.labels)
        self._extension = _extension(base_parameters, grid)

    def _value(self, x: tuple) -> tuple:
        u, v, theta = x
        leapfrog = self._leapfrog
        coefficient = leapfrog.coefficient_of(self._extension(theta))
        u_end, v_end, _ = leapfrog.run(u, v, coefficient, self._steps)
        return (u_end, v_end, np.array(theta, dtype=float))

    def _linearize(self, x: tuple) -> Linearization:
        u, v, theta = x
        leapfrog, extension = self._leapfrog, self._extension
        coefficient = leapfrog.coefficient_of(extension(theta))
        u_end, v_end, trajectory = leapfrog.run(
            u, v, coefficient, self._steps, keep=True
        )

        def tangent(dx: tuple) -> tuple:
            du, dv, dtheta = dx
            da = 2.0 * coefficient * extension(dtheta)
            du_end, dv_end = leapfrog.tangent(trajectory, du, dv, da)
            return (du_end, dv_end, np.array(dtheta, dtype=float))

        def adjoint(y: tuple) -> tuple:
            wu, wv, wtheta = y
            lu, lv, la = leapfrog.adjoint(trajectory, wu, wv)
            gathered = extension.adjoint(2.0 * coefficient * la)
            return (lu, lv, np.asarray(wtheta, dtype=float) + gathered)

        formal = LinearOperator.from_callables(
            self._base, self._base, tangent, adjoint=adjoint
        )
        derivative = LinearOperator.from_formal_adjoint(
            self.domain, self.codomain, formal
        )
        value = (u_end, v_end, np.array(theta, dtype=float))
        return Linearization(x, value, derivative)

    def __repr__(self) -> str:
        return f"AugmentedFlow({self._steps} steps of {self._leapfrog.step:g})"


class _SteppedSystem(AutonomousSystem):
    """A system whose propagator is a whole number of leapfrog steps.

    An elapsed time is read as the whole number of steps nearest it when it
    is that number to rounding, and refused otherwise; from two times the
    rounding allowed is that of the times themselves, so that times formed
    by adding intervals are read as the steps they are however long the
    record. Subclasses build the propagator over a number of steps,
    :meth:`_steps_propagator`.
    """

    def __init__(self, state_space: DirectSum, leapfrog: Leapfrog, /) -> None:
        super().__init__(state_space)
        self._leapfrog = leapfrog

    @property
    def leapfrog(self) -> Leapfrog:
        """The stepper, with a run's tangent and adjoint."""
        return self._leapfrog

    @property
    def step(self) -> float:
        """The time step."""
        return self._leapfrog.step

    def propagator(self, *times: float) -> Operator:
        """``Phi(duration)``, or ``Phi(t, s) == Phi(t - s)`` from two times:
        a whole number of leapfrog steps.

        Raises:
            ValueError: if the elapsed time is not a whole number of steps,
                or runs backward.
        """
        if len(times) != 2:
            return super().propagator(*times)
        later, earlier = float(times[0]), float(times[1])
        steps = self._whole_steps(later - earlier, max(abs(later), abs(earlier)))
        return super().propagator(steps * self.step)

    def _propagator(self, duration: float, /) -> Operator:
        steps = self._whole_steps(duration, 0.0)
        if steps == 0:
            return LinearOperator.identity(self._state_space)
        return self._steps_propagator(steps)

    def _steps_propagator(self, steps: int, /) -> Operator:
        """The propagator over a positive number of steps."""
        raise NotImplementedError

    def _whole_steps(self, duration: float, largest: float, /) -> int:
        """The number of steps an elapsed time is, *largest* the larger in
        magnitude of the two times it is the difference of (zero when it was
        given alone)."""
        duration, step = float(duration), self.step
        if not (math.isfinite(duration) and math.isfinite(largest)):
            raise ValueError(f"The elapsed time is {duration:g}; it must be finite.")
        count = duration / step
        steps = round(count)
        slack = _ULPS * np.finfo(float).eps * max(1.0, abs(count), largest / step)
        if abs(count - steps) > slack:
            raise ValueError(
                f"The elapsed time is {duration!r}, {count!r} steps of "
                f"{step:g}: the propagator exists for whole numbers of steps "
                "only."
            )
        if steps < 0:
            raise ValueError(
                f"The elapsed time is {duration:g}: the propagator runs forward."
            )
        return steps


class WaveSpeedSystem(_SteppedSystem):
    """The wave equation with its log wave speed in the state.

    The state is ``(u, v, theta)`` on a direct sum of three spaces: the
    displacement's and the velocity's, circles on one grid, and the log
    speed's, a circle on the same grid or a one-dimensional Euclidean space
    for a speed constant around the circle. ``theta`` does not change in
    time. The propagator over an elapsed time is that many leapfrog steps,
    which compose exactly, and carries its derivative, the tangent-linear
    model, with its adjoint in the state space's metric.
    """

    def __init__(
        self, state_space: DirectSum, /, *, step: float, max_speed: float
    ) -> None:
        """
        Args:
            state_space: the direct sum of the displacement's, the
                velocity's and the log speed's spaces.
            step: the time step.
            max_speed: the largest wave speed a run accepts.

        Raises:
            ValueError: if the summands do not fit, or the step is not
                stable at the largest speed.
        """
        if not isinstance(state_space, DirectSum) or len(state_space.subspaces) != 3:
            raise ValueError(
                "The state space is the direct sum of the displacement's, the "
                "velocity's and the log speed's spaces."
            )
        displacement, velocity, parameters = state_space.subspaces
        if not isinstance(displacement, Circle):
            raise ValueError("The displacement's space is a circle.")
        for summand in (velocity, parameters):
            if isinstance(summand, Circle):
                if summand.shape != displacement.shape or not np.isclose(
                    summand.lengths[0], displacement.lengths[0]
                ):
                    raise ValueError("Every circle of the state shares one grid.")
            elif not (
                summand is parameters
                and isinstance(summand, EuclideanSpace)
                and summand.dim == 1
            ):
                raise ValueError(
                    "The velocity is a circle on the displacement's grid, and "
                    "the log speed one too, or a single number."
                )
        super().__init__(state_space, Leapfrog(displacement, step, max_speed))

    def _steps_propagator(self, steps: int, /) -> Operator:
        return _AugmentedFlow(self._state_space, self._leapfrog, steps)

    def __repr__(self) -> str:
        return f"WaveSpeedSystem({self._state_space.dim}, step={self.step:g})"


class FixedSpeedSystem(_SteppedSystem, LinearAutonomousSystem):
    """The wave equation at one known, constant wave speed: linear.

    The state is ``(u, v)`` on the direct sum of the displacement's and the
    velocity's spaces, circles on one grid, and the propagator over an
    elapsed time is that many leapfrog steps at the speed, the steps the
    augmented system takes at the same speed. The propagator is assembled
    into a matrix when it is first asked for, by one run from each basis
    vector, and kept for its elapsed time, so that a filter that propagates
    a dense covariance over equal intervals multiplies matrices; its adjoint
    is the transposed steps, taken in the state space's metric.
    """

    def __init__(
        self,
        state_space: DirectSum,
        /,
        *,
        log_speed: float,
        step: float,
        max_speed: float,
    ) -> None:
        """
        Args:
            state_space: the direct sum of the displacement's and the
                velocity's spaces.
            log_speed: ``log c``, the same everywhere.
            step: the time step.
            max_speed: the largest wave speed the step is stable at.

        Raises:
            ValueError: if the summands do not fit, the step is not stable at
                the largest speed, or the log speed is not finite.
            SpeedTooHigh: if the speed exceeds the largest.
        """
        if not isinstance(state_space, DirectSum) or len(state_space.subspaces) != 2:
            raise ValueError(
                "The state space is the direct sum of the displacement's and "
                "the velocity's spaces."
            )
        displacement, velocity = state_space.subspaces
        if not (
            isinstance(displacement, Circle)
            and isinstance(velocity, Circle)
            and velocity.shape == displacement.shape
            and np.isclose(velocity.lengths[0], displacement.lengths[0])
        ):
            raise ValueError(
                "The displacement and the velocity share one circle's grid."
            )
        leapfrog = Leapfrog(displacement, step, max_speed)
        super().__init__(state_space, leapfrog)
        self._log_speed = float(log_speed)
        self._coefficient = leapfrog.coefficient_of(
            np.full(displacement.shape, self._log_speed)
        )

    @property
    def log_speed(self) -> float:
        """``log c``."""
        return self._log_speed

    def _steps_propagator(self, steps: int, /) -> LinearOperator:
        leapfrog, coefficient = self._leapfrog, self._coefficient
        grid = leapfrog.space

        def value(x: tuple) -> tuple:
            u, v, _ = leapfrog.run(x[0], x[1], coefficient, steps)
            return (u, v)

        def adjoint(y: tuple) -> tuple:
            return leapfrog.run_transposed(y[0], y[1], coefficient, steps)

        base = DirectSum([grid, grid], labels=self._state_space.labels)
        formal = LinearOperator.from_callables(base, base, value, adjoint=adjoint)
        space = self._state_space
        return LinearOperator.from_formal_adjoint(space, space, formal).assembled()

    def __repr__(self) -> str:
        return (
            f"FixedSpeedSystem({self._state_space.dim}, speed "
            f"{math.exp(self._log_speed):.4g}, step={self.step:g})"
        )


class RecordOperator(Operator):
    """The augmented initial state to the receivers' readings at every
    analysis: the whole record in one run.

    The forward map of the strong-constraint batch problem, written for the
    window: one leapfrog run over it, the displacement read at each analysis
    by a matrix on the grid's values; its derivative one tangent run reading
    the same way, and the derivative's adjoint one backward run with each
    analysis's weights injected as it passes, taken in the state space's
    metric once for the whole record. The library's batch problem composes
    the same map interval by interval, each interval's adjoint lifted to the
    metric on its own; the values agree to rounding.
    """

    def __init__(
        self,
        state_space: DirectSum,
        data_space: Any,
        leapfrog: Leapfrog,
        steps: int,
        count: int,
        readings: np.ndarray,
        /,
    ) -> None:
        """
        Args:
            state_space: the augmented state's direct sum.
            data_space: the record's, a direct sum of one Euclidean space an
                analysis, whose inner product is the dot product: the
                adjoint takes it as its own.
            leapfrog: the stepper.
            steps: the steps between analyses.
            count: the analyses.
            readings: the matrix taking the displacement's grid values to an
                analysis's data.

        Raises:
            ValueError: if the counts, the readings' shape, the data space
                or the state's grid do not fit together.
        """
        readings = np.asarray(readings, dtype=float)
        if int(steps) < 1 or int(count) < 1:
            raise ValueError(
                f"A record has at least one analysis of at least one step; got "
                f"{count} of {steps}."
            )
        if readings.ndim != 2 or readings.shape[1] != leapfrog.space.dim:
            raise ValueError(
                f"The readings take the grid's {leapfrog.space.dim} values to "
                f"an analysis's data; got a matrix of shape {readings.shape}."
            )
        summands = getattr(data_space, "subspaces", ())
        if len(summands) != int(count) or any(
            not isinstance(summand, EuclideanSpace) or summand.dim != readings.shape[0]
            for summand in summands
        ):
            raise ValueError(
                f"The data space is one Euclidean space of {readings.shape[0]} "
                f"for each of the {count} analyses."
            )
        if state_space.subspace(0).shape != leapfrog.space.shape:
            raise ValueError("The state's grid is the stepper's.")
        super().__init__(state_space, data_space)
        self._leapfrog = leapfrog
        self._steps = int(steps)
        self._count = int(count)
        self._readings = readings
        grid = leapfrog.space
        parameters = state_space.subspace(2)
        base_parameters = (
            parameters
            if isinstance(parameters, EuclideanSpace)
            else parameters.with_order(0.0)
        )
        self._base = DirectSum([grid, grid, base_parameters], labels=state_space.labels)
        self._extension = _extension(base_parameters, grid)
        # The grid's quadrature weight: the L2 inner product is it times the
        # grid's dot product, so the L2 adjoint of a map read on the grid is
        # its transpose over it.
        self._cell = grid.lengths[0] / grid.shape[0]

    def _indices(self) -> range:
        """The step index of each analysis."""
        return range(self._steps, self._steps * self._count + 1, self._steps)

    def _value(self, x: tuple) -> tuple:
        u, v, theta = x
        leapfrog = self._leapfrog
        coefficient = leapfrog.coefficient_of(self._extension(theta))
        data = []
        for _ in range(self._count):
            u, v, _ = leapfrog.run(u, v, coefficient, self._steps)
            data.append(self._readings @ u)
        return tuple(data)

    def _linearize(self, x: tuple) -> Linearization:
        u, v, theta = x
        leapfrog, extension = self._leapfrog, self._extension
        readings, cell = self._readings, self._cell
        coefficient = leapfrog.coefficient_of(extension(theta))
        _, _, trajectory = leapfrog.run(
            u, v, coefficient, self._steps * self._count, keep=True
        )
        indices = self._indices()
        value = tuple(readings @ trajectory.displacements[k] for k in indices)

        def tangent(dx: tuple) -> tuple:
            du, dv, dtheta = dx
            da = 2.0 * coefficient * extension(dtheta)
            record = {k: (lambda change: readings @ change) for k in indices}
            leapfrog.tangent(trajectory, du, dv, da, record=record)
            return tuple(record[k] for k in indices)

        def adjoint(y: tuple) -> tuple:
            injections = {
                k: readings.T @ np.asarray(weight) for k, weight in zip(indices, y)
            }
            zero = np.zeros(leapfrog.space.shape)
            lu, lv, la = leapfrog.adjoint(trajectory, zero, zero, injections=injections)
            gathered = extension.adjoint(2.0 * coefficient * la / cell)
            return (lu / cell, lv / cell, gathered)

        formal = LinearOperator.from_callables(
            self._base, self.codomain, tangent, adjoint=adjoint
        )
        derivative = LinearOperator.from_formal_adjoint(
            self.domain, self.codomain, formal
        )
        return Linearization(x, value, derivative)

    def __repr__(self) -> str:
        return f"RecordOperator({self._count} analyses of {self._steps} steps)"
