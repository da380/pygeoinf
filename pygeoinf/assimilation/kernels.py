"""
Markov kernels: an evolution known through draws of the next state.

A system with an input and a measure on that input defines, for each
interval, a **Markov kernel**: for every state at the earlier time, a law of
the state at the later one. A :class:`MarkovKernel` is that object for one
interval, and it offers one thing: given a state, draw the next,

    x_t ~ K(t, s)(x_s, .).

The forecast of a measure is then ``K @ mu``, the law of a state drawn from
``mu`` and carried through the kernel. An
:class:`~pygeoinf.assimilation.problem.AssimilationProblem` hands out the
kernel of any of its intervals, derived from the system and its process
uncertainty: an input is drawn and the evolution applied.

Some models are given the other way round. A stochastic simulator draws its
own noise and returns the next state, with no input to name and no operator
to differentiate. A :class:`StochasticSystem` is a system of that kind: it
takes the place of a driven system and its process uncertainty in an
assimilation problem, and the methods that need no more than draws of the
next state run on it unchanged, an ensemble Kalman filter among them.

**A kernel has no transition density.** With noise of trace-class covariance
on a function space, the laws of the next state from two different states
are typically mutually singular: their expectations differ by a vector
outside the Cameron-Martin space of the noise. A ratio of transition
densities then has no limit as a discretization is refined, however well it
is defined on each grid. What survives refinement is sampling, together with
the likelihood of the data, which live in a finite-dimensional space; so a
kernel here samples and does nothing else.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from numpy.random import Generator

from ..algebra.spaces import HilbertSpace, resolve_rng
from ..parallel import parallel_map
from ..probability.base import ProbabilityMeasure
from .systems import _forward_interval

__all__ = ["MarkovKernel", "StochasticSystem"]


class _Carried(ProbabilityMeasure):
    """The law of a state drawn from a measure and carried through a kernel.

    It samples, and claims no moments: they are those of the kernel's image,
    which is known only through its draws.
    """

    def __init__(self, base: ProbabilityMeasure, kernel: "MarkovKernel", /) -> None:
        super().__init__(kernel.state_space)
        self._base = base
        self._kernel = kernel

    @property
    def can_sample(self) -> bool:
        """Only if the measure the state is drawn from can be."""
        return self._base.can_sample

    def sample(self, *, rng: Generator | None = None) -> Any:
        """Draw a state from the base measure, then the next state from it."""
        rng = resolve_rng(rng)
        return self._kernel.sample(self._base.sample(rng=rng), rng=rng)

    def __repr__(self) -> str:
        return f"{self._kernel!r} @ {self._base!r}"


class MarkovKernel:
    """The law of the state at a later time given the state at an earlier
    one, over one interval, known through its draws."""

    def __init__(
        self,
        state_space: HilbertSpace,
        sample: Callable[[Any, Generator], Any],
        /,
    ) -> None:
        """
        Args:
            state_space: the space the state lives in.
            sample: ``(state, rng) -> next state``, drawing whatever is
                random in the evolution from the generator it is given and
                from nowhere else. The state it is given is a copy made for
                the call, so it may be updated in place and returned.
        """
        self._state_space = state_space
        self._sample = sample

    @property
    def state_space(self) -> HilbertSpace:
        """The space the state lives in."""
        return self._state_space

    def sample(self, state: Any, /, *, rng: Generator | None = None) -> Any:
        """Draw the next state, given the state at the earlier time.

        Args:
            state: the state at the earlier time. It is not changed: the
                kernel's function is given a copy of it.
            rng: the generator to draw with.

        Returns:
            A draw of the state at the later time, a vector of its own.
        """
        # A copy, because a simulator may advance its state in place, and
        # the caller's vector is still the caller's: a member of an
        # ensemble, or a state of a trajectory already handed out.
        return self._sample(self._state_space.copy(state), resolve_rng(rng))

    def samples(
        self,
        states: Sequence[Any],
        /,
        *,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> list[Any]:
        """Draw the next state of each of several states, independently.

        The loop over the members of an ensemble. Each state is given a
        generator of its own, spawned from *rng*, whether or not the loop
        runs in parallel, so the draws are a function of the seed alone and
        do not change with ``n_jobs``.

        Args:
            states: the states at the earlier time.
            rng: the generator the streams are spawned from.
            n_jobs: workers, one evolution for each state. Serial by
                default; see :mod:`pygeoinf.parallel`.

        Returns:
            The next state of each, in order.
        """
        states = list(states)
        streams = resolve_rng(rng).spawn(len(states))
        return parallel_map(
            lambda pair: self.sample(pair[0], rng=pair[1]),
            list(zip(states, streams)),
            n_jobs=n_jobs,
        )

    def forecast(self, measure: ProbabilityMeasure, /) -> ProbabilityMeasure:
        """``K @ mu``: the law of the next state, for a state of law ``mu``.

        Args:
            measure: the law of the state at the earlier time.

        Returns:
            A measure on the state space that can be sampled whenever
            *measure* can, by drawing a state and then its next state. It
            claims no expectation and no covariance.

        Raises:
            ValueError: if *measure* is not on the state space.
        """
        if measure.domain != self._state_space:
            raise ValueError(
                f"The measure lives on {measure.domain!r}, not on the state "
                f"space {self._state_space!r}."
            )
        return _Carried(measure, self)

    def __matmul__(self, measure: ProbabilityMeasure) -> ProbabilityMeasure:
        """``K @ mu`` is :meth:`forecast`."""
        if not isinstance(measure, ProbabilityMeasure):
            return NotImplemented
        return self.forecast(measure)

    def __repr__(self) -> str:
        return f"MarkovKernel({self._state_space!r})"


class StochasticSystem:
    """An evolution given only as draws: from a state, the next state.

    The system for a stochastic simulator, which draws its own noise. Over
    the interval from ``s`` to ``t`` it offers the :class:`MarkovKernel`
    ``K(t, s)`` and nothing else: no input space, no evolution operator and
    no derivative. In an
    :class:`~pygeoinf.assimilation.problem.AssimilationProblem` it stands
    where a driven system and its process uncertainty would, so the problem
    takes no ``process_error`` with it; it can be forecast, simulated and
    filtered by an ensemble, and has no batch problem, which needs the
    evolution as an operator.

    Built from a function, or subclassed with :meth:`_sample` overridden.
    """

    def __init__(
        self,
        state_space: HilbertSpace,
        /,
        *,
        sample: Callable[[float, float, Any, Generator], Any] | None = None,
    ) -> None:
        """
        Args:
            state_space: the space the state lives in.
            sample: ``(t, s, state, rng) -> next state``: a draw of the state
                at time ``t`` given the state at the earlier time ``s``,
                taking everything random from the generator it is given.
                The state it is given is a copy made for the call, so it
                may be updated in place and returned. Omitted by a subclass
                that overrides :meth:`_sample`.
        """
        self._state_space = state_space
        self._sample_function = sample

    @property
    def state_space(self) -> HilbertSpace:
        """The space the state lives in."""
        return self._state_space

    def kernel(self, t: float, s: float, /) -> MarkovKernel:
        """``K(t, s)``, the law of the state at ``t`` given the state at ``s``.

        Args:
            t: the time evolved to, no earlier than ``s``.
            s: the time evolved from.

        Returns:
            The kernel, which draws through this system.

        Raises:
            ValueError: if either time is not a finite number, or ``t``
                precedes ``s``.
        """
        t, s = _forward_interval("A kernel", t, s)

        def sample(state: Any, rng: Generator) -> Any:
            return self._sample(t, s, state, rng)

        return MarkovKernel(self._state_space, sample)

    def _sample(self, t: float, s: float, state: Any, rng: Generator, /) -> Any:
        """A draw of the state at ``t`` given the state at ``s``, which is a
        copy made for the call. Subclasses override this."""
        if self._sample_function is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no sample function and does "
                "not override _sample."
            )
        return self._sample_function(t, s, state, rng)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._state_space!r})"
