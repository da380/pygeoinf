"""
How a transport family is fitted to a target: the free energy over a fixed
sample of draws, and the optimizer that minimizes it.

:class:`FreeEnergy` is the free energy of a family on a target, averaged over
a sample of reference draws and determinant probes drawn once. With the
sample fixed it is one deterministic functional of the parameters, with an
exact gradient. So any optimizer of :mod:`pygeoinf.numerics.optimization`
minimizes it, with that optimizer's own stopping tests. This is the
sample-average approximation of the expected free energy. Its minimizer
converges to the true one as the sample grows.

:class:`SampleAverage` is the fit that does this. It holds the budget, the
generator and the workers, as a population of chains does for a move.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from numpy.random import Generator

from ..algebra.linearization import QuadraticModel
from ..algebra.operators import Functional, LinearFunctional
from ..algebra.spaces import resolve_rng
from ..numerics.optimization import LBFGS, Optimizer
from ..numerics.randomized import Estimate
from ..parallel import parallel_map
from ..sampling.target import Target
from .determinants import LogDeterminant, ProjectedDeterminant
from .transport import DrawTerms, TransportFamily, TransportMap

if TYPE_CHECKING:  # pragma: no cover
    from .results import VariationalPosterior

__all__ = ["Fit", "FreeEnergy", "SampleAverage"]


class FreeEnergy(Functional):
    """``F(theta) == mean_i [Phi_ref(T u_i) + log dq/dnu (T u_i)]`` over a
    fixed sample of draws.

    Each draw ``u_i == m + xi_i`` of the reference comes with its own
    determinant probes for every stage. All are drawn here, once, each draw
    from its own generator spawned from *rng*. So the functional is the same
    whatever the number of workers. Its value and gradient are the means of
    the draws' (:meth:`TransportFamily.evaluate_draw`). A draw whose
    transported model the potential cannot be evaluated at raises
    :class:`~pygeoinf.algebra.operators.EvaluationError`, so a line search
    steps back from it.

    Args:
        family: the family, built on the target's reference.
        target: the residual potential and its reference.
        draws: the number of reference draws.
        log_determinant: how the stages' determinants are computed; a
            :class:`~pygeoinf.variational.determinants.ProjectedDeterminant`
            if omitted.
        rng: the generator the draws' own are spawned from.
        n_jobs: workers over the draws, each evaluation.

    Raises:
        ValueError: for fewer than two draws, or a family built on another
            reference than the target's.
        TypeError: if the determinant route is not a ``LogDeterminant``.
    """

    def __init__(
        self,
        family: TransportFamily,
        target: Target,
        /,
        *,
        draws: int = 64,
        log_determinant: LogDeterminant | None = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        super().__init__(family.parameter_space)
        if draws < 2:
            raise ValueError(
                f"A free energy is averaged over at least two draws, got {draws}."
            )
        if family.reference is not target.reference:
            raise ValueError(
                "The family is built on the target's reference: "
                "transport.on(target.reference)."
            )
        log_determinant = (
            ProjectedDeterminant() if log_determinant is None else log_determinant
        )
        if not isinstance(log_determinant, LogDeterminant):
            raise TypeError(
                "A determinant route is a LogDeterminant, not a "
                f"{type(log_determinant).__name__}."
            )
        self._family = family
        self._target = target
        self._log_determinant = log_determinant
        self._n_jobs = n_jobs
        reference = family.reference
        sample = []
        for stream in resolve_rng(rng).spawn(int(draws)):
            fluctuation = reference.fluctuation(rng=stream)
            probes = [
                log_determinant.probes(family, rng=stream)
                for _ in range(family.stage_count)
            ]
            sample.append((fluctuation, probes))
        self._sample = sample

    @property
    def family(self) -> TransportFamily:
        """The family whose parameters this is a functional of."""
        return self._family

    @property
    def target(self) -> Target:
        """The residual potential and its reference."""
        return self._target

    @property
    def log_determinant(self) -> LogDeterminant:
        """How the stages' determinants are computed."""
        return self._log_determinant

    @property
    def draws(self) -> int:
        """The number of reference draws averaged over."""
        return len(self._sample)

    def terms(self, parameters: tuple, /, *, gradient: bool = False) -> list[DrawTerms]:
        """Each draw's integrand, in the sample's order.

        Args:
            parameters: a vector of the family's parameter space.
            gradient: whether each draw's gradient is computed too.

        Returns:
            One record per draw.
        """
        evaluation = _DrawEvaluation(
            self._family, self._target, parameters, self._log_determinant, gradient
        )
        return parallel_map(evaluation, self._sample, n_jobs=self._n_jobs)

    def estimate(self, parameters: tuple, /) -> tuple[Estimate, Estimate]:
        """The free energy and ``KL(q || nu)`` at the parameters, with their
        standard errors over the sample.

        At the parameters a fit returns, both are biased low: the parameters
        were chosen to make this sample's mean small. Draws not used in the
        fit give an unbiased estimate; see
        :meth:`~pygeoinf.variational.results.VariationalPosterior.estimate_free_energy`.

        Args:
            parameters: a vector of the family's parameter space.

        Returns:
            The free energy and the relative entropy.
        """
        return _estimates(self.terms(parameters))

    def _value(self, parameters: tuple) -> float:
        return float(np.mean([term.value for term in self.terms(parameters)]))

    def _linearize(self, parameters: tuple) -> QuadraticModel:
        terms = self.terms(parameters, gradient=True)
        space = self.domain
        weight = 1.0 / len(terms)
        gradient = space.zero()
        for term in terms:
            gradient = space.axpy(weight, term.gradient, gradient)
        value = float(np.mean([term.value for term in terms]))
        return QuadraticModel(
            parameters, value, LinearFunctional.from_representer(space, gradient)
        )

    def __repr__(self) -> str:
        return f"FreeEnergy(draws={self.draws}, {self._log_determinant!r})"


class Fit(ABC):
    """How a transport family is fitted to a target."""

    @abstractmethod
    def __call__(
        self, target: Target, transport: TransportMap, /, *, start: Any = None
    ) -> "VariationalPosterior":
        """Fit the family to the target.

        Args:
            target: the residual potential and its reference.
            transport: the family, described.
            start: the parameters to start from; the reference's identity if
                omitted.

        Returns:
            The fitted approximation.
        """


class SampleAverage(Fit):
    """Minimize the free energy over a fixed sample of draws.

    Called on a target and a transport map, it builds the family on the
    target's reference and draws the sample. It then minimizes the
    :class:`FreeEnergy` from the reference's identity, or from the parameters
    given, and returns the approximation at the minimizer.

    Args:
        draws: the number of reference draws in the sample.
        log_determinant: how the stages' determinants are computed; a
            :class:`~pygeoinf.variational.determinants.ProjectedDeterminant`
            if omitted.
        optimizer: the method; :class:`~pygeoinf.numerics.optimization.LBFGS`
            if omitted. Its stopping tests are the fit's.
        rng: the generator the sample is drawn from.
        n_jobs: workers over the draws, at every evaluation.

    Raises:
        ValueError: for fewer than two draws.
        TypeError: if the optimizer is not an ``Optimizer``.
    """

    def __init__(
        self,
        /,
        *,
        draws: int = 64,
        log_determinant: LogDeterminant | None = None,
        optimizer: Optimizer | None = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        if draws < 2:
            raise ValueError(
                f"A free energy is averaged over at least two draws, got {draws}."
            )
        optimizer = LBFGS() if optimizer is None else optimizer
        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f"An optimizer is an Optimizer, not a {type(optimizer).__name__}."
            )
        self._draws = int(draws)
        self._log_determinant = log_determinant
        self._optimizer = optimizer
        self._rng = rng
        self._n_jobs = n_jobs

    @property
    def draws(self) -> int:
        """The number of reference draws in the sample."""
        return self._draws

    @property
    def optimizer(self) -> Optimizer:
        """The method the free energy is minimized with."""
        return self._optimizer

    def __call__(
        self, target: Target, transport: TransportMap, /, *, start: Any = None
    ) -> "VariationalPosterior":
        """Fit the family to the target.

        Args:
            target: the residual potential against a Gaussian reference, with
                a gradient.
            transport: the family, described.
            start: the parameters to start from, a vector of the family's
                parameter space; the reference's identity if omitted.

        Returns:
            The fitted approximation. Its free energy and relative entropy
            are this sample's, and its ``fit`` says how the optimizer
            stopped.

        Raises:
            ValueError: if the target has no gradient, or its reference is a
                mixture or follows the state.
            TypeError: if *transport* is not a ``TransportMap``.
        """
        from .results import VariationalPosterior

        if not isinstance(transport, TransportMap):
            raise TypeError(
                f"A fit is of a TransportMap, not a {type(transport).__name__}."
            )
        _check_target(target)
        family = transport.on(target.reference)
        objective = FreeEnergy(
            family,
            target,
            draws=self._draws,
            log_determinant=self._log_determinant,
            rng=self._rng,
            n_jobs=self._n_jobs,
        )
        start = family.initial_parameters() if start is None else start
        result = self._optimizer.minimize(objective, start)
        terms = objective.terms(result.minimizer)
        free_energy, relative_entropy = _estimates(terms)
        log_determinants = [term.log_determinant for term in terms]
        return VariationalPosterior(
            target,
            family,
            result.minimizer,
            fit=result,
            free_energy=free_energy,
            relative_entropy=relative_entropy,
            realized_contrast=max(log_determinants) - min(log_determinants),
        )

    def __repr__(self) -> str:
        return f"SampleAverage(draws={self._draws}, optimizer={type(self._optimizer).__name__})"


class _DrawEvaluation:
    """One draw's integrand at fixed parameters, as a callable a worker
    process can be sent."""

    def __init__(
        self,
        family: TransportFamily,
        target: Target,
        parameters: tuple,
        log_determinant: LogDeterminant,
        gradient: bool,
        /,
    ) -> None:
        self._family = family
        self._target = target
        self._parameters = parameters
        self._log_determinant = log_determinant
        self._gradient = gradient

    def __call__(self, item: tuple[Any, Sequence[Any]], /) -> DrawTerms:
        fluctuation, probes = item
        return self._family.evaluate_draw(
            self._target,
            self._parameters,
            fluctuation,
            probes,
            self._log_determinant,
            gradient=self._gradient,
        )


def _estimates(terms: Sequence[DrawTerms], /) -> tuple[Estimate, Estimate]:
    """The means of the integrand and of ``log dq/dnu``, with standard errors."""
    count = len(terms)
    values = np.array([term.value for term in terms])
    ratios = np.array([term.log_ratio for term in terms])

    def estimate(sample: np.ndarray) -> Estimate:
        return Estimate(
            float(sample.mean()), float(sample.std(ddof=1) / np.sqrt(count)), count
        )

    return estimate(values), estimate(ratios)


def _check_target(target: Target, /) -> None:
    """Refuse a target a transport family cannot be fitted to.

    Raises:
        TypeError: if it is not a ``Target``.
        ValueError: if it has no gradient, or its reference is a mixture or
            follows the state.
    """
    if not isinstance(target, Target):
        raise TypeError(f"A fit is to a Target, not a {type(target).__name__}.")
    if not target.has_gradient:
        raise ValueError(
            "The free energy's gradient needs the potential's: the target has none."
        )
    if target.is_mixture or target.is_local:
        raise ValueError(
            "A transport family moves within one Gaussian reference's "
            "Cameron-Martin space; a mixture reference, or one that follows the "
            "state, has none."
        )
