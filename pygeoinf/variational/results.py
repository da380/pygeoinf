"""
What a fit returns: the posterior approximated by a transported reference.
"""

from __future__ import annotations

from typing import Any

from numpy.random import Generator

from ..algebra.operators import Operator
from ..algebra.spaces import resolve_rng
from ..numerics.optimization import OptimizationResult
from ..numerics.randomized import Estimate
from ..probability.absolutely_continuous import AbsolutelyContinuousMeasure
from ..probability.reference import GaussianReference
from ..sampling.target import Target
from .determinants import LogDeterminant
from .transport import TransportFamily

__all__ = ["VariationalPosterior"]


class VariationalPosterior(AbsolutelyContinuousMeasure):
    """A posterior approximated by ``q == T # nu``, a fitted member of a
    transport family applied to the reference.

    It has two readings, as the Laplace approximation's Gaussian does.
    Draws, :meth:`sample`, are exact draws of ``q``: a reference draw sent
    through the map. The density, :attr:`relative_log_density`, is the exact
    posterior's against the prior, ``-Phi / T``, with an unknown normalizer.
    So a sampler handed this measure samples the exact posterior, and a run
    of chains can start from its draws.

    The free energy ``F == KL(q || mu) - log Z`` measures the approximation.
    ``-F`` is a lower bound on the log evidence, and ``KL(q || nu)`` says how
    far the fit moved from its reference. Both are carried as estimates over
    the fit's own sample, which makes them biased low.
    :meth:`estimate_free_energy` gives an unbiased estimate from fresh draws.

    Args:
        target: the residual potential and its reference the fit was made on.
        family: the transport family, built on that reference.
        parameters: the fitted parameters.
        fit: how the optimizer stopped.
        free_energy: the free energy at the parameters, over the fit's
            sample.
        relative_entropy: ``KL(q || nu)`` there, over the same sample.
    """

    def __init__(
        self,
        target: Target,
        family: TransportFamily,
        parameters: tuple,
        /,
        *,
        fit: OptimizationResult,
        free_energy: Estimate,
        relative_entropy: Estimate,
    ) -> None:
        super().__init__(target.prior, target.log_density_against_prior())
        self._target = target
        self._family = family
        self._parameters = parameters
        self._fit = fit
        self._free_energy = free_energy
        self._relative_entropy = relative_entropy
        self._transport: Operator | None = None

    @property
    def target(self) -> Target:
        """The residual potential and its reference."""
        return self._target

    @property
    def family(self) -> TransportFamily:
        """The transport family the map is a member of."""
        return self._family

    @property
    def parameters(self) -> tuple:
        """The fitted parameters."""
        return self._parameters

    @property
    def source(self) -> GaussianReference:
        """``nu``, the Gaussian the map transports."""
        return self._family.reference

    @property
    def transport(self) -> Operator:
        """``T``, the fitted map, with its derivative."""
        if self._transport is None:
            self._transport = self._family.map(self._parameters)
        return self._transport

    @property
    def fit(self) -> OptimizationResult:
        """How the optimizer stopped."""
        return self._fit

    @property
    def free_energy(self) -> Estimate:
        """``F``, over the fit's sample."""
        return self._free_energy

    @property
    def evidence_lower_bound(self) -> Estimate:
        """``-F``, over the fit's sample: a lower bound on the log evidence,
        up to its standard error and its bias."""
        f = self._free_energy
        return Estimate(-f.value, f.standard_error, f.samples)

    @property
    def relative_entropy(self) -> Estimate:
        """``KL(q || nu)``, over the fit's sample."""
        return self._relative_entropy

    @property
    def can_sample(self) -> bool:
        """True: a draw is a reference draw sent through the map."""
        return True

    def sample(self, *, rng: Generator | None = None) -> Any:
        """One exact draw of ``q``.

        Args:
            rng: the generator.

        Returns:
            A model.
        """
        return self.transport(self.source.sample(rng=resolve_rng(rng)))

    def inverse(self, x: Any, /, *, rtol: float = 1e-12) -> Any:
        """The reference point the map sends to *x*.

        Args:
            x: a model.
            rtol: the accuracy; see
                :meth:`~pygeoinf.variational.transport.TransportFamily.inverse`.

        Returns:
            The model ``u`` with ``T(u) == x``.
        """
        return self._family.inverse(self._parameters, x, rtol=rtol)

    def estimate_free_energy(
        self,
        /,
        *,
        draws: int = 256,
        log_determinant: LogDeterminant | None = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> tuple[Estimate, Estimate]:
        """The free energy and ``KL(q || nu)`` over fresh draws, unbiased up to
        the determinants' truncation.

        Args:
            draws: the number of reference draws.
            log_determinant: how the determinants are computed; a
                :class:`~pygeoinf.variational.determinants.ProjectedDeterminant`
                if omitted.
            rng: the generator.
            n_jobs: workers over the draws.

        Returns:
            The free energy and the relative entropy.
        """
        from .fitting import FreeEnergy

        objective = FreeEnergy(
            self._family,
            self._target,
            draws=draws,
            log_determinant=log_determinant,
            rng=rng,
            n_jobs=n_jobs,
        )
        return objective.estimate(self._parameters)

    def __repr__(self) -> str:
        return (
            f"VariationalPosterior(stages={self._family.stage_count}, "
            f"free_energy={self._free_energy!r})"
        )
