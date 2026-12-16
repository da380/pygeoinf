"""
What a fit returns: the posterior approximated by a transported reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.random import Generator

from ..algebra.operators import Functional, LinearOperator, Operator
from ..algebra.spaces import HilbertSpace, resolve_rng
from ..numerics.optimization import OptimizationResult
from ..numerics.randomized import Estimate
from ..parallel import parallel_map
from ..probability.absolutely_continuous import AbsolutelyContinuousMeasure
from ..probability.reference import GaussianReference
from ..sampling.target import State, Target
from .determinants import ExactDeterminant, LogDeterminant
from .transport import TransportFamily, _inclusion

if TYPE_CHECKING:  # pragma: no cover
    from .families import ResolvedFamily

__all__ = ["SupportError", "VariationalPosterior"]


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
        realized_contrast: the spread, largest less least, of
            ``sum_l log det(I + A_l)`` over the fit's sample, if known.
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
        realized_contrast: float | None = None,
    ) -> None:
        super().__init__(target.prior, target.log_density_against_prior())
        self._target = target
        self._family = family
        self._parameters = parameters
        self._fit = fit
        self._free_energy = free_energy
        self._relative_entropy = relative_entropy
        self._realized_contrast = (
            None if realized_contrast is None else float(realized_contrast)
        )
        self._transport: Operator | None = None
        self._measure_family: "ResolvedFamily | None" = None
        self._support_error: "SupportError | None" = None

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
    def realized_contrast(self) -> float | None:
        """The spread of ``sum_l log det(I + A_l)`` over the fit's sample, in
        nats, or ``None``.

        Linear stages add a constant to it, so it measures how far the
        member departs from Gaussian at the draws, to set beside the
        family's bound on its contrast.
        """
        return self._realized_contrast

    @property
    def measure_family(self) -> "ResolvedFamily | None":
        """The family of measures the fit searched, when it was described by
        a :class:`~pygeoinf.variational.families.MeasureFamily`; ``None``
        for a transport map given directly."""
        return self._measure_family

    @property
    def support_error(self) -> "SupportError | None":
        """The support's diagnostic at the fitted member, when the fit
        computed one: for a likelihood-informed support, whose enlargement
        it decides."""
        return self._support_error

    def _describe(
        self, family: "ResolvedFamily", support_error: "SupportError | None", /
    ) -> None:
        """Record the family the fit searched and its diagnostic."""
        self._measure_family = family
        self._support_error = support_error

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

    def pullback(self, /, *, log_determinant: LogDeterminant | None = None) -> Target:
        """The posterior pulled back through the map: a target on the
        reference whose posterior is ``T^-1 # mu``.

        Under ``T^-1`` the approximation ``q`` becomes the reference, and
        the posterior becomes a measure whose residual potential against the
        reference is

        .. code-block:: text

            Psi(u) == Phi_ref(T u) + log dq/dnu (T u)

        the free energy's integrand, whose mean over the reference is ``F``.
        It is constant where ``q`` is the posterior, so a sampler run on this
        target moves as it would on the reference alone, and its departures
        from that measure how far ``q`` is from the posterior. A chain's
        states are reference points: :attr:`transport` sends them to the
        posterior, and a chain can record ``T`` itself, or a property of it,
        as its recording map. The target has no gradient, so it serves the
        samplers that need none, pCN among them.

        Args:
            log_determinant: how the full-rank stages' determinants are
                computed; exactly, from the dense factor of the covariance,
                if omitted. Stages of finite rank are always exact. A
                :class:`~pygeoinf.variational.determinants.ProjectedDeterminant`
                makes the target exact to within its bound only.

        Returns:
            The target, on the approximation's own reference.
        """
        family = self._family
        target = self._target
        parameters = self._parameters
        route = ExactDeterminant() if log_determinant is None else log_determinant
        probes = [
            [] if stage.determinant_columns is not None else route.probes(family)
            for stage in family._stages
        ]
        reference = family.reference
        space = family.model_space
        mean = reference.expectation
        density = reference.relative_log_density

        def value(u: Any) -> float:
            terms = family.evaluate_draw(
                target,
                parameters,
                space.subtract(u, mean),
                probes,
                route,
                gradient=False,
            )
            # The target adds log d nu / d mu_0 to its potential; the potential
            # is taken against the prior, so that the residual is Psi.
            return terms.value - float(density(u))

        return Target(Functional.from_callables(space, value), reference)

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

    def estimate_support_error(
        self,
        /,
        *,
        functionals: LinearOperator | None = None,
        draws: int = 64,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> "SupportError":
        """How much the residual potential is sensitive to the directions a
        family cannot change, at draws of the fitted ``q``.

        A family that keeps the reference's conditional law given the
        functionals ``R`` changes the model only along ``V == K R*``, ``K``
        the reference's covariance. Its least error over all such families is
        at most half the supremum of ``||(I - Pi) grad_E Phi_ref||_E^2``, the
        Cameron-Martin norm of the potential's gradient off ``V``
        (``docs/variational.tex``, the bound on the subset error). This is the
        mean of that quantity over draws of ``q``: an estimate, not the bound.
        The draws' projected gradients also give the directions that would
        lower it most (:meth:`SupportError.directions`).

        Args:
            functionals: ``R``, an operator from the model space or the
                pairing space; none, for a family whose support is the whole
                space, which reads the potential's whole gradient.
            draws: the number of draws of ``q``.
            rng: the generator.
            n_jobs: workers over the draws.

        Returns:
            The diagnostic.

        Raises:
            ValueError: for fewer than two draws.
        """
        if draws < 2:
            raise ValueError(
                f"A support's error is estimated from two draws at least, got {draws}."
            )
        family = self._family
        space = family.model_space
        covariance = family._covariance
        generator = resolve_rng(rng)
        sources = [self.source.sample(rng=stream) for stream in generator.spawn(int(draws))]
        gradients = parallel_map(
            _GradientAt(self._target, family, self._parameters), sources, n_jobs=n_jobs
        )
        representers: list[Any] = []
        if functionals is not None:
            reading = functionals
            if reading.domain != space:
                reading = reading @ _inclusion(space, reading.domain)
            codomain = reading.codomain
            representers = [
                reading.adjoint(codomain.from_components(e))
                for e in np.eye(codomain.dim)
            ]
        projected = _off_support(space, covariance, representers, gradients)
        images = [covariance(h) for h in projected]
        gram = np.array([[space.inner_product(h, k) for k in images] for h in projected])
        gram = 0.5 * (gram + gram.T)
        return SupportError(space, projected, gram, len(representers))

    def __repr__(self) -> str:
        return (
            f"VariationalPosterior(stages={self._family.stage_count}, "
            f"free_energy={self._free_energy!r})"
        )


class SupportError:
    """The support's diagnostic at a fitted member: the Cameron-Martin norm of
    the residual potential's gradient off the directions the family can
    change, at draws of ``q``.

    Built by :meth:`VariationalPosterior.estimate_support_error`. With
    ``h_n`` the gradients' parts off the support and ``A`` their Gram matrix
    in the reference's covariance, divided by the number of draws,
    :attr:`mean` estimates ``E_q ||(I - Pi) grad_E Phi_ref||_E^2 / 2``, which
    is ``trace A / 2``. The eigenvectors of ``A`` combine the ``h_n`` into the
    functionals that lower it most, each by half its eigenvalue
    (:meth:`directions`).

    Attributes:
        model_space: where the gradients live.
        rank: how many functionals the support had.
    """

    def __init__(
        self,
        model_space: HilbertSpace,
        projected: list[Any],
        gram: np.ndarray,
        rank: int,
        /,
    ) -> None:
        self.model_space = model_space
        self.rank = int(rank)
        self._projected = projected
        count = len(projected)
        self._values = 0.5 * np.diag(gram).copy()
        values, vectors = np.linalg.eigh(gram / count)
        order = np.argsort(-values, kind="stable")
        self._shares = np.clip(values[order], 0.0, None)
        self._vectors = vectors[:, order]

    @property
    def values(self) -> np.ndarray:
        """``||(I - Pi) grad_E Phi_ref||_E^2 / 2`` at each draw."""
        return self._values.copy()

    @property
    def mean(self) -> Estimate:
        """Its mean over the draws, with a standard error: the estimate, in
        nats."""
        count = len(self._values)
        return Estimate(
            float(self._values.mean()),
            float(self._values.std(ddof=1) / np.sqrt(count)),
            count,
        )

    @property
    def maximum(self) -> float:
        """Its largest value over the draws."""
        return float(self._values.max())

    @property
    def shares(self) -> np.ndarray:
        """The eigenvalues of ``A``, decreasing: twice what each new direction
        would remove from :attr:`mean`."""
        return self._shares.copy()

    def remaining(self, count: int, /) -> float:
        """The estimate left once the *count* leading directions are added."""
        return float(0.5 * np.sum(self._shares[count:]))

    def count_for(self, tolerance: float, /) -> int:
        """The fewest directions to add for the estimate to fall within
        *tolerance*, in nats.

        Args:
            tolerance: in nats.

        Returns:
            The count; zero if the estimate is already within it.
        """
        for count in range(len(self._shares) + 1):
            if self.remaining(count) <= tolerance:
                return count
        return len(self._shares)

    def directions(self, count: int, /) -> list[Any]:
        """The representers, in the model space, of the *count* functionals
        that would lower the estimate most, unit in the model's norm.

        Args:
            count: how many.

        Returns:
            The vectors, leading first.
        """
        space = self.model_space
        result = []
        for column in self._vectors[:, :count].T:
            vector = space.zero()
            for weight, h in zip(column, self._projected):
                vector = space.axpy(float(weight), h, vector)
            norm = space.norm(vector)
            if norm > 0.0:
                result.append(space.scale(1.0 / norm, vector))
        return result

    def __repr__(self) -> str:
        return (
            f"SupportError(mean={self.mean.value:.3g}, maximum={self.maximum:.3g}, "
            f"rank={self.rank})"
        )


class _GradientAt:
    """The residual potential's gradient at a reference draw's image, as a
    callable a worker process can be sent."""

    def __init__(
        self, target: Target, family: TransportFamily, parameters: tuple, /
    ) -> None:
        self._target = target
        self._family = family
        self._parameters = parameters

    def __call__(self, source: Any, /) -> Any:
        state = State(self._family.map(self._parameters)(source))
        self._target.value(state, gradient=True)
        return self._target.gradient(state)


def _off_support(
    space: HilbertSpace,
    covariance: LinearOperator,
    representers: list[Any],
    gradients: list[Any],
    /,
) -> list[Any]:
    """Each gradient less its part along the support, in the reference's
    geometry: ``g - R* (R K R*)^-1 R K g``, whose image under ``K`` is the
    Cameron-Martin gradient's part off ``K R*``."""
    if not representers:
        return list(gradients)
    images = [covariance(f) for f in representers]
    gram = np.array([[space.inner_product(f, k) for k in images] for f in representers])
    result = []
    for g in gradients:
        seen = np.array([space.inner_product(k, g) for k in images])
        weights = np.linalg.lstsq(gram, seen, rcond=None)[0]
        h = space.copy(g)
        for weight, f in zip(weights, representers):
            h = space.axpy(-float(weight), f, h)
        result.append(h)
    return result
