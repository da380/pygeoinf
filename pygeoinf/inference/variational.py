"""
The posterior approximated by transport: a family of maps of a Gaussian
reference, fitted to a forward problem's posterior.

:class:`VariationalApproximation` is the measure estimator of a forward
problem with a Gaussian prior, linear or not, that returns the member of a
transport family closest to the posterior in relative entropy. It sits beside
:class:`~pygeoinf.inference.laplace.LaplaceApproximation`, the Gaussian about
the mode, and :class:`~pygeoinf.inference.monte_carlo.MonteCarloEstimator`,
the posterior known through its draws. The answer draws exactly and cheaply
from the approximation and carries the exact posterior's density, so a
sampler can take it up where the approximation is not enough::

    family = MeasureFamily(LikelihoodInformed(), contrast=3.0)
    laplace = LaplaceApproximation.from_problem(problem, prior, rank=20)
    fit = SampleAverage(draws=128, rng=rng)
    estimator = VariationalApproximation(
        problem, prior, family=family, reference=laplace, fit=fit
    )
    posterior = estimator(data)

The family is a set of measures equivalent to the prior, described by what
it contains (:class:`~pygeoinf.variational.families.MeasureFamily`), or a
transport map given directly, ``transport=TransportMap(stages=4)``. A
likelihood-informed support takes its first directions from a Laplace
approximation, the reference's when the support has none of its own, and
is enlarged after the fit where the support's diagnostic finds the
potential still depends on directions outside it, and the family fitted
again.

The fit (:mod:`pygeoinf.variational`) knows nothing of the problem. The
estimator builds the target for the data, the likelihood potential against
a reference, and hands it over with the family. The reference is the
Gaussian the family transports: the prior by default, or a Gaussian fitted
to the posterior, given as an estimator fitted to the data at each call::

    laplace = LaplaceApproximation.from_problem(problem, prior, rank=50)
    VariationalApproximation(problem, prior, transport=transport, reference=laplace)
"""

from __future__ import annotations

from typing import Any

from ..algebra.operators import LinearOperator
from ..algebra.spaces import HilbertSpace
from ..probability.gaussian import GaussianMeasure
from ..probability.reference import MixtureReference
from ..sampling.target import Target
from ..variational.families import LikelihoodInformed, MeasureFamily
from ..variational.fitting import Fit, SampleAverage
from ..variational.results import VariationalPosterior
from ..variational.transport import TransportMap
from .estimators import MeasureEstimator, _PushedMeasureEstimator
from .gaussian import LinearGaussianInversion
from .laplace import LaplaceApproximation
from .monte_carlo import _check_reference
from .problem import ForwardProblem

__all__ = ["VariationalApproximation"]


class VariationalApproximation(MeasureEstimator):
    """The posterior of a forward problem, approximated by a transported
    reference: data to a measure that draws exactly and carries the exact
    density.

    Called on data, it builds the target, the likelihood potential
    ``Phi == chi^2 / 2`` against the reference. It fits the transport family
    to it and returns a
    :class:`~pygeoinf.variational.results.VariationalPosterior`. That
    result is absolutely continuous with respect to the prior, with the
    density ``-Phi`` against it, and its draws are the approximation's.

    Args:
        problem: the forward problem, with a Gaussian error measure and a
            differentiable forward operator.
        prior: the Gaussian prior on the model space.
        transport: the family of maps, a
            :class:`~pygeoinf.variational.transport.TransportMap`; two default
            stages if neither it nor *family* is given.
        family: the family, described by what it contains, a
            :class:`~pygeoinf.variational.families.MeasureFamily`, in place
            of *transport*. The fitted result records it, resolved, as its
            ``measure_family``, and for a likelihood-informed support the
            support's last diagnostic as its ``support_error``.
        fit: how the family is fitted, a
            :class:`~pygeoinf.variational.fitting.Fit`; a
            :class:`~pygeoinf.variational.fitting.SampleAverage` of default
            size if omitted.
        reference: the Gaussian the family transports. The prior if omitted;
            a :class:`~pygeoinf.probability.reference.GaussianReference` over
            the prior, used as it is; or a
            :class:`~pygeoinf.inference.gaussian.LinearGaussianInversion` or
            :class:`~pygeoinf.inference.laplace.LaplaceApproximation` on the
            prior, whose ``reference`` is built for the data at each call.

    Raises:
        TypeError: if the transport, the family or the fit is of the wrong
            kind, or the reference is none of the kinds above.
        ValueError: if the prior is not on the model space, the forward
            operator has no derivative, the reference is over another prior,
            both a transport and a family are given, or a likelihood-informed
            support has no Laplace approximation to start from.
    """

    def __init__(
        self,
        problem: ForwardProblem,
        prior: GaussianMeasure,
        /,
        *,
        transport: TransportMap | None = None,
        family: MeasureFamily | None = None,
        fit: Fit | None = None,
        reference: Any = None,
    ) -> None:
        if prior.domain != problem.model_space:
            raise ValueError("The prior is not defined on the model space.")
        if family is not None:
            if transport is not None:
                raise ValueError("Give a transport map or a family, not both.")
            if not isinstance(family, MeasureFamily):
                raise TypeError(
                    f"A family is a MeasureFamily, not a {type(family).__name__}."
                )
            support = family.support
            if (
                isinstance(support, LikelihoodInformed)
                and support.laplace is None
                and not isinstance(reference, LaplaceApproximation)
            ):
                raise ValueError(
                    "A likelihood-informed support takes its directions from a "
                    "LaplaceApproximation with a rank: give one to the support, "
                    "or use one as the reference."
                )
        else:
            transport = TransportMap() if transport is None else transport
        fit = SampleAverage() if fit is None else fit
        if family is None and not isinstance(transport, TransportMap):
            raise TypeError(
                "The family is a TransportMap, TransportMap(stages=4) say; got "
                f"{type(transport).__name__}."
            )
        if not isinstance(fit, Fit):
            raise TypeError(
                "The fit is a Fit, SampleAverage(draws=64) say; got "
                f"{type(fit).__name__}."
            )
        if not problem.forward_operator.has_derivative:
            raise ValueError(
                "The free energy's gradient needs the forward operator's "
                "derivative, and it has none."
            )
        if isinstance(reference, MixtureReference):
            raise TypeError(
                "A transport family moves within one Gaussian's Cameron-Martin "
                "space; a mixture reference has none."
            )
        _check_reference(reference, prior)
        self._problem = problem
        self._prior = prior
        self._transport = transport
        self._family = family
        self._fit = fit
        self._reference = reference

    @property
    def forward_problem(self) -> ForwardProblem:
        """The forward problem."""
        return self._problem

    @property
    def prior(self) -> GaussianMeasure:
        """The prior."""
        return self._prior

    @property
    def transport(self) -> TransportMap | None:
        """The family of maps, or ``None`` when a family describes it."""
        return self._transport

    @property
    def family(self) -> MeasureFamily | None:
        """The family as described, or ``None`` when a transport map was
        given."""
        return self._family

    @property
    def fit(self) -> Fit:
        """How the family is fitted."""
        return self._fit

    @property
    def reference(self) -> Any:
        """The reference as given: ``None`` for the prior, a measure, or an
        estimator whose reference is built for the data."""
        return self._reference

    @property
    def data_space(self) -> HilbertSpace:
        """Where the data live."""
        return self._problem.data_space

    @property
    def property_space(self) -> HilbertSpace:
        """The model space: the approximation is of the model itself."""
        return self._problem.model_space

    def target(self, data: Any, /) -> Target:
        """The residual potential for the data, against the reference.

        What a call hands the fit; built here for a fit made by hand.

        Args:
            data: the observations.

        Returns:
            The target.
        """
        return self._target(data)

    def _target(self, data: Any, /, *, at: Any = None) -> Target:
        """The target, with a Laplace reference placed at *at* when given."""
        reference = self._reference
        if reference is None:
            reference = self._prior
        elif isinstance(reference, LaplaceApproximation):
            reference = reference.reference(data, at=at)
        elif isinstance(reference, LinearGaussianInversion):
            reference = reference.reference(data)
        return Target(self._problem.potential(data), reference)

    def __call__(self, data: Any, /, *, start: Any = None) -> VariationalPosterior:
        """Fit the family to the posterior for the data.

        Args:
            data: the observations.
            start: the parameters to start from, from an earlier fit of the
                same family on the same reference, say; the reference's
                identity if omitted.

        Returns:
            The fitted approximation.

        Raises:
            ValueError: as for the fit.
        """
        if self._family is None:
            return self._fit(self.target(data), self._transport, start=start)
        return self._fit_family(data, start)

    def _fit_family(self, data: Any, start: Any, /) -> VariationalPosterior:
        """Resolve the family for the data and fit it, enlarging a
        likelihood-informed support while its diagnostic exceeds the
        tolerance."""
        family = self._family
        support = family.support
        reference = self._reference
        laplace = reference if isinstance(reference, LaplaceApproximation) else None
        at = None
        if isinstance(support, LikelihoodInformed) and laplace is not None and (
            support.laplace is None or support.laplace is laplace
        ):
            # One search for the mode serves the reference and the support.
            at = laplace.estimator.solve(data).minimizer
        target = self._target(data, at=at)
        resolved = family.resolve(target.reference, data=data, laplace=laplace, at=at)
        posterior = self._fit(target, resolved.transport, start=start)
        check = None
        if isinstance(support, LikelihoodInformed):
            for round_ in range(support.rounds + 1):
                check = posterior.estimate_support_error(
                    functionals=resolved.functionals,
                    draws=support.draws,
                    rng=support.rng,
                    n_jobs=support.n_jobs,
                )
                if round_ == support.rounds or check.mean.value <= support.tolerance:
                    break
                count = min(max(check.count_for(support.tolerance), 1), support.added)
                directions = check.directions(count)
                if not directions:
                    break
                resolved = family.enlarged(resolved, directions)
                posterior = self._fit(target, resolved.transport)
        posterior._describe(resolved, check)
        return posterior

    def push_forward(self, operator: LinearOperator, /) -> MeasureEstimator:
        """The estimator of the law of ``T m`` rather than of ``m``.

        Each fitted approximation is pushed through ``T``, so the property's
        law is known through the approximation's draws.

        Args:
            operator: the property map ``T``, from the model space.

        Returns:
            The measure estimator of the property.

        Raises:
            ValueError: if ``T`` does not act on the model space.
        """
        return _PushedMeasureEstimator(self, operator)

    def __repr__(self) -> str:
        if self._family is not None:
            return f"VariationalApproximation(family={self._family!r}, fit={self._fit!r})"
        return f"VariationalApproximation(transport={self._transport!r}, fit={self._fit!r})"
