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

    transport = TransportMap(stages=4)
    fit = SampleAverage(draws=64, rng=rng)
    posterior = VariationalApproximation(problem, prior, transport=transport, fit=fit)(data)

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
            stages if omitted.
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
        TypeError: if the transport or the fit is of the wrong kind, or the
            reference is none of the kinds above.
        ValueError: if the prior is not on the model space, the forward
            operator has no derivative, or the reference is over another
            prior.
    """

    def __init__(
        self,
        problem: ForwardProblem,
        prior: GaussianMeasure,
        /,
        *,
        transport: TransportMap | None = None,
        fit: Fit | None = None,
        reference: Any = None,
    ) -> None:
        if prior.domain != problem.model_space:
            raise ValueError("The prior is not defined on the model space.")
        transport = TransportMap() if transport is None else transport
        fit = SampleAverage() if fit is None else fit
        if not isinstance(transport, TransportMap):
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
    def transport(self) -> TransportMap:
        """The family of maps."""
        return self._transport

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
        reference = self._reference
        if reference is None:
            reference = self._prior
        elif isinstance(reference, (LinearGaussianInversion, LaplaceApproximation)):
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
        return self._fit(self.target(data), self._transport, start=start)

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
        return f"VariationalApproximation(transport={self._transport!r}, fit={self._fit!r})"
