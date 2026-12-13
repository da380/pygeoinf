r"""
The particle filter: the law of the state held as weighted states, with
nothing assumed Gaussian.

A particle filter carries ``N`` states, the **members**, each with a
**weight**. A forecast evolves each member on its own, with a draw of
whatever is random in the evolution, exactly as an ensemble Kalman filter's
does, so the system may be anything that, given a state, gives the next: a
propagator, a driven system with a measure on its input, or a stochastic
simulator (:class:`~pygeoinf.assimilation.kernels.StochasticSystem`). An
analysis does not move the members. It multiplies each weight by the
likelihood of the data given that member, and the weighted members then
stand for the law of the state given the data: any law, with as many modes
as the problem has, where an ensemble Kalman filter's analysis is right only
as far as the forecast is Gaussian and the observation linear. The laws a
:class:`ParticleFilter` returns are
:class:`~pygeoinf.assimilation.ensemble.EnsembleMeasure` objects, which
carry weights where the members have them: an analysis does, and a forecast
from an analysis that was not resampled; the ensemble at the start, a
forecast from resampled members and the analysis of a ladder are equally
weighted and carry none.

**The likelihood is the density of the observation's error, on the data
space.** With ``H`` an observation, linear or not and used through its
values alone, ``e`` its error and ``d`` its data,

.. code-block:: text

    l_i = p_e(d - H(x_i)),          w_i  <-  w_i l_i / sum_j w_j l_j

and ``p_e`` is the density of the error with respect to the volume of the
data space's own inner product: for a Gaussian error of expectation ``m``
and covariance operator ``R`` on a data space of dimension ``n``,

.. code-block:: text

    log p_e(r) = -1/2 (r - m, R^-1 (r - m))_D - 1/2 log det R - n/2 log(2 pi)

with the inner product that of the data space and the determinant that of
the operator. The first term is the misfit of the member, the
:meth:`~pygeoinf.inference.problem.ForwardProblem.chi_squared_from_residual`
of the observation's forward problem, taken through the precision of its
error, and it is all the weights need: the other two are the same for every
member and leave the normalized weights as they are. Nothing of the error's
covariance is assembled or factorized for them. An error that carries its
covariance and no precision is weighed by a solve with that covariance for
each member, made by the solver the observation carries in the problem, or
the filter's ``solver=``, or conjugate gradients. The data are finite in
number, so this density exists; nothing here is a density on the state
space, and none is asked of the system. An error that is not Gaussian is
used through its own log density, a mixture's for one. The weights are
carried as logarithms and normalized in them, so likelihoods that differ by
hundreds of orders of magnitude are weighed without underflow.

A member whose weight has fallen to zero, to the last digit of a
floating-point number, is out of the run until a resampling drops it: it is
carried as it stands and is not evolved, observed or weighed again, so a
state of no weight that has left where the system or the observation can be
evaluated stops nothing and enters no moment. A member that has weight and
cannot be weighed is refused.

**Resampling.** Over a record the weights concentrate on fewer and fewer
members. The **effective sample size** ``1 / sum_i w_i^2`` measures it: ``N``
for equal weights, one when a single member holds all of the weight. When it
falls below a fraction of ``N`` after an analysis, the members carried on to
the next forecast are resampled: ``N`` equally weighted members are drawn
from the weighted ones by systematic resampling, in which a member of weight
``w`` is taken ``floor(N w)`` or ``ceil(N w)`` times and ``N w`` times in
expectation (:meth:`~pygeoinf.assimilation.ensemble.EnsembleMeasure.resample`).
The fraction is a knob: zero never resamples, and one resamples after every
analysis. The analysis a filter reports is the weighted one, before any
resampling, which adds sampling error and removes none.

**The evidence is an estimate, computed when it is asked for.** Each
increment is the logarithm of the weighted mean likelihood of an
observation's data over the forecast members,

.. code-block:: text

    log p(d_k | d_1, ..., d_{k-1})  ~  log sum_i w_i l_i,

with the weights those the members carried into the analysis, and the log
evidence is their sum. It needs what the weights do not, the constant of the
error's density, and with it a log-determinant: of ``R`` for the bootstrap
proposal and of ``S`` for the optimal one. So a filter computes no evidence
unless it is given ``evidence=``, and then takes the log-determinant from
:func:`~pygeoinf.numerics.functional_calculus.log_determinant` with the
options given, the routine and the options of a linear Gaussian inversion's
evidence. An increment is an
:class:`~pygeoinf.numerics.randomized.Estimate` whose standard error is
that of the log-determinant alone, zero where it was exact: **the Monte
Carlo error of the particle estimate itself is not in it.** Several filters
built from different seeds give that.

With the bootstrap or the optimal proposal, the product of the weighted
mean likelihoods is an unbiased estimate of the evidence of the record, at
any size and whatever the resampling: of the evidence, and not of its
logarithm, which is what is reported and which is therefore low on average.
While the variance of the logarithm is well below one it is low by about
half that variance; where the variance is larger the logarithm has a long
lower tail, and it is low by less than half of the variance. Through a
tempered analysis the estimate is not unbiased, and is an estimate of the
evidence at all only for a Gaussian forecast; see below.

**The optimal proposal**, ``proposal="optimal"``, is for a system whose
noise is Gaussian and added to the state, observed linearly with a Gaussian
error. Given a member at the earlier time, the state at the later time and
the data are then jointly Gaussian, with the covariance ``Q`` of the noise
in place of a forecast covariance, and the member can be moved to a draw of
its own next state *given the data*, by conditioning:

.. code-block:: text

    S = H Q H* + R,        K = Q H* S^-1,
    x_i  <-  f_i + K (d - H f_i - e_i),          f_i = Phi(x_i) + q_i,
    w_i  <-  w_i N(d; H (Phi(x_i) + m_q) + m_e, S) / (the same summed)

with ``q_i`` a draw of the noise and ``e_i`` one of the error, ``m_q`` and
``m_e`` their expectations, and ``Phi`` the propagator, which need not be
linear. This is the library's linear Gaussian inversion of the observation
with the law of the noise as its prior: ``S`` is its normal operator and
``K`` its Kalman operator, the same for every member, applied and never
assembled, and inverted by the solver the observation carries in the
problem, or the filter's ``solver=``, or conjugate gradients. An analysis
costs two solves with ``S`` for each member, one for where it is moved to
and one for its weight, whatever the number of data. The weight is the
density of the data given the member at the earlier time, which does not
depend on where the member was moved to, so the weights are as even as a
proposal can make them. This is conditioning of a Gaussian on finite data
and uses no density of the transition. The filter targets the same laws as
the bootstrap one, and the evidence estimate is unbiased in the same sense.
It is built where it is exact and refused by name elsewhere: for a
stochastic system, a system with no noise, noise that is not added or not
Gaussian, an observation that is not linear, or an error that is not
Gaussian.

**A tempered analysis** (:class:`TemperedAnalysis`) takes the step from the
forecast members to the analysis through a ladder of powers of the
likelihood, ``l^b`` for ``b`` rising from zero to one, in place of one
multiplication by ``l``. It is the sampling package's
:class:`~pygeoinf.sampling.population.SMC` run from the forecast members:
each rung is chosen so that reweighting by the next power of the likelihood
leaves a set fraction of the effective sample size, the members are
reweighted and resampled, and each is then moved by a few steps of a Markov
kernel, which is what separates the copies that resampling makes. What the
moves leave invariant is stated on the class: it is exact where the forecast
law is Gaussian, and an approximation otherwise. The same holds of its
evidence increment, the product of the rungs' mean weights. For a Gaussian
forecast it converges to the density of the data as the size grows; the
rungs are chosen from the particles themselves, so at a given size it is
not unbiased, with a bias of either sign that has been seen to fall about
as one over the size. For a forecast that is not Gaussian it does not
converge to the density of the data, however many members there are.

**What a particle filter cannot do.** The weights of one analysis collapse
onto a single member unless the number of members grows exponentially with
the effective dimension of the data: roughly, with the variance of the log
likelihood over the forecast members (Snyder, Bengtsson, Bickel and
Anderson, 2008). For one datum with a Gaussian error, seen through a
Gaussian forecast whose spread of what the datum measures is ``lam`` times
the deviation of its error, that variance is, on average over the data,

.. code-block:: text

    lam^2 (1 + 3/2 lam^2),

and independent data add theirs. A datum with a large error beside the
forecast's spread adds little, one with an error equal to it adds two and a
half, and an accurate datum adds as the fourth power of the ratio: it is
the accurate data that count, and each counts for many. Example 47
measures it on the Lorenz-96 system: the effective sample size against the
number of variables observed, at a fixed number of members. Resampling does
not cure this. It stops the weights degenerating *over a record*, by
dropping the members the data have ruled out and repeating the ones they
favor, and the copies part again only through the noise of the next
forecast: with a system that has no noise they never part, and the ensemble
loses members for good. It does nothing for the collapse *within one
analysis*: resampling an ensemble whose weight is on one member gives ``N``
copies of it. The optimal proposal lowers the exponent and does not remove
it. A tempered analysis trades the collapse for a number of rungs that grows
with what the data say, and is then as good as its moves, which here are
exact only for a Gaussian forecast and have to be short where the data are
accurate. On a state of many dimensions observed by many data the tool is
the :class:`~pygeoinf.assimilation.ensemble.EnsembleKalmanFilter`, which
gives up exactness for an analysis that does not rest on weights.

**Draws are reproducible and independent of the workers.** A filter takes a
generator when it is built, spawns one seed from it, and keeps no generator:
every draw of a run comes from a stream fixed by that seed and by what the
draw is for, a member's start, its noise over an interval, a resampling, the
draws of an analysis. A filter called twice on a record gives one answer,
and the answer does not depend on ``n_jobs``. The forecast a cycle
assimilates is made from a stream fixed by how many observations lie behind
it, so a run is the same run whatever further times are asked for; a
forecast to any other time has a stream of that time's own, and the
ensembles at two output times are each the law of the state at its time and
not two states of the same trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from ..algebra.operators import EvaluationError, Functional, LinearOperator
from ..algebra.spaces import CoordinateSpace, HilbertSpace, resolve_rng
from ..inference.gaussian import LinearGaussianInversion
from ..inference.problem import ForwardProblem, LinearForwardProblem
from ..numerics.randomized import Estimate
from ..numerics.solvers import ModelSpace, resolve_solver
from ..parallel import parallel_map
from ..probability.absolutely_continuous import combine_log_normalizer
from ..probability.base import ProbabilityMeasure
from ..probability.gaussian import GaussianMeasure
from ..sampling.population import SMC
from ..sampling.results import WeightedEnsemble
from ..sampling.target import Target
from ..traits import Traits
from .covariance import (
    _evidence_at,
    _evidence_options,
    _evidence_seed,
    _is_finite,
    _total,
)
from .ensemble import (
    _ANALYSIS,
    _FORECAST,
    _OUTPUT,
    _START,
    EnsembleMeasure,
    _log_sum,
    _time_key,
)
from .kalman import (
    Filter,
    FilterResult,
    FilterState,
    _evidence_text,
    _observation_solver,
)
from .problem import AssimilationProblem, _require_solver
from .systems import AdditiveDrivenSystem, DynamicalSystem, _forward_interval

__all__ = ["ParticleFilter", "ParticleFilterResult", "TemperedAnalysis"]

Proposal = Literal["bootstrap", "optimal"]

_PROPOSALS = (
    "'bootstrap', in which each member is evolved with a draw of the "
    "system's own noise and weighed by the likelihood of the data; or "
    "'optimal', for Gaussian noise added to the state and a linear "
    "observation with a Gaussian error, in which each member is moved to a "
    "draw of its next state given the data and weighed by the density of "
    "the data given where it was"
)

#: The stream of a resampling, beside those an ensemble filter has.
_RESAMPLE = 4


def _density_constant(
    covariance: LinearOperator, options: dict[str, Any], /
) -> Estimate:
    """``-1/2 log det C - n/2 log(2 pi)``: what the density of a Gaussian
    with covariance operator ``C``, with respect to the volume of the
    space's own inner product, has beside the misfit. The log-determinant
    is the operator's, from
    :func:`~pygeoinf.numerics.functional_calculus.log_determinant` with the
    options given, and the standard error is its own."""
    from ..numerics.functional_calculus import log_determinant

    definite = covariance.with_traits(Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE)
    volume = log_determinant(definite, **options)
    constant = covariance.domain.dim * math.log(2.0 * math.pi)
    return combine_log_normalizer([(-0.5, volume), (-0.5, constant)])


def _log_values(misfits: Sequence[float], finite: Sequence[bool], /) -> np.ndarray:
    """Minus half of each misfit: minus infinity where the misfit has
    overflowed, and a NaN where the vector it is of was not finite."""
    values = np.array([-0.5 * float(misfit) for misfit in misfits], dtype=float)
    values[~np.asarray(finite, dtype=bool)] = np.nan
    return values


def _unit(space: HilbertSpace, vector: Any, /) -> tuple[float, Any]:
    """A finite vector as a size and the vector over it, so that what is
    solved with is of order one and a size whose square overflows does so
    in one multiplication, to an infinity: the largest component where the
    space has components, and the norm otherwise."""
    if isinstance(space, CoordinateSpace):
        size = float(np.max(np.abs(space.to_components(vector)), initial=0.0))
    else:
        size = float(space.norm(vector))
    if size == 0.0 or not math.isfinite(size):
        return 1.0, vector
    return size, space.scale(1.0 / size, vector)


def _innovation_misfits(
    inversion: LinearGaussianInversion,
    residuals: Sequence[Any],
    /,
    *,
    n_jobs: int | None,
) -> list[float]:
    """``(v, S^-1 v)`` for each of some finite data vectors ``v`` and the
    data-space normal operator ``S`` of an inversion: one solve for each, in
    whichever space the inversion solves its normal equations, made as one
    block and with nothing kept between them. A vector so large that the
    form overflows gives plus infinity."""
    normal = inversion.normal_operator
    space = normal.data_space
    sizes, units = zip(*(_unit(space, residual) for residual in residuals))
    sides = parallel_map(normal.right_hand_side, units, n_jobs=n_jobs)
    solved = inversion.inverse_normal_operator.apply_block(sides, n_jobs=n_jobs)
    if normal.formalism == "data_space":

        def form(item: tuple[Any, Any, Any]) -> float:
            unit, _, solution = item
            return float(space.inner_product(unit, solution))

    else:
        precision, model_space = normal.error_precision, normal.model_space

        def form(item: tuple[Any, Any, Any]) -> float:
            unit, side, solution = item
            return float(
                space.inner_product(unit, precision(unit))
                - model_space.inner_product(side, solution)
            )

    forms = parallel_map(form, list(zip(units, sides, solved)), n_jobs=n_jobs)
    return [size * (size * form) for size, form in zip(sizes, forms)]


class _Likelihood:
    """The likelihood of one observation: the log density of its error at
    the data less what a state predicts, up to a constant that is the same
    for every state.

    For a Gaussian error the values are minus half the misfit, and
    :meth:`constant` is what the density has beside it. The misfit is the
    one the forward problem gives where the error carries a precision, the
    inverse of its covariance; where it carries a covariance alone it is a
    solve with that covariance, by the solver given. For any other error
    the values are its own log density, and the constant is zero.
    """

    def __init__(
        self, index: int, forward_problem: ForwardProblem, /, *, solver: Any = None
    ) -> None:
        """
        Args:
            index: which observation, for the messages.
            forward_problem: the observation, with the error of its data.
            solver: how the covariance of a Gaussian error that carries no
                precision is solved with: a solver, a callable that is
                handed that covariance and returns one, or ``ModelSpace``
                around either, which is read for what it wraps. None for
                conjugate gradients. Not read for an error with a
                precision.

        Raises:
            ValueError: if the observation has no error; or its error is a
                Gaussian with neither a precision nor a covariance.
            TypeError: if the error is a set; or if it is a measure that is
                not Gaussian and has no log density.
        """
        if not forward_problem.has_error:
            raise ValueError(
                f"Observation {index} has no error, so its data have no "
                "likelihood: a state either predicts them exactly or has "
                "none, and no member of an ensemble predicts them exactly. "
                "A particle filter weighs its members by the density of the "
                "observation's error. Give the observation an error measure."
            )
        error = forward_problem.error
        if not isinstance(error, ProbabilityMeasure):
            raise TypeError(
                f"Observation {index} carries a {type(error).__name__} as "
                "its error; a particle filter needs a measure, with a "
                "density. A set-valued error calls for a set-valued answer."
            )
        self._observe = forward_problem.forward_operator
        self._space = forward_problem.data_space
        self._error = error
        self._gaussian = isinstance(error, GaussianMeasure)
        # The inverse of the covariance of a Gaussian error that carries no
        # precision: a solve, by the observation's solver.
        self._solved: LinearOperator | None = None
        if self._gaussian:
            if error.precision is None and error.covariance is None:
                raise ValueError(
                    f"The error of observation {index} has neither a "
                    "precision nor a covariance operator, and a particle "
                    "filter weighs its members by the misfit of each, which "
                    "is measured with one or the other."
                )
            if error.precision is None:
                covariance = error.covariance.with_traits(
                    Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
                )
                inner = ModelSpace.split(solver)[1]
                self._solved = resolve_solver(inner, covariance)(covariance)
        elif not error.has_log_density:
            raise TypeError(
                f"The error of observation {index} is a "
                f"{type(error).__name__}, which has no log density, and a "
                "particle filter weighs its members by the density of the "
                "error at the data less what each predicts. Give the "
                "observation an error that has one: a Gaussian measure, or "
                "a mixture of them."
            )

    @property
    def model_space(self) -> HilbertSpace:
        """The space of the states observed."""
        return self._observe.domain

    def constant(self, options: dict[str, Any], /) -> Estimate:
        """What the log density of the error has beside the values of
        :meth:`log_values`: for a Gaussian error
        ``-1/2 log det R - n/2 log(2 pi)``, with the log-determinant taken
        as the options say; zero for another error, whose log density is
        taken whole.

        Raises:
            ValueError: if a Gaussian error has no covariance operator to
                take the determinant of.
        """
        if not self._gaussian:
            return Estimate(0.0, 0.0, 0)
        covariance = self._error.covariance
        if covariance is None:
            raise ValueError(
                "The error of the observation has no covariance operator, "
                "and the evidence needs its log-determinant. Give the error "
                "measure its covariance as well as its precision, or leave "
                "the evidence out."
            )
        return _density_constant(covariance, options)

    def _misfit(self, residual: Any, /) -> float:
        """The misfit of the data less a prediction of them: through the
        error's precision, or a solve with the error's covariance where it
        carries no precision. Either is made on the residual less the
        error's expectation, scaled to order one, so that a member far from
        the data overflows to an infinity in one multiplication and not
        inside the operator, where infinities of both signs would meet as a
        NaN."""
        space = self._space
        size, unit = _unit(space, space.subtract(residual, self._error.expectation))
        if self._solved is None:
            weighted = self._error.precision(unit)
        else:
            weighted = self._solved(unit)
        return size * (size * float(space.inner_product(unit, weighted)))

    def log_values(
        self, data: Any, predicted: Sequence[Any], /, *, n_jobs: int | None = None
    ) -> np.ndarray:
        """The log likelihood of the data given each of some predictions of
        them, up to :meth:`constant`.

        Args:
            data: the data of the observation.
            predicted: what each of some states predicts of them.
            n_jobs: workers for the misfits, one for each prediction, each
                an application of the error's precision or a solve with its
                covariance.

        Raises:
            ValueError: if a value is a NaN or plus infinity.
        """
        space, error = self._space, self._error
        residuals = [space.subtract(data, value) for value in predicted]
        if self._gaussian:
            finite = [_is_finite(space, residual) for residual in residuals]

            def misfit(item: tuple[Any, bool]) -> float:
                residual, good = item
                with np.errstate(over="ignore", invalid="ignore"):
                    return self._misfit(residual) if good else 0.0

            values = _log_values(
                parallel_map(misfit, list(zip(residuals, finite)), n_jobs=n_jobs),
                finite,
            )
        else:
            values = np.array(
                parallel_map(
                    lambda residual: float(error.log_density(residual, unsafe=True)),
                    residuals,
                    n_jobs=n_jobs,
                )
            )
        bad = int(np.sum(np.isnan(values) | (values == np.inf)))
        if bad:
            raise ValueError(
                f"The likelihood of {bad} of {len(values)} members is not a "
                "number: what the observation predicts from them, or the "
                "density of the error there, has overflowed or is not "
                "defined. A member whose state has left where the system or "
                "the observation can be evaluated cannot be weighed."
            )
        return values

    def of_members(
        self,
        data: Any,
        members: Sequence[Any],
        /,
        *,
        held: np.ndarray | None = None,
        n_jobs: int | None,
    ) -> np.ndarray:
        """The log likelihood of the data given each member, up to
        :meth:`constant`.

        Args:
            data: the data of the observation.
            members: the states.
            held: which members have a weight, when some have none. Those
                are left unobserved, with a zero in their place.
            n_jobs: workers for the observation of the members.

        Returns:
            One log likelihood for each member.

        Raises:
            ValueError: if a value is a NaN or plus infinity.
        """
        if held is None or bool(np.all(held)):
            predicted = parallel_map(self._observe, members, n_jobs=n_jobs)
            return self.log_values(data, predicted, n_jobs=n_jobs)
        kept = np.flatnonzero(held)
        predicted = parallel_map(
            self._observe, [members[i] for i in kept], n_jobs=n_jobs
        )
        values = np.zeros(len(members))
        values[kept] = self.log_values(data, predicted, n_jobs=n_jobs)
        return values

    def potential(self, data: Any, /) -> Functional:
        """Minus the log likelihood of the data, up to :meth:`constant`, as
        a functional of the state: what a sampler's target is built on. For
        a Gaussian error it is half the misfit, the potential of the forward
        problem.

        Raises:
            EvaluationError: from the functional, at a state where the
                likelihood is not a number: a state it cannot be evaluated
                at, which a sampler takes as one of no likelihood.
        """

        def value(state: Any) -> float:
            try:
                return -float(self.log_values(data, [self._observe(state)])[0])
            except ValueError as error:
                raise EvaluationError(str(error)) from error

        return Functional.from_callables(self.model_space, value)


def _over(
    function: Any,
    items: Sequence[Any],
    held: np.ndarray,
    /,
    *,
    n_jobs: int | None,
) -> list[Any]:
    """A function of each item that is held, in order, with None in the
    place of each that is not."""
    kept = np.flatnonzero(held)
    values = parallel_map(function, [items[i] for i in kept], n_jobs=n_jobs)
    result: list[Any] = [None] * len(items)
    for index, value in zip(kept, values):
        result[index] = value
    return result


def _weigh(
    log_weights: np.ndarray,
    log_likelihoods: np.ndarray,
    /,
    *,
    held: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """The weights after an analysis, as logarithms, and the logarithm of
    the weighted mean likelihood. A member that is not held, one whose
    weight had fallen to zero, is given no weight.

    Raises:
        ValueError: if every member has a likelihood of zero.
    """
    updated = log_weights + log_likelihoods
    if held is not None:
        updated[~held] = -np.inf
    increment = _log_sum(updated)
    if increment == -np.inf:
        raise ValueError(
            "Every member has a likelihood of zero, to rounding in its "
            "logarithm: the data are impossible under each of them, and "
            "the weights cannot be normalized. The forecast members are "
            "all too far from the data for the size of the observation's "
            "error; more members, the optimal proposal where it applies, "
            "or a tempered analysis reach further."
        )
    return updated - increment, increment


class TemperedAnalysis:
    r"""An analysis taken through a ladder of tempered likelihoods, with
    moves between the rungs.

    One multiplication of the weights by a sharp likelihood leaves most of
    the weight on a few members. The ladder reaches the same analysis in
    steps: with ``l`` the likelihood and ``0 = b_0 < b_1 < ... < b_n = 1``,
    rung ``j`` multiplies the weights by ``l^(b_j - b_{j-1})``, resamples,
    and moves every member by a few steps of a Markov kernel. It is
    :class:`~pygeoinf.sampling.population.SMC`, the sampling package's
    tempering sampler, run on the forecast: the rungs are chosen as it
    chooses them, so that each reweighting leaves the fraction
    *ess_fraction* of the effective sample size; it resamples
    systematically; and the product of the rungs' mean weights estimates the
    mean under the forecast of the likelihood it was given, which for a
    Gaussian error is the likelihood without the constant of the error's
    density: the evidence increment of the analysis, less that constant.

    **What is exact, and what the moves are invariant for.** Reweighting and
    resampling use the likelihood alone, the density of the observation's
    error on the data space, and are right for any forecast law: with no
    moves the ladder would be the plain analysis with more resampling. The
    moves are what a ladder is for, and a move has to leave invariant the
    law the rung has reached, the forecast law weighted by ``l^b``. Of the
    forecast law a filter has only the members: no density, on a function
    space or off one. So the moves here are built on a Gaussian, ``G``:

    * given an :class:`~pygeoinf.assimilation.ensemble.EnsembleMeasure` as
      the forecast, ``G`` has the ensemble's expectation and covariance, and
      the ladder starts from the members themselves;
    * given a :class:`~pygeoinf.probability.gaussian.GaussianMeasure`, a
      forecast law that is known, ``G`` is that measure and the ladder
      starts from draws of it.

    A move of the sampling package built on ``G`` and on the likelihood is
    reversible with respect to the measure with density ``l^b`` against
    ``G``, up to its constant: for :class:`~pygeoinf.sampling.moves.PCN`,
    a step ``m + cos(a) (x - m) + sin(a) xi`` with ``xi`` a centered draw
    of ``G``, which ``G`` is reversible under, accepted or rejected on the
    ratio of ``l^b`` at the two states. The ratio is of likelihoods of the
    data; no density of the state enters.

    With a Gaussian forecast given as a measure the analysis is therefore
    exact sequential Monte Carlo, with an error that falls as the size
    grows. With an ensemble it is exact as far as the forecast law is the
    Gaussian of the ensemble's moments. Where the forecast law is not
    Gaussian, each move draws the members from the law the rung has reached
    toward the Gaussian's version of it, and the analysis is an
    approximation whose error grows with the number and the length of the
    moves and is not bounded here: a forecast with several modes is blurred
    toward one, and the plain analysis should be used for it. An ensemble's
    ``G`` has rank below the number of members, so the moved members stay
    in the affine span of the forecast members, as an ensemble Kalman
    filter's analysis does.

    **The step of a move is the caller's.** A move steps at the scale of
    ``G``, the forecast, and the last rungs' law is the analysis, which
    accurate data make far narrower: a step sized to the forecast is then
    rarely accepted, and the copies that resampling made stay copies. The
    step has to suit the analysis, as the sampler asks of any mutation, and
    it is not adapted. The measure returned carries, as its
    ``acceptance_rates``, the fraction of the moves accepted at each rung:
    that is the thing to look at when a step may be too large, and rates
    near zero on the last rungs say that it is.

    **The evidence increment** is the product of the rungs' mean weights,
    with the constant of the error's density, which a
    :class:`ParticleFilter` adds where it is asked for the evidence, and is
    exact or approximate as the analysis is. With a Gaussian forecast
    given as a measure it converges to the density of the data under the
    forecast as the size grows. It is not unbiased at a given size, as the
    plain analysis's weighted mean likelihood is: the rungs are chosen from
    the particles, which correlates each power of the likelihood with the
    weights it multiplies, and the bias, of either sign, has been seen to
    fall about as one over the size. With a fraction so small that the
    ladder always has one rung it is the plain analysis and has none. With
    an ensemble the moves are built on the Gaussian fitted to it, whose
    error is added. Where the forecast law is
    not Gaussian the increment does not converge to the density of the
    data: the moves change the law the later rungs weigh, and the product
    estimates something else, by an amount that does not fall with the
    size.

    The members are weighed once before the ladder is climbed, one
    observation of each beyond the ladder's own, so that a member that
    cannot be weighed is refused as the plain analysis refuses it, where
    the sampler would take it for a state of no likelihood and drop it;
    and so is a forecast with no likelihood left in it.

    The measure returned is the sampling package's
    :class:`~pygeoinf.sampling.results.WeightedEnsemble`: the particles,
    equally weighted after the last rung's resampling and moves; the powers
    ``b_j`` reached, with the effective sample size and the fraction of the
    moves accepted at each rung; and as its normalizer the estimate of the logarithm of the mean of its density
    under the forecast. Its reference is ``G`` and its density against it
    ``exp(-Phi)``, with ``Phi`` the potential of the observation: for a
    Gaussian error half the misfit, as everywhere in the library, so that
    the normalizer is the log density of the data under the forecast less
    the constant ``-1/2 log det R - n/2 log(2 pi)`` of the error's density;
    for another error minus its log density, with nothing left out. It is
    the law the moves are invariant for, which is the analysis only where
    the forecast is ``G``.
    """

    def __init__(
        self,
        move: Any,
        /,
        *,
        mutation_steps: int = 10,
        ess_fraction: float = 0.5,
    ) -> None:
        """
        Args:
            move: what moves each member between the rungs: a
                :class:`~pygeoinf.sampling.moves.Move` that needs no
                gradient, ``PCN(step=...)``. The likelihood is used through
                its values.
            mutation_steps: how many steps of the move each member takes at
                each rung, at least one.
            ess_fraction: the effective sample size, as a fraction of the
                number of members, that each rung's reweighting leaves; it
                sets the number of rungs. In ``(0, 1)``. Where one
                multiplication by the whole likelihood leaves that much,
                the ladder has one rung.

        Raises:
            TypeError: if the move differentiates the potential.
            ValueError: for a step count below one, or a fraction outside
                ``(0, 1)``.
        """
        if getattr(move, "uses_gradient", False):
            raise TypeError(
                f"{move!r} follows the gradient of the likelihood, and a "
                "tempered analysis uses the likelihood through its values "
                "alone: an observation need have no derivative. Use a move "
                "that needs none, PCN(step=...)."
            )
        # Asked of the sampler now, so that a knob it refuses is refused
        # here and not at the first analysis.
        SMC(move, particles=2, mutation_steps=mutation_steps, ess_fraction=ess_fraction)
        self._move = move
        self._mutation_steps = int(mutation_steps)
        self._ess_fraction = float(ess_fraction)

    @property
    def move(self) -> Any:
        """What moves each member between the rungs."""
        return self._move

    @property
    def mutation_steps(self) -> int:
        """How many steps of the move each member takes at each rung."""
        return self._mutation_steps

    @property
    def ess_fraction(self) -> float:
        """The fraction of the effective sample size each rung leaves."""
        return self._ess_fraction

    def __call__(
        self,
        forecast: EnsembleMeasure | GaussianMeasure,
        forward_problem: ForwardProblem,
        data: Any,
        /,
        *,
        size: int | None = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> WeightedEnsemble:
        """The analysis of one observation.

        Args:
            forecast: the law of the state before the data: an ensemble,
                whose members the ladder starts from, resampled first if
                they carry weights; or a Gaussian measure that can be
                sampled, when the forecast law is known to be one.
            forward_problem: the observation, with an error that has a
                density. A Gaussian error that carries its covariance and
                no precision is weighed through solves with the covariance,
                by conjugate gradients.
            data: its data, a vector of its data space.
            size: the number of members drawn of a Gaussian forecast, at
                least two. An ensemble sets its own.
            rng: the generator the run is seeded from.
            n_jobs: workers for the loop over the members at each rung.
                Serial by default; see :mod:`pygeoinf.parallel`. The answer
                does not depend on it.

        Returns:
            The analysis, as a weighted ensemble whose normalizer is the
            estimate of the log density of the data under the forecast, in
            the potential's convention: without the constant of a Gaussian
            error's density.

        Raises:
            TypeError: if the forecast is neither an ensemble nor a Gaussian
                measure; or for an error that is a set, or is not Gaussian
                and has no density.
            ValueError: if the forecast is not on the observation's model
                space; if a size is missing for a Gaussian forecast, below
                two, or not an ensemble's own; if a Gaussian forecast has no
                covariance operator or cannot be sampled; if the observation
                has no error, or a Gaussian one with neither a precision nor
                a covariance operator; if the likelihood of a member is not
                a number; or if every member has a likelihood of zero.
        """
        return self._run(
            forecast,
            _Likelihood(0, forward_problem),
            data,
            size=size,
            rng=rng,
            n_jobs=n_jobs,
        )

    def _run(
        self,
        forecast: EnsembleMeasure | GaussianMeasure,
        likelihood: _Likelihood,
        data: Any,
        /,
        *,
        size: int | None,
        rng: Generator | None,
        n_jobs: int | None,
    ) -> WeightedEnsemble:
        """The ladder, on a likelihood already built."""
        if not isinstance(forecast, (EnsembleMeasure, GaussianMeasure)):
            raise TypeError(
                "A tempered analysis starts from an EnsembleMeasure, or from "
                "a GaussianMeasure where the forecast law is known to be "
                f"one; got a {type(forecast).__name__}."
            )
        if forecast.domain != likelihood.model_space:
            raise ValueError(
                f"The forecast lives on {forecast.domain!r}, not on the "
                f"space the observation is of, {likelihood.model_space!r}."
            )
        start, run = resolve_rng(rng).spawn(2)
        if isinstance(forecast, EnsembleMeasure):
            if size is not None and int(size) != forecast.size:
                raise ValueError(
                    f"The forecast is an ensemble of {forecast.size} members, "
                    f"and size={size!r} was asked for. Leave the size out."
                )
            members = forecast.resample(rng=start).members
            gaussian = GaussianMeasure(
                forecast.domain,
                expectation=forecast.expectation,
                covariance_factor=forecast._factor(),
                unsafe=True,
            )
        else:
            if size is None or int(size) != size or size < 2:
                raise ValueError(
                    "A tempered analysis of a Gaussian forecast needs the "
                    "number of members to draw of it, a whole number that is "
                    f"at least two: pass size=; got {size!r}."
                )
            if forecast.covariance is None or not forecast.can_sample:
                raise ValueError(
                    "A tempered analysis draws its members of a Gaussian "
                    "forecast and moves them with draws of it, through its "
                    "covariance: the measure given has no covariance "
                    "operator, or cannot be sampled."
                )
            members = forecast.samples(int(size), rng=start, n_jobs=n_jobs)
            gaussian = forecast
        # The members are weighed once before the ladder is climbed: a state
        # that cannot be weighed is refused as the plain analysis refuses
        # it, where the sampler would read it as a state of no likelihood
        # and go on without it; and a forecast with no likelihood left in
        # it is refused in the plain analysis's words.
        values = likelihood.of_members(data, members, n_jobs=n_jobs)
        _weigh(np.zeros(len(members)), values)
        sampler = SMC(
            self._move,
            particles=len(members),
            mutation_steps=self._mutation_steps,
            ess_fraction=self._ess_fraction,
            rng=run,
            n_jobs=n_jobs,
        )
        # The members are the population the sampler starts from, in place
        # of draws of the Gaussian its moves are built on.
        return sampler(Target(likelihood.potential(data), gaussian), start=members)

    def __repr__(self) -> str:
        return (
            f"TemperedAnalysis({self._move!r}, mutation_steps="
            f"{self._mutation_steps}, ess_fraction={self._ess_fraction:g})"
        )


class _Conditioning:
    """The optimal proposal of one observation: each member's forecast law,
    a Gaussian about where the propagator takes it, conditioned on the data.

    It is the linear Gaussian inversion of the observation with the law of
    the noise added to the state over the interval as its prior: with ``Q``
    the covariance of the noise, ``S = H Q H* + R`` is the inversion's
    normal operator and ``K = Q H* S^-1`` its Kalman operator. Neither
    depends on the member, and neither is assembled.
    """

    def __init__(
        self,
        forward_problem: ForwardProblem,
        noise: GaussianMeasure,
        /,
        *,
        solver: Any,
    ) -> None:
        observe = forward_problem.forward_operator
        data_space = observe.codomain
        error = forward_problem.error_measure
        problem = forward_problem
        if not isinstance(problem, LinearForwardProblem):
            problem = LinearForwardProblem(observe, error=error)
        self._inversion = LinearGaussianInversion(problem, noise, solver=solver)
        self._observe = observe
        self._error = error
        # What the data are expected to exceed the observation of a member's
        # propagated state by: the noise's expectation, observed, and the
        # error's.
        self._offset = data_space.add(observe(noise.expectation), error.expectation)

    def constant(self, options: dict[str, Any], /) -> Estimate:
        """``-1/2 log det S - m/2 log(2 pi)``: what the log density of the
        data given a member has beside its misfit, with the log-determinant
        the inversion's, taken as the options say."""
        volume = self._inversion.normal_log_determinant(**options)
        constant = self._observe.codomain.dim * math.log(2.0 * math.pi)
        return combine_log_normalizer([(-0.5, volume), (-0.5, constant)])

    def propose(
        self,
        data: Any,
        forecasts: Sequence[Any],
        centers: Sequence[Any],
        held: np.ndarray,
        /,
        *,
        rng: Generator,
        n_jobs: int | None,
    ) -> tuple[list[Any], np.ndarray]:
        """The members moved to draws of their next states given the data,
        and the log density of the data given each member at the earlier
        time, up to :meth:`constant`.

        Args:
            data: the data of the observation.
            forecasts: each member evolved with its draw of the noise.
            centers: each member evolved with no noise.
            held: which members have a weight. The others are left where
                they are, with a zero in the place of their density.
            rng: the generator each member's draw of the error is spawned
                from, the same stream for a member whoever else is held.
            n_jobs: workers for the observation of the members, for their
                draws of the error, and for the two solves of each.

        Raises:
            ValueError: if a density is not a number.
        """
        observe, error, inversion = self._observe, self._error, self._inversion
        space, data_space = observe.domain, observe.codomain
        kept = np.flatnonzero(held)
        streams = rng.spawn(len(forecasts))
        expected = parallel_map(observe, [centers[i] for i in kept], n_jobs=n_jobs)
        predicted = parallel_map(observe, [forecasts[i] for i in kept], n_jobs=n_jobs)
        residuals = [
            data_space.subtract(data_space.subtract(data, value), self._offset)
            for value in expected
        ]
        finite = [_is_finite(data_space, residual) for residual in residuals]
        with np.errstate(over="ignore", invalid="ignore"):
            values = _log_values(
                _innovation_misfits(
                    inversion,
                    [
                        residual if good else data_space.zero()
                        for residual, good in zip(residuals, finite)
                    ],
                    n_jobs=n_jobs,
                ),
                finite,
            )
        bad = int(np.sum(np.isnan(values) | (values == np.inf)))
        if bad:
            raise ValueError(
                f"The density of the data given {bad} of {len(values)} "
                "members is not a number: what the observation predicts "
                "from them has overflowed or is not defined."
            )
        draws = parallel_map(
            lambda stream: error.sample(rng=stream),
            [streams[i] for i in kept],
            n_jobs=n_jobs,
        )
        # Each departure as a size and a vector of order one: a member so
        # far from the data that it is left no weight is still moved, by a
        # solve that does not overflow.
        sizes, units = zip(
            *(
                _unit(
                    data_space,
                    data_space.subtract(data_space.subtract(data, value), draw),
                )
                for value, draw in zip(predicted, draws)
            )
        )
        changes = inversion.kalman_operator.apply_block(units, n_jobs=n_jobs)
        moved = list(forecasts)
        densities = np.zeros(len(forecasts))
        densities[kept] = values
        for index, size, change in zip(kept, sizes, changes):
            moved[index] = space.axpy(size, change, space.copy(forecasts[index]))
        return moved, densities


@dataclass(frozen=True, eq=False)
class ParticleFilterResult(FilterResult):
    """What a particle filter made of a record.

    The fields are a :class:`~pygeoinf.assimilation.kalman.FilterResult`'s,
    and the laws are
    :class:`~pygeoinf.assimilation.ensemble.EnsembleMeasure` objects, with
    weights where the members have them. A forecast holds the members
    evolved to the observation's time, with the weights they carried there:
    none after a resampling. An
    analysis holds the same members with the weights the data gave them,
    before any resampling; with the optimal proposal, the members moved by
    conditioning; and after a tempered analysis, the ladder's members,
    equally weighted.

    **The outputs are laws at each time, and not trajectories**, as an
    ensemble Kalman filter's are: each is a forecast from the members
    carried on from the last analysis before its time, made with draws of
    that time's own.

    **The log evidence is an estimate, and None unless the filter was given
    ``evidence=``.** Each of *log_evidence_increments* is the logarithm of
    the weighted mean, over the forecast members, of the likelihood of an
    observation's data: with the optimal proposal, of the density of the
    data given each member at the earlier time; and for a tempered analysis,
    the ladder's estimate of the same. The product of the weighted means is
    an unbiased estimate of the evidence of the record for the bootstrap and
    the optimal proposal; the logarithm reported is low on average. A
    ladder's estimate is not unbiased, and for a forecast that is not
    Gaussian it does not converge to the evidence; see
    :class:`TemperedAnalysis`. Each increment is an
    :class:`~pygeoinf.numerics.randomized.Estimate`, and its standard error
    is that of the log-determinant in the constant of the likelihood, zero
    where that was exact: the Monte Carlo error of the particle estimate is
    not in it.

    Attributes:
        effective_sample_sizes: the effective sample size of each analysis,
            ``1 / sum_i w_i^2`` of its weights, before any resampling.
            After a tempered analysis it is the number of members, which is
            all it says: the ladder ends with a resampling, so its members
            are equally weighted, and some may be copies of one state. How
            many are different depends on the moves and is not this
            number; the effective sample size at each rung, which is what
            the ladder kept of the forecast, is in *tempered*.
        resampled: whether the members carried on from each analysis were
            resampled from it. True of every tempered analysis, whose
            ladder ends with a resampling.
        tempered: for each observation analyzed through a ladder, what the
            ladder returned, a
            :class:`~pygeoinf.sampling.results.WeightedEnsemble` with its
            powers of the likelihood and the effective sample size at each;
            None for a plain analysis.
    """

    effective_sample_sizes: tuple[float, ...] = ()
    resampled: tuple[bool, ...] = ()
    tempered: tuple[WeightedEnsemble | None, ...] = ()

    def __repr__(self) -> str:
        return (
            f"ParticleFilterResult({len(self.times)} observation times, "
            f"{_evidence_text(self.log_evidence, name='log evidence estimate')})"
        )


@dataclass(frozen=True, eq=False)
class _ParticleCycle:
    """One observation assimilated by a particle filter."""

    time: float
    forecast: EnsembleMeasure
    analysis: EnsembleMeasure
    log_evidence: Estimate | None
    effective_sample_size: float
    resampled: bool
    tempered: WeightedEnsemble | None


class _ParticleState(FilterState):
    """The particle filter after some of its observations."""

    def __init__(self, particle: "ParticleFilter", /) -> None:
        self._filter = particle
        self._measure = particle._initial()
        # The members the next forecast evolves: the analysis, or the
        # equally weighted members resampled from it.
        self._carried = self._measure
        self._time = particle.problem.start
        self._cycles: list[_ParticleCycle] = []
        self._ahead: tuple[float, EnsembleMeasure, list[Any] | None] | None = None

    @property
    def time(self) -> float:
        """The time of the last observation assimilated, or the start time."""
        return self._time

    @property
    def measure(self) -> EnsembleMeasure:
        """The weighted ensemble at :attr:`time`, given the data so far: the
        last analysis as it was weighed, before any resampling."""
        return self._measure

    @property
    def count(self) -> int:
        """How many observations have been assimilated."""
        return len(self._cycles)

    @property
    def next_time(self) -> float | None:
        """The time of the next observation, or None when there is none."""
        times = self._filter.problem.times
        return times[self.count] if self.count < len(times) else None

    def _increments(self) -> tuple[Estimate, ...] | None:
        """The estimate of the log density of each observation's data, or
        None where the filter computes no evidence."""
        if self._filter._evidence is None:
            return None
        return tuple(cycle.log_evidence for cycle in self._cycles)

    @property
    def log_evidence(self) -> Estimate | None:
        """The estimate of the log density of the data assimilated so far:
        the sum of the logarithms of the weighted mean likelihoods. None
        unless the filter was given ``evidence=``."""
        return _total(self._increments())

    def _step(self, t: float, /) -> tuple[EnsembleMeasure, list[Any] | None]:
        """The forecast ensemble at ``t`` from the members carried on, and,
        for the optimal proposal's forecast to the next observation, each
        member evolved with no noise. Kept, so that a forecast asked for and
        then assimilated is made once."""
        if t == self._time:
            return self._carried, None
        if self._ahead is None or self._ahead[0] != t:
            particle = self._filter
            problem = particle.problem
            space = problem.state_space
            carried = self._carried
            weights = carried.log_weights if carried.is_weighted else None
            held = carried._support
            centers = None
            jobs = particle.n_jobs
            # The forecast a cycle assimilates has the cycle's stream, so a
            # run is the same run whatever else is asked of it; a forecast
            # to any other time has a stream of that time's own.
            if t == self.next_time:
                stream = particle._stream(_FORECAST, self.count)
            else:
                stream = particle._stream(_OUTPUT, self.count, *_time_key(t))
            # One stream for each member, whether or not it is evolved: a
            # member of no weight is carried as it stands, and the draws of
            # the others are what they would have been.
            pairs = list(zip(carried.members, stream.spawn(carried.size)))
            if t == self.next_time and particle.proposal == "optimal":
                propagator = problem.propagator(t, self._time)
                noise = particle._noise(t, self._time)
                # A copy, as a kernel hands its function: the members are
                # the ensemble's own.
                centers = _over(
                    lambda pair: propagator(space.copy(pair[0])),
                    pairs,
                    held,
                    n_jobs=jobs,
                )
                draws = _over(
                    lambda pair: noise.sample(rng=pair[1]), pairs, held, n_jobs=jobs
                )
                evolved = [
                    None if center is None else space.add(center, draw)
                    for center, draw in zip(centers, draws)
                ]
            else:
                kernel = problem.kernel(t, self._time)
                evolved = _over(
                    lambda pair: kernel.sample(pair[0], rng=pair[1]),
                    pairs,
                    held,
                    n_jobs=jobs,
                )
            members = [
                member if state is None else state
                for member, state in zip(carried.members, evolved)
            ]
            forecast = EnsembleMeasure(space, members, log_weights=weights)
            self._ahead = (t, forecast, centers)
        return self._ahead[1], self._ahead[2]

    def forecast(self, t: float, /) -> EnsembleMeasure:
        """The weighted ensemble at a time, given the data so far.

        Every member carried on from the last analysis is evolved over the
        whole interval, each with its own draw of what is random in the
        evolution, and keeps its weight. The state is not advanced, and
        asked for twice the forecast is the same ensemble: the draws are
        fixed by the filter's seed, by how many observations lie behind it
        and by the time forecast to. Forecasts to two times are made with
        independent draws, so each is the law of the state at its time, and
        member ``i`` of one is not the later state of member ``i`` of the
        other.

        Args:
            t: the time forecast to, no earlier than :attr:`time`.

        Returns:
            The ensemble at ``t``; :attr:`measure` itself when ``t`` is
            :attr:`time`.

        Raises:
            ValueError: if ``t`` is not a finite number, or precedes
                :attr:`time`.
        """
        t, _ = _forward_interval("A forecast", t, self._time)
        if t == self._time:
            return self._measure
        return self._step(t)[0]

    def analyze(self, data: Any, /) -> EnsembleMeasure:
        """Assimilate the next observation, and advance to its time.

        The members are evolved to the observation's time and weighed by
        the likelihood of the data, or moved and weighed by the filter's
        proposal, or taken through the filter's ladder; where the filter
        computes the evidence the logarithm of the weighted mean likelihood
        is added to it; and the members to be carried on are resampled if
        the effective sample size has fallen below the filter's fraction of
        their number.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The weighted ensemble at that time, before any resampling.

        Raises:
            ValueError: if every observation has been assimilated; if the
                data are not finite; if the likelihood of a member is not a
                number; or if every member has a likelihood of zero.
        """
        particle = self._filter
        problem = particle.problem
        index = self.count
        if index >= len(problem.times):
            raise ValueError(
                f"All {len(problem.times)} observations of the problem have "
                "been assimilated; there is no next one."
            )
        time = problem.times[index]
        space = problem.state_space
        forecast, centers = self._step(time)
        likelihood = particle._likelihoods[index]
        if not _is_finite(likelihood._space, data):
            raise ValueError(
                "The data of the observation are not finite: a NaN or an "
                "infinity among them. An analysis conditions on numbers."
            )
        # What gives the constant of the density the members are weighed
        # by: the likelihood, or the conditioning of the optimal proposal.
        weighed: Any = likelihood
        tempered = None
        if particle.tempering is not None:
            tempered = particle.tempering._run(
                forecast,
                likelihood,
                data,
                size=None,
                rng=particle._stream(_ANALYSIS, index),
                n_jobs=particle.n_jobs,
            )
            analysis = EnsembleMeasure(space, tempered.particles)
            increment = float(tempered.log_normalizer.value)
            carried, resampled = analysis, True
        else:
            held = forecast._support
            if centers is None:
                members = forecast.members
                values = likelihood.of_members(
                    data, members, held=held, n_jobs=particle.n_jobs
                )
            else:
                weighed = particle._conditioning(index)
                members, values = weighed.propose(
                    data,
                    forecast.members,
                    centers,
                    held,
                    rng=particle._stream(_ANALYSIS, index),
                    n_jobs=particle.n_jobs,
                )
            log_weights, increment = _weigh(forecast.log_weights, values, held=held)
            analysis = EnsembleMeasure(space, members, log_weights=log_weights)
            fraction = particle.ess_fraction
            resampled = fraction >= 1.0 or (
                analysis.effective_sample_size < fraction * analysis.size
            )
            carried = analysis
            if resampled:
                carried = analysis.resample(rng=particle._stream(_RESAMPLE, index))
        # The weights were formed without the constant of the density they
        # are values of, which is the same for every member; the evidence
        # needs it.
        evidence = None
        if particle._evidence is not None:
            constant = weighed.constant(
                _evidence_at(particle._evidence, particle._evidence_seed, index)
            )
            evidence = combine_log_normalizer(
                [(1.0, float(increment)), (1.0, constant)]
            )
        self._cycles.append(
            _ParticleCycle(
                time,
                forecast,
                analysis,
                evidence,
                analysis.effective_sample_size,
                resampled,
                tempered,
            )
        )
        self._measure, self._carried = analysis, carried
        self._time, self._ahead = time, None
        return analysis

    def result(self) -> ParticleFilterResult:
        """What has been assimilated so far, as a
        :class:`ParticleFilterResult`."""
        cycles = self._cycles
        increments = self._increments()
        return ParticleFilterResult(
            times=tuple(cycle.time for cycle in cycles),
            forecasts=tuple(cycle.forecast for cycle in cycles),
            analyses=tuple(cycle.analysis for cycle in cycles),
            log_evidence=_total(increments),
            log_evidence_increments=increments,
            effective_sample_sizes=tuple(
                cycle.effective_sample_size for cycle in cycles
            ),
            resampled=tuple(cycle.resampled for cycle in cycles),
            tempered=tuple(cycle.tempered for cycle in cycles),
        )


class ParticleFilter(Filter):
    """The particle filter of an assimilation problem.

    The law of the state is *size* weighted members. With the bootstrap or
    the optimal proposal nothing is taken to be Gaussian: as the size grows
    the weighted members converge to the law of the state given the data so
    far, whatever its shape, with an error that falls as one over the
    square root of the size. The constant in that error grows exponentially
    with the effective dimension of the data, which is what confines the
    method to problems where a few data, or data with large errors, are
    assimilated at a time; see the module's notes. With *tempering* the
    members converge to that law only where each forecast is Gaussian: the
    moves of a ladder are built on a Gaussian, and a forecast of another
    shape is drawn toward it.

    It asks of the system only draws of the next state, and of an
    observation its values and an error that has a density on the data
    space: a Gaussian error is used through its precision, or where it
    carries none through solves with its covariance, and nothing of it is
    assembled unless a solver does so. Neither the state space nor a data
    space needs coordinates.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: ProbabilityMeasure,
        /,
        *,
        size: int | None = None,
        proposal: Proposal = "bootstrap",
        ess_fraction: float = 0.5,
        tempering: TemperedAnalysis | None = None,
        solver: Any = None,
        evidence: Any = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            problem: the system, its process uncertainty and its
                observations. The system may be deterministic, driven with
                a measure on its inputs, or a
                :class:`~pygeoinf.assimilation.kernels.StochasticSystem`;
                nothing need be linear or carry a derivative. Every
                observation has an error that is a measure with a density:
                a Gaussian measure with a precision or a covariance operator,
                or another measure that
                provides a log density, which is then taken as it is given,
                with whatever constant it carries.
            prior: the law of the state at the start time: any measure
                that can be sampled, from which the members are drawn, or
                an :class:`~pygeoinf.assimilation.ensemble.EnsembleMeasure`,
                whose members and weights are taken as they are.
            size: the number of members, at least two. Required unless the
                prior is an ensemble, which sets it.
            proposal: how a member reaches the time of an observation and
                how it is weighed there. ``"bootstrap"``, the default:
                evolved with a draw of the system's own noise, and weighed
                by the likelihood of the data. ``"optimal"``: moved to a
                draw of its next state given the data and weighed by the
                density of the data given where it was; for Gaussian noise
                added to the state, a linear observation and a Gaussian
                error, and refused elsewhere.
            ess_fraction: the fraction of the size below which the effective
                sample size of an analysis has the members that are carried
                on resampled, in ``[0, 1]``: zero never resamples, one
                resamples after every analysis.
            tempering: a :class:`TemperedAnalysis`, to take every analysis
                through a ladder of tempered likelihoods with moves between
                the rungs, in place of one multiplication of the weights.
                With the bootstrap proposal only. Every such analysis ends
                resampled and moved, so *ess_fraction* has nothing to act
                on.
            solver: how the optimal proposal solves with ``S = H Q H* + R``
                for every observation that carries no solver of its own
                (:attr:`~pygeoinf.assimilation.problem.AssimilationProblem.solvers`):
                anything
                :class:`~pygeoinf.inference.gaussian.LinearGaussianInversion`
                takes as ``solver=``, and by default its own default,
                conjugate gradients with nothing assembled. An ``S`` that
                is singular, or nearly, is not looked for: see the notes of
                :mod:`pygeoinf.assimilation`. ``ModelSpace(...)`` needs the
                precisions of the noise added over the interval and of the
                error, and is refused where either is missing. The same
                solver, less any ``ModelSpace`` around it, is how the
                covariance of a Gaussian error that carries no precision is
                solved with when a member is weighed, and a callable is
                then handed that covariance. With the bootstrap proposal
                and errors that carry their precisions nothing is solved,
                and no solver is read.
            evidence: whether the evidence estimate is computed, and how.
                None or False, the default: it is not, and the result's
                ``log_evidence`` and ``log_evidence_increments`` are None.
                True: with the library's defaults. A mapping: the keyword
                arguments of the log-determinant the constant of the
                likelihood needs, those of
                :meth:`~pygeoinf.inference.gaussian.LinearGaussianInversion.log_evidence`.
                A generator given in it as ``rng`` is read for a seed when
                the filter is built, in place of the filter's own, and is
                never drawn from: a log-determinant that is estimated draws
                from a stream fixed by the seed and by the observation's
                place in the record.
            rng: the generator that seeds the run. One seed is spawned
                from it here and nothing is drawn from it afterwards; every
                draw of a run comes from a stream fixed by that seed and by
                what the draw is for. The seed depends on the seed the
                generator was made from and on how many times it has
                spawned, not on what has been drawn from it. With no
                generator the seed is taken from the operating system,
                once.
            n_jobs: workers for the loops over the members: their evolution
                over an interval, the observation of each and its misfit,
                the draws of the prior, the moves of a ladder, and the
                solves of the optimal proposal. Serial by default; see
                :mod:`pygeoinf.parallel`. The answer does not depend on it.

        Raises:
            TypeError: if the prior is not a measure, or cannot be sampled;
                if the process uncertainty or an observation's error is a
                set; if an error is not Gaussian and has no log density; if
                *tempering* is not a :class:`TemperedAnalysis`; if the
                solver is a class, or not a solver at all; if *evidence* is
                not one of the kinds above; or, for the
                optimal proposal, if the system is stochastic or its noise
                is not added to the state, the noise or an error is not
                Gaussian, or an observation is not linear.
            ValueError: if the proposal is neither of the two; if the size
                is missing, below two, or not that of an ensemble given as
                the prior; if *ess_fraction* is outside ``[0, 1]``; if the
                prior is not on the state space; if the system has inputs
                and the problem no uncertainty for them, or one that cannot
                be sampled; if an observation has no error, or a Gaussian
                one with neither a precision nor a covariance operator; if
                an evidence is asked for and a Gaussian error has no
                covariance operator; if a ladder is asked for with the
                optimal proposal; or, for the optimal proposal, if the
                system has no noise, the noise or an error has no covariance
                operator, an error cannot be sampled, or a ``ModelSpace``
                solver is given where the noise added over an interval or
                an error carries no precision.
        """
        if proposal not in ("bootstrap", "optimal"):
            raise ValueError(
                f"proposal= is one of two: {_PROPOSALS}; got {proposal!r}."
            )
        if not isinstance(prior, ProbabilityMeasure):
            raise TypeError(
                "The prior of a particle filter is a measure to draw the "
                f"members from; got a {type(prior).__name__}."
            )
        space = problem.state_space
        if prior.domain != space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {space!r}."
            )
        if isinstance(prior, EnsembleMeasure):
            if size is not None and int(size) != prior.size:
                raise ValueError(
                    f"The prior is an ensemble of {prior.size} members, and "
                    f"size={size!r} was asked for. Leave the size out, or "
                    "give a measure to draw that many from."
                )
            size = prior.size
        elif size is None:
            raise ValueError(
                "A particle filter needs the number of its members: pass "
                "size=. It is the knob that trades cost against sampling "
                "error, which falls as one over its square root."
            )
        elif not prior.can_sample:
            raise TypeError(
                f"The prior ({type(prior).__name__}) cannot be sampled, and "
                "the members of a particle filter start as draws of it."
            )
        if int(size) != size or size < 2:
            raise ValueError(
                f"A particle filter has at least two members, a whole number "
                f"of them; got size={size!r}."
            )
        ess_fraction = float(ess_fraction)
        if not 0.0 <= ess_fraction <= 1.0:
            raise ValueError(
                f"ess_fraction is {ess_fraction:g}; it is the fraction of the "
                "size below which the effective sample size brings a "
                "resampling, between zero, which never resamples, and one, "
                "which always does."
            )
        if tempering is not None:
            if not isinstance(tempering, TemperedAnalysis):
                raise TypeError(
                    "tempering= takes a TemperedAnalysis; got a "
                    f"{type(tempering).__name__}."
                )
            if proposal != "bootstrap":
                raise ValueError(
                    "A tempered analysis takes the bootstrap forecast to the "
                    "analysis through a ladder; the optimal proposal moves "
                    "the members by conditioning and has no forecast to "
                    "temper. Use one or the other."
                )
        if problem.is_driven and not problem.has_process_error:
            raise ValueError(
                "The system has inputs and the problem no uncertainty for "
                "them, so nothing can be forecast: give the problem a "
                "process_error."
            )
        # Asked now, so that a process uncertainty that is a set, or a
        # measure that cannot be drawn from, is refused here and not at the
        # first forecast.
        for t, s in problem.intervals:
            problem.kernel(t, s)
            if not problem.is_driven:
                continue
            noise = problem.process_error(t, s)
            if not noise.can_sample:
                raise ValueError(
                    f"The process uncertainty from {s:g} to {t:g} "
                    f"({type(noise).__name__}) cannot be sampled, and a "
                    "forecast evolves every member with a draw of it. Give "
                    "the measure a way to draw: a Gaussian measure needs a "
                    "factor of its covariance, or a sample function."
                )
        _require_solver("The filter's solver=", solver)
        self._likelihoods = tuple(
            _Likelihood(
                index,
                forward_problem,
                solver=_observation_solver(problem, index, solver),
            )
            for index, forward_problem in enumerate(problem.forward_problems)
        )
        if proposal == "optimal":
            _require_conditioning(problem, solver)
        options = _evidence_options(evidence)
        if options is not None:
            for index, forward_problem in enumerate(problem.forward_problems):
                error = forward_problem.error
                if isinstance(error, GaussianMeasure) and error.covariance is None:
                    raise ValueError(
                        f"evidence= was asked for, and the error of observation "
                        f"{index} has no covariance operator: the weights need "
                        "only its precision, and the evidence the "
                        "log-determinant of its covariance as well. Give the "
                        "error measure both, or leave the evidence out."
                    )
        self._problem = problem
        self._prior = prior
        self._size = int(size)
        self._proposal = proposal
        self._ess_fraction = ess_fraction
        self._tempering = tempering
        self._solver = solver
        self._evidence = options
        self._n_jobs = n_jobs
        self._seed = resolve_rng(rng).spawn(1)[0].bit_generator.seed_seq
        self._evidence_seed = _evidence_seed(options, self._seed)
        self._conditionings: dict[int, _Conditioning] = {}

    @property
    def problem(self) -> AssimilationProblem:
        """The system, its process uncertainty and its observations."""
        return self._problem

    @property
    def prior(self) -> ProbabilityMeasure:
        """The law of the state at the start time."""
        return self._prior

    @property
    def size(self) -> int:
        """The number of members."""
        return self._size

    @property
    def proposal(self) -> str:
        """How a member reaches an observation and is weighed there:
        ``"bootstrap"`` or ``"optimal"``."""
        return self._proposal

    @property
    def ess_fraction(self) -> float:
        """The fraction of the size below which the effective sample size
        brings a resampling."""
        return self._ess_fraction

    @property
    def tempering(self) -> TemperedAnalysis | None:
        """The ladder every analysis is taken through, or None."""
        return self._tempering

    @property
    def solver(self) -> Any:
        """How the optimal proposal solves for an observation that carries
        no solver of its own, as given; None for the default."""
        return self._solver

    @property
    def evidence(self) -> dict[str, Any] | None:
        """The keyword arguments the evidence estimate is computed with,
        none of them for the defaults; None when it is not computed."""
        return None if self._evidence is None else dict(self._evidence)

    @property
    def n_jobs(self) -> int | None:
        """The workers for the loops over the members."""
        return self._n_jobs

    def _stream(self, purpose: int, /, *place: int) -> Generator:
        """The generator for one purpose at one place in a run, the place
        given as whole numbers: the same stream whenever it is asked for,
        and another for any other purpose or place."""
        seed = self._seed
        return default_rng(
            SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, purpose, *place))
        )

    def _initial(self) -> EnsembleMeasure:
        """The ensemble at the start time: the prior's own members and
        weights, or one draw of it for each member, each from a stream of
        its own."""
        prior = self._prior
        if isinstance(prior, EnsembleMeasure):
            return prior
        members = prior.samples(
            self._size, rng=self._stream(_START, 0), n_jobs=self._n_jobs
        )
        return EnsembleMeasure(self._problem.state_space, members)

    def _noise(self, t: float, s: float, /) -> GaussianMeasure:
        """The law of what the system's noise adds to the state over an
        interval, for the optimal proposal."""
        return _added_noise(self._problem, t, s)

    def _conditioning(self, index: int, /) -> _Conditioning:
        """The optimal proposal of an observation that an interval precedes,
        built once."""
        if index not in self._conditionings:
            problem = self._problem
            earlier = problem.start if index == 0 else problem.times[index - 1]
            self._conditionings[index] = _Conditioning(
                problem.forward_problems[index],
                self._noise(problem.times[index], earlier),
                solver=_observation_solver(problem, index, self._solver),
            )
        return self._conditionings[index]

    def start(self) -> FilterState:
        """A new run of the filter, at the start time with no data.

        Returns:
            The state, holding the initial ensemble. Every run of one
            filter starts from the same ensemble and makes the same draws.
        """
        return _ParticleState(self)

    def __repr__(self) -> str:
        return (
            f"ParticleFilter({self._problem!r}, proposal={self._proposal!r}, "
            f"size={self._size})"
        )


def _added_noise(
    problem: AssimilationProblem, t: float, s: float, /
) -> GaussianMeasure:
    """The law of what the noise of a system adds to its state over an
    interval, where it is added: the process uncertainty itself, or its
    image under the system's input operator."""
    noise = problem.process_error(t, s)
    system = problem.system
    if isinstance(system, DynamicalSystem):
        return noise
    enter = system.input_operator(t, s)
    return noise if enter.is_identity else noise.push_forward(enter)


def _require_conditioning(problem: AssimilationProblem, solver: Any, /) -> None:
    """Refuse the optimal proposal where it is not exact, or where the
    solver asked for cannot make it.

    Args:
        problem: the problem.
        solver: the filter's own solver, for the observations that carry
            none.

    Raises:
        TypeError: for a stochastic system, noise that is not added to the
            state or not Gaussian, an observation that is not linear, or an
            error that is not Gaussian.
        ValueError: for a system with no noise, noise or an error with no
            covariance operator, an error that cannot be sampled, or a
            ``ModelSpace`` solver where the noise added over the interval
            before an observation, or the observation's error, has no
            precision.
    """
    opening = "The optimal proposal conditions the law of a member's next state"
    if problem.is_stochastic:
        raise TypeError(
            f"{opening} on the data, and a StochasticSystem offers only "
            "draws of the next state: its noise is inside its transitions, "
            "with no law to condition. Use proposal='bootstrap'; or pose "
            "the system as a propagator with a Gaussian process_error."
        )
    if not problem.is_driven:
        raise ValueError(
            f"{opening} on the data, and this system has no noise: the next "
            "state of a member is a single state, which no data move. Use "
            "proposal='bootstrap', which is the same filter here."
        )
    system = problem.system
    if not isinstance(system, (DynamicalSystem, AdditiveDrivenSystem)):
        raise TypeError(
            f"{opening} on the data, which is conditioning of a Gaussian "
            "only where the noise is added to the state; the inputs of a "
            f"{type(system).__name__} enter its evolution in another way. "
            "Use proposal='bootstrap'; or an AdditiveDrivenSystem, if the "
            "input does enter additively."
        )
    for t, s in problem.intervals:
        noise = problem.process_error(t, s)
        if not isinstance(noise, GaussianMeasure):
            raise TypeError(
                f"{opening} on the data, which needs Gaussian noise; over "
                f"the interval from {s:g} to {t:g} the process uncertainty "
                f"is a {type(noise).__name__}. Use proposal='bootstrap'."
            )
        if noise.covariance is None:
            raise ValueError(
                f"The process noise from {s:g} to {t:g} has no covariance "
                "operator; the optimal proposal conditions through one."
            )
    for index, forward_problem in enumerate(problem.forward_problems):
        observe = forward_problem.forward_operator
        if not isinstance(observe, LinearOperator):
            raise TypeError(
                f"{opening} on the data, which is conditioning of a "
                f"Gaussian only for a linear observation; observation "
                f"{index} is not linear ({type(observe).__name__}). Use "
                "proposal='bootstrap', which uses an observation through "
                "its values."
            )
        error = forward_problem.error
        if not isinstance(error, GaussianMeasure):
            raise TypeError(
                f"{opening} on the data, which needs a Gaussian error; that "
                f"of observation {index} is a {type(error).__name__}. Use "
                "proposal='bootstrap', which needs only its density."
            )
        if error.covariance is None:
            raise ValueError(
                f"The error of observation {index} has no covariance "
                "operator; the optimal proposal conditions through one."
            )
        if not error.can_sample:
            raise ValueError(
                f"The error of observation {index} cannot be sampled, and "
                "the optimal proposal moves each member with a draw of it. "
                "Give it a factor of its covariance, or a sample function."
            )
    # An observation at the start time has no interval before it and is
    # weighed plainly: nothing is solved for it.
    earlier = (problem.start, *problem.times[:-1])
    for index, (time, before) in enumerate(zip(problem.times, earlier)):
        chosen = _observation_solver(problem, index, solver)
        if time == before or ModelSpace.split(chosen)[0] != "model_space":
            continue
        error = problem.forward_problems[index].error
        noise = _added_noise(problem, time, before)
        lacking = [
            name
            for name, measure in (
                ("the noise added to the state over the interval before it", noise),
                ("its error", error),
            )
            if measure.precision is None
        ]
        if lacking:
            raise ValueError(
                f"The optimal proposal of observation {index} is given a "
                "ModelSpace(...) solver, which solves on the state space "
                "with the inverses of the noise's covariance and of the "
                f"error's, and no precision is carried by {' or by '.join(lacking)}: "
                "noise that enters through an input operator has a "
                "covariance of the rank of its input and no inverse. Give "
                "the solver without the wrapper, and the analysis is solved "
                "in the data space; or give the measures their precisions."
            )
