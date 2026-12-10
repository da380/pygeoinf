r"""
The ensemble Kalman filter: the law of the state held as a set of states.

An ensemble filter carries ``N`` states, the **members**, in place of an
expectation and a covariance. A forecast evolves each member on its own,
with a draw of whatever is random in the evolution; nothing is linearized
and no adjoint is asked for, so the system may be anything that, given a
state, gives the next: a propagator, a driven system with a measure on its
input, or a stochastic simulator
(:class:`~pygeoinf.assimilation.kernels.StochasticSystem`). An analysis
moves the members toward the data with the Kalman operator of the
ensemble's own first two moments. An :class:`EnsembleMeasure` is the law
the members stand for, and what an :class:`EnsembleKalmanFilter` returns at
each time.

**The moments are those of the members.** With ``x_i`` the forecast
members, ``a_i = x_i - mean`` their anomalies, ``y_i = H(x_i)`` the data
each predicts and ``b_i`` the anomalies of those,

.. code-block:: text

    P_f     = 1/(N-1) sum_i a_i (a_i, .)_X        the covariance, on the state
    P_f H*  = 1/(N-1) sum_i a_i (b_i, .)_D        the cross-covariance
    S       = 1/(N-1) sum_i b_i (b_i, .)_D + R    on the data

each an operator between Hilbert spaces, the inner products those of the
state space ``X`` and of the data space ``D``. For a linear observation the
second is ``P_f`` composed with the adjoint of ``H``, and no adjoint is
taken to form it: the observation is applied to the members, and that is
all. An observation that is not linear is used the same way, with the
ensemble's own cross-covariance standing for ``P_f H*``.

**The analysis is done in the data space**, as the Kalman filter's is:
``S`` is the only thing inverted. The two forms differ in how the members
are moved once ``K = P_f H* S^-1`` is in hand.

* The **stochastic** form gives every member its own perturbed data. With
  ``e_i`` a draw of the observation's error,
  ``x_i <- x_i + K (d - y_i - e_i)``. Each member is then a draw of the
  analysis the Kalman operator defines, and the ensemble's covariance is
  the Kalman one in expectation, with a sampling error of its own on top
  of the forecast's.
* The **square-root** form moves the mean and the anomalies separately and
  draws nothing. The mean is moved by ``K`` applied to the innovation, and
  the anomalies are recombined among themselves, ``a_i <- sum_k a_k T_ki``
  with ``T`` the symmetric square root of ``I - B* S^-1 B / (N - 1)``,
  ``B`` being the map from weights to the combination of the ``b_i`` they
  give. Given its forecast ensemble, the analysis ensemble then has exactly
  the expectation and the covariance of the Kalman analysis,
  ``P_f - K S K*``. This is the ensemble transform filter, written with
  ``S^-1`` in place of the inverse of ``R`` so that it shares the data-space
  solve and asks for no inverse of ``R``.

**The innovation covariance has to be invertible, and data with no error
are taken only where it is.** With no localization the ensemble's part of
``S`` has rank at most ``N - 1``, and no more than the number of directions
in which the members' predictions of the data differ. An error whose
covariance has full rank makes ``S`` invertible whatever the ensemble.
Without one, an analysis can be made when there are no more data than
``N - 1`` and the members predict them independently, and every member of
it then predicts the data exactly; with more data, or an ensemble that does
not tell them apart, ``S`` is singular and the analysis is refused, in
either form, with the remedies named. The test is made before anything is
factorized, on ``S`` with each datum scaled by its own standard deviation,
so it is the same test in any units: ``S`` is refused when the smallest
eigenvalue of that matrix is no more than ``1e-12`` of the largest. Rounding
leaves of a zero eigenvalue about one part in ``1e16``, of either sign, and
a solve through an eigenvalue at the threshold keeps under four digits.

**What a small ensemble gets wrong, and the two remedies.** ``P_f`` has rank
at most ``N - 1``, and its entries carry a sampling error of relative size
``1 / sqrt(N)``. Two things follow. The analysis understates the spread,
because the Kalman operator was fitted to the same members it then updates;
and the ensemble finds covariances between distant places that are not
there, and lets an observation move the state far from where it was made.

* **Inflation** multiplies the anomalies of every forecast made over an
  interval by a factor, so the spread by that factor and the covariance by
  its square, before the analysis. An observation at the start time is
  analyzed with the initial ensemble as it is: no forecast was made.
* **Localization** (:class:`Localization`) tapers the ensemble's covariance
  with a correlation function, as a Schur product of the two kernels, so
  that what the ensemble claims about distant places is cut off. It applies
  to the stochastic form. The square-root form cannot honor it: its
  analysis is a recombination of the forecast anomalies, which span at most
  ``N - 1`` directions, and the tapered covariance has full rank, so no
  recombination has the tapered analysis covariance. It refuses a
  localization, where it could have applied the taper to the Kalman
  operator alone and returned an ensemble that does not have the covariance
  it reports.

**The evidence is an estimate.** Each increment is the log density of an
observation's data under the Gaussian with the forecast ensemble's
predicted mean and ``S``: the Gaussian approximation of the forecast, from
``N`` members. It carries the sampling error of both moments and, for a
problem that is not linear and Gaussian, the error of the approximation; it
is not the evidence of the record, and it comes with no standard error.

**Draws are reproducible and independent of the workers.** A filter takes a
generator when it is built, spawns one seed from it, and keeps no generator:
every draw of a run comes from a stream fixed by that seed and by what the
draw is for, a member's start, its noise over an interval, its perturbed
data. A filter called twice on a record gives one answer, and the answer
does not depend on ``n_jobs``. The seed is the next child of the generator's
seed sequence. It depends on the seed the generator was made from and on how
many children have been spawned from it, and not on the generator's state:
two filters agree when each is built from a new generator of the same seed,
numbers drawn from a generator beforehand change nothing, and two filters
built one after the other from one generator take different seeds.

**A forecast to each time has draws of its own.** The forecast a cycle
assimilates, to the time of its observation, is made from a stream fixed by
the seed and by how many observations lie behind it, so a run is the same
run, bit for bit, whatever further times are asked for. A forecast to any
other time is made from a stream of that time's own. The ensembles at two
output times are then each a forecast from the last analysis before it,
made independently of the other, and each is the law of the state at its
time: member ``i`` at one and member ``i`` at the other are not two states
of one trajectory, and a trajectory is not read across output times.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, Literal, Sequence

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from ..algebra.diagonal import DiagonalLinearOperator
from ..algebra.operators import LinearOperator, Operator, require_coordinates
from ..algebra.spaces import (
    EuclideanSpace,
    HilbertModule,
    HilbertSpace,
    resolve_rng,
)
from ..inference.problem import ForwardProblem
from ..numerics.solvers import CholeskySolver, resolve_solver
from ..parallel import parallel_map
from ..probability.base import ProbabilityMeasure
from ..probability.gaussian import GaussianMeasure
from ..sampling.population import _systematic
from ..symmetric_space.base import SymmetricSpace
from ..traits import Traits
from .covariance import _combinations, _fast, _require_invertible
from .kalman import Filter, FilterResult, FilterState
from .problem import AssimilationProblem
from .systems import _forward_interval

__all__ = [
    "EnsembleFilterResult",
    "EnsembleKalmanFilter",
    "EnsembleMeasure",
    "Localization",
]

Form = Literal["stochastic", "square_root"]

_COVARIANCE = Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE
_DEFINITE = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE

_FORMS = (
    "'stochastic', in which every member is moved toward data perturbed by "
    "its own draw of the observation's error; or 'square_root', the ensemble "
    "transform, which moves the mean and recombines the anomalies and draws "
    "nothing"
)

#: How far the pointwise variance of a correlation may be from one, as a
#: fraction, before a localization refuses it.
_UNIT = 1.0e-8

#: The share of an ensemble's variance that an analysis removes along a
#: direction of its anomalies is a number between zero and one. Below this
#: it is rounding, and the direction is left alone.
_NEGLIGIBLE = 1.0e-14

#: What each stream of a run is for: the members' start; the forecast of a
#: cycle, to the time of its observation; the perturbed data of an analysis;
#: and a forecast to any other time.
_START, _FORECAST, _ANALYSIS, _OUTPUT = 0, 1, 2, 3


def _time_key(t: float, /) -> tuple[int, int]:
    """A time as two 32-bit words, for the key of a stream: times that are
    equal give the same words, and times that differ give others."""
    # Adding zero makes a negative zero the positive one it is equal to.
    (bits,) = struct.unpack("<Q", struct.pack("<d", t + 0.0))
    return bits & 0xFFFFFFFF, bits >> 32


def _log_sum(values: np.ndarray, /) -> float:
    """``log sum_i exp(values_i)``, for values that are finite or minus
    infinity, without overflow: minus infinity when they all are."""
    top = float(np.max(values))
    if top == -np.inf:
        return top
    return top + float(np.log(np.sum(np.exp(values - top))))


class EnsembleMeasure(ProbabilityMeasure):
    """A law on a Hilbert space held as an ensemble of states.

    The members stand for the law as draws of it, equally weighted unless
    weights are given. An ensemble Kalman filter's are equally weighted; a
    particle filter's carry weights, the probability each member has under
    the law, and the law is then the members with those weights and no
    longer the members alone.

    **Without weights** the members are ``N`` draws of a law, and the
    moments are the sample's: the mean of the members and their unbiased
    sample covariance,

    .. code-block:: text

        mean = 1/N sum_i x_i,       a_i = x_i - mean,
        P    = 1/(N-1) sum_i a_i (a_i, .),

    of rank at most ``N - 1``.

    **With weights** ``w_i``, summing to one, the moments are those of the
    weighted law itself, the law a draw of this measure has:

    .. code-block:: text

        mean = sum_i w_i x_i,       a_i = x_i - mean,
        P    = sum_i w_i a_i (a_i, .).

    No divisor corrects the covariance for the sampling of the members.
    The weights of a particle filter are importance weights, which depend
    on the members, and for those no divisor is unbiased: ``1 - sum_i
    w_i^2``, which is unbiased for fixed weights on independent draws of
    one law, overstates the covariance, and the more the further the
    weights have concentrated. What is reported is therefore the covariance
    of the law the members and weights define. It is the covariance of
    :meth:`sample`, and what the sample covariance of a :meth:`resample`
    estimates; it goes to zero as the weight gathers on one member; and
    equal weights given as weights have ``1/N`` where an ensemble without
    weights has ``1/(N-1)``.

    Either covariance is an operator in the space's own inner product,
    applied through the anomalies: no matrix is formed. Both moments are
    estimates of those of the law the members were drawn to stand for, with
    the sampling error of :attr:`effective_sample_size` draws, which is
    ``N`` for equal weights and falls toward one as the weights concentrate.

    A member whose weight is zero, to the last digit of a floating-point
    number, has no part in any of this: it is never drawn or resampled, and
    the moments are those of the others, whatever its state, which need not
    be finite.

    A draw is one of the members, chosen with its weight: the law is known
    through its members and not otherwise. :attr:`gaussian` is the Gaussian
    measure with the same expectation and covariance, for whatever wants
    one. :meth:`resample` gives equally weighted members that stand for the
    same law.

    Pushed through an operator it is the ensemble of the members' images,
    whatever the operator, with the weights it had.
    """

    def __init__(
        self,
        domain: HilbertSpace,
        members: Sequence[Any],
        /,
        *,
        log_weights: Any = None,
    ) -> None:
        """
        Args:
            domain: the space the members live in.
            members: the states, at least two of them. They are kept as
                given, not copied.
            log_weights: the logarithm of each member's weight, up to one
                constant added to them all: the weights are normalized
                here. Minus infinity is a member of no weight. Equal
                weights when omitted.

        Raises:
            ValueError: for fewer than two members, there being no
                covariance of one; or for log weights that are not one
                number for each member, or include a NaN or plus infinity,
                or are all minus infinity.
        """
        super().__init__(domain)
        self._members = tuple(members)
        if len(self._members) < 2:
            raise ValueError(
                "An ensemble needs at least two members to have a covariance; "
                f"got {len(self._members)}."
            )
        self._log_weights: np.ndarray | None = None
        if log_weights is not None:
            given = np.array(log_weights, dtype=float)
            if given.shape != (len(self._members),):
                raise ValueError(
                    f"An ensemble of {len(self._members)} members needs that "
                    f"many log weights; got an array of shape {given.shape}."
                )
            if np.any(np.isnan(given)) or np.any(given == np.inf):
                raise ValueError(
                    "A log weight is a finite number, or minus infinity for a "
                    "member of no weight; a NaN or plus infinity was given."
                )
            total = _log_sum(given)
            if total == -np.inf:
                raise ValueError(
                    "Every member has a log weight of minus infinity, so no "
                    "weight at all: the weights cannot be normalized."
                )
            self._log_weights = given - total

    @property
    def members(self) -> tuple:
        """The states of the ensemble."""
        return self._members

    @property
    def size(self) -> int:
        """The number of members."""
        return len(self._members)

    def __len__(self) -> int:
        return len(self._members)

    @property
    def is_weighted(self) -> bool:
        """Whether the members were given weights. False for an ensemble of
        equally weighted draws, which is what an ensemble Kalman filter
        carries."""
        return self._log_weights is not None

    @property
    def log_weights(self) -> np.ndarray:
        """The logarithm of each member's weight, the weights summing to
        one."""
        if self._log_weights is None:
            return np.full(len(self._members), -math.log(len(self._members)))
        return self._log_weights.copy()

    @property
    def weights(self) -> np.ndarray:
        """The weight of each member: non-negative, summing to one."""
        if self._log_weights is None:
            return np.full(len(self._members), 1.0 / len(self._members))
        weights = np.exp(self._log_weights)
        return weights / weights.sum()

    @property
    def effective_sample_size(self) -> float:
        """``1 / sum_i w_i^2``: the number of equally weighted draws whose
        mean has the variance of this ensemble's weighted mean. It is the
        number of members for equal weights and one when a single member
        has all of the weight."""
        if self._log_weights is None:
            return float(len(self._members))
        return 1.0 / float(np.sum(self.weights**2))

    @cached_property
    def _support(self) -> np.ndarray:
        """Which members have a weight above zero: all of them without
        weights, and with weights those whose weight has not underflowed."""
        return self.weights > 0.0

    @cached_property
    def _mean(self) -> Any:
        if self._log_weights is None:
            return self._domain.sample_expectation(self._members)
        held = np.flatnonzero(self._support)
        members = [self._members[i] for i in held]
        return _combinations(self._domain, members, self.weights[held, None])[0]

    @property
    def expectation(self) -> Any:
        """The mean of the members, each with its weight."""
        return self._mean

    @cached_property
    def anomalies(self) -> tuple:
        """Each member less the mean of them all; for a member of no
        weight, the zero vector."""
        space, mean = self._domain, self._mean
        return tuple(
            space.subtract(member, mean) if held else space.zero()
            for member, held in zip(self._members, self._support)
        )

    @cached_property
    def _shares(self) -> np.ndarray:
        """What each anomaly's outer product is multiplied by in the
        covariance: ``1 / (N - 1)`` without weights, and each member's
        weight with them."""
        count = len(self._members)
        if self._log_weights is None:
            return np.full(count, 1.0 / (count - 1))
        return self.weights

    @cached_property
    def gaussian(self) -> GaussianMeasure:
        """The Gaussian measure with the ensemble's expectation and
        covariance: the Gaussian approximation an ensemble Kalman filter's
        analysis rests on. It holds the anomalies as its covariance factor,
        so it can be drawn from.
        """
        if self._log_weights is None:
            return GaussianMeasure.from_samples(self._domain, self._members)
        return GaussianMeasure(
            self._domain,
            expectation=self._mean,
            covariance_factor=self._factor(),
            unsafe=True,
        )

    def _factor(self) -> LinearOperator:
        """A factor of the covariance: from one coefficient for each member
        to the combination of the anomalies they weight, each anomaly scaled
        by the root of its share. On a space whose arithmetic runs on
        components the scaled anomalies are held as one array, and an
        application is one product with it.
        """
        domain, anomalies = self._domain, self.anomalies
        scales = np.sqrt(self._shares)
        if _fast(domain):
            columns = domain.components_of(anomalies) * scales
            lowered = domain.apply_gram_to_columns(columns)

            def value(coefficients: np.ndarray) -> Any:
                return domain.from_components(columns @ coefficients)

            def adjoint(vector: Any) -> np.ndarray:
                return lowered.T @ domain.to_components(vector)

        else:

            def value(coefficients: np.ndarray) -> Any:
                result = domain.zero()
                for weight, anomaly in zip(scales * coefficients, anomalies):
                    result = domain.axpy(float(weight), anomaly, result)
                return result

            def adjoint(vector: Any) -> np.ndarray:
                return scales * np.array(
                    [domain.inner_product(anomaly, vector) for anomaly in anomalies]
                )

        return LinearOperator.from_callables(
            EuclideanSpace(len(anomalies)), domain, value, adjoint=adjoint
        )

    @property
    def covariance(self) -> LinearOperator:
        """The covariance, as an operator in the space's own inner product:
        the sample covariance of the members of an ensemble without
        weights, and with weights the covariance of the weighted law, with
        no divisor. It is the zero operator, to rounding, when one member
        has all of the weight."""
        return self.gaussian.covariance

    @property
    def total_variance(self) -> float:
        """The trace of the covariance: the sum of the squared norms of the
        anomalies, each with its share. Its square root is the ensemble's
        spread, in the norm of the space."""
        space = self._domain
        if self._log_weights is None:
            total = sum(space.squared_norm(anomaly) for anomaly in self.anomalies)
            return float(total) / (len(self._members) - 1)
        norms = np.array([space.squared_norm(anomaly) for anomaly in self.anomalies])
        return float(self._shares @ norms)

    def sample(self, *, rng: Generator | None = None) -> Any:
        """A member chosen with its weight, as a vector of its own.

        Args:
            rng: the generator the choice is made with.

        Returns:
            A copy of one of the members.
        """
        rng = resolve_rng(rng)
        if self._log_weights is None:
            index = int(rng.integers(len(self._members)))
        else:
            index = int(rng.choice(len(self._members), p=self.weights))
        return self._domain.copy(self._members[index])

    def resample(self, *, rng: Generator | None = None) -> "EnsembleMeasure":
        """As many equally weighted members, standing for the same law.

        Systematic resampling. One number is drawn, uniform between zero and
        one, and the members are read off the cumulative weights at that
        number and at each whole number added to it, divided by the size: a
        member of weight ``w`` is taken ``floor(N w)`` or ``ceil(N w)``
        times, and ``N w`` times in expectation, so the equally weighted
        ensemble has the weighted one's expectation of anything, on
        average over the draw. No count is further than one from ``N w``,
        and the one number is all the randomness there is. What it costs is
        the members that are taken no times, whose states are lost, and the
        sampling error of the draw.

        Args:
            rng: the generator the one number is drawn from.

        Returns:
            The equally weighted ensemble; this one itself when it has no
            weights. A member taken more than once is held more than once,
            as the same vector and not as copies of it.
        """
        if self._log_weights is None:
            return self
        chosen = _systematic(self.weights, resolve_rng(rng))
        return EnsembleMeasure(self._domain, [self._members[i] for i in chosen])

    def push_forward(self, operator: Operator) -> "EnsembleMeasure":
        """The ensemble of the members' images under an operator.

        Args:
            operator: the map, linear or not.

        Returns:
            The ensemble on the operator's codomain, with the weights of
            this one.

        Raises:
            ValueError: if the operator's domain is not this measure's.
        """
        if operator.domain != self._domain:
            raise ValueError(
                f"Cannot push forward: the operator's domain "
                f"{operator.domain!r} is not the measure's domain "
                f"{self._domain!r}."
            )
        return EnsembleMeasure(
            operator.codomain,
            [operator(member) for member in self._members],
            log_weights=self._log_weights,
        )

    def _combine_affine(
        self, operator: LinearOperator, translation: object | None
    ) -> "EnsembleMeasure":
        codomain = operator.codomain
        images = [operator(member) for member in self._members]
        if translation is not None:
            images = [codomain.add(image, translation) for image in images]
        return EnsembleMeasure(codomain, images, log_weights=self._log_weights)

    def __repr__(self) -> str:
        kind = "weighted members" if self.is_weighted else "members"
        return f"EnsembleMeasure({self._domain!r}, {len(self._members)} {kind})"


class Localization:
    r"""The taper of an ensemble's covariance by a correlation function.

    An ensemble's covariance has a two-point function, the covariance of
    the state at one place with the state at another,
    ``p(x, y) = 1/(N-1) sum_i a_i(x) a_i(y)``. Localization multiplies it by
    a correlation function ``c(x, y)``, one at ``x == y`` and falling to
    zero with distance: the Schur product of the two kernels, which leaves
    every variance as it was and cuts the covariances between distant
    places.

    As an operator the tapered covariance is

    .. math::

        P_\mathrm{loc} = \frac{1}{N-1} \sum_i M_i\, C\, M_i^* ,

    with ``C`` the covariance operator of a measure whose two-point
    covariance is ``c``, ``M_i`` multiplication by the anomaly ``a_i``, and
    ``M_i^*`` its adjoint in the space's own inner product. It is the
    covariance of ``sum_i a_i z_i / sqrt(N - 1)`` for independent draws
    ``z_i`` of that measure, so it is self-adjoint and positive semidefinite
    whenever ``C`` is, in any metric. A filter applies it to the adjoint of
    the observation, one vector for each datum, which gives the tapered
    ``P_f H*``, and observes the result, which gives the tapered
    ``H P_f H*``. Any linear observation is taken, an average or an integral
    as much as a point value, and no location is asked of a datum. One
    application costs ``N`` of ``C``, so an analysis of ``m`` data costs
    ``N m`` of them.

    **How far it is the product of the kernels.** Applied to the representer
    of evaluation at ``y``, the operator gives the function
    ``x -> c(x, y) p(x, y)`` exactly, in any metric, where the product of
    two vectors of the space is again a vector of it. That holds for
    components that are values at points, multiplied component by
    component, and on a circle, whose vectors are their values on a grid of
    as many points as the basis has functions. It does not hold on a sphere:
    the product of two fields of degree up to ``lmax`` has degree up to
    twice that, the part beyond ``lmax`` is lost when the product is read in
    the basis, and the identity holds to that truncation. With the members
    and the correlation both smooth at the truncation the difference is
    rounding; with scales near the shortest the basis resolves it is a few
    percent of the tapered covariance (at ``lmax = 8`` on the unit sphere,
    with heat-kernel members of length scale 0.25: about 1% for a
    heat-kernel correlation of length scale 0.5 and about 3% for one of
    0.2). What the filter uses is the operator above in either case, a
    covariance, so a truncation that leaves the fields unresolved costs the
    taper some of its shape and nothing else.

    **On a symmetric space** the correlation is an invariant measure scaled
    to unit pointwise variance, whose correlation function depends on the
    distance alone::

        taper = Localization(space.heat_measure(length, pointwise_std=1.0))

    and multiplication is the space's own. A measure that is diagonal in
    the space's basis is checked to have unit pointwise variance, since
    any other value rescales the covariance it tapers.

    **Elsewhere the operator is the caller's.** On a space that does not
    know how to multiply its vectors, the caller gives the correlation as
    an operator and says how a vector multiplies. For a space whose
    components are values at points, a Euclidean space of grid values or a
    nodal basis, ``multiplication="componentwise"`` multiplies component by
    component, and the tapered covariance is the Schur product of the
    component covariance matrix with the matrix of ``c`` between the
    points. Nothing checks that such an operator is a correlation: a taper
    with pointwise variance other than one scales what it tapers.
    """

    def __init__(
        self,
        correlation: GaussianMeasure | LinearOperator,
        /,
        *,
        multiplication: (
            Callable[[Any], LinearOperator] | Literal["componentwise"] | None
        ) = None,
    ) -> None:
        """
        Args:
            correlation: ``C``: a Gaussian measure on the state space whose
                two-point covariance is the correlation function, or its
                covariance operator, self-adjoint and positive
                semidefinite.
            multiplication: how a vector of the state space multiplies
                another: a function from a vector ``f`` to the linear
                operator ``u -> f u``, with its adjoint; or
                ``"componentwise"``, for a space with coordinates whose
                components are values at points, and no product of its own.
                By default the space's own product, which a space of
                functions provides.

        Raises:
            TypeError: if the correlation is neither a Gaussian measure nor
                a linear operator on one space, or no multiplication is
                given and the space has none of its own.
            ValueError: if the correlation measure has no covariance
                operator; if it is an invariant measure of a symmetric
                space whose pointwise variance is not one; if
                *multiplication* is ``"componentwise"`` on a space that has
                a product of its own, whose components need not be values
                at points; or if it is any other string.
        """
        if isinstance(correlation, GaussianMeasure):
            operator = correlation.covariance
            if operator is None:
                raise ValueError(
                    "The correlation measure has no covariance operator; a "
                    "measure given by its precision alone cannot taper."
                )
        elif isinstance(correlation, LinearOperator):
            operator = correlation
        else:
            raise TypeError(
                "A localization takes a GaussianMeasure whose covariance is "
                "the correlation, or that covariance operator; got a "
                f"{type(correlation).__name__}."
            )
        space = operator.domain
        if operator.codomain != space:
            raise TypeError(
                "The correlation is an operator on the state space; this one "
                f"maps {space!r} to {operator.codomain!r}."
            )
        if isinstance(space, SymmetricSpace) and isinstance(
            operator, DiagonalLinearOperator
        ):
            variance = space.pointwise_variance(operator.eigenvalues)
            if abs(variance - 1.0) > _UNIT:
                raise ValueError(
                    f"The correlation has pointwise variance {variance:.6g}, "
                    "not one, so it would scale every variance it tapers by "
                    "that. Build the measure with pointwise_std=1.0."
                )
        if multiplication is None:
            if not isinstance(space, HilbertModule):
                raise TypeError(
                    f"{type(space).__name__} does not multiply its vectors, "
                    "and a Schur product needs it to. Pass multiplication=: "
                    "'componentwise' for a space whose components are values "
                    "at points, or a function from a vector f to the linear "
                    "operator u -> f u."
                )
            multiply: Callable[[Any], LinearOperator] = space.multiplication_operator
        elif callable(multiplication):
            multiply = multiplication
        elif multiplication == "componentwise":
            if isinstance(space, HilbertModule):
                raise ValueError(
                    f"{type(space).__name__} multiplies its vectors itself, "
                    "pointwise, and its components need not be values at "
                    "points: where they are coefficients in a basis of "
                    "functions, a componentwise product multiplies the "
                    "coefficients, and the taper is no Schur product of the "
                    "two-point functions. Leave multiplication= out, and "
                    "the space's own product is used."
                )
            require_coordinates(space)

            def multiply(vector: Any) -> LinearOperator:
                return DiagonalLinearOperator(space, space.to_components(vector))

        else:
            raise ValueError(
                "multiplication= is 'componentwise' or a function from a "
                f"vector to an operator; got {multiplication!r}."
            )
        self._operator = operator
        self._multiply = multiply

    @property
    def state_space(self) -> HilbertSpace:
        """The space whose covariances are tapered."""
        return self._operator.domain

    @property
    def operator(self) -> LinearOperator:
        """``C``, the covariance operator of the correlation."""
        return self._operator

    def covariance(self, anomalies: Sequence[Any], /) -> LinearOperator:
        """The tapered covariance of an ensemble with the given anomalies.

        Args:
            anomalies: the members less their mean, ``N`` of them.

        Returns:
            ``1/(N-1) sum_i M_i C M_i*``, a self-adjoint operator on the
            state space applied at the cost of ``N`` applications of ``C``,
            and as many multiplications and adjoints of them.

        Raises:
            ValueError: for fewer than two anomalies.
        """
        anomalies = tuple(anomalies)
        if len(anomalies) < 2:
            raise ValueError("A covariance needs at least two members.")
        space, correlation = self.state_space, self._operator
        multipliers = [self._multiply(anomaly) for anomaly in anomalies]
        weight = 1.0 / (len(anomalies) - 1)

        def value(vector: Any) -> Any:
            image = space.zero()
            for multiplier in multipliers:
                term = multiplier(correlation(multiplier.adjoint(vector)))
                image = space.axpy(weight, term, image)
            return image

        return LinearOperator.self_adjoint(space, value, traits=_COVARIANCE)

    def __repr__(self) -> str:
        return f"Localization({self._operator!r})"


def _remedies(
    size: int,
    count: int,
    error: ProbabilityMeasure | None,
    localization: Localization | None,
    /,
) -> str:
    """What to do about a singular ``S``, for an ensemble of *size* members
    and an observation of *count* data."""
    carried = (
        "no error"
        if error is None
        else "an error whose covariance does not make up the rest: it lacks "
        "rank, or is too small beside the ensemble's spread of the data to "
        "survive the rounding of the sum"
    )
    cure = "Give the observation an error, with a covariance of full rank"
    if localization is not None:
        # A tapered covariance is not held to the rank of the ensemble.
        return (
            f"The observation has {count} data and {carried}. {cure}; or "
            "leave out the data that repeat what the others say."
        )
    return (
        f"The {size} members give their part of S a rank of at most "
        f"{size - 1}, in the directions the data they predict differ in. "
        f"The observation has {count} data and {carried}. {cure}; or observe "
        f"no more than {size - 1} data, the members less one, that the "
        "members predict independently; or use a larger ensemble."
    )


class _EnsembleUpdate:
    """One analysis of an ensemble, in the data space.

    Everything is formed from the members' predicted data. With ``Y`` the
    components of their anomalies as columns, ``Gamma`` the Gram matrix of
    the data space and ``B = Gamma Y``, so that ``B[j, i]`` is the inner
    product of the basis vector ``e_j`` of the data space with the anomaly
    ``i``:

    * the **cross vectors** ``g_j = P_f H* e_j`` are the combinations of the
      state anomalies with weights ``B[j, :] / (N - 1)``, or, with a
      localization, the tapered covariance applied to ``H* e_j``;
    * ``S`` has component matrix ``Y B^T / (N - 1) + R``, or the components
      of ``H g_j`` as columns plus ``R``, and Galerkin matrix ``Gamma``
      times that;
    * with ``M`` the inverse of the Galerkin matrix, the Kalman operator
      takes a data vector of components ``v`` to the combination of the
      ``g_j`` with weights ``M Gamma v``.

    The square-root form needs the symmetric root of
    ``I - E``, ``E = B^T M B / (N - 1)``, an ``N`` by ``N`` matrix of rank at
    most the number of data. It is never formed. With ``M = L L^T`` and
    ``A = B^T L / sqrt(N - 1)``, ``E = A A^T``, and the small matrix
    ``A^T A`` is ``I - L^T R L`` with ``R`` the Galerkin matrix of the
    error's covariance, because ``L^T`` times the Galerkin matrix of ``S``
    times ``L`` is the identity. So the eigenpairs ``(w_k, v_k)`` of
    ``L^T R L`` give those of ``E`` as ``1 - w_k`` and
    ``u_k = A v_k / |A v_k|``, and the root is
    ``I + sum_k (sqrt(w_k) - 1) u_k u_k^T``. Taking ``w_k`` from the error
    and not as one less an eigenvalue of ``E`` keeps it accurate where the
    data are nearly exact, and makes it zero where they are exact and ``S``
    can still be inverted. A singular ``S`` is refused before it is
    factorized: more exact data than members less one, or members that do
    not tell the data apart. The
    anomalies recombined by ``u_k`` are combinations of the cross vectors,
    so the whole analysis costs a number of vector operations that grows as
    the members times the data, and nothing grows as the square of the
    members.
    """

    def __init__(
        self,
        forecast: EnsembleMeasure,
        forward_problem: ForwardProblem,
        data: Any,
        /,
        *,
        form: str,
        localization: Localization | None,
        solver: Any,
        rng: Generator,
        n_jobs: int | None,
    ) -> None:
        from ..numerics.functional_calculus import log_determinant

        space = forecast.domain
        observe = forward_problem.forward_operator
        data_space = observe.codomain
        members, anomalies = forecast.members, forecast.anomalies
        size = len(members)
        gram = data_space.apply_gram_to_columns

        predicted = parallel_map(observe, members, n_jobs=n_jobs)
        center = data_space.sample_expectation(predicted)
        spread = data_space.components_of(
            [data_space.subtract(value, center) for value in predicted]
        )
        paired = gram(spread)

        error = forward_problem.error_measure if forward_problem.has_error else None
        if localization is None:
            cross = None
            matrix = spread @ paired.T / (size - 1)
        else:
            basis = [data_space.basis_vector(j) for j in range(data_space.dim)]
            sensed = observe.adjoint.apply_block(basis, n_jobs=n_jobs)
            tapered = localization.covariance(anomalies)
            cross = parallel_map(tapered, sensed, n_jobs=n_jobs)
            matrix = data_space.components_of(observe.apply_block(cross, n_jobs=n_jobs))
        expected = center
        noise = np.zeros((data_space.dim, data_space.dim))
        if error is not None:
            noise = error.covariance.matrix(form="components")
            matrix = matrix + noise
            expected = data_space.add(center, error.expectation)
        galerkin = gram(matrix)
        galerkin = 0.5 * (galerkin + galerkin.T)
        _require_invertible(
            galerkin, _remedies(size, data_space.dim, error, localization)
        )
        normal = LinearOperator.from_matrix(
            data_space,
            data_space,
            galerkin,
            form="galerkin",
            traits=_DEFINITE,
        )
        inverse = resolve_solver(solver, normal, default=CholeskySolver())(normal)
        # The inverse of the Galerkin matrix, read from the inverse the
        # solver made so that a pseudo-inverse stays one.
        weights = data_space.solve_gram_to_columns(
            inverse.matrix(form="components").T
        ).T
        weights = 0.5 * (weights + weights.T)

        if cross is None:
            cross = _combinations(space, anomalies, paired.T / (size - 1))

        def kalman(columns: np.ndarray) -> list[Any]:
            """The Kalman operator applied to data vectors given as columns
            of components."""
            return _combinations(space, cross, weights @ gram(columns))

        innovation = data_space.subtract(data, expected)
        residual = data_space.to_components(innovation)
        lowered = gram(residual[:, None])[:, 0]
        misfit = float(lowered @ weights @ lowered)
        volume = log_determinant(normal, method="dense").value
        self.log_evidence = -0.5 * (
            misfit + volume + data_space.dim * math.log(2.0 * math.pi)
        )
        self.forecast = forecast
        self.innovation = innovation
        self.normal = normal
        self.cross_vectors = tuple(cross)
        self.perturbations: tuple = ()

        if form == "stochastic":
            draws = [data_space.zero() for _ in members]
            if error is not None:
                draws = [error.sample(rng=stream) for stream in rng.spawn(size)]
                self.perturbations = tuple(draws)
            departures = data_space.components_of(
                [
                    data_space.subtract(data_space.subtract(data, value), draw)
                    for value, draw in zip(predicted, draws)
                ]
            )
            moved = [
                space.add(member, change)
                for member, change in zip(members, kalman(departures))
            ]
        else:
            # The mean by the Kalman operator on the innovation; the
            # anomalies by the symmetric root of I - E, through the
            # eigenpairs of E that are not zero. Every anomaly of the data
            # sums to zero over the members, so each u_k does, and the
            # recombined anomalies still sum to zero.
            mean = space.add(forecast.expectation, kalman(residual[:, None])[0])
            scales, basis = np.linalg.eigh(weights)
            factor = basis * np.sqrt(np.clip(scales, 0.0, None))
            left = factor.T @ gram(noise) @ factor
            kept, vectors = np.linalg.eigh(0.5 * (left + left.T))
            thin = paired.T @ (factor @ vectors) / math.sqrt(size - 1)
            lengths = np.linalg.norm(thin, axis=0)
            # A squared length is an eigenvalue of E: a pure number, at
            # most one.
            moving = lengths**2 > _NEGLIGIBLE
            moved = [space.add(mean, anomaly) for anomaly in anomalies]
            if np.any(moving):
                rotation = vectors[:, moving] / lengths[moving]
                turned = _combinations(
                    space, cross, math.sqrt(size - 1) * (factor @ rotation)
                )
                change = np.sqrt(np.clip(kept[moving], 0.0, 1.0)) - 1.0
                directions = thin[:, moving] / lengths[moving]
                corrections = _combinations(space, turned, (directions * change).T)
                moved = [
                    space.add(member, correction)
                    for member, correction in zip(moved, corrections)
                ]
        self.analysis = EnsembleMeasure(space, moved)


@dataclass(frozen=True, eq=False)
class EnsembleFilterResult(FilterResult):
    """What an ensemble filter made of a record.

    The fields are a :class:`~pygeoinf.assimilation.kalman.FilterResult`'s,
    and the laws are :class:`EnsembleMeasure` objects: the forecast members
    at each observation time, inflated where the forecast was made over an
    interval, and the analysis members. The forecast of an observation at
    the start time is the initial ensemble as it is.

    **The outputs are laws at each time, and not trajectories.** Each is a
    forecast from the last analysis before its time, made with draws of that
    time's own and inflated. Member ``i`` of one output and member ``i`` of
    another are independent given that analysis: they are not two states of
    one evolution, and nothing is read by following a member across output
    times.

    **The log evidence is an estimate.** Each of *log_evidence_increments*
    is the log density of an observation's data under the Gaussian
    approximation of the forecast ensemble: the Gaussian whose mean is the
    mean of the data the members predict, plus the expectation of the
    observation's error, and whose covariance is the ``S`` of the analysis,
    the sample covariance of those predictions, tapered if the filter
    localizes, plus the error's. It has the sampling error of an ensemble of
    that size and, on a problem that is not linear and Gaussian, the error
    of the Gaussian approximation as well. It is not the evidence of the
    record, no standard error comes with it, and inflation and localization
    change it: it is the evidence of the model the filter analyzed with.
    """

    def __repr__(self) -> str:
        return (
            f"EnsembleFilterResult({len(self.times)} observation times, "
            f"log evidence estimate {self.log_evidence:.6g})"
        )


@dataclass(frozen=True, eq=False)
class _EnsembleCycle:
    """One observation assimilated by an ensemble."""

    time: float
    forecast: EnsembleMeasure
    update: _EnsembleUpdate
    analysis: EnsembleMeasure


class _EnsembleState(FilterState):
    """The ensemble Kalman filter after some of its observations."""

    def __init__(self, ensemble: "EnsembleKalmanFilter", /) -> None:
        self._filter = ensemble
        self._measure = ensemble._initial()
        self._time = ensemble.problem.start
        self._cycles: list[_EnsembleCycle] = []
        self._ahead: tuple[float, EnsembleMeasure] | None = None

    @property
    def time(self) -> float:
        """The time of the last observation assimilated, or the start time."""
        return self._time

    @property
    def measure(self) -> EnsembleMeasure:
        """The ensemble at :attr:`time`, given the data so far."""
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

    @property
    def log_evidence(self) -> float:
        """The estimate of the log density of the data assimilated so far,
        from the Gaussian approximation of each forecast ensemble."""
        return float(sum(cycle.update.log_evidence for cycle in self._cycles))

    def _step(self, t: float, /) -> EnsembleMeasure:
        """The forecast ensemble at ``t``; kept, so that a forecast asked
        for and then assimilated is made once."""
        if t == self._time:
            return self._measure
        if self._ahead is None or self._ahead[0] != t:
            ensemble = self._filter
            kernel = ensemble.problem.kernel(t, self._time)
            # The forecast a cycle assimilates has the cycle's stream, so a
            # run is the same run whatever else is asked of it; a forecast
            # to any other time has a stream of that time's own, and the
            # draws of two of them are independent.
            if t == self.next_time:
                stream = ensemble._stream(_FORECAST, self.count)
            else:
                stream = ensemble._stream(_OUTPUT, self.count, *_time_key(t))
            members = kernel.samples(
                self._measure.members, rng=stream, n_jobs=ensemble.n_jobs
            )
            forecast = EnsembleMeasure(ensemble.problem.state_space, members)
            self._ahead = (t, ensemble._inflated(forecast))
        return self._ahead[1]

    def forecast(self, t: float, /) -> EnsembleMeasure:
        """The ensemble at a time, given the data so far.

        Every member of the last analysis is evolved over the whole
        interval, each with its own draw of what is random in the
        evolution, and the anomalies of the result are inflated. The state
        is not advanced, and asked for twice the forecast is the same
        ensemble: the draws are fixed by the filter's seed, by how many
        observations lie behind it and by the time forecast to. Forecasts
        to two times are made with independent draws, so each is the law of
        the state at its time, and member ``i`` of one is not the later
        state of member ``i`` of the other.

        Args:
            t: the time forecast to, no earlier than :attr:`time`.

        Returns:
            The ensemble at ``t``; :attr:`measure` itself, not inflated,
            when ``t`` is :attr:`time`.

        Raises:
            ValueError: if ``t`` is not a finite number, or precedes
                :attr:`time`.
        """
        t, _ = _forward_interval("A forecast", t, self._time)
        return self._step(t)

    def analyze(self, data: Any, /) -> EnsembleMeasure:
        """Assimilate the next observation, and advance to its time.

        The forecast ensemble at the observation's time is moved toward the
        data by the Kalman operator of its own moments, in the filter's
        form, and the estimate of the log density of the data is added to
        the evidence.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The analysis ensemble at that time.

        Raises:
            ValueError: if every observation has been assimilated; or if
                ``S`` is singular, to rounding: the observation's error
                leaves some combination of the data certain and the
                members do not differ in it, as when exact data outnumber
                the members less one.
        """
        ensemble = self._filter
        problem = ensemble.problem
        index = self.count
        if index >= len(problem.times):
            raise ValueError(
                f"All {len(problem.times)} observations of the problem have "
                "been assimilated; there is no next one."
            )
        time = problem.times[index]
        forecast = self._step(time)
        update = _EnsembleUpdate(
            forecast,
            problem.forward_problems[index],
            data,
            form=ensemble.form,
            localization=ensemble.localization,
            solver=ensemble.solver,
            rng=ensemble._stream(_ANALYSIS, index),
            n_jobs=ensemble.n_jobs,
        )
        analysis = update.analysis
        self._cycles.append(_EnsembleCycle(time, forecast, update, analysis))
        self._measure, self._time, self._ahead = analysis, time, None
        return analysis

    def result(self) -> EnsembleFilterResult:
        """What has been assimilated so far, as an
        :class:`EnsembleFilterResult`."""
        cycles = self._cycles
        increments = tuple(float(cycle.update.log_evidence) for cycle in cycles)
        return EnsembleFilterResult(
            times=tuple(cycle.time for cycle in cycles),
            forecasts=tuple(cycle.forecast for cycle in cycles),
            analyses=tuple(cycle.analysis for cycle in cycles),
            log_evidence=float(sum(increments)),
            log_evidence_increments=increments,
        )


class EnsembleKalmanFilter(Filter):
    """The ensemble Kalman filter of an assimilation problem.

    The law of the state is an ensemble of *size* members. It is exact for
    no problem at a finite size; on a linear problem with Gaussian measures
    its expectation and covariance converge to the Kalman filter's as the
    size grows, with an error that falls as one over the square root of the
    size. It asks of the system only draws of the next state, and of an
    observation only its values, unless it localizes.

    The observations' data spaces need coordinates; the state space needs
    none.
    """

    def __init__(
        self,
        problem: AssimilationProblem,
        prior: ProbabilityMeasure,
        /,
        *,
        form: Form | None = None,
        size: int | None = None,
        inflation: float = 1.0,
        localization: Localization | None = None,
        solver: Any = None,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            problem: the system, its process uncertainty and its
                observations. The system may be deterministic, driven with
                a measure on its inputs, or a
                :class:`~pygeoinf.assimilation.kernels.StochasticSystem`;
                nothing need be linear or carry a derivative.
            prior: the law of the state at the start time: any measure
                that can be sampled, from which the members are drawn, or
                an :class:`EnsembleMeasure` of equally weighted members,
                which are taken as they are.
            form: how an analysis moves the members. Required, and with no
                default: ``"stochastic"``, perturbed observations, whose
                analysis covariance is the Kalman one in expectation; or
                ``"square_root"``, the ensemble transform, whose analysis
                has the Kalman expectation and covariance of its forecast
                ensemble exactly, and which takes no localization.
            size: the number of members, at least two. Required unless the
                prior is an ensemble, which sets it.
            inflation: the factor the anomalies of every forecast over an
                interval are multiplied by before its analysis: the
                ensemble's spread is scaled by it and its covariance by its
                square, the mean left where it is. One leaves the forecast
                alone. An observation at the start time is analyzed with
                the initial ensemble, which is not a forecast and is not
                inflated.
            localization: a taper of the forecast covariance, for the
                stochastic form with linear observations. None by default.
            solver: how ``S`` is inverted at each analysis: a
                :class:`~pygeoinf.numerics.solvers.LinearSolver`, or a
                callable taking the operator and returning one. ``S`` is
                assembled as a matrix on the data space, and the default is
                a Cholesky factorization of it. An ``S`` that is singular
                to rounding is refused at the analysis, whatever the
                solver.
            rng: the generator that seeds the run. One seed is spawned
                from it here and nothing is drawn from it afterwards; every
                draw of a run comes from a stream fixed by that seed and by
                what the draw is for. The seed depends on the seed the
                generator was made from and on how many times it has
                spawned, not on what has been drawn from it. With no
                generator the seed is taken from the operating system,
                once.
            n_jobs: workers for the loops over the members: their
                evolution over an interval, the observation of each, and
                the draws of the prior; and, with a localization, for its
                loop over the data. Serial by default; see
                :mod:`pygeoinf.parallel`. The answer does not depend on it.

        Raises:
            TypeError: if no form is given; if the prior is not a measure,
                or cannot be sampled; if the process uncertainty or an
                observation's error is a set; if an observation's data
                space has no coordinates; if the localization is not a
                :class:`Localization`, is asked of the square-root form, or
                is asked with an observation that is not linear.
            ValueError: if the form is neither of the two; if the size is
                missing, below two, or not that of an ensemble given as the
                prior; if the inflation is not a positive, finite number;
                if the prior or the localization is not on the state space;
                if the prior is an ensemble with weights;
                if the system has inputs and the problem no uncertainty for
                them, or one that cannot be sampled; or if an observation's
                error has no covariance operator or, for the stochastic
                form, cannot be sampled.
        """
        if form is None:
            raise TypeError(
                "An ensemble Kalman filter needs to be told how an analysis "
                f"moves its members, and there is no default. Pass form=: {_FORMS}."
            )
        if form not in ("stochastic", "square_root"):
            raise ValueError(f"form= is one of two: {_FORMS}; got {form!r}.")
        if not isinstance(prior, ProbabilityMeasure):
            raise TypeError(
                "The prior of an ensemble Kalman filter is a measure to draw "
                f"the members from; got a {type(prior).__name__}."
            )
        space = problem.state_space
        if prior.domain != space:
            raise ValueError(
                f"The prior lives on {prior.domain!r}, not on the state "
                f"space {space!r}."
            )
        if isinstance(prior, EnsembleMeasure):
            if prior.is_weighted:
                raise ValueError(
                    "The prior is a weighted ensemble, and an ensemble Kalman "
                    "filter's members are equally weighted: it forms their "
                    "moments and moves them as draws of one law. Give it "
                    "prior.resample(rng=...), equally weighted members that "
                    "stand for the same law."
                )
            if size is not None and int(size) != prior.size:
                raise ValueError(
                    f"The prior is an ensemble of {prior.size} members, and "
                    f"size={size!r} was asked for. Leave the size out, or "
                    "give a measure to draw that many from."
                )
            size = prior.size
        elif size is None:
            raise ValueError(
                "An ensemble Kalman filter needs the number of its members: "
                "pass size=. It is the knob that trades cost against "
                "sampling error, which falls as one over its square root."
            )
        elif not prior.can_sample:
            raise TypeError(
                f"The prior ({type(prior).__name__}) cannot be sampled, and "
                "the members of an ensemble are draws of it."
            )
        if int(size) != size or size < 2:
            raise ValueError(
                f"An ensemble has at least two members, a whole number of "
                f"them; got size={size!r}. One member has no covariance."
            )
        inflation = float(inflation)
        if not math.isfinite(inflation) or inflation <= 0.0:
            raise ValueError(
                f"The inflation is {inflation:g}; it is a positive factor on "
                "the anomalies, one for none."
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
        if localization is not None:
            if not isinstance(localization, Localization):
                raise TypeError(
                    "localization= takes a Localization; got a "
                    f"{type(localization).__name__}."
                )
            if form == "square_root":
                raise TypeError(
                    "The square-root form cannot honor a localization. Its "
                    "analysis recombines the forecast anomalies, which span "
                    "at most size - 1 directions, and a tapered covariance "
                    "has full rank: no recombination has the tapered "
                    "analysis covariance. Use form='stochastic', which "
                    "moves each member by the tapered Kalman operator; or "
                    "a larger ensemble with inflation and no taper."
                )
            if localization.state_space != space:
                raise ValueError(
                    f"The localization tapers covariances on "
                    f"{localization.state_space!r}, not on the state space "
                    f"{space!r}."
                )
        for index, forward_problem in enumerate(problem.forward_problems):
            require_coordinates(forward_problem.data_space)
            if localization is not None and not isinstance(
                forward_problem.forward_operator, LinearOperator
            ):
                raise TypeError(
                    f"Observation {index} is not linear "
                    f"({type(forward_problem.forward_operator).__name__}), "
                    "and a localization tapers the covariance of the state "
                    "before the adjoint of the observation is applied to "
                    "it, which an observation that is not linear does not "
                    "have. Without a localization the observation is used "
                    "through its values alone."
                )
            if not forward_problem.has_error:
                continue
            error = forward_problem.error
            if not isinstance(error, ProbabilityMeasure):
                raise TypeError(
                    f"Observation {index} carries a {type(error).__name__} "
                    "as its error; an ensemble Kalman filter needs a "
                    "measure, with a covariance. A set-valued error calls "
                    "for a set-valued answer."
                )
            if error.covariance is None:
                raise ValueError(
                    f"The error of observation {index} has no covariance "
                    "operator; the analysis adds one to the ensemble's."
                )
            if form == "stochastic" and not error.can_sample:
                raise ValueError(
                    f"The error of observation {index} cannot be sampled, "
                    "and the stochastic form perturbs each member's data "
                    "with a draw of it. Give it a sampler, or use "
                    "form='square_root', which draws nothing."
                )
        self._problem = problem
        self._prior = prior
        self._form = form
        self._size = int(size)
        self._inflation = inflation
        self._localization = localization
        self._solver = solver
        self._n_jobs = n_jobs
        self._seed = resolve_rng(rng).spawn(1)[0].bit_generator.seed_seq

    @property
    def problem(self) -> AssimilationProblem:
        """The system, its process uncertainty and its observations."""
        return self._problem

    @property
    def prior(self) -> ProbabilityMeasure:
        """The law of the state at the start time."""
        return self._prior

    @property
    def form(self) -> str:
        """How an analysis moves the members: ``"stochastic"`` or
        ``"square_root"``."""
        return self._form

    @property
    def size(self) -> int:
        """The number of members."""
        return self._size

    @property
    def inflation(self) -> float:
        """The factor on the anomalies of every forecast over an interval."""
        return self._inflation

    @property
    def localization(self) -> Localization | None:
        """The taper of the forecast covariance, or None."""
        return self._localization

    @property
    def solver(self) -> Any:
        """How ``S`` is inverted at each analysis, as given; None for the
        default."""
        return self._solver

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
        """The ensemble at the start time: the prior's own members, or one
        draw of it for each, each from a stream of its own."""
        prior = self._prior
        if isinstance(prior, EnsembleMeasure):
            return prior
        members = prior.samples(
            self._size, rng=self._stream(_START, 0), n_jobs=self._n_jobs
        )
        return EnsembleMeasure(self._problem.state_space, members)

    def _inflated(self, forecast: EnsembleMeasure, /) -> EnsembleMeasure:
        """A forecast with its anomalies multiplied by the inflation."""
        factor = self._inflation
        if factor == 1.0:
            return forecast
        space, mean = forecast.domain, forecast.expectation
        return EnsembleMeasure(
            space,
            [
                space.axpy(factor, anomaly, space.copy(mean))
                for anomaly in forecast.anomalies
            ],
        )

    def start(self) -> FilterState:
        """A new run of the filter, at the start time with no data.

        Returns:
            The state, holding the initial ensemble. Every run of one
            filter starts from the same ensemble and makes the same draws.
        """
        return _EnsembleState(self)

    def __repr__(self) -> str:
        return (
            f"EnsembleKalmanFilter({self._problem!r}, form={self._form!r}, "
            f"size={self._size})"
        )
