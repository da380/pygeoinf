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
second is ``P_f`` composed with the adjoint of ``H``, and the third is
``H P_f H* + R``, and no adjoint is taken to form either: the observation
is applied to the members, once to each, and that is all. An observation
that is not linear is used the same way, with the ensemble's own
cross-covariance standing for ``P_f H*``.

**The analysis is done in the data space**, as the Kalman filter's is, and
with nothing assembled there: ``S`` is an operator, inverted by a solver.
The solver is the one the observation carries in the problem, or failing
that the filter's ``solver=``, or failing that conjugate gradients.

* **Without a localization** ``S`` is the sample covariance of the data
  the members predict plus ``R``, an operator applied through the anomalies
  ``b_i`` at ``N`` inner products. The observation, linear or not, is used
  through its values alone: it is applied once to each member, and its
  adjoint is never taken. For a linear observation this is the analysis of
  the library's linear Gaussian inversion with the Gaussian of the members'
  mean and sample covariance as its prior, whose normal operator is this
  ``S``.
* **With a localization** the analysis is that inversion itself,
  :class:`~pygeoinf.inference.gaussian.LinearGaussianInversion` with the
  Gaussian of the members' mean and tapered covariance as its prior. ``S``
  is its normal operator, ``H P_f H* + R``, applied at one application each
  of ``H``, of its adjoint and of the tapered covariance, or formed as a
  matrix for a solver that factorizes, and ``K = P_f H* S^-1`` its Kalman
  operator. This is the one analysis of an
  ensemble that takes the adjoint of an observation, which a localization
  therefore needs the observation to have.

Without a localization the cross-covariance is of low rank,
``P_f H* = A B* / (N - 1)`` with ``A`` and ``B`` the maps from weights to the
combinations of the ``a_i`` and of the ``b_i`` they give, and the Kalman
operator is applied through it: the ``b_i`` are written on ``r`` vectors
``q_k`` of the data space that span them, ``r`` no more than the smaller of
the number of data and of the members less one, and ``K v`` is then a
combination of ``r`` vectors of the state space with the weights
``(S^-1 q_k, v)_D``.

The two forms differ in how the members are moved once ``K`` is in hand.

* The **stochastic** form gives every member its own perturbed data. With
  ``e_i`` a draw of the observation's error,
  ``x_i <- x_i + K (d - y_i - e_i)``. Each member is then a draw of the
  analysis the Kalman operator defines, and the ensemble's covariance is
  the Kalman one in expectation, with a sampling error of its own on top
  of the forecast's.
* The **square-root** form moves the mean and the anomalies separately and
  draws nothing. The mean is moved by ``K`` applied to the innovation, and
  the anomalies are recombined among themselves, ``a_i <- sum_k a_k T_ki``
  with ``T`` the symmetric square root of ``I - E``,
  ``E = B* S^-1 B / (N - 1)``. Given its forecast ensemble, the analysis
  ensemble then has exactly the expectation and the covariance of the
  Kalman analysis, ``(I - K H) P_f``. This is the ensemble transform
  filter, written with ``S^-1`` in place of the inverse of ``R`` so that it
  shares the data-space solve and asks for no inverse of ``R``. ``E`` has
  rank at most ``r`` and is never formed: its eigenpairs come from an ``r``
  by ``r`` matrix. And since ``E (I - E) = B* S^-1 R S^-1 B / (N - 1)``, an
  eigenvalue of ``I - E`` that is small is taken from the error and not as
  one less a number near one: it is accurate where the data are nearly
  exact, and zero where they are exact.

**What an analysis costs** is counted in solves with ``S``, each a number
of applications of it that the solver and the conditioning of ``S`` set:
``r`` of them, one for each ``q_k``, and one more for the evidence where it
is asked for. That is never more than the members less one, whatever the
number of data, and the observation itself is applied ``N`` times. The
vector operations beside the solves grow as ``N r``, and the small
matrices are ``r`` by ``N`` and ``r`` by ``r``: with fewer data than
members nothing is of the size of the members squared, and with at least
as many data as members those matrices are, as an ensemble transform's
are.

Under a localization the covariance has full rank, and each application of
the tapered covariance, those inside ``S`` included, is ``N`` applications
of the correlation, made one after another whatever ``n_jobs`` is. The
members are moved through the columns ``P_f H* q_k`` for a basis ``q_k`` of
the data space, one application of the tapered covariance for each datum,
or through the Kalman operator one member at a time, one for each member:
whichever applies it fewer times, the columns or the members shared among
the workers. With a solver that factorizes, the columns also give ``S``,
so that an analysis applies the tapered covariance once for each datum and
no more, ``N m`` applications of the correlation for ``m`` data, where the
members cost ``N (m + N)``, and every solve is a back-substitution. The
columns are one vector of the state for each datum, held while the members
are moved, and they save the share ``N / (m + N)`` of the applications: so
by default they are taken while the data are no more than four times the
members, where that share is at least a fifth and they hold about as much
as the ensemble, and the members are moved one at a time beyond. A solver
that iterates applies the tapered covariance in each of its iterations, as
part of ``S``, and by default makes as many solves as the data or as the
members, whichever are fewer. The filter's ``columns=`` forces either way.

**Data with no error are taken where the solver can invert** ``S``. With no
localization the ensemble's part of ``S`` has rank at most ``N - 1``, and
no more than the number of directions in which the members' predictions of
the data differ. An error whose covariance has full rank makes ``S``
invertible whatever the ensemble. Without one, an analysis can be made when
there are no more data than ``N - 1`` and the members predict them
independently, and every member of it then predicts the data exactly; with
more data, or an ensemble that does not tell them apart, ``S`` is singular.
A singular ``S`` is not looked for: nothing is assembled that would show
it, and what it does depends on the solver, as the notes of
:mod:`pygeoinf.assimilation` say. The vectors the solves are made for lie
within the span of the members' predictions, so where exact data are
consistent with a singular ``S``, as when the members do not tell two data
apart and the data agree, conjugate gradients solve it.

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
  to the stochastic form with linear observations. The square-root form
  cannot honor it: its
  analysis is a recombination of the forecast anomalies, which span at most
  ``N - 1`` directions, and the tapered covariance has full rank, so no
  recombination has the tapered analysis covariance. It refuses a
  localization, where it could have applied the taper to the Kalman
  operator alone and returned an ensemble that does not have the covariance
  it reports.

**The evidence is an estimate, computed when it is asked for.** Given
``evidence=``, each increment is the log density of an observation's data
under the Gaussian with the forecast ensemble's predicted mean and ``S``:
the Gaussian approximation of the forecast, from ``N`` members. It carries
the sampling error of both moments and, for a problem that is not linear
and Gaussian, the error of the approximation; it is not the evidence of the
record. It is returned as an
:class:`~pygeoinf.numerics.randomized.Estimate`, whose standard error is
that of the log-determinant of ``S`` where it was estimated and zero where
it was exact, and says nothing of the ensemble's sampling error. A
log-determinant that is estimated draws from a stream fixed by the filter's
seed and by the observation's place in the record, as every other draw of
a run does.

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
    CoordinateSpace,
    HilbertModule,
    HilbertSpace,
    resolve_rng,
)
from ..inference.gaussian import LinearGaussianInversion
from ..inference.problem import ForwardProblem, LinearForwardProblem
from ..numerics.randomized import Estimate
from ..numerics.solvers import DirectSolver, LinearSolver, ModelSpace, resolve_solver
from ..parallel import parallel_map
from ..probability.absolutely_continuous import combine_log_normalizer
from ..probability.base import ProbabilityMeasure
from ..probability.gaussian import GaussianMeasure
from ..sampling.population import systematic
from ..symmetric_space.base import SymmetricSpace
from ..traits import Traits
from .covariance import (
    _combinations,
    _evidence_at,
    _evidence_options,
    _evidence_seed,
    _fast,
    _is_finite,
    _total,
)
from .kalman import (
    Filter,
    FilterResult,
    FilterState,
    _evidence_text,
    _observation_solver,
    _require_errors_for_evidence,
)
from .problem import AssimilationProblem, _require_solver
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
#: At or above this share, what the analysis leaves is taken from the
#: observation's error, and below it as one less the share.
_MOSTLY = 0.5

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
                here, and weights that are already, to the rounding of
                their sum, are kept to the last digit. Minus infinity is a
                member of no weight. Equal weights when omitted.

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
            # Weights that sum to one to the rounding of their sum are kept
            # as they are, so that normalizing is idempotent and a measure
            # built from another's weights carries them to the last digit.
            if abs(total) > len(given) * np.finfo(float).eps:
                given = given - total
            self._log_weights = given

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
        application, to one vector or to a block of them, is a product with
        it.
        """
        domain = self._domain
        scaled = [
            domain.scale(float(scale), anomaly)
            for scale, anomaly in zip(np.sqrt(self._shares), self.anomalies)
        ]
        return LinearOperator.from_vectors(domain, scaled)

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
        chosen = systematic(self.weights, rng=resolve_rng(rng))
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
    whenever ``C`` is, in any metric. A filter gives it to the linear
    Gaussian inversion of an observation as the covariance of its prior, so
    that the tapered ``P_f H*`` and the tapered ``H P_f H*`` are the
    inversion's own, applied, and assembled only for a solver that
    factorizes. Any linear observation is taken, an average or an integral
    as much as a point value, and no location is asked of a datum. One
    application costs ``N`` of ``C``. With a solver that factorizes an
    analysis makes one for each datum and no more, ``N m`` applications of
    ``C`` for ``m`` data, while the data are no more than four times the
    members: they give the matrix of ``H P_f H*`` and move the members.
    Beyond that it makes one more for each member, ``N (m + N)``, and holds
    no vector for each datum. With one that iterates it makes one for each
    iteration of each of its solves, which are as many as the data or the
    members, whichever are fewer, and as many again to move the members.
    The filter's ``columns=`` sets the way.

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


def _pairings(
    space: HilbertSpace, first: Sequence[Any], second: Sequence[Any], /
) -> np.ndarray:
    """The matrix of the inner products of each of some vectors with each
    of some others."""
    if _fast(space):
        return space.components_of(first).T @ space.apply_gram_to_columns(
            space.components_of(second)
        )
    return np.array(
        [[space.inner_product(u, v) for v in second] for u in first], dtype=float
    )


def _sample_covariance(
    space: HilbertSpace, anomalies: Sequence[Any], /
) -> LinearOperator:
    """``1/(N-1) sum_i b_i (b_i, .)``, the sample covariance of vectors with
    the given anomalies, applied through them and never assembled."""
    weight = 1.0 / (len(anomalies) - 1)
    if _fast(space):
        columns = space.components_of(anomalies)
        lowered = space.apply_gram_to_columns(columns)

        def value(vector: Any) -> Any:
            return space.from_components(
                weight * (columns @ (lowered.T @ space.to_components(vector)))
            )

    else:

        def value(vector: Any) -> Any:
            image = space.zero()
            for anomaly in anomalies:
                share = weight * float(space.inner_product(anomaly, vector))
                image = space.axpy(share, anomaly, image)
            return image

    return LinearOperator.self_adjoint(space, value, traits=_COVARIANCE)


def _frame(
    space: HilbertSpace, spread: Sequence[Any], /
) -> tuple[list[Any], np.ndarray]:
    """Vectors ``q_k`` of a data space and a matrix ``T`` with each of the
    anomalies given equal to ``sum_k T[k, i] q_k``, the ``q_k`` within the
    span of the anomalies and as few as span it: no more than the smaller
    of the dimension of the space and the number of anomalies less one.

    The anomalies sum to zero, so all but the last of them span them all,
    and ``T`` is then the identity beside a column of minus ones. Where the
    space has coordinates and fewer dimensions than that, the ``q_k`` are
    instead the left singular vectors of the anomalies' components, each
    component first scaled to the size the anomalies have along it, so that
    data in units far apart are framed as well as any; ``T`` holds the
    singular values times the right singular vectors, and a singular value
    that is rounding beside the largest is dropped with its vector.

    Either way every ``q_k`` is a combination of the anomalies. With no
    error on the data the ensemble's ``S`` has no range beyond their span,
    and a solve with it for a vector outside that span has no solution:
    a frame of the space's basis vectors would ask for one wherever the
    members do not tell the data apart.
    """
    count = len(spread)
    if isinstance(space, CoordinateSpace) and space.dim < count - 1:
        components = space.components_of(spread)
        sizes = np.sqrt(np.mean(components**2, axis=1))
        sizes[~(sizes > 0.0)] = 1.0
        left, singular, right = np.linalg.svd(
            components / sizes[:, None], full_matrices=False
        )
        floor = np.finfo(float).eps * max(components.shape) * float(singular[0])
        kept = singular > floor
        frame = space.vectors_from(sizes[:, None] * left[:, kept])
        return list(frame), singular[kept, None] * right[kept]
    weights = np.hstack([np.identity(count - 1), -np.ones((count - 1, 1))])
    return list(spread[:-1]), weights


def _basis(
    space: CoordinateSpace, spread: Sequence[Any], /
) -> tuple[list[Any], list[Any]]:
    """The basis vectors of a data space, each scaled to the size some
    anomalies have along it, and the vectors dual to them: ``(q^k, q_l)`` is
    one for ``k == l`` and zero otherwise, so that the coefficient of
    ``q_k`` in a vector ``y`` is ``(q^k, y)``."""
    components = space.components_of(spread)
    sizes = np.sqrt(np.mean(components**2, axis=1))
    sizes[~(sizes > 0.0)] = 1.0
    frame, dual = [], []
    for index, size in enumerate(sizes):
        unit = np.zeros(space.dim)
        unit[index] = 1.0
        frame.append(space.from_components(float(size) * unit))
        dual.append(space.from_components(space.solve_gram(unit) / float(size)))
    return frame, dual


#: By default a localized analysis with a solver that factorizes holds its
#: columns, one vector of the state for each datum, while the data are no
#: more than this many times the members; see :func:`_by_columns`.
_COLUMNS_PER_MEMBER = 4


def _by_columns(
    data_space: HilbertSpace,
    solver: LinearSolver,
    size: int,
    columns: bool | None,
    /,
) -> bool:
    """Whether a localized analysis of *size* members is made through the
    columns ``g_k = P_f H* q_k``, one for each basis vector ``q_k`` of the
    data space, rather than through the inversion's Kalman operator applied
    to each member: as *columns* says, where it is True or False, and
    otherwise as follows.

    With ``m`` data and ``N`` members, the columns cost ``m`` applications
    of the tapered covariance and the members ``N``, besides what the
    solves with ``S`` cost. A solver that factorizes forms ``S`` as a
    matrix, and the columns give it at no further application: ``m``
    against ``m + N``, the matrix probed at one application a datum before
    each member is moved at one more. The columns save the share
    ``N / (m + N)`` of the applications, and are ``m`` vectors of the state
    held beside the ensemble's ``N``. They are taken while ``m`` is no more
    than four times ``N`` (:data:`_COLUMNS_PER_MEMBER`, the default), where
    the share saved is at least a fifth and the vectors held are of the
    order of the ensemble's own; beyond that the saving is small and the
    vectors held grow with the data, and the members are moved through the
    Kalman operator.

    Any other solver applies ``S``, and with it the tapered covariance,
    once in each of its ``k`` iterations, and the columns take ``m`` solves
    where the members take ``N``: ``m (1 + k)`` against ``N (1 + k)``, and
    the fewer is taken. A tie goes to the members, which hold no vectors
    beyond themselves. A data space without coordinates has no basis to
    form columns on.
    """
    if columns is not None:
        return columns
    if not isinstance(data_space, CoordinateSpace):
        return False
    count = data_space.dim
    if isinstance(solver, DirectSolver):
        return count <= _COLUMNS_PER_MEMBER * size
    # The iterations of a solve, k, multiply both counts alike.
    through_columns, through_members = count, size
    return through_columns < through_members


def _from_columns(
    data_space: CoordinateSpace,
    images: Sequence[Any],
    dual: Sequence[Any],
    error: GaussianMeasure | None,
    /,
    *,
    n_jobs: int | None,
) -> LinearOperator:
    """``S = H P_f H* + R`` as a matrix, from the images ``H g_k`` of the
    columns ``g_k = P_f H* q_k`` and the vectors ``q^k`` dual to the
    ``q_k``.

    Every vector of the data space is ``v = sum_k (q^k, v) q_k``, so
    ``H P_f H* v = sum_k (q^k, v) H g_k``: the matrix of components of
    ``H P_f H*`` is ``Y L^T``, with ``Y`` the components of the ``H g_k``
    and ``L`` the Gram matrix applied to the components of the ``q^k``. The
    Galerkin form of that, the Gram matrix applied once more, has the
    error's Galerkin matrix added, and is what the operator holds: a direct
    solver reads it, and so does a dense log-determinant, with no
    application of either operator.
    """
    lowered = data_space.apply_gram_to_columns(data_space.components_of(dual))
    covariance = data_space.components_of(images) @ lowered.T
    matrix = data_space.apply_gram_to_columns(covariance)
    if error is not None:
        matrix = matrix + error.covariance.matrix(form="galerkin", n_jobs=n_jobs)
    return LinearOperator.from_matrix(
        data_space, data_space, matrix, form="galerkin", traits=_DEFINITE
    )


def _combined(
    space: HilbertSpace, vectors: Sequence[Any], weights: np.ndarray, /
) -> list[Any]:
    """The vectors ``sum_i weights[i, j] v_i``, one for each column, as
    :func:`_combinations` gives them, but on a space whose arithmetic runs
    on component arrays a block of the ``v_i`` at a time, each block no
    larger than the result: so that the components of many vectors, as
    many as the data, are never copied all at once beside the vectors."""
    count = weights.shape[1]
    if not (_fast(space) and vectors and count):
        return _combinations(space, vectors, weights)
    total = np.zeros((space.dim, count))
    for start in range(0, len(vectors), count):
        block = space.components_of(vectors[start : start + count])
        total += block @ weights[start : start + count]
    return space.vectors_from(total)


class _EnsembleUpdate:
    """One analysis of an ensemble, in the data space, where nothing is
    assembled unless a solver that factorizes asks for the matrix of ``S``.

    With ``a_i`` the anomalies of the members, ``b_i`` those of the data
    they predict, ``S`` the innovation covariance and ``K`` the Kalman
    operator:

    * **without a localization** ``S`` is the sample covariance of the
      predicted data plus the error's, applied through the ``b_i`` and
      inverted by the solver given. The observation is applied once to each
      member and its adjoint is not taken, whether it is linear or not;
    * **with a localization** ``S`` is the normal operator of the linear
      Gaussian inversion whose prior is the Gaussian of the ensemble's mean
      and tapered covariance. A solver that factorizes is given its matrix,
      formed from the columns below; any other inverts the operator.

    **The Kalman operator is applied through a frame.** The cross-covariance
    of the ensemble is ``P_f H* = A B* / (N - 1)``, with ``A`` and ``B`` the
    maps from weights to the combinations of the ``a_i`` and of the ``b_i``
    they give. The ``b_i`` are written on a frame of ``r`` vectors ``q_k``
    of the data space within their span, ``b_i = sum_k T_ki q_k``, with
    ``r`` no more than the smaller of the number of data and of the members
    less one (:func:`_frame`), and then

    .. code-block:: text

        K v = sum_k g_k (w_k, v),     w_k = S^-1 q_k,
              g_k = 1/(N-1) sum_i T_ki a_i,

    at ``r`` solves, whatever the number of data, and vector operations that
    grow as ``N r``. For a linear observation this is the Kalman operator
    ``P_f H* S^-1`` of the inversion with the ensemble's Gaussian as its
    prior.

    **With a localization** the tapered covariance is of full rank and has
    no such factors. The Kalman operator is applied in one of two ways, as
    *columns* says, or chosen by :func:`_by_columns` where it is None.
    Through the **columns**, the same sum over the
    basis ``q_k`` of the data space, with ``g_k = P_f H* q_k`` and
    ``w_k = S^-1 q^k``, the ``q^k`` dual to the ``q_k``: one application of
    the tapered covariance and one solve for each datum, the columns made
    in parallel and held, one vector of the state space for each datum,
    while the members are moved. Or through the **members**: the
    inversion's Kalman operator applied to one vector at a time, at one of
    each for each member. A data space with no coordinates has no basis,
    and only the second is open to it.

    A solver that factorizes needs the matrix of ``S``, and the columns
    give it with no further application of the tapered covariance:
    ``H P_f H* v = sum_k (q^k, v) H g_k`` (:func:`_from_columns`), with the
    error's matrix added. With ``m`` data and ``N`` members an analysis then
    applies the tapered covariance ``m`` times, ``N m`` applications of the
    correlation, where probing the normal operator for the matrix would
    cost ``m`` applications of its own and moving each member through the
    Kalman operator ``N`` more. The columns are chosen while ``m`` is no
    more than ``4 N``, by default: they are ``m`` vectors of the state held
    beside the ensemble's ``N``, and save the share ``N / (m + N)`` of the
    applications, which beyond that is small while the vectors held grow
    with the data. The image
    of each column under ``H`` is taken in the job that made it. The
    solves for the ``q^k`` are one block back-substitution, the evidence's
    is one more, and the evidence's log-determinant is read from the
    matrix. A solver that iterates applies ``S``, and with it the tapered
    covariance, once in each of its iterations, as many for a solve in
    either way; so by default the analysis makes the fewer solves: through
    the columns with fewer data than members, and through the members
    otherwise. Forced through the columns, it solves once for each datum
    with ``S`` applied as the inversion's normal operator. The columns are
    made by the filter's workers or, where it has none, by a
    factorization's own, and combined a block at a time
    (:func:`_combined`), so that they are not copied all at once.

    **What it keeps.** ``analysis``, the ensemble after it;
    ``innovation``; ``perturbations``, the stochastic form's draws of the
    error; ``log_evidence``, or None; and ``normal``, ``S`` as an operator:
    the sample covariance of the predictions plus the error's without a
    localization, and with one the inversion's normal operator. Where a
    factorization inverts the matrix formed from the columns, ``normal`` is
    still that normal operator, which the matrix equals to rounding, and
    not the operator inverted.

    The stochastic form applies ``K`` to each member's perturbed innovation.
    The square-root form applies it to the innovation of the mean and
    recombines the anomalies by the symmetric root of ``I - E``, with
    ``E = B* S^-1 B / (N - 1) = T^T C T / (N - 1)`` and ``C`` the ``r`` by
    ``r`` matrix of the ``(q_k, w_l)``: of rank at most ``r``, its
    eigenvalues the share of the ensemble's variance the analysis removes
    along each of its eigenvectors ``u_k``. They are found from an ``r`` by
    ``r`` matrix, through the triangular factor of ``T^T``, an ``N`` by
    ``r`` matrix: of the size of the members squared only where the data
    are at least as many as the members. What is left along ``u_k``,
    ``w_k``, is one less the share. Where the share is most of the variance
    it is taken instead from ``E (I - E)``, which is ``T^T F T / (N - 1)``
    with ``F`` the matrix of the ``(w_k, R w_l)``: from the error, which
    keeps it accurate where the data are nearly exact and makes it zero
    where they are exact. Directions whose shares are all nearly one have
    shares equal to rounding, and ``E`` does not tell them apart as well as
    what is left of them needs, so ``I - E`` is formed on their span as one
    small matrix and its own eigenvectors are the ``u_k`` there. The root
    is ``I + sum_k (sqrt(w_k) - 1) u_k u_k^T``.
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
        columns: bool | None,
        evidence: dict[str, Any] | None,
        rng: Generator,
        n_jobs: int | None,
    ) -> None:
        """
        Raises:
            ValueError: if the data, or the data a member predicts, are not
                finite.
        """
        space = forecast.domain
        observe = forward_problem.forward_operator
        data_space = observe.codomain
        members, anomalies = forecast.members, forecast.anomalies
        size = len(members)
        if not _is_finite(data_space, data):
            raise ValueError(
                "The data of the observation are not finite: a NaN or an "
                "infinity among them. An analysis conditions on numbers."
            )
        predicted = parallel_map(observe, members, n_jobs=n_jobs)
        bad = sum(not _is_finite(data_space, value) for value in predicted)
        if bad:
            raise ValueError(
                f"The data predicted from {bad} of {size} members are not "
                "finite: the forecast, or what the observation makes of it, "
                "has overflowed or is not a number."
            )
        error = forward_problem.error_measure if forward_problem.has_error else None
        center = data_space.sample_expectation(predicted)
        spread = [data_space.subtract(value, center) for value in predicted]
        expected = center
        if error is not None:
            expected = data_space.add(center, error.expectation)
        innovation = data_space.subtract(data, expected)

        self.forecast = forecast
        self.innovation = innovation
        self.perturbations: tuple = ()
        self.log_evidence: Estimate | None = None

        inversion: LinearGaussianInversion | None = None
        if localization is not None:
            # The inversion of the observation with the tapered Gaussian as
            # its prior: S is its normal operator, H P_f H* + R, and the
            # one place an ensemble analysis takes an adjoint.
            gaussian = GaussianMeasure(
                space,
                expectation=forecast.expectation,
                covariance=localization.covariance(anomalies),
                unsafe=True,
            )
            problem = forward_problem
            if not isinstance(problem, LinearForwardProblem):
                problem = LinearForwardProblem(observe, error=error)
            inversion = LinearGaussianInversion(problem, gaussian, solver=solver)
            normal: LinearOperator = inversion.normal_operator
            inverse = inversion.inverse_normal_operator
        else:
            # S from the data the members predict, and nothing else: for a
            # linear observation it is H P_f H* + R, with no adjoint taken.
            normal = _sample_covariance(data_space, spread)
            if error is not None:
                normal = normal + error.covariance
            normal = normal.with_traits(_DEFINITE)
            inverse = resolve_solver(solver, normal)(normal)
        self.normal = normal

        by_columns = inversion is not None and _by_columns(
            data_space, inversion.solver, size, columns
        )
        factorized = by_columns and isinstance(inversion.solver, DirectSolver)
        if by_columns:
            # The Kalman operator through the basis of the data space,
            # K v = sum_k g_k (w_k, v) with g_k = P_f H* q_k and
            # w_k = S^-1 q^k, the q^k dual to the q_k: one application of
            # the tapered covariance for each datum, the columns made in
            # parallel, and one solve. A factorization's own workers make
            # them where the filter is given none.
            frame, dual = _basis(data_space, spread)
            tapered = gaussian.covariance
            workers = n_jobs
            if workers is None and factorized:
                workers = inversion.solver.n_jobs

            def column(vector: Any) -> tuple[Any, Any]:
                # With a factorization the column's image under H is taken
                # in the same job, so the column does not travel again.
                made = tapered(observe.adjoint(vector))
                return made, (observe(made) if factorized else None)

            pairs = parallel_map(column, frame, n_jobs=workers)
            cross = [vector for vector, _ in pairs]
            images = [image for _, image in pairs]
            del pairs
            if factorized:
                # S from the same columns, sum_k (q^k, .) H g_k plus R, for
                # the solver to factorize in place of the normal operator,
                # whose matrix would cost one more application of the
                # tapered covariance for each datum. Every solve, the
                # evidence's among them, is then a back-substitution.
                normal = _from_columns(data_space, images, dual, error, n_jobs=workers)
                inverse = inversion.solver(normal)

        if evidence is not None:
            if inversion is not None and not factorized:
                self.log_evidence = inversion.log_evidence(data, **evidence)
            else:
                from ..numerics.functional_calculus import log_determinant

                misfit = float(
                    data_space.inner_product(innovation, inverse(innovation))
                )
                constant = misfit + data_space.dim * math.log(2.0 * math.pi)
                volume = log_determinant(normal, **evidence)
                self.log_evidence = combine_log_normalizer(
                    [(-0.5, constant), (-0.5, volume)]
                )

        if by_columns:
            # A solver that holds the inverse's matrix, a factorization,
            # solves for every q^k at once; any other solves one at a time.
            held = inverse.known_matrix(form="components")
            if held is not None:
                solved = data_space.vectors_from(held @ data_space.components_of(dual))
            else:
                solved = parallel_map(inverse, dual, n_jobs=n_jobs)

            def moves(vectors: Sequence[Any]) -> list[Any]:
                return _combined(space, cross, _pairings(data_space, solved, vectors))

        elif inversion is not None:
            # The inversion's Kalman operator, one vector at a time: at one
            # application of the tapered covariance and one solve for each
            # member, where a solver that iterates would cost as much for
            # each datum, the columns would hold more than four vectors of
            # the state for each member, the data space has no basis for
            # them, or the caller asks for it. A block of them through a
            # covariance held as members would be a matrix of the members
            # by the members.
            kalman = inversion.kalman_operator

            def moves(vectors: Sequence[Any]) -> list[Any]:
                return parallel_map(kalman, vectors, n_jobs=n_jobs)

        else:
            frame, weights = _frame(data_space, spread)
            solved = parallel_map(inverse, frame, n_jobs=n_jobs)
            cross = (
                _combinations(space, anomalies, weights.T / (size - 1)) if frame else []
            )

            def moves(vectors: Sequence[Any]) -> list[Any]:
                # Members that all predict the same data have no frame: the
                # ensemble sees nothing the data could move.
                if not frame:
                    return [space.zero() for _ in vectors]
                return _combinations(
                    space, cross, _pairings(data_space, solved, vectors)
                )

        if form == "stochastic":
            draws = [data_space.zero() for _ in members]
            if error is not None:
                draws = parallel_map(
                    lambda stream: error.sample(rng=stream),
                    rng.spawn(size),
                    n_jobs=n_jobs,
                )
                self.perturbations = tuple(draws)
            departures = [
                data_space.subtract(data_space.subtract(data, value), draw)
                for value, draw in zip(predicted, draws)
            ]
            moved = [
                space.add(member, change)
                for member, change in zip(members, moves(departures))
            ]
        else:
            # The mean by the Kalman operator on the innovation; the
            # anomalies by the symmetric root of I - E, through the
            # eigenpairs of E that are not zero. Every anomaly of the data
            # sums to zero over the members, so each eigenvector of E with
            # a share does, and the recombined anomalies still sum to zero.
            mean = space.add(forecast.expectation, moves([innovation])[0])
            moved = [space.add(mean, anomaly) for anomaly in anomalies]
            # E = T^T C T / (N - 1) = V (U C U^T) V^T / (N - 1), with
            # T^T = V U, V of orthonormal columns and U triangular: an r by
            # r problem.
            basis, triangle = np.linalg.qr(weights.T)
            shares = np.zeros((0, 0))
            if frame:
                shares = triangle @ _pairings(data_space, frame, solved) @ triangle.T
            taken, vectors = np.linalg.eigh(0.5 * (shares + shares.T) / (size - 1))
            left = 1.0 - taken
            mostly = taken >= _MOSTLY
            if error is not None and frame and np.any(mostly):
                noisy = parallel_map(error.covariance, solved, n_jobs=n_jobs)
                products = triangle @ _pairings(data_space, solved, noisy) @ triangle.T
                products = 0.5 * (products + products.T) / (size - 1)
                # I - E on the span of those directions, from E (I - E):
                # for an eigenvector u of E with share t, u^T E (I - E) u
                # is t (1 - t). Shares that are all nearly one are equal to
                # rounding, and E does not tell their directions apart to
                # the accuracy that what is left of them needs: so the
                # whole block is formed, and its own eigenvectors taken.
                rotated = vectors[:, mostly]
                scales = 1.0 / np.sqrt(taken[mostly])
                block = scales[:, None] * (rotated.T @ products @ rotated) * scales
                remaining, turn = np.linalg.eigh(0.5 * (block + block.T))
                vectors[:, mostly] = rotated @ turn
                left[mostly] = remaining
            else:
                left[mostly] = 0.0
            moving = taken > _NEGLIGIBLE
            if np.any(moving):
                directions = basis @ vectors[:, moving]
                change = np.sqrt(np.clip(left[moving], 0.0, 1.0)) - 1.0
                turned = _combinations(space, anomalies, directions)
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

    **The log evidence is an estimate, and None unless the filter was given
    ``evidence=``.** Each of *log_evidence_increments* is the log density of
    an observation's data under the Gaussian approximation of the forecast
    ensemble: the Gaussian whose mean is the mean of the data the members
    predict, plus the expectation of the observation's error, and whose
    covariance is the ``S`` of the analysis, the sample covariance of those
    predictions, tapered if the filter localizes, plus the error's. It has
    the sampling error of an ensemble of that size and, on a problem that is
    not linear and Gaussian, the error of the Gaussian approximation as
    well. It is not the evidence of the record, and inflation and
    localization change it: it is the evidence of the model the filter
    analyzed with. The standard error of each
    :class:`~pygeoinf.numerics.randomized.Estimate` is that of the
    log-determinant of ``S`` alone, zero where it was taken from a matrix;
    none of the above is in it.
    """

    def __repr__(self) -> str:
        return (
            f"EnsembleFilterResult({len(self.times)} observation times, "
            f"{_evidence_text(self.log_evidence, name='log evidence estimate')})"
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

    def _increments(self) -> tuple[Estimate, ...] | None:
        """The estimate of the log density of each observation's data, or
        None where the filter computes no evidence."""
        if self._filter._evidence is None:
            return None
        return tuple(cycle.update.log_evidence for cycle in self._cycles)

    @property
    def log_evidence(self) -> Estimate | None:
        """The estimate of the log density of the data assimilated so far,
        from the Gaussian approximation of each forecast ensemble; None
        unless the filter was given ``evidence=``."""
        return _total(self._increments())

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
        form, and where the filter computes the evidence the estimate of
        the log density of the data is added to it.

        Args:
            data: the data of the next observation in the problem's
                sequence, a vector of its data space.

        Returns:
            The analysis ensemble at that time.

        Raises:
            ValueError: if every observation has been assimilated; or if
                the data, or the data a member predicts, are not finite.
            ConvergenceError: from the solver, or whatever else it raises,
                where it cannot solve with ``S``: a singular ``S``, as when
                exact data outnumber the members less one, is not looked
                for.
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
            solver=_observation_solver(problem, index, ensemble.solver),
            columns=ensemble.columns,
            evidence=_evidence_at(ensemble._evidence, ensemble._evidence_seed, index),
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
        increments = self._increments()
        return EnsembleFilterResult(
            times=tuple(cycle.time for cycle in cycles),
            forecasts=tuple(cycle.forecast for cycle in cycles),
            analyses=tuple(cycle.analysis for cycle in cycles),
            log_evidence=_total(increments),
            log_evidence_increments=increments,
        )


class EnsembleKalmanFilter(Filter):
    """The ensemble Kalman filter of an assimilation problem.

    The law of the state is an ensemble of *size* members. It is exact for
    no problem at a finite size; on a linear problem with Gaussian measures
    its expectation and covariance converge to the Kalman filter's as the
    size grows, with an error that falls as one over the square root of the
    size. It asks of the system only draws of the next state, and of an
    observation only its values, unless the observation is linear: its
    analysis is then a linear Gaussian inversion, which applies the adjoint
    as well.

    Neither the state space nor a data space needs coordinates, unless a
    solver does.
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
        columns: bool | None = None,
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
            solver: how ``S`` is inverted at the analysis of every
                observation that carries no solver of its own
                (:attr:`~pygeoinf.assimilation.problem.AssimilationProblem.solvers`):
                a :class:`~pygeoinf.numerics.solvers.LinearSolver`, or a
                callable that is handed ``S`` and returns one: the operator
                made of the predicted data's sample covariance and the
                error's, or under a localization the normal operator of the
                inversion. Where a localized analysis moves the members
                through columns (*columns*), a solver that factorizes is
                given the matrix of that operator, formed from the columns,
                and not the operator itself, and its own ``n_jobs`` makes
                the columns where the filter is given none. None, the
                default, is conjugate gradients, with
                nothing assembled. ``ModelSpace(...)`` is refused: an
                ensemble's covariance has rank below its size, and no
                inverse. An ``S`` that is singular, or nearly, is not
                looked for, and what it does depends on the solver: see the
                notes of :mod:`pygeoinf.assimilation`.
            columns: how a localized analysis moves the members. True:
                through the columns ``P_f H* q_k`` for the basis ``q_k`` of
                the data space, one application of the tapered covariance
                for each datum, the columns held, one vector of the state
                for each datum, while the members are moved. False: through
                the inversion's Kalman operator, one member at a time, at
                one application and one solve for each member, holding
                nothing more. None, the default, chooses: with a solver that
                factorizes, the columns while the data are no more than four
                times the members, where they save at least a fifth of the
                applications and hold about as much as the ensemble, and
                the members beyond; with one that iterates, whichever makes
                fewer solves, each solve applying the tapered covariance
                once an iteration. Forcing the columns with a solver that
                iterates solves once for each datum. Only for a filter with
                a localization.
            evidence: whether the evidence estimate is computed, and how.
                None or False, the default: it is not, and the result's
                ``log_evidence`` and ``log_evidence_increments`` are None.
                True: with the library's defaults. A mapping: the keyword
                arguments of
                :func:`~pygeoinf.numerics.functional_calculus.log_determinant`,
                which are those of
                :meth:`~pygeoinf.inference.gaussian.LinearGaussianInversion.log_evidence`.
                A generator given in it as ``rng`` is read for a seed when
                the filter is built, in place of the filter's own, and is
                never drawn from.
            rng: the generator that seeds the run. One seed is spawned
                from it here and nothing is drawn from it afterwards; every
                draw of a run comes from a stream fixed by that seed and by
                what the draw is for. The seed depends on the seed the
                generator was made from and on how many times it has
                spawned, not on what has been drawn from it. With no
                generator the seed is taken from the operating system,
                once.
            n_jobs: workers for the loops over the members: their
                evolution over an interval, the observation of each, the
                draws of the prior and of each member's perturbed data; for
                the solves of an analysis, as many as the data or as the
                members less one, whichever are fewer; and under a
                localization for the applications of the tapered
                covariance, one for each datum or for each member, a
                factorization solving for the columns all at once. The
                applications of a correlation that one application of a
                tapered covariance makes are made one after another. Serial
                by default, except that a solver that factorizes makes the
                columns of a localized analysis with its own ``n_jobs`` when
                none is given here; see :mod:`pygeoinf.parallel`. The answer
                does not depend on it.

        Raises:
            TypeError: if no form is given; if the prior is not a measure,
                or cannot be sampled; if the process uncertainty or an
                observation's error is a set; if the localization is not a
                :class:`Localization`, is asked of the square-root form, or
                is asked with an observation that is not linear; if a
                solver, the filter's or an observation's, is a
                ``ModelSpace``, a class, or not a solver at all; if
                *columns* is not None, True or False, is given without a
                localization, or is True for an observation whose data
                space has no coordinates; or if *evidence* is not one of
                the kinds above.
            ValueError: if the form is neither of the two; if the size is
                missing, below two, or not that of an ensemble given as the
                prior; if the inflation is not a positive, finite number;
                if the prior or the localization is not on the state space;
                if the prior is an ensemble with weights;
                if the system has inputs and the problem no uncertainty for
                them, or one that cannot be sampled; if an observation's
                error has no covariance operator or, for the stochastic
                form, cannot be sampled; or if an evidence is asked for and
                an observation has no error.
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
        if columns is not None:
            if not isinstance(columns, bool):
                raise TypeError(
                    "columns= is True, False or None, to move a localized "
                    "analysis's members through the columns of the data "
                    "space's basis, through the Kalman operator one member "
                    f"at a time, or to choose; got {columns!r}."
                )
            if localization is None:
                raise TypeError(
                    "columns= chooses how a localized analysis moves the "
                    "members, and this filter has no localization. Leave "
                    "columns= out, or give localization=."
                )
        for index, forward_problem in enumerate(problem.forward_problems):
            data_space = forward_problem.forward_operator.codomain
            if columns is True and not isinstance(data_space, CoordinateSpace):
                raise TypeError(
                    f"Observation {index} has data in a space with no "
                    f"coordinates ({type(data_space).__name__}), and "
                    "columns=True forms one column for each vector of a "
                    "basis of it. Leave columns= out, or pass False: the "
                    "members are then moved through the Kalman operator."
                )
            if isinstance(_observation_solver(problem, index, solver), ModelSpace):
                raise TypeError(
                    f"The analysis of observation {index} is given a "
                    "ModelSpace(...) solver, which solves on the state "
                    "space with the inverse of the forecast covariance. An "
                    "ensemble's covariance has rank below its size and no "
                    "inverse. Give the solver without the wrapper: the "
                    "analysis is then solved in the data space."
                )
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
        self._columns = columns
        self._evidence = _evidence_options(evidence)
        _require_errors_for_evidence(problem, self._evidence)
        _require_solver("The filter's solver=", solver)
        self._n_jobs = n_jobs
        self._seed = resolve_rng(rng).spawn(1)[0].bit_generator.seed_seq
        self._evidence_seed = _evidence_seed(self._evidence, self._seed)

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
        """How the analysis of an observation that carries no solver of its
        own is solved, as given; None for the default."""
        return self._solver

    @property
    def columns(self) -> bool | None:
        """How a localized analysis moves the members, as given: True
        through the columns of the data space's basis, False one member at
        a time, None to choose."""
        return self._columns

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
