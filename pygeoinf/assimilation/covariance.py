r"""
How a Kalman filter holds its covariance.

A filter alternates two steps. With ``Phi`` the propagator over an interval,
``Q`` the covariance of what the forcing adds over it, ``H`` an observation
and ``R`` the covariance of its error,

.. code-block:: text

    forecast   P_f = Phi P_a Phi* + Q
    analysis   P_a = (I - K H) P_f,       K = P_f H* S^-1,   S = H P_f H* + R

**The analysis is the library's linear Gaussian inversion.** The forecast is
the prior, the observation the forward problem, and
:class:`~pygeoinf.inference.gaussian.LinearGaussianInversion` gives the
Kalman operator ``K``, the normal operator ``S`` and its inverse, and the
posterior. Nothing is assembled on the data space: ``S`` is an operator,
applied at one application each of ``H``, of its adjoint and of ``P_f``, and
inverted by a solver, conjugate gradients unless another is given. The cost
of an analysis is therefore counted in **solves**, each a number of
applications of ``S`` that the solver and the conditioning of ``S`` set,
and not in the number of data.

Written out lazily the two steps nest: applying ``P_a`` applies ``P_f``
twice and solves with ``S``, each iteration of which applies ``P_f`` again;
applying ``P_f`` applies the ``P_a`` before it between a propagator and its
adjoint; and so on back to the prior. Something has to be decided about how
the covariance is held between steps, and the decision trades cost against
exactness in a way no default can guess. A filter therefore takes a
**covariance representation**, and has no default for it. There are three:

=========================  ==================  ====================  ======  =====
representation             a forecast          an analysis           memory  exact
=========================  ==================  ====================  ======  =====
:class:`ExactCovariance`   nothing when made   one solve when made;  grows   yes
                                               every later use       with
                                               solves again, the     the
                                               solves nested         cycles
:class:`DenseCovariance`   ``2 n``             ``n`` solves          ``n^2`` yes
                           propagations
:class:`LowRankCovariance` ``r``               a few times ``r``     ``n r`` to
                           propagations        solves                        rank
                                                                             ``r``
=========================  ==================  ====================  ======  =====

with ``n`` the dimension of the discretized state and ``r`` a rank. A solver
that factorizes, a ``CholeskySolver`` given to the filter or to one
observation, assembles ``S`` at one application of it for each datum and
makes every solve after that a back-substitution: the choice for few data.
``ModelSpace(...)`` solves on the state space instead, with the inverse of
the forecast covariance, which :class:`DenseCovariance` can give: the choice
for many data and a small state.

**A plain low-rank filter fails on a function space.** Every forecast adds
``Q``, a trace-class ``Q`` has infinite rank, and truncating it removes the
noise of the short scales: the filter is then certain of exactly what the
data say least about. :class:`LowRankCovariance` keeps a fixed **background**
``B`` instead and holds only the departure from it, ``P = B + U S U*``. When
``B`` is the covariance of a stationary measure of the system the forecast
carries it exactly, and what a truncation drops is a reduction of variance,
so that the covariance held is never smaller than the exact one. Where the
system has no stationary measure to hand, the free forecast of the prior,
carried with the filter, keeps the same guarantee
(:meth:`LowRankCovariance.free_forecast`).
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from ..algebra.diagonal import DiagonalLinearOperator
from ..algebra.operators import (
    LinearOperator,
    MatrixLinearOperator,
    require_coordinates,
)
from ..algebra.spaces import CoordinateSpace, HilbertSpace, resolve_rng
from ..inference.gaussian import LinearGaussianInversion
from ..inference.problem import ForwardProblem, LinearForwardProblem
from ..numerics.randomized import Estimate, LowRankEig, random_eig, random_range
from ..numerics.solvers import CholeskySolver
from ..probability.absolutely_continuous import combine_log_normalizer
from ..probability.gaussian import GaussianMeasure
from ..traits import Traits

__all__ = [
    "BackgroundPlusLowRank",
    "CovarianceRepresentation",
    "DenseCovariance",
    "ExactCovariance",
    "LowRankCovariance",
]

_COVARIANCE = Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE
_DEFINITE = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE

#: Below this fraction of the largest, an eigenvalue of a departure is
#: rounding and its direction is dropped; so is a direction whose weight in
#: a Gram matrix is, once an earlier pass has scaled it up from that floor.
_NEGLIGIBLE = 1.0e-13
#: Vectors whose Gram matrix is conditioned worse than this are
#: orthonormalized again, at most ``_PASSES`` times in all: one pass that
#: drops nothing, one that drops what is negligible, and one that leaves
#: what was kept orthonormal.
_ILL_CONDITIONED = 1.0e-6
_PASSES = 3
#: An eigenvalue further below zero than this fraction of the largest is not
#: the rounding of a positive semidefinite operator.
_INDEFINITE = 1.0e-8

#: The key of the streams the stochastic terms of an evidence are drawn
#: from, beside the keys of a filter's own draws.
_EVIDENCE = 5

Draw = Callable[[Generator | None, Any], Any]

#: The background a free-forecast representation is made with.
_FREE_FORECAST = object()


def _evidence_options(evidence: Any, /) -> dict[str, Any] | None:
    """What a filter's ``evidence=`` asks for: None when no evidence is
    wanted, and otherwise the keyword arguments its log-determinants are
    computed with, none of them for the library's defaults.

    Raises:
        TypeError: if it is neither None, a boolean nor a mapping.
    """
    if evidence is None or evidence is False:
        return None
    if evidence is True:
        return {}
    if isinstance(evidence, Mapping):
        return dict(evidence)
    raise TypeError(
        "evidence= is None or False, for no evidence; True, for the evidence "
        "with the library's defaults; or a mapping of the keyword arguments "
        "of LinearGaussianInversion.log_evidence, such as "
        f"{{'method': 'stochastic', 'samples': 200}}. Got a "
        f"{type(evidence).__name__}."
    )


def _evidence_seed(
    options: Mapping[str, Any] | None, seed: SeedSequence | None, /
) -> SeedSequence:
    """The seed of the streams a filter's evidence is estimated from, fixed
    when the filter is built.

    It is spawned from the generator the evidence's own options carry as
    ``rng``, where they carry one; failing that it is a child of the seed
    the filter's own draws have, *seed*; and failing that it is entropy
    taken from the operating system, once. A generator given is read here
    for its seed and is never drawn from.

    Raises:
        TypeError: if the options carry an ``rng`` that is not a generator.
    """
    given = None if options is None else options.get("rng")
    if given is not None:
        if not isinstance(given, Generator):
            raise TypeError(
                "The rng of evidence= is a numpy Generator, the seed of the "
                f"evidence's stochastic terms; got a {type(given).__name__}."
            )
        return given.spawn(1)[0].bit_generator.seed_seq
    if seed is not None:
        return SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, _EVIDENCE))
    return SeedSequence()


def _evidence_at(
    options: Mapping[str, Any] | None, seed: SeedSequence, /, *place: int
) -> dict[str, Any] | None:
    """The options one term of an evidence is computed with: those given,
    with a generator of that term's own for ``rng``, made from the seed and
    the term's place in a run, the same whenever it is asked for. None
    where no evidence is asked for."""
    if options is None:
        return None
    stream = default_rng(
        SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, *place))
    )
    return {**options, "rng": stream}


class _Copied(LinearOperator):
    """A linear operator applied to copies of what it is given.

    An operator built from a function may work in place, overwriting its
    argument and returning it. A filter applies its operators to vectors it
    goes on to use, the expectation of a prior among them, and composes
    them into sums that apply several operators to one vector. Through this
    wrapper the operator sees only copies, in its values and in its
    adjoint's, so what it does to them reaches nothing else.
    """

    def __init__(self, operator: LinearOperator, /) -> None:
        super().__init__(operator.domain, operator.codomain, traits=operator.traits)
        self._operator = operator

    def _value(self, x: Any) -> Any:
        return self._operator(self.domain.copy(x))

    def _adjoint_value(self, y: Any) -> Any:
        return self._operator.adjoint(self.codomain.copy(y))

    def apply_block(
        self, vectors: Sequence[Any], /, *, n_jobs: int | None = None
    ) -> list[Any]:
        """The operator's own block application, on copies of the vectors.

        Args:
            vectors: the inputs.
            n_jobs: workers, as the operator takes them.

        Returns:
            The images, in order.
        """
        domain = self.domain
        return self._operator.apply_block(
            [domain.copy(vector) for vector in vectors], n_jobs=n_jobs
        )

    def _adjoint_apply_block(
        self, vectors: Sequence[Any], /, *, n_jobs: int | None = None
    ) -> list[Any]:
        codomain = self.codomain
        return self._operator.adjoint.apply_block(
            [codomain.copy(vector) for vector in vectors], n_jobs=n_jobs
        )

    def __repr__(self) -> str:
        return f"Copied({self._operator!r})"


def _guarded(operator: LinearOperator, /) -> LinearOperator:
    """An operator a filter may apply to vectors it keeps: the operator
    itself where it is a matrix or a diagonal, whose products write
    nowhere but their result, and otherwise the operator applied to
    copies."""
    if isinstance(operator, (MatrixLinearOperator, DiagonalLinearOperator, _Copied)):
        return operator
    return _Copied(operator)


def _total(increments: Sequence[Estimate] | None, /) -> Estimate | None:
    """The sum of the increments of a log evidence, their standard errors
    combined as those of independent estimates; None where none was asked
    for."""
    if increments is None:
        return None
    return combine_log_normalizer([(1.0, increment) for increment in increments])


def _is_finite(space: HilbertSpace, vector: Any, /) -> bool:
    """Whether a vector is finite: in its components where the space has
    them, and otherwise in its norm."""
    if isinstance(space, CoordinateSpace):
        return bool(np.all(np.isfinite(space.to_components(vector))))
    return math.isfinite(float(space.squared_norm(vector)))


def _fast(space: HilbertSpace, /) -> bool:
    """Whether a space lets arithmetic run on its component arrays."""
    return isinstance(space, CoordinateSpace) and space.uses_component_fast_paths


def _gram(space: HilbertSpace, vectors: Sequence[Any], /) -> np.ndarray:
    """The matrix of inner products of some vectors with one another."""
    if _fast(space):
        columns = space.components_of(vectors)
        gram = columns.T @ space.apply_gram_to_columns(columns)
    else:
        gram = np.array(
            [[space.inner_product(u, v) for v in vectors] for u in vectors],
            dtype=float,
        )
    return 0.5 * (gram + gram.T)


def _combinations(
    space: HilbertSpace, vectors: Sequence[Any], weights: np.ndarray, /
) -> list[Any]:
    """The vectors ``sum_i weights[i, j] v_i``, one for each column."""
    if _fast(space):
        return space.vectors_from(space.components_of(vectors) @ weights)
    combined = []
    for column in weights.T:
        vector = space.zero()
        for weight, part in zip(column, vectors):
            vector = space.axpy(float(weight), part, vector)
        combined.append(vector)
    return combined


class _Spectral(LowRankEig):
    """``U diag(s) U*`` with the orthonormal vectors of ``U`` kept at hand."""

    def __init__(
        self, space: HilbertSpace, vectors: Sequence[Any], values: np.ndarray, /
    ) -> None:
        vectors = tuple(vectors)
        super().__init__(
            LinearOperator.from_vectors(space, vectors, orthonormal=True), values
        )
        self.vectors = vectors


def _low_rank(
    space: HilbertSpace,
    vectors: Sequence[Any],
    core: np.ndarray,
    /,
    *,
    rank: int | None,
) -> _Spectral | None:
    """``Y M Y*`` as ``U diag(s) U*`` with orthonormal ``U``, held to a rank.

    ``Y`` maps coefficients to the combination of *vectors* they weight and
    *core* is the symmetric matrix ``M``. The eigenvalues kept are the *rank*
    largest in magnitude, all of them when *rank* is None; those that are
    rounding are dropped either way.

    Everything is done on small matrices, in two steps. The vectors are
    first orthonormalized, ``Y = W A`` with ``W`` orthonormal and ``A`` a
    matrix, so that the operator is ``W T W*`` with ``T = A M A^T``. The
    eigenvectors of ``T`` then rotate ``W`` into ``U``, and what is dropped
    is exactly ``W V_d diag(t_d) V_d^T W*`` over the dropped eigenpairs, for
    whatever orthonormal ``V`` the small eigenproblem returned: of one sign
    whenever the dropped eigenvalues are. That is the whole of the
    conservative truncation, and it does not lean on the accuracy of an
    eigenvector.

    **The orthonormalization drops nothing that matters.** It is the one
    step with no sign: a direction of ``Y`` left out takes with it its
    cross terms with every direction kept, and those are as large as the
    root of its weight in the Gram matrix ``Y* Y``. A Gram matrix resolves
    a weight down to the rounding of its largest and no further, so a
    direction it shows as negligible may still be the root of that in size,
    and its cross terms far above rounding. The first pass therefore drops
    nothing: with ``Y* Y = E g E^T`` it takes ``W = Y E g^(-1/2)``, holding
    each weight up to a floor, which scales the directions the Gram matrix
    could not resolve to a size at which a second Gram matrix can. Only
    from that second pass on is a direction dropped, and its weight is by
    then negligible twice over: its cross terms are rounding. Nearly
    dependent vectors also leave ``W`` orthonormal only to the precision
    over the smallest weight, which a further pass, on a Gram matrix by
    then close to the identity, repairs. Independent vectors take one pass.

    The vectors are first scaled by the square roots of the diagonal of
    ``M``, which leaves the operator alone and gives every one of them the
    units of the square root of a covariance: what is then negligible is
    negligible in what it adds to the operator, whatever the units of the
    state and of the data.
    """
    vectors = list(vectors)
    if not vectors:
        return None
    core = np.asarray(core, dtype=float)
    scales = np.sqrt(np.abs(np.diag(core)))
    if not np.any(scales > 0.0):
        return None
    scales[scales == 0.0] = scales.max()
    core = core / np.outer(scales, scales)
    # ``A``, with ``Y diag(scales) == W A`` for the vectors in hand as ``W``.
    factor = np.identity(len(vectors))
    for attempt in range(_PASSES):
        gram = _gram(space, vectors)
        if attempt == 0:
            gram = gram * np.outer(scales, scales)
        weights, basis = np.linalg.eigh(gram)
        largest = float(weights[-1])
        if largest <= 0.0:
            return None
        if attempt == 0:
            weights = np.maximum(weights, _NEGLIGIBLE * largest)
        else:
            kept = weights > _NEGLIGIBLE * largest
            weights, basis = weights[kept], basis[:, kept]
        roots = np.sqrt(weights)
        step = basis / roots
        if attempt == 0:
            step = scales[:, None] * step
        factor = (basis * roots).T @ factor
        if weights[0] > _ILL_CONDITIONED * largest or attempt == _PASSES - 1:
            break
        vectors = _combinations(space, vectors, step)
    reduced = factor @ core @ factor.T
    values, rotation = np.linalg.eigh(0.5 * (reduced + reduced.T))
    order = np.argsort(np.abs(values))[::-1]
    scale = float(np.abs(values[order[0]]))
    if scale == 0.0:
        return None
    order = order[np.abs(values[order]) > _NEGLIGIBLE * scale]
    if rank is not None:
        order = order[:rank]
    vectors = _combinations(space, vectors, step @ rotation[:, order])
    return _Spectral(space, vectors, values[order])


class _CongruenceChain(LinearOperator):
    """A self-adjoint operator built by steps ``P <- A P A* + E``.

    Held as the list of its steps over a base operator, and applied by one
    sweep down the list through the adjoints and one back up, so that its
    depth costs time and not recursion: an operator nested one algebra node
    for each step runs out of stack after a hundred or so. One application
    costs one of each ``A`` and its adjoint, one of each ``E`` and one of
    the base.

    A chain over a measure also draws from the law whose covariance it is,
    given for each step how a centered draw is carried across it.
    """

    def __init__(
        self,
        space: HilbertSpace,
        base: LinearOperator | None,
        steps: Sequence[tuple[LinearOperator | None, LinearOperator | None]],
        base_draw: Callable[[Generator | None], Any] | None,
        draws: Sequence[Draw | None],
        /,
    ) -> None:
        super().__init__(space, space, traits=_COVARIANCE)
        self._base = base
        self._steps = tuple(steps)
        self._base_draw = base_draw
        self._draws = tuple(draws)

    @classmethod
    def over_measure(
        cls,
        measure: GaussianMeasure,
        /,
        *,
        outer: LinearOperator | None,
        addend: LinearOperator | None,
        draw: Draw | None,
    ) -> "_CongruenceChain":
        """The covariance of *measure* after one more step.

        Args:
            outer: ``A``, or None for the identity.
            addend: ``E``, or None for zero.
            draw: how a centered draw is carried across the step, or None
                when it cannot be.
        """
        covariance = measure.covariance
        if isinstance(covariance, _CongruenceChain):
            return covariance._extended(outer, addend, draw)
        space = measure.domain
        base_draw = None
        if measure.can_sample:

            def base_draw(rng: Generator | None) -> Any:
                return space.subtract(measure.sample(rng=rng), measure.expectation)

        return cls(space, covariance, [(outer, addend)], base_draw, [draw])

    @classmethod
    def over_operator(
        cls,
        space: HilbertSpace,
        operator: LinearOperator | None,
        /,
        *,
        outer: LinearOperator | None,
        addend: LinearOperator | None,
    ) -> "_CongruenceChain":
        """*operator*, or zero for None, after one more step.

        Args:
            outer: ``A``, or None for the identity.
            addend: ``E``, or None for zero.
        """
        if isinstance(operator, _CongruenceChain):
            return operator._extended(outer, addend, None)
        return cls(space, operator, [(outer, addend)], None, [None])

    def _extended(
        self,
        outer: LinearOperator | None,
        addend: LinearOperator | None,
        draw: Draw | None,
    ) -> "_CongruenceChain":
        return _CongruenceChain(
            self.domain,
            self._base,
            (*self._steps, (outer, addend)),
            self._base_draw,
            (*self._draws, draw),
        )

    @property
    def can_draw(self) -> bool:
        """Whether every step, and the base, knows how to carry a draw."""
        return self._base_draw is not None and all(
            draw is not None for draw in self._draws
        )

    def fluctuation(self, rng: Generator | None) -> Any:
        """A centered draw of the law this is the covariance of."""
        state = self._base_draw(rng)
        for draw in self._draws:
            state = draw(rng, state)
        return state

    def _value(self, x: Any) -> Any:
        space = self.domain
        added = []
        for outer, addend in reversed(self._steps):
            added.append(None if addend is None else addend(x))
            if outer is not None:
                x = outer.adjoint(x)
        x = space.zero() if self._base is None else self._base(x)
        for (outer, _), term in zip(self._steps, reversed(added)):
            if outer is not None:
                x = outer(x)
            if term is not None:
                x = space.add(x, term)
        return x

    def _adjoint_value(self, y: Any) -> Any:
        return self._value(y)

    def __repr__(self) -> str:
        return f"CongruenceChain({len(self._steps)} steps)"


class _Analysis:
    """One analysis: the linear Gaussian inversion of an observation with the
    forecast as its prior, and what the steps after it are written with.

    With ``K`` the inversion's Kalman operator, ``H`` the observation and
    ``P_f`` the forecast covariance, each an operator and none assembled:

    .. code-block:: text

        P_a = (I - K H) P_f                 the inversion's posterior covariance
        K H P_f = P_f H* S^-1 H P_f         the reduction of covariance
        C = I - K H                         a forecast error to an analysis error
        W = H* S^-1                         the data to the adjoint variables
        W H = H* S^-1 H                     the information

    ``W`` is the observation's adjoint after the inverse of the normal
    operator where the normal equations are solved in the data space, and
    the inverse of the forecast covariance after ``K`` where they are solved
    in the state space, which are the same operator.
    """

    def __init__(
        self,
        forecast: GaussianMeasure,
        forward_problem: ForwardProblem,
        data: Any,
        /,
        *,
        solver: Any,
        evidence: dict[str, Any] | None,
        observe: LinearOperator | None = None,
        predicted: Any = None,
    ) -> None:
        """
        Args:
            forecast: the law of the state before the data, as the filter's
                representation gives it to the inversion.
            forward_problem: the observation, with the error of its data.
            data: the data.
            solver: how the normal equations are solved, as
                :class:`~pygeoinf.inference.gaussian.LinearGaussianInversion`
                takes it; None for its default.
            evidence: the keyword arguments of the inversion's
                ``log_evidence``, or None for no evidence.
            observe: the linear operator the analysis is made with, when it
                is not the forward problem's own: its derivative at the
                forecast's expectation, for an observation that is not
                linear.
            predicted: the data predicted from the forecast's expectation,
                when they are not *observe* applied to it: the observation's
                own value there.

        Raises:
            ValueError: if the data, the expectation of the forecast or
                what the observation predicts from it, or the expectation
                of the analysis, are not finite.
        """
        space = forecast.domain
        problem = forward_problem
        given = forward_problem.forward_operator if observe is None else observe
        # The observation is applied to the forecast's expectation and
        # inside every solve, so one that works in place sees copies.
        observe = _guarded(given)
        if observe is not problem.forward_operator or not isinstance(
            problem, LinearForwardProblem
        ):
            error = forward_problem.error if forward_problem.has_error else None
            problem = LinearForwardProblem(observe, error=error)
        data_space = problem.data_space
        if not _is_finite(data_space, data):
            raise ValueError(
                "The data of the observation are not finite: a NaN or an "
                "infinity among them. An analysis conditions on numbers."
            )
        expected = observe(forecast.expectation)
        # Asked before anything is solved: a solver given what is not a
        # number raises in its own words, or returns it.
        if not (
            _is_finite(space, forecast.expectation)
            and _is_finite(data_space, expected)
            and (predicted is None or _is_finite(data_space, predicted))
        ):
            raise ValueError(
                "The expectation of the forecast, or what the observation "
                "predicts from it, is not finite: it has overflowed or is "
                "not a number, and an analysis conditions numbers."
            )
        inversion = LinearGaussianInversion(problem, forecast, solver=solver)
        if predicted is not None:
            # The innovation of an observation that is not linear is the
            # data less its own value at the forecast's expectation; the
            # inversion takes the data less the derivative's.
            data = data_space.add(data_space.subtract(data, predicted), expected)
        posterior = inversion(data)
        if not _is_finite(space, posterior.expectation):
            raise ValueError(
                "The expectation of the analysis is not finite: the solve "
                "of its normal equations overflowed, or returned what is "
                "not a number."
            )
        if problem.has_error:
            expected = data_space.add(expected, problem.error_measure.expectation)

        self.forecast = forecast
        self.forward_problem = problem
        self.observe = observe
        self.space = space
        self.data_space = data_space
        self.inversion = inversion
        self.kalman_operator = inversion.kalman_operator
        self.posterior = posterior
        self.expectation = posterior.expectation
        self.covariance = inversion.covariance
        self.innovation = data_space.subtract(data, expected)
        self.log_evidence: Estimate | None = (
            None if evidence is None else inversion.log_evidence(data, **evidence)
        )

    @cached_property
    def residual(self) -> LinearOperator:
        """``C = I - K H``, carrying a forecast error to an analysis error."""
        return LinearOperator.identity(self.space) - self.kalman_operator @ self.observe

    @cached_property
    def reduction(self) -> LinearOperator:
        """``K H P_f``, what the analysis takes off the covariance."""
        return (
            self.kalman_operator @ self.observe @ self.forecast.covariance
        ).with_traits(_COVARIANCE)

    @cached_property
    def sensing(self) -> LinearOperator:
        """``W = H* S^-1``, from the data space to the state space."""
        inversion = self.inversion
        if inversion.normal_operator.formalism == "data_space":
            return self.observe.adjoint @ inversion.inverse_normal_operator
        return self.forecast.precision @ self.kalman_operator

    @cached_property
    def information(self) -> LinearOperator:
        """``H* S^-1 H``."""
        return (self.sensing @ self.observe).with_traits(_COVARIANCE)

    @cached_property
    def sensed_innovation(self) -> Any:
        """``H* S^-1 v`` for the innovation ``v``: one solve."""
        return self.sensing(self.innovation)

    @property
    def rank(self) -> int:
        """The largest rank the reduction and the information can have: the
        smaller of the dimensions of the data and of the state."""
        return min(self.space.dim, self.data_space.dim)


class CovarianceRepresentation(ABC):
    """How a Kalman filter holds the covariance of its state between steps.

    The type of a filter's ``covariance=`` argument, which has no default:
    :class:`ExactCovariance`, :class:`DenseCovariance` or
    :class:`LowRankCovariance`. Each takes the law a forecast or an analysis
    has just produced and returns the law the filter carries on with: the
    same one held another way, or one compressed.

    A representation is a choice and holds no state of a run, so one may be
    shared between filters, and a filter called twice on one record gives
    one answer. That holds of the randomized compressions of
    :class:`LowRankCovariance` too: each draws from a stream fixed by the
    representation's seed and by the step's place in the run.
    """

    def __init__(self, /, *, n_jobs: int | None = None) -> None:
        """
        Args:
            n_jobs: workers for the loops of independent applications a
                representation makes: of a propagator, or of an analysis
                with its solve, to one vector for each direction the
                representation holds. Serial by default; see
                :mod:`pygeoinf.parallel`.
        """
        self._n_jobs = n_jobs

    @property
    def n_jobs(self) -> int | None:
        """The workers for this representation's loops of applications."""
        return self._n_jobs

    # ----------------------------------------------------------------- #
    #       The two things a representation decides, and the steps      #
    #       written with them                                           #
    # ----------------------------------------------------------------- #

    @abstractmethod
    def _hold_measure(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        """The law to carry on with, given the one a step produced."""

    @abstractmethod
    def _hold_operator(self, operator: LinearOperator, /) -> LinearOperator:
        """The operator to carry on with, in the smoother's backward pass."""

    def _initial(self, prior: GaussianMeasure, /) -> GaussianMeasure:
        """The prior on the initial state, as this representation holds it."""
        return self._hold_measure(prior)

    def _invertible(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        """A law this representation holds, with the inverse of its
        covariance: what an analysis solved on the state space, with
        ``ModelSpace(...)``, takes as its prior.

        Raises:
            ValueError: if the law carries no precision and the
                representation has none to give it.
        """
        if measure.precision is None:
            raise ValueError(
                "ModelSpace(...) solves an analysis on the state space, with "
                "the inverse of the forecast covariance, and a forecast held "
                f"by {self!r} has none: its covariance is an operator that is "
                "applied and never inverted. DenseCovariance() holds a "
                "matrix and inverts it; or give a solver that is not "
                "wrapped, and the analysis is solved in the data space."
            )
        return measure

    def _forecast(
        self,
        measure: GaussianMeasure,
        propagator: LinearOperator,
        noise: GaussianMeasure | None,
        /,
        *,
        expectation: Any = None,
    ) -> GaussianMeasure:
        """The law of ``Phi x + w`` for ``x`` of *measure* and ``w`` of
        *noise*, independent of it; of ``Phi x`` with no noise.

        With an *expectation* the forecast takes it as its own, and the
        propagator and the noise give its covariance alone: the step of a
        filter that carries the expectation through an evolution that is
        not linear and the covariance through its derivative."""
        space = measure.domain
        expectation = _forecast_expectation(measure, propagator, noise, expectation)
        chain = _CongruenceChain.over_measure(
            measure,
            outer=propagator,
            addend=None if noise is None else noise.covariance,
            draw=_forecast_draw(propagator, noise),
        )
        return self._hold_measure(_measure(space, expectation, chain))

    def _analysis(self, analysis: _Analysis, /) -> GaussianMeasure:
        """The forecast of *analysis* conditioned on its data: the
        inversion's posterior, as this representation holds it."""
        return self._hold_measure(analysis.posterior)

    def _adjoint_analysis(
        self, adjoint: LinearOperator | None, analysis: _Analysis, /
    ) -> LinearOperator:
        """``H* S^-1 H + C* L C``: the adjoint covariance before the data
        of an analysis, from the one after them (None for zero)."""
        if adjoint is None:
            return self._hold_operator(analysis.information)
        chain = _CongruenceChain.over_operator(
            analysis.space,
            adjoint,
            outer=analysis.residual.adjoint,
            addend=analysis.information,
        )
        return self._hold_operator(chain)

    def _adjoint_forecast(
        self, adjoint: LinearOperator, propagator: LinearOperator, /
    ) -> LinearOperator:
        """``Phi* L Phi``: the adjoint covariance carried back over an
        interval."""
        chain = _CongruenceChain.over_operator(
            propagator.domain, adjoint, outer=propagator.adjoint, addend=None
        )
        return self._hold_operator(chain)

    def _smoothed(
        self,
        expectation: Any,
        covariance: LinearOperator,
        adjoint: LinearOperator | None,
        /,
    ) -> GaussianMeasure:
        """The law with the given expectation and covariance
        ``P - P L P``."""
        space = covariance.domain
        if adjoint is not None:
            covariance = (covariance - covariance @ adjoint @ covariance).with_traits(
                _COVARIANCE
            )
        return self._hold_measure(_measure(space, expectation, covariance))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _measure(
    space: HilbertSpace, expectation: Any, covariance: LinearOperator, /
) -> GaussianMeasure:
    """A Gaussian with a covariance operator the filter built, drawing
    through the operator's history when it has one."""
    sample = None
    if isinstance(covariance, _CongruenceChain) and covariance.can_draw:
        sample = covariance.fluctuation
    # The laws a filter produces are images and conditionings of measures
    # that were judged when they were built.
    return GaussianMeasure(
        space,
        expectation=expectation,
        covariance=covariance,
        sample=sample,
        unsafe=True,
    )


def _forecast_expectation(
    measure: GaussianMeasure,
    propagator: LinearOperator,
    noise: GaussianMeasure | None,
    given: Any,
    /,
) -> Any:
    """The expectation of a forecast: the one given, or the propagator's
    image of the measure's with the expectation of the noise added."""
    if given is not None:
        return given
    expectation = propagator(measure.expectation)
    if noise is not None and not noise.has_zero_expectation:
        expectation = measure.domain.add(expectation, noise.expectation)
    return expectation


def _forecast_draw(
    propagator: LinearOperator, noise: GaussianMeasure | None, /
) -> Draw | None:
    """How a centered draw is carried over an interval: through the
    propagator, with a centered draw of the noise added to it."""
    space = propagator.codomain
    if noise is None:
        return lambda rng, state: propagator(state)
    if not noise.can_sample:
        return None

    def draw(rng: Generator | None, state: Any) -> Any:
        kick = space.subtract(noise.sample(rng=rng), noise.expectation)
        return space.add(propagator(state), kick)

    return draw


def _as_spectral(operator: LowRankEig | None, /) -> _Spectral | None:
    """A low-rank eigendecomposition with its vectors at hand."""
    if operator is None or isinstance(operator, _Spectral):
        return operator
    factor = operator.factor
    coefficients = factor.domain
    vectors = [
        factor(coefficients.basis_vector(index)) for index in range(operator.rank)
    ]
    return _Spectral(operator.domain, vectors, operator.eigenvalues)


class _MatrixSampler:
    """Centered draws of a Gaussian from the Galerkin matrix of its
    covariance, factorized when the first draw is asked for."""

    def __init__(self, space: CoordinateSpace, galerkin: np.ndarray, /) -> None:
        self._space = space
        self._galerkin = galerkin
        self._root: np.ndarray | None = None

    def __call__(self, rng: Generator | None) -> Any:
        if self._root is None:
            values, vectors = np.linalg.eigh(self._galerkin)
            # What is below zero is the rounding of an assembled matrix.
            self._root = vectors * np.sqrt(np.clip(values, 0.0, None))
        space = self._space
        white = resolve_rng(rng).standard_normal(self._root.shape[1])
        # A covariance with Galerkin matrix M is that of components with
        # covariance G^-1 M G^-1.
        return space.from_components(space.solve_gram(self._root @ white))


class ExactCovariance(CovarianceRepresentation):
    """The covariance as the history of the steps that made it.

    Nothing is compressed and nothing is assembled. A forecast is the law
    before it carried through a propagator, and an analysis is the posterior
    the linear Gaussian inversion returns, whose covariance ``(I - K H) P_f``
    is applied through the forecast covariance and a solve with ``S``.

    **The cost is deferred, and it multiplies.** A forecast costs nothing
    when it is made, and an analysis one solve, for its expectation. But one
    application of an analysis covariance applies the forecast covariance
    behind it twice and solves once with ``S``, each iteration of the solve
    applying the forecast covariance again; and that covariance is the
    analysis before it between a propagator and its adjoint. With ``i_k``
    the iterations of the solve of analysis ``k``, an application after
    ``K`` analyses costs on the order of the product of the ``2 + i_k``,
    whatever the number of data. A solver that factorizes ``S`` brings each
    factor down to two, after one application of the forecast covariance for
    each datum, and the cost still doubles with every analysis. It is the
    representation for a record of a few observations, and the reference
    the others are tested against.

    The laws it returns can be drawn from whenever the prior, the process
    noise and the observation errors can. A draw is carried through the
    same history: it solves once for the analysis it is of, and the Kalman
    operator of that analysis applies the forecast covariance behind it,
    which solves again for every analysis before. A draw's solves therefore
    multiply as an application's do, one, three and seven of them after
    one, two and three analyses solved by factorization.
    """

    def _hold_measure(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        return measure

    def _hold_operator(self, operator: LinearOperator, /) -> LinearOperator:
        return operator


class DenseCovariance(CovarianceRepresentation):
    """The covariance as a matrix, assembled after every step.

    Exact, and with no history: every law the filter returns holds an ``n``
    by ``n`` matrix, applies it at the cost of a matrix product, and draws
    from a factor of it made when the first draw is asked for. The state
    space must have coordinates.

    **The cost is paid at each step**: ``2 n`` propagations a forecast, a
    propagator and an adjoint for each basis direction, and ``n`` solves an
    analysis, one application of the posterior covariance for each, which is
    where ``n_jobs`` goes. A smoother's backward pass costs the same order
    again for each cycle. None of it grows with the number of data. It is
    the representation for a state small enough to hold ``n^2`` numbers and
    to afford ``n`` propagations and ``n`` solves a cycle.

    A matrix can be inverted, so this is the representation that takes an
    analysis solved on the state space: with ``ModelSpace(...)`` as the
    solver, of the filter or of one observation, the normal equations are
    those of the state's dimension, ``P_f^-1 + H* R^-1 H``, and the inverse
    of the forecast covariance is a Cholesky factorization of the matrix
    held. That is the form for many data and a small state; it needs the
    forecast covariance and the error's to be invertible.
    """

    def _hold_measure(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        space = measure.domain
        require_coordinates(space)
        covariance = measure.covariance
        if isinstance(covariance, MatrixLinearOperator) and measure.can_sample:
            return measure
        galerkin = covariance.matrix(form="galerkin", n_jobs=self._n_jobs)
        galerkin = 0.5 * (galerkin + galerkin.T)
        dense = LinearOperator.from_matrix(
            space, space, galerkin, form="galerkin", traits=_COVARIANCE
        )
        return GaussianMeasure(
            space,
            expectation=measure.expectation,
            covariance=dense,
            sample=_MatrixSampler(space, galerkin),
            unsafe=True,
        )

    def _hold_operator(self, operator: LinearOperator, /) -> LinearOperator:
        return operator.assembled(n_jobs=self._n_jobs)

    def _invertible(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        if measure.precision is not None:
            return measure
        held = self._hold_measure(measure)
        precision = CholeskySolver()(held.covariance.with_traits(_DEFINITE))
        return GaussianMeasure(
            held.domain,
            expectation=held.expectation,
            covariance=held.covariance,
            precision=precision.with_traits(_DEFINITE),
            sample=_centered(held),
            unsafe=True,
        )


def _centered(measure: GaussianMeasure, /) -> Callable[[Generator | None], Any] | None:
    """Draws of a measure less its expectation, or None when it has none."""
    if not measure.can_sample:
        return None
    space = measure.domain

    def fluctuation(rng: Generator | None) -> Any:
        return space.subtract(measure.sample(rng=rng), measure.expectation)

    return fluctuation


class BackgroundPlusLowRank(LinearOperator):
    """``B + U S U*``: a background and a departure of low rank.

    The covariance of every law a filter with a
    :class:`LowRankCovariance` returns. ``U`` is an isometry from ``R^r``
    and ``S`` diagonal, so one application costs one of the background and
    ``r`` inner products.
    """

    def __init__(
        self, background: LinearOperator, departure: LowRankEig | None, /
    ) -> None:
        """
        Args:
            background: ``B``, a covariance operator on the state space.
            departure: ``U S U*``, or None for no departure at all.
        """
        space = background.domain
        super().__init__(space, space, traits=_COVARIANCE)
        self._background = background
        self._departure = departure
        # How many randomized compressions lie behind this operator, which
        # the representation that made it counts to seed the next one.
        self._compressions = 0

    @property
    def background(self) -> LinearOperator:
        """``B``, the background: fixed, or the free forecast at the law's time."""
        return self._background

    @property
    def departure(self) -> LowRankEig | None:
        """``U S U*`` as an operator, or None when the rank is zero."""
        return self._departure

    @property
    def rank(self) -> int:
        """The rank of the departure."""
        return 0 if self._departure is None else self._departure.rank

    @property
    def factor(self) -> LinearOperator | None:
        """``U``, an isometry from ``R^r`` into the state space; None when
        the rank is zero."""
        return None if self._departure is None else self._departure.factor

    @property
    def eigenvalues(self) -> np.ndarray:
        """The diagonal of ``S``, largest in magnitude first: negative where
        the covariance is below the background."""
        if self._departure is None:
            return np.zeros(0)
        return self._departure.eigenvalues.copy()

    def _value(self, x: Any) -> Any:
        image = self._background(x)
        if self._departure is None:
            return image
        return self.domain.add(image, self._departure(x))

    def _adjoint_value(self, y: Any) -> Any:
        return self._value(y)

    def __repr__(self) -> str:
        return f"BackgroundPlusLowRank(rank={self.rank})"


class LowRankCovariance(CovarianceRepresentation):
    r"""The covariance as a background plus a departure of low rank.

    Every law the filter carries has covariance ``P = B + U S U*``, a
    :class:`BackgroundPlusLowRank`, with ``B`` fixed, the same throughout,
    or the free forecast of the prior (below), and the rank of the
    departure at most *rank*. An analysis takes from it the
    reduction of covariance ``K H P_f``, an operator of rank at most the
    number of data, compressed without being assembled, and the departure
    is then cut back to the *rank* eigenvalues largest in magnitude.

    **An analysis costs a few times the rank in solves.** Where the data
    are no more than ``r + 10``, solved in the data space on a data space
    with coordinates, the reduction is formed from its range: ``P_f H*`` on
    the data space's basis, one application of the forecast covariance a
    datum, and the inverse of the normal matrix, which a solver that
    factorizes holds. Otherwise the reduction is
    probed on an orthonormal basis ``W`` of its approximate range and
    replaced by ``(D W) (W* D W)^+ (D W)*``, which for a non-negative
    operator ``D`` is never larger than ``D`` whatever the basis, so the
    covariance is not understated by it; and it is ``D`` itself when the
    basis spans the range. The basis has ``min(r + 10, m, n)`` vectors for
    ``m`` data and a state of dimension ``n``. Where that is the whole
    range, as with fewer data than ``r + 10``, the reduction is found
    exactly in two passes of that many applications; otherwise in four, the
    range being refined by a pass through the operator and back. Each
    application is one solve with ``S``. The probes are random, drawn as the
    other compressions' are, from a stream fixed by the representation's
    seed, and from the background's own law where it can be drawn from: a
    background given as a measure that samples, or the free forecast, drawn
    through its history; otherwise as white noise, which a space without
    coordinates need not offer. Where the basis has the whole range the
    analysis does not depend
    on them; where the rank truncates it does, so that the answer of a
    filter at a truncating rank is that of its seed, the same each time the
    filter is called and another for another seed.

    **The compression is of what the solves returned.** The reduction is
    applied through solves with ``S``, and "never larger" holds of the
    operator they give. With a solver that factorizes, that is the
    reduction to rounding. With an iterative one it is the reduction to the
    solver's tolerance, and the covariance held can then fall below the one
    it stands for by about that relative tolerance times a modest factor:
    some parts in ten million with conjugate gradients at their default of
    ``1e-8``. A loose tolerance, a hundredth say, can leave the held
    covariance indefinite. Everything below about what is conservative is
    said of exact solves, and holds to the accuracy of the solves made.

    **With a stationary background the truncation is conservative.** When
    ``B`` is the covariance of a stationary measure of the system,
    ``Phi B Phi* + Q == B`` over every interval, a forecast leaves ``B``
    where it is and carries only the departure, ``U <- Phi U``, at ``r``
    propagations and exactly. If the prior's covariance is no larger than
    ``B``, the departure starts negative semidefinite; a forecast keeps it
    so and an analysis subtracts from it; and what the truncation drops is
    then a part of a reduction of variance, which is a non-negative
    operator added to the covariance. So the covariance held is never
    smaller than the one the truncation was applied to, and since the
    filter's recursion is monotone in its covariance, never smaller than
    the exact one: ``B >= P_held >= P_exact`` after every step. The
    expectation is the one the Kalman operator built from the held
    covariance gives, and the held covariance is no smaller than the actual
    covariance of its error either. Pass ``stationary=True`` to claim the
    identity. It is not checked here, and everything above rests on it: a
    background that the forecast adds variance to, one with its short
    scales cut off for example, leaves the covariance held below the exact
    one by what was added. :func:`pygeoinf.testing.check_stationary_measure`
    checks the claim over an interval, on probes that are not draws of the
    background, so that variance the background lacks is seen. A prior
    whose covariance exceeds the background in some direction leaves the
    departure indefinite, and the truncation then guarantees nothing.

    **Without the claim nothing is guaranteed.** ``B`` is then any fixed
    covariance, and what a forecast does to it, the mismatch
    ``Phi B Phi* + Q - B``, joins the carried departure; the sum has full
    rank and is cut to *rank* by a randomized eigendecomposition. That
    makes four passes of applications of the sum, each pass of at most
    ``min(r + 10, n)`` of them and each application two propagations: at
    most ``8 min(r + 10, n)`` propagations a forecast, beside the ``r``
    that carry the departure, and fewer where the sum has a rank below
    ``r + 10`` itself. The mismatch is of no fixed sign, so its truncation
    can understate the variance as well as overstate it, and the held
    operator may not even stay positive. The answer converges to the exact
    one as the rank grows.

    **A held operator that is not positive is reported.** Where the
    guarantee is not in force, with a background not claimed stationary or
    a departure that is not negative semidefinite, each law is tested as
    it is made: the operator compressed to the span of its departure, the
    ``r`` by ``r`` matrix ``U* B U + S``, is positive semidefinite if the
    operator is, and costs ``r`` applications of the background. When it
    is not, a ``RuntimeWarning`` says so and names the remedy, a larger
    rank or a background that dominates the covariances the filter meets.
    The numbers returned are not altered. The test is necessary and not
    sufficient: it looks only at the span of the departure, and an operator
    that passes may still fail to be positive elsewhere.

    **The evidence is that of the covariances held.** Each increment of a
    filter's log evidence is the density of an observation's data under
    the forecast of them, and under a truncated covariance that forecast
    is another Gaussian than the exact one: wider with a stationary
    background, and with its expectation moved. The log evidence reported
    is then that of a model with the covariances held, which is neither
    the evidence of the problem nor a bound on it from either side. It
    converges to the evidence as the rank grows, and is exact at a rank
    that drops nothing.

    A smoother's backward pass holds its adjoint covariance to the same
    rank, by dropping part of a non-negative operator, which overstates the
    smoothed covariance in the same way.

    **The free forecast as the background.** :meth:`free_forecast` makes a
    representation whose background is not fixed but carried: the filter's
    prior carried forward with the process noise and no data,
    ``B_k = Phi B_{k-1} Phi* + Q``, ``B_0`` the prior's covariance. Data
    only ever reduce a covariance, so the departure ``P_k - B_k`` is
    negative semidefinite, of rank at most the number of data so far, and
    the noise cancels from it: a forecast carries it exactly, ``U <- Phi U``.
    A truncation drops part of a reduction, so the covariance held is never
    below the exact one, as with a stationary background, which is the case
    of it where the free forecast does not change. It asks for no
    stationary measure. Applying the background at the ``k``-th forecast
    costs ``k`` propagations and as many adjoints, one sweep back to the
    prior and one forward, and an application of each interval's noise;
    linear in the forecasts made, where :class:`ExactCovariance`'s cost
    doubles with each analysis. For the extended filter it is carried
    through the derivatives the filter is given. A smoother takes it: its
    backward pass holds the adjoint covariance on its own, and the smoothed
    law keeps the background of the filtered law it corrects.

    The laws it returns hold no factor and cannot be drawn from as they are;
    ``with_dense_covariance()`` assembles one that can.
    """

    def __init__(
        self,
        background: GaussianMeasure | LinearOperator,
        /,
        *,
        rank: int,
        stationary: bool = False,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            background: ``B``, as a measure on the state space or as its
                covariance operator. A model's ``stationary_measure`` is the
                one to give when it has one.
            rank: the largest rank the departure is held to.
            stationary: claim that the background is the covariance of a
                stationary measure of the system the filter runs on, so that
                a forecast carries it exactly. The claim is not checked here.
            rng: the generator that seeds the randomized compressions: of
                a prior that is not the background, of every analysis, and
                of every forecast when the background is fixed and not
                stationary, as of a smoother's backward steps. One seed is spawned
                from it here, and nothing is drawn from it afterwards: each
                compression draws its probes from a stream of its own, fixed
                by that seed and by how many compressions lie behind the law
                it is applied to. So a filter gives the same answer each
                time it is called on a record, a forecast asked for twice is
                the same law, and filters that share the representation do
                not disturb one another. With no generator the seed is
                taken from the operating system, once.
            n_jobs: workers for the ``r`` propagations of a forecast and of
                a smoother's backward step, and for the applications, each
                with its solve, that an analysis makes.

        Raises:
            TypeError: if the background is neither a Gaussian measure nor a
                linear operator.
            ValueError: if the rank is not positive, or the background has
                no covariance operator.
        """
        super().__init__(n_jobs=n_jobs)
        measure = None
        free = background is _FREE_FORECAST
        if free:
            background = None
        elif isinstance(background, GaussianMeasure):
            measure = background
            background = measure.covariance
            if background is None:
                raise ValueError(
                    "The background measure has no covariance operator; a "
                    "measure given by its precision alone cannot be one."
                )
        elif not isinstance(background, LinearOperator):
            raise TypeError(
                "The background is a GaussianMeasure or its covariance "
                f"operator; got a {type(background).__name__}."
            )
        if int(rank) != rank or rank <= 0:
            raise ValueError(f"The rank is a positive integer; got {rank!r}.")
        if free and stationary:
            raise ValueError(
                "A free-forecast background is carried by the forecasts and "
                "is not claimed stationary."
            )
        self._measure = measure
        self._background = background
        self._free = free
        self._rank = int(rank)
        self._stationary = bool(stationary)
        self._seed = resolve_rng(rng).spawn(1)[0].bit_generator.seed_seq

    @classmethod
    def free_forecast(
        cls,
        /,
        *,
        rank: int,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> "LowRankCovariance":
        """The representation whose background is the free forecast: the
        filter's prior carried forward with the process noise and no data.

        Args:
            rank: the largest rank the departure is held to.
            rng: the generator that seeds the randomized compressions of
                the analyses, as for the constructor.
            n_jobs: workers for the propagations and the applications of an
                analysis, as for the constructor.

        Returns:
            The representation.

        Raises:
            ValueError: if the rank is not positive.
        """
        return cls(_FREE_FORECAST, rank=rank, rng=rng, n_jobs=n_jobs)

    @property
    def background(self) -> LinearOperator | None:
        """``B``, the covariance every held covariance departs from; None
        for the free forecast, which each law carries as its own."""
        return self._background

    @property
    def is_free_forecast(self) -> bool:
        """Whether the background is the free forecast of the prior."""
        return self._free

    @property
    def rank(self) -> int:
        """The largest rank the departure is held to."""
        return self._rank

    @property
    def is_stationary(self) -> bool:
        """Whether the background was claimed to be stationary."""
        return self._stationary

    def __repr__(self) -> str:
        kind = (
            "free-forecast"
            if self._free
            else "stationary"
            if self._stationary
            else "fixed"
        )
        return f"LowRankCovariance(rank={self._rank}, {kind} background)"

    # ----------------------------------------------------------------- #
    #                         Holding a covariance                      #
    # ----------------------------------------------------------------- #

    def _stream(self, compressions: int, /, *, backward: bool = False) -> Generator:
        """The generator for the compression of a law with that many
        behind it, or with *backward* for the compression a smoother's
        backward pass makes at that law: the same stream whenever it is
        asked for."""
        seed = self._seed
        key = (compressions, 1) if backward else (compressions,)
        return default_rng(
            SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, *key))
        )

    def _law(
        self,
        expectation: Any,
        departure: LowRankEig | None,
        compressions: int,
        /,
        *,
        background: LinearOperator | None = None,
    ) -> GaussianMeasure:
        """The law with covariance a background, the fixed one unless
        another is given, plus a departure, which has the given number of
        randomized compressions behind it."""
        background = self._background if background is None else background
        departure = _as_spectral(departure)
        covariance = BackgroundPlusLowRank(background, departure)
        covariance._compressions = compressions
        covariance._owner = self
        self._test_positivity(departure)
        return _measure(background.domain, expectation, covariance)

    def _ours(self, covariance: LinearOperator, /) -> bool:
        """Whether a covariance is one this representation holds."""
        if not isinstance(covariance, BackgroundPlusLowRank):
            return False
        if self._free:
            return getattr(covariance, "_owner", None) is self
        return covariance.background is self._background

    def _parts(
        self, measure: GaussianMeasure, /
    ) -> tuple[LinearOperator, _Spectral | None, int]:
        """A law's background, its departure and the randomized
        compressions behind it, as this representation holds it. A law it
        did not make departs from the fixed background by what is
        compressed now; with the free forecast it is its own background."""
        covariance = measure.covariance
        if self._ours(covariance):
            return (
                covariance.background,
                _as_spectral(covariance.departure),
                covariance._compressions,
            )
        if self._free:
            return covariance, None, 0
        return self._background, self._compressed(covariance - self._background), 1

    def _test_positivity(self, departure: _Spectral | None, /) -> None:
        """Warn if ``B + U S U*`` is seen not to be positive semidefinite.

        A necessary test, on the span of the departure, where the operator
        is the matrix ``U* B U + S``. Skipped where the operator cannot be
        negative, a departure with no negative eigenvalue, and where the
        stationary form guarantees it, a departure with no positive one.
        """
        if departure is None or self._free:
            # The free forecast's departure is a sum of reductions carried
            # forward, negative semidefinite by construction.
            return
        values = departure.eigenvalues
        guaranteed = self._stationary and not np.any(values > 0.0)
        if guaranteed or not np.any(values < 0.0):
            return
        space = self._background.domain
        vectors = departure.vectors
        images = self._background.apply_block(vectors, n_jobs=self._n_jobs)
        if _fast(space):
            compressed = space.components_of(vectors).T @ space.apply_gram_to_columns(
                space.components_of(images)
            )
        else:
            compressed = np.array(
                [[space.inner_product(u, image) for image in images] for u in vectors]
            )
        compressed = 0.5 * (compressed + compressed.T)
        scale = max(
            float(np.abs(np.linalg.eigvalsh(compressed)).max()),
            float(np.abs(values).max()),
        )
        smallest = float(np.linalg.eigvalsh(compressed + np.diag(values)).min())
        if smallest >= -_INDEFINITE * scale:
            return
        kind = (
            "The background was claimed stationary, but the departure from it "
            "is indefinite, which a prior above the background makes it"
            if self._stationary
            else "The background was not claimed stationary, so what a "
            "forecast does to it is carried in the departure"
        )
        warnings.warn(
            "A covariance held as a background plus a departure of rank "
            f"{values.size} is not positive semidefinite: on the span of the "
            f"departure its smallest eigenvalue is {smallest:.3g}, against a "
            f"scale of {scale:.3g}. {kind}, and a rank of {self._rank} does "
            "not hold it: truncated, the departure takes more from the "
            "background than is there. Give a larger rank, or a background "
            "that dominates the covariances the filter meets, a stationary "
            "measure of the system with stationary=True where it has one. "
            "The laws returned are as held, unaltered.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _held(self, measure: GaussianMeasure, /) -> tuple[_Spectral | None, int]:
        """The departure of a law, and how many randomized compressions lie
        behind it: as it is held when this representation holds it, and
        otherwise compressed now, which is the first."""
        _, departure, compressions = self._parts(measure)
        return departure, compressions

    def _compressed(self, departure: LinearOperator, /) -> _Spectral | None:
        """A departure given only as an operator, held to the rank.

        It is probed on an orthonormal basis ``W`` of its approximate range.
        Where the probes find it negative semidefinite it is replaced by
        ``(D W) (W* D W)^+ (D W)*``, which for such an operator lies between
        it and zero whatever the basis, so that the covariance is not
        understated; otherwise by its compression to the basis,
        ``W (W* D W) W*``, which promises nothing.
        """
        space = self._background.domain
        departure = departure.with_traits(Traits.SELF_ADJOINT)
        samples = (
            self._measure
            if self._measure is not None and self._measure.can_sample
            else None
        )
        basis = random_range(
            departure,
            rank=min(self._rank, space.dim),
            rng=self._stream(0),
            measure=samples,
            n_jobs=self._n_jobs,
        )
        if not basis:
            return None
        images = departure.apply_block(basis, n_jobs=self._n_jobs)
        core = np.array(
            [[space.inner_product(image, w) for image in images] for w in basis]
        )
        core = 0.5 * (core + core.T)
        values, rotation = np.linalg.eigh(core)
        scale = float(np.abs(values).max())
        if scale == 0.0:
            return None
        if values[-1] <= _NEGLIGIBLE * scale:
            kept = values < -_NEGLIGIBLE * scale
            inverse = (rotation[:, kept] / values[kept]) @ rotation[:, kept].T
            return _low_rank(space, images, inverse, rank=self._rank)
        return _low_rank(space, basis, core, rank=self._rank)

    def _hold_measure(self, measure: GaussianMeasure, /) -> GaussianMeasure:
        if self._free:
            if self._ours(measure.covariance):
                return measure
            # The prior is the free forecast's start: a chain of no steps
            # over it, which draws as the prior does.
            base_draw = None
            if measure.can_sample:
                space = measure.domain

                def base_draw(rng: Generator | None) -> Any:
                    return space.subtract(measure.sample(rng=rng), measure.expectation)

            start = _CongruenceChain(
                measure.domain, measure.covariance, [], base_draw, []
            )
            return self._law(measure.expectation, None, 0, background=start)
        if measure.domain != self._background.domain:
            raise ValueError(
                f"The background is on {self._background.domain!r}, and the "
                f"filter's state on {measure.domain!r}."
            )
        covariance = measure.covariance
        if covariance is self._background or measure is self._measure:
            return self._law(measure.expectation, None, 0)
        if (
            isinstance(covariance, BackgroundPlusLowRank)
            and covariance.background is self._background
        ):
            return measure
        return self._law(measure.expectation, *self._held(measure))

    def _hold_operator(self, operator: LinearOperator, /) -> LinearOperator:
        return operator

    # ----------------------------------------------------------------- #
    #                              The steps                            #
    # ----------------------------------------------------------------- #

    def _forecast(
        self,
        measure: GaussianMeasure,
        propagator: LinearOperator,
        noise: GaussianMeasure | None,
        /,
        *,
        expectation: Any = None,
    ) -> GaussianMeasure:
        space = measure.domain
        expectation = _forecast_expectation(measure, propagator, noise, expectation)
        background, held, compressions = self._parts(measure)
        carried: list[Any] = []
        values = np.zeros(0)
        if held is not None:
            carried = propagator.apply_block(held.vectors, n_jobs=self._n_jobs)
            values = held.eigenvalues
        if self._free:
            # B <- Phi B Phi* + Q, held as its steps and drawn through them;
            # the departure moves exactly, the noise cancelling from it.
            addend = None if noise is None else noise.covariance
            draw = _forecast_draw(propagator, noise)
            if isinstance(background, _CongruenceChain):
                carried_background = background._extended(propagator, addend, draw)
            else:
                carried_background = _CongruenceChain(
                    space, background, [(propagator, addend)], None, [draw]
                )
            departure = _low_rank(space, carried, np.diag(values), rank=None)
            return self._law(
                expectation, departure, compressions, background=carried_background
            )
        if self._stationary:
            # Phi B Phi* + Q == B, so only the departure moves, and it
            # moves exactly: its rank does not grow.
            departure = _low_rank(space, carried, np.diag(values), rank=None)
            return self._law(expectation, departure, compressions)

        background = self._background
        mismatch = propagator @ background @ propagator.adjoint - background
        if noise is not None:
            mismatch = mismatch + noise.covariance
        if carried:
            frame = LinearOperator.from_vectors(space, carried)
            core = LinearOperator.from_matrix(
                frame.domain,
                frame.domain,
                np.diag(values),
                form="components",
                traits=Traits.SELF_ADJOINT,
            )
            mismatch = mismatch + frame @ core @ frame.adjoint
        found = random_eig(
            mismatch.with_traits(Traits.SELF_ADJOINT),
            rank=min(self._rank, space.dim),
            rng=self._stream(compressions),
            measure=self._probes(background),
            n_jobs=self._n_jobs,
        )
        return self._law(expectation, found, compressions + 1)

    def _probes(self, background: LinearOperator, /) -> GaussianMeasure | None:
        """The measure a compression draws its probes from, in place of
        white noise, which a function space may not have: the free
        forecast's own law, drawn through its history; or the fixed
        background's measure, where it was given as one that samples."""
        if self._free:
            if isinstance(background, _CongruenceChain) and background.can_draw:
                return GaussianMeasure(
                    background.domain,
                    covariance=background,
                    sample=background.fluctuation,
                    unsafe=True,
                )
            return None
        if self._measure is not None and self._measure.can_sample:
            return self._measure
        return None

    def _from_below(
        self,
        operator: LinearOperator,
        rank: int,
        stream: Generator,
        /,
        *,
        probes: GaussianMeasure | None = None,
    ) -> tuple[list[Any], np.ndarray]:
        """A non-negative operator of rank at most *rank*, replaced by one
        that is never larger: vectors ``y_i`` and a symmetric matrix ``M``
        with ``sum_ij M_ij y_i (y_j, .)`` no larger than the operator, and
        equal to it where the basis probed spans its range.

        The operator is probed on an orthonormal basis ``W`` of its
        approximate range, of ``min(r + 10, rank)`` vectors, and replaced by
        ``(D W) (W* D W)^+ (D W)*``. Where the basis has the whole of the
        range one pass finds it; otherwise it is refined by one pass through
        the operator and back.
        """
        space = operator.domain
        wanted = min(self._rank + 10, rank)
        basis = random_range(
            operator,
            rank=wanted,
            oversampling=0,
            power=0 if wanted >= rank else 1,
            max_rank=rank,
            rng=stream,
            measure=probes,
            n_jobs=self._n_jobs,
        )
        if not basis:
            return [], np.zeros((0, 0))
        images = operator.apply_block(basis, n_jobs=self._n_jobs)
        core = np.array(
            [[space.inner_product(image, w) for image in images] for w in basis]
        )
        values, rotation = np.linalg.eigh(0.5 * (core + core.T))
        kept = values > _NEGLIGIBLE * max(float(values[-1]), 0.0)
        if not np.any(kept):
            return [], np.zeros((0, 0))
        inverse = (rotation[:, kept] / values[kept]) @ rotation[:, kept].T
        return images, inverse

    def _exact_reduction(
        self, analysis: _Analysis, /
    ) -> tuple[list[Any], np.ndarray] | None:
        """The reduction ``P_f H* S^-1 H P_f`` formed from its range, where
        the data are few enough that a probing basis would span it anyway:
        the vectors ``V_j = P_f H* e_j`` for the data space's basis, one
        application of the forecast covariance a datum, and the matrix
        ``S^-1 G^-1``, ``G`` the data space's Gram matrix, with which the
        reduction is ``sum_jk V_j (S^-1 G^-1)_jk (V_k, .)``. None where the
        normal equations are solved in the state space, or the data space
        has no coordinates, or the data outnumber the rank and ten."""
        data_space = analysis.data_space
        inversion = analysis.inversion
        if (
            inversion.normal_operator.formalism != "data_space"
            or not isinstance(data_space, CoordinateSpace)
            or data_space.dim > min(self._rank + 10, analysis.space.dim)
        ):
            return None
        size = data_space.dim
        basis = [data_space.from_components(column) for column in np.identity(size)]
        adjoint = analysis.observe.adjoint
        sensed = [adjoint(e) for e in basis]
        vectors = analysis.forecast.covariance.apply_block(sensed, n_jobs=self._n_jobs)
        inverse = inversion.inverse_normal_operator.matrix(
            form="components", n_jobs=self._n_jobs
        )
        core = data_space.solve_gram_to_columns(np.asarray(inverse).T).T
        return list(vectors), 0.5 * (core + core.T)

    def _analysis(self, analysis: _Analysis, /) -> GaussianMeasure:
        background, held, compressions = self._parts(analysis.forecast)
        exact = self._exact_reduction(analysis)
        if exact is not None:
            vectors, core = exact
        else:
            vectors, core = self._from_below(
                analysis.reduction,
                analysis.rank,
                self._stream(compressions),
                probes=self._probes(background),
            )
        core = -core
        if held is not None:
            vectors = [*held.vectors, *vectors]
            core = _block_diagonal(np.diag(held.eigenvalues), core)
        departure = _low_rank(analysis.space, vectors, core, rank=self._rank)
        return self._law(
            analysis.expectation, departure, compressions + 1, background=background
        )

    def _adjoint_analysis(
        self, adjoint: LinearOperator | None, analysis: _Analysis, /
    ) -> LinearOperator:
        if adjoint is not None and not isinstance(adjoint, _Spectral):
            return super()._adjoint_analysis(adjoint, analysis)
        background, _, compressions = self._parts(analysis.forecast)
        vectors, core = self._from_below(
            analysis.information,
            analysis.rank,
            self._stream(compressions, backward=True),
            probes=self._probes(background),
        )
        if adjoint is not None:
            back = analysis.residual.adjoint
            carried = back.apply_block(adjoint.vectors, n_jobs=self._n_jobs)
            vectors = [*carried, *vectors]
            core = _block_diagonal(np.diag(adjoint.eigenvalues), core)
        held = _low_rank(analysis.space, vectors, core, rank=self._rank)
        return LinearOperator.zero(analysis.space) if held is None else held

    def _adjoint_forecast(
        self, adjoint: LinearOperator, propagator: LinearOperator, /
    ) -> LinearOperator:
        if not isinstance(adjoint, _Spectral):
            return super()._adjoint_forecast(adjoint, propagator)
        space = propagator.domain
        vectors = propagator.adjoint.apply_block(adjoint.vectors, n_jobs=self._n_jobs)
        held = _low_rank(space, vectors, np.diag(adjoint.eigenvalues), rank=self._rank)
        return LinearOperator.zero(space) if held is None else held

    def _smoothed(
        self,
        expectation: Any,
        covariance: LinearOperator,
        adjoint: LinearOperator | None,
        /,
    ) -> GaussianMeasure:
        if not (self._ours(covariance) and isinstance(adjoint, _Spectral)):
            return super()._smoothed(expectation, covariance, adjoint)
        # P - P L P with P = B + U S U* and L = Z T Z*: the departure gains
        # the directions P Z, and nothing is dropped.
        space = covariance.domain
        vectors = covariance.apply_block(adjoint.vectors, n_jobs=self._n_jobs)
        core = -np.diag(adjoint.eigenvalues)
        held = _as_spectral(covariance.departure)
        if held is not None:
            vectors = [*held.vectors, *vectors]
            core = _block_diagonal(np.diag(held.eigenvalues), core)
        departure = _low_rank(space, vectors, core, rank=None)
        return self._law(
            expectation,
            departure,
            covariance._compressions,
            background=covariance.background,
        )


def _block_diagonal(first: np.ndarray, second: np.ndarray, /) -> np.ndarray:
    """The two square matrices as the diagonal blocks of one."""
    size = first.shape[0] + second.shape[0]
    matrix = np.zeros((size, size))
    matrix[: first.shape[0], : first.shape[0]] = first
    matrix[first.shape[0] :, first.shape[0] :] = second
    return matrix
