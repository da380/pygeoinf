r"""
How a Kalman filter holds its covariance.

A filter alternates two steps. With ``Phi`` the propagator over an interval,
``Q`` the covariance of what the forcing adds over it, ``H`` an observation
and ``R`` the covariance of its error,

.. code-block:: text

    forecast   P_f = Phi P_a Phi* + Q
    analysis   P_a = P_f - G S^-1 G*,     G = P_f H*,   S = H G + R

Written out lazily the two nest: applying ``P_a`` applies ``P_f``, which
applies the ``P_a`` before it between a propagator and its adjoint, and so on
back to the prior. Something has to be decided about how the covariance is
held between steps, and the decision trades cost against exactness in a way
no default can guess. A filter therefore takes a **covariance
representation**, and has no default for it. There are three:

=========================  ===========================  ===========  ==========
representation             cost of a forecast           memory       exact
=========================  ===========================  ===========  ==========
:class:`ExactCovariance`   none, but each application   grows with   yes
                           after ``k`` forecasts costs  ``k``
                           ``2 k`` propagations
:class:`DenseCovariance`   ``2 n`` propagations         ``n^2``      yes
:class:`LowRankCovariance` ``r`` propagations           ``n r``      to rank
                                                                     ``r``
=========================  ===========================  ===========  ==========

with ``n`` the dimension of the discretized state and ``r`` a rank. In each
the analysis is done once, in the data space: the ``m`` vectors ``G b_j``,
for a basis ``b_j`` of the data space, are computed and kept, at ``m``
applications of the forecast covariance, and ``S`` is then an ``m`` by ``m``
matrix. Keeping those vectors is what stops the nesting from doubling at
every analysis, and it costs no more than the worst case of a single
matrix-free solve with ``S``.

**A plain low-rank filter fails on a function space.** Every forecast adds
``Q``, a trace-class ``Q`` has infinite rank, and truncating it removes the
noise of the short scales: the filter is then certain of exactly what the
data say least about. :class:`LowRankCovariance` keeps a fixed **background**
``B`` instead and holds only the departure from it, ``P = B + U S U*``. When
``B`` is the covariance of a stationary measure of the system the forecast
carries it exactly, and what a truncation drops is a reduction of variance,
so that the covariance held is never smaller than the exact one.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Any, Callable, Sequence

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from ..algebra.operators import (
    LinearOperator,
    MatrixLinearOperator,
    require_coordinates,
)
from ..algebra.spaces import (
    CoordinateSpace,
    EuclideanSpace,
    HilbertSpace,
    resolve_rng,
)
from ..inference.problem import ForwardProblem
from ..numerics.randomized import LowRankEig, random_eig, random_range
from ..numerics.solvers import CholeskySolver, resolve_solver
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

#: The smallest eigenvalue of an innovation covariance, each datum scaled by
#: its own standard deviation, as a fraction of the largest, at or below
#: which the covariance is singular to rounding. What rounding leaves of an
#: eigenvalue that is zero is a few units in the sixteenth place of the
#: largest, and a solve through one this small keeps under four digits.
_SINGULAR = 1.0e-12

Draw = Callable[[Generator | None, Any], Any]


def _require_invertible(galerkin: np.ndarray, remedies: str, /) -> None:
    """Refuse an innovation covariance ``S`` that cannot be inverted.

    ``S`` is positive semidefinite, and singular exactly when some
    combination of the data has no variance under the forecast and the
    observation's error together. Rounding leaves such a variance a little
    above zero or a little below it, so a factorization fails on some
    records and divides by the residue on others. The test here is made
    before any factorization, and on the correlation matrix of the data:
    the Galerkin matrix of ``S`` with each row and column divided by the
    standard deviation ``S`` gives along that basis vector of the data
    space. Rescaling a basis vector leaves that matrix as it was: on a
    Euclidean data space that is a change of the units of one datum, and on
    any space a change of the units of them all. So the answer is the same
    in any units, and a wide range of variances among the data is not taken
    for a singularity.

    It is not the same in any basis. A change of basis that is not a
    rescaling changes the matrix, and on a data space whose basis is far
    from orthonormal an ``S`` that is well conditioned as an operator can
    have a matrix that is singular to rounding. That is refused as well,
    since the matrix is what gets factored, and the refusal names both
    causes.

    Args:
        galerkin: the Galerkin matrix of ``S`` on the data space, symmetric.
        remedies: what can be done about a singular ``S``, in a sentence
            that ends the refusal.

    Raises:
        ValueError: if ``S`` has an entry that is not finite; if it has no
            variance along a basis vector of the data space; or if the
            smallest eigenvalue of the correlation matrix is no more than
            ``1e-12`` of the largest.
    """
    if not np.all(np.isfinite(galerkin)):
        raise ValueError(
            "The innovation covariance S has entries that are not finite: "
            "the forecast, or what the observation predicts from it, has "
            "overflowed or is not a number."
        )
    variances = np.diag(galerkin)
    flat = [index for index, variance in enumerate(variances) if not variance > 0.0]
    if flat:
        raise ValueError(
            "The innovation covariance S has no variance along the basis "
            f"vectors {flat} of the data space, counted from zero, which on "
            "a Euclidean data space are those data: the forecast leaves no "
            "doubt about what the observation measures there, or the "
            "observation senses nothing, and no error of the data makes up "
            f"for it. S is singular, and an analysis inverts it. {remedies}"
        )
    deviations = np.sqrt(variances)
    eigenvalues = np.linalg.eigvalsh(galerkin / np.outer(deviations, deviations))
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
    if smallest <= _SINGULAR * largest:
        raise ValueError(
            "The innovation covariance S is singular to working precision in "
            "the basis of the data space: with each basis vector scaled by "
            "the standard deviation S gives along it, the smallest "
            f"eigenvalue of its matrix is {smallest / largest:.3g} of the "
            f"largest, which is zero to rounding (the threshold is "
            f"{_SINGULAR:g}). Either some combination of the data is certain "
            "under the forecast and the error of the data together, and an "
            "analysis divides by its variance; or the basis of the data "
            "space is too far from orthonormal for the matrix to be "
            f"factored, whatever S is as an operator. {remedies}"
        )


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


class _Update:
    """One analysis in the data-space form, with what later steps reuse.

    For a basis ``b_j`` of the data space the vectors ``a_j = H* b_j`` and
    ``g_j = P_f a_j`` are computed once, and ``S = H P_f H* + R`` is then a
    matrix. With ``M`` the matrix of ``S^-1`` between coefficient vectors,
    everything an analysis and a smoother need is a combination of the two
    families:

    .. code-block:: text

        G S^-1 G* = sum_ij M_ij g_i (g_j, .)       the reduction of covariance
        H* S^-1 H = sum_ij M_ij a_i (a_j, .)       the information
        C = I - K H = I - sum_ij M_ij g_i (a_j, .)
    """

    def __init__(
        self,
        forecast: GaussianMeasure,
        forward_problem: ForwardProblem,
        data: Any,
        /,
        *,
        solver: Any,
        n_jobs: int | None,
        observe: LinearOperator | None = None,
        predicted: Any = None,
    ) -> None:
        """
        Args:
            forecast: the law of the state before the data.
            forward_problem: the observation, with the error of its data.
            data: the data.
            solver: how ``S`` is inverted; None for a Cholesky
                factorization.
            n_jobs: workers for the applications, one for each datum.
            observe: the linear operator the analysis is made with, when it
                is not the forward problem's own: its derivative at the
                forecast's expectation, for an observation that is not
                linear.
            predicted: the data predicted from the forecast's expectation,
                when they are not *observe* applied to it: the observation's
                own value there.

        Raises:
            ValueError: if ``S`` is singular, to rounding, as
                :func:`_require_invertible` tests it.
        """
        from ..numerics.functional_calculus import log_determinant

        if observe is None:
            observe = forward_problem.forward_operator
        space, data_space = forecast.domain, observe.codomain
        require_coordinates(data_space)
        count = data_space.dim
        basis = [data_space.basis_vector(index) for index in range(count)]
        sensed = observe.adjoint.apply_block(basis, n_jobs=n_jobs)
        crossed = forecast.covariance.apply_block(sensed, n_jobs=n_jobs)
        matrix = data_space.components_of(observe.apply_block(crossed, n_jobs=n_jobs))
        if predicted is None:
            predicted = observe(forecast.expectation)
        error = forward_problem.error_measure if forward_problem.has_error else None
        if error is not None:
            matrix = matrix + error.covariance.matrix(form="components")
            predicted = data_space.add(predicted, error.expectation)
        galerkin = data_space.apply_gram_to_columns(matrix)
        galerkin = 0.5 * (galerkin + galerkin.T)
        _require_invertible(
            galerkin,
            "Give the observation an error, with a covariance of full rank; "
            "or leave out the data that repeat what the others say, or that "
            "the forecast already holds certain."
            if error is None
            else "The error of the data has a covariance that lacks rank "
            "there, or one too small beside the forecast's to survive the "
            "rounding of the sum. Give the observation an error whose "
            "covariance has full rank and is not negligible beside the "
            "spread the forecast gives the data; or leave out the data "
            "that repeat what the others say.",
        )
        normal = LinearOperator.from_matrix(
            data_space,
            data_space,
            galerkin,
            form="galerkin",
            traits=_DEFINITE,
        )
        inverse = resolve_solver(solver, normal, default=CholeskySolver())(normal)

        self.forecast = forecast
        self.forward_problem = forward_problem
        self.error = error
        self.observe = observe
        self.space = space
        self.data_space = data_space
        self.sensed_vectors = tuple(sensed)
        self.cross_vectors = tuple(crossed)
        self.normal = normal
        self.inverse = inverse
        self.innovation = data_space.subtract(data, predicted)
        self.solved = inverse(self.innovation)
        self.expectation = space.add(
            forecast.expectation,
            self.gain(data_space.to_components(self.solved)),
        )
        misfit = float(data_space.inner_product(self.innovation, self.solved))
        volume = log_determinant(normal, method="dense").value
        self.log_evidence = -0.5 * (misfit + volume + count * np.log(2.0 * np.pi))

    @cached_property
    def gain(self) -> LinearOperator:
        """Coefficients to the combination of the ``g_j`` they weight."""
        return LinearOperator.from_vectors(self.space, self.cross_vectors)

    @cached_property
    def sensed(self) -> LinearOperator:
        """Coefficients to the combination of the ``a_j`` they weight."""
        return LinearOperator.from_vectors(self.space, self.sensed_vectors)

    @cached_property
    def inverse_matrix(self) -> np.ndarray:
        """``M``: the matrix of ``S^-1`` between coefficient vectors, the
        inverse of the Galerkin matrix of ``S``. Read from the inverse the
        solver made, so that a pseudo-inverse stays one."""
        components = self.inverse.matrix(form="components")
        matrix = self.data_space.solve_gram_to_columns(components.T).T
        return 0.5 * (matrix + matrix.T)

    @cached_property
    def weights(self) -> LinearOperator:
        """``M`` as an operator on coefficient vectors."""
        coefficients = EuclideanSpace(self.data_space.dim)
        return LinearOperator.from_matrix(
            coefficients,
            coefficients,
            self.inverse_matrix,
            form="components",
            traits=_COVARIANCE,
        )

    @cached_property
    def kalman_operator(self) -> LinearOperator:
        """``K = P_f H* S^-1``, from the data space to the state space."""
        cross = self.gain @ self.data_space.coordinate_projection()
        return cross @ self.inverse

    @cached_property
    def reduction(self) -> LinearOperator:
        """``G S^-1 G*``, what the analysis takes off the covariance."""
        return (self.gain @ self.weights @ self.gain.adjoint).with_traits(_COVARIANCE)

    @cached_property
    def information(self) -> LinearOperator:
        """``H* S^-1 H``."""
        return (self.sensed @ self.weights @ self.sensed.adjoint).with_traits(
            _COVARIANCE
        )

    @cached_property
    def residual(self) -> LinearOperator:
        """``C = I - K H``, carrying a forecast error to an analysis error."""
        return (
            LinearOperator.identity(self.space)
            - self.gain @ self.weights @ self.sensed.adjoint
        )

    @cached_property
    def covariance(self) -> LinearOperator:
        """``P_f - G S^-1 G*``, the analysis covariance as the forecast's
        less the reduction."""
        return (self.forecast.covariance - self.reduction).with_traits(_COVARIANCE)

    def pull_back(self, datum: Any, /) -> Any:
        """``H*`` applied to a data vector, through the kept ``a_j``."""
        return self.sensed(self.data_space.to_components(datum))

    def draw(self) -> Draw | None:
        """How a centered draw of the forecast becomes one of the analysis:
        ``x - K (H x + e)`` with ``e`` a centered draw of the error."""
        error, data_space = self.error, self.data_space
        if error is not None and not error.can_sample:
            return None
        residual, kalman = self.residual, self.kalman_operator

        def draw(rng: Generator | None, state: Any) -> Any:
            state = residual(state)
            if error is None:
                return state
            noise = data_space.subtract(error.sample(rng=rng), error.expectation)
            return self.space.subtract(state, kalman(noise))

        return draw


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
                representation makes: of the forecast covariance to one
                vector for each datum at every analysis, and whatever the
                representation adds. Serial by default; see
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

    def _analysis(self, update: _Update, /) -> GaussianMeasure:
        """The forecast of *update* conditioned on its data."""
        chain = _CongruenceChain.over_measure(
            update.forecast,
            outer=None,
            addend=-update.reduction,
            draw=update.draw(),
        )
        return self._hold_measure(_measure(update.space, update.expectation, chain))

    def _adjoint_analysis(
        self, adjoint: LinearOperator | None, update: _Update, /
    ) -> LinearOperator:
        """``H* S^-1 H + C* L C``: the adjoint covariance before the data
        of an analysis, from the one after them (None for zero)."""
        if adjoint is None:
            return self._hold_operator(update.information)
        chain = _CongruenceChain.over_operator(
            update.space,
            adjoint,
            outer=update.residual.adjoint,
            addend=update.information,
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

    Nothing is compressed and nothing is assembled on the state space. Each
    forecast adds a propagator to the history and each analysis the ``m``
    vectors of its Kalman operator, and the covariance is applied by running
    down the history and back.

    **The cost is deferred, and it grows.** A forecast costs nothing when it
    is made. One application of the covariance after ``k`` forecasts costs
    ``2 k`` propagations, one propagator and one adjoint for each, and an
    analysis makes ``m`` of them, one for each datum. A run of ``K`` cycles
    with ``m`` data in each therefore costs ``m K (K + 1)`` propagations,
    beside the ``K`` that carry the expectation, and every later use of a
    covariance pays for its history again. It is the representation for a
    short record, and the reference the others are tested against.

    The laws it returns can be drawn from whenever the prior, the process
    noise and the observation errors can: a draw is carried through the same
    history.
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

    **The cost is paid at each forecast**: ``2 n`` propagations, a propagator
    and an adjoint for each basis direction, which is where ``n_jobs`` goes.
    A smoother's backward pass costs the same again for each interval. It is
    the representation for a state small enough to hold ``n^2`` numbers and
    to afford ``n`` propagations a cycle.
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


class BackgroundPlusLowRank(LinearOperator):
    """``B + U S U*``: a fixed background and a departure of low rank.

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
        """``B``, the fixed part."""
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
    r"""The covariance as a fixed background plus a departure of low rank.

    Every law the filter carries has covariance ``P = B + U S U*``, a
    :class:`BackgroundPlusLowRank`, with ``B`` the same throughout and the
    rank of the departure at most *rank*. An analysis adds one direction
    for each datum, and the departure is then cut back to the *rank*
    eigenvalues largest in magnitude.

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
                a prior that is not the background, and of every forecast
                when the background is not stationary. One seed is spawned
                from it here, and nothing is drawn from it afterwards: each
                compression draws its probes from a stream of its own, fixed
                by that seed and by how many compressions lie behind the law
                it is applied to. So a filter gives the same answer each
                time it is called on a record, a forecast asked for twice is
                the same law, and filters that share the representation do
                not disturb one another. With no generator the seed is
                taken from the operating system, once.
            n_jobs: workers for the ``r`` propagations of a forecast and of
                a smoother's backward step, and for the applications an
                analysis makes.

        Raises:
            TypeError: if the background is neither a Gaussian measure nor a
                linear operator.
            ValueError: if the rank is not positive, or the background has
                no covariance operator.
        """
        super().__init__(n_jobs=n_jobs)
        measure = None
        if isinstance(background, GaussianMeasure):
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
        self._measure = measure
        self._background = background
        self._rank = int(rank)
        self._stationary = bool(stationary)
        self._seed = resolve_rng(rng).spawn(1)[0].bit_generator.seed_seq

    @property
    def background(self) -> LinearOperator:
        """``B``, the covariance every held covariance departs from."""
        return self._background

    @property
    def rank(self) -> int:
        """The largest rank the departure is held to."""
        return self._rank

    @property
    def is_stationary(self) -> bool:
        """Whether the background was claimed to be stationary."""
        return self._stationary

    def __repr__(self) -> str:
        kind = "stationary" if self._stationary else "fixed"
        return f"LowRankCovariance(rank={self._rank}, {kind} background)"

    # ----------------------------------------------------------------- #
    #                         Holding a covariance                      #
    # ----------------------------------------------------------------- #

    def _stream(self, compressions: int, /) -> Generator:
        """The generator for the compression of a law with that many
        behind it: the same stream whenever it is asked for."""
        seed = self._seed
        return default_rng(
            SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, compressions))
        )

    def _law(
        self, expectation: Any, departure: LowRankEig | None, compressions: int, /
    ) -> GaussianMeasure:
        """The law with covariance the background plus a departure, which
        has the given number of randomized compressions behind it."""
        departure = _as_spectral(departure)
        covariance = BackgroundPlusLowRank(self._background, departure)
        covariance._compressions = compressions
        self._test_positivity(departure)
        return _measure(self._background.domain, expectation, covariance)

    def _test_positivity(self, departure: _Spectral | None, /) -> None:
        """Warn if ``B + U S U*`` is seen not to be positive semidefinite.

        A necessary test, on the span of the departure, where the operator
        is the matrix ``U* B U + S``. Skipped where the operator cannot be
        negative, a departure with no negative eigenvalue, and where the
        stationary form guarantees it, a departure with no positive one.
        """
        if departure is None:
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
        covariance = measure.covariance
        if (
            isinstance(covariance, BackgroundPlusLowRank)
            and covariance.background is self._background
        ):
            return _as_spectral(covariance.departure), covariance._compressions
        return self._compressed(covariance - self._background), 1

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
        held, compressions = self._held(measure)
        carried: list[Any] = []
        values = np.zeros(0)
        if held is not None:
            carried = propagator.apply_block(held.vectors, n_jobs=self._n_jobs)
            values = held.eigenvalues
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
            n_jobs=self._n_jobs,
        )
        return self._law(expectation, found, compressions + 1)

    def _analysis(self, update: _Update, /) -> GaussianMeasure:
        held, compressions = self._held(update.forecast)
        vectors = list(update.cross_vectors)
        core = -update.inverse_matrix
        if held is not None:
            vectors = [*held.vectors, *vectors]
            core = _block_diagonal(np.diag(held.eigenvalues), core)
        departure = _low_rank(update.space, vectors, core, rank=self._rank)
        return self._law(update.expectation, departure, compressions)

    def _adjoint_analysis(
        self, adjoint: LinearOperator | None, update: _Update, /
    ) -> LinearOperator:
        vectors = list(update.sensed_vectors)
        core = update.inverse_matrix
        if isinstance(adjoint, _Spectral):
            back = update.residual.adjoint
            vectors = [*(back(vector) for vector in adjoint.vectors), *vectors]
            core = _block_diagonal(np.diag(adjoint.eigenvalues), core)
        elif adjoint is not None:
            return super()._adjoint_analysis(adjoint, update)
        held = _low_rank(update.space, vectors, core, rank=self._rank)
        return LinearOperator.zero(update.space) if held is None else held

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
        if not (
            isinstance(covariance, BackgroundPlusLowRank)
            and covariance.background is self._background
            and isinstance(adjoint, _Spectral)
        ):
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
        return self._law(expectation, departure, covariance._compressions)


def _block_diagonal(first: np.ndarray, second: np.ndarray, /) -> np.ndarray:
    """The two square matrices as the diagonal blocks of one."""
    size = first.shape[0] + second.shape[0]
    matrix = np.zeros((size, size))
    matrix[: first.shape[0], : first.shape[0]] = first
    matrix[first.shape[0] :, first.shape[0] :] = second
    return matrix
