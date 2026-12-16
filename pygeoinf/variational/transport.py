"""
Transport families: maps of a Gaussian reference, built from stages that
each move the model within the reference's Cameron-Martin space.

With ``K`` the covariance of a reference ``nu`` equivalent to the prior, a
stage is

.. code-block:: text

    T(u) == u + K J* f(u),    f(u) == a sigma(c (W J u + J b))

where ``J`` takes a field to the pairing space ``H``, the ``L2`` space over
the same fields; ``J*`` is its adjoint; ``W`` is a coupling of norm at most
one; ``sigma`` is a pointwise response; and ``b`` is an offset field. The
force ``f`` is a field of ``H``. It acts on the model through the ``L2``
pairing, so the displacement ``K J* f`` is the same vector whatever metric
the model space carries. Because it is ``K`` applied to a bounded
functional, it lies in the Cameron-Martin space, and the transported
measure is equivalent to the reference.

The scales are ``c == kappa / sqrt(k)`` and
``a == rho / (kappa L sqrt(k))``. Here ``k`` bounds ``||W J K J*||`` on
``H`` for every coupling of the stage: the norm of ``J K J*``, the
reference's covariance on ``H``. ``L`` bounds ``|sigma'|``; ``rho < 1`` is
the family's contraction; and ``kappa`` lies between one half and
``1 / w``, set by the stage's sharpness ``eta``, a parameter, with ``w``
the stage's resolution. The force reads the model only through
``y == W J u``, and the product ``a c`` makes
``y -> W J x - W J K J* f(y)``, the stage's inverse problem, a contraction
of ratio ``rho``, and bounds the spectral radius of the stage's ``A`` by
``rho``, for every parameter. That is what makes each stage invertible by
fixed-point iteration and its log-determinant series converge. The bound
holds by construction, not as a constraint. The sharpness divides the
product between the two: a large ``eta`` reads the field on a fine scale,
where ``sigma`` bends, and moves it less, which is how a stage makes
features narrower than the reference's own, the two modes of a posterior
among them. Its bound ``1 / w`` is the narrowest feature allowed, ``w``
in units of ``sqrt(k)``. The scales also make the family the same in any
units: measuring the fields in other units rescales ``b`` and nothing
else.

A coupling of finite range ``P`` makes a stage that acts only along it. The
stage reads the range's coordinates whitened by the reference,
``z == F* J u`` with ``F == P U g^(-1/2)`` and ``P* C P == U diag(g) U^T``,
which are standard normal under the reference, and moves the model by
``K J* F a sigma(c (N z + e))``, the response applied to each coordinate.
There ``k == 1``: the contraction holds coordinate by coordinate, and the
resolution is in standard deviations of each. Every member of such a
family keeps the reference's conditional law given ``P* J u``.

The family is the composition of stages, ``T == T_L o ... o T_1``, and the
transported reference is ``q == T # nu``. With ``u_0 == m + xi`` a draw of
``nu``, the sum of the stages' forces ``G == sum_l J* f_l`` and
``A_l == K DF_l``, the density of ``q`` at the draw's image is

.. code-block:: text

    log dq/dnu (T u_0) == <G, xi> + <K G, G> / 2 - sum_l log det(I + A_l)

which telescopes the stages' changes of variables. Every ``A_l`` is trace
class with norm at most ``rho``, so each determinant is a Fredholm
determinant with a convergent series. The fitting objective is the free
energy ``F == E[Phi_ref(T u_0) + log dq/dnu (T u_0)]``. This equals
``KL(q || mu) - log Z``, so ``-F`` bounds the log evidence from below.

:class:`TransportMap` describes a family: its stages and its contraction.
:meth:`TransportMap.on` builds it on a reference as a
:class:`TransportFamily`. That family holds the scales, the pairing space
and the parameter space, and makes the members, their inverses and, for
one draw, the free energy with its gradient.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..algebra.direct_sum import DirectSum
from ..algebra.linearization import Linearization
from ..algebra.operators import (
    EvaluationError,
    LinearOperator,
    Operator,
    require_coordinates,
)
from ..algebra.spaces import (
    CoordinateSpace,
    EuclideanSpace,
    HilbertModule,
    HilbertSpace,
)
from ..probability.gaussian import GaussianMeasure
from ..probability.reference import GaussianReference
from ..sampling.target import State, Target
from .couplings import Coupling, SpectralCoupling, _leading_modes, _synthesis
from .determinants import _sylvester
from ._fields import multiplication, multiplication_adjoint, multiply, pointwise
from .responses import Response, TanhResponse

__all__ = ["Displacement", "TransportFamily", "TransportMap"]


class Displacement:
    """One stage, ``u -> u + K J* a sigma(c (W J u + J b))``: its coupling and
    its response. The stage's parameters are the coupling's, the offset
    ``b`` and the sharpness that divides ``a c`` between ``a`` and ``c``.

    The offset is spanned by the Laplacian's leading *offset_modes*
    eigenfunctions, so its parameters are the same in number on every grid.
    A free field would not do: the fit averages the free energy over a fixed
    sample of draws, and a shift free in every direction absorbs the sample's
    own mean, lowering that average by about the dimension over twice the
    number of draws, an error that grows without bound as the grid is
    refined. On a space without Laplacian eigenvalues, a Euclidean one among
    them, the offset is a field of the model space. On a coupling of finite
    rank (:meth:`~pygeoinf.variational.couplings.Coupling.range_synthesis`),
    a :class:`~pygeoinf.variational.couplings.SubspaceCoupling` among them,
    it lies along the coupling's range instead, and *offset_modes* is not
    used.

    The sharpness is bounded: ``kappa`` lies between one half and
    ``1 / resolution``. A stage bends where its argument changes by about
    one, which is where the reading changes by ``1 / kappa`` of its scale:
    for a stage of finite rank, one standard deviation of the reference
    along each of its whitened coordinates; for one of full rank, the
    square root of ``k``. So *resolution* is the narrowest feature the stage
    may make, in those units. The bound also keeps the fit from chasing a
    step response, which the family does not contain.

    Args:
        coupling: the family of operators ``W``. A
            :class:`~pygeoinf.variational.couplings.SpectralCoupling` with its
            defaults if omitted, which needs a space with Laplacian
            eigenvalues; a small Euclidean space takes a
            :class:`~pygeoinf.variational.couplings.DenseCoupling`.
        response: the pointwise ``sigma``. A
            :class:`~pygeoinf.variational.responses.TanhResponse` if omitted.
        offset_modes: how many of the Laplacian's leading eigenfunctions span
            the offset, completed to the end of the last eigenvalue.
        resolution: the narrowest feature, ``w``, in ``(0, 2)``: the
            sharpness is at most ``1 / w``.

    Raises:
        TypeError: if the coupling or the response is of the wrong kind.
        ValueError: if the response does not vanish at zero, its bound on
            the slope is not positive and finite, *offset_modes* is below
            one, or the resolution is outside ``(0, 2)``.
    """

    def __init__(
        self,
        /,
        *,
        coupling: Coupling | None = None,
        response: Response | None = None,
        offset_modes: int = 9,
        resolution: float = 0.1,
    ) -> None:
        coupling = SpectralCoupling() if coupling is None else coupling
        response = TanhResponse() if response is None else response
        if not isinstance(coupling, Coupling):
            raise TypeError(f"A coupling is a Coupling, not a {type(coupling).__name__}.")
        if not isinstance(response, Response):
            raise TypeError(f"A response is a Response, not a {type(response).__name__}.")
        if float(np.asarray(response.value(np.zeros(1)))[0]) != 0.0:
            raise ValueError(
                "A response vanishes at zero, so that a stage with no coupling "
                "and no offset is the identity."
            )
        lipschitz = float(response.lipschitz)
        if not (lipschitz > 0.0 and np.isfinite(lipschitz)):
            raise ValueError(
                f"A response's bound on its slope is positive and finite, got {lipschitz}."
            )
        if offset_modes < 1:
            raise ValueError(f"An offset is spanned by one mode at least, got {offset_modes}.")
        if not 0.0 < resolution < 2.0:
            raise ValueError(
                "A resolution lies in (0, 2), so that the sharpness's bound "
                f"1 / resolution exceeds its least value, one half; got {resolution}."
            )
        self._coupling = coupling
        self._response = response
        self._offset_modes = int(offset_modes)
        self._resolution = float(resolution)

    @property
    def coupling(self) -> Coupling:
        """The family of operators ``W``."""
        return self._coupling

    @property
    def response(self) -> Response:
        """The pointwise ``sigma``."""
        return self._response

    @property
    def offset_modes(self) -> int:
        """How many leading eigenfunctions span the offset."""
        return self._offset_modes

    @property
    def resolution(self) -> float:
        """The narrowest feature, ``w``: the sharpness is at most ``1 / w``."""
        return self._resolution

    def __repr__(self) -> str:
        return (
            f"Displacement(coupling={self._coupling!r}, response={self._response!r}, "
            f"offset_modes={self._offset_modes}, resolution={self._resolution:g})"
        )


class TransportMap:
    """A transport family, described: its stages and its contraction.

    It holds no reference. :meth:`on` builds it on one, as a sampler's move
    is built on a target.

    Args:
        stages: how many default stages to use, or the stages themselves.
        contraction: ``rho``, in ``(0, 1)``. It bounds the Lipschitz constant
            of each stage's displacement, by construction: in the ``L2``
            norm, or, for a stage of finite rank, in the whitened coordinates
            of its range.
            Nearer one, each stage can do more; nearer zero, the
            log-determinant series converge faster and the inverse takes
            fewer iterations.
        pairing: the space the force is paired in, sharing the model's
            vectors. If omitted it is the ``L2`` space over the model's
            fields: the model space at Sobolev order zero, or the model
            space itself when it has no order. A Euclidean model space is
            its own pairing space, with the components as point values.
        covariance_norm: a bound on the norm of the reference's covariance
            on the pairing space. The contraction is certified with it, so
            it must not be below the true norm. Computed exactly if omitted:
            from the spectrum when the covariance is diagonal, from the
            dense matrix otherwise.

    Raises:
        TypeError: if a stage is not a :class:`Displacement`.
        ValueError: for no stages, a contraction outside ``(0, 1)``, or a
            covariance norm that is not positive.
    """

    def __init__(
        self,
        /,
        *,
        stages: int | Sequence[Displacement] = 2,
        contraction: float = 0.5,
        pairing: HilbertSpace | None = None,
        covariance_norm: float | None = None,
    ) -> None:
        if isinstance(stages, (int, np.integer)):
            if stages < 1:
                raise ValueError(f"A transport map has at least one stage, got {stages}.")
            stages = [Displacement() for _ in range(int(stages))]
        stages = tuple(stages)
        if not stages:
            raise ValueError("A transport map has at least one stage.")
        for stage in stages:
            if not isinstance(stage, Displacement):
                raise TypeError(
                    f"A stage is a Displacement, not a {type(stage).__name__}."
                )
        if not 0.0 < contraction < 1.0:
            raise ValueError(f"The contraction lies in (0, 1), got {contraction}.")
        if covariance_norm is not None and not covariance_norm > 0.0:
            raise ValueError(
                f"The covariance's norm is positive, got {covariance_norm}."
            )
        self._stages = stages
        self._contraction = float(contraction)
        self._pairing = pairing
        self._covariance_norm = (
            None if covariance_norm is None else float(covariance_norm)
        )

    @property
    def stages(self) -> tuple[Displacement, ...]:
        """The stages, in the order they are applied."""
        return self._stages

    @property
    def contraction(self) -> float:
        """``rho``, the Lipschitz bound of each stage's displacement."""
        return self._contraction

    @property
    def pairing(self) -> HilbertSpace | None:
        """The pairing space as given, or ``None`` for the default."""
        return self._pairing

    @property
    def covariance_norm(self) -> float | None:
        """The covariance norm as given, or ``None`` to compute it."""
        return self._covariance_norm

    def on(self, reference: GaussianReference | GaussianMeasure, /) -> "TransportFamily":
        """The family on a reference.

        Args:
            reference: a
                :class:`~pygeoinf.probability.reference.GaussianReference`, or
                a Gaussian prior taken as its own reference.

        Returns:
            The family.

        Raises:
            TypeError: for a reference of another kind, a mixture among them,
                or a model space with no pointwise values.
            ValueError: if the pairing space does not hold the model's
                vectors.
        """
        return TransportFamily(self, _as_gaussian_reference(reference))

    def __repr__(self) -> str:
        return (
            f"TransportMap(stages={len(self._stages)}, "
            f"contraction={self._contraction:g})"
        )


class TransportFamily:
    """The maps of a transport family on one reference, indexed by their
    parameters.

    Built by :meth:`TransportMap.on`. The parameters are a vector of
    :attr:`parameter_space`, a direct sum over the stages. Each stage's
    summand is in turn the direct sum of its coupling's parameters, its
    offset and its sharpness, labelled ``"coupling"``, ``"offset"`` and
    ``"sharpness"``. The offset's parameters are its coefficients on the
    Laplacian's leading eigenfunctions (see :class:`Displacement`), or, on
    a space without them, a field of the model space.

    Args:
        transport: the description.
        reference: the reference the maps transport.

    Raises:
        TypeError: if the model space has no pointwise values.
        ValueError: if the pairing space does not hold the model's vectors,
            or the covariance norm computed is not positive.
    """

    def __init__(self, transport: TransportMap, reference: GaussianReference, /) -> None:
        space = reference.domain
        pairing = transport.pairing
        if pairing is None:
            pairing = _pairing_space(space)
        _require_pointwise(pairing)
        inclusion = _inclusion(space, pairing)
        covariance = reference.covariance
        norm = transport.covariance_norm
        if norm is None:
            norm = _covariance_norm(covariance, space, pairing, inclusion)
        if not norm > 0.0:
            raise ValueError(
                f"The reference's covariance on the pairing space has norm {norm}; "
                "a family is built on a reference that is not degenerate."
            )
        self._transport = transport
        self._reference = reference
        self._space = space
        self._pairing = pairing
        self._inclusion = inclusion
        self._covariance = covariance
        self._covariance_norm = float(norm)
        self._mean = reference.expectation
        self._columns: list[Any] | None = None
        self._variances: np.ndarray | None = None
        self._stages = tuple(_Stage(spec, self) for spec in transport.stages)
        self._parameter_space = DirectSum(
            [stage.parameter_space for stage in self._stages]
        )

    # ----------------------------------------------------------------- #
    #                              Reading                              #
    # ----------------------------------------------------------------- #

    @property
    def transport(self) -> TransportMap:
        """The description the family was built from."""
        return self._transport

    @property
    def reference(self) -> GaussianReference:
        """The reference the maps transport."""
        return self._reference

    @property
    def model_space(self) -> HilbertSpace:
        """Where the maps act."""
        return self._space

    @property
    def pairing_space(self) -> HilbertSpace:
        """Where the forces live, the ``L2`` space over the model's fields."""
        return self._pairing

    @property
    def inclusion(self) -> LinearOperator:
        """``J``, the model space into the pairing space: the identity on the
        vectors, with the adjoint between the two metrics."""
        return self._inclusion

    @property
    def covariance_norm(self) -> float:
        """The bound on the reference's covariance norm on the pairing space
        that the contraction is certified with."""
        return self._covariance_norm

    @property
    def contraction(self) -> float:
        """``rho``, the Lipschitz bound of each stage's displacement."""
        return self._transport.contraction

    @property
    def parameter_space(self) -> DirectSum:
        """The parameters: a direct sum over the stages of each one's
        coupling parameters, offset and sharpness."""
        return self._parameter_space

    @property
    def stage_count(self) -> int:
        """How many stages the maps compose."""
        return len(self._stages)

    def initial_parameters(self) -> tuple:
        """Zero couplings and offsets, which make every stage the identity,
        so the fit starts at the reference; each sharpness at ``kappa == 1``,
        or midway when the bound is below one.

        Returns:
            A vector of :attr:`parameter_space`.
        """
        return tuple(stage.initial_parameters() for stage in self._stages)

    # ----------------------------------------------------------------- #
    #                              Members                              #
    # ----------------------------------------------------------------- #

    def map(self, parameters: tuple, /) -> Operator:
        """The member ``T`` for the parameters, an operator on the model
        space.

        Its derivative is the composition of the stages' derivatives,
        ``prod_l (I + A_l)``, each formed by the operator algebra from the
        coupling, the response's slope, ``J`` and ``K``.

        Args:
            parameters: a vector of :attr:`parameter_space`.

        Returns:
            The map, with its derivative.
        """
        stages = self._stages

        def value(u: Any) -> Any:
            for stage, theta in zip(stages, parameters):
                u = stage.at(theta, u).position
            return u

        def linearize(u: Any) -> Linearization:
            point, derivative = u, None
            for stage, theta in zip(stages, parameters):
                at = stage.at(theta, u)
                tangent = at.tangent()
                derivative = tangent if derivative is None else tangent @ derivative
                u = at.position
            return Linearization(point, u, derivative)

        return Operator.from_callables(self._space, self._space, value, linearize=linearize)

    def inverse(self, parameters: tuple, x: Any, /, *, rtol: float = 1e-12) -> Any:
        """The point the member sends to *x*, by fixed-point iteration.

        Each stage is inverted in turn, last first, by
        ``u <- x - K J* f(u)``. The force reads ``u`` only through
        ``y == W J u``, and on ``y`` the iteration is
        ``y <- W J x - W J K J* f(y)``, a contraction of ratio ``rho``. So it
        converges from any start, and stops when the error in ``y`` is within
        *rtol* of the larger of its norm and the first step's.

        Args:
            parameters: a vector of :attr:`parameter_space`.
            x: a model.
            rtol: the accuracy, in the pairing space's norm.

        Returns:
            The model ``u`` with ``T(u) == x``.
        """
        space = self._space
        rho = self.contraction
        factor = rho / (1.0 - rho)
        limit = 2 + math.ceil(math.log(rtol / factor) / math.log(rho))
        for stage, theta in reversed(list(zip(self._stages, parameters))):
            u, reading, first = x, None, None
            for _ in range(limit):
                at = stage.at(theta, u)
                current = at.reading
                u = space.subtract(x, at.displacement)
                if reading is not None:
                    change = at.reading_norm(at.reading_difference(current, reading))
                    first = change if first is None else first
                    scale = max(at.reading_norm(current), first)
                    if factor * change <= rtol * scale:
                        break
                reading = current
            x = u
        return x

    def covariance_columns(self) -> list[Any]:
        """Vectors ``xi_i`` with ``K == sum_i xi_i (xi_i, .)``, orthogonal in
        the pairing space and ordered by their variance there, largest
        first: what :class:`~.determinants.ExactDeterminant` and
        :class:`~.determinants.ProjectedDeterminant` probe with.

        Read from the covariance's scaling when ``K`` scales components and
        both metrics are diagonal: ``xi_i`` is then the ``i``-th basis
        vector times ``sqrt(k_i / g_i)``. Otherwise computed once from the
        dense covariance, for a model space small enough to hold it.
        Directions of zero variance, to rounding, are left out.

        Returns:
            The vectors.

        Raises:
            TypeError: if the model space has no coordinates.
        """
        self._factor()
        return self._columns

    def covariance_variances(self) -> np.ndarray:
        """``||J xi_i||_H^2`` for each of :meth:`covariance_columns`: the
        reference's variance in the pairing space along each, decreasing.
        Their sum is the trace of ``J K J*``.

        Returns:
            The variances.

        Raises:
            TypeError: if the model space has no coordinates.
        """
        self._factor()
        return self._variances

    def _factor(self) -> None:
        """Form the covariance's factor and its variances, once."""
        if self._columns is not None:
            return
        space, pairing = self._space, self._pairing
        require_coordinates(space)
        scaling = self._covariance._known_scaling()
        if (
            scaling is not None
            and isinstance(space, CoordinateSpace)
            and isinstance(pairing, CoordinateSpace)
            and space.has_diagonal_metric
            and pairing.has_diagonal_metric
        ):
            scaling = np.broadcast_to(np.asarray(scaling, dtype=float), (space.dim,))
            metric = space.gram_diagonal()
            variances = scaling * pairing.gram_diagonal() / metric
            keep = variances > space.dim * np.finfo(float).eps * variances.max()
            order = np.flatnonzero(keep)[np.argsort(-variances[keep], kind="stable")]
            columns = []
            for i in order:
                c = np.zeros(space.dim)
                c[i] = np.sqrt(scaling[i] / metric[i])
                columns.append(space.from_components(c))
            self._columns = columns
            self._variances = variances[order]
            return
        covariance = np.asarray(self._reference.as_multivariate_normal().cov)
        values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
        keep = values > space.dim * np.finfo(float).eps * values.max()
        factor = vectors[:, keep] * np.sqrt(values[keep])
        # Rotate the factor so that its columns are orthogonal in the
        # pairing space: any rotation of a factor is a factor.
        require_coordinates(pairing)
        gram = factor.T @ pairing.apply_gram_to_columns(factor)
        variances, rotation = np.linalg.eigh(0.5 * (gram + gram.T))
        order = np.argsort(-variances, kind="stable")
        factor = factor @ rotation[:, order]
        self._columns = [space.from_components(c) for c in factor.T]
        self._variances = np.maximum(variances[order], 0.0)

    # ----------------------------------------------------------------- #
    #                          The free energy                          #
    # ----------------------------------------------------------------- #

    def evaluate_draw(
        self,
        target: Target,
        parameters: tuple,
        fluctuation: Any,
        probes: Sequence[Any],
        log_determinant: Any,
        /,
        *,
        gradient: bool,
    ) -> "DrawTerms":
        """The free energy's integrand at one draw of the reference, and its
        gradient in the parameters.

        For ``u_0 == m + xi``, it is
        ``Phi_ref(T u_0) + <G, xi> + <K G, G> / 2 - sum_l log det(I + A_l)``,
        with the determinants from *log_determinant*. The gradient is the
        reverse pass through the stages. The adjoints of ``u_L`` and of
        ``G`` start from the last terms, and each stage maps them back
        through the adjoints of its derivatives in the model and in its
        parameters, each one the operator algebra's own. What is
        hand-written is the order of the pass and the determinants' own
        gradients.

        Args:
            target: the residual potential and its reference, the one the
                family was built on.
            parameters: a vector of :attr:`parameter_space`.
            fluctuation: ``xi``, a centered draw of the reference.
            probes: for each stage, the probes *log_determinant* drew for it.
            log_determinant: a
                :class:`~pygeoinf.variational.determinants.LogDeterminant`.
            gradient: whether to compute the gradient too.

        Returns:
            The integrand, its two parts, and the gradient if asked for.

        Raises:
            EvaluationError: if the potential cannot be evaluated at the
                transported draw, so that a line search steps back.
        """
        space = self._space
        start = space.add(self._mean, fluctuation)
        u, force, log_det = start, space.zero(), 0.0
        records = []
        for stage, theta, stage_probes in zip(self._stages, parameters, probes):
            at = stage.at(theta, u)
            if stage.determinant_columns is not None:
                value, pairs = _sylvester(at, stage.determinant_columns, gradient=gradient)
            else:
                value, pairs = log_determinant.evaluate(
                    at, stage_probes, gradient=gradient
                )
            log_det += value
            records.append((at, pairs))
            force = space.add(force, at.force)
            u = at.position
        state = State(u)
        potential = target.value(state, gradient=gradient)
        if not np.isfinite(potential):
            raise EvaluationError(
                "The potential cannot be evaluated at a transported draw."
            )
        displacement = space.subtract(u, start)
        log_ratio = (
            space.inner_product(force, fluctuation)
            + 0.5 * space.inner_product(displacement, force)
            - log_det
        )
        if not gradient:
            return DrawTerms(potential, log_ratio, None, log_determinant=log_det)

        # The reverse pass. ``adjoint_u`` is the gradient in the current
        # position, ``adjoint_force`` the gradient in the summed force, which
        # every stage adds to and so passes back unchanged.
        adjoint_u = space.axpy(0.5, force, space.copy(target.gradient(state)))
        adjoint_force = space.axpy(0.5, displacement, space.copy(fluctuation))
        gradients: list[Any] = [None] * len(records)
        for index in reversed(range(len(records))):
            at, pairs = records[index]
            stage_space = at.stage.parameter_space
            pulled = space.add(self._covariance(adjoint_u), adjoint_force)
            theta_part, u_part = at.pull_back(pulled)
            det_theta, det_u = at.log_determinant_gradient(pairs)
            gradients[index] = stage_space.subtract(theta_part, det_theta)
            adjoint_u = space.add(adjoint_u, space.subtract(u_part, det_u))
        return DrawTerms(potential, log_ratio, tuple(gradients), log_determinant=log_det)

    def __repr__(self) -> str:
        return (
            f"TransportFamily(stages={len(self._stages)}, "
            f"contraction={self.contraction:g}, on {self._space!r})"
        )


class DrawTerms:
    """The free energy's integrand at one draw: ``Phi_ref`` at the transported
    draw, ``log dq/dnu`` there, and the gradient of their sum.

    Attributes:
        potential: ``Phi_ref(T u_0)``.
        log_ratio: ``log dq/dnu (T u_0)``, whose mean is ``KL(q || nu)``.
        gradient: the gradient of the sum in the parameters, or ``None``.
        log_determinant: ``sum_l log det(I + A_l)`` at the draw. Its spread
            over draws is how far from Gaussian the member is there.
    """

    __slots__ = ("potential", "log_ratio", "gradient", "log_determinant")

    def __init__(
        self,
        potential: float,
        log_ratio: float,
        gradient: Any,
        /,
        *,
        log_determinant: float = 0.0,
    ) -> None:
        self.potential = float(potential)
        self.log_ratio = float(log_ratio)
        self.gradient = gradient
        self.log_determinant = float(log_determinant)

    @property
    def value(self) -> float:
        """``Phi_ref + log dq/dnu``, the free energy's integrand."""
        return self.potential + self.log_ratio


# --------------------------------------------------------------------- #
#                                Stages                                 #
# --------------------------------------------------------------------- #


class _Stage:
    """A displacement built on a family: its scales and its parameter space."""

    def __init__(self, spec: Displacement, family: TransportFamily, /) -> None:
        self.spec = spec
        self.family = family
        pairing = family.pairing_space
        self.coupling_space = spec.coupling.parameter_space(pairing)
        self.span = spec.coupling.range_synthesis(pairing)
        if self.span is None:
            self.offset = _offset_synthesis(family, spec.offset_modes)
            self.reach = family.covariance_norm
            self.determinant_columns = None
        else:
            # The range's coordinates, whitened by the reference: the offset
            # is in them, and the response is applied to them.
            self.span, self.determinant_columns = _whitened_range(family, self.span)
            self.offset = LinearOperator.identity(self.span.domain)
            self.reach = 1.0
        self.parameter_space = DirectSum(
            [self.coupling_space, self.offset.domain, EuclideanSpace(1)],
            labels=("coupling", "offset", "sharpness"),
        )
        root = math.sqrt(self.reach)
        self.inner_scale = 1.0 / root
        self.outer_scale = family.contraction / (spec.response.lipschitz * root)
        self.sharpest = 1.0 / spec.resolution

    def scales(self, sharpness: Any, /) -> tuple[float, float, float]:
        """``c == kappa / sqrt(k)`` and ``a == rho / (kappa L sqrt(k))``, with
        ``kappa == 1/2 + (kappa_max - 1/2) s(eta)`` for the sharpness
        ``eta``, ``s`` the logistic function, and ``d log kappa / d eta``.

        ``kappa`` exceeds one half, so ``a`` is bounded, and with it the
        force: a stage cannot become linear in its offset by reading the
        field ever more coarsely. It is below ``kappa_max == 1 / w``, so the
        stage makes no feature narrower than the resolution ``w``.

        Raises:
            EvaluationError: for a sharpness that is not finite, which a line
                search then treats as a step too far.
        """
        eta = float(np.asarray(sharpness).reshape(-1)[0])
        if not math.isfinite(eta):
            raise EvaluationError(f"A stage's sharpness {eta:g} is not finite.")
        span = self.sharpest - 0.5
        share = 0.5 * (1.0 + math.tanh(0.5 * eta))
        kappa = 0.5 + span * share
        return (
            self.inner_scale * kappa,
            self.outer_scale / kappa,
            span * share * (1.0 - share) / kappa,
        )

    def initial_sharpness(self) -> float:
        """The sharpness at which ``kappa == 1``, or midway when the bound is
        below one."""
        span = self.sharpest - 0.5
        if span <= 0.5:
            return 0.0
        share = 0.5 / span
        return math.log(share / (1.0 - share))

    def initial_parameters(self) -> tuple:
        """Zero coupling parameters, a zero offset, and the sharpness of
        :meth:`initial_sharpness`."""
        pairing = self.family.pairing_space
        return (
            self.spec.coupling.initial_parameters(pairing),
            self.offset.domain.zero(),
            np.array([self.initial_sharpness()]),
        )

    def at(self, parameters: tuple, position: Any, /) -> "_StageAt | _ReducedStageAt":
        """The stage evaluated at a position."""
        if self.span is not None:
            return _ReducedStageAt(self, parameters, position)
        return _StageAt(self, parameters, position)


class _StageAt:
    """One stage at one position: the force, the displacement, and the
    derivatives the reverse pass and the determinants need.

    With ``z == c (W v + J b)`` and ``v == J u``, the force's representer is
    ``r == J* (a sigma(z))``, and its derivative in the position is
    ``R == a c J* M W J`` with ``M`` multiplication by ``sigma'(z)``. ``A ==
    K R`` is the operator whose determinant enters the free energy. The
    sharpness moves ``c`` and ``a`` in opposite directions, so
    ``a c`` and the contraction it certifies do not depend on it.
    """

    def __init__(self, stage: _Stage, parameters: tuple, position: Any, /) -> None:
        family = stage.family
        space, pairing = family.model_space, family.pairing_space
        inclusion = family.inclusion
        response = stage.spec.response
        coupling_parameters, offset, sharpness = parameters
        self.stage = stage
        self.parameters = parameters
        self.inner_scale, self.outer_scale, self._kappa_slope = stage.scales(sharpness)
        self.coupled = stage.spec.coupling.at(pairing, coupling_parameters)
        self.coupling = self.coupled.operator
        self.field = inclusion(position)
        argument = pairing.add(self.coupling(self.field), stage.offset(offset))
        self.argument = pairing.scale(self.inner_scale, argument)
        self.values = pointwise(pairing, response.value, self.argument)
        self.force = inclusion.adjoint(pairing.scale(self.outer_scale, self.values))
        self.displacement = family._covariance(self.force)
        self.position = space.add(position, self.displacement)
        self._slope_field: Any = None
        self._slope: LinearOperator | None = None

    @property
    def reading(self) -> Any:
        """``y == W J u``, all the force reads of the position."""
        return self.coupling(self.field)

    def reading_norm(self, y: Any, /) -> float:
        """The norm the stage's inverse problem contracts in."""
        return self.stage.family.pairing_space.norm(y)

    def reading_difference(self, y: Any, other: Any, /) -> Any:
        """``y - other``."""
        return self.stage.family.pairing_space.subtract(y, other)

    @property
    def slope_field(self) -> Any:
        """``sigma'(z)``, a field of the pairing space."""
        if self._slope_field is None:
            pairing = self.stage.family.pairing_space
            self._slope_field = pointwise(
                pairing, self.stage.spec.response.derivative, self.argument
            )
        return self._slope_field

    @property
    def slope(self) -> LinearOperator:
        """``M``, multiplication by ``sigma'(z)`` on the pairing space."""
        if self._slope is None:
            pairing = self.stage.family.pairing_space
            self._slope = multiplication(pairing, self.slope_field)
        return self._slope

    def _slope_adjoint(self, x: Any, /) -> Any:
        """``M* x``, without an operator where ``M`` is self-adjoint."""
        pairing = self.stage.family.pairing_space
        return multiplication_adjoint(pairing, self.slope_field, x)

    @property
    def model_space(self) -> HilbertSpace:
        """The model space."""
        return self.stage.family.model_space

    @property
    def contraction(self) -> float:
        """The family's contraction, which bounds ``||A||``."""
        return self.stage.family.contraction

    def covariance(self, x: Any, /) -> Any:
        """``K x``."""
        return self.stage.family._covariance(x)

    def force_derivative(self, w: Any, /) -> Any:
        """``R w``, the force's derivative in the position along *w*."""
        stage = self.stage
        inclusion = stage.family.inclusion
        pairing = stage.family.pairing_space
        image = multiply(pairing, self.slope_field, self.coupling(inclusion(w)))
        return inclusion.adjoint(
            pairing.scale(self.outer_scale * self.inner_scale, image)
        )

    def force_derivative_adjoint(self, v: Any, /) -> Any:
        """``R* v``, the adjoint of :meth:`force_derivative` in the model
        space's metric."""
        stage = self.stage
        inclusion = stage.family.inclusion
        pairing = stage.family.pairing_space
        image = self.coupling.adjoint(self._slope_adjoint(inclusion(v)))
        return inclusion.adjoint(
            pairing.scale(self.outer_scale * self.inner_scale, image)
        )

    def tangent(self) -> LinearOperator:
        """``I + K R``, the stage's derivative in the position."""
        stage = self.stage
        family = stage.family
        inclusion = family.inclusion
        derivative = (self.outer_scale * self.inner_scale) * (
            inclusion.adjoint @ self.slope @ self.coupling @ inclusion
        )
        return LinearOperator.identity(family.model_space) + family._covariance @ derivative

    def pull_back(self, s: Any, /) -> tuple[tuple, Any]:
        """The gradients of ``(theta, u) -> <s, r(theta, u)>`` in the stage's
        parameters and in the position.

        Args:
            s: a vector of the model space.

        Returns:
            The gradient in the parameters, and the one in the position.
        """
        stage = self.stage
        family = stage.family
        pairing, inclusion = family.pairing_space, family.inclusion
        q = inclusion(s)
        y = pairing.scale(self.outer_scale, self._slope_adjoint(q))
        (coupling, offset, sharpness), position = self._through_argument(y)
        # ``a`` falls as ``1 / kappa``: the force's own share of the
        # sharpness's gradient, besides the share through ``z``.
        direct = self._kappa_slope * self.outer_scale * pairing.inner_product(q, self.values)
        return (coupling, offset, sharpness - direct), position

    def log_determinant_gradient(self, pairs: Sequence[tuple[float, Any, Any]], /) -> tuple[tuple, Any]:
        """The gradients of ``sum_i c_i <R w_i, v_i>`` in the stage's
        parameters and in the position, with each ``w_i`` and ``v_i`` held.

        A determinant's gradient takes this form; see
        :mod:`~pygeoinf.variational.determinants`. The pairing is
        ``a c <M W J w, J v>_H``. It depends on the position and on the
        offset through ``sigma'(z)``, which brings in ``sigma''``, and on the
        coupling also directly.

        Args:
            pairs: the weights and the vectors ``w_i`` and ``v_i``.

        Returns:
            The gradient in the parameters, and the one in the position.
        """
        stage = self.stage
        family = stage.family
        pairing, inclusion = family.pairing_space, family.inclusion
        response = stage.spec.response
        coupling_space = stage.coupling_space
        factor = self.outer_scale * self.inner_scale
        curvature = None
        if not response.is_linear:
            curvature = pointwise(pairing, response.second_derivative, self.argument)
        argument_gradient = pairing.zero()
        coupling_gradient = coupling_space.zero()
        for weight, w, v in pairs:
            q = inclusion(v)
            moved = inclusion(w)
            if curvature is not None:
                bent = multiply(pairing, curvature, self.coupling(moved))
                argument_gradient = pairing.axpy(
                    weight * factor,
                    multiplication_adjoint(pairing, bent, q),
                    argument_gradient,
                )
            direct = self.coupled.parameter_gradient(moved, self._slope_adjoint(q))
            coupling_gradient = coupling_space.axpy(
                weight * factor, direct, coupling_gradient
            )
        theta, u = self._through_argument(argument_gradient)
        theta = (coupling_space.add(theta[0], coupling_gradient), theta[1], theta[2])
        return theta, u

    def _through_argument(self, y: Any, /) -> tuple[tuple, Any]:
        """The gradients in the parameters and the position of a functional
        whose gradient in ``z`` is *y*, through ``z == c (W J u + J b)``.
        ``z`` is proportional to ``kappa``, so its derivative in the
        sharpness is ``z d log kappa / d eta``."""
        stage = self.stage
        family = stage.family
        pairing, inclusion = family.pairing_space, family.inclusion
        sharpness = np.array(
            [self._kappa_slope * pairing.inner_product(y, self.argument)]
        )
        scaled = pairing.scale(self.inner_scale, y)
        coupling = self.coupled.parameter_gradient(self.field, scaled)
        offset = stage.offset.adjoint(scaled)
        position = inclusion.adjoint(self.coupling.adjoint(scaled))
        return (coupling, offset, sharpness), position


class _ReducedStageAt:
    """One stage of a coupling of finite rank, at one position.

    With ``P`` the stage's span, the coupling's range whitened by the
    reference, and ``N`` the coupling's matrix, the stage reads the
    coordinates ``x == P* J u`` and moves the model by
    ``K J* P a sigma(z)``, ``z == c (N x + e)``, the response applied to
    each coordinate. Its force's derivative is ``R == a c J* P S N P* J``
    with ``S`` the diagonal of ``sigma'(z)``, and everything it does lies
    along ``P``.
    """

    def __init__(self, stage: _Stage, parameters: tuple, position: Any, /) -> None:
        family = stage.family
        space = family.model_space
        response = stage.spec.response
        coupling_parameters, offset, sharpness = parameters
        self.stage = stage
        self.parameters = parameters
        self.inner_scale, self.outer_scale, self._kappa_slope = stage.scales(sharpness)
        self.coupled = stage.spec.coupling.at(family.pairing_space, coupling_parameters)
        self.matrix = self.coupled.matrix
        self.coordinates = self._read(position)
        self.offset = np.asarray(offset, dtype=float)
        self.argument = self.inner_scale * (self.matrix @ self.coordinates + self.offset)
        self.values = np.asarray(response.value(self.argument), dtype=float)
        self.slope = np.asarray(response.derivative(self.argument), dtype=float)
        self.force = self._write(self.outer_scale * self.values)
        self.displacement = family._covariance(self.force)
        self.position = space.add(position, self.displacement)

    def _read(self, u: Any, /) -> np.ndarray:
        """``P* J u``."""
        family = self.stage.family
        return np.asarray(self.stage.span.adjoint(family.inclusion(u)), dtype=float)

    def _write(self, coordinates: np.ndarray, /) -> Any:
        """``J* P c``, a vector of the model space."""
        family = self.stage.family
        return family.inclusion.adjoint(self.stage.span(coordinates))

    @property
    def reading(self) -> np.ndarray:
        """``N P* J u``, all the force reads of the position."""
        return self.matrix @ self.coordinates

    def reading_norm(self, y: np.ndarray, /) -> float:
        """The norm the stage's inverse problem contracts in."""
        return float(np.linalg.norm(y))

    def reading_difference(self, y: np.ndarray, other: np.ndarray, /) -> np.ndarray:
        """``y - other``."""
        return y - other

    @property
    def model_space(self) -> HilbertSpace:
        """The model space."""
        return self.stage.family.model_space

    @property
    def contraction(self) -> float:
        """The family's contraction, which bounds the spectral radius of
        ``A``."""
        return self.stage.family.contraction

    def covariance(self, x: Any, /) -> Any:
        """``K x``."""
        return self.stage.family._covariance(x)

    def force_derivative(self, w: Any, /) -> Any:
        """``R w``."""
        factor = self.outer_scale * self.inner_scale
        return self._write(factor * self.slope * (self.matrix @ self._read(w)))

    def force_derivative_adjoint(self, v: Any, /) -> Any:
        """``R* v``."""
        factor = self.outer_scale * self.inner_scale
        return self._write(factor * (self.matrix.T @ (self.slope * self._read(v))))

    def tangent(self) -> LinearOperator:
        """``I + K R``, the stage's derivative in the position."""
        family = self.stage.family
        coordinates = EuclideanSpace(self.matrix.shape[0])
        factor = self.outer_scale * self.inner_scale
        middle = LinearOperator.from_matrix(
            coordinates,
            coordinates,
            factor * (self.slope[:, None] * self.matrix),
            form="components",
        )
        read = self.stage.span.adjoint @ family.inclusion
        write = family.inclusion.adjoint @ self.stage.span
        return LinearOperator.identity(family.model_space) + family._covariance @ (
            write @ middle @ read
        )

    def pull_back(self, s: Any, /) -> tuple[tuple, Any]:
        """The gradients of ``(theta, u) -> <s, r(theta, u)>`` in the stage's
        parameters and in the position.

        Args:
            s: a vector of the model space.

        Returns:
            The gradient in the parameters, and the one in the position.
        """
        seen = self._read(s)
        y = self.outer_scale * self.slope * seen
        (coupling, offset, sharpness), position = self._through_argument(y)
        direct = self._kappa_slope * self.outer_scale * float(seen @ self.values)
        return (coupling, offset, sharpness - direct), position

    def log_determinant_gradient(
        self, pairs: Sequence[tuple[float, Any, Any]], /
    ) -> tuple[tuple, Any]:
        """The gradients of ``sum_i c_i <R w_i, v_i>`` in the stage's
        parameters and in the position, with each ``w_i`` and ``v_i`` held.

        The pairing is ``a c (P* J v) . S N P* J w``, which depends on the
        position, the offset and the sharpness through ``sigma'(z)``, and on
        the coupling also directly.

        Args:
            pairs: the weights and the vectors ``w_i`` and ``v_i``.

        Returns:
            The gradient in the parameters, and the one in the position.
        """
        response = self.stage.spec.response
        factor = self.outer_scale * self.inner_scale
        curvature = (
            None
            if response.is_linear
            else np.asarray(response.second_derivative(self.argument), dtype=float)
        )
        argument_gradient = np.zeros_like(self.argument)
        coupling_space = self.stage.coupling_space
        coupling_gradient = coupling_space.zero()
        for weight, w, v in pairs:
            moved = self._read(w)
            seen = self._read(v)
            if curvature is not None:
                argument_gradient += weight * factor * seen * curvature * (
                    self.matrix @ moved
                )
            coupling_gradient = coupling_space.axpy(
                weight * factor,
                self.coupled.matrix_gradient(moved, self.slope * seen),
                coupling_gradient,
            )
        theta, u = self._through_argument(argument_gradient)
        theta = (coupling_space.add(theta[0], coupling_gradient), theta[1], theta[2])
        return theta, u

    def _through_argument(self, y: np.ndarray, /) -> tuple[tuple, Any]:
        """The gradients in the parameters and the position of a functional
        whose gradient in ``z`` is *y*, through ``z == c (N P* J u + e)``."""
        scaled = self.inner_scale * y
        coupling = self.coupled.matrix_gradient(self.coordinates, scaled)
        sharpness = np.array([self._kappa_slope * float(y @ self.argument)])
        position = self._write(self.matrix.T @ scaled)
        return (coupling, scaled, sharpness), position


# --------------------------------------------------------------------- #
#                              Internals                                #
# --------------------------------------------------------------------- #


def _as_gaussian_reference(reference: Any, /) -> GaussianReference:
    """A Gaussian reference, taking a plain Gaussian as the prior and its own.

    Raises:
        TypeError: for anything else, a mixture reference among them.
    """
    if isinstance(reference, GaussianReference):
        return reference
    if isinstance(reference, GaussianMeasure):
        return GaussianReference.from_prior(reference)
    raise TypeError(
        "A transport family is built on a GaussianReference or a Gaussian prior, "
        f"not a {type(reference).__name__}; a mixture has no single "
        "Cameron-Martin space to move in."
    )


def _pairing_space(space: HilbertSpace, /) -> HilbertSpace:
    """The ``L2`` space over a model space's fields: its order-zero version,
    the space itself when it has no order, or a Euclidean space as it is.

    Raises:
        TypeError: for a space with no pointwise values.
    """
    if isinstance(space, EuclideanSpace):
        return space
    if not isinstance(space, HilbertModule):
        raise TypeError(
            f"A transport family applies its response pointwise, and {space!r} has "
            "no pointwise values: it is neither a HilbertModule nor a "
            "EuclideanSpace."
        )
    if hasattr(space, "with_order"):
        lebesgue = space.with_order(0.0)
        return space if lebesgue == space else lebesgue
    return space


def _whitened_range(family: "TransportFamily", span: LinearOperator, /) -> tuple:
    """For a coupling of range ``P``, the range's coordinates whitened by the
    reference, and the covariance's factor along them.

    With ``G == P* C P == U diag(g) U^T`` and ``C == J K J*``, the reference's
    covariance on the range, the whitened range is ``F == P U g^(-1/2)``:
    under the reference ``F* J u`` is standard normal, and the stage applies
    its matrix and response to these coordinates. The vectors
    ``xi_i == K J* F e_i`` factor the covariance together with others that
    ``F* J`` does not see. A stage of this range reads nothing along the
    others, so its determinant is exactly that of Sylvester's matrix on
    these alone.

    Raises:
        ValueError: if the reference does not vary along a direction of the
            range: the coordinate along it cannot be whitened.
    """
    inclusion = family.inclusion
    count = span.domain.dim
    lifted = [
        family._covariance(inclusion.adjoint(span(e))) for e in np.eye(count)
    ]
    seen = [inclusion(x) for x in lifted]
    pairings = np.array([[span.adjoint(x)[i] for x in seen] for i in range(count)])
    values, vectors = np.linalg.eigh(0.5 * (pairings + pairings.T))
    if not values[-1] > 0.0 or values[0] <= 1e-12 * values[-1]:
        raise ValueError(
            "The reference does not vary along a direction of the coupling's "
            "range, relative to its largest variance there, "
            f"{values[0]:.3g} against {values[-1]:.3g}: drop the functional "
            "that reads it."
        )
    weights = vectors / np.sqrt(values)
    space = family.model_space
    columns = []
    for column in weights.T:
        xi = space.zero()
        for weight, x in zip(column, lifted):
            xi = space.axpy(float(weight), x, xi)
        columns.append(xi)
    coordinates = EuclideanSpace(count)
    whitened = LinearOperator.from_callables(
        coordinates,
        span.codomain,
        lambda c: span(weights @ np.asarray(c, dtype=float)),
        adjoint=lambda a: weights.T @ np.asarray(span.adjoint(a), dtype=float),
    )
    return whitened, columns


def _offset_synthesis(family: "TransportFamily", count: int, /) -> LinearOperator:
    """The offset ``J b`` from its parameters: the Laplacian's leading
    *count* eigenfunctions on the pairing space, or ``J`` itself on a space
    without Laplacian eigenvalues."""
    pairing = family.pairing_space
    if getattr(pairing, "laplacian_eigenvalues", None) is None:
        return family.inclusion
    return _synthesis(pairing, _leading_modes(pairing, count))


def _require_pointwise(space: HilbertSpace, /) -> None:
    """Refuse a pairing space with no pointwise values.

    Raises:
        TypeError: for such a space.
    """
    if not isinstance(space, (HilbertModule, EuclideanSpace)):
        raise TypeError(
            f"The pairing space {space!r} has no pointwise values: it is neither "
            "a HilbertModule nor a EuclideanSpace."
        )


def _inclusion(space: HilbertSpace, pairing: HilbertSpace, /) -> LinearOperator:
    """``J``: the identity on the vectors, from the model space's metric to
    the pairing space's.

    Raises:
        ValueError: if the two spaces do not hold the same vectors.
    """
    if pairing == space:
        return LinearOperator.identity(space)
    if not pairing.shares_vectors_with(space):
        raise ValueError(
            f"The pairing space {pairing!r} does not hold the model space's vectors."
        )
    return LinearOperator.from_formal_adjoint(
        space, pairing, LinearOperator.identity(pairing)
    )


def _covariance_norm(
    covariance: LinearOperator,
    space: HilbertSpace,
    pairing: HilbertSpace,
    inclusion: LinearOperator,
    /,
) -> float:
    """``||J K J*||`` on the pairing space.

    From the spectrum, when ``K`` scales components and both metrics are
    diagonal in the same basis: ``J K J*`` then scales the components by
    ``k g_H / g_X``. From the dense matrix's generalized eigenvalues
    otherwise.

    Raises:
        TypeError: if the pairing space has no coordinates.
    """
    from scipy.linalg import eigh

    scaling = covariance._known_scaling()
    if (
        scaling is not None
        and isinstance(space, CoordinateSpace)
        and isinstance(pairing, CoordinateSpace)
        and space.has_diagonal_metric
        and pairing.has_diagonal_metric
    ):
        ratio = pairing.gram_diagonal() / space.gram_diagonal()
        return float(np.max(np.abs(np.asarray(scaling) * ratio)))
    require_coordinates(pairing)
    operator = inclusion @ covariance @ inclusion.adjoint
    galerkin = operator.matrix(form="galerkin")
    values = eigh(
        0.5 * (galerkin + galerkin.T), pairing.gram_matrix(), eigvals_only=True
    )
    return float(values[-1])
