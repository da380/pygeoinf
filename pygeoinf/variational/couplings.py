"""
The couplings of a displacement: the bounded linear operator ``W`` in the
force ``sigma(W u + b)``, chosen from a family indexed by parameters.

A coupling acts on the pairing space, the ``L2`` space over the model's
fields. Evaluated at parameters (:meth:`Coupling.at`), it supplies:

* the operator, with its adjoint;
* the derivative of ``theta -> W(theta) v`` for a fixed field ``v``, with its
  adjoint, and that adjoint's value at a field directly
  (:meth:`CouplingAt.parameter_gradient`);
* a guarantee that ``||W(theta)|| <= 1`` for every parameter.

The family scales the coupling to the contraction it certifies. So the bound
is built into how the parameters are read, not imposed as a constraint on
them, and an optimizer may move the parameters anywhere.

A coupling holds no space. Its methods take the pairing space as their
first argument, so one coupling can serve every stage and every
resolution. Which couplings make good families is still open, so this
module is kept as a set of interchangeable pieces.

* :class:`SpectralCoupling` is a function of the Laplacian,
  ``W == f(-Delta)``: the operators that commute with the domain's
  isometries, convolution with an isotropic kernel. ``f`` is a pointwise
  constant plus a sum of heat kernels at fixed lengths, so its parameters do
  not depend on the discretization.
* :class:`SandwichCoupling` is ``M_alpha f(-Delta) M_beta``: the same filter,
  reading the field with the weight ``beta`` and acting with the weight
  ``alpha``. Both weights are smooth fields in ``(0, 1)``, given by a fixed
  number of the Laplacian's leading modes, so the kernel
  ``alpha(x) k(x, y) beta(y)`` is no longer stationary.
* :class:`SubspaceCoupling` reads the field through a few given linear
  functionals and acts along their representers. Where the data depend on
  the field only through such functionals, the posterior differs from the
  prior only through them, and a stage built on them moves the field as a
  function of their values. Its parameters are as many as the functionals'
  square, or as the functionals when they are shaped independently, on
  every grid.
* :class:`DenseCoupling` couples every component to every other, for small
  problems and checks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

from ..algebra.direct_sum import DirectSum, RowLinearOperator
from ..algebra.operators import LinearOperator, require_coordinates
from ..algebra.spaces import CoordinateSpace, EuclideanSpace, HilbertSpace
from ._fields import multiplication, multiplication_adjoint, multiply, pointwise

__all__ = [
    "Coupling",
    "CouplingAt",
    "DenseCoupling",
    "SandwichCoupling",
    "SpectralCoupling",
    "SubspaceCoupling",
]


class CouplingAt(ABC):
    """A coupling at fixed parameters: its operator and its derivative in the
    parameters, with what they share computed once."""

    @property
    @abstractmethod
    def operator(self) -> LinearOperator:
        """``W(theta)``, with its adjoint, of norm at most one."""

    @abstractmethod
    def parameter_derivative(self, field: Any, /) -> LinearOperator:
        """The derivative of ``theta -> W(theta) v`` for a fixed field ``v``.

        Args:
            field: ``v``, a field of the pairing space.

        Returns:
            The linear operator from the parameter space to the pairing
            space, with its adjoint.
        """

    def parameter_gradient(self, field: Any, direction: Any, /) -> Any:
        """The gradient of ``theta -> <W(theta) v, a>`` in the parameters:
        the derivative's adjoint at ``a``, which a coupling may compute
        without building the derivative.

        Args:
            field: ``v``.
            direction: ``a``, a field of the pairing space.

        Returns:
            A vector of the parameter space.
        """
        return self.parameter_derivative(field).adjoint(direction)

    @property
    def matrix(self) -> np.ndarray:
        """For a coupling of finite rank, ``N`` in ``W == P N P*``.

        Raises:
            TypeError: for a coupling of full rank.
        """
        raise TypeError(f"{type(self).__name__} is not of finite rank.")

    def matrix_gradient(self, values: np.ndarray, weights: np.ndarray, /) -> Any:
        """For a coupling of finite rank, the gradient of
        ``theta -> w . N(theta) v`` in the parameters, for coordinates ``v``
        and ``w`` on the range.

        Args:
            values: ``v``.
            weights: ``w``.

        Returns:
            A vector of the parameter space.

        Raises:
            TypeError: for a coupling of full rank.
        """
        raise TypeError(f"{type(self).__name__} is not of finite rank.")


class Coupling(ABC):
    """A family of linear operators ``W(theta)`` on the pairing space, each
    of norm at most one."""

    @abstractmethod
    def parameter_space(self, space: HilbertSpace, /) -> HilbertSpace:
        """Where the parameters live, for couplings on *space*.

        Args:
            space: the pairing space.

        Returns:
            The parameter space.
        """

    @abstractmethod
    def at(self, space: HilbertSpace, parameters: Any, /) -> CouplingAt:
        """The coupling at fixed parameters.

        Args:
            space: the pairing space.
            parameters: a vector of :meth:`parameter_space`.

        Returns:
            The operator and its derivative there.
        """

    def operator(self, space: HilbertSpace, parameters: Any, /) -> LinearOperator:
        """``W(theta)``.

        Args:
            space: the pairing space.
            parameters: a vector of :meth:`parameter_space`.

        Returns:
            The operator on *space*.
        """
        return self.at(space, parameters).operator

    def parameter_derivative(
        self, space: HilbertSpace, parameters: Any, field: Any, /
    ) -> LinearOperator:
        """The derivative of ``theta -> W(theta) v`` at the parameters.

        Args:
            space: the pairing space.
            parameters: where the derivative is taken.
            field: ``v``, a vector of *space*.

        Returns:
            The linear operator from the parameter space to *space*.
        """
        return self.at(space, parameters).parameter_derivative(field)

    def range_synthesis(self, space: HilbertSpace, /) -> LinearOperator | None:
        """For a coupling of finite rank, ``P`` with ``W == P N P*`` for every
        parameter, ``P`` an isometry from ``R^r`` and ``||N|| <= 1``; ``None``,
        the default, for one of full rank.

        A stage on a coupling of finite rank acts only along ``P``: it
        whitens the range's coordinates by the reference, applies ``N`` and
        its response to them on ``R^r`` rather than at every point, so its
        force lies along ``P``; and its determinant is exactly one of size
        ``r``. Its
        :class:`CouplingAt` gives ``N`` and its gradient
        (:attr:`CouplingAt.matrix`, :meth:`CouplingAt.matrix_gradient`).

        Args:
            space: the pairing space.

        Returns:
            ``P``, or ``None``.
        """
        return None

    def initial_parameters(self, space: HilbertSpace, /) -> Any:
        """The parameters a fit starts from: zero.

        Args:
            space: the pairing space.

        Returns:
            A vector of :meth:`parameter_space`.
        """
        return self.parameter_space(space).zero()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


# --------------------------------------------------------------------- #
#                                 Dense                                 #
# --------------------------------------------------------------------- #


class DenseCoupling(Coupling):
    """Every component coupled to every other, ``W == M / sqrt(1 + ||M||_F^2)``.

    ``M`` is a square matrix of parameters acting on the components of an
    orthonormal basis. In that basis the operator norm is the matrix's
    spectral norm, at most its Frobenius norm, so ``||W|| < 1`` for every
    ``M``. The parameter count is the square of the dimension and depends on
    the discretization, so this coupling is for small problems and for
    checks, not for refinement.

    Raises:
        TypeError: from its methods, on a space without an orthonormal basis.
    """

    def parameter_space(self, space: HilbertSpace, /) -> EuclideanSpace:
        """The entries of ``M``, row by row.

        Args:
            space: the pairing space.

        Returns:
            A Euclidean space of the dimension's square.

        Raises:
            TypeError: if *space* has no orthonormal basis.
        """
        _require_orthonormal(space)
        return EuclideanSpace(space.dim * space.dim)

    def at(self, space: HilbertSpace, parameters: Any, /) -> CouplingAt:
        """The coupling for the entries of ``M``.

        Args:
            space: the pairing space.
            parameters: the entries of ``M``.

        Returns:
            The operator and its derivative.

        Raises:
            TypeError: if *space* has no orthonormal basis.
        """
        _require_orthonormal(space)
        return _DenseAt(space, np.asarray(parameters, dtype=float))

    def __repr__(self) -> str:
        return "DenseCoupling()"


class _DenseAt(CouplingAt):
    """A dense coupling at fixed entries."""

    def __init__(self, space: HilbertSpace, parameters: np.ndarray, /) -> None:
        self._space = space
        self._matrix = parameters.reshape(space.dim, space.dim)
        self._normalization = float(np.sqrt(1.0 + np.sum(self._matrix**2)))
        scaled = self._matrix / self._normalization

        def value(v: Any) -> Any:
            return space.from_components(scaled @ space.to_components(v))

        def adjoint(a: Any) -> Any:
            return space.from_components(scaled.T @ space.to_components(a))

        self._operator = LinearOperator.from_callables(space, space, value, adjoint=adjoint)

    @property
    def operator(self) -> LinearOperator:
        """``M / s``."""
        return self._operator

    def parameter_derivative(self, field: Any, /) -> LinearOperator:
        """``dM -> (dM / s - M <M, dM>_F / s^3) c``, with ``c`` the field's
        components."""
        space = self._space
        matrix, s = self._matrix, self._normalization
        components = space.to_components(field)
        image = matrix @ components

        def value(delta: np.ndarray) -> Any:
            step = np.asarray(delta, dtype=float).reshape(matrix.shape)
            pairing = float(np.sum(matrix * step))
            return space.from_components(step @ components / s - image * pairing / s**3)

        return LinearOperator.from_callables(
            EuclideanSpace(matrix.size),
            space,
            value,
            adjoint=lambda a: self.parameter_gradient(field, a),
        )

    def parameter_gradient(self, field: Any, direction: Any, /) -> np.ndarray:
        """``c_a c_v^T / s - M (c_a . M c_v) / s^3``, flattened."""
        space = self._space
        matrix, s = self._matrix, self._normalization
        components = space.to_components(field)
        weights = space.to_components(direction)
        result = np.outer(weights, components) / s - matrix * (
            float(weights @ (matrix @ components)) / s**3
        )
        return result.reshape(-1)


# --------------------------------------------------------------------- #
#                               Subspace                                #
# --------------------------------------------------------------------- #


class SubspaceCoupling(Coupling):
    """``W == Q N Q*``, with ``Q`` an orthonormal basis of the representers of
    given linear functionals and ``N`` a matrix of norm below one.

    Given functionals ``l_1, ..., l_k`` of the model, ``Q`` is an
    ``L2``-orthonormal basis of their representers on the pairing space, so
    ``Q* v`` holds the functionals' values in an orthonormal frame. A stage
    built on the coupling reads the model only through these values and
    moves it only along the reference's covariance applied to the
    representers. Every member of its family then differs from the
    reference only through the functionals: the reference's conditional law
    given their values is kept. That is the structure of a posterior whose
    data see the field only through the functionals, and it is exact for
    one.

    A stage does not apply ``N`` in the frame of ``Q`` but in the same
    range's coordinates whitened by the reference, which are independent
    and of unit variance under it (see
    :mod:`~pygeoinf.variational.transport`). So ``N`` reads every
    coordinate on the scale of its own spread.

    ``N == M (I + M^T M)^(-1/2)`` for a free matrix ``M``. Its singular
    values are ``s / sqrt(1 + s^2) < 1`` for those ``s`` of ``M``, so every
    direction may approach the full contraction at once. With *independent*,
    ``N`` is diagonal, ``N_ii == m_i / sqrt(1 + m_i^2)``, and each coordinate
    is shaped on its own: ``k`` parameters in place of ``k^2``.

    Where the functionals are bounded on ``L2``, their representers are
    functions, and the family is the same on every grid: build it from each
    grid's own operator, and its parameters carry over. A functional read by
    quadrature at a fixed number of points is not of this kind: its
    representer is a sum of point evaluations, which grows sharper as the
    grid is refined. A smooth window, or a quadrature that refines with the
    grid, is.

    Args:
        functionals: a linear operator from the model space, or from the
            pairing space, to a space of dimension ``k``, whose components
            are the functionals; the linear part of a forward problem, for
            instance.
        independent: make ``N`` diagonal.

    Raises:
        TypeError: if the operator is not linear, or its domain has no
            coordinates.
        ValueError: from its methods, on a pairing space that does not hold
            the operator's domain's vectors, or if the functionals vanish.
    """

    def __init__(
        self, functionals: LinearOperator, /, *, independent: bool = False
    ) -> None:
        if not isinstance(functionals, LinearOperator):
            raise TypeError(
                "A subspace coupling is built on a LinearOperator, not a "
                f"{type(functionals).__name__}."
            )
        require_coordinates(functionals.domain)
        self._functionals = functionals
        self._independent = bool(independent)
        self._frames: dict[int, tuple[HilbertSpace, np.ndarray, np.ndarray]] = {}

    @property
    def functionals(self) -> LinearOperator:
        """The operator whose components are the functionals."""
        return self._functionals

    @property
    def independent(self) -> bool:
        """Whether ``N`` is diagonal."""
        return self._independent

    def rank(self, space: HilbertSpace, /) -> int:
        """The number of independent functionals, ``k``.

        Args:
            space: the pairing space.

        Returns:
            ``k``.
        """
        return self._frame(space)[0].shape[1]

    def parameter_space(self, space: HilbertSpace, /) -> EuclideanSpace:
        """The entries of the ``k x k`` matrix ``M``, row by row, or its
        diagonal when the coupling is independent.

        Args:
            space: the pairing space.

        Returns:
            A Euclidean space of dimension ``k^2``, or ``k``.
        """
        k = self.rank(space)
        return EuclideanSpace(k if self._independent else k * k)

    def range_synthesis(self, space: HilbertSpace, /) -> LinearOperator:
        """``Q``, the representers' orthonormal basis: a stage built on this
        coupling acts only along the functionals, its offset has ``k``
        coefficients and its determinant is one of size ``k``, on every
        grid.

        Args:
            space: the pairing space.

        Returns:
            ``Q``, from ``R^k`` into the pairing space.
        """
        basis, reading = self._frame(space)
        coefficients = EuclideanSpace(basis.shape[1])
        return LinearOperator.from_callables(
            coefficients,
            space,
            lambda e: space.from_components(basis @ e),
            adjoint=lambda a: reading.T @ space.to_components(a),
        )

    def at(self, space: HilbertSpace, parameters: Any, /) -> CouplingAt:
        """The coupling for the parameters.

        Args:
            space: the pairing space.
            parameters: the entries of ``M``, or its diagonal.

        Returns:
            The operator and its derivative.
        """
        basis, reading = self._frame(space)
        k = basis.shape[1]
        parameters = np.asarray(parameters, dtype=float)
        normalized = (
            _DiagonalNormalized(parameters)
            if self._independent
            else _Normalized(parameters.reshape(k, k))
        )
        return _SubspaceAt(space, basis, reading, normalized)

    def _frame(self, space: HilbertSpace, /) -> tuple[np.ndarray, np.ndarray]:
        """``Q``'s components, and those of ``G Q``, which read ``Q* v`` off a
        field's components; formed once per pairing space."""
        cached = self._frames.get(id(space))
        if cached is not None and cached[0] is space:
            return cached[1], cached[2]
        domain = self._functionals.domain
        if not (space == domain or space.shares_vectors_with(domain)):
            raise ValueError(
                f"The pairing space {space!r} does not hold the vectors of the "
                f"functionals' domain {domain!r}."
            )
        if not isinstance(space, CoordinateSpace):
            raise TypeError(f"A subspace coupling needs coordinates; {space!r} has none.")
        codomain = self._functionals.codomain
        adjoint = self._functionals.adjoint
        representers = np.column_stack(
            [
                domain.to_components(adjoint(codomain.from_components(e)))
                for e in np.eye(codomain.dim)
            ]
        )
        # From representers in the model's metric to representers in the
        # pairing space's: both read the same functional.
        if space != domain:
            representers = space.solve_gram_to_columns(
                domain.apply_gram_to_columns(representers)
            )
        gram = representers.T @ space.apply_gram_to_columns(representers)
        values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
        if not values.size or values[-1] <= 0.0:
            raise ValueError("The functionals of a subspace coupling vanish.")
        keep = values > 1e-12 * values[-1]
        basis = representers @ (vectors[:, keep] / np.sqrt(values[keep]))
        reading = space.apply_gram_to_columns(basis)
        self._frames[id(space)] = (space, basis, reading)
        return basis, reading

    def __repr__(self) -> str:
        independent = ", independent=True" if self._independent else ""
        count = self._functionals.codomain.dim
        return f"SubspaceCoupling(functionals={count}{independent})"


class _Normalized:
    """``N == M (I + M^T M)^(-1/2)``, with its derivative and gradient in
    ``M``.

    With ``S == I + M^T M == V diag(d) V^T``, the derivative of ``S^(-1/2)``
    along ``dS`` is ``V (D o (V^T dS V)) V^T``, ``D`` holding the divided
    differences of ``t -> t^(-1/2)`` at the eigenvalues.
    """

    def __init__(self, matrix: np.ndarray, /) -> None:
        k = matrix.shape[0]
        values, vectors = np.linalg.eigh(np.eye(k) + matrix.T @ matrix)
        root = values**-0.5
        self.free = matrix
        self._vectors = vectors
        self._inverse_root = (vectors * root) @ vectors.T
        self.matrix = matrix @ self._inverse_root
        upper, lower = np.meshgrid(values, values, indexing="ij")
        gap = upper - lower
        close = np.abs(gap) <= 1e-10 * np.maximum(upper, lower)
        self._differences = np.where(
            close,
            -0.5 * upper**-1.5,
            (upper**-0.5 - lower**-0.5) / np.where(close, 1.0, gap),
        )

    @property
    def size(self) -> int:
        """The number of parameters."""
        return self.free.size

    def _through_root(self, x: np.ndarray, /) -> np.ndarray:
        """``V (D o (V^T x V)) V^T``."""
        v = self._vectors
        return v @ (self._differences * (v.T @ x @ v)) @ v.T

    def derivative(self, step: np.ndarray, /) -> np.ndarray:
        """``dN`` for the step ``dM``, given flat."""
        m = self.free
        step = np.asarray(step, dtype=float).reshape(m.shape)
        return step @ self._inverse_root + m @ self._through_root(step.T @ m + m.T @ step)

    def gradient(self, values: np.ndarray, weights: np.ndarray, /) -> np.ndarray:
        """The gradient in ``M`` of ``w . N v``, flat."""
        m = self.free
        z = self._through_root(m.T @ np.outer(weights, values))
        return (np.outer(weights, self._inverse_root @ values) + m @ (z + z.T)).reshape(-1)


class _DiagonalNormalized:
    """``N == diag(m / sqrt(1 + m^2))``, with its derivative and gradient."""

    def __init__(self, diagonal: np.ndarray, /) -> None:
        self.free = diagonal
        self._slope = (1.0 + diagonal**2) ** -1.5
        self.matrix = np.diag(diagonal / np.sqrt(1.0 + diagonal**2))

    @property
    def size(self) -> int:
        """The number of parameters."""
        return self.free.size

    def derivative(self, step: np.ndarray, /) -> np.ndarray:
        """``dN`` for the step ``dm``."""
        return np.diag(self._slope * np.asarray(step, dtype=float))

    def gradient(self, values: np.ndarray, weights: np.ndarray, /) -> np.ndarray:
        """The gradient in ``m`` of ``w . N v``."""
        return self._slope * weights * values


class _SubspaceAt(CouplingAt):
    """A subspace coupling at fixed parameters."""

    def __init__(
        self,
        space: HilbertSpace,
        basis: np.ndarray,
        reading: np.ndarray,
        normalized: "_Normalized | _DiagonalNormalized",
        /,
    ) -> None:
        self._space = space
        self._basis = basis
        self._reading = reading
        self._normalized = normalized
        matrix = normalized.matrix

        def value(v: Any) -> Any:
            return space.from_components(basis @ (matrix @ self._read(v)))

        def adjoint(a: Any) -> Any:
            return space.from_components(basis @ (matrix.T @ self._read(a)))

        self._operator = LinearOperator.from_callables(space, space, value, adjoint=adjoint)

    def _read(self, v: Any, /) -> np.ndarray:
        """``Q* v``."""
        return self._reading.T @ self._space.to_components(v)

    @property
    def matrix(self) -> np.ndarray:
        """``N``."""
        return self._normalized.matrix

    def matrix_gradient(self, values: np.ndarray, weights: np.ndarray, /) -> np.ndarray:
        """The gradient of ``w . N v`` in the parameters."""
        return self._normalized.gradient(values, weights)

    @property
    def operator(self) -> LinearOperator:
        """``Q N Q*``."""
        return self._operator

    def parameter_derivative(self, field: Any, /) -> LinearOperator:
        """``dM -> Q dN Q* v``."""
        space = self._space
        values = self._read(field)

        def value(delta: np.ndarray) -> Any:
            return space.from_components(
                self._basis @ (self._normalized.derivative(delta) @ values)
            )

        return LinearOperator.from_callables(
            EuclideanSpace(self._normalized.size),
            space,
            value,
            adjoint=lambda a: self.parameter_gradient(field, a),
        )

    def parameter_gradient(self, field: Any, direction: Any, /) -> np.ndarray:
        """The gradient of ``(a, Q N Q* v)`` in the parameters."""
        return self.matrix_gradient(self._read(field), self._read(direction))


# --------------------------------------------------------------------- #
#                               Spectral                                #
# --------------------------------------------------------------------- #


class SpectralCoupling(Coupling):
    """A function of the Laplacian, ``W == f(-Delta)``, with
    ``f == g / sqrt(1 + g^2)`` and
    ``g(lambda) == w + sum_j a_j exp(-l_j^2 lambda)``.

    ``W`` acts on each eigenfunction of the Laplacian by a factor, the same
    for every eigenfunction of one eigenvalue. So it commutes with the
    domain's isometries: on the sphere it is convolution with a zonal
    kernel, on a periodic domain with an isotropic one. Its norm is
    ``max |f(lambda)| < 1``, exactly, for every parameter.

    The parameters are the pointwise weight ``w`` and the weights ``a_j`` of
    heat kernels at the lengths ``l_j``. The heat kernels decay with the
    eigenvalue, so at fine scales ``W`` is ``w / sqrt(1 + w^2)`` times the
    identity, which is the pointwise part. The lengths are fixed, so ``g`` is
    linear in the parameters, and the family is the same on every grid.

    Args:
        lengths: the heat kernels' lengths, in the units of the domain. If
            omitted, *count* lengths halving from the domain's own scale,
            ``1 / sqrt(lambda_1)`` with ``lambda_1`` the least positive
            eigenvalue.
        count: the number of default lengths.

    Raises:
        ValueError: for a length that is not positive, or no lengths.
        TypeError: from its methods, on a space without Laplacian
            eigenvalues.
    """

    def __init__(
        self, /, *, lengths: Sequence[float] | None = None, count: int = 4
    ) -> None:
        if lengths is not None:
            lengths = tuple(float(length) for length in lengths)
            if not lengths or min(lengths) <= 0.0:
                raise ValueError(
                    f"A heat kernel's length is positive, and there is one at "
                    f"least; got {lengths}."
                )
        elif count < 1:
            raise ValueError(f"At least one heat kernel, got {count}.")
        self._lengths = lengths
        self._count = int(count)

    def lengths(self, space: HilbertSpace, /) -> tuple[float, ...]:
        """The heat kernels' lengths on a space.

        Args:
            space: the pairing space.

        Returns:
            The lengths, as given or by default.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        if self._lengths is not None:
            return self._lengths
        eigenvalues = _laplacian_eigenvalues(space)
        scale = 1.0 / np.sqrt(eigenvalues[eigenvalues > 0.0].min())
        return tuple(scale * 0.5**j for j in range(self._count))

    def parameter_space(self, space: HilbertSpace, /) -> EuclideanSpace:
        """The pointwise weight, then the heat kernels' weights.

        Args:
            space: the pairing space.

        Returns:
            A Euclidean space of one more dimension than there are lengths.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        return EuclideanSpace(1 + len(self.lengths(space)))

    def symbol(self, space: HilbertSpace, parameters: Any, /) -> np.ndarray:
        """``f`` at each component's eigenvalue.

        Args:
            space: the pairing space.
            parameters: the weights.

        Returns:
            One value per component, each in ``(-1, 1)``.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        g = self._basis(space) @ np.asarray(parameters, dtype=float)
        return g / np.sqrt(1.0 + g * g)

    def at(self, space: HilbertSpace, parameters: Any, /) -> CouplingAt:
        """``f(-Delta)`` for the weights, diagonal in the eigenbasis.

        Args:
            space: the pairing space.
            parameters: the weights.

        Returns:
            The operator and its derivative.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        return _SpectralAt(space, self._basis(space), np.asarray(parameters, dtype=float))

    def _basis(self, space: HilbertSpace, /) -> np.ndarray:
        """The columns ``1`` and ``exp(-l_j^2 lambda)``, one row per component."""
        eigenvalues = _laplacian_eigenvalues(space)
        columns = [np.ones_like(eigenvalues)]
        columns += [np.exp(-(length**2) * eigenvalues) for length in self.lengths(space)]
        return np.column_stack(columns)

    def __repr__(self) -> str:
        if self._lengths is None:
            return f"SpectralCoupling(count={self._count})"
        return f"SpectralCoupling(lengths={self._lengths})"


class _SpectralAt(CouplingAt):
    """A spectral coupling at fixed weights."""

    def __init__(
        self, space: HilbertSpace, basis: np.ndarray, parameters: np.ndarray, /
    ) -> None:
        g = basis @ parameters
        self._space = space
        self._basis = basis
        self._slope = (1.0 + g * g) ** -1.5
        self._gram = space.gram_diagonal()
        self._operator = space.spectral_operator(g / np.sqrt(1.0 + g * g))

    @property
    def operator(self) -> LinearOperator:
        """``f(-Delta)``."""
        return self._operator

    def parameter_derivative(self, field: Any, /) -> LinearOperator:
        """``dp -> f'(g) (B dp) v`` in the eigenbasis, with ``B`` the columns
        ``1, exp(-l_j^2 lambda)``."""
        space = self._space
        weighted = self._slope * space.to_components(field)

        def value(delta: np.ndarray) -> Any:
            return space.from_components(weighted * (self._basis @ delta))

        return LinearOperator.from_callables(
            EuclideanSpace(self._basis.shape[1]),
            space,
            value,
            adjoint=lambda a: self.parameter_gradient(field, a),
        )

    def parameter_gradient(self, field: Any, direction: Any, /) -> np.ndarray:
        """``B^T (G f'(g) c_v c_a)``, with ``G`` the metric's diagonal."""
        space = self._space
        return self._basis.T @ (
            self._gram
            * self._slope
            * space.to_components(field)
            * space.to_components(direction)
        )


# --------------------------------------------------------------------- #
#                               Sandwich                                #
# --------------------------------------------------------------------- #


class SandwichCoupling(Coupling):
    """``W == M_alpha f(-Delta) M_beta``: a spectral filter, read with one
    weight and applied with another.

    ``beta`` says where the field is read from, ``f`` filters it in scale and
    ``alpha`` says where the result acts. The kernel is
    ``alpha(x) k(x, y) beta(y)`` with ``k`` the filter's, so the operator is
    no longer invariant. The weights are the logistic function of a field
    spanned by the Laplacian's leading eigenfunctions, so they are smooth,
    lie in ``(0, 1)``, and have a parameter count fixed by *modes*, not by
    the grid. The norm is at most ``max |alpha| max |f| max |beta| < 1``.

    At zero parameters both weights are one half everywhere. A sandwich
    whose weights were zero there would be a stationary point, its gradient
    zero in every parameter.

    Args:
        spectral: the filter ``f(-Delta)``; a :class:`SpectralCoupling` with
            its defaults if omitted.
        modes: how many of the Laplacian's leading eigenfunctions span each
            weight's exponent, completed to the end of the last eigenvalue,
            so that the span is invariant.

    Raises:
        TypeError: if the filter is not a ``SpectralCoupling``.
        ValueError: for fewer than one mode.
    """

    def __init__(
        self, /, *, spectral: SpectralCoupling | None = None, modes: int = 5
    ) -> None:
        spectral = SpectralCoupling() if spectral is None else spectral
        if not isinstance(spectral, SpectralCoupling):
            raise TypeError(
                "A sandwich's filter is a SpectralCoupling, not a "
                f"{type(spectral).__name__}."
            )
        if modes < 1:
            raise ValueError(f"A weight is spanned by one mode at least, got {modes}.")
        self._spectral = spectral
        self._modes = int(modes)

    @property
    def spectral(self) -> SpectralCoupling:
        """The filter ``f(-Delta)``."""
        return self._spectral

    def modes(self, space: HilbertSpace, /) -> np.ndarray:
        """The components that span the weights' exponents: the leading
        *modes* eigenfunctions, and every other of the last one's eigenvalue.

        Args:
            space: the pairing space.

        Returns:
            Their indices.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        return _leading_modes(space, self._modes)

    def parameter_space(self, space: HilbertSpace, /) -> DirectSum:
        """The filter's parameters, then the exponents of ``alpha`` and
        ``beta``, labelled ``"spectral"``, ``"alpha"`` and ``"beta"``.

        Args:
            space: the pairing space.

        Returns:
            The direct sum.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        count = len(self.modes(space))
        return DirectSum(
            [
                self._spectral.parameter_space(space),
                EuclideanSpace(count),
                EuclideanSpace(count),
            ],
            labels=("spectral", "alpha", "beta"),
        )

    def weight(self, space: HilbertSpace, exponent: np.ndarray, /) -> Any:
        """The weight ``1 / (1 + exp(-sum_k e_k phi_k))`` for an exponent's
        coefficients.

        Args:
            space: the pairing space.
            exponent: one coefficient per mode.

        Returns:
            The weight, a field of *space*.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        return pointwise(space, _logistic, _synthesis(space, self.modes(space))(exponent))

    def at(self, space: HilbertSpace, parameters: Any, /) -> CouplingAt:
        """``M_alpha f(-Delta) M_beta`` for the parameters.

        Args:
            space: the pairing space.
            parameters: a vector of :meth:`parameter_space`.

        Returns:
            The operator and its derivative.

        Raises:
            TypeError: if *space* has no Laplacian eigenvalues.
        """
        spectral_parameters, alpha, beta = parameters
        return _SandwichAt(
            space,
            self._spectral.at(space, spectral_parameters),
            _synthesis(space, self.modes(space)),
            np.asarray(alpha, dtype=float),
            np.asarray(beta, dtype=float),
        )

    def __repr__(self) -> str:
        return f"SandwichCoupling(spectral={self._spectral!r}, modes={self._modes})"


class _SandwichAt(CouplingAt):
    """A sandwich at fixed parameters: the weights, their slopes and the
    filter, computed once."""

    def __init__(
        self,
        space: HilbertSpace,
        spectral: CouplingAt,
        synthesis: LinearOperator,
        alpha: np.ndarray,
        beta: np.ndarray,
        /,
    ) -> None:
        self._space = space
        self._spectral = spectral
        self._synthesis = synthesis
        alpha_exponent, beta_exponent = synthesis(alpha), synthesis(beta)
        self._alpha = pointwise(space, _logistic, alpha_exponent)
        self._beta = pointwise(space, _logistic, beta_exponent)
        self._alpha_slope = pointwise(space, _logistic_slope, alpha_exponent)
        self._beta_slope = pointwise(space, _logistic_slope, beta_exponent)
        self._operator = (
            multiplication(space, self._alpha)
            @ spectral.operator
            @ multiplication(space, self._beta)
        )

    @property
    def operator(self) -> LinearOperator:
        """``M_alpha f(-Delta) M_beta``."""
        return self._operator

    def parameter_derivative(self, field: Any, /) -> LinearOperator:
        """The derivatives in the filter, in ``alpha`` and in ``beta``, side by
        side."""
        space = self._space
        middle = self._spectral.operator
        read = multiply(space, self._beta, field)
        by_spectral = multiplication(space, self._alpha) @ self._spectral.parameter_derivative(read)
        by_alpha = (
            multiplication(space, middle(read))
            @ multiplication(space, self._alpha_slope)
            @ self._synthesis
        )
        by_beta = (
            multiplication(space, self._alpha)
            @ middle
            @ multiplication(space, field)
            @ multiplication(space, self._beta_slope)
            @ self._synthesis
        )
        return RowLinearOperator([by_spectral, by_alpha, by_beta])

    def parameter_gradient(self, field: Any, direction: Any, /) -> tuple:
        """The three gradients, from pointwise products and one application
        of the filter and of its adjoint."""
        space = self._space
        middle = self._spectral.operator
        read = multiply(space, self._beta, field)
        weighted = multiplication_adjoint(space, self._alpha, direction)
        by_spectral = self._spectral.parameter_gradient(read, weighted)
        by_alpha = self._synthesis.adjoint(
            multiplication_adjoint(
                space,
                self._alpha_slope,
                multiplication_adjoint(space, middle(read), direction),
            )
        )
        by_beta = self._synthesis.adjoint(
            multiplication_adjoint(
                space,
                self._beta_slope,
                multiplication_adjoint(space, field, middle.adjoint(weighted)),
            )
        )
        return (by_spectral, by_alpha, by_beta)


# --------------------------------------------------------------------- #
#                               Internals                               #
# --------------------------------------------------------------------- #


def _require_orthonormal(space: HilbertSpace, /) -> None:
    """Refuse a space whose components are not orthonormal.

    Raises:
        TypeError: for such a space.
    """
    require_coordinates(space)
    if not space.is_orthonormal:
        raise TypeError(
            f"A dense coupling acts on the components of an orthonormal basis; "
            f"{space!r} has none."
        )


def _laplacian_eigenvalues(space: HilbertSpace, /) -> np.ndarray:
    """The Laplacian eigenvalue of each component.

    Raises:
        TypeError: for a space that has none.
    """
    eigenvalues = getattr(space, "laplacian_eigenvalues", None)
    if eigenvalues is None:
        raise TypeError(
            f"A spectral coupling is a function of the Laplacian, and {space!r} "
            "does not give its eigenvalues; a DenseCoupling serves a small "
            "Euclidean space."
        )
    return np.asarray(eigenvalues, dtype=float)


def _leading_modes(space: HilbertSpace, count: int, /) -> np.ndarray:
    """The components of the Laplacian's *count* leading eigenfunctions,
    completed to every other of the last one's eigenvalue, so that their span
    is invariant under the domain's isometries.

    Raises:
        TypeError: for a space with no Laplacian eigenvalues.
    """
    eigenvalues = _laplacian_eigenvalues(space)
    order = np.argsort(eigenvalues, kind="stable")
    count = min(count, len(order))
    last = eigenvalues[order[count - 1]]
    tolerance = 1e-12 * max(1.0, abs(last))
    return order[eigenvalues[order] <= last + tolerance]


def _synthesis(space: HilbertSpace, modes: np.ndarray, /) -> LinearOperator:
    """``e -> sum_k e_k phi_k`` over the given components, with its adjoint."""
    coefficients = EuclideanSpace(len(modes))
    gram = space.gram_diagonal()[modes]

    def value(e: np.ndarray) -> Any:
        components = np.zeros(space.dim)
        components[modes] = e
        return space.from_components(components)

    def adjoint(a: Any) -> np.ndarray:
        return gram * space.to_components(a)[modes]

    return LinearOperator.from_callables(coefficients, space, value, adjoint=adjoint)


def _logistic(t: np.ndarray) -> np.ndarray:
    """``1 / (1 + exp(-t))``, written to stay finite."""
    return 0.5 * (1.0 + np.tanh(0.5 * t))


def _logistic_slope(t: np.ndarray) -> np.ndarray:
    """The logistic function's derivative, ``s (1 - s)``."""
    s = _logistic(t)
    return s * (1.0 - s)
