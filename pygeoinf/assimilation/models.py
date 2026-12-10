r"""
Stochastic model systems solved exactly on symmetric spaces.

A damped diffusion and a damped wave equation, each forced by noise that is
white in time and has a given covariance in space, and each solved exactly:
both are functions of the Laplacian, so in the space's spectral basis they
fall apart into independent scalar problems, one for each mode. Nothing in
them depends on which space it is. The same class runs on a circle, a torus,
a sphere or a bounded box, through the space's ``laplacian_eigenvalues``,
its invariant operators and its invariant measures.

:class:`DampedAdvection` adds transport, on a circle: the damped diffusion
carried around at a constant velocity. Transport is not a function of the
Laplacian. It turns the cosine and the sine of each wavenumber into one
another, so the model is solved pair by pair instead of mode by mode, and
it gives a signal that moves, which the other two do not.

Each model is a linear autonomous system with three things in closed form:

* the **propagator** over an elapsed time, the deterministic part of the
  evolution;
* the **interval noise**, the Gaussian law of what the forcing adds to the
  state over an elapsed time, so that ``x_t = Phi(t - s) x_s + w`` with ``w``
  drawn from it is exact at any step, however long;
* the **stationary measure**, the Gaussian law the state settles into, which
  the forecast leaves unchanged: with ``B`` its covariance and ``Q`` the
  interval noise's, ``Phi B Phi* + Q == B`` for every elapsed time.

**The noise must leave the state in the space.** A Gaussian measure on a
function space has a trace-class covariance, and the stationary covariance is
checked for it when a model is built: its eigenvalues must fall off faster
than the Laplacian's grow in number, which in ``d`` dimensions means faster
than the eigenvalue to the power ``-d/2``. Forcing that is white in space as
well as time gives a diffusion the stationary covariance
``(damping - diffusivity * Laplacian)^-1 / 2``, which decays like the
eigenvalue to the power ``-1``: trace class on a circle or a line, and not on
a sphere, a torus or a plane, where the model refuses it and a smoother
forcing is needed. The decay is measured on the noise spectrum itself, far
beyond the largest eigenvalue the discretization holds, which is why the
spectrum is given as a function of the eigenvalue and not as an array: no
truncation can show whether a sum converges.

**Every mode must be restored.** A mode that the deterministic part does not
pull back performs a random walk under forcing and has no stationary law.
For the diffusion that is a mode with no decay; for the wave it is a mode
with no restoring force, which on a domain with a constant mode means a
positive ``mass`` is required.

``laplacian_eigenvalues`` are those of minus the Laplacian, so they are
non-negative, and are written ``lambda`` below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Sequence

import numpy as np

from ..algebra.direct_sum import BlockLinearOperator, DirectSum
from ..algebra.operators import LinearOperator
from ..inference.problem import ForwardProblem
from ..probability.gaussian import GaussianMeasure
from ..symmetric_space.base import SpectralBlockLinearOperator, SymmetricSpace
from ..symmetric_space.circle import Circle
from ..traits import Traits
from .problem import AssimilationProblem
from .systems import LinearAutonomousSystem

__all__ = ["DampedAdvection", "DampedDiffusion", "DampedWave"]

Symbol = Callable[[np.ndarray], np.ndarray]

#: Where a spectrum's decay is measured: at this multiple of the largest
#: eigenvalue the discretization holds, and at ``_DECADES`` decades beyond.
_FAR = 1.0e6
_DECADES = 2.0
#: How far above the critical exponent a decay must be to count as above it.
_MARGIN = 1.0e-3
#: A noise spectrum that decays, as a refusal can quote it: the function
#: whose values on a space's own eigenvalues are its
#: ``sobolev_symbol(-order, scale)``.
_DECAYING = "noise=lambda eigenvalues: (1.0 + scale**2 * eigenvalues) ** -order"

#: The quadrature that integrates a mode's response to the forcing: Gauss-
#: Legendre nodes and weights on the unit interval, used over a time in which
#: the mode's fastest rate, of decay or of oscillation, turns it through no
#: more than ``_RESOLVED``. There the integrand is a sum of exponentials of
#: exponent at most twice that, and eight nodes integrate it to rounding.
_NODES, _WEIGHTS = (
    0.5 * (np.polynomial.legendre.leggauss(8)[0] + 1.0),
    0.5 * np.polynomial.legendre.leggauss(8)[1],
)
_RESOLVED = 1.0
#: The stationary covariance less what the propagator leaves of it is
#: accurate as a difference once the propagator leaves less than this
#: fraction, in the units the stationary covariance gives the two fields.
_SETTLED = 0.5


def _require_symmetric_space(space: object, role: str, /) -> None:
    if not isinstance(space, SymmetricSpace):
        raise TypeError(
            f"The {role} must be a symmetric space, whose basis diagonalizes "
            f"the Laplacian; got a {type(space).__name__}."
        )


def _noise_spectrum(noise: Symbol, space: SymmetricSpace, /) -> np.ndarray:
    """The forcing's covariance eigenvalues on the space's own modes."""
    if not callable(noise):
        raise TypeError(
            "The noise spectrum is a function of the Laplacian eigenvalue, "
            f"such as {_DECAYING}; got a {type(noise).__name__}. An array of "
            "its values on this discretization's eigenvalues cannot be asked "
            "how it decays beyond them, which is what decides whether the "
            "stationary covariance is trace class."
        )
    values = np.asarray(noise(space.laplacian_eigenvalues), dtype=float)
    if values.shape != (space.dim,):
        raise ValueError(
            f"The noise spectrum returned shape {values.shape} on the space's "
            f"{space.dim} eigenvalues; it must give one value for each."
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(
            "The noise spectrum must be finite and non-negative: it holds the "
            "eigenvalues of a covariance."
        )
    return values


def _decay_exponent(
    symbol: Symbol, space: SymmetricSpace, /
) -> tuple[float, float, float]:
    """``p`` such that the symbol falls off like ``lambda^-p``, and the two
    eigenvalues it was measured between.

    Measured between two eigenvalues far beyond the largest the
    discretization holds, where a symbol that has a scale on the grid has
    settled into its asymptotic behavior. Infinite for a symbol that has
    vanished there, as one that decays exponentially has. It is a
    measurement there and not a limit: a symbol that is still flat at those
    two eigenvalues measures as flat, whatever it does beyond them.

    Raises:
        ValueError: if the symbol cannot be evaluated there, or is negative
            or not finite.
    """
    largest = float(np.max(space.laplacian_eigenvalues, initial=0.0))
    near = _FAR * (largest if largest > 0.0 else 1.0)
    probes = np.array([near, near * 10.0**_DECADES])
    try:
        values = np.asarray(symbol(probes), dtype=float)
    except Exception as error:
        raise ValueError(
            "The noise spectrum could not be evaluated beyond the "
            f"discretization's eigenvalues ({error}). It must be a function "
            "of the Laplacian eigenvalue, valid for any non-negative one: "
            "its decay there decides whether the stationary covariance is "
            "trace class, which no truncation can show. Pass unsafe=True to "
            "skip the judgment."
        ) from error
    if values.shape != probes.shape:
        raise ValueError(
            "The noise spectrum must be a function of the Laplacian "
            f"eigenvalue: given {probes.size} eigenvalues beyond the "
            f"discretization's it returned shape {values.shape}. Its decay "
            "there decides whether the stationary covariance is trace class; "
            "pass unsafe=True to skip the judgment."
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(
            "The noise spectrum is negative or not finite beyond the "
            "discretization's eigenvalues, so it is not the spectrum of a "
            "covariance in the limit of refinement."
        )
    if values[1] == 0.0:
        exponent = float("inf")
    elif values[0] == 0.0:
        # Zero and then not: it grows, however slowly.
        exponent = float("-inf")
    else:
        exponent = float(-np.log10(values[1] / values[0]) / _DECADES)
    return exponent, float(probes[0]), float(probes[1])


def _require_trace_class(
    space: SymmetricSpace,
    symbol: Symbol,
    what: str,
    remedy: str,
    /,
    *,
    gained: float = 0.0,
) -> None:
    """Refuse a stationary covariance whose eigenvalues do not sum.

    The Laplacian's eigenvalues below ``lambda`` number like
    ``lambda^(d/2)`` in ``d`` dimensions, so a spectrum falling like
    ``lambda^-p`` sums exactly when ``p`` exceeds ``d/2``.

    Args:
        space: the space the covariance must be trace class on.
        symbol: the covariance's eigenvalues as a function of the Laplacian
            eigenvalue.
        what: the covariance, as the refusal names it.
        remedy: what the refusal suggests.
        gained: a power of the eigenvalue by which the spectrum grows
            between the metric *symbol* is given in and the space's own.
    """
    exponent, near, far = _decay_exponent(symbol, space)
    exponent -= gained
    dimension = getattr(space, "_eigenvalue_dimension", space.spatial_dimension)
    if exponent > 0.5 * dimension + _MARGIN:
        return
    raise ValueError(
        f"{what} is not trace class on {space!r}: its eigenvalues fall off "
        f"like the Laplacian eigenvalue to the power {0.0 - exponent:.3g}, and "
        f"those eigenvalues grow in number as in {dimension} dimension(s), "
        f"so they sum only for a power below {-0.5 * dimension:g}. The state "
        "would not stay in the space, and neither would the forcing's "
        f"contribution over any interval. {remedy} The power is the one "
        f"measured between the Laplacian eigenvalues {near:.3g} and "
        f"{far:.3g}, which are {_FAR:g} and {_FAR * 10.0**_DECADES:g} times "
        "the largest this discretization holds. It is not a limit: a "
        "spectrum that rolls off only beyond those is still flat there, and "
        "on this discretization it is white, whatever it does further out. "
        "Pass unsafe=True to build the model without this judgment: for a "
        "spectrum whose decay in the continuum is known, or for a test that "
        "means it."
    )


class _ModeBlockOperator(BlockLinearOperator):
    """A block operator on fields of one domain held in different metrics,
    with one small matrix for each spectral mode.

    The summands are symmetric spaces over one coordinate map, which may
    differ in Sobolev order. Block ``(i, j)`` multiplies the coefficients of
    field ``j`` by ``slices[:, i, j]`` and reads the result as field ``i``:
    a function of the Laplacian followed, off the diagonal, by the inclusion
    of one space in the other. It is a block operator, so a block can be
    read off it, and it is applied as a whole: each field is analyzed once,
    the matrices act on the coefficients, and each field is synthesized
    once, where the grid of blocks would transform every field several
    times over.

    The adjoint is not the transposed matrices. On mode ``k`` it is
    ``G^-1 S^T G`` with ``G`` the diagonal of the summands' metrics there,
    so that entry ``(i, j)`` is ``S[j, i] g_j / g_i``: the ratio of the two
    metrics, which is what makes an off-diagonal block's adjoint a map
    between the two spaces.
    """

    def __new__(
        cls, space: DirectSum | None = None, slices: np.ndarray | None = None, /
    ) -> "_ModeBlockOperator":
        # BlockOperator.__new__ dispatches on a grid of blocks; this class is
        # built from an array. The arguments are optional only so that
        # unpickling can call this.
        return object.__new__(cls)

    def __init__(self, space: DirectSum, slices: np.ndarray, /) -> None:
        spaces = space.subspaces
        count = len(spaces)
        array = np.ascontiguousarray(np.asarray(slices, dtype=float))
        if array.shape != (spaces[0].dim, count, count):
            raise ValueError(
                f"Expected slices of shape ({spaces[0].dim}, {count}, {count}), "
                f"got {array.shape}."
            )
        self._slices = array
        self._base = spaces[0]
        self._count = count
        self._metrics = np.stack([summand.metric_values for summand in spaces], axis=1)

        def entry(row: int, column: int) -> LinearOperator:
            domain, codomain = spaces[column], spaces[row]
            diagonal = domain.spectral_operator(
                np.ascontiguousarray(array[:, row, column])
            )
            if domain == codomain:
                return diagonal
            return domain.order_inclusion_operator(codomain) @ diagonal

        super().__init__(
            [[entry(row, column) for column in range(count)] for row in range(count)]
        )
        # The grid's spaces are equal to *space* but built afresh; keep the
        # caller's, with its labels.
        self._domain = space
        self._codomain = space

    def _adjoint_slices(self) -> np.ndarray:
        metrics = self._metrics
        transposed = np.swapaxes(self._slices, -1, -2)
        return np.ascontiguousarray(
            transposed * metrics[:, None, :] / metrics[:, :, None]
        )

    def _apply(self, fields: tuple, slices: np.ndarray) -> tuple:
        # One coordinate map serves every summand: they hold the same fields.
        columns = self._base.components_of(fields)
        return tuple(self._base.vectors_from(np.einsum("kij,kj->ki", slices, columns)))

    def _value(self, x: tuple) -> tuple:
        return self._apply(x, self._slices)

    def _adjoint_value(self, y: tuple) -> tuple:
        return self._apply(y, self._adjoint_slices())

    def _make_adjoint(self) -> LinearOperator:
        result = _ModeBlockOperator(self.domain, self._adjoint_slices())
        result._link_adjoint(self)
        return result

    def _on_components(self, slices: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        dim, count = self._base.dim, self._count

        def action(c: np.ndarray) -> np.ndarray:
            columns = np.asarray(c, dtype=float).reshape(count, dim).T
            return np.einsum("kij,kj->ki", slices, columns).T.ravel()

        return action

    def _components_action(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return self._on_components(self._slices)

    def _components_adjoint_action(
        self,
    ) -> Callable[[np.ndarray], np.ndarray] | None:
        return self._on_components(self._adjoint_slices())

    def __repr__(self) -> str:
        return f"_ModeBlockOperator({self._count} fields on {self._base!r})"


class _StationaryModel(LinearAutonomousSystem, ABC):
    """A linear autonomous system forced by stationary Gaussian noise.

    What the two models share: the interval noise as the process uncertainty
    of an interval, and the assimilation problem built on it.
    """

    @abstractmethod
    def interval_noise(self, duration: float, /) -> GaussianMeasure:
        """The law of what the forcing adds to the state over an elapsed time."""

    @property
    @abstractmethod
    def stationary_measure(self) -> GaussianMeasure:
        """The Gaussian law of the state that the forecast leaves unchanged."""

    def process_error(self, t: float, s: float, /) -> GaussianMeasure:
        """The interval noise from time ``s`` to time ``t``.

        The process uncertainty of an
        :class:`~pygeoinf.assimilation.problem.AssimilationProblem` on this
        model, in the form it takes one: a function of the two times.

        Args:
            t: the later time.
            s: the earlier time.

        Returns:
            The law of the forcing's contribution to the state at ``t``.
        """
        return self.interval_noise(float(t) - float(s))

    def assimilation_problem(
        self,
        observations: Sequence[tuple[float, ForwardProblem]],
        /,
        *,
        start: float = 0.0,
    ) -> AssimilationProblem:
        """This model, its interval noise, and observations of its state.

        Args:
            observations: ``(time, forward problem)`` pairs at increasing
                times, each forward problem observing the state.
            start: the time of the initial state.

        Returns:
            The problem, whose evolution over each interval is the
            propagator plus a draw of the interval noise.
        """
        return AssimilationProblem(
            self, observations, process_error=self.process_error, start=start
        )

    @staticmethod
    def _forward(duration: float, /) -> float:
        """An elapsed time, once it is known not to run backward."""
        duration = float(duration)
        if duration < 0.0:
            raise ValueError(
                f"The elapsed time is {duration:g}: a damped, forced system "
                "runs forward only. Backward, its modes grow without bound "
                "and its noise has no law."
            )
        return duration


class DampedDiffusion(_StationaryModel):
    r"""Forced, damped diffusion: ``du = -(damping - diffusivity * Laplacian) u dt + dW``.

    Each spectral mode is a scalar Ornstein-Uhlenbeck process with decay
    rate ``a = damping + diffusivity * lambda`` and forcing variance ``q``
    per unit time, the forcing's covariance being ``q(Laplacian)`` in the
    space's own metric. Over an elapsed time ``tau``:

    * the propagator multiplies the mode by ``exp(-a tau)``;
    * the interval noise has variance ``q (1 - exp(-2 a tau)) / (2 a)``;
    * the stationary variance is ``q / (2 a)``.

    With no diffusivity every mode decays at one rate, and the model is the
    Ornstein-Uhlenbeck process whose stationary covariance is the forcing's
    over twice the damping.
    """

    def __init__(
        self,
        space: SymmetricSpace,
        /,
        *,
        damping: float,
        diffusivity: float,
        noise: Symbol,
        unsafe: bool = False,
    ) -> None:
        """
        Args:
            space: the symmetric space the state lives in.
            damping: the decay rate of the constant mode, per unit time.
            diffusivity: the coefficient of the Laplacian: the further decay
                rate of a mode per unit of its Laplacian eigenvalue.
            noise: the forcing's spectrum: a function of the Laplacian
                eigenvalue giving the eigenvalues of the forcing's
                covariance per unit time, in the space's own metric. It is
                also evaluated far beyond the discretization's eigenvalues,
                to judge the decay of the stationary covariance.
            unsafe: build the model without judging whether its stationary
                covariance is trace class, for a test that means it.

        Raises:
            TypeError: if the space is not a symmetric space, or the noise
                spectrum is not a function.
            ValueError: if the diffusivity is negative, some mode does not
                decay, the noise spectrum is not one non-negative value for
                each mode, or the stationary covariance is not trace class
                and *unsafe* is not set.
        """
        _require_symmetric_space(space, "state space")
        super().__init__(space)
        damping, diffusivity = float(damping), float(diffusivity)
        if diffusivity < 0.0:
            raise ValueError(
                f"The diffusivity is {diffusivity:g}: a negative one is the "
                "backward heat equation, which has no solution operator."
            )
        rates = damping + diffusivity * space.laplacian_eigenvalues
        if np.any(rates <= 0.0):
            slowest = float(space.laplacian_eigenvalues[int(np.argmin(rates))])
            raise ValueError(
                f"The mode with Laplacian eigenvalue {slowest:g} has decay "
                f"rate {float(np.min(rates)):g}. A mode that does not decay "
                "performs a random walk under forcing and has no stationary "
                "law; give a positive damping."
            )
        spectrum = _noise_spectrum(noise, space)
        if not unsafe:

            def stationary(eigenvalues: np.ndarray) -> np.ndarray:
                return np.asarray(noise(eigenvalues), dtype=float) / (
                    2.0 * (damping + diffusivity * eigenvalues)
                )

            _require_trace_class(
                space,
                stationary,
                "The stationary covariance, the noise spectrum over twice "
                "the decay rate,",
                "Forcing white in space and time, a constant spectrum, "
                "gives a stationary covariance that is trace class in one "
                "dimension only, and only with a positive diffusivity; give "
                f"a noise spectrum that decays, such as {_DECAYING}, with a "
                "length scale and an order large enough.",
            )
        self._damping = damping
        self._diffusivity = diffusivity
        self._rates = rates
        self._spectrum = spectrum
        self._stationary: GaussianMeasure | None = None

    @property
    def damping(self) -> float:
        """The decay rate of the constant mode."""
        return self._damping

    @property
    def diffusivity(self) -> float:
        """The coefficient of the Laplacian."""
        return self._diffusivity

    @property
    def decay_rates(self) -> np.ndarray:
        """The decay rate of each spectral mode,
        ``damping + diffusivity * lambda``."""
        return self._rates

    @property
    def noise_spectrum(self) -> np.ndarray:
        """The forcing's variance per unit time on each spectral mode: the
        eigenvalues of its covariance in the space's own metric."""
        return self._spectrum

    def _propagator(self, duration: float, /) -> LinearOperator:
        duration = self._forward(duration)
        damping, diffusivity = self._damping, self._diffusivity
        return self._state_space.invariant_operator(
            lambda eigenvalues: np.exp(
                -(damping + diffusivity * eigenvalues) * duration
            )
        )

    def interval_noise(self, duration: float, /) -> GaussianMeasure:
        """The law of what the forcing adds to the state over an elapsed time.

        Centered, with variance ``q (1 - exp(-2 a tau)) / (2 a)`` on each
        mode: the stationary variance less what the propagator leaves of it.

        Args:
            duration: the elapsed time, non-negative.

        Returns:
            The measure on the state space, an invariant measure of it.

        Raises:
            ValueError: for a negative elapsed time.
        """
        duration = self._forward(duration)
        rates = self._rates
        variances = (
            self._spectrum * (-np.expm1(-2.0 * rates * duration)) / (2.0 * rates)
        )
        # The model has judged its own covariances; the space's refusal of a
        # constant spectrum would only repeat it, and misfire on one mode.
        return self._state_space.invariant_measure(variances, unsafe=True)

    @property
    def stationary_measure(self) -> GaussianMeasure:
        """The law the state settles into, which the forecast leaves
        unchanged: centered, with variance ``q / (2 a)`` on each mode."""
        if self._stationary is None:
            self._stationary = self._state_space.invariant_measure(
                self._spectrum / (2.0 * self._rates), unsafe=True
            )
        return self._stationary

    def __repr__(self) -> str:
        return (
            f"DampedDiffusion({self._state_space!r}, damping={self._damping:g}, "
            f"diffusivity={self._diffusivity:g})"
        )


class DampedAdvection(DampedDiffusion):
    r"""Forced, damped advection on a circle:
    ``du = -(velocity * d/dx + damping - diffusivity * Laplacian) u dt + dW``.

    The damped diffusion in a frame that moves around the circle at a
    constant velocity. Over an elapsed time ``tau`` the propagator shifts a
    field by ``velocity * tau`` and damps each wavenumber as the diffusion
    does,

    .. math::

        (\Phi(\tau) u)(x) = \big(e^{-(\alpha - \kappa\Delta)\tau} u\big)
            (x - c\tau).

    A shift is not a function of the Laplacian. In the real Fourier basis it
    turns the cosine and the sine of a wavenumber ``k`` into one another, by
    the angle ``k * velocity * tau``, and leaves each such pair to itself;
    so the propagator is a rotation within each pair, times the pair's
    decay. The two modes of a pair share a Laplacian eigenvalue, and with it
    their decay rate, their forcing variance and their weight in the
    space's metric, at any Sobolev order: the rotation commutes with all
    three. The interval noise and the stationary measure are therefore the
    damped diffusion's own, unchanged by the transport, and the adjoint of
    the propagator is the shift back with the same decay.

    On a grid with an even number of points the cosine at the Nyquist
    wavenumber has no sine to turn into, and is damped and not carried.
    That is the usual convention for a derivative on such a grid, and an
    odd number of points has no such mode.

    Transport along a torus is the same construction, each mode turning by
    its wavevector's product with the velocity, and so is a rotation of a
    sphere about an axis, each order turning by its multiple of the angle.
    This class is the circle's.
    """

    def __init__(
        self,
        space: Circle,
        /,
        *,
        velocity: float,
        damping: float,
        noise: Symbol,
        diffusivity: float = 0.0,
        unsafe: bool = False,
    ) -> None:
        """
        Args:
            space: the circle the state lives on, at any Sobolev order.
            velocity: the speed the field is carried at, in the circle's
                units of length per unit time; positive toward increasing
                coordinate.
            damping: the decay rate of the constant mode, per unit time.
            noise: the forcing's spectrum, a function of the Laplacian
                eigenvalue, as for :class:`DampedDiffusion`.
            diffusivity: the coefficient of the Laplacian. None by default:
                every wavenumber is then damped at one rate.
            unsafe: build the model without judging whether its stationary
                covariance is trace class, for a test that means it.

        Raises:
            TypeError: if the space is not a circle, or the noise spectrum
                is not a function.
            ValueError: if the velocity is not finite, or for whatever
                :class:`DampedDiffusion` refuses.
        """
        if not isinstance(space, Circle):
            raise TypeError(
                "Advection at a constant velocity is built on a circle; got "
                f"a {type(space).__name__}."
            )
        velocity = float(velocity)
        if not np.isfinite(velocity):
            raise ValueError(f"The velocity is {velocity:g}; it must be finite.")
        super().__init__(
            space, damping=damping, diffusivity=diffusivity, noise=noise, unsafe=unsafe
        )
        self._velocity = velocity
        # The pairs: each sine component, and the cosine of its wavenumber.
        sines = np.flatnonzero(space.phases == 1)
        wavevectors = space.wavevectors[:, sines]
        self._sines = sines
        self._cosines = np.asarray(space.component_of(wavevectors, phase=0), dtype=int)
        self._wavenumbers = 2.0 * np.pi * wavevectors[0] / float(space.lengths[0])

    @property
    def velocity(self) -> float:
        """The speed the field is carried at."""
        return self._velocity

    def _propagator(self, duration: float, /) -> LinearOperator:
        duration = self._forward(duration)
        space = self._state_space
        decay = np.exp(-self._rates * duration)
        angles = self._wavenumbers * self._velocity * duration
        cosine, sine = np.cos(angles), np.sin(angles)
        cosines, sines = self._cosines, self._sines

        def turned(components: np.ndarray, direction: float) -> np.ndarray:
            # A pair (a, b) stands for a cos(kx) - b sin(kx); shifted
            # forward by an angle it is the pair turned by that angle.
            image = decay * components
            first, second = image[cosines], image[sines]
            image[cosines] = cosine * first + direction * sine * second
            image[sines] = cosine * second - direction * sine * first
            return image

        def value(x: np.ndarray) -> np.ndarray:
            return space.from_components(turned(space.to_components(x), 1.0))

        def adjoint(y: np.ndarray) -> np.ndarray:
            return space.from_components(turned(space.to_components(y), -1.0))

        return LinearOperator.from_callables(space, space, value, adjoint=adjoint)

    def __repr__(self) -> str:
        return (
            f"DampedAdvection({self._state_space!r}, velocity={self._velocity:g}, "
            f"damping={self._damping:g}, diffusivity={self._diffusivity:g})"
        )


class DampedWave(_StationaryModel):
    r"""A forced, damped wave equation,
    ``u_tt + damping * u_t + (mass - wave_speed^2 * Laplacian) u = forcing``.

    The state is the pair ``(u, u_t)`` of displacement and velocity, on the
    direct sum of a space for each, labeled ``displacement`` and
    ``velocity``. The two spaces hold the same fields and may measure them
    differently: an energy space takes the displacement one Sobolev order
    above the velocity. The forcing acts on the velocity, white in time,
    with covariance ``q(Laplacian)`` per unit time in the velocity space's
    metric.

    Each spectral mode is a damped oscillator of squared frequency
    ``omega^2 = mass + wave_speed^2 * lambda``,

    .. math::

        \frac{d}{dt}\begin{pmatrix}u\\v\end{pmatrix}
          = \begin{pmatrix}0 & 1\\ -\omega^2 & -\gamma\end{pmatrix}
            \begin{pmatrix}u\\v\end{pmatrix}
          + \begin{pmatrix}0\\1\end{pmatrix}\xi,

    with ``gamma`` the damping, and over an elapsed time ``tau``:

    * the propagator is the exponential of that two-by-two matrix, mode by
      mode, in closed form whether the mode is underdamped, critically
      damped or overdamped; assembled, a two-by-two block operator of
      functions of the Laplacian;
    * the stationary law has displacement and velocity uncorrelated, with
      variances ``s / (2 gamma omega^2)`` and ``s / (2 gamma)`` on the
      mode's two coefficients, ``s`` being the forcing's variance on the
      velocity coefficient. That is equipartition: the kinetic and the
      potential energy of every mode have the same expectation;
    * the interval noise has covariance ``B - E B E^T``, with ``E`` the
      mode's propagator and ``B`` its stationary covariance. Displacement
      and velocity are correlated in it. Over a short interval that
      difference cancels, the displacement's variance going like the cube
      of the elapsed time, so it is formed there as the integral it equals,
      of the mode's response to the forcing.

    **A restoring force is required on every mode.** With no mass the
    constant mode has ``omega == 0``: forced, its displacement performs a
    random walk and there is no stationary law. The model refuses that, and
    it does so whatever the forcing puts on the constant mode, since a mode
    with no restoring force is not stable with or without noise. On a
    domain with a constant mode, whose Laplacian eigenvalue is zero, give a
    positive ``mass``.
    """

    def __init__(
        self,
        displacement_space: SymmetricSpace,
        /,
        *,
        damping: float,
        wave_speed: float,
        mass: float,
        noise: Symbol,
        velocity_space: SymmetricSpace | None = None,
        unsafe: bool = False,
    ) -> None:
        """
        Args:
            displacement_space: the symmetric space the displacement ``u``
                lives in.
            damping: the friction coefficient ``gamma``, positive.
            wave_speed: the wave speed, whose square multiplies the
                Laplacian.
            mass: the restoring coefficient of the constant mode, so that a
                mode's squared frequency is ``mass + wave_speed^2 * lambda``.
            noise: the forcing's spectrum: a function of the Laplacian
                eigenvalue giving the eigenvalues of the forcing's
                covariance per unit time, in the velocity space's metric.
                It is also evaluated far beyond the discretization's
                eigenvalues, to judge the decay of the stationary covariance.
            velocity_space: the space the velocity ``u_t`` lives in: one
                holding the same fields as the displacement space, such as
                ``displacement_space.with_order(...)``. The displacement
                space itself if omitted.
            unsafe: build the model without judging whether its stationary
                covariance is trace class, for a test that means it.

        Raises:
            TypeError: if either space is not a symmetric space, or the
                noise spectrum is not a function.
            ValueError: if the two spaces do not hold the same fields, the
                damping is not positive, the wave speed is negative, some
                mode has no restoring force, the noise spectrum is not one
                non-negative value for each mode, or the stationary
                covariance is not trace class and *unsafe* is not set.
        """
        _require_symmetric_space(displacement_space, "displacement space")
        if velocity_space is None:
            velocity_space = displacement_space
        _require_symmetric_space(velocity_space, "velocity space")
        if not displacement_space.shares_vectors_with(velocity_space):
            raise ValueError(
                "The displacement and the velocity are fields on one domain, "
                "so their spaces must hold the same fields and differ at "
                f"most in Sobolev order; got {displacement_space!r} and "
                f"{velocity_space!r}."
            )
        super().__init__(
            DirectSum(
                [displacement_space, velocity_space],
                labels=("displacement", "velocity"),
            )
        )
        damping, wave_speed, mass = float(damping), float(wave_speed), float(mass)
        if damping <= 0.0:
            raise ValueError(
                f"The damping is {damping:g}. Without friction a forced wave "
                "gains energy without bound and has no stationary law; give "
                "a positive damping."
            )
        if wave_speed < 0.0:
            raise ValueError(f"The wave speed is {wave_speed:g}; it is non-negative.")
        eigenvalues = displacement_space.laplacian_eigenvalues
        frequencies = mass + wave_speed**2 * eigenvalues
        if np.any(frequencies <= 0.0):
            softest = float(eigenvalues[int(np.argmin(frequencies))])
            raise ValueError(
                f"The mode with Laplacian eigenvalue {softest:g} has squared "
                f"frequency {float(np.min(frequencies)):g}, so nothing "
                "restores it: forced, its displacement performs a random "
                "walk, and there is no stationary law. On a domain with a "
                "constant mode, whose eigenvalue is zero, give a positive "
                "mass."
            )
        spectrum = _noise_spectrum(noise, velocity_space)
        if not unsafe:

            def velocity(eigenvalues: np.ndarray) -> np.ndarray:
                return np.asarray(noise(eigenvalues), dtype=float) / (2.0 * damping)

            def displacement(eigenvalues: np.ndarray) -> np.ndarray:
                return velocity(eigenvalues) / (mass + wave_speed**2 * eigenvalues)

            remedy = (
                "Give a noise spectrum that decays faster, such as "
                f"{_DECAYING}, with a length scale and a larger order."
            )
            _require_trace_class(
                velocity_space,
                velocity,
                "The stationary covariance of the velocity, the noise "
                "spectrum over twice the damping,",
                remedy,
            )
            # In the displacement space's metric the variance carries the
            # ratio of the two metrics, which grows like the eigenvalue to
            # the difference of the Sobolev orders.
            _require_trace_class(
                displacement_space,
                displacement,
                "The stationary covariance of the displacement, in the "
                "displacement space's metric,",
                remedy
                + " A displacement space of lower Sobolev order asks less of it.",
                gained=displacement_space.order - velocity_space.order,
            )
        self._displacement_space = displacement_space
        self._velocity_space = velocity_space
        self._damping = damping
        self._wave_speed = wave_speed
        self._mass = mass
        self._frequencies = frequencies
        self._spectrum = spectrum
        # The variance the forcing gives the velocity's coefficient on each
        # mode, per unit time: the operator's eigenvalue over the metric's.
        rate = spectrum / velocity_space.metric_values
        #: The stationary variances of the two coefficients of each mode.
        self._stationary_variances = np.stack(
            [rate / (2.0 * damping * frequencies), rate / (2.0 * damping)], axis=1
        )
        #: The two spaces' metrics on each mode.
        self._metrics = np.stack(
            [displacement_space.metric_values, velocity_space.metric_values], axis=1
        )
        self._stationary: GaussianMeasure | None = None

    # ----------------------------------------------------------------- #
    #                              Structure                            #
    # ----------------------------------------------------------------- #

    @property
    def displacement_space(self) -> SymmetricSpace:
        """The space the displacement lives in."""
        return self._displacement_space

    @property
    def velocity_space(self) -> SymmetricSpace:
        """The space the velocity lives in."""
        return self._velocity_space

    @property
    def damping(self) -> float:
        """The friction coefficient."""
        return self._damping

    @property
    def wave_speed(self) -> float:
        """The wave speed."""
        return self._wave_speed

    @property
    def mass(self) -> float:
        """The restoring coefficient of the constant mode."""
        return self._mass

    @property
    def squared_frequencies(self) -> np.ndarray:
        """The squared frequency of each spectral mode,
        ``mass + wave_speed^2 * lambda``."""
        return self._frequencies

    @property
    def noise_spectrum(self) -> np.ndarray:
        """The forcing's variance per unit time on each spectral mode: the
        eigenvalues of its covariance in the velocity space's metric."""
        return self._spectrum

    def __repr__(self) -> str:
        return (
            f"DampedWave({self._displacement_space!r}, {self._velocity_space!r}, "
            f"damping={self._damping:g}, wave_speed={self._wave_speed:g}, "
            f"mass={self._mass:g})"
        )

    # ----------------------------------------------------------------- #
    #                         Mode-by-mode algebra                      #
    # ----------------------------------------------------------------- #

    def mode_propagators(self, duration: float, /) -> np.ndarray:
        r"""The propagator of each mode's two coefficients, as matrices.

        The exponential of ``tau [[0, 1], [-omega^2, -gamma]]``. With
        ``delta = gamma^2 / 4 - omega^2`` that matrix is ``-gamma / 2`` times
        the identity plus one whose square is ``delta`` times the identity,
        so the exponential is

        .. math::

            e^{-\gamma\tau/2}\,\bigl(C\,I + S\,N\bigr),\qquad
            N = \begin{pmatrix}\gamma/2 & 1\\ -\omega^2 & -\gamma/2\end{pmatrix},

        with ``C = cosh(sqrt(delta) tau)`` and
        ``S = sinh(sqrt(delta) tau) / sqrt(delta)``: hyperbolic for an
        overdamped mode, trigonometric for an underdamped one, and
        ``C = 1``, ``S = tau`` between. It is formed from the two decaying
        exponentials, so that a strongly overdamped mode over a long time
        does not overflow.

        Args:
            duration: the elapsed time, non-negative.

        Returns:
            An array of shape ``(dim, 2, 2)``: for each spectral mode, the
            matrix taking its displacement and velocity coefficients at one
            time to those an elapsed time later.

        Raises:
            ValueError: for a negative elapsed time.
        """
        return self._propagators(self._forward(duration))

    def _propagators(self, durations: float | np.ndarray, /) -> np.ndarray:
        """The mode propagators over an elapsed time for each mode: one
        time for all of them, or an array with one for each."""
        half = 0.5 * self._damping
        frequencies = self._frequencies
        delta = half**2 - frequencies
        root = np.sqrt(delta.astype(complex))
        # The slower of the two rates. For an overdamped mode it is the
        # difference of two nearly equal numbers, and is formed from the
        # product of the two rates, the squared frequency, instead.
        slow = np.where(delta > 0.0, -frequencies / (half + root), root - half)
        plus = np.exp(slow * durations)
        minus = np.exp((-root - half) * durations)
        even = (0.5 * (plus + minus)).real
        # sinh(z) / z from the decaying exponential and expm1, which lose
        # nothing where the two exponentials are close, and by its series
        # where z is too small to divide by.
        phase = root * durations
        small = np.abs(phase) < 1.0e-4
        series = (
            durations * np.exp(-half * durations) * (1.0 + delta * durations**2 / 6.0)
        )
        odd = np.where(
            small,
            series,
            (-plus * np.expm1(-2.0 * phase) / (2.0 * np.where(small, 1.0, root))).real,
        )
        result = np.empty((frequencies.size, 2, 2))
        result[:, 0, 0] = even + half * odd
        result[:, 0, 1] = odd
        result[:, 1, 0] = -frequencies * odd
        result[:, 1, 1] = even - half * odd
        return result

    def _block(self, slices: np.ndarray, /) -> LinearOperator:
        """The operator on the state space acting on each mode's two
        coefficients by a matrix, ``slices[k]`` for mode ``k``: a block
        operator of four functions of the Laplacian, applied as a whole."""
        if self._displacement_space == self._velocity_space:
            return SpectralBlockLinearOperator(self._state_space, slices)
        return _ModeBlockOperator(self._state_space, slices)

    def _propagator(self, duration: float, /) -> LinearOperator:
        return self._block(self.mode_propagators(duration))

    # ----------------------------------------------------------------- #
    #                              The noise                            #
    # ----------------------------------------------------------------- #

    def _noise_covariances(self, duration: float, /) -> np.ndarray:
        r"""The covariance the forcing gives each mode's two coefficients
        over an elapsed time, as matrices.

        With ``r(t)`` the response of the mode's displacement and velocity
        a time ``t`` after a unit kick to the velocity, the second column
        of its propagator, and ``s`` the forcing's variance on the velocity
        coefficient per unit time, the covariance is

        .. math::

            Q(\tau) = s \int_0^\tau r(t)\, r(t)^T\, dt
                     = B - E(\tau)\, B\, E(\tau)^T,

        with ``B`` the stationary covariance and ``E`` the propagator. The
        second form is a difference that cancels over a short interval: the
        displacement's variance grows like ``tau^3`` and is the difference
        of two numbers that do not shrink at all. So it is used only on a
        mode whose propagator leaves less than half of the stationary
        covariance, and on the others the integral is formed, in two steps
        that add only non-negative matrices:

        * over a time short enough that the mode neither decays nor turns
          through more than a radian, by Gauss-Legendre quadrature, to
          rounding;
        * from there to the elapsed time by doubling,
          ``Q(2 t) = Q(t) + E(t) Q(t) E(t)^T``: the integral over the
          second half is the one over the first, carried forward.

        Args:
            duration: the elapsed time, non-negative.

        Returns:
            An array of shape ``(dim, 2, 2)``: for each spectral mode, the
            covariance of the displacement and velocity coefficients the
            forcing adds.

        Raises:
            ValueError: for a negative elapsed time.
        """
        duration = self._forward(duration)
        stationary = self._stationary_variances
        frequencies = self._frequencies
        propagators = self._propagators(duration)
        carried = np.einsum("kij,kj,klj->kil", propagators, stationary, propagators)
        covariances = -carried
        covariances[:, 0, 0] += stationary[:, 0]
        covariances[:, 1, 1] += stationary[:, 1]
        # What the propagator leaves, with each field in units of its
        # stationary standard deviation: the ratio of the two is the
        # frequency, whatever the forcing.
        scaled = propagators.copy()
        scaled[:, 0, 1] *= np.sqrt(frequencies)
        scaled[:, 1, 0] /= np.sqrt(frequencies)
        integrated = np.sum(scaled**2, axis=(1, 2)) > _SETTLED
        if not np.any(integrated):
            return covariances

        half = 0.5 * self._damping
        root = np.sqrt((half**2 - frequencies).astype(complex))
        fastest = np.maximum(np.abs(root - half), np.abs(root + half))
        turns = np.where(integrated, fastest * duration / _RESOLVED, 1.0)
        doublings = np.ceil(np.log2(np.maximum(turns, 1.0)))
        base = duration / 2.0**doublings
        direct = np.zeros_like(covariances)
        for node, weight in zip(_NODES, _WEIGHTS):
            response = self._propagators(node * base)[:, :, 1]
            direct += weight * response[:, :, None] * response[:, None, :]
        # The forcing's variance on the velocity coefficient per unit time.
        direct *= (2.0 * self._damping * stationary[:, 1] * base)[:, None, None]
        for level in range(int(doublings.max())):
            later = integrated & (doublings > level)
            flow = self._propagators(base * 2.0**level)[later]
            direct[later] += flow @ direct[later] @ np.swapaxes(flow, -1, -2)
        covariances[integrated] = direct[integrated]
        return covariances

    def interval_noise(self, duration: float, /) -> GaussianMeasure:
        """The law of what the forcing adds to the state over an elapsed time.

        Centered, and on each mode the covariance of the two coefficients is
        ``B - E B E^T``: the stationary covariance less what the propagator
        leaves of it, formed as an integral where that difference cancels, so
        that it is as accurate over a short interval as over a long one.
        Displacement and velocity are correlated in it, the velocity having
        been forced and the displacement having followed.

        Args:
            duration: the elapsed time, non-negative.

        Returns:
            The measure on the state space, with its covariance factor, so
            that it can be drawn from.

        Raises:
            ValueError: for a negative elapsed time.
        """
        covariances = self._noise_covariances(duration)
        covariances = 0.5 * (covariances + np.swapaxes(covariances, -1, -2))
        # A triangular factor, ``L L^T == S`` mode by mode, in closed form.
        # The entries of ``S`` differ by powers of the elapsed time, and a
        # factor through its eigenvectors would round the displacement's
        # variance to the precision of the velocity's.
        variances = np.clip(covariances[:, 0, 0], 0.0, None)
        first = np.sqrt(variances)
        cross = np.divide(
            covariances[:, 0, 1], first, out=np.zeros_like(first), where=first > 0.0
        )
        roots = np.zeros_like(covariances)
        roots[:, 0, 0] = first
        roots[:, 1, 0] = cross
        roots[:, 1, 1] = np.sqrt(np.clip(covariances[:, 1, 1] - cross**2, 0.0, None))

        # A covariance of coefficients ``S`` is the operator with matrix
        # ``S G`` on them, ``G`` the metric, and ``L sqrt(G)`` is a factor
        # of it when ``L L^T == S``: white noise has coefficients of
        # variance ``1 / G``.
        metrics = self._metrics
        covariance = self._block(covariances * metrics[:, None, :]).with_traits(
            Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE
        )
        factor = self._block(roots * np.sqrt(metrics)[:, None, :])
        # The model has judged its own covariances already.
        return GaussianMeasure(
            self._state_space,
            covariance=covariance,
            covariance_factor=factor,
            unsafe=True,
        )

    @property
    def stationary_measure(self) -> GaussianMeasure:
        """The law the state settles into, which the forecast leaves
        unchanged.

        Centered, with displacement and velocity independent: the product
        of an invariant measure on each space, of variances
        ``s / (2 gamma omega^2)`` and ``s / (2 gamma)`` on the coefficients
        of each mode.
        """
        if self._stationary is None:
            # An invariant measure takes the covariance's eigenvalues in its
            # space's own metric: the coefficients' variances times it.
            spectra = self._stationary_variances * self._metrics
            spaces = (self._displacement_space, self._velocity_space)
            self._stationary = GaussianMeasure.from_product(
                [
                    space.invariant_measure(spectra[:, index], unsafe=True)
                    for index, space in enumerate(spaces)
                ],
                domain=self._state_space,
            )
        return self._stationary
