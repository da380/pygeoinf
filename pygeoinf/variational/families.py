"""
Families of measures, described by what they contain.

Variational inference chooses a set of measures absolutely continuous with
respect to the prior and returns the member nearest the posterior in
relative entropy. :class:`MeasureFamily` describes that set by properties a
user can reason about without knowing how the set is built
(``docs/variational.tex``), and builds the
:class:`~pygeoinf.variational.transport.TransportMap` whose members are it:

* the **support**, the directions the family may change. A finite support
  (:class:`Functionals`, :class:`Band`, :class:`LikelihoodInformed`) keeps
  the reference's conditional law given ``r`` functionals ``R``, and
  changes only the law of their values: the set of measures whose density
  against the reference is a function of ``R u``. When the data see the
  model only through ``R`` the posterior is in that set; otherwise the
  least error in it is bounded by how much the potential depends on the
  rest. :class:`WholeSpace` reads the whole field;
* the **scale**, the most the family may narrow the reference along the
  support, which sets the linear stages, its Gaussian part;
* the **contrast**, in nats: the deepest dip between two modes the family
  may make along a coordinate, which sets the nonlinear stages. Zero gives a
  Gaussian family;
* the **resolution**, the narrowest feature it may make, in the reference's
  standard deviations, which bounds each stage's sharpness;
* the **interaction** of the support's coordinates: ``"full"``, or
  ``"independent"`` to shape each on its own.

Linear stages come first, then the nonlinear ones. The family is resolved
for a reference, and for data when its support depends on them, by
:meth:`MeasureFamily.resolve`, which returns a :class:`ResolvedFamily`: the
transport map, the functionals, and a description of the set in words. The
transport maps stay the flexible layer: anything a family builds can be
built, or changed, by hand.

A :class:`LikelihoodInformed` support starts from the directions a Laplace
approximation finds the data inform most, and is enlarged after the fit
along the directions the support's diagnostic finds the potential still
depends on (:meth:`~pygeoinf.variational.results.VariationalPosterior.estimate_support_error`);
:class:`~pygeoinf.inference.variational.VariationalApproximation` runs the
loop.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from numpy.random import Generator

from ..algebra.operators import LinearOperator
from ..algebra.spaces import EuclideanSpace, HilbertSpace
from ..probability.gaussian import GaussianMeasure
from ..probability.reference import GaussianReference
from .couplings import (
    Coupling,
    SandwichCoupling,
    SpectralCoupling,
    SubspaceCoupling,
    _leading_modes,
    _synthesis,
)
from .responses import LinearResponse, TanhResponse
from .transport import (
    Displacement,
    TransportMap,
    _as_gaussian_reference,
    _inclusion,
    _pairing_space,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..inference.laplace import InformedDirections, LaplaceApproximation

__all__ = [
    "Band",
    "FiniteSupport",
    "Functionals",
    "LikelihoodInformed",
    "MeasureFamily",
    "ResolvedFamily",
    "Support",
    "WholeSpace",
]


# --------------------------------------------------------------------- #
#                               Supports                                #
# --------------------------------------------------------------------- #


class Support(ABC):
    """The directions a family may change."""

    @property
    @abstractmethod
    def is_finite(self) -> bool:
        """Whether the family keeps the reference's conditional law given
        finitely many functionals."""

    @abstractmethod
    def describe(self) -> str:
        """The support in words."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class WholeSpace(Support):
    """No finite support: every stage reads the whole field through a
    function of the Laplacian, and moves it everywhere.

    What the family reads is set by the heat kernels' lengths: features
    finer than the least of them are read only through the pointwise term.
    What it writes is shaped by the reference's covariance.

    Args:
        lengths: the heat kernels' lengths; see
            :class:`~pygeoinf.variational.couplings.SpectralCoupling`.
        count: the number of default lengths.
        modes: if given, read and act with smooth weights spanned by this
            many of the Laplacian's leading eigenfunctions, a
            :class:`~pygeoinf.variational.couplings.SandwichCoupling`, so
            that the family may treat parts of the domain differently.

    Raises:
        ValueError: as for the couplings.
    """

    def __init__(
        self,
        /,
        *,
        lengths: Sequence[float] | None = None,
        count: int = 4,
        modes: int | None = None,
    ) -> None:
        spectral = SpectralCoupling(lengths=lengths, count=count)
        self._coupling: Coupling = (
            spectral
            if modes is None
            else SandwichCoupling(spectral=spectral, modes=modes)
        )
        self._modes = modes

    @property
    def is_finite(self) -> bool:
        """False."""
        return False

    def coupling(self) -> Coupling:
        """The coupling every stage uses."""
        return self._coupling

    def describe(self) -> str:
        """The support in words."""
        weights = "" if self._modes is None else f", weighted by {self._modes} modes"
        return f"the whole space, read through {self._coupling!r}{weights}"

    def __repr__(self) -> str:
        return f"WholeSpace(coupling={self._coupling!r})"


class FiniteSupport(Support):
    """A support of finitely many functionals: the family keeps the
    reference's conditional law given their values.

    Supports of this kind add, ``Band(8) + Functionals(operator)``, to the
    support of both sets of functionals.
    """

    @property
    def is_finite(self) -> bool:
        """True."""
        return True

    @abstractmethod
    def functionals(
        self,
        reference: GaussianReference,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
    ) -> tuple[LinearOperator, "InformedDirections | None"]:
        """The functionals, as an operator from the model space or the pairing
        space, and the informed directions they came from, if any.

        Args:
            reference: the reference the family transports.
            data: the observations, for a support that depends on them.
            laplace: a Laplace approximation to take informed directions
                from, when the support has none of its own.

        Returns:
            The operator, and the informed directions or ``None``.
        """

    def __add__(self, other: "FiniteSupport") -> "FiniteSupport":
        if not isinstance(other, FiniteSupport):
            return NotImplemented
        return _SupportSum(self, other)


class Functionals(FiniteSupport):
    """The functionals of a given operator: the linear part of a forward
    problem, a set of local averages, any bounded functionals.

    For the family to be the same on every grid, the functionals must be
    bounded on ``L2``; see
    :class:`~pygeoinf.variational.couplings.SubspaceCoupling`.

    Args:
        operator: from the model space, or from the pairing space, to a
            space of dimension ``r``.

    Raises:
        TypeError: if it is not a linear operator.
    """

    def __init__(self, operator: LinearOperator, /) -> None:
        if not isinstance(operator, LinearOperator):
            raise TypeError(
                f"Functionals are a LinearOperator, not a {type(operator).__name__}."
            )
        self._operator = operator

    @property
    def operator(self) -> LinearOperator:
        """The operator whose components are the functionals."""
        return self._operator

    def functionals(
        self,
        reference: GaussianReference,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
    ) -> tuple[LinearOperator, None]:
        """The operator as given.

        Args:
            reference: the reference the family transports.
            data: not used.
            laplace: not used.

        Returns:
            The operator, and no informed directions.
        """
        return self._operator, None

    def describe(self) -> str:
        """The support in words."""
        return _counted(self._operator.codomain.dim, "given functional")

    def __repr__(self) -> str:
        return f"Functionals({self._operator.codomain.dim})"


class Band(FiniteSupport):
    """The field's coefficients on the Laplacian's leading eigenfunctions.

    The family keeps the reference's law of the field *given* these
    coefficients, and changes theirs. When the reference is invariant, a
    function of the Laplacian, the rest of the coefficients are independent
    of these and keep their own law; otherwise the family also moves them,
    through their correlation with these, as the posterior does.

    Args:
        modes: how many eigenfunctions, completed to the end of the last
            eigenvalue so that the span is invariant.

    Raises:
        ValueError: for fewer than one mode.
        TypeError: when resolved, on a space without Laplacian eigenvalues.
    """

    def __init__(self, modes: int, /) -> None:
        if modes < 1:
            raise ValueError(f"A band has one mode at least, got {modes}.")
        self._modes = int(modes)

    @property
    def modes(self) -> int:
        """How many eigenfunctions, before completion."""
        return self._modes

    def functionals(
        self,
        reference: GaussianReference,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
    ) -> tuple[LinearOperator, None]:
        """The coefficients, as an operator from the pairing space.

        Args:
            reference: the reference the family transports.
            data: not used.
            laplace: not used.

        Returns:
            The operator, and no informed directions.

        Raises:
            TypeError: on a space without Laplacian eigenvalues.
        """
        pairing = _pairing_space(reference.domain)
        return _synthesis(pairing, _leading_modes(pairing, self._modes)).adjoint, None

    def describe(self) -> str:
        """The support in words."""
        return f"the leading {self._modes} Laplacian modes"

    def __repr__(self) -> str:
        return f"Band({self._modes})"


class LikelihoodInformed(FiniteSupport):
    """The directions the data inform most, from a Laplace approximation, and
    those the fitted family finds the potential still depends on.

    The first functionals are those of
    :meth:`~pygeoinf.inference.laplace.LaplaceApproximation.informed_directions`
    at the mode: as many as *rank*, or the fewest whose linearized support
    error is within *tolerance*, or all the approximation computed. The
    error is the linearized problem's against the prior
    (:class:`~pygeoinf.inference.laplace.InformedDirections`), which ranks the
    directions by what the data tell about them.

    After a fit, the support's diagnostic estimates what the support still
    misses, from the potential's gradient at draws of the fitted measure. If
    it exceeds *tolerance*, the support is enlarged by the directions that
    lower it most, at most *added* of them, and the family is fitted again;
    *rounds* times at most.

    Args:
        laplace: the Laplace approximation, with a rank. If omitted, the
            estimator's reference, when that is one.
        rank: how many informed directions to start from.
        tolerance: in nats: the linearized support error to start from when
            no rank is given, and the diagnostic's estimate to reach by
            enlarging.
        rounds: how many times the support may be enlarged; zero to keep
            the first.
        added: the most directions one enlargement adds.
        draws: the draws of the fitted measure the diagnostic uses.
        rng: the generator for them.
        n_jobs: workers over them.

    Raises:
        ValueError: for a rank below one, a tolerance that is not positive,
            negative rounds, fewer than one direction added, or fewer than
            two draws.
    """

    def __init__(
        self,
        /,
        *,
        laplace: "LaplaceApproximation | None" = None,
        rank: int | None = None,
        tolerance: float = 0.1,
        rounds: int = 1,
        added: int = 8,
        draws: int = 64,
        rng: Generator | None = None,
        n_jobs: int | None = None,
    ) -> None:
        if rank is not None and rank < 1:
            raise ValueError(f"A support has one direction at least, got {rank}.")
        if not tolerance > 0.0:
            raise ValueError(f"A tolerance is positive, got {tolerance}.")
        if rounds < 0:
            raise ValueError(
                f"The rounds of enlargement are not negative, got {rounds}."
            )
        if added < 1:
            raise ValueError(
                f"An enlargement adds one direction at least, got {added}."
            )
        if draws < 2:
            raise ValueError(f"The diagnostic uses two draws at least, got {draws}.")
        self._laplace = laplace
        self._rank = rank
        self._tolerance = float(tolerance)
        self._rounds = int(rounds)
        self._added = int(added)
        self._draws = int(draws)
        self._rng = rng
        self._n_jobs = n_jobs

    @property
    def laplace(self) -> "LaplaceApproximation | None":
        """The Laplace approximation as given."""
        return self._laplace

    @property
    def tolerance(self) -> float:
        """In nats."""
        return self._tolerance

    @property
    def rounds(self) -> int:
        """How many times the support may be enlarged."""
        return self._rounds

    @property
    def added(self) -> int:
        """The most directions one enlargement adds."""
        return self._added

    @property
    def draws(self) -> int:
        """The draws the diagnostic uses."""
        return self._draws

    @property
    def rng(self) -> Generator | None:
        """The generator for the diagnostic's draws."""
        return self._rng

    @property
    def n_jobs(self) -> int | None:
        """Workers over the diagnostic's draws."""
        return self._n_jobs

    def functionals(
        self,
        reference: GaussianReference,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
        at: Any = None,
    ) -> tuple[LinearOperator, "InformedDirections"]:
        """The informed directions' functionals, from the model space.

        Args:
            reference: the reference the family transports.
            data: the observations.
            laplace: the Laplace approximation to use when the support has
                none of its own.
            at: where to take the directions; the mode if omitted.

        Returns:
            The operator, and the informed directions.

        Raises:
            ValueError: with no data, or no Laplace approximation.
        """
        laplace = self._laplace if self._laplace is not None else laplace
        if laplace is None:
            raise ValueError(
                "A likelihood-informed support takes its directions from a "
                "LaplaceApproximation with a rank: give one to the support, or "
                "use one as the estimator's reference."
            )
        if data is None:
            raise ValueError("A likelihood-informed support depends on the data.")
        informed = laplace.informed_directions(data, at=at)
        if informed.count == 0:
            raise ValueError("The data inform no direction at the mode.")
        if self._rank is not None:
            rank = min(self._rank, informed.count)
        else:
            rank = informed.rank_for(self._tolerance)
        return informed.reading(rank=rank), _Truncated(informed, rank)

    def describe(self) -> str:
        """The support in words."""
        return "likelihood-informed directions"

    def __repr__(self) -> str:
        return (
            f"LikelihoodInformed(rank={self._rank}, tolerance={self._tolerance:g}, "
            f"rounds={self._rounds})"
        )


class _SupportSum(FiniteSupport):
    """The support of two sets of functionals together."""

    def __init__(self, first: FiniteSupport, second: FiniteSupport, /) -> None:
        self._parts = (first, second)

    def functionals(
        self,
        reference: GaussianReference,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
    ) -> tuple[LinearOperator, "InformedDirections | None"]:
        """Both sets of functionals, stacked, from the model space.

        Args:
            reference: the reference the family transports.
            data: the observations, for a part that depends on them.
            laplace: a Laplace approximation, for a likelihood-informed part.

        Returns:
            The operator, and the informed directions of a likelihood-informed
            part, if any.
        """
        operators, informed = [], None
        for part in self._parts:
            operator, found = part.functionals(reference, data=data, laplace=laplace)
            operators.append(operator)
            informed = found if found is not None else informed
        return _stack(reference.domain, operators), informed

    def describe(self) -> str:
        """The support in words."""
        return " and ".join(part.describe() for part in self._parts)

    def __repr__(self) -> str:
        return f"{self._parts[0]!r} + {self._parts[1]!r}"


class _Truncated:
    """Informed directions with the rank a support kept."""

    def __init__(self, informed: "InformedDirections", rank: int, /) -> None:
        self.informed = informed
        self.rank = int(rank)

    @property
    def support_error(self) -> float:
        """The linearized support error of the directions kept."""
        return self.informed.support_error(self.rank)

    @property
    def narrowing(self) -> float:
        """The most the data narrow the prior along them."""
        return self.informed.narrowing(self.rank)


# --------------------------------------------------------------------- #
#                               Families                                #
# --------------------------------------------------------------------- #


class MeasureFamily:
    """A family of measures equivalent to the prior, described by what it
    contains.

    Resolved for a reference (:meth:`resolve`), it builds a
    :class:`~pygeoinf.variational.transport.TransportMap`: the linear stages
    of its Gaussian part, then the ``tanh`` stages of its contrast, each on
    the support's coupling, with the sharpness bounded by the resolution.

    The stage counts follow from the contraction bound, which holds for
    every member. A linear stage scales the reference's standard deviation
    along a coordinate by a factor in ``[1 - rho, 1 + rho]``, so narrowing it
    by ``s`` takes ``log(1 / s) / -log(1 - rho)`` of them. A ``tanh`` stage
    stretches or compresses a coordinate by at most ``1 + rho`` or
    ``1 - rho``, so it deepens a dip between two modes by at most
    ``-log(1 - rho)`` nats, and a contrast of ``C`` nats takes
    ``C / -log(1 - rho)`` of them.

    Args:
        support: the directions the family may change: a finite support,
            or :class:`WholeSpace`.
        scale: the most the family may narrow the reference's standard
            deviation along the support, in ``(0, 1]``; one means no linear
            stage. If omitted: none when the reference is a fitted Gaussian
            (it has a chart), the informed directions' own narrowing for a
            likelihood-informed support on the prior, and one linear stage
            otherwise.
        contrast: the deepest dip between two modes, in nats, along a
            coordinate of the support; zero for a Gaussian family.
        resolution: the narrowest feature, in the reference's standard
            deviations along a coordinate of the support (for the whole
            space, in units of the largest), in ``(0, 2)``.
        interaction: ``"full"``, or ``"independent"`` to shape each
            coordinate of a finite support on its own.
        contraction: ``rho``; 0.8 on a finite support, where determinants
            are exact and inverses cheap, and 0.5 on the whole space, if
            omitted.
        offset_modes: for the whole space, how many Laplacian modes span
            each stage's offset.

    Raises:
        TypeError: if the support is not a :class:`Support`.
        ValueError: for a scale outside ``(0, 1]``, a negative contrast, a
            resolution outside ``(0, 2)``, an unknown interaction, an
            independent interaction on the whole space, or a contraction
            outside ``(0, 1)``.
    """

    def __init__(
        self,
        support: Support,
        /,
        *,
        scale: float | None = None,
        contrast: float = 2.0,
        resolution: float = 0.1,
        interaction: str = "full",
        contraction: float | None = None,
        offset_modes: int = 9,
    ) -> None:
        if not isinstance(support, Support):
            raise TypeError(f"A support is a Support, not a {type(support).__name__}.")
        if scale is not None and not 0.0 < scale <= 1.0:
            raise ValueError(f"A scale lies in (0, 1], got {scale}.")
        if not contrast >= 0.0:
            raise ValueError(f"A contrast is not negative, got {contrast}.")
        if not 0.0 < resolution < 2.0:
            raise ValueError(f"A resolution lies in (0, 2), got {resolution}.")
        if interaction not in ("full", "independent"):
            raise ValueError(
                f'The interaction is "full" or "independent", got {interaction!r}.'
            )
        if interaction == "independent" and not support.is_finite:
            raise ValueError(
                "The whole space has no coordinates to shape independently: "
                "give a finite support."
            )
        if contraction is not None and not 0.0 < contraction < 1.0:
            raise ValueError(f"The contraction lies in (0, 1), got {contraction}.")
        self._support = support
        self._scale = None if scale is None else float(scale)
        self._contrast = float(contrast)
        self._resolution = float(resolution)
        self._interaction = interaction
        self._contraction = (
            (0.8 if support.is_finite else 0.5)
            if contraction is None
            else float(contraction)
        )
        self._offset_modes = int(offset_modes)

    @property
    def support(self) -> Support:
        """The directions the family may change."""
        return self._support

    @property
    def scale(self) -> float | None:
        """The most the family may narrow the reference, or ``None`` for the
        default."""
        return self._scale

    @property
    def contrast(self) -> float:
        """The deepest dip between two modes, in nats."""
        return self._contrast

    @property
    def resolution(self) -> float:
        """The narrowest feature, in standard deviations."""
        return self._resolution

    @property
    def interaction(self) -> str:
        """``"full"`` or ``"independent"``."""
        return self._interaction

    @property
    def contraction(self) -> float:
        """``rho``."""
        return self._contraction

    @property
    def nonlinear_stages(self) -> int:
        """The ``tanh`` stages the contrast takes."""
        return math.ceil(self._contrast / _stage_contrast(self._contraction) - 1e-12)

    def linear_stages(self, scale: float, /) -> int:
        """The linear stages that narrow the reference by *scale*."""
        if scale >= 1.0:
            return 0
        return math.ceil(
            math.log(1.0 / scale) / _stage_contrast(self._contraction) - 1e-12
        )

    def resolve(
        self,
        reference: GaussianReference | GaussianMeasure,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
        at: Any = None,
    ) -> "ResolvedFamily":
        """The family on a reference: its transport map and its description.

        Args:
            reference: the reference the family transports.
            data: the observations, for a support that depends on them.
            laplace: a Laplace approximation, for a likelihood-informed
                support that has none of its own.
            at: for a likelihood-informed support, where to take the
                directions; the mode if omitted.

        Returns:
            The resolved family.

        Raises:
            ValueError: if the family has no stage, being neither Gaussian
                nor otherwise, or as the support raises.
        """
        reference = _as_gaussian_reference(reference)
        support = self._support
        if not support.is_finite:
            return self._build(reference, None, None)
        if isinstance(support, LikelihoodInformed):
            operator, informed = support.functionals(
                reference, data=data, laplace=laplace, at=at
            )
        else:
            operator, informed = support.functionals(
                reference, data=data, laplace=laplace
            )
        return self._build(reference, operator, informed)

    def enlarged(
        self, resolved: "ResolvedFamily", directions: Sequence[Any], /
    ) -> "ResolvedFamily":
        """The family resolved on the same reference with its finite support
        enlarged by functionals given by their representers.

        Args:
            resolved: the family as resolved before.
            directions: representers, in the model space, of the functionals
                to add: those of
                :meth:`~pygeoinf.variational.results.SupportError.directions`,
                say.

        Returns:
            The family on the enlarged support.

        Raises:
            ValueError: if the family's support is the whole space, or no
                direction is given.
        """
        if resolved.functionals is None:
            raise ValueError("The whole space has no support to enlarge.")
        directions = list(directions)
        if not directions:
            raise ValueError("An enlargement adds one direction at least.")
        space = resolved.reference.domain
        added = LinearOperator.from_vectors(space, directions).adjoint
        operator = _stack(space, [resolved.functionals, added])
        return self._build(
            resolved.reference,
            operator,
            resolved._informed,
            added=resolved.added + len(directions),
        )

    def _build(
        self,
        reference: GaussianReference,
        operator: LinearOperator | None,
        informed: "_Truncated | None",
        /,
        *,
        added: int = 0,
    ) -> "ResolvedFamily":
        """The stages on the support's coupling, and the record of them."""
        if operator is None:
            coupling = self._support.coupling()
        else:
            coupling = SubspaceCoupling(
                operator, independent=self._interaction == "independent"
            )
        scale = self._scale
        if scale is None:
            if reference.rank > 0:
                scale = 1.0
            elif informed is not None:
                scale = informed.narrowing
            else:
                scale = math.exp(-_stage_contrast(self._contraction))
        linear, nonlinear = self.linear_stages(scale), self.nonlinear_stages
        if linear + nonlinear == 0:
            raise ValueError(
                "A family with no Gaussian part and no contrast is the reference "
                "alone: give a scale below one or a positive contrast."
            )
        stages = [
            Displacement(
                coupling=coupling,
                response=LinearResponse() if index < linear else TanhResponse(),
                offset_modes=self._offset_modes,
                resolution=self._resolution,
            )
            for index in range(linear + nonlinear)
        ]
        transport = TransportMap(stages=stages, contraction=self._contraction)
        return ResolvedFamily(
            self,
            reference,
            transport,
            operator,
            informed,
            linear_stages=linear,
            nonlinear_stages=nonlinear,
            added=added,
        )

    def transport(
        self,
        reference: GaussianReference | GaussianMeasure,
        /,
        *,
        data: Any = None,
        laplace: "LaplaceApproximation | None" = None,
    ) -> TransportMap:
        """The transport map the family builds on a reference, to inspect or
        change by hand.

        Args:
            reference: the reference the family transports.
            data: the observations, for a support that depends on them.
            laplace: a Laplace approximation, for a likelihood-informed
                support that has none of its own.

        Returns:
            The transport map.
        """
        return self.resolve(reference, data=data, laplace=laplace).transport

    def __repr__(self) -> str:
        return (
            f"MeasureFamily({self._support!r}, scale={self._scale}, "
            f"contrast={self._contrast:g}, resolution={self._resolution:g}, "
            f"interaction={self._interaction!r}, contraction={self._contraction:g})"
        )


class ResolvedFamily:
    """A :class:`MeasureFamily` on a reference: its transport map, its
    support's functionals, and what the set contains, in words
    (:meth:`describe`).

    Attributes:
        family: the description it was resolved from.
        reference: the reference.
        transport: the transport map whose members are the family.
        functionals: the finite support's functionals, or ``None`` for the
            whole space.
        linear_stages: the stages of the Gaussian part.
        nonlinear_stages: the ``tanh`` stages.
        added: how many functionals enlargement added to the support.
    """

    def __init__(
        self,
        family: MeasureFamily,
        reference: GaussianReference,
        transport: TransportMap,
        functionals: LinearOperator | None,
        informed: "_Truncated | None",
        /,
        *,
        linear_stages: int,
        nonlinear_stages: int,
        added: int = 0,
    ) -> None:
        self.family = family
        self.reference = reference
        self.transport = transport
        self.functionals = functionals
        self._informed = informed
        self.linear_stages = int(linear_stages)
        self.nonlinear_stages = int(nonlinear_stages)
        self.added = int(added)
        self._pairing = _pairing_space(reference.domain)
        self._parameters: int | None = None

    @property
    def rank(self) -> int | None:
        """The finite support's dimension, or ``None`` for the whole space."""
        if self.functionals is None:
            return None
        return self.transport.stages[0].coupling.rank(self._pairing)

    @property
    def informed(self) -> "InformedDirections | None":
        """The informed directions a likelihood-informed support started
        from, or ``None``."""
        return None if self._informed is None else self._informed.informed

    @property
    def linearized_support_error(self) -> float | None:
        """For a likelihood-informed support, the linearized problem's support
        error of the directions it started from, in nats."""
        return None if self._informed is None else self._informed.support_error

    @property
    def contrast_bound(self) -> float:
        """The deepest dip between two modes the family can make along a
        coordinate, in nats: the nonlinear stages' sum."""
        return self.nonlinear_stages * _stage_contrast(self.family.contraction)

    @property
    def scale_range(self) -> tuple[float, float]:
        """The factors the linear stages may scale a standard deviation by,
        least and greatest."""
        rho = self.family.contraction
        return (1.0 - rho) ** self.linear_stages, (1.0 + rho) ** self.linear_stages

    @property
    def parameter_count(self) -> int:
        """The family's number of parameters, ``p``."""
        if self._parameters is None:
            pairing = self._pairing
            total = 0
            for stage in self.transport.stages:
                coupling = stage.coupling
                total += coupling.parameter_space(pairing).dim + 1
                span = coupling.range_synthesis(pairing)
                if span is not None:
                    total += span.domain.dim
                elif getattr(pairing, "laplacian_eigenvalues", None) is not None:
                    total += len(_leading_modes(pairing, stage.offset_modes))
                else:
                    total += pairing.dim
            self._parameters = total
        return self._parameters

    def sample_bias(self, draws: int, /) -> float:
        """``p / (2 N)``, in nats: the order by which a fit's sample average
        falls below the true free energy at its minimizer, for *draws* draws.
        """
        return self.parameter_count / (2.0 * draws)

    def describe(self, *, draws: int | None = None) -> str:
        """The set of measures, in words.

        Args:
            draws: the fit's draws, to report the sample average's bias.

        Returns:
            Several lines of text.
        """
        family = self.family
        source = (
            "the prior"
            if self.reference.rank == 0
            else f"a Gaussian fitted along {self.reference.rank} functionals"
        )
        lines = [f"Measures equivalent to the prior, transported from {source}:"]
        support = family.support.describe()
        if self.functionals is not None:
            support = f"{support}, {_counted(self.rank, 'coordinate')}"
            if self._informed is not None:
                support += (
                    f" ({self._informed.rank} at the mode, linearized support "
                    f"error {self.linearized_support_error:.3g} nats"
                )
                support += f"; {self.added} added)" if self.added else ")"
            elif self.added:
                support += f" ({self.added} added)"
            support += "; the reference's conditional law given them is kept"
        lines.append(f"  support: {support}")
        if self.linear_stages:
            low, high = self.scale_range
            lines.append(
                f"  Gaussian part: {_counted(self.linear_stages, 'linear stage')}, "
                f"standard deviations scaled by {low:.3g} to {high:.3g}"
            )
        else:
            lines.append("  Gaussian part: none beyond the reference")
        lines.append(
            f"  contrast: {_counted(self.nonlinear_stages, 'tanh stage')}, dips of "
            f"at most {self.contrast_bound:.3g} nats along a coordinate"
        )
        if self.nonlinear_stages:
            lines.append(
                f"  resolution: features no narrower than {family.resolution:g} "
                "standard deviations"
            )
        if self.functionals is not None:
            lines.append(f"  interaction: {family.interaction}")
        lines.append(f"  contraction: {family.contraction:g}")
        count = f"  parameters: {self.parameter_count}"
        if draws is not None:
            count += f"; sample-average bias about {self.sample_bias(draws):.3g} nats at {draws} draws"
        lines.append(count)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()

    def __repr__(self) -> str:
        return (
            f"ResolvedFamily(rank={self.rank}, linear_stages={self.linear_stages}, "
            f"nonlinear_stages={self.nonlinear_stages})"
        )


# --------------------------------------------------------------------- #
#                               Internals                               #
# --------------------------------------------------------------------- #


def _counted(count: int, noun: str, /) -> str:
    """``"1 noun"`` or ``"n nouns"``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _stage_contrast(contraction: float, /) -> float:
    """``-log(1 - rho)``: the most one monotone stage changes the log of a
    coordinate's stretching by, and the log of the most a linear stage
    narrows it."""
    return -math.log(1.0 - contraction)


def _stack(
    space: HilbertSpace, operators: Sequence[LinearOperator], /
) -> LinearOperator:
    """Operators onto ``R^r_i`` side by side, as one from the model space onto
    ``R^(sum r_i)``; any from the pairing space are composed with the
    inclusion."""
    parts = []
    for operator in operators:
        if operator.domain != space:
            operator = operator @ _inclusion(space, operator.domain)
        parts.append(operator)
    sizes = [part.codomain.dim for part in parts]
    edges = np.cumsum([0, *sizes])
    codomain = EuclideanSpace(int(edges[-1]))

    def value(u: Any) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(part.codomain.to_components(part(u)), dtype=float)
                for part in parts
            ]
        )

    def adjoint(a: np.ndarray) -> Any:
        result = space.zero()
        for part, start, stop in zip(parts, edges[:-1], edges[1:]):
            piece = part.codomain.from_components(np.asarray(a)[start:stop])
            result = space.add(result, part.adjoint(piece))
        return result

    return LinearOperator.from_callables(space, codomain, value, adjoint=adjoint)
