"""The problem: the toroidal frequencies as an operator on the mantle's
shear modulus and density.

The model space is the direct sum of two copies of one layered space of
radial profiles (:class:`pygeoinf.interval.radial.Layered`), one for each
field's relative perturbation of the reference, with PREM's boundaries
above the core-mantle boundary as its layers' ends, radius in Earth radii.
The layers are independent under the priors, so either field may jump at
every boundary and nowhere else.

The forward operator reads each field at the nodes of the solver's mesh,
each element's nodes in the layer the element lies in, by the layers' basis
matrices, and returns the frequencies, in mHz, of a fixed list of modes
``(n, l)``. Its derivative is the modes' kernels through the same matrices,
its second derivative likewise from perturbation theory. Every integral of
a field over the shell, the constraint's and the properties', is the
quadrature on the solver's nodes, so that each is exactly what the discrete
model sees.

Density keeps the mantle's mass and moment of inertia: the changes
``int rho0 m_rho dV`` and ``(2/3) int rho0 m_rho r^2 dV`` vanish. Two
projections onto the perturbations that keep them: one orthogonal with
respect to the density prior's covariance, through which the prior pushes
forward to the prior conditioned on the constraint, for the Bayesian parts;
one orthogonal in the space's metric, which a set of models is cut down by,
for the set part.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from pygeoinf import EuclideanSpace, GaussianMeasure, LinearOperator, Operator
from pygeoinf.algebra.direct_sum import DirectSum
from pygeoinf.algebra.linearization import Linearization
from pygeoinf.algebra.operators import EvaluationError
from pygeoinf.interval.radial import Layered
from joblib import parallel_config

from pygeoinf.parallel import parallel_map

from .scale import Scale
from .toroidal import Mantle

__all__ = [
    "FIELDS",
    "Forward",
    "Spaces",
    "build_spaces",
    "matched_prior",
    "constraint_rows",
    "projection",
    "property_rows",
    "property_names",
]

FIELDS = ("shear", "density")

#: The names of the default depth ranges, by their radii in km.
_RANGE_NAMES = {
    (3480.0, 3630.0): "D''",
    (3630.0, 5701.0): "lower mantle",
    (5701.0, 5971.0): "transition zone",
    (5971.0, 6346.6): "upper mantle",
}


@dataclass(frozen=True)
class Spaces:
    """The model space and its pieces.

    Attributes:
        mantle: the solver.
        field: the layered space of one field's relative perturbation.
        model: the direct sum of two copies, shear then density.
        evaluation: the matrix taking a field's components to its values at
            the solver's nodes, element by element, shape
            ``(elements * ngll, field.dim)``.
        radius: the surface radius in km, the unit of the space's radii.
    """

    mantle: Mantle
    field: Layered
    model: DirectSum
    evaluation: np.ndarray
    radius: float

    def nodal(self, components: np.ndarray, /) -> np.ndarray:
        """A field's values at the nodes, shape ``(elements, ngll)``."""
        return (self.evaluation @ components).reshape(self.mantle.shape)

    def split(self, vector: Any, /) -> tuple[np.ndarray, np.ndarray]:
        """The two fields' components of a model."""
        field = self.field
        return field.to_components(vector[0]), field.to_components(vector[1])

    def join(self, shear: np.ndarray, density: np.ndarray, /) -> tuple:
        """The model of two fields' components."""
        field = self.field
        return (field.from_components(shear), field.from_components(density))

    def volume_row(self, weight: np.ndarray, /) -> np.ndarray:
        """The derivative components of ``f -> int weight f dV`` over the
        shell, by the quadrature on the solver's nodes; ``weight`` nodal."""
        mantle = self.mantle
        dv = 4.0 * np.pi * mantle.r**2 * mantle.weights
        return (dv * weight).reshape(-1) @ self.evaluation


def build_spaces(scale: Scale, mantle: Mantle | None = None, /) -> Spaces:
    """The layered space of a field, its direct sum, and the evaluation at
    the solver's nodes."""
    mantle = Mantle() if mantle is None else mantle
    radius = mantle.radius / 1e3
    bounds = list(mantle.boundaries / mantle.radius)
    if len(scale.modes) != len(bounds) - 1:
        raise ValueError(
            f"The scale gives basis functions for {len(scale.modes)} layers; "
            f"the mantle has {len(bounds) - 1}."
        )
    floor = scale.space_length / radius
    lengths = [
        min(floor, 0.25 * (top - bottom)) for bottom, top in zip(bounds, bounds[1:])
    ]
    labels = [mantle.model.layer(mantle.base + i).name for i in range(len(bounds) - 1)]
    field = Layered(
        bounds,
        list(scale.modes),
        order=scale.space_order,
        length_scale=lengths,
        labels=labels,
    )
    model = DirectSum([field, field], labels=FIELDS)
    rows = np.zeros((mantle.shape[0], mantle.ngll, field.dim))
    for element, layer in enumerate(mantle.layers):
        radii = list(mantle.r[element] / mantle.radius)
        rows[element, :, field.columns(int(layer))] = field.layers[
            int(layer)
        ].basis_matrix(radii)
    evaluation = rows.reshape(-1, field.dim)
    return Spaces(mantle, field, model, evaluation, radius)


# --------------------------------------------------------------------- #
#                                 Priors                                #
# --------------------------------------------------------------------- #


def _component_covariance(measure: GaussianMeasure) -> np.ndarray:
    """The covariance matrix of a measure's components."""
    space = measure.domain
    inverse = np.linalg.inv(space.gram_matrix())
    return inverse @ measure.covariance.matrix(form="galerkin") @ inverse


def correlation_function(
    spaces: Spaces, measure: GaussianMeasure | np.ndarray, separations: np.ndarray, /
) -> np.ndarray:
    """A field measure's correlation, from the middle of the lower mantle,
    at separations in km up and down, averaged over the two sides; the
    measure may be given by its components' covariance matrix."""
    field = spaces.field
    layer = 1
    bottom, top = field.layer_bounds[layer]
    middle = 0.5 * (bottom + top)
    steps = np.asarray(separations, dtype=float) / spaces.radius
    radii = np.concatenate([[middle], middle + steps, middle - steps])
    rows = field.layers[layer].basis_matrix(list(radii))
    covariance = (
        measure if isinstance(measure, np.ndarray) else _component_covariance(measure)
    )
    block = covariance[field.columns(layer), field.columns(layer)]
    covariance = rows @ block @ rows.T
    std = np.sqrt(np.diag(covariance))
    correlation = covariance[0] / (std[0] * std)
    count = len(steps)
    return 0.5 * (correlation[1 : count + 1] + correlation[count + 1 :])


def correlation_length(
    spaces: Spaces, measure: GaussianMeasure | np.ndarray, /
) -> float:
    """Where a field measure's correlation from the middle of the lower
    mantle falls to 1/e, in km, by linear interpolation; the measure may be
    given by its components' covariance matrix."""
    separations = np.linspace(0.0, 900.0, 181)[1:]
    correlation = correlation_function(spaces, measure, separations)
    below = np.flatnonzero(correlation < np.exp(-1.0))
    if below.size == 0:
        return float("inf")
    k = int(below[0])
    if k == 0:
        return float(separations[0])
    y0, y1 = correlation[k - 1], correlation[k]
    x0, x1 = separations[k - 1], separations[k]
    return float(x0 + (np.exp(-1.0) - y0) * (x1 - x0) / (y1 - y0))


def matched_prior(spaces: Spaces, std: float, scale: Scale, /) -> GaussianMeasure:
    """A field's prior: independent between layers, of the scale's order,
    its pointwise standard deviation ``std``, and its nominal length scale
    solved for so that its correlation from the middle of the lower mantle
    falls to 1/e at the scale's correlation length.

    Raises:
        ValueError: if no nominal length between a tenth and ten times the
            correlation length gives it.
    """

    def prior(length_km: float) -> GaussianMeasure:
        return spaces.field.sobolev_measure(
            scale.prior_order,
            length_scale=length_km / spaces.radius,
            pointwise_std=std,
        ).with_dense_covariance()

    low, high = np.log(0.1 * scale.correlation), np.log(10.0 * scale.correlation)

    def mismatch(log_length: float) -> float:
        return correlation_length(spaces, prior(np.exp(log_length))) - scale.correlation

    if mismatch(low) > 0.0 or mismatch(high) < 0.0:
        raise ValueError(
            f"No nominal length gives a correlation length of "
            f"{scale.correlation:g} km in the lower mantle."
        )
    for _ in range(40):
        middle = 0.5 * (low + high)
        if mismatch(middle) > 0.0:
            high = middle
        else:
            low = middle
        if high - low < 1e-4:
            break
    return prior(float(np.exp(0.5 * (low + high))))


def jump_rows(spaces: Spaces, /) -> np.ndarray:
    """The derivative components, on a field's space, of its jump at each
    interface: the value above less the value below."""
    field = spaces.field
    return np.vstack(
        [
            field.jump_operator(i).matrix(form="components")
            for i in range(len(field.interfaces))
        ]
    )


def correlated(
    spaces: Spaces, measure: GaussianMeasure, std: float, /
) -> GaussianMeasure:
    """A field's prior conditioned on its jump at every interface being
    zero to within a standard deviation ``std``: the layers, independent
    under the measure, become correlated across their interfaces, the
    thinner ones tied to their neighbors. The jumps observed as zero with
    Gaussian errors, so that the result keeps a precision, which an exact
    continuity would not."""
    field = spaces.field
    covariance = _component_covariance(measure)
    rows = jump_rows(spaces)
    lifted = covariance @ rows.T
    updated = covariance - lifted @ np.linalg.solve(
        rows @ lifted + std**2 * np.eye(len(rows)), lifted.T
    )
    updated = 0.5 * (updated + updated.T)
    gram = field.gram_matrix()
    return GaussianMeasure.from_covariance_matrix(
        field, gram @ updated @ gram, form="galerkin"
    )


def effective_parameters(spaces: Spaces, measure: GaussianMeasure, /) -> float:
    """A field measure's effective number of parameters, ``(tr C)^2 /
    tr(C^2)`` of its covariance in the space's metric: the number of equal
    variances that would spread its total as evenly."""
    gram = spaces.field.gram_matrix()
    covariance = _component_covariance(measure) @ gram
    return float(np.trace(covariance) ** 2 / np.trace(covariance @ covariance))


def set_metric(spaces: Spaces, scale: Scale, /) -> np.ndarray:
    """The Galerkin matrix, on the model space, of the set part's metric:
    each field's norm over its prior variance. Where the priors correlate
    the layers, the correlation enters the set part through the prior whose
    ambient ellipsoid is taken in this metric, smaller as its variance is;
    a penalty on the jumps in the metric itself would add a term for each
    jump to a draw's expected size, and so widen the ellipsoid along every
    model the jumps do not see."""
    gram = spaces.field.gram_matrix()
    dim = spaces.field.dim
    metric = np.zeros((2 * dim, 2 * dim))
    for k, std in enumerate((scale.shear_std, scale.density_std)):
        metric[k * dim : (k + 1) * dim, k * dim : (k + 1) * dim] = gram / std**2
    return metric


def joint_prior(shear: GaussianMeasure, density: GaussianMeasure, /) -> GaussianMeasure:
    """The two fields' priors, independent, on the model space."""
    return GaussianMeasure.from_product([shear, density], labels=FIELDS)


# --------------------------------------------------------------------- #
#                      The constraint and its projections               #
# --------------------------------------------------------------------- #


def constraint_rows(spaces: Spaces, /) -> np.ndarray:
    """The derivative components, on a field's space, of the changes of the
    mantle's mass and moment of inertia as fractions of the reference's:
    ``int rho0 m dV / M`` and ``(2/3) int rho0 m r^2 dV / I``."""
    mantle = spaces.mantle
    dv = 4.0 * np.pi * mantle.r**2 * mantle.weights
    rho = mantle.rho0
    r2 = mantle.r**2
    mass = float(np.sum(rho * dv))
    moment = float(np.sum((2.0 / 3.0) * rho * r2 * dv))
    return np.vstack(
        [
            spaces.volume_row(rho) / mass,
            spaces.volume_row((2.0 / 3.0) * rho * r2) / moment,
        ]
    )


def projection(
    spaces: Spaces, rows: np.ndarray, /, *, covariance: np.ndarray | None = None
) -> np.ndarray:
    """The matrix, on a field's components, of the projection onto the
    perturbations every row's functional vanishes on: orthogonal in the
    space's metric, or, given the components' covariance ``C``, with
    respect to ``C``, ``I - C B^T (B C B^T)^-1 B``, through which the
    measure pushes forward to itself conditioned on the functionals'
    vanishing."""
    if covariance is None:
        covariance = np.linalg.inv(spaces.field.gram_matrix())
    lifted = covariance @ rows.T
    return np.eye(spaces.field.dim) - lifted @ np.linalg.solve(rows @ lifted, rows)


def on_density(spaces: Spaces, matrix: np.ndarray, /) -> LinearOperator:
    """An operator on the model space that leaves the shear modulus and
    acts on the density's components by a matrix."""
    dim = spaces.field.dim
    full = np.eye(2 * dim)
    full[dim:, dim:] = matrix
    return LinearOperator.from_matrix(
        spaces.model, spaces.model, full, form="components"
    )


# --------------------------------------------------------------------- #
#                               Properties                              #
# --------------------------------------------------------------------- #


def property_names(scale: Scale, /) -> list[str]:
    """Each property's name: the field and the depth range."""
    radii = scale.property_radii
    ranges = [
        _RANGE_NAMES.get((a, b), f"{a:g}-{b:g} km")
        for a, b in zip(radii[:-1], radii[1:])
    ]
    return [f"{field} {name}" for field in FIELDS for name in ranges]


def property_rows(spaces: Spaces, scale: Scale, /) -> np.ndarray:
    """The derivative components, on the model space, of the volume averages
    of each field over each depth range, shear's first.

    Raises:
        ValueError: if a range does not begin and end on the mantle's layer
            boundaries.
    """
    mantle = spaces.mantle
    boundaries_km = mantle.boundaries / 1e3
    radii = np.asarray(scale.property_radii, dtype=float)
    for radius in radii:
        if not np.any(np.isclose(radius, boundaries_km, rtol=0.0, atol=1e-6)):
            raise ValueError(
                f"A property's range ends at {radius:g} km, which is not one of "
                "the mantle's layer boundaries."
            )
    centers = 0.5 * (mantle.r[:, 0] + mantle.r[:, -1]) / 1e3
    dim = spaces.field.dim
    rows = []
    for column in range(2):
        for bottom, top in zip(radii[:-1], radii[1:]):
            inside = ((centers > bottom) & (centers < top)).astype(float)[:, None]
            weight = np.broadcast_to(inside, mantle.shape)
            volume = float(np.sum(4.0 * np.pi * mantle.r**2 * mantle.weights * weight))
            row = np.zeros(2 * dim)
            row[column * dim : (column + 1) * dim] = spaces.volume_row(weight) / volume
            rows.append(row)
    return np.vstack(rows)


# --------------------------------------------------------------------- #
#                            The forward operator                       #
# --------------------------------------------------------------------- #


class Forward:
    """The frequencies of a list of modes as a function of the two fields.

    An operator from the model space to a Euclidean space of the modes'
    frequencies in mHz, with its derivative and its second derivative,
    which :meth:`operator` builds. A model at which a field's ``1 + m`` is
    not positive at some node is refused by
    :class:`~pygeoinf.algebra.operators.EvaluationError`. The degrees are
    independent, and each evaluation runs over them with ``n_jobs``
    workers.
    """

    def __init__(
        self,
        spaces: Spaces,
        modes: Sequence[tuple[int, int]],
        /,
        *,
        n_jobs: int | None = None,
    ) -> None:
        """
        Args:
            spaces: the spaces.
            modes: the data, as ``(n, l)`` pairs, in the order of the data.
            n_jobs: workers over the degrees.
        """
        self.spaces = spaces
        self.modes = tuple((int(n), int(ell)) for n, ell in modes)
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("A mode is listed twice among the data.")
        for n, ell in self.modes:
            if ell < 2 or n < 0:
                raise ValueError(
                    f"The mode ({n}, {ell}) is not a toroidal free oscillation: "
                    "the degree must be at least two (degree one is a rigid "
                    "rotation) and the overtone number at least zero."
                )
        self.data_space = EuclideanSpace(len(self.modes))
        self.n_jobs = n_jobs
        self.degrees = sorted({ell for _, ell in self.modes})
        self._count = {
            ell: 1 + max(n for n, m in self.modes if m == ell) for ell in self.degrees
        }
        self._place = {mode: i for i, mode in enumerate(self.modes)}
        # The last model's frequencies and derivative, and its spectra, so
        # that a value and a derivative at one model, or second derivatives
        # in many directions, solve each degree's problem once.
        self._jacobian: tuple[bytes, np.ndarray, np.ndarray] | None = None
        self._spectra: tuple[bytes, dict] | None = None

    # -- reading a model -------------------------------------------------

    @staticmethod
    def _key(mu: np.ndarray, rho: np.ndarray, /) -> bytes:
        return mu.tobytes() + rho.tobytes()

    def scales(self, model: Any, /) -> tuple[np.ndarray, np.ndarray]:
        """``1 + m`` of each field at the nodes, or an evaluation error where
        one is not positive."""
        shear, density = self.spaces.split(model)
        mu = 1.0 + self.spaces.nodal(shear)
        rho = 1.0 + self.spaces.nodal(density)
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(rho))):
            raise EvaluationError("The model is not finite at a node of the mantle.")
        if not (np.all(mu > 0.0) and np.all(rho > 0.0)):
            raise EvaluationError(
                "The model makes the shear modulus or the density non-positive "
                "at a node of the mantle."
            )
        return mu, rho

    def _map(self, function, /) -> list:
        """``function`` over the degrees, on threads: the eigen solves
        release the interpreter's lock, and threads share the solver rather
        than pickling it for every task. A failure of the solver, at a model
        whose spectrum is not finite and positive, is an evaluation error."""
        try:
            if self.n_jobs is None or self.n_jobs == 1:
                return [function(ell) for ell in self.degrees]
            with parallel_config(backend="threading"):
                return parallel_map(function, self.degrees, n_jobs=self.n_jobs)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise EvaluationError(
                f"The toroidal problem cannot be solved at this model: {error}"
            ) from error

    # -- the operator's pieces -------------------------------------------

    def value(self, model: Any, /) -> np.ndarray:
        """The frequencies, in mHz."""
        mu, rho = self.scales(model)
        cached = self._jacobian
        if cached is not None and cached[0] == self._key(mu, rho):
            return cached[1].copy()
        mantle = self.spaces.mantle

        def degree(ell: int) -> list:
            return mantle.modes(ell, self._count[ell], mu, rho)

        out = np.empty(len(self.modes))
        for found in self._map(degree):
            for mode in found:
                where = self._place.get((mode.n, mode.ell))
                if where is not None:
                    out[where] = mode.frequency
        return out

    def jacobian(self, model: Any, /) -> tuple[np.ndarray, np.ndarray]:
        """The frequencies and their derivative components, one row each."""
        mu, rho = self.scales(model)
        key = self._key(mu, rho)
        cached = self._jacobian
        if cached is not None and cached[0] == key:
            return cached[1].copy(), cached[2].copy()
        spaces, mantle = self.spaces, self.spaces.mantle

        def degree(ell: int) -> list:
            return [
                (mode, mantle.kernels(mode))
                for mode in mantle.modes(ell, self._count[ell], mu, rho)
            ]

        values = np.empty(len(self.modes))
        rows = np.empty((len(self.modes), spaces.model.dim))
        for found in self._map(degree):
            for mode, (shear, density) in found:
                where = self._place.get((mode.n, mode.ell))
                if where is None:
                    continue
                f = mode.frequency
                # d f = f / (2 omega^2) d omega^2.
                factor = f / (2.0 * mode.omega2)
                values[where] = f
                rows[where] = factor * np.concatenate(
                    [
                        shear.reshape(-1) @ spaces.evaluation,
                        density.reshape(-1) @ spaces.evaluation,
                    ]
                )
        self._jacobian = (key, values.copy(), rows.copy())
        return values, rows

    def spectra(self, model: Any, /) -> dict:
        """Every degree's whole discrete spectrum at a model, kept for the
        next call at the same model; the dictionary is a copy, the spectra
        are not to be changed."""
        mu, rho = self.scales(model)
        key = self._key(mu, rho)
        cached = self._spectra
        if cached is not None and cached[0] == key:
            return dict(cached[1])
        mantle = self.spaces.mantle
        found = dict(
            zip(
                self.degrees,
                self._map(lambda ell: mantle.spectrum(ell, mu, rho)),
            )
        )
        self._spectra = (key, found)
        return dict(found)

    def hessian_rows(self, model: Any, direction: Any, /) -> np.ndarray:
        """The derivative components of ``f''[h, .]`` for every datum, at a
        model and in a direction ``h``, one row each."""
        spectra = self.spectra(model)
        spaces, mantle = self.spaces, self.spaces.mantle
        h_shear, h_density = spaces.split(direction)
        h_mu, h_rho = spaces.nodal(h_shear), spaces.nodal(h_density)
        count = self._count

        def degree(ell: int) -> list:
            spectrum = spectra[ell]
            found = []
            for n in range(count[ell]):
                if (n, ell) not in self._place:
                    continue
                mode = spectrum.mode(n)
                shear, density = mantle.kernels(mode)
                second_shear, second_density = mantle.second(spectrum, n, h_mu, h_rho)
                found.append((mode, shear, density, second_shear, second_density))
            return found

        rows = np.empty((len(self.modes), spaces.model.dim))
        evaluation = spaces.evaluation
        for found in self._map(degree):
            for mode, shear, density, second_shear, second_density in found:
                where = self._place[(mode.n, mode.ell)]
                lam, f = mode.omega2, mode.frequency
                first_h = float(np.sum(shear * h_mu) + np.sum(density * h_rho))
                # f = c sqrt(lam): f'' = f / (2 lam) lam'' - f / (4 lam^2) lam' lam'.
                second = np.concatenate(
                    [
                        second_shear.reshape(-1) @ evaluation,
                        second_density.reshape(-1) @ evaluation,
                    ]
                )
                first = np.concatenate(
                    [shear.reshape(-1) @ evaluation, density.reshape(-1) @ evaluation]
                )
                rows[where] = (f / (2.0 * lam)) * second - (
                    f / (4.0 * lam**2)
                ) * first_h * first
        return rows

    def operator(self) -> Operator:
        """The forward operator, with its derivative and second derivative."""
        model, data = self.spaces.model, self.data_space

        def derivative(point: Any) -> LinearOperator:
            return LinearOperator.from_matrix(
                model, data, self.jacobian(point)[1], form="components"
            )

        def second_derivative(point: Any, direction: Any) -> LinearOperator:
            return LinearOperator.from_matrix(
                model, data, self.hessian_rows(point, direction), form="components"
            )

        def linearize(point: Any) -> Linearization:
            values, rows = self.jacobian(point)
            return Linearization(
                point,
                values,
                LinearOperator.from_matrix(model, data, rows, form="components"),
            )

        return Operator.from_callables(
            model,
            data,
            self.value,
            derivative=derivative,
            second_derivative=second_derivative,
            linearize=linearize,
        )


def reference_frequencies(
    mantle: Mantle, degrees: Sequence[int], top: float, /
) -> list[tuple[int, int, float]]:
    """Every mode of the given degrees whose frequency on the reference lies
    below ``top`` mHz, as ``(n, l, frequency)``."""
    found = []
    for ell in degrees:
        count = 4
        while True:
            modes = mantle.modes(int(ell), count)
            if modes[-1].frequency > top or count >= mantle.nglob:
                break
            count = min(2 * count, mantle.nglob)
        found += [(m.n, m.ell, m.frequency) for m in modes if m.frequency <= top]
    return found


def timed(function, /, *args: Any, repeats: int = 3) -> float:
    """The least wall time of a few calls, in seconds."""
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        function(*args)
        best = min(best, time.perf_counter() - started)
    return best
