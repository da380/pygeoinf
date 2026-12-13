"""Toroidal modes of a spherically symmetric mantle, by spectral elements.

The scalar ``W(r)`` of a toroidal mode of degree ``l``, on the solid shell
from the core-mantle boundary to the surface, both free of traction. With
``k^2 = l(l + 1)``, the elastic and kinetic energies, each divided by
``k^2``, are

    int [ L (r W' - W)^2 + (k^2 - 2) N W^2 ] dr,     omega^2 int rho r^2 W^2 dr,

the toroidal part of the bilinear form of a loading solver's (its tangential
terms with no radial displacement), with the mass beside it. On
Gauss-Lobatto-Legendre nodes the mass is diagonal, and the eigenproblem
``K w = omega^2 M w`` of each degree is banded and symmetric after scaling
by ``M^-1/2``. Both matrices are sums of positive semidefinite pieces, one
per quadrature node of an element.

The unknowns are relative perturbations of the moduli and the density at
the nodes, each node of an element carrying its own element's value, so
that a node on a layer boundary holds a one-sided value for each side:
``L = L0 (1 + m_mu)``, ``N = N0 (1 + m_mu)`` and ``rho = rho0 (1 + m_rho)``.
``K`` is linear in ``m_mu`` and ``M`` in ``m_rho``. The derivatives of an
eigenvalue are exact for the discrete problem: the first from its
eigenvector, the second by perturbation theory over the degree's whole
discrete spectrum.

NumPy, SciPy and planetmodel only. Quantities are in SI units throughout;
frequencies are returned in mHz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import planetmodel as pm
from planetmodel.materials import is_fluid, kappa_mu_from_moduli
from scipy.linalg import eig_banded, eigh

__all__ = ["Mantle", "Mode", "Spectrum", "MESH_RULE", "NGLL", "to_mhz"]

#: The degree whose element-width rule fixes the mesh, and the nodes per
#: element: every mode to 8 mHz and degree 40 is within 1e-9 of its value on
#: a mesh with nearly eight times its elements.
MESH_RULE = 6
NGLL = 5

#: omega^2 in rad^2/s^2 to the frequency in mHz.
_TO_MHZ = 1e3 / (2.0 * np.pi)


def to_mhz(omega2: np.ndarray | float) -> np.ndarray | float:
    """The frequency in mHz of an eigenvalue ``omega^2`` in rad^2/s^2."""
    return _TO_MHZ * np.sqrt(omega2)


@dataclass(frozen=True)
class Mode:
    """One mode: degree, overtone number, ``omega^2`` and the eigenvector on
    the global nodes, normalized so that ``w^T M w = 1``."""

    ell: int
    n: int
    omega2: float
    vector: np.ndarray

    @property
    def frequency(self) -> float:
        """The frequency in mHz."""
        return float(to_mhz(self.omega2))


@dataclass(frozen=True)
class Spectrum:
    """Every eigenpair of one degree's discrete problem, ascending, the
    vectors ``M``-normalized in the columns."""

    ell: int
    values: np.ndarray
    vectors: np.ndarray

    def mode(self, n: int, /) -> Mode:
        return Mode(self.ell, n, float(self.values[n]), self.vectors[:, n])


class Mantle:
    """The mantle of a radial model on a fixed spectral-element mesh.

    The elements are those of planetmodel's ``RadialMesh`` above the last
    fluid layer, each within one of the model's layers. Nodal arrays have
    shape ``(elements, ngll)``.

    Attributes:
        model: the planetmodel model.
        cmb: the radius of the shell's base, in m.
        radius: the surface radius, in m.
        base: the model's index of the shell's lowest layer.
        layers: each element's layer, counted from the shell's lowest.
        boundaries: the radii of the shell's layer boundaries, base to
            surface, in m.
        r, jac: the nodes' radii and each element's Jacobian.
        w: the reference element's GLL weights.
        rho0, L0, N0: the reference density and moduli at the nodes.
        gmap: each element node's global node.
        nglob: the global nodes.
    """

    def __init__(
        self,
        model=None,
        /,
        *,
        isotropic: bool = True,
        mesh_rule: int = MESH_RULE,
        ngll: int = NGLL,
    ) -> None:
        """
        Args:
            model: a radial planetmodel model; PREM without its ocean if
                omitted.
            isotropic: replace the moduli ``L`` and ``N`` by the Voigt
                average shear modulus of the model's five, as the app's
                reference does; ``False`` keeps the model's own.
            mesh_rule: the degree whose rule sets the elements' widths.
            ngll: nodes per element.
        """
        model = pm.PREM(ocean=False) if model is None else model
        mesh = pm.RadialMesh(model, ngll=ngll, lmax=mesh_rule)
        boundaries = np.asarray(model.skeleton.boundaries, dtype=float)
        fluid = [is_fluid(model.layer(i)) for i in range(len(boundaries) - 1)]
        base = max(i for i, f in enumerate(fluid) if f) + 1
        elements = np.flatnonzero(mesh.layer >= base)
        self.model = model
        self.base = int(base)
        self.cmb = float(boundaries[base])
        self.radius = float(boundaries[-1])
        self.boundaries = boundaries[base:]
        self.layers = mesh.layer[elements] - base
        self.ngll = ngll
        self.r = mesh.r[elements]
        self.jac = mesh.jac[elements]
        self.w = mesh.w.copy()
        self.D = mesh.deriv
        self.rho0 = mesh.nodal(model, "rho")[elements]
        moduli = {name: mesh.nodal(model, name)[elements] for name in "ACFLN"}
        if isotropic:
            _, mu = kappa_mu_from_moduli(*(moduli[name] for name in "ACFLN"))
            self.L0, self.N0 = mu.copy(), mu.copy()
        else:
            self.L0, self.N0 = moduli["L"], moduli["N"]
        self.mesh = mesh
        self.elements = elements
        gmap = mesh.gmap[elements]
        self.gmap = gmap - gmap.min()
        self.nglob = int(self.gmap.max()) + 1
        # The weight of each node in an integral over radius.
        self.weights = self.w[None, :] * self.jac[:, None]
        # r d/dr of the node values within each element.
        self._B = self.r[:, :, None] * self.D[None, :, :] / self.jac[:, None, None]
        self._S = self._B - np.eye(ngll)[None, :, :]

    @property
    def shape(self) -> tuple[int, int]:
        """The nodal shape: (elements, nodes per element)."""
        return self.r.shape

    def nodal(self, field: str, /, *, missing: str | None = None) -> np.ndarray:
        """A field of the model at the nodes, each element its own layer's."""
        options = {} if missing is None else {"missing": missing}
        return self.mesh.nodal(self.model, field, **options)[self.elements]

    # ----------------------------------------------------------------- #
    #                              Matrices                             #
    # ----------------------------------------------------------------- #

    def _check(self, scale: np.ndarray, name: str) -> np.ndarray:
        scale = np.broadcast_to(np.asarray(scale, dtype=float), self.shape)
        if not np.all(np.isfinite(scale)):
            raise ValueError(f"The {name} is not finite at every node.")
        if not np.all(scale > 0.0):
            raise ValueError(f"The {name} is not positive at every node.")
        return scale

    def stiffness_band(
        self, ell: int, mu_scale: np.ndarray | float = 1.0
    ) -> np.ndarray:
        """``K`` of degree ``l`` in upper band storage, the moduli multiplied
        by ``mu_scale`` at the nodes."""
        k2 = ell * (ell + 1.0)
        scale = self._check(mu_scale, "shear modulus")
        n = self.ngll
        L, N = self.L0 * scale * self.weights, self.N0 * scale * self.weights
        local = np.einsum("eqi,eq,eqj->eij", self._S, L, self._S)
        local[:, np.arange(n), np.arange(n)] += (k2 - 2.0) * N
        kd = n - 1
        band = np.zeros((kd + 1, self.nglob))
        gi, gj = self.gmap[:, :, None], self.gmap[:, None, :]
        upper = np.broadcast_to(gi <= gj, local.shape)
        rows = np.broadcast_to(kd + gi - gj, local.shape)[upper]
        cols = np.broadcast_to(gj, local.shape)[upper]
        np.add.at(band, (rows, cols), local[upper])
        return band

    def mass(self, rho_scale: np.ndarray | float = 1.0) -> np.ndarray:
        """The diagonal of ``M``, the density multiplied by ``rho_scale``."""
        scale = self._check(rho_scale, "density")
        out = np.zeros(self.nglob)
        np.add.at(out, self.gmap, self.rho0 * scale * self.r**2 * self.weights)
        return out

    def _scaled_band(
        self, ell: int, mu_scale, rho_scale
    ) -> tuple[np.ndarray, np.ndarray]:
        band = self.stiffness_band(ell, mu_scale)
        s = 1.0 / np.sqrt(self.mass(rho_scale))
        kd = band.shape[0] - 1
        for row in range(kd + 1):
            u = kd - row
            js = np.arange(u, self.nglob)
            band[row, u:] *= s[js] * s[js - u]
        return band, s

    # ----------------------------------------------------------------- #
    #                              Spectra                              #
    # ----------------------------------------------------------------- #

    def modes(
        self,
        ell: int,
        count: int,
        mu_scale: np.ndarray | float = 1.0,
        rho_scale: np.ndarray | float = 1.0,
    ) -> list[Mode]:
        """The lowest ``count`` modes of degree ``l``, overtones 0 to
        ``count - 1``, from the banded problem.

        Raises:
            ValueError: if a scale is not positive at every node, or an
                eigenvalue is not finite and positive.
        """
        band, s = self._scaled_band(ell, mu_scale, rho_scale)
        _, vectors = eig_banded(
            band, lower=False, select="i", select_range=(0, count - 1)
        )
        vectors = s[:, None] * vectors
        values = self._rayleigh(ell, vectors, mu_scale, rho_scale)
        return [Mode(ell, n, float(values[n]), vectors[:, n]) for n in range(count)]

    def _rayleigh(
        self,
        ell: int,
        vectors: np.ndarray,
        mu_scale: np.ndarray | float,
        rho_scale: np.ndarray | float,
    ) -> np.ndarray:
        """Each column's Rayleigh quotient ``w K w / w M w``, from the
        energies' sums of positive terms node by node: accurate to the
        rounding of the vector, where an eigenvalue from the eigensolver
        carries that of the largest eigenvalue too.

        Raises:
            ValueError: if a quotient is not finite and positive.
        """
        k2 = ell * (ell + 1.0)
        mu = np.broadcast_to(np.asarray(mu_scale, dtype=float), self.shape)
        rho = np.broadcast_to(np.asarray(rho_scale, dtype=float), self.shape)
        local = vectors[self.gmap]
        strain = np.einsum("eij,ejc->eic", self._S, local)
        weight = (mu * self.weights)[:, :, None]
        stiffness = np.sum(
            weight
            * (
                self.L0[:, :, None] * strain**2
                + (k2 - 2.0) * self.N0[:, :, None] * local**2
            ),
            axis=(0, 1),
        )
        mass = np.sum(
            (rho * self.rho0 * self.r**2 * self.weights)[:, :, None] * local**2,
            axis=(0, 1),
        )
        values = stiffness / mass
        if not np.all(np.isfinite(values) & (values > 0.0)):
            raise ValueError(
                "An eigenvalue of the discrete problem is not finite and positive."
            )
        return values

    def spectrum(
        self,
        ell: int,
        mu_scale: np.ndarray | float = 1.0,
        rho_scale: np.ndarray | float = 1.0,
    ) -> Spectrum:
        """Every eigenpair of degree ``l``, from a dense decomposition, the
        eigenvalues as their vectors' Rayleigh quotients.

        Raises:
            ValueError: as :meth:`modes`.
        """
        band, s = self._scaled_band(ell, mu_scale, rho_scale)
        kd = band.shape[0] - 1
        dense = np.zeros((self.nglob, self.nglob))
        for row in range(kd + 1):
            u = kd - row
            index = np.arange(u, self.nglob)
            dense[index - u, index] = band[row, u:]
            dense[index, index - u] = band[row, u:]
        _, vectors = eigh(dense)
        vectors = s[:, None] * vectors
        return Spectrum(ell, self._rayleigh(ell, vectors, mu_scale, rho_scale), vectors)

    # ----------------------------------------------------------------- #
    #                              Kernels                              #
    # ----------------------------------------------------------------- #

    def _strain(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``r W' - W`` and ``W`` at each element's nodes."""
        local = vector[self.gmap]
        return np.einsum("eij,ej->ei", self._S, local), local

    def cross_kernels(
        self, ell: int, omega2: float, first: np.ndarray, second: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        """The nodal pieces of ``u^T (K_h - omega2 M_h) v``: the coefficients
        of ``h_mu`` and of ``h_rho`` at each node, for global vectors ``u``
        and ``v``."""
        k2 = ell * (ell + 1.0)
        su, wu = self._strain(first)
        sv, wv = self._strain(second)
        shear = self.weights * (self.L0 * su * sv + (k2 - 2.0) * self.N0 * wu * wv)
        density = -omega2 * self.weights * self.rho0 * self.r**2 * wu * wv
        return shear, density

    def kernels(self, mode: Mode, /) -> tuple[np.ndarray, np.ndarray]:
        """``d omega^2 / d m_mu`` and ``d omega^2 / d m_rho`` at each node."""
        return self.cross_kernels(mode.ell, mode.omega2, mode.vector, mode.vector)

    def mass_kernel(self, mode: Mode, /) -> np.ndarray:
        """``w^T M_h w`` per unit ``h_rho`` at each node."""
        _, local = self._strain(mode.vector)
        return self.weights * self.rho0 * self.r**2 * local**2

    def second(
        self,
        spectrum: Spectrum,
        n: int,
        h_mu: np.ndarray,
        h_rho: np.ndarray,
        /,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The second derivative of ``omega^2`` of mode ``n`` in a direction
        ``h`` and then any other: the coefficients of ``g_mu`` and ``g_rho``
        at each node in ``omega^2''[h, g]``.

        With ``A_h = K_h - omega^2 M_h`` and ``M``-normalized vectors,

            omega^2''[h, g] = 2 sum_(j != n) (w_j A_h w_n)(w_j A_g w_n)
                                             / (omega_n^2 - omega_j^2)
                              - omega^2'[h] (w_n M_g w_n)
                              - omega^2'[g] (w_n M_h w_n).
        """
        mode = spectrum.mode(n)
        lam, ell = mode.omega2, spectrum.ell
        shear, density = self.kernels(mode)
        first_h = float(np.sum(shear * h_mu) + np.sum(density * h_rho))
        mass_n = self.mass_kernel(mode)
        mass_h = float(np.sum(mass_n * h_rho))
        # sum_(j != n) 2 w_j (w_j A_h w_n) / (lam - lam_j), as one vector.
        load = self._load(ell, lam, mode.vector, h_mu, h_rho)
        gaps = lam - spectrum.values
        gaps[n] = np.inf
        v = spectrum.vectors @ (2.0 * (spectrum.vectors.T @ load) / gaps)
        cross_shear, cross_density = self.cross_kernels(ell, lam, v, mode.vector)
        return (
            cross_shear - mass_h * shear,
            cross_density - first_h * mass_n - mass_h * density,
        )

    def _load(
        self,
        ell: int,
        omega2: float,
        vector: np.ndarray,
        h_mu: np.ndarray,
        h_rho: np.ndarray,
    ) -> np.ndarray:
        """``(K_h - omega2 M_h) w`` as a vector of the global nodes."""
        k2 = ell * (ell + 1.0)
        strain, local = self._strain(vector)
        Lh = self.L0 * h_mu * self.weights
        Nh = self.N0 * h_mu * self.weights
        # u^T K_h w = sum over nodes of Lh (S u)(S w) + (k2 - 2) Nh u w.
        element = np.einsum("eqi,eq->ei", self._S, Lh * strain)
        element += (k2 - 2.0) * Nh * local
        element -= omega2 * self.rho0 * h_rho * self.r**2 * self.weights * local
        out = np.zeros(self.nglob)
        np.add.at(out, self.gmap, element)
        return out
