"""Shallow water on the coastal sea, as library objects.

The model is the extension's ``ShallowWater``: discontinuous Galerkin on the
sea's elements, the coasts walls, the depth at rest a shelf along every coast.
Here it becomes what the library works with:

- **the state space**, five copies of a space of the sea (the Sobolev space
  the data's point values need), for the height ``eta``, the transports
  ``qx`` and ``qy`` and the wind stress ``tau_x`` and ``tau_y``, joined as a
  direct sum whose summands are weighted so that the units agree: the height
  by ``g``, the transports by ``1 / H_deep``, the energy of small waves, and
  the wind by ``(T_w / rho)^2 / H_deep``, the transport a wind builds in its
  correlation time ``T_w`` weighed as the transports are;
- **the propagator** over an interval: the height and transports copied into
  the DG space (exactly: the continuous functions are DG functions of the
  same order on the same elements), the DG scheme run with the wind decaying
  through it as ``exp(-t / T_w)``, and the result projected back in ``L^2``;
  the wind at the end is ``a = exp(-duration / T_w)`` times the wind at the
  start. Two propagators one after the other are one over the two
  intervals, but for what the projection drops between them. The nonlinear model's propagator carries its
  derivative, the tangent run, whose adjoint is the run's discrete adjoint;
  the linear option's propagator is that derivative at rest, one sparse
  matrix in the extension;
- **the balance**, the transport in geostrophic balance with a height;
- **the measures**: the law of the initial state, a height with its balanced
  transports and a wind, and the process error, the wind's fresh part over
  an interval, ``sqrt(1 - a^2)`` times a draw of the wind's law.

Every operator is written on the unweighted sum, its adjoint through the
space's Gram product and Riesz map (a load in, a representer out), and
lifted to the weighted one by ``LinearOperator.from_formal_adjoint``: the
library takes the weights into the adjoint.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from pygeoinf.algebra.direct_sum import DirectSum
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import MassWeightedSpace
from pygeoinf.probability.gaussian import GaussianMeasure
from pygeoinf.traits import Traits

from .native import mfemfields as mf
from .space import SeaSpace

__all__ = ["FIELDS", "Physics", "Water"]

# The state's fields, in order.
FIELDS = ("eta", "qx", "qy", "tau_x", "tau_y")
HOUR = 3600.0


@dataclasses.dataclass(frozen=True)
class Physics:
    """The model's constants.

    Attributes:
        gravity: g, m/s^2.
        coriolis: f, per second; zero for a sea without rotation, which has
            no balance.
        friction: r, per second.
        density: rho, kg/m^3.
        deep: the depth at rest where the coast potential is zero, m.
        coast: the depth at rest at the coast, m.
        wind_time: T_w, the wind's correlation time, s.
        cfl: the time step as a fraction of the stability limit of the
            deepest water.
        offset: the quadrature's order beyond 2p.
    """

    gravity: float = 9.81
    coriolis: float = 1.0e-4
    friction: float = 1.0 / (3.0 * 86400.0)
    density: float = 1025.0
    deep: float = 200.0
    coast: float = 25.0
    wind_time: float = 86400.0
    cfl: float = 0.5
    offset: int = 3


class Water:
    """The model on a map, its state space and its operators.

    Args:
        hierarchy: the map's mesh hierarchy, its finest level the model's.
        space: the space each field lives in, on the hierarchy's sea.
        psi: the coast potential's values on the sea's degrees of freedom.
        physics: the constants.
        margin: the height, m, and the speed, m/s, the time step allows
            beyond the depth at rest and rest.
    """

    def __init__(
        self,
        hierarchy: Any,
        space: SeaSpace,
        psi: np.ndarray,
        physics: Physics,
        /,
        *,
        margin: tuple[float, float] = (5.0, 2.0),
    ) -> None:
        self.physics = physics
        self.space = space
        self.native = mf.ShallowWater(
            hierarchy,
            np.ascontiguousarray(psi, dtype=float),
            gravity=physics.gravity,
            coriolis=physics.coriolis,
            friction=physics.friction,
            density=physics.density,
            deep=physics.deep,
            coast=physics.coast,
            wind_time=physics.wind_time,
            offset=physics.offset,
        )
        if self.native.sea_size != space.dim:
            raise ValueError(
                f"The space has {space.dim} degrees of freedom and the model's sea "
                f"{self.native.sea_size}: they must be on one mesh."
            )
        transport = 1.0 / physics.deep
        wind = (physics.wind_time / physics.density) ** 2 / physics.deep
        self.weights = (physics.gravity, transport, transport, wind, wind)
        self.base = DirectSum([space] * len(FIELDS), labels=FIELDS)
        self.state = DirectSum([self._weighted(w) for w in self.weights], labels=FIELDS)
        p = hierarchy.order
        speed = (
            math.sqrt(physics.gravity * (self.native.largest_depth + margin[0]))
            + margin[1]
        )
        limit = (
            physics.cfl * self.native.smallest_length * 1000.0 / ((2 * p + 1) * speed)
        )
        # Whole steps to an hour, so that any whole number of hours is whole
        # steps.
        self.dt = HOUR / math.ceil(HOUR / limit)

    def _weighted(self, weight: float) -> MassWeightedSpace:
        identity = LinearOperator.identity(self.space)
        mass = (weight * identity).with_traits(
            Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
        )
        return MassWeightedSpace(
            self.space, mass, mass_solver=(1.0 / weight) * identity
        )

    # ------------------------------------------------------------------ #
    #                      Vectors and their arrays                       #
    # ------------------------------------------------------------------ #

    def steps(self, duration: float, /) -> int:
        """The time steps in a duration, s, which must be a whole number of them."""
        count = round(duration / self.dt)
        if count < 0 or not math.isclose(count * self.dt, duration, abs_tol=1e-6):
            raise ValueError(
                f"A duration of {duration:g} s is not a whole number of the model's "
                f"{self.dt:g} s steps."
            )
        return count

    def decay(self, duration: float, /) -> float:
        """The wind's decay over a duration: exp(-duration / T_w)."""
        return math.exp(-duration / self.physics.wind_time)

    def arrays(self, x: tuple, /) -> list[np.ndarray]:
        """A state's fields as arrays of the sea's degree-of-freedom values."""
        return [np.ascontiguousarray(self.space.values(c)) for c in x]

    def vector(self, arrays: Any, /) -> tuple:
        """The state with these fields' values."""
        return tuple(self.space.from_values(np.ascontiguousarray(a)) for a in arrays)

    def loads(self, y: tuple, /) -> list[np.ndarray]:
        """A state's fields' loads, the Gram product of each, as arrays."""
        return [np.ascontiguousarray(self.space.native.load(c)) for c in y]

    def from_loads(self, loads: Any, /) -> tuple:
        """The state whose fields are the representers of these loads."""
        return tuple(self.space.from_load(np.ascontiguousarray(b)) for b in loads)

    def dg(self, x: tuple, /) -> tuple[np.ndarray, np.ndarray]:
        """A state's height and transports in the DG space, and its wind."""
        eta, qx, qy, tx, ty = self.arrays(x)
        return self.native.copy_in(eta, qx, qy), np.concatenate([tx, ty])

    def from_dg(self, u: np.ndarray, tau: np.ndarray, /) -> tuple:
        """The state of a DG height and transports, projected, and a wind."""
        n = self.space.dim
        return self.vector([*self.native.project(u), tau[:n], tau[n:]])

    # ------------------------------------------------------------------ #
    #                            Propagators                              #
    # ------------------------------------------------------------------ #

    def _interval(self, duration: float, /) -> tuple[int, float]:
        return self.steps(duration), self.decay(duration)

    def _lift(self, operator: LinearOperator, /) -> LinearOperator:
        return LinearOperator.from_formal_adjoint(self.state, self.state, operator)

    def _derivative(
        self, duration: float, u: np.ndarray, tau: np.ndarray | None, /
    ) -> LinearOperator:
        """The derivative over a duration at the DG state u and wind tau,
        written on the unweighted sum: the tangent run, and the adjoint run;
        given no state (None for both), the linear option's sparse runs,
        which are that derivative at rest."""
        steps, a = self._interval(duration)
        native, n = self.native, self.space.dim
        at_rest = tau is None

        def apply(dx: tuple) -> tuple:
            du, dtau = self.dg(dx)
            if at_rest:
                end = native.linear_run(du, steps, self.dt, dtau)
            else:
                _, end = native.tangent_run(u, du, steps, self.dt, tau, dtau)
            return self.from_dg(end, a * dtau)

        def adjoint(y: tuple) -> tuple:
            eta, qx, qy, tx, ty = self.loads(y)
            ubar = native.project_transpose(eta, qx, qy)
            if at_rest:
                ubar, taubar = native.linear_run_transpose(ubar, steps, self.dt)
            else:
                ubar, taubar = native.adjoint_run(u, ubar, steps, self.dt, tau)
            back = native.copy_in_transpose(ubar)
            taubar = taubar + a * np.concatenate([tx, ty])
            return self.from_loads([*back, taubar[:n], taubar[n:]])

        return LinearOperator.from_callables(
            self.base, self.base, apply, adjoint=adjoint
        )

    def linear_propagator(self, duration: float, /) -> LinearOperator:
        """The linear option over a duration, s: the nonlinear model's
        derivative at rest."""
        return self._lift(self._derivative(duration, None, None))

    def propagator(self, duration: float, /) -> Operator:
        """The nonlinear model over a duration, s, with its derivative."""
        steps, a = self._interval(duration)

        def value(x: tuple) -> tuple:
            u, tau = self.dg(x)
            return self.from_dg(self.native.run(u, steps, self.dt, tau), a * tau)

        def derivative(x: tuple) -> LinearOperator:
            u, tau = self.dg(x)
            return self._lift(self._derivative(duration, u, tau))

        return Operator.from_callables(
            self.state, self.state, value, derivative=derivative
        )

    # ------------------------------------------------------------------ #
    #                             Measures                                #
    # ------------------------------------------------------------------ #

    def balance(self) -> LinearOperator:
        """A height's transports in geostrophic balance, ``(gH/f) k x grad
        eta``, projected: from the space to the sum of two copies of it."""
        pair = DirectSum([self.space, self.space])

        def apply(eta: Any) -> tuple:
            qx, qy = self.native.balance(np.ascontiguousarray(self.space.values(eta)))
            return (self.space.from_values(qx), self.space.from_values(qy))

        def adjoint(q: tuple) -> Any:
            loads = [np.ascontiguousarray(self.space.native.load(c)) for c in q]
            return self.space.from_load(self.native.balance_transpose(*loads))

        return LinearOperator.from_callables(self.space, pair, apply, adjoint=adjoint)

    def initial_measure(
        self, height: GaussianMeasure, wind: GaussianMeasure, /
    ) -> GaussianMeasure:
        """The law of the initial state: a height of the given law with its
        transports in balance, and a wind whose components each have the
        wind's law, independent of the height."""
        source = DirectSum([self.space] * 3)
        balance = self.balance()

        def apply(x: tuple) -> tuple:
            eta, wx, wy = x
            qx, qy = balance(eta)
            copy = self.space.copy
            return (copy(eta), qx, qy, copy(wx), copy(wy))

        def adjoint(y: tuple) -> tuple:
            eta, qx, qy, wx, wy = y
            back = balance.adjoint((qx, qy))
            return (self.space.add(eta, back), wx, wy)

        embed = LinearOperator.from_callables(source, self.base, apply, adjoint=adjoint)
        lifted = LinearOperator.from_formal_adjoint(source, self.state, embed)
        product = GaussianMeasure.from_product([height, wind, wind], domain=source)
        return product.push_forward(lifted)

    def rest_measure(self, wind: GaussianMeasure, /) -> GaussianMeasure:
        """The law of a sea at rest under a wind of the given law: no height,
        no transport, the wind's components each of the wind's law."""
        source = DirectSum([self.space] * 2)

        def apply(x: tuple) -> tuple:
            zero, copy = self.space.zero, self.space.copy
            return (zero(), zero(), zero(), copy(x[0]), copy(x[1]))

        def adjoint(y: tuple) -> tuple:
            return (self.space.copy(y[3]), self.space.copy(y[4]))

        embed = LinearOperator.from_callables(source, self.base, apply, adjoint=adjoint)
        lifted = LinearOperator.from_formal_adjoint(source, self.state, embed)
        product = GaussianMeasure.from_product([wind, wind], domain=source)
        return product.push_forward(lifted)

    def process_error(
        self, wind: GaussianMeasure, duration: float, /
    ) -> GaussianMeasure:
        """The wind's fresh part over an interval: ``sqrt(1 - a^2)`` times a
        draw of the wind's law in each component, nothing in the sea's."""
        fresh = math.sqrt(1.0 - self.decay(duration) ** 2)
        return fresh * self.rest_measure(wind)

    def height(self) -> LinearOperator:
        """The state's height, as a vector of the unweighted space."""
        eta = LinearOperator.from_callables(
            self.base,
            self.space,
            lambda x: self.space.copy(x[0]),
            adjoint=lambda y: (
                self.space.copy(y),
                *(self.space.zero() for _ in range(4)),
            ),
        )
        return LinearOperator.from_formal_adjoint(self.state, self.space, eta)

    # ------------------------------------------------------------------ #
    #                           Localization                              #
    # ------------------------------------------------------------------ #

    def multiplication(self, f: tuple, /) -> LinearOperator:
        """Multiplication by a state, field by field, of the values at the
        space's nodes: the product of two continuous functions read back at
        the nodes. Its adjoint is each field's own, through the field's Gram
        product and Riesz map; the state's weights, one constant a field,
        commute with an operator that keeps every field to itself, so that
        adjoint is also the state's. Taken field by field it reads each
        vector's loads as the vector holds them: a localization applies the
        adjoints of many multiplications to one vector, and its loads are
        computed once."""
        values = self.arrays(f)
        space = self.space

        def apply(x: tuple) -> tuple:
            return tuple(
                space.from_values(np.ascontiguousarray(v * space.values(c)))
                for v, c in zip(values, x)
            )

        def adjoint(y: tuple) -> tuple:
            return tuple(
                space.from_load(np.ascontiguousarray(v * space.native.load(c)))
                for v, c in zip(values, y)
            )

        return LinearOperator.from_callables(
            self.state, self.state, apply, adjoint=adjoint
        )

    def copies(self, covariance: LinearOperator, /) -> LinearOperator:
        """A covariance on the space, copied into every field, ``J C J*`` with
        ``J z = (z, z, z, z, z)``: a correlation for localization that tapers
        the covariances between fields as it does those within one. Built on
        the covariance operator itself, which a Matérn prior applies in one
        pass, where its measure's push-forward would apply its factor and
        then the factor's adjoint."""
        space = self.space

        def apply(z: Any) -> tuple:
            return tuple(space.copy(z) for _ in FIELDS)

        def adjoint(y: tuple) -> Any:
            total = space.copy(y[0])
            for c in y[1:]:
                total = space.add(total, c)
            return total

        copy = LinearOperator.from_callables(space, self.base, apply, adjoint=adjoint)
        lifted = LinearOperator.from_formal_adjoint(space, self.state, copy)
        return (lifted @ covariance @ lifted.adjoint).with_traits(
            Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE
        )
