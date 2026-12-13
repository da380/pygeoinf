"""The set part's problem: sets in place of the measures.

- **The forward operator** ``G(m) = F(P m) / sigma``: the frequencies of
  the model's projection onto the perturbations that keep the mantle's mass
  and moment of inertia, the projection orthogonal in the constraint
  set's metric, each divided by its datum's error standard deviation, so
  that the noise set is a ball.
- **The noise set**, the ball about the scaled data holding the scaled
  error with the given probability, of radius the root of the chi-squared
  quantile with as many degrees of freedom as data.
- **The constraint set**, the ambient ellipsoid of the prior conditioned on
  the constraint: the smallest ellipsoid about its mean, in the norm that
  weights each field by the inverse of its prior variance, that holds the
  given probability of it. Its density block is a multiple of the space's
  own metric, so the projection, orthogonal in the space's metric, is
  orthogonal in its metric too, and the models ``P m`` of the ellipsoid are
  its models that keep the mass and moment.
- **The properties**, the eight averages of ``P m``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import chi2

from pygeoinf import LinearOperator, Operator
from pygeoinf.geometry.convex import Ball, Ellipsoid
from pygeoinf.traits import Traits

from . import problem as P
from .claim import CertifiedRemainder
from .experiment import Experiment

__all__ = ["SetProblem", "set_problem"]


@dataclass
class SetProblem:
    """What the set part works with.

    Attributes:
        forward: ``G``, on the model space, with its derivatives.
        properties: the eight averages of ``P m``.
        data: the scaled data.
        noise: the noise ball.
        prior: the constraint ellipsoid.
        sigma: each datum's error standard deviation, in mHz.
        projection: ``P`` on the model space's components.
        claim: the certified claim about ``G``.
    """

    forward: Operator
    properties: LinearOperator
    data: np.ndarray
    noise: Ball
    prior: Ellipsoid
    sigma: np.ndarray
    projection: np.ndarray
    claim: CertifiedRemainder


def weighting(experiment: Experiment, /) -> tuple[LinearOperator, LinearOperator]:
    """The operator of the set part's metric, each field weighted by the
    inverse of its prior variance, and its inverse."""
    space = experiment.model_space
    gram = space.gram_matrix()
    metric = P.set_metric(experiment.spaces, experiment.scale)
    traits = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
    forward = LinearOperator.from_matrix(
        space, space, np.linalg.solve(gram, metric), form="components", traits=traits
    )
    inverse = LinearOperator.from_matrix(
        space, space, np.linalg.solve(metric, gram), form="components", traits=traits
    )
    return forward, inverse


def set_problem(experiment: Experiment, /, *, level: float) -> SetProblem:
    """The set part's problem at a probability ``level``."""
    cutting = experiment.cutting
    sigma = experiment.scale.noise_fraction * experiment.reference_frequencies
    data_space = experiment.solver.data_space
    scaling = LinearOperator.from_matrix(
        data_space, data_space, np.diag(1.0 / sigma), form="components"
    )
    forward = scaling @ experiment.forward @ cutting
    conditioned = experiment.prior.push_forward(experiment.conditioning)
    operator, inverse = weighting(experiment)
    prior = conditioned.ambient_ball(level=level, operator=operator, inverse=inverse)
    radius = float(np.sqrt(chi2.ppf(level, df=data_space.dim)))
    noise = Ball(data_space, radius=radius)
    projection = cutting.matrix(form="components")
    claim = CertifiedRemainder(
        experiment.spaces,
        experiment.modes,
        projection,
        sigma,
        data_space,
        within=prior,
    )
    return SetProblem(
        forward=forward,
        properties=experiment.properties @ cutting,
        data=experiment.data / sigma,
        noise=noise,
        prior=prior,
        sigma=sigma,
        projection=projection,
        claim=claim,
    )
