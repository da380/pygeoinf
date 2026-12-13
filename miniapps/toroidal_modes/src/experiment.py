"""The experiment: the priors, the truth, the data and the properties, shared
by every part.

The truth is the reference perturbed by a draw of the priors, the density's
pushed through the projection that keeps the mantle's mass and moment of
inertia, so that it is a draw of the density prior conditioned on them. The
data are chosen by mode identity: every mode of the observed degrees whose
frequency in the observed record lies below the band's top, the record being
the truth's frequencies plus their errors. The forward operator then
predicts those modes at any model. Each datum's error is Gaussian, its
standard deviation a fixed fraction of the mode's frequency on the
reference.

One generator for the truth and one for the errors, both from the scale's
seed, so that every part sees the same truth and the same data.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np

from pygeoinf import EuclideanSpace, ForwardProblem, GaussianMeasure, LinearOperator
from pygeoinf import Operator

from . import problem as P
from .scale import Scale
from .toroidal import MESH_RULE, Mantle

__all__ = ["Experiment", "setup"]


@dataclass
class Experiment:
    """Everything the parts share.

    Attributes:
        scale: the scale.
        spaces: the spaces and the solver.
        shear_prior: the shear modulus's prior, on a field's space.
        density_prior: the density's prior, on a field's space, before the
            constraint.
        prior: the two, independent, on the model space.
        constraint: the rows of the mass's and the moment's changes, on a
            field's components.
        conditioning: the projection, with respect to the density prior's
            covariance, onto the perturbations that keep them, as an
            operator on the model space; the prior pushed through it is the
            prior conditioned on the constraint.
        cutting: the projection orthogonal in the space's metric, likewise,
            which is orthogonal in the set part's metric too.
        mesh_error: the largest relative difference of the data's
            reference frequencies on the fixed mesh from those on a mesh
            with nearly eight times its elements.
        forward: the forward operator on the model space, unconstrained.
        bayesian_forward: ``forward`` after ``conditioning``.
        solver: the forward operator's evaluator, holding the modes.
        modes: the data's modes, as ``(n, l)``.
        reference_frequencies: the data's modes' frequencies on the
            reference, in mHz.
        error: the data's error measure.
        problem: the Bayesian parts' forward problem, on the unconditioned
            prior: its posterior pushed through ``conditioning`` is the
            conditioned problem's, so every model and law it gives is to be
            read through ``conditioning``.
        truth: the true model, which keeps the mass and moment.
        clean: the truth's frequencies.
        data: the observed frequencies.
        properties: the eight averages, as an operator on the model space.
        bayesian_properties: the eight averages of the projection that
            conditions, ``properties @ conditioning``: what a posterior of
            ``problem`` is to be read through. Its laws of the averages are
            those of the conditioned problem; read through ``properties``
            alone they would keep the prior's spread in the two directions
            the constraint removes.
        property_names: their names.
        true_properties: the truth's.
    """

    scale: Scale
    spaces: P.Spaces
    shear_prior: GaussianMeasure
    density_prior: GaussianMeasure
    prior: GaussianMeasure
    constraint: np.ndarray
    conditioning: LinearOperator
    cutting: LinearOperator
    mesh_error: float
    forward: Operator
    bayesian_forward: Operator
    solver: P.Forward
    modes: tuple[tuple[int, int], ...]
    reference_frequencies: np.ndarray
    error: GaussianMeasure
    problem: ForwardProblem
    truth: Any
    clean: np.ndarray
    data: np.ndarray
    properties: LinearOperator
    bayesian_properties: LinearOperator
    property_names: list[str]
    true_properties: np.ndarray

    @property
    def model_space(self):
        return self.spaces.model

    def draw_size(self) -> float:
        """The mean norm of a few draws of the prior, the size the parts'
        finite-difference steps are measured against."""
        rng = np.random.default_rng([self.scale.seed, 1])
        space = self.model_space
        return float(
            np.mean([space.norm(self.prior.sample(rng=rng)) for _ in range(8)])
        )


def _candidates(mantle: Mantle, degrees, top: float, /) -> list[tuple[int, int, float]]:
    """The modes of the degrees whose reference frequency lies below twice
    the band's top: more than enough to choose the band's from at any
    truth the priors draw."""
    return P.reference_frequencies(mantle, degrees, 2.0 * top)


@functools.lru_cache(maxsize=1)
def _fine_mantle() -> Mantle:
    """The reference on a mesh with nearly eight times the fixed mesh's
    elements, built once."""
    return Mantle(mesh_rule=10 * MESH_RULE)


def _mesh_error(modes, frequencies: np.ndarray, /) -> float:
    """The largest relative difference between the modes' frequencies on
    the reference, on the fixed mesh and on the finer one, one eigen solve
    per degree."""
    fine = _fine_mantle()
    found = dict(zip(modes, frequencies))
    worst = 0.0
    for ell in sorted({ell for _, ell in modes}):
        count = 1 + max(n for n, m in modes if m == ell)
        for mode in fine.modes(ell, count):
            if (mode.n, ell) in found:
                worst = max(
                    worst, abs(mode.frequency - found[(mode.n, ell)]) / mode.frequency
                )
    return worst


def setup(scale: Scale, /, *, quiet: bool = False) -> Experiment:
    """The experiment of a scale."""
    say = (lambda *args: None) if quiet else print
    spaces = P.build_spaces(scale)
    mantle = spaces.mantle
    shear_prior = P.matched_prior(spaces, scale.shear_std, scale)
    density_prior = P.matched_prior(spaces, scale.density_std, scale)
    if scale.jump_fraction is not None:
        shear_prior = P.correlated(
            spaces, shear_prior, scale.jump_fraction * scale.shear_std
        )
        density_prior = P.correlated(
            spaces, density_prior, scale.jump_fraction * scale.density_std
        )
    prior = P.joint_prior(shear_prior, density_prior)
    constraint = P.constraint_rows(spaces)
    covariance = P._component_covariance(density_prior)
    conditioning = P.on_density(
        spaces, P.projection(spaces, constraint, covariance=covariance)
    )
    cutting = P.on_density(spaces, P.projection(spaces, constraint))

    truth_rng = np.random.default_rng([scale.seed, ord("t")])
    truth = conditioning(prior.sample(rng=truth_rng))

    # The modes the record could hold, their errors drawn in a fixed order,
    # and the band's chosen from the observed frequencies.
    candidates = _candidates(mantle, scale.degrees, scale.band)
    every = P.Forward(
        spaces, [(n, ell) for n, ell, _ in candidates], n_jobs=scale.n_jobs
    )
    reference_all = np.array([f for _, _, f in candidates])
    clean_all = every.value(truth)
    error_rng = np.random.default_rng([scale.seed, ord("e")])
    noise_all = (
        scale.noise_fraction
        * reference_all
        * error_rng.standard_normal(len(candidates))
    )
    observed_all = clean_all + noise_all
    chosen = np.flatnonzero(observed_all <= scale.band)
    modes = tuple((candidates[i][0], candidates[i][1]) for i in chosen)
    mesh_error = _mesh_error(modes, reference_all[chosen])
    if mesh_error > 1e-2 * scale.noise_fraction:
        raise ValueError(
            f"The fixed mesh resolves the modes chosen to {mesh_error:.1e} of "
            "their frequencies, which is more than a hundredth of the noise: "
            "ask for fewer degrees or a lower band."
        )
    solver = P.Forward(spaces, modes, n_jobs=scale.n_jobs)
    forward = solver.operator()
    bayesian_forward = forward @ conditioning
    data_space = solver.data_space
    reference = reference_all[chosen]
    error = GaussianMeasure.from_standard_deviations(
        data_space, scale.noise_fraction * reference
    )
    data = observed_all[chosen]
    problem = ForwardProblem(bayesian_forward, error=error)

    rows = P.property_rows(spaces, scale)
    names = P.property_names(scale)
    properties = LinearOperator.from_matrix(
        spaces.model, EuclideanSpace(len(names)), rows, form="components"
    )
    experiment = Experiment(
        scale=scale,
        spaces=spaces,
        shear_prior=shear_prior,
        density_prior=density_prior,
        prior=prior,
        constraint=constraint,
        conditioning=conditioning,
        cutting=cutting,
        mesh_error=mesh_error,
        forward=forward,
        bayesian_forward=bayesian_forward,
        solver=solver,
        modes=modes,
        reference_frequencies=reference,
        error=error,
        problem=problem,
        truth=truth,
        clean=clean_all[chosen],
        data=data,
        properties=properties,
        bayesian_properties=properties @ conditioning,
        property_names=names,
        true_properties=np.asarray(properties(truth)),
    )
    degrees = sorted({ell for _, ell in modes})
    overtones = max(n for n, _ in modes)
    say(
        f"{len(modes)} modes: degrees {degrees[0]}-{degrees[-1]} below "
        f"{scale.band:g} mHz, overtones up to {overtones}; errors "
        f"{scale.noise_fraction:.1%} of each frequency"
    )
    say(
        f"model space: two fields of {spaces.field.dim} components on "
        f"{len(spaces.field.layers)} layers; {mantle.shape[0]} elements, "
        f"{mantle.nglob} nodes"
    )
    chi2 = problem.chi_squared(truth, data)
    say(f"chi-squared of the truth {chi2:.1f} for {len(modes)} data")
    return experiment
