"""
49. Variational inference: a transport of the prior, fitted.

A sampler draws from the posterior by running a chain long enough. Variational
inference instead chooses, from a family of measures it can draw from exactly,
the one closest to the posterior, and draws from that. Here the family is the
prior pushed through a map, ``q == T # mu_0``, with ``T`` a composition of
stages

    T_l(u) == u + K J* a sigma(c (W J u + J b)),

each of which moves the model within the prior's Cameron-Martin space: ``K``
is the prior's covariance, ``J`` reads a field as a member of ``L2``, ``W`` is
a coupling of norm at most one, ``sigma`` a pointwise response, ``b`` a field.
The scales ``a`` and ``c`` make every stage a contraction of the identity, so
it is invertible and its Jacobian has a Fredholm determinant, for every
parameter. The fit minimizes the free energy

    F == E_q[Phi] + KL(q || mu_0) == KL(q || mu) - log Z

over a fixed sample of prior draws, with ``Phi`` the data's potential and
``Z`` the evidence. ``F`` is never below ``-log Z``, and the gap is how far
``q`` is from the posterior. Every derivative is assembled from those of the
library's operators; nothing is differentiated automatically.

Two problems whose answers are known:

* a linear one on a circle, averages of a field over arcs with Gaussian
  errors. With a linear response each stage is affine, so ``q`` is Gaussian
  and can be compared with the exact posterior, divergence and all;
* the quadratic scalar problem of example 37, one datum ``d == m^2 + eta``,
  whose posterior has two modes. Its answer is known by quadrature, and pCN
  is run beside it.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import (
    PCN,
    Chains,
    EuclideanSpace,
    ForwardProblem,
    GaussianMeasure,
    LinearForwardProblem,
    LinearGaussianInversion,
    LinearOperator,
    MonteCarloEstimator,
    Operator,
    VariationalApproximation,
    plotting,
)
from pygeoinf.numerics.optimization import LBFGS
from pygeoinf.symmetric_space import circle
from pygeoinf.variational import (
    DenseCoupling,
    Displacement,
    LinearResponse,
    ProjectedDeterminant,
    SampleAverage,
    SandwichCoupling,
    TransportMap,
)

rng = np.random.default_rng(49)

# ------------------------------------------------------------------ #
# 1. A linear problem on a circle                                    #
# ------------------------------------------------------------------ #
#
# A field on a circle, its average over five arcs measured with errors of
# 0.2. The prior is smooth, a Sobolev measure of order three, so most of its
# variance lies in a few long wavelengths.

space = circle.Sobolev(32, 1.0, 0.3)
prior = space.sobolev_measure(3.0, 0.5)
starts = np.array([0.3, 1.4, 2.2, 3.9, 4.6])
arcs = [(np.array([s]), np.array([s + 0.6])) for s in starts]
averages = space.path_average_operator(arcs, dense=True)
data_space = averages.codomain
noise = 0.2
problem = LinearForwardProblem(
    averages, error=GaussianMeasure.from_standard_deviation(data_space, noise)
)
truth = prior.sample(rng=rng)
data = averages(truth) + noise * rng.standard_normal(data_space.dim)

# The exact posterior, and the evidence in the convention of the free energy:
# Z == E_prior[exp(-Phi)], with Phi the misfit without its normalizing
# constant, which differs from the density of the data by that constant.
exact_inversion = LinearGaussianInversion(problem, prior)
exact = exact_inversion(data)
log_evidence = exact_inversion.log_evidence(data).value + 0.5 * data_space.dim * (
    np.log(2.0 * np.pi * noise**2)
)
print("A linear problem on a circle")
print(f"  KL(prior || posterior) = {prior.kl_divergence(exact):.2f}")
print(f"  -log Z = {-log_evidence:.3f}")

# The family: three stages, each a sandwich coupling M_alpha f(-Delta) M_beta,
# a heat-kernel filter read and applied with smooth weights in (0, 1), so that
# it can act more in one place than another, as the posterior does near the
# arcs. The response is linear, so every member is affine.
#
# The free energy is averaged over 24 prior draws, fixed for the whole fit.
# Each stage's log-determinant is taken exactly on the leading directions of
# the prior in L2, as many as keep the error below a thousandth of a nat
# (ProjectedDeterminant, the default).
transport = TransportMap(
    stages=[
        Displacement(coupling=SandwichCoupling(), response=LinearResponse())
        for _ in range(3)
    ],
    contraction=0.8,
)
fit = SampleAverage(draws=24, optimizer=LBFGS(max_iterations=150), rng=rng)
estimator = VariationalApproximation(problem, prior, transport=transport, fit=fit)
started = time.perf_counter()
approximation = estimator(data)
elapsed = time.perf_counter() - started
rank = ProjectedDeterminant().rank(approximation.family)
print(
    f"  fitted in {elapsed:.0f} s, {approximation.fit.iterations} iterations; "
    f"determinants on {rank} of {space.dim} directions"
)

# q is the prior pushed through an affine map: its mean is T(0), here the
# prior's mean, and its covariance is congruent to the prior's through the
# map's derivative. So it is a Gaussian, and its divergence from the
# posterior can be computed exactly.
member = approximation.transport.at(space.zero())
q = prior.affine_map(member.derivative, translation=member.value)
divergence = q.kl_divergence(exact)
fresh, _ = approximation.estimate_free_energy(draws=256, rng=rng)
print(f"  KL(q || posterior) = {divergence:.2f}, exactly")
print(
    f"  F on the fitting draws {approximation.free_energy.value:.3f}, "
    f"on 256 fresh ones {fresh.value:.3f} +- {fresh.standard_error:.3f}"
)
print(
    f"  F + log Z = {fresh.value + log_evidence:.2f}, the same divergence "
    "estimated from the draws"
)
print()
print("The fitting draws flatter the fit: on its own sample F is below what")
print("  fresh draws give, because the parameters have adapted to the sample.")
print("  The fresh estimate is the honest one, and with log Z known it")
print("  recovers the exact divergence within its error.")
print()

# Pointwise means and standard deviations, from the Gaussians read at the grid
# points: on a circle a field is its own grid values.
grid = space.grid_axes[0]
on_grid = space.point_evaluation_operator(grid)


def pointwise(measure: GaussianMeasure) -> tuple[np.ndarray, np.ndarray]:
    """The mean and standard deviation at each grid point."""
    values = measure.affine_map(on_grid).as_multivariate_normal()
    return values.mean, np.sqrt(np.diag(values.cov))


exact_mean, exact_std = pointwise(exact)
q_mean, q_std = pointwise(q)
error = np.linalg.norm(q_mean - exact_mean) / np.linalg.norm(exact_mean)
ratio = q_std / exact_std
print(
    f"  the mean is within {100 * error:.0f} % of the exact one; the standard "
    f"deviation is {ratio.min():.2f} to {ratio.max():.2f} times the exact one"
)
print()

figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axis = axes[0]
for mean, std, label, color in (
    (exact_mean, exact_std, "exact posterior", "black"),
    (q_mean, q_std, "variational q", "C0"),
):
    axis.plot(grid, mean, color=color, label=label)
    axis.fill_between(grid, mean - 2 * std, mean + 2 * std, color=color, alpha=0.15)
axis.plot(grid, truth, color="C3", linewidth=1, linestyle="--", label="the truth")
for start, value in zip(starts, data):
    axis.plot([start, start + 0.6], [value, value], color="C2", linewidth=3)
axis.set_xlabel("angle")
axis.set_title("means and two standard deviations; data as green arcs")
axis.legend(fontsize=8)
axis = axes[1]
axis.plot(grid, exact_std, color="black", label="exact posterior")
axis.plot(grid, q_std, color="C0", label="variational q")
axis.plot(grid, pointwise(prior)[1], color="0.6", label="prior")
for start in starts:
    axis.axvspan(start, start + 0.6, color="C2", alpha=0.15)
axis.set_xlabel("angle")
axis.set_title("pointwise standard deviation")
axis.legend(fontsize=8)

# ------------------------------------------------------------------ #
# 2. The quadratic scalar problem                                    #
# ------------------------------------------------------------------ #
#
# Example 37's problem: m with a standard normal prior, one datum 1.0 of m^2
# with an error of 0.3. The sign of m is invisible to the data, so the
# posterior has a mode at each of m == +-1, with a barrier between them.

X = EuclideanSpace(1)
D = EuclideanSpace(1)


def value(m: np.ndarray) -> np.ndarray:
    """The prediction, ``m^2``."""
    return m**2


def derivative(m: np.ndarray) -> LinearOperator:
    """Its derivative, ``2 m``."""
    return LinearOperator.from_matrix(X, D, np.array([[2.0 * m[0]]]), form="components")


scalar_prior = GaussianMeasure.from_standard_deviation(X, 1.0)
scalar_problem = ForwardProblem(
    Operator.from_callables(X, D, value, derivative=derivative),
    error=GaussianMeasure.from_standard_deviation(D, 0.3),
)
scalar_data = np.array([1.0])

# The posterior and its evidence by quadrature.
potential = scalar_problem.potential(scalar_data)
line = np.linspace(-2.5, 2.5, 5001)
spacing = line[1] - line[0]
weight = np.exp(-np.array([potential(np.array([m])) for m in line]))
weight *= np.exp(-0.5 * line**2) / np.sqrt(2.0 * np.pi)
scalar_evidence = weight.sum() * spacing
density = weight / scalar_evidence
second_moment = float((line**2 * density).sum() * spacing)
print("The quadratic scalar problem")
print(
    f"  exact: E[m^2] = {second_moment:.3f}, P(m > 0) = 0.5, "
    f"-log Z = {-np.log(scalar_evidence):.3f}"
)

# Four stages with a tanh response; on a space of one dimension the coupling
# is a number. Each stage's sharpness, a parameter, divides the slope its
# contraction allows between reading the model on a fine scale and moving it
# far, so the stages can make features narrower than the prior's.
scalar_transport = TransportMap(
    stages=[Displacement(coupling=DenseCoupling()) for _ in range(4)],
    contraction=0.8,
)
scalar_fit = SampleAverage(draws=64, optimizer=LBFGS(max_iterations=500), rng=rng)
started = time.perf_counter()
scalar_q = VariationalApproximation(
    scalar_problem, scalar_prior, transport=scalar_transport, fit=scalar_fit
)(scalar_data)
elapsed = time.perf_counter() - started
fresh, _ = scalar_q.estimate_free_energy(draws=2000, rng=rng)
q_draws = np.array([scalar_q.sample(rng=rng)[0] for _ in range(4000)])
print(
    f"  variational, fitted in {elapsed:.0f} s: E[m^2] = {np.mean(q_draws**2):.3f}, "
    f"P(m > 0) = {np.mean(q_draws > 0):.2f}"
)
print(
    f"  F on fresh draws {fresh.value:.3f} +- {fresh.standard_error:.3f}, "
    f"against -log Z = {-np.log(scalar_evidence):.3f} and "
    f"-log Z + log 2 = {np.log(2.0) - np.log(scalar_evidence):.3f}"
)

# pCN, four chains, as in example 37.
record = LinearOperator.from_matrix(X, EuclideanSpace(1), np.eye(1), form="components")
started = time.perf_counter()
chains = MonteCarloEstimator(
    scalar_problem,
    scalar_prior,
    sampler=Chains(PCN(step=0.1), steps=1000, burn_in=300, chains=4, rng=rng),
    record=record,
    record_names=["m"],
)(scalar_data, start=scalar_prior)
elapsed = time.perf_counter() - started
pcn_draws = chains.scalars()[1].ravel()
print(
    f"  pCN, 4 chains of 1000 steps in {elapsed:.0f} s: "
    f"E[m^2] = {np.mean(pcn_draws**2):.3f}, P(m > 0) = {np.mean(pcn_draws > 0):.2f}"
)
print()
print("The variational q holds one mode. That is what the free energy asks for:")
print("  it is KL(q || posterior), the average over q of log(q / posterior), so")
print("  mass that q puts where the posterior has little is costly, while mass")
print("  of the posterior that q leaves out costs at most its share. A q over")
print("  the barrier between the modes pays for it; a q on one mode pays log 2")
print("  for the other, and F is a little above -log Z + log 2. Within its mode")
print("  q is narrower than the posterior, as such fits tend to be, so E[m^2],")
print("  which does not see the sign, comes out low. The chains of pCN cross")
print("  the barrier and find both modes. A question about the sign needs a")
print("  sampler, or a mixture of such maps; q is exact to draw from and")
print("  carries the posterior's density, so a sampler can start from it.")

# Each histogram is a density of its own draws, so q, all its mass in one
# mode, stands about twice as tall there as the posterior.
figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
axis.plot(line, density, color="black", label="exact posterior")
bins = np.linspace(-2.0, 2.0, 61)
axis.hist(q_draws, bins=bins, density=True, alpha=0.5, color="C0", label="variational q")
axis.hist(pcn_draws, bins=bins, density=True, alpha=0.4, color="C1", label="pCN")
axis.set_xlabel("m")
axis.set_title("one datum of m^2: the posterior's two modes and q's one")
axis.legend(fontsize=8)

print()
print("two figures drawn")

plotting.show()
