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
* a quadratic scalar problem, one datum ``d == m^2 + a + eta``, with the
  offset ``a`` set where the two modes of example 37's problem merge into
  one. The posterior is unimodal but flat-topped, plainly not Gaussian, and
  is the one example 50 fits on a circle. Its answer is known by quadrature,
  and pCN is run beside it.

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
# Example 37's problem is m with a standard normal prior and one datum 1.0 of
# m^2, with an error of 0.3. The sign of m is invisible to the data, and its
# posterior has a mode at each of m == +-1, with a barrier between them. Here
# the datum reads m^2 + a. Its misfit is that of a datum d - a of m^2, and
# -log p(m) has curvature 1 - 2 (d - a) / sigma^2 at m == 0. The offset
# a == d - sigma^2 / 2 makes that zero: the two modes merge into one, with a
# flat top. That is example 50's posterior, there of the average s in units
# of its prior standard deviation, here of m.

X = EuclideanSpace(1)
D = EuclideanSpace(1)
scalar_noise = 0.3
scalar_data = np.array([1.0])
offset = scalar_data[0] - 0.5 * scalar_noise**2


def value(m: np.ndarray) -> np.ndarray:
    """The prediction, ``m^2 + a``."""
    return m**2 + offset


def derivative(m: np.ndarray) -> LinearOperator:
    """Its derivative, ``2 m``."""
    return LinearOperator.from_matrix(X, D, np.array([[2.0 * m[0]]]), form="components")


scalar_prior = GaussianMeasure.from_standard_deviation(X, 1.0)
scalar_problem = ForwardProblem(
    Operator.from_callables(X, D, value, derivative=derivative),
    error=GaussianMeasure.from_standard_deviation(D, scalar_noise),
)

# The posterior and its evidence by quadrature.
potential = scalar_problem.potential(scalar_data)
line = np.linspace(-2.5, 2.5, 5001)
spacing = line[1] - line[0]
weight = np.exp(-np.array([potential(np.array([m])) for m in line]))
weight *= np.exp(-0.5 * line**2) / np.sqrt(2.0 * np.pi)
scalar_evidence = weight.sum() * spacing
density = weight / scalar_evidence


def moments(m: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """The standard deviation and excess kurtosis of m, symmetric about 0."""
    weights = (
        np.full(m.size, 1.0 / m.size) if weights is None else weights / weights.sum()
    )
    second = weights @ m**2
    return float(np.sqrt(second)), float((weights @ m**4) / second**2 - 3.0)


exact_sd, exact_kurtosis = moments(line, density)
print("The quadratic scalar problem, where the two modes merge")
print(
    f"  exact: sd(m) = {exact_sd:.3f}, excess kurtosis {exact_kurtosis:.2f} "
    f"(a Gaussian's is 0), -log Z = {-np.log(scalar_evidence):.3f}"
)

# Example 50's family: a stage with a linear response, which narrows m, then
# two with tanh, which reshape it. On a space of one dimension the coupling
# is a number. Each stage's sharpness, a parameter, divides the slope its
# contraction allows between reading the model on a fine scale and moving it
# far, so the stages can make features narrower than the prior's.
#
# The fit averages over 512 draws. With nine parameters, a fit to a sample
# of a hundred or so draws tunes itself to that sample: its F on the sample
# falls below -log Z, and on fresh draws the gap is several hundredths of a
# nat or more, depending on the sample. On 512 it is under a hundredth
# whatever the sample.
scalar_transport = TransportMap(
    stages=[
        Displacement(coupling=DenseCoupling(), response=LinearResponse()),
        Displacement(coupling=DenseCoupling()),
        Displacement(coupling=DenseCoupling()),
    ],
    contraction=0.8,
)
scalar_fit = SampleAverage(draws=512, optimizer=LBFGS(max_iterations=150), rng=rng)
started = time.perf_counter()
scalar_q = VariationalApproximation(
    scalar_problem, scalar_prior, transport=scalar_transport, fit=scalar_fit
)(scalar_data)
elapsed = time.perf_counter() - started
fresh, _ = scalar_q.estimate_free_energy(draws=2000, rng=rng)
q_draws = np.array([scalar_q.sample(rng=rng)[0] for _ in range(4000)])
q_sd, q_kurtosis = moments(q_draws)
print(
    f"  variational, fitted in {elapsed:.0f} s: sd(m) = {q_sd:.3f}, "
    f"excess kurtosis {q_kurtosis:.2f}"
)
print(
    f"  F on fresh draws {fresh.value:.3f} +- {fresh.standard_error:.3f}; "
    f"F + log Z = {fresh.value + np.log(scalar_evidence):.3f}, "
    "the divergence of q from the posterior"
)

# pCN, four chains, as in example 37. The prior covers this posterior well,
# so the step is fixed: adapted to the usual quarter's acceptance, it would
# grow until each proposal is a fresh prior draw.
record = LinearOperator.from_matrix(X, EuclideanSpace(1), np.eye(1), form="components")
started = time.perf_counter()
chains = MonteCarloEstimator(
    scalar_problem,
    scalar_prior,
    sampler=Chains(
        PCN(step=1.0, acceptance=None), steps=1000, burn_in=300, chains=4, rng=rng
    ),
    record=record,
    record_names=["m"],
)(scalar_data, start=scalar_prior)
elapsed = time.perf_counter() - started
pcn_draws = chains.scalars()[1].ravel()
pcn_sd, pcn_kurtosis = moments(pcn_draws)
print(
    f"  pCN, 4 chains of 1000 steps in {elapsed:.0f} s: sd(m) = {pcn_sd:.3f}, "
    f"excess kurtosis {pcn_kurtosis:.2f}"
)
print()
print("q is the posterior to within its free energy's error: F on fresh draws")
print("  is -log Z to a few thousandths of a nat. It has the posterior's width")
print("  and its flat top, which no Gaussian has: the linear stage narrows the")
print("  prior, and the tanh stages flatten it. The chains of pCN agree. Example")
print("  50 fits the same posterior, of an average of a field on a circle, with")
print("  the same family, on every grid.")

figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
axis.plot(line, density, color="black", label="exact posterior")
axis.plot(
    line,
    np.exp(-0.5 * (line / exact_sd) ** 2) / (np.sqrt(2.0 * np.pi) * exact_sd),
    color="0.5",
    linestyle="--",
    label="a Gaussian of its variance",
)
bins = np.linspace(-1.5, 1.5, 41)
axis.hist(
    q_draws, bins=bins, density=True, alpha=0.5, color="C0", label="variational q"
)
axis.hist(pcn_draws, bins=bins, density=True, alpha=0.4, color="C1", label="pCN")
axis.set_xlim(-1.5, 1.5)
axis.set_xlabel("m")
axis.set_title("one datum of m^2 + a: the posterior's flat top")
axis.legend(fontsize=8)

print()
print("two figures drawn")

plotting.show()
