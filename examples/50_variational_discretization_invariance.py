"""
50. Variational inference: the same fit on every grid.

A field on a circle can be held on a grid of 32 points or of 2048, and its
posterior is the same measure either way. Example 38 showed that the
library's samplers behave the same at every resolution. This example shows
the same for variational inference: a family of maps whose parameters mean
the same on every grid, a free energy whose value does not depend on the
grid, and a map fitted on a coarse grid that serves unchanged on a fine
one.

The problem is example 37's, one datum of a square, ``d == s^2 + eta``, now
with ``s`` a smooth average of a field on a circle, and with the datum
lowered to the value at which the posterior's two modes merge into one.
The posterior of ``s`` is then unimodal but flat-topped, plainly not
Gaussian, and it is known by quadrature on any grid. Every other direction
of the field keeps its prior law given ``s``.

The family is described, not built: ``MeasureFamily(Functionals(average),
contrast=3.0)`` is the set of measures whose density against the prior is a
function of the average alone, with dips of up to three nats in it. What
makes the fit the same on every grid:

* the family's support is the average, a function that is the same on
  every grid. Its stages read the field through that one number, apply
  their response to it, and move the field along the covariance's image of
  the average's representer, so each stage has three parameters on every
  grid;
* each stage's log-determinant is exact, and of size one, because a stage
  of rank one changes volume in one direction only;
* the free energy is averaged over a fixed sample of prior draws. A free
  parameter for every grid point would let the fit absorb the sample's own
  noise, more of it the finer the grid; none of the parameters here are of
  that kind.

Needs matplotlib.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import (
    EuclideanSpace,
    ForwardProblem,
    GaussianMeasure,
    LinearOperator,
    Operator,
    VariationalApproximation,
    plotting,
)
from pygeoinf.numerics.optimization import LBFGS
from pygeoinf.sampling.target import Target
from pygeoinf.symmetric_space import circle
from pygeoinf.variational import (
    FreeEnergy,
    Functionals,
    MeasureFamily,
    SampleAverage,
)

rng = np.random.default_rng(50)

# ------------------------------------------------------------------ #
# The problem, at any resolution                                     #
# ------------------------------------------------------------------ #
#
# The prior is a Sobolev Gaussian, the same measure on every grid up to the
# modes the grid resolves. The datum reads s == int w u, the field averaged
# with a smooth window w of unit mass about the angle 1. The window is a
# function, so s is bounded on L2 and has the same meaning on every grid.

CENTER, WIDTH = 1.0, 0.4


def build(points: int) -> tuple:
    """The model space, the prior and the average s on a grid of *points*."""
    space = circle.Sobolev(points, 1.0, 0.3)
    prior = space.sobolev_measure(3.0, 0.5)
    lebesgue = circle.Lebesgue(points)
    grid = lebesgue.grid_axes[0]
    window = np.exp((np.cos(grid - CENTER) - 1.0) / WIDTH**2)
    window /= lebesgue.inner_product(window, np.ones_like(window))
    scalar = EuclideanSpace(1)
    # The average is an L2 pairing; from_formal_adjoint carries it, with its
    # adjoint, to the Sobolev space the problem is posed in.
    on_lebesgue = LinearOperator.from_callables(
        lebesgue,
        scalar,
        lambda v: np.array([lebesgue.inner_product(window, v)]),
        adjoint=lambda y: y[0] * window,
    )
    average = LinearOperator.from_formal_adjoint(space, scalar, on_lebesgue)
    return space, prior, average


def variance_of_average(prior: GaussianMeasure, average: LinearOperator) -> float:
    """The prior variance of s."""
    representer = average.adjoint(np.ones(1))
    return float(prior.domain.inner_product(representer, prior.covariance(representer)))


# The noise and the datum are set from the variance of s, which converges as
# the grid is refined; read it on a fine grid once. The datum is the one at
# which the two modes of example 37 merge: there -log p(s) has zero curvature
# at s == 0, and the posterior's top is flat.
variance = variance_of_average(*build(4096)[1:])
sigma = 0.3 * variance
datum = np.array([sigma**2 / (2.0 * variance)])


def problem_for(space, average: LinearOperator) -> ForwardProblem:
    """The datum s^2 with its error, on one grid."""
    scalar = average.codomain

    def value(m):
        return average(m) ** 2

    def derivative(m):
        slope = np.array([[2.0 * average(m)[0]]])
        return LinearOperator.from_matrix(scalar, scalar, slope, form="components") @ average

    forward = Operator.from_callables(space, scalar, value, derivative=derivative)
    error = GaussianMeasure.from_standard_deviation(scalar, sigma)
    return ForwardProblem(forward, error=error)


def exact(variance: float) -> tuple:
    """The posterior of t == s / sd(s) on a line, and -log Z."""
    t = np.linspace(-5.0, 5.0, 10001)
    s = t * np.sqrt(variance)
    weight = np.exp(-0.5 * ((s**2 - datum[0]) / sigma) ** 2 - 0.5 * t**2)
    weight /= np.sqrt(2.0 * np.pi)
    evidence = weight.sum() * (t[1] - t[0])
    return t, weight / evidence, -np.log(evidence)


def moments(t: np.ndarray, weights: np.ndarray | None = None) -> tuple:
    """The standard deviation and excess kurtosis of t, symmetric about 0."""
    weights = np.full(t.size, 1.0 / t.size) if weights is None else weights / weights.sum()
    second = weights @ t**2
    return np.sqrt(second), (weights @ t**4) / second**2 - 3.0


t, density, negative_log_evidence = exact(variance)
exact_sd, exact_kurtosis = moments(t, density)
print("One datum of s^2, at the value where the two modes merge")
print(
    f"  exact: sd(s) / prior sd = {exact_sd:.3f}, excess kurtosis "
    f"{exact_kurtosis:.2f} (a Gaussian's is 0), -log Z = {negative_log_evidence:.3f}"
)
print()

# ------------------------------------------------------------------ #
# The family and the fit, on three grids                             #
# ------------------------------------------------------------------ #
#
# The family's support is the average; a contrast of three nats asks for two
# tanh stages at the default contraction 0.8, each of which can deepen a dip
# by -log(1 - 0.8) == 1.61 nats, and the family on the prior adds one linear
# stage, which narrows s, before them. The fit averages the free energy over
# 128 prior draws. The prior draws a field mode by mode, from the longest
# wavelength down, so with the same seed a draw on a coarse grid is the draw
# on a fine one with its short wavelengths cut: every grid fits to the same
# sample of s, and differs only in what s does not see.


def family_for(average: LinearOperator) -> MeasureFamily:
    """Measures whose density against the prior depends on the average."""
    return MeasureFamily(Functionals(average), contrast=3.0)


grids = (32, 256, 2048)
fits = {}
print(
    f"{'points':>6s} {'params':>6s} {'det size':>8s} {'iter':>5s} {'seconds':>7s} "
    f"{'F, fresh draws':>16s} {'F + log Z':>9s} {'sd(s)':>6s} {'kurtosis':>8s}"
)
for points in grids:
    space, prior, average = build(points)
    problem = problem_for(space, average)
    fit = SampleAverage(
        draws=128, optimizer=LBFGS(max_iterations=100), rng=np.random.default_rng(1)
    )
    estimator = VariationalApproximation(
        problem, prior, family=family_for(average), fit=fit
    )
    started = time.perf_counter()
    approximation = estimator(datum)
    elapsed = time.perf_counter() - started
    fresh, _ = approximation.estimate_free_energy(draws=400, rng=np.random.default_rng(2))
    _, _, local_negative_log_evidence = exact(variance_of_average(prior, average))
    sd = np.sqrt(variance_of_average(prior, average))
    draws = np.array([average(approximation.sample(rng=rng))[0] for _ in range(2000)]) / sd
    q_sd, q_kurtosis = moments(draws)
    family = approximation.family
    sizes = sum(len(stage.determinant_columns) for stage in family._stages)
    fits[points] = (approximation, draws)
    if points == grids[0]:
        described = approximation.measure_family.describe(draws=128)
    print(
        f"{points:6d} {family.parameter_space.dim:6d} {sizes:8d} "
        f"{approximation.fit.iterations:5d} {elapsed:7.1f} "
        f"{fresh.value:8.3f} +- {fresh.standard_error:.3f} "
        f"{fresh.value - local_negative_log_evidence:9.3f} {q_sd:6.3f} {q_kurtosis:8.2f}"
    )
print(f"{'exact':>6s} {'':>48s} {0.0:9.3f} {exact_sd:6.3f} {exact_kurtosis:8.2f}")
print()
print(described)
print()
print("The number of parameters and the size of the determinants are the same on")
print("  every grid, and so are the free energy, its gap to -log Z, which is the")
print("  divergence of q from the posterior, under a hundredth of a nat, and the")
print("  shape of q: narrowed, and flattened nearly as far as the exact posterior.")
print("  The fits agree so closely because they see the same sample of s; on a")
print("  finer grid only the draws' short wavelengths are new, and the stages do")
print("  not read them. The time grows little with the grid: the work per draw")
print("  is a few transforms, whatever their length.")
print()

# ------------------------------------------------------------------ #
# A map fitted on 32 points, used on 2048                            #
# ------------------------------------------------------------------ #
#
# Each parameter is a number about the average s: a weight, an offset of s,
# a sharpness. So the parameters fitted on the coarsest grid define a member
# of the family on the finest, and its free energy there is that of a fit
# made there.

coarse, _ = fits[grids[0]]
space, prior, average = build(grids[-1])
target = Target(problem_for(space, average).potential(datum), prior)
fine_family = family_for(average).transport(prior).on(target.reference)
carried, _ = FreeEnergy(
    fine_family, target, draws=400, rng=np.random.default_rng(2)
).estimate(coarse.parameters)
print(
    f"the map fitted on {grids[0]} points, on {grids[-1]}: F = {carried.value:.3f} "
    f"+- {carried.standard_error:.3f}"
)

# Its draws on the fine grid, and the pointwise standard deviation they give
# against the exact one. Given s, the field keeps its prior law, so with
# r == C (representer of s), Var u(x) == C(x, x) - r(x)^2 / v + r(x)^2 Var(s) / v^2.
member = fine_family.map(coarse.parameters)
samples = np.array([member(fine_family.reference.sample(rng=rng)) for _ in range(2000)])
representer = average.adjoint(np.ones(1))
covariance_of_s = prior.covariance(representer)
v = variance_of_average(prior, average)
grid = space.grid_axes[0]
point = space.point_evaluation_operator(np.array([0.0]))
prior_variance = float(prior.affine_map(point).as_multivariate_normal().cov[0, 0])
exact_variance = prior_variance - covariance_of_s**2 / v + covariance_of_s**2 * exact_sd**2 / v
print(
    "  its pointwise standard deviation differs from the exact one by at most "
    f"{np.max(np.abs(samples.std(axis=0) - np.sqrt(exact_variance))):.3f}, "
    f"against a prior one of {np.sqrt(prior_variance):.3f}"
)
print()

# ------------------------------------------------------------------ #
# Figures                                                            #
# ------------------------------------------------------------------ #

figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axis = axes[0]
axis.plot(t, density, color="black", label="exact posterior")
axis.plot(
    t,
    np.exp(-0.5 * (t / exact_sd) ** 2) / (np.sqrt(2.0 * np.pi) * exact_sd),
    color="0.5",
    linestyle="--",
    label="a Gaussian of its variance",
)
bins = np.linspace(-1.5, 1.5, 41)
for points, color in zip(grids, ("C0", "C1", "C2")):
    axis.hist(
        fits[points][1],
        bins=bins,
        density=True,
        histtype="step",
        color=color,
        label=f"q, fitted on {points} points",
    )
axis.set_xlim(-1.5, 1.5)
axis.set_xlabel("s / prior sd of s")
axis.set_title("the average s: flat-topped, and the same q on every grid")
axis.legend(fontsize=8)

axis = axes[1]
axis.plot(grid, np.full(grid.size, np.sqrt(prior_variance)), color="0.6", label="prior")
axis.plot(grid, np.sqrt(exact_variance), color="black", label="exact posterior")
axis.plot(
    grid,
    samples.std(axis=0),
    color="C0",
    linewidth=1,
    label=f"q fitted on {grids[0]} points, drawn on {grids[-1]}",
)
axis.axvspan(CENTER - WIDTH, CENTER + WIDTH, color="C2", alpha=0.15)
axis.set_xlabel("angle (the window's width shaded)")
axis.set_title("pointwise standard deviation of the field")
axis.legend(fontsize=8)

print("one figure drawn")

plotting.show()
