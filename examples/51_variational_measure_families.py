"""
51. Variational inference: what a family of measures contains.

Variational inference returns the member of a family of measures nearest the
posterior in relative entropy. The family is a set of measures equivalent to
the prior, and a ``MeasureFamily`` describes it by what it contains, not by
how its maps are built:

* its **support**, the directions it may change. A finite support keeps the
  prior's law of the field given some functionals, and changes only the law
  of their values;
* its **contrast**, in nats: the deepest dip between two modes its members
  may make along a coordinate of the support. Zero gives a Gaussian family;
* its **interaction**: whether the support's coordinates are shaped together
  or each on its own;
* its **resolution**: the narrowest feature it may make, in standard
  deviations.

This example fits one problem with families that differ along one of these
at a time. The posterior is known by quadrature, and so is its evidence
``Z``, so each family's error is known exactly: the free energy ``F`` a fit
returns is ``KL(q || posterior) - log Z``, and ``F + log Z`` is the
divergence itself.

The problem: a field on a circle, read through two smooth averages ``s1``
and ``s2`` on opposite sides of it, in units of their prior standard
deviations. Two data: ``s1^2``, which gives ``s1`` two modes with a dip of
about two and a half nats between them, and ``s2 - s1 / 2``, which ties
``s2`` to ``s1``, so that the posterior's two modes lie on a line oblique to
both averages and to the prior's principal axes.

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
from pygeoinf.symmetric_space import circle
from pygeoinf.variational import Band, Functionals, MeasureFamily, SampleAverage

rng = np.random.default_rng(51)

# ------------------------------------------------------------------ #
# The problem                                                        #
# ------------------------------------------------------------------ #

POINTS = 32
CENTERS, WIDTH = (1.0, 1.0 + np.pi), 0.4

space = circle.Sobolev(POINTS, 1.0, 0.3)
prior = space.sobolev_measure(3.0, 0.5)
lebesgue = circle.Lebesgue(POINTS)
grid = lebesgue.grid_axes[0]
windows = []
for center in CENTERS:
    window = np.exp((np.cos(grid - center) - 1.0) / WIDTH**2)
    windows.append(window / lebesgue.inner_product(window, np.ones_like(window)))
pair = EuclideanSpace(2)
on_lebesgue = LinearOperator.from_callables(
    lebesgue,
    pair,
    lambda v: np.array([lebesgue.inner_product(w, v) for w in windows]),
    adjoint=lambda y: y[0] * windows[0] + y[1] * windows[1],
)
# The averages, from the Sobolev space the problem is posed in, scaled to
# unit prior variance: s == (s1, s2).
raw = LinearOperator.from_formal_adjoint(space, pair, on_lebesgue)
representers = [raw.adjoint(e) for e in np.eye(2)]
raw_covariance = np.array(
    [
        [space.inner_product(a, prior.covariance(b)) for b in representers]
        for a in representers
    ]
)
prior_sd = np.sqrt(np.diag(raw_covariance))
averages = (
    LinearOperator.from_matrix(pair, pair, np.diag(1.0 / prior_sd), form="components")
    @ raw
)
prior_covariance = raw_covariance / np.outer(prior_sd, prior_sd)

TILT = 0.5
sigma = np.array([0.4, 0.2])
datum = np.array([1.0, 0.0])


def value(m):
    s = averages(m)
    return np.array([s[0] ** 2, s[1] - TILT * s[0]])


def derivative(m):
    s = averages(m)
    slope = np.array([[2.0 * s[0], 0.0], [-TILT, 1.0]])
    return LinearOperator.from_matrix(pair, pair, slope, form="components") @ averages


forward = Operator.from_callables(space, pair, value, derivative=derivative)
error = GaussianMeasure.from_covariance_matrix(
    pair, np.diag(sigma**2), form="components"
)
problem = ForwardProblem(forward, error=error)

# ------------------------------------------------------------------ #
# The exact posterior of s, by quadrature                            #
# ------------------------------------------------------------------ #
#
# The data see the field only through s, so the posterior is the prior's
# law of the field given s, with s drawn from a density on the plane.

line = np.linspace(-4.0, 4.0, 801)
spacing = line[1] - line[0]
s1, s2 = np.meshgrid(line, line, indexing="ij")
points = np.stack([s1, s2], axis=-1)
precision = np.linalg.inv(prior_covariance)
prior_density = np.exp(-0.5 * np.einsum("...i,ij,...j", points, precision, points))
prior_density /= 2.0 * np.pi * np.sqrt(np.linalg.det(prior_covariance))
misfit = ((s1**2 - datum[0]) / sigma[0]) ** 2 + (
    (s2 - TILT * s1 - datum[1]) / sigma[1]
) ** 2
weight = np.exp(-0.5 * misfit) * prior_density
evidence = weight.sum() * spacing**2
density = weight / evidence
log_evidence = np.log(evidence)
marginal = density.sum(axis=1) * spacing
dip = np.log(marginal.max() / marginal[np.argmin(np.abs(line))])
same_sign = (density * (s1 * s2 > 0)).sum() * spacing**2
print("Two averages of a field on a circle; data s1^2 and s2 - s1 / 2")
print(
    f"  exact: log Z = {log_evidence:.3f}; s1 has two modes, {dip:.2f} nats above "
    f"the dip between them; P(s1 s2 > 0) = {same_sign:.3f}"
)
print()

# ------------------------------------------------------------------ #
# The families                                                       #
# ------------------------------------------------------------------ #
#
# Each row changes one property of the third, contrast 3.2 on the averages.
#
# * The averages are the natural support: the data see nothing else, so the
#   posterior is in the set of measures whose density against the prior is
#   a function of s, and only that function's shape is left to the other
#   properties.
# * A contrast of C nats takes ceil(C / 1.61) tanh stages at the default
#   contraction 0.8: none, one, two and four here. One stage cannot make the
#   posterior's dip; two can.
# * The independent family shapes each of the support's two coordinates, its
#   principal axes under the prior, on its own. Two modes in each would make
#   four in the plane, two of them where the posterior has none; it cannot
#   tie s2 to s1 as the second datum does except by keeping a single mode.
# * A resolution of one standard deviation keeps every stage's features
#   broad.
# * Five Laplacian modes, Band(4) completed to its last eigenvalue, span
#   neither average, so a family on them misses some of what the data say.
#   Supports add: ``Band(4) + Functionals(averages)`` would contain the
#   posterior again, at eight times the parameters of the averages alone.

support = Functionals(averages)
families = {
    "Gaussian (contrast 0)": MeasureFamily(support, contrast=0.0),
    "contrast 1.6": MeasureFamily(support, contrast=1.6),
    "contrast 3.2": MeasureFamily(support, contrast=3.2),
    "contrast 6.4": MeasureFamily(support, contrast=6.4),
    "contrast 3.2, independent": MeasureFamily(
        support, contrast=3.2, interaction="independent"
    ),
    "contrast 3.2, resolution 1": MeasureFamily(support, contrast=3.2, resolution=1.0),
    "Band(4), contrast 3.2": MeasureFamily(Band(4), contrast=3.2),
}

DRAWS = 128
results = {}
print(
    f"{'family':>27s} {'r':>2s} {'stages':>6s} {'p':>4s} {'p/2N':>5s} {'s':>5s} "
    f"{'F, fresh draws':>16s} {'KL(q||post)':>11s} {'off support':>11s} {'P(s1 s2>0)':>10s}"
)
for name, family in families.items():
    fit = SampleAverage(
        draws=DRAWS,
        optimizer=LBFGS(max_iterations=200),
        rng=np.random.default_rng(1),
    )
    estimator = VariationalApproximation(problem, prior, family=family, fit=fit)
    started = time.perf_counter()
    approximation = estimator(datum)
    elapsed = time.perf_counter() - started
    resolved = approximation.measure_family
    fresh, _ = approximation.estimate_free_energy(
        draws=400, rng=np.random.default_rng(2)
    )
    # What the support misses: the potential's gradient off it, at draws of q.
    missed = approximation.estimate_support_error(
        functionals=resolved.functionals, draws=32, rng=np.random.default_rng(3)
    )
    draws = np.array([averages(approximation.sample(rng=rng)) for _ in range(2000)])
    results[name] = draws
    stages = f"{resolved.linear_stages}+{resolved.nonlinear_stages}"
    print(
        f"{name:>27s} {resolved.rank:2d} {stages:>6s} {resolved.parameter_count:4d} "
        f"{resolved.sample_bias(DRAWS):5.2f} {elapsed:5.1f} "
        f"{fresh.value:8.3f} +- {fresh.standard_error:.3f} "
        f"{fresh.value + log_evidence:11.3f} {missed.mean.value:11.3f} "
        f"{np.mean(draws[:, 0] * draws[:, 1] > 0):10.3f}"
    )
print(f"{'exact':>27s} {'':>51s} {0.0:11.3f} {0.0:11.3f} {same_sign:10.3f}")
print()
print("p is the number of parameters, and p / 2N the order by which a fit's")
print("  own sample flatters it, for N draws; F is estimated afresh. Each step")
print("  in contrast lowers the divergence, from about a nat for the best")
print("  Gaussian to under a quarter of one with four tanh stages. One stage, at")
print("  most 1.6 nats of dip, cannot make the posterior's 2.6; contrast beyond")
print("  the dip still helps, since the stages shape the modes too. At the same")
print("  contrast the independent family does worse than the full one: it")
print("  cannot tie s2 to s1 across two modes, so it keeps one, and pays about")
print("  log 2 for the other. A resolution of one standard deviation costs")
print("  little here, within the estimate's error. Five Laplacian modes miss")
print("  the averages, and the support's diagnostic, the potential's gradient")
print("  off the support at draws of q, says so: zero for every family on the")
print("  averages, and well above it for the band, whose divergence is the")
print("  largest here. Part of each divergence is the fit's own: a fit from")
print("  the prior can settle with most of its mass in one of the two modes")
print("  (example 52).")
print()
print(families["contrast 3.2"].resolve(prior).describe(draws=DRAWS))
print()

# ------------------------------------------------------------------ #
# Figures                                                            #
# ------------------------------------------------------------------ #

figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
bins = np.linspace(-2.0, 2.0, 61)

axis = axes[0]
axis.plot(line, marginal, color="black", label="exact")
for name, color in zip(
    ("Gaussian (contrast 0)", "contrast 1.6", "contrast 3.2", "contrast 6.4"),
    ("C0", "C1", "C2", "C3"),
):
    axis.hist(
        results[name][:, 0],
        bins=bins,
        density=True,
        histtype="step",
        color=color,
        label=name,
    )
axis.set_xlim(-2.0, 2.0)
axis.set_xlabel("s1 / prior sd")
axis.set_title("contrast: the dip between the modes of s1")
axis.legend(fontsize=8)

for axis, name in zip(axes[1:], ("contrast 3.2", "contrast 3.2, independent")):
    axis.contour(s1, s2, density, levels=6, colors="black", linewidths=0.8)
    axis.scatter(
        results[name][:600, 0], results[name][:600, 1], s=3, color="C2", alpha=0.5
    )
    axis.set_xlim(-2.0, 2.0)
    axis.set_ylim(-2.0, 2.0)
    axis.set_xlabel("s1 / prior sd")
    axis.set_ylabel("s2 / prior sd")
    axis.set_title(f"{name}: draws of q on the posterior")

print("one figure drawn")

plotting.show()
