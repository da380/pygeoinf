"""
52. Variational inference: a fitted measure as a sampler's reference.

pCN proposes a point of its reference measure's own random walk, so how fast
it mixes depends on how well that reference covers the posterior. Its answer
does not depend on the reference: any reference equivalent to the prior gives
an exact sampler. A Laplace approximation is the usual reference fitted to
the data: a Gaussian at one mode. This example compares it with a
variational approximation ``q`` used the same way, on the posterior with two
modes of example 37: one datum of ``m^2`` with a standard normal prior.

``q`` is the image of the prior under a map ``T``. Pulled back through
``T``, the posterior is a measure on the prior's space whose residual
potential is the free energy's integrand,
``Psi(u) == Phi(T u) + log dq/dnu (T u)``, constant where ``q`` is exactly
the posterior; ``VariationalPosterior.pullback`` returns it as a target. pCN
run on it moves as it would on the prior alone wherever ``q`` fits, and
corrects ``q`` wherever it does not. Each state ``u`` of its chain stands for
the model ``T u``, which the chain records.

On this posterior ``q`` is biased. The free energy is ``KL(q || posterior)``
up to a constant, which charges a ``q`` for mass where the posterior has
little, but only ``log 2`` for missing one of two equal modes. The fit starts
from the prior, which is symmetric, but the average over a finite sample of
prior draws is not: its chance asymmetry picks a mode, and ``q`` puts nearly
all its mass there. Unlike the Laplace Gaussian, though, it keeps a tail
over the other mode, and that is enough for pCN to reach it.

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
    LaplaceApproximation,
    LinearOperator,
    MonteCarloEstimator,
    Operator,
    VariationalApproximation,
    plotting,
)
from pygeoinf.numerics.optimization import LBFGS
from pygeoinf.variational import Functionals, MeasureFamily, SampleAverage

rng = np.random.default_rng(52)

# ------------------------------------------------------------------ #
# The quadratic scalar problem, and its posterior by quadrature      #
# ------------------------------------------------------------------ #

X = EuclideanSpace(1)


def value(m: np.ndarray) -> np.ndarray:
    """The prediction, ``m^2``."""
    return m**2


def derivative(m: np.ndarray) -> LinearOperator:
    """Its derivative, ``2 m``."""
    return LinearOperator.from_matrix(X, X, np.array([[2.0 * m[0]]]), form="components")


forward = Operator.from_callables(X, X, value, derivative=derivative)
prior = GaussianMeasure.from_standard_deviation(X, 1.0)
problem = ForwardProblem(forward, error=GaussianMeasure.from_standard_deviation(X, 0.3))
data = np.array([1.0])

potential = problem.potential(data)
grid = np.linspace(-2.5, 2.5, 5001)
spacing = grid[1] - grid[0]
phi = np.array([potential(np.array([m])) for m in grid])
unnormalized = np.exp(-phi - 0.5 * grid**2) / np.sqrt(2.0 * np.pi)
evidence = unnormalized.sum() * spacing
density = unnormalized / evidence
second_moment = float((grid**2 * density).sum() * spacing)
print(
    f"exact posterior: P(m > 0) = 0.5 by symmetry, E[m^2] = {second_moment:.3f}, "
    f"log Z = {np.log(evidence):.3f}"
)
print()

# ------------------------------------------------------------------ #
# The references                                                     #
# ------------------------------------------------------------------ #
#
# The Laplace approximation, at the mode a search from m == 0.5 finds.

laplace = LaplaceApproximation.from_problem(problem, prior, gauss_newton=True)
started = time.perf_counter()
laplace_reference = laplace.reference(data, start=np.array([0.5]))
laplace_seconds = time.perf_counter() - started
mode = float(laplace_reference.expectation[0])
width = float(np.sqrt(laplace_reference.covariance.matrix(form="components")[0, 0]))
print(
    f"Laplace: a Gaussian at m = {mode:.3f}, sd {width:.3f}, in {laplace_seconds:.2f} s"
)

# The variational family: measures whose density against the prior is a
# function of m, here the whole space, with dips of up to six nats between
# modes. The barrier at m == 0 is about five.

family = MeasureFamily(Functionals(LinearOperator.identity(X)), contrast=6.0)
fit = SampleAverage(
    draws=256, optimizer=LBFGS(max_iterations=200), rng=np.random.default_rng(1)
)
started = time.perf_counter()
approximation = VariationalApproximation(problem, prior, family=family, fit=fit)(data)
fit_seconds = time.perf_counter() - started
fresh, _ = approximation.estimate_free_energy(draws=2000, rng=np.random.default_rng(2))
q_draws = np.array([approximation.sample(rng=rng)[0] for _ in range(4000)])
print(
    f"VI: fitted in {fit_seconds:.0f} s, P(m > 0) = {np.mean(q_draws > 0):.3f}, "
    f"KL(q || posterior) = F + log Z = {fresh.value + np.log(evidence):.3f} "
    f"+- {fresh.standard_error:.3f}"
)
print()
print(approximation.measure_family.describe(draws=256))
print()
print("q holds nearly all its mass in one mode, and pays about log 2 = 0.69")
print("  for the other.")
print()

# ------------------------------------------------------------------ #
# pCN about each reference                                           #
# ------------------------------------------------------------------ #
#
# The step is fixed at one: every proposal is a fresh draw of the reference,
# independent of the state, so how a chain mixes is down to the reference
# alone. Four chains each, 2000 steps after 200 of burn-in. The prior, the
# reference with no knowledge of the data, is the baseline.

chains, burn_in, steps = 4, 200, 2000
record = LinearOperator.identity(X)


def sampler() -> Chains:
    """Four chains of pCN with its step fixed at one."""
    return Chains(
        PCN(step=1.0, acceptance=None),
        steps=steps,
        burn_in=burn_in,
        chains=chains,
        rng=rng,
    )


runs = {}
for name, reference in (("prior", None), ("Laplace", laplace_reference)):
    started = time.perf_counter()
    estimator = MonteCarloEstimator(
        problem,
        prior,
        sampler=sampler(),
        record=record,
        record_names=["m"],
        reference=reference,
    )
    runs[name] = (estimator(data), time.perf_counter() - started)
started = time.perf_counter()
posterior = sampler()(
    approximation.pullback(), record=approximation.transport, record_names=["m"]
)
runs["VI"] = (posterior, time.perf_counter() - started)

print(
    f"{'reference':>16s} {'accept':>6s} {'tau(m)':>7s} {'R-hat':>6s} {'crossings':>9s} "
    f"{'P(m > 0)':>8s} {'E[m^2]':>6s} {'seconds':>7s}"
)
for name, (posterior, seconds) in runs.items():
    m = posterior.scalars()[1]
    diagnostics = posterior.diagnostics()
    crossings = np.mean([np.count_nonzero(np.diff(np.sign(chain))) for chain in m])
    print(
        f"{name:>16s} {posterior.acceptance_rate:6.3f} "
        f"{diagnostics.autocorrelation_time[1]:7.1f} {diagnostics.rhat[1]:6.2f} "
        f"{crossings:9.1f} {np.mean(m > 0):8.3f} {np.mean(m**2):6.3f} {seconds:7.1f}"
    )
print(f"{'exact':>16s} {'':>32s} {0.5:8.3f} {second_moment:6.3f}")
print()
print("Crossings are a chain's changes of sign, its moves between the modes.")
print("  The Laplace reference fits its mode well, so its chains accept nearly")
print("  every proposal, but they never cross: its proposals all lie in the")
print("  mode it was fitted at, and all four chains agree on the wrong answer,")
print("  P(m > 0) == 1, with an autocorrelation time and an R-hat that look")
print("  fine. On the pullback of q the chains cross, a dozen or two times")
print("  each, and P(m > 0) comes out right although q's own is far from it:")
print("  pCN corrects q's bias, as an exact sampler must. They cross slowly,")
print("  since the mode q misses is reached only through its tail, and the")
print("  long autocorrelation time and the R-hat above one say so; the Laplace")
print("  chains give no such warning. The prior covers both modes too, and in")
print("  one dimension mixes faster still, accepting a quarter of its")
print("  proposals; a reference fitted to the data earns its keep where the")
print("  data narrow the posterior far below the prior. Each step on the")
print("  pullback costs more, a transport and its determinant, and the fit")
print("  costs once, up front.")

# ------------------------------------------------------------------ #
# Figures                                                            #
# ------------------------------------------------------------------ #

figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
axis = axes[0]
axis.plot(grid, density, color="black", label="exact posterior")
bins = np.linspace(-1.8, 1.8, 73)
for name, color in zip(runs, ("C7", "C1", "C0")):
    axis.hist(
        runs[name][0].scalars()[1].ravel(),
        bins=bins,
        density=True,
        histtype="step",
        color=color,
        label=f"pCN about {name}",
    )
axis.set_xlabel("m")
axis.set_title("the chains' draws: one datum of m^2")
axis.legend(fontsize=8)

axis = axes[1]
for offset, (name, color) in enumerate(zip(runs, ("C7", "C1", "C0"))):
    trace = runs[name][0].scalars()[1][0, :400]
    axis.plot(trace + 4.0 * (len(runs) - 1 - offset), color=color, linewidth=0.8)
    axis.text(405, 4.0 * (len(runs) - 1 - offset), name, color=color, va="center")
axis.set_yticks([])
axis.set_xlabel("step")
axis.set_title("400 steps of one chain about each reference (offset)")

print("one figure drawn")

plotting.show()
