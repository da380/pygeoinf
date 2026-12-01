# %% [markdown]
# # Tutorial 15: a dynamical system
#
# Many forward problems are a differential equation in time. A system's
# state follows a rule that depends on a few parameters, the system is
# watched at a few times, and the parameters are wanted. This tutorial
# takes the simplest such problem: a pendulum whose length and damping are
# unknown, released from a known angle, its angle read at irregular times
# with noise.
#
# Nothing comes between the parameters and the readings but the
# integration. The model space is two numbers and the data space a few
# dozen, both Euclidean, and the forward operator is an ODE solver wrapped
# as an operator, with its derivative from the sensitivity equations. The
# inference is tutorial 9's: the most probable model, the Laplace
# approximation on it, and samples. With two unknowns the exact posterior
# can also be drawn on a grid, so the approximations are checked against
# it rather than trusted. The last section shows what is particular to a
# dynamical system: a longer record says more, and its misfit has more
# valleys.

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from pygeoinf import (
    PCN,
    Chains,
    EuclideanSpace,
    EvaluationError,
    ForwardProblem,
    GaussianMeasure,
    LaplaceApproximation,
    Linearization,
    LinearOperator,
    MaximumAPosteriori,
    MonteCarloEstimator,
    Operator,
    plotting,
)
from pygeoinf.testing import check_derivative

rng = np.random.default_rng(15)

# %% [markdown]
# ## The system
#
# The angle $\theta$ of a pendulum of length $l$ with a damping rate $c$
# obeys
#
# $$\ddot\theta = -\frac{g}{l}\sin\theta - c\,\dot\theta ,$$
#
# which, with the state $x = (\theta, \omega)$ of the angle and its rate,
# is the first-order system $\dot x = f(x, p)$ with parameters
# $p = (l, c)$. The pendulum is released from rest at 1.2 radians, about
# seventy degrees, far enough from the bottom that $\sin\theta$ is not
# $\theta$ and the period grows with the amplitude.
#
# Both parameters are positive, so the unknowns are their logarithms,
# $m = (\ln l, \ln c)$, and $p = e^m$ is positive whatever $m$ is, as the
# concentration was in tutorial 9.
#
# The rule is written once, for arrays whose first axis is the state's or
# the parameters' and whose other axes are anything: a whole grid of
# pendulums can then be integrated as one system, which the later sections
# use. Its two Jacobians, in the state and in the parameters, are what the
# derivative of the forward operator needs.
#
# Every integration goes through one function, which also does what a
# forward code must: refuse a model it cannot run (tutorial 9). A line
# search tries long steps, and one of them may ask for a damping of
# millions per second. The equation is then stiff, and an explicit
# integrator would take millions of steps to cross the record. Past a
# budget of evaluations of the rule the integration raises
# `EvaluationError` instead, and the search backs out to a shorter step.

# %%
GRAVITY = 9.81
RELEASE = np.array([1.2, 0.0])
# The integrator's tolerances. The derivative below is that of the
# differential equation, not of the integrator's arithmetic, so it is as
# good as the solution is.
TOLERANCES = {"method": "DOP853", "rtol": 1e-8, "atol": 1e-10}
# The most evaluations of the rule one integration may take.
BUDGET = 50_000


def integrate(rate, start, times):
    """The solution of dy/dt = rate(t, y) from y(0) = start, at the times."""
    calls = 0

    def counted(t, y):
        nonlocal calls
        calls += 1
        if calls > BUDGET:
            raise EvaluationError("the integration needs too many steps")
        return rate(t, y)

    solution = solve_ivp(counted, (0.0, times[-1]), start, t_eval=times, **TOLERANCES)
    if not solution.success:
        raise EvaluationError(solution.message)
    return solution.y


def rule(x, p):
    """The rate of change of the state x = (angle, rate) at p = (length, damping)."""
    angle, rate = x
    length, damping = p
    return np.array([rate, -(GRAVITY / length) * np.sin(angle) - damping * rate])


def rule_jacobians(x, p):
    """df/dx and df/dp at one state and one pair of parameters."""
    angle, rate = x
    length, damping = p
    in_state = np.array([[0.0, 1.0], [-(GRAVITY / length) * np.cos(angle), -damping]])
    in_parameters = np.array(
        [[0.0, 0.0], [(GRAVITY / length**2) * np.sin(angle), -rate]]
    )
    return in_state, in_parameters


def angles(p, times):
    """The angle at each time, for parameters of shape (2,) or (2, n).

    Several pendulums are integrated together as one system, the rule acting
    on all of them at once; the result has a row for each time.
    """
    p = np.asarray(p, dtype=float).reshape(2, -1)
    count = p.shape[1]
    start = np.repeat(RELEASE[:, None], count, axis=1).ravel()

    def rate(t, flat):
        return rule(flat.reshape(2, count), p).ravel()

    return integrate(rate, start, times)[:count].T.squeeze()


# %% [markdown]
# ## The forward operator and its derivative
#
# The readings are the angle at times $t_1, \dots, t_n$, so the forward
# operator is $F(m) = (\theta(t_1), \dots, \theta(t_n))$: one integration,
# read at those times.
#
# Its derivative comes from the differential equation. The sensitivity
# $s_k = \partial x / \partial m_k$ of the state to the $k$-th unknown
# obeys the equation got by differentiating $\dot x = f(x, p)$,
#
# $$\dot s_k = f_x\, s_k + f_{p_k}\, p_k , \qquad s_k(0) = 0 ,$$
#
# the factor $p_k$ being $\partial p_k / \partial m_k$, and the start
# zero because the release is known. Integrated alongside the state, the
# sensitivities give the Jacobian of the readings at once: its entry
# $(i, k)$ is the angle's component of $s_k(t_i)$. One sensitivity equation
# per unknown is cheap while the unknowns are few; the closing section
# says what replaces it when they are not.
#
# The value and the derivative come out of the same integration, which is
# what `linearize` is for (tutorial 9): `F.at(m)` makes one integration of
# state and sensitivities together, and `F(m)` alone integrates the state,
# which is all a line search wants. The derivative is a matrix in
# components, since both spaces are Euclidean.


# %%
def angles_and_sensitivities(p, times):
    """The angle at each time, and its derivative in (ln l, ln c) there."""

    def rate(t, y):
        x, s = y[:2], y[2:].reshape(2, 2)
        in_state, in_parameters = rule_jacobians(x, p)
        return np.concatenate([rule(x, p), (in_state @ s + in_parameters * p).ravel()])

    solution = integrate(rate, np.concatenate([RELEASE, np.zeros(4)]), times)
    # The rows of the sensitivities' table are (angle, rate) by (ln l, ln c);
    # the angle's row, read at every time, is the Jacobian of the readings.
    return solution[0], solution[2:4].T


def forward_operator(times, visited=None):
    """The readings of the angle at the times, as an operator of (ln l, ln c).

    The models it is linearized at are appended to ``visited``, if given.
    """
    X, D = EuclideanSpace(2), EuclideanSpace(times.size)

    def value(m):
        return angles(np.exp(m), times)

    def linearize(m):
        if visited is not None:
            visited.append(np.array(m))
        readings, jacobian = angles_and_sensitivities(np.exp(m), times)
        derivative = LinearOperator.from_matrix(X, D, jacobian, form="components")
        return Linearization(m, readings, derivative)

    return Operator.from_callables(X, D, value, linearize=linearize)


# %% [markdown]
# Thirty readings at random times over ten seconds, about five swings,
# with errors of 0.02 radians, a little over a degree. The derivative is
# checked against finite differences, which it matches to the integrator's
# tolerance.

# %%
truth = np.log([0.8, 0.05])
noise_std = 0.02
record = 10.0
times = np.sort(rng.uniform(0.0, record, 3 * int(record)))

F = forward_operator(times)
X, D = F.domain, F.codomain
noise = GaussianMeasure.from_standard_deviation(D, noise_std)
data = F(truth) + noise.sample(rng=rng)

print(f"{D.dim} readings over {record:g} s")
print("the derivative against finite differences:", check_derivative(F, truth, rng=rng))

# %% [markdown]
# The figure shows the pendulum behind the data and how its angle responds
# to each unknown. The response to the length grows through the record: a
# pendulum a little longer swings a little slower, and the difference in
# phase builds up swing by swing. It is largest where the pendulum passes
# the bottom and vanishes where it turns. The response to the damping is
# some twenty times smaller and grows only as the amplitude it removes
# accumulates, so the readings will say less about the damping than about
# the length.

# %%
fine = np.linspace(0.0, record, 1000)
angle, sensitivity = angles_and_sensitivities(np.exp(truth), fine)

figure, (top, bottom) = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=True)
top.plot(fine, angle, color="black", lw=1.0, label="the pendulum behind the data")
top.plot(times, data, "o", color="C3", ms=3.5, label="readings")
top.set_ylabel("angle, rad")
top.set_ylim(-1.4, 1.9)
top.legend(fontsize=8, frameon=False, loc="upper right", ncols=2)
bottom.plot(
    fine, sensitivity[:, 0], color="C0", label=r"$\partial\theta/\partial\ln l$"
)
bottom.plot(
    fine, sensitivity[:, 1], color="C2", label=r"$\partial\theta/\partial\ln c$"
)
bottom.set_xlabel("time, s")
bottom.set_ylabel("rad per unit")
bottom.legend(fontsize=8, frameon=False, loc="upper left")
figure.suptitle("The data, and the angle's response to each unknown")
figure.tight_layout()

# %% [markdown]
# ## The prior and the most probable model
#
# The prior says the pendulum is about a metre long, to within a factor of
# two or so, and that its damping rate is about 0.1 per second, to within
# a factor of several: standard deviations of 0.3 and 1 in the logarithms. A
# diagonal covariance is right here, as it would not be for a function
# (tutorial 5): these are two numbers, each with its own spread, and there
# is no finer scale for the covariance to reach.
#
# The forward operator has a derivative and no second derivative, so the
# search takes the Gauss–Newton Hessian, $P + J^* R^{-1} J$, which needs
# only the derivative, in a Newton method preconditioned by the prior.

# %%
prior_std = np.array([0.3, 1.0])
prior = GaussianMeasure.from_standard_deviations(
    X, prior_std, expectation=np.log([1.0, 0.1])
)
problem = ForwardProblem(F, error=noise)
estimator = MaximumAPosteriori(problem, prior, gauss_newton=True)
result = estimator.solve(data)
mode = result.minimizer

print(f"converged: {result.converged}, in {result.iterations} iterations")
print(f"{'':10s}{'length, m':>12s}{'damping, 1/s':>14s}")
for label, m in (("prior", prior.expectation), ("truth", truth), ("mode", mode)):
    length, damping = np.exp(m)
    print(f"{label:10s}{length:12.4f}{damping:14.4f}")

# %% [markdown]
# ## The posterior, three ways
#
# The Laplace approximation is the Gaussian about the mode with the
# inverse of the curvature there as its covariance. The samples come from
# chains of preconditioned Crank–Nicolson steps about that Gaussian: the
# posterior is hundreds of times narrower than the prior, and a move about
# the prior would propose models the readings rule out almost every time. With the
# Laplace Gaussian as the reference, a chain checks the approximation
# rather than relying on it, since what it samples is the posterior
# itself; it starts from draws of the Gaussian, and records the two
# unknowns at every step.

# %%
laplace = LaplaceApproximation.from_problem(problem, prior, gauss_newton=True)
gaussian = laplace.at(mode, data)
covariance = gaussian.covariance.matrix(form="components")

# A step of 3 keeps exp(-3) of the old point: where the Gaussian fits, a
# proposal is nearly a fresh draw of it and is still accepted.
sampler = Chains(
    PCN(step=3.0, acceptance=None), steps=200, burn_in=50, chains=4, rng=rng
)
sampled = MonteCarloEstimator(
    problem,
    prior,
    sampler=sampler,
    reference=laplace,
    record=LinearOperator.identity(X),
    record_names=["ln l", "ln c"],
)(data)
draws = sampled.scalars()[1:].reshape(2, -1)
print(
    f"chains: acceptance {sampled.acceptance_rate:.2f}, "
    f"R-hat up to {sampled.diagnostics().rhat[1:].max():.3f}"
)

# %% [markdown]
# The exact posterior is the prior's density times $e^{-\chi^2/2}$, or
# $e^{-J/2}$ with $J$ the MAP objective, $\chi^2$ plus the prior's term.
# With two unknowns it can simply be evaluated on a grid about the mode
# and normalised. Every pendulum of the grid is integrated in one call,
# the rule acting on all of them together.


# %%
def map_objective(models, times, observed):
    """chi^2 plus the prior's term, at models of shape (2, n), in one integration."""
    residuals = angles(np.exp(models), times) - observed[:, None]
    deviations = (models - prior.expectation[:, None]) / prior_std[:, None]
    return np.sum(residuals**2, axis=0) / noise_std**2 + np.sum(deviations**2, axis=0)


spread = np.sqrt(np.diag(covariance))
axis_l = mode[0] + spread[0] * np.linspace(-5.0, 5.0, 121)
axis_c = mode[1] + spread[1] * np.linspace(-5.0, 5.0, 121)
grid_l, grid_c = np.meshgrid(axis_l, axis_c)
models = np.stack([grid_l.ravel(), grid_c.ravel()])

log_density = -0.5 * map_objective(models, times, data)
density = np.exp(log_density - log_density.max())
density /= density.sum()
exact_mean = models @ density
centred = models - exact_mean[:, None]
exact_covariance = (centred * density) @ centred.T

print(
    "relative standard deviations of the length and the damping, and their correlation:"
)
for label, matrix in (
    ("exact", exact_covariance),
    ("Laplace", covariance),
    ("sampled", np.cov(draws)),
):
    sd = np.sqrt(np.diag(matrix))
    correlation = matrix[0, 1] / (sd[0] * sd[1])
    print(f"  {label:9s} {100 * sd[0]:7.3f}%  {100 * sd[1]:7.3f}%   {correlation:+.3f}")
print(f"  {'prior':9s} {100 * prior_std[0]:7.3f}%  {100 * prior_std[1]:7.3f}%")


# %% [markdown]
# The length is known to about a part in a thousand and the damping to a
# few per cent, as the responses in the first figure promised, and the two
# are correlated: a pendulum damped a little more swings with a smaller
# amplitude and so a shorter period, which a slightly longer length makes
# up.
#
# In the figure the exact posterior is shaded, the Laplace Gaussian's one-
# and two-standard-deviation ellipses are drawn over it, and the dots are
# draws from the chains. The truth lies within the posterior, and the three
# agree: on a record of this length the posterior is Gaussian to the eye.
# That is a finding about this problem, not something to assume of
# another.


# %%
def ellipse(mean, matrix, radius, points=200):
    """The curve at a given number of standard deviations of a Gaussian in the plane."""
    angle = np.linspace(0.0, 2.0 * np.pi, points)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    return mean[:, None] + radius * np.linalg.cholesky(matrix) @ circle


figure, ax = plt.subplots(figsize=(6.0, 5.0))
ax.contourf(grid_l, grid_c, density.reshape(grid_l.shape), levels=12, cmap="Greys")
for radius in (1.0, 2.0):
    curve = ellipse(mode, covariance, radius)
    ax.plot(curve[0], curve[1], color="C0", lw=1.2)
ax.plot([], [], color="C0", label="Laplace, 1 and 2 sd")
ax.plot(draws[0, ::2], draws[1, ::2], ".", color="C1", ms=2.0, label="chains")
ax.plot(*truth, "*", color="C3", ms=10, label="truth")
ax.set_xlabel(r"$\ln l$")
ax.set_ylabel(r"$\ln c$")
ax.legend(fontsize=8, frameon=False)
ax.set_title("The posterior: exact (shaded), Laplace and sampled")
figure.tight_layout()

# %% [markdown]
# ## A longer record
#
# The response to the length grows with time, so a longer record pins the
# length down more tightly. It also makes the misfit more nonlinear. A
# length wrong by a little puts the late swings out of phase, and wrong by
# a little more brings them back into phase a whole swing behind: the
# misfit has a valley there too, a shallow one since the swings in between
# are out of phase, and a longer record has more of them, closer together.
#
# The figure draws the MAP objective over the prior's range for records of
# 5 to 40 seconds, at the same rate of readings, each grid of pendulums
# again one integration. On each record it follows the search from the
# prior's expectation and from three draws of the prior, through the
# models at which it linearised the forward operator. Below, the objective
# along the length alone, at the true damping, where the valleys can be
# counted.

# %%
long_times = np.sort(rng.uniform(0.0, 40.0, 120))
long_data = angles(np.exp(truth), long_times) + noise_std * rng.standard_normal(
    long_times.size
)
starts = [prior.expectation] + [prior.sample(rng=rng) for _ in range(3)]

axis_l = prior.expectation[0] + prior_std[0] * np.linspace(-2.5, 2.5, 161)
axis_c = prior.expectation[1] + prior_std[1] * np.linspace(-2.5, 2.5, 161)
grid_l, grid_c = np.meshgrid(axis_l, axis_c)
models = np.stack([grid_l.ravel(), grid_c.ravel()])
line_l = np.linspace(axis_l[0], axis_l[-1], 801)
line = np.stack([line_l, np.full_like(line_l, truth[1])])

figure, axes = plt.subplots(
    2, 4, figsize=(15.0, 6.5), sharex=True, height_ratios=[3, 2]
)
print(
    f"{'record':>8s}{'readings':>10s}{'valleys':>9s}{'searches ending at the mode':>30s}"
)
for (above, below), length in zip(axes.T, (5.0, 10.0, 20.0, 40.0)):
    keep = long_times <= length
    readings, observed = long_times[keep], long_data[keep]
    objective = map_objective(models, readings, observed)
    above.contourf(grid_l, grid_c, np.log10(objective).reshape(grid_l.shape), levels=30)

    visited = []
    forward = forward_operator(readings, visited)
    error = GaussianMeasure.from_standard_deviation(forward.codomain, noise_std)
    search = MaximumAPosteriori(
        ForwardProblem(forward, error=error), prior, gauss_newton=True
    )
    values = []
    for start in starts:
        visited.clear()
        values.append(search.solve(observed, start=start).value)
        path = np.array([start] + visited)
        above.plot(path[:, 0], path[:, 1], "-", color="white", lw=0.8, alpha=0.8)
        above.plot(*start, "o", color="white", ms=3.5)
    above.plot(*truth, "*", color="C3", ms=10)
    above.set_xlim(axis_l[0], axis_l[-1])
    above.set_ylim(axis_c[0], axis_c[-1])
    above.set_title(f"{length:g} s, {keep.sum()} readings", fontsize=10)

    along = map_objective(line, readings, observed)
    valleys = np.sum((along[1:-1] < along[:-2]) & (along[1:-1] < along[2:]))
    below.semilogy(line_l, along, color="C0", lw=1.0)
    below.axvline(truth[0], color="C3", lw=0.8, ls="--")
    below.set_xlabel(r"$\ln l$")
    ending = sum(np.isclose(value, min(values), rtol=1e-6) for value in values)
    print(f"{length:7.0f}s{keep.sum():10d}{valleys:9d}{ending:>22d} of {len(starts)}")
axes[0, 0].set_ylabel(r"$\ln c$")
axes[1, 0].set_ylabel("objective, true damping")
figure.suptitle("The MAP objective (log scale) and searches from four starts")
figure.tight_layout()

# %% [markdown]
# The valley about the truth narrows as the record grows, and the side
# valleys multiply, shallow ripples on a high plateau, all of them where
# the damping is light. Every search
# still ends at the mode, and the paths show why: they climb towards heavy
# damping before coming down the main valley. A heavily damped pendulum has
# stopped swinging long before the end of the record, so the late
# readings, and the phase that makes the side valleys, do not reach it, and
# its part of the objective is smooth. The damping gives the search a way
# round.
#
# Not every system offers one. The double pendulum of the mini-app in
# `miniapps/dynamical_system/`, released high enough to be chaotic, has a
# misfit along which a search from the prior ends in another valley. The
# common remedies are to fit a short record first and lengthen it, each
# search starting from the last answer, and to search from many starts.
#
# ## Where this leads
#
# Two things change in a larger problem. With many unknowns, one
# sensitivity equation for each becomes the cost, and the adjoint equation
# takes over: integrated backwards from the end of the record, stepping up
# at each reading, it gives the gradient of the misfit in one integration
# whatever the number of unknowns. And an unknown forcing, a push that
# varies in time, is a function of time: it needs a space of functions on
# the interval and a prior on it (tutorials 5 and 11), and it is many
# unknowns, so it needs the adjoint as well. The mini-app does both, for a
# double pendulum whose masses and lengths are wanted from three kinds of
# instrument, and puts the same three steps, a search, a Gaussian and
# chains, on top.

# %%
plotting.show()
