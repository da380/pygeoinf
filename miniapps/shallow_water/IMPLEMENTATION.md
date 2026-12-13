# Shallow water on the coastal sea: how it uses the library

The [README](README.md) says what the app builds and what it measures. This
document walks through how it is built on `pygeoinf`: a state space of five
fields, each in a Sobolev space of the sea held entirely in C++; a
discontinuous Galerkin model whose propagators, derivatives and adjoints are
library operators; the laws of the initial state and of the wind as library
measures; and one assimilation problem answered by the package's ensemble
Kalman filter.
It assumes the tutorials under `tutorials/`, cited by number: tutorial 12
for the backend contract and its checks, 16 and 17 for the assimilation
package. Code is quoted from the app's own files and from the mini-apps'
shared coastal code in `miniapps/sea/`, which the app's package takes in as
its own modules (`src.water`, `src.space`, ...).

## 1. The state space

The data are values of the sea's height at points, which in two dimensions
are bounded only on a Sobolev space of order above one. So the height lives
in the random-fields app's `H^{5/4}` of the sea, `SeaSpace`, a `HilbertSpace`
with no coordinates whose metric is a rational function of an elliptic
operator, applied in C++. The transports and the wind live in the same space:
the linear dynamics keep the height and the transports at one order, and
the wind enters the transports' equation as it is.

The five fields are joined as a direct sum, each summand weighted so that
the units agree (`miniapps/sea/water.py`):

```python
transport = 1.0 / physics.deep
wind = (physics.wind_time / physics.density) ** 2 / physics.deep
self.weights = (physics.gravity, transport, transport, wind, wind)
self.base = DirectSum([space] * len(FIELDS), labels=FIELDS)
self.state = DirectSum([self._weighted(w) for w in self.weights], labels=FIELDS)
```

A weighted summand is a `MassWeightedSpace` over the same space, its mass a
multiple of the identity with its inverse given:

```python
def _weighted(self, weight: float) -> MassWeightedSpace:
    identity = LinearOperator.identity(self.space)
    mass = (weight * identity).with_traits(
        Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
    )
    return MassWeightedSpace(self.space, mass, mass_solver=(1.0 / weight) * identity)
```

The height weighed by `g` and the transports by `1 / H_deep` make the norm
the energy of small waves; the wind's weight is the transport it builds in
its correlation time, weighed as a transport. No answer depends on these
weights, which no filter here truncates against: a Gaussian conditional is
the same law in any metric. They matter where a representation keeps the
largest directions of an operator, and there energy is the measure of
largeness the problem suggests.

The model itself never sees the state space. Its state is a DG field of
three components on the sea's elements, inside a propagation only.

## 2. The operators

**Written once, unweighted.** Every operator is first written on the
unweighted sum `self.base`, its action through the fields' degree-of-freedom
values and its adjoint through their loads, the space's Gram products: a
load in, the representer of a load out. Then
`LinearOperator.from_formal_adjoint` presents it on the weighted space, with
the adjoint the weights require, `M_X^-1 A^* M_Y`:

```python
def _lift(self, operator: LinearOperator, /) -> LinearOperator:
    return LinearOperator.from_formal_adjoint(self.state, self.state, operator)
```

**The propagator over an interval** copies the height and transports into
the DG space (exactly: the continuous fields are DG fields of the same order
on the same elements), runs the scheme with the wind decaying through the
run, and projects back in `L²`; the wind leaves the interval decayed by
`a = exp(-duration / T_w)`. The nonlinear model's is an `Operator` with a
derivative:

```python
def propagator(self, duration: float, /) -> Operator:
    steps, a = self._interval(duration)

    def value(x: tuple) -> tuple:
        u, tau = self.dg(x)
        return self.from_dg(self.native.run(u, steps, self.dt, tau), a * tau)

    def derivative(x: tuple) -> LinearOperator:
        u, tau = self.dg(x)
        return self._lift(self._derivative(duration, u, tau))

    return Operator.from_callables(self.state, self.state, value, derivative=derivative)
```

**The derivative** is the tangent run at the state, and its adjoint the
adjoint run, the run's steps transposed in reverse with the state
recomputed from checkpoints every `√N` steps. Both are C++; the Python is
the bookkeeping of fields and loads:

```python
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
```

**The linear option** is the derivative at rest, which the C++ holds as one
sparse matrix, `M^-1` times the residual's derivative at rest: its runs are
sparse products, and its adjoint their transposes. It is the same
`_derivative` given no state:

```python
def linear_propagator(self, duration: float, /) -> LinearOperator:
    return self._lift(self._derivative(duration, None, None))
```

Part A checks them as tutorial 12 checks any backend: `check_operator` on the
linear option and on the derivative at a draw, each in the state's own
metric; `check_derivative` on the propagator; `check_propagator` on the
linear system, whose propagators compose but for what the projection drops
at the meeting time.

**Other operators**: the height, the state's first field as a vector of the
unweighted space, for the observations; the balance, a height's transports
in geostrophic balance, from the space to a sum of two copies of it; and
multiplication by a state, field by field at the space's nodes, for the
ensemble filter's localization. Each is a `from_callables` with its adjoint,
lifted where its domain or codomain is the state.

## 3. The measures

**The initial state.** The height's law is the random-fields app's
coast-following Matérn prior, built by the SPDE method; the wind's, in each
component, that app's extension prior, the field of the whole torus
restricted to the sea, of one variance everywhere. The initial state is
their product pushed through the map that adds the balanced transports:

```python
embed = LinearOperator.from_callables(source, self.base, apply, adjoint=adjoint)
lifted = LinearOperator.from_formal_adjoint(source, self.state, embed)
product = GaussianMeasure.from_product([height, wind, wind], domain=source)
return product.push_forward(lifted)
```

The push-forward is a measure on the state space because the balance costs
one derivative and the height's prior is smooth enough to pay it
(`ν = 5/2 > 9/4`).

**The process error** is the wind's fresh part over an interval: a measure
at rest but for the wind, its draw `sqrt(1 - a^2)` times the wind's law in
each component, so that the wind's law is stationary from one interval to
the next:

```python
def process_error(self, wind: GaussianMeasure, duration: float, /) -> GaussianMeasure:
    fresh = math.sqrt(1.0 - self.decay(duration) ** 2)
    return fresh * self.rest_measure(wind)
```

**The localization's correlation** is the covariance of a measure on the
space, the extension prior of the localization's length, divided by its
pointwise variance as discretized, measured offshore (the prior's variance
is one in the plane and the mesh's discretization moves it by a few per
cent),
copied into every field, `J C J*`, so that it tapers the covariances
between fields as it does those within one. It is given to `Localization`
as an operator built on the prior's covariance, which the backend applies in
one pass, rather than as the push-forward measure, whose covariance would be
applied through the prior's factor and its adjoint, at twice the cost.

## 4. The problem

The record is one `AssimilationProblem` (`src/observing.py`): the system, an
autonomous one whose propagator depends on the elapsed time, the list of
observations, and the process error.

```python
system = (
    LinearAutonomousSystem(water.state, propagator=water.linear_propagator)
    if linear
    else AutonomousSystem(water.state, propagator=water.propagator)
)
problem = AssimilationProblem(system, observations, process_error=process_error)
```

Each observation is a point evaluation of the height composed with the
height's projection, the gauges' and the passing tracks' joined by
`LinearForwardProblem.from_direct_sum`, each with its isotropic noise on its
own Euclidean data space, and each carrying a `CholeskySolver`: its data are
few enough to factorize once. The truth is `problem.simulate(prior, rng=...)`,
its draws taken in time order, so that a shorter record begins with the
draws of a longer one.

## 5. The estimators

**The ensemble Kalman filter** needs the model forward only. Its members are
propagated by the nonlinear model's propagator, on threads, and no
derivative is asked for. In both forms, with multiplicative inflation
(`ensemble.py`):

```python
result = EnsembleKalmanFilter(
    problem,
    s.initial,
    form=form,
    size=scale.members,
    inflation=scale.inflation,
    localization=localization if form == "stochastic" else None,
    rng=part_rng(scale.seed, "b"),
    n_jobs=scale.n_jobs,
)(truth.data)
```

With perturbed observations the forecast covariance is tapered by a
`Localization` of the correlation above and the state's multiplication:

```python
Localization(
    s.water.copies((1.0 / variance) * correlation.measure.covariance),
    multiplication=s.water.multiplication,
)
```

Both are built in `src/filtering.py`, which part B and the filter's
animation share.

The square-root form takes no taper: it recombines the members' anomalies,
which span fewer directions than a tapered covariance has, and the library
refuses the pair.

**The Kalman filters the same operators serve.** The state space, the
propagators with their derivatives and adjoints, the measures and the
problem are what the package's other filters take, and part A checks each
of them; the app's runs leave them out for their cost, which at this size is
the point. `KalmanFilter` on the linear option (`record(..., linear=True)`)
with `ExactCovariance()` gives the exact answer, the smoother and the
weak-constraint batch posterior (`problem.batch_problem`,
`problem.batch_prior`, `problem.trajectory_operator`) agree with it to
rounding, and its cost doubles with each analysis; with
`LowRankCovariance.free_forecast(rank=...)` the covariance held is never
below the exact one and its cost grows with the analyses behind it.
`ExtendedKalmanFilter` on the nonlinear problem runs the tangent and the
adjoint over every interval behind each application of its forecast
covariance. Each is affordable for a few analyses and not over the window.

**The filter stepped.** Part B and `animate_filter.py` run the filter
through its stepwise interface, which keeps the initial ensemble, and which
leaves what was assimilated in hand when a forecast fails:

```python
state = ensemble_filter(scale, s, problem, form, taper).start()
initial = state.measure                  # the initial ensemble
for data in truth.data:
    state.analyze(data)                  # forecast, then analysis
result = state.result()                  # forecasts and analyses, in time
```

`assimilate` in `src/filtering.py` is that loop, stopping where a member's
run leaves the model's range in a forecast: the run raises the extension's
`ModelBreak`, a `RuntimeError` thrown where the depth is not positive at a
point of a rule or a number is not finite, at any stage and at the run's
end, and its message is returned beside the result. A failed forecast
leaves the state at its last analysis.

**The filter animated.** The same seed gives the same run as part B's.
The library's outputs are laws at the observation times, not trajectories;
the animation makes the trajectories between them itself, running each
member of the initial ensemble and of every analysis through the interval
after it, the DG field carried whole and projected for each frame only,
with the wind decaying over each piece as over the interval (`run_through`
in `src/movie.py`).
Each member's run so ends at the propagator's value, and the forecast's
members are those values with the wind's kicks, which leave the height
alone, inflated: the script checks the means agree to rounding and the
spreads stand in the ratio of the inflation. The truth is run the same way
from `truth.initial_state` and `truth.states`.

## 6. Threads

The library's loops of independent applications take `n_jobs`, and the
app's scripts run them under joblib's threading backend with BLAS and OpenMP
held to one thread inside them (`on_threads()` in `miniapps/sea/common.py`):
the extension's objects cannot be pickled for processes. Both halves of the
filter gain. The forecast's members run the model at once: every run
releases the GIL and takes an evaluator of its own from a pool, so runs on
threads are the serial runs bit for bit. The analysis forms its columns of
the tapered covariance at once: the space's Gram products and Riesz maps
and the taper's correlation release the GIL for their solves, each leasing
its work vectors from a pool, again bit for bit as one at a time; a field
is read and written only with the GIL held, and a write that lands while
another thread solves from the same field makes that solve start again.
The solves are sparse and bound by memory bandwidth, and gain less from
threads than the model's runs do. Where a member's run raises, the
library's map starts no member after it, waits for the runs already going
and raises the first member's error, in the members' order: no run is left
going behind the script, and the error is the same whatever the timing.

What the analysis applies is the taper's correlation alone. The vectors it
is applied to are representers of point values, held as their loads, so
the multiplications' adjoints, the copy's adjoint and the correlation itself
read loads and no Gram product or Riesz map is solved for; the analysis
applies the correlation `N m` times, `N` members and `m` data, through the
columns of the tapered covariance the library forms once for the
innovation's matrix and reuses for every member.

## 7. What a reader would change

- **Another model**: the C++ evaluation and its derivatives are behind four
  calls, `run`, `tangent_run`, `adjoint_run` and the linear option's runs;
  the operators of section 2 would take any model that provides them on the
  same fields.
- **Another space for the fields**: the state is a direct sum of copies of
  one space; any `HilbertSpace` with values, loads and their inverses would
  do, and one with coordinates would open the library's dense routes and
  the localization's `multiplication="componentwise"`.
- **A Kalman filter**: section 5 says how, and what it costs here.
