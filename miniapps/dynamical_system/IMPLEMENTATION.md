# Parameters of a dynamical system: how it uses the library

The [README](README.md) says what the app asks and what it finds. This
document walks through how it is built on `pygeoinf`: an integrator wrapped
as an operator with two derivatives, the spaces a trajectory and a forcing
live in, the instruments, the priors, the estimators, and the checks. It
assumes the tutorials under `tutorials/`, cited by number. Tutorial 15 is
the same kind of problem with nothing between the parameters and the
readings but the integration, and is the place to start; this app adds
what a larger problem needs, the adjoint equation, functions of time and a
forcing. Code is quoted from the app's own files.

## 1. The forward operator as a composition

The forward operator is four operators composed with `@`, each with one
job, and the library composes their values, derivatives and second
derivatives by the chain rule. From `build` in `src/problem.py`:

```python
coordinates = parameter_map.operator()
forward = seen(by_sensitivity) @ coordinates
forward_by_adjoint = seen(by_adjoint) @ coordinates
front = BlockDiagonalOperator(
    [coordinates, forcing_space.lift(to_table(space), axis=1)],
    codomain=forced.domain,
)
forced_forward = seen(forced) @ front
```

`seen(solution)` is the instrument after the lift after the solution
operator, `observe @ lift @ solution` for a linear instrument. The two
unforced operators differ only in how the solution operator's derivative
acts (section 2). With a forcing the model is a pair, the parameters'
coordinates and the forcing as a function of time, and `front` maps the
pair block by block to what the solution operator takes, the parameters
and the forcing's table of values. `BlockDiagonalOperator` carries each
block's second derivative beside the other's, so the exact Hessian reaches
through `front` as it does through `coordinates`.

Nothing in the solution operator, the lift or the instruments knows which
system it is. The pendulum enters through one function, its rule, given to
`DynamicalSystem` in `src/pendulum.py`; a new system is a new rule.

## 2. The solution operator: an integrator with two derivatives

`solution_operator` in `src/trajectory.py` turns a `Solver`, a system with
its initial state, mesh in time and integrator, into an operator. Its
domain is the parameters, a Euclidean space, or with a forcing a direct sum
of that and the forcing's table; its codomain is the state's table, a
component by node array:

```python
nodes = EuclideanSpace(grid.nodes.size)
parameters = EuclideanSpace(system.parameter_dim)
codomain = TensorProduct([EuclideanSpace(system.state_dim), nodes])
domain: HilbertSpace = parameters
if forced:
    forcing = TensorProduct([EuclideanSpace(system.forcing_dim), nodes])
    domain = DirectSum([parameters, forcing], labels=["parameters", "forcing"])
```

A table is a vector of the tensor product of two Euclidean spaces, so under
the plain dot product: the solution operator deals in numbers, and the
lift (section 3) gives them their meaning as functions of time.

The operator is `Operator.from_callables` with three callables, as
tutorial 9 builds one:

```python
return Operator.from_callables(
    domain,
    codomain,
    value,
    linearize=linearize,
    second_derivative=second_derivative,
)
```

- **`value`** integrates the state and samples it at the nodes.
- **`linearize`** returns a `Linearization`, the value and the derivative
  at a model together. The derivative is matrix-free,
  `LinearOperator.from_callables(domain, codomain, apply, adjoint=apply_adjoint)`,
  by one of two routes. On the adjoint route each application integrates
  the linearized equation forwards and each application of the adjoint
  integrates the adjoint equation backwards, stepping up by the weight at
  each node it passes; a gradient costs one backward integration whatever
  the number of unknowns, which is what makes a forcing of a thousand
  components affordable. On the sensitivity route the whole Jacobian in
  the parameters is integrated once at the model, after which both
  applications are products with it; this is cheaper while the parameters
  are few, and is the route of tutorial 15.
- **`second_derivative(model, change)`** returns the linear operator
  `F''(m)[change, ·]` with its adjoint, by a second tangent forwards and a
  second adjoint backwards. It is what the MAP estimator's exact Hessian
  and the exact-Hessian Laplace approximation take their curvature from.

The state at the last model is kept, so a value, a derivative and a second
derivative at the same model share one integration of the state. Each
`Solver` counts its integrations by kind in `solver.solves`, which the
parts print.

Two settings of the solver matter to the library's side. The derivative is
that of the differential equation, not of the integrator's arithmetic, so
the adjoint identity holds to the integrator's tolerance and no better:
part A measures `2e-8` on the adjoint route against `5e-15` on the
sensitivity route, whose adjoint is a transpose. And with a forcing the
integrator's step is capped at the nodes' spacing (`max_step=`), since a
forcing given at the nodes is only as smooth as its interpolant.

## 3. The spaces: functions of time

A trajectory is a function of time for each state component, and a forcing
one for each forced component. The functions of time are
`pygeoinf.interval.Sobolev` (tutorial 11), built in `src/spaces.py` with
every mode of its spectral-element mesh kept:

```python
def build(modes: int) -> interval.Sobolev:
    return interval.Sobolev(
        modes,
        order,
        time_scale,
        lower=0.0,
        upper=float(duration),
        element_length=float(element_length),
    )

return build(build(1).nodes.size)
```

Keeping every mode makes the space all the mesh can hold, so a function is
known by its values at the nodes alone: the integrator's table *is* the
trajectory, with nothing fitted and nothing truncated. The order is 1,
above one half, so a value at a time is a bounded functional and a reading
of it a well-posed datum (tutorial 5). The element length sets how sharp a
motion the space holds; part A measures the trajectory between the nodes
against the integrator's own, `1e-5` rad at the full scale.

A trajectory is then a vector of a tensor product, one axis for the
components:

```python
trajectory = TensorProduct([EuclideanSpace(system.state_dim), space])
forcing_space = TensorProduct([EuclideanSpace(system.forcing_dim), space])
lift = by_sensitivity.codomain.lift(from_table(space), axis=1)
```

`from_table` and `to_table` pass between nodal values and a function of the
space, and are the identity on those values. `lift(operator, axis=1)` applies
an operator of one factor along that axis of a tensor product, so `lift`
takes the whole table to a trajectory and `forcing_space.lift(to_table(space),
axis=1)` takes a forcing to its table. Each has its true adjoint in the
space's metric, which is not the plain transpose: a Sobolev inner product
is not the dot product of nodal values (tutorial 3).

## 4. The instruments

An instrument is an observation operator from trajectories to readings,
fixed when built; `src/observation.py` has three.

**Readings at times.** A combination of the components is a contraction of
the trajectory's first axis with a functional, and a reading at times is
the time space's own point evaluation after it:

```python
functional = LinearFunctional.from_derivative_components(components, weights)
return trajectory.contraction(functional, axis=0)
```

```python
return ColumnLinearOperator(
    [
        space.point_evaluation_operator(list(times))
        @ _combination(trajectory, what)
        for what, times in records
    ]
)
```

`ColumnLinearOperator` stacks the records into a direct sum of Euclidean
spaces, one for each, so each record has times of its own and a component
in no record is not seen. The functional is given by its derivative
components, the weights a combination puts on the components.

**Averages over windows** are the same with a Gauss rule's points in each
window and a matrix of its weights after the point evaluation.

**The lower bob's position** is nonlinear in the angles and depends on the
lengths, so it is not an operator on trajectories alone.
`pointwise_observation` makes it an `Operator` on the direct sum of the
states at the reading times and the parameters, with its derivatives by the
complex step as the rule's are, and `with_parameters` feeds it both halves
of one model:

```python
twice = ColumnLinearOperator([LinearOperator.identity(model), parameters])
both = BlockDiagonalOperator(
    [to_states, LinearOperator.identity(parameters.codomain)],
    domain=twice.codomain,
    codomain=observation.domain,
)
return observation @ both @ twice
```

`parameters` is the identity when the model is the parameters, and
`first_of(model)` when the model is the pair with a forcing: a linear
operator reading the first summand of a direct sum, with its adjoint
putting zero in the others.

## 5. The parameter map and the priors

The unknowns are free coordinates, one for each parameter, and the
parameters a function of them, `exp` for a positive one and a logistic
function for one confined to an interval. `ParameterMap.operator()` in
`src/parameters.py` is that map with its two derivatives, both diagonal:

```python
return Operator.from_callables(
    space,
    space,
    self.parameters,
    derivative=lambda u: diagonal(self._each(np.asarray(u, dtype=float), 1)),
    second_derivative=lambda u, du: diagonal(
        self._each(np.asarray(u, dtype=float), 2) * np.asarray(du, dtype=float)
    ),
)
```

An optimizer, a Gaussian approximation and a sampler then all work on a
whole Euclidean space, and a Gaussian prior on the coordinates is a
log-normal prior on the masses and lengths.

**The parameters' prior** is isotropic in the coordinates,
`GaussianMeasure.from_standard_deviation(parameter_map.space, scale.prior_std)`.
An identity covariance is right here and would not be on a function space:
these are four numbers, each with its own spread.

**The forcing's prior** is a Sobolev measure of order 2 on the time space,
trace class there since the order exceeds one half, the same law for each
component and the components independent, built as a measure on the tensor
product from one on each factor:

```python
forcing_prior = GaussianMeasure.from_tensor_product(
    [
        GaussianMeasure.from_standard_deviation(forcing_space.factors[0], 1.0),
        space.sobolev_measure(
            scale.forcing_order,
            amplitude=amplitude,
            length_scale=scale.forcing_time,
        ),
    ],
    domain=forcing_space,
)
```

Its correlation time is the measure's own length scale, 0.3 s, independent
of the space's time scale (tutorial 11). It is calibrated by `amplitude=`
to a median pointwise standard deviation over the interval, from
`space.sobolev_pointwise_variance`, rather than by `pointwise_std=`: a
measure scaled by its amplitude keeps its precision, and the MAP objective
of part D is built from the prior's precision.

**The joint prior** of part D is the product of the two, on the forced
forward operator's domain,
`GaussianMeasure.from_product([prior, problem.forcing_prior], domain=forced.domain)`.

**The noise** is `GaussianMeasure.from_standard_deviation(forward.codomain,
scale.noise_std)` on the readings, a Euclidean space.

## 6. The estimators

Every part builds a `ForwardProblem(forward, error=noise)` and hands it to
an estimator with a prior (tutorials 7 and 9).

**The point** (part B, `point.py`). `MaximumAPosteriori`, with the exact
Hessian or with `gauss_newton=True`; either way the default optimizer is
`NewtonCG` preconditioned by the prior's covariance. The estimator's
derivative in the data at the mode carries the noise to the estimate:

```python
carried = estimator.derivative_at(data, model)
spread = (carried @ problem.noise.covariance @ carried.adjoint).matrix(
    form="components"
)
chi_squared = 2.0 * float(forward_problem.potential(data)(model))
```

The bias is the estimate from the clean readings less the truth, the same
search on `problem.clean`. The misfit along a line is
`forward_problem.potential(data)`, half the chi-squared, evaluated at
points of it.

**The measure** (part C, `bayesian.py`). `LaplaceApproximation.from_problem`
with each Hessian, whose `solve(data)` returns the mode as `result.model` and
the Gaussian as `result.measure`. The chains are run by
`MonteCarloEstimator` with a `Chains` sampler, in `sample` in
`src/sampling.py`:

```python
sampler = Chains(
    move, steps=scale.steps, burn_in=scale.burn_in, chains=scale.chains, rng=rng
)
estimator = MonteCarloEstimator(
    problem,
    prior,
    sampler=sampler,
    reference=reference,
    record=record,
    record_names=list(record_names),
)
posterior = estimator(data, start=start)
```

The reference is the Laplace Gaussian at the mode, `at_mode.reference(data)`,
for `PCN`, `MALA` and `HMC`, and the Laplace approximation itself for
`MALA(local=True)`, which rebuilds the Gaussian at each state. Every move
samples the posterior exactly; the reference only decides how far a step
can go. The chains start from draws of the Laplace Gaussian, since the
posterior is a hundred times narrower than the prior in three directions of
four and chains started from prior draws do not find it. `record` keeps the
coordinates at every step, `posterior.scalars()` returns them by chain, and
`posterior.diagnostics()` gives R-hat and the effective sizes.

**The forcing** (part D, `forcing.py`). The joint Laplace approximation is
low-rank:

```python
laplace = LaplaceApproximation.from_problem(
    joint, joint_prior, gauss_newton=True, rank=space.dim, rng=rng
)
```

The Gauss-Newton curvature of the misfit has no more directions than there
are readings, so the Gaussian is the prior with that many directions
corrected (example 25), exact for that curvature and with no solve behind
its covariance. The parameters' marginal is read by applying the joint
covariance to each coordinate direction paired with a zero forcing,
`covariance((e_k, forcing_space.zero()))[0]`, and the forcing's draws are
taken to tables for the figure by `forcing_space.lift(to_table(space),
axis=1)`. The chains are `sample` again, on the joint problem, recording the
parameters' part of each state through `first_of`.

## 7. The checks

Part A checks every piece with `pygeoinf.testing` before anything is
inferred (tutorial 12's ladder):

- `check_operator` on the exact operators, `from_table`, `to_table`, the
  lift and the instrument, for the adjoint identity to rounding;
- `check_derivative` on the forward operator by each route, against finite
  differences, and `check_operator` on its derivative at the truth, for the
  adjoint against the derivative;
- the same on the forced forward operator, with `measure=prior`, the joint
  prior: the checks draw their points and directions from it, smooth
  forcings, rather than white noise, which on a function space is no
  forcing the problem could meet;
- `check_second_derivative`, the second derivative against differences of
  the first, and `check_operator` on it for its adjoint.

`tests/test_miniapp_dynamical_system.py` repeats the checks on a small
problem, with each instrument, and the second derivative of the
`BlockDiagonalOperator` front is tested in the library's own
`tests/test_direct_sum.py`.

## 8. What a reader would change

- **The system**: a rule `f(x, p)` written with NumPy's elementary
  functions so that the complex step can differentiate it, given to
  `DynamicalSystem(rule, state_dim, parameter_dim, forcing_matrix=...)`.
  Nothing else in `src/trajectory.py` changes. A stiff system wants an
  implicit `method=` on the `Solver`.
- **The constraints**: the list given to `ParameterMap` in `build`, one of
  `"positive"`, `"free"` or a `(lower, upper)` pair for each parameter.
- **The instrument**: `--instrument`, `--observed`, `--n-times` and
  `--window` choose among the three; a new one is a linear operator on
  trajectories, or a pointwise function of the state and the parameters
  through `pointwise_observation`.
- **The forcing's prior**: `--forcing-std`, `--forcing-time` and
  `--forcing-order`, or another measure on the time space in its place.
- **The derivative's route**: the sensitivity route while the unknowns are
  a few parameters, the adjoint route once there are many, as with a
  forcing.
- **The sampler**: `--sampler`, `--sampler-step`, `--sampler-length` and
  `--sampler-adapt`, as the README describes.
