# A wave speed by assimilation, and as an inverse problem: how it uses the library

The [README](README.md) says what the app shows. This document walks
through how it is built on `pygeoinf`: a state of three fields on the
library's circle space; a leapfrog model whose propagators are library
operators with derivatives and adjoints; the priors as library measures;
one assimilation problem, answered by the package's filters; and the same
record as one nonlinear forward problem, answered by the library's MAP,
Laplace approximation and samplers. It assumes the tutorials under
`tutorials/`, cited by number: 15 for a batch problem of a dynamical
system, 16 and 17 for the assimilation package. NumPy only.

## 1. The state space

The data are values of the displacement at points, bounded on a Sobolev
space of order above a half; the energy space `H^1` is the natural one.
The velocity is in `L^2`, the log wave speed in `H^s` with `s > 1/2` so that
the speed is continuous. All three are the library's circle on one grid, so
a vector of each is the array of its grid values, and they are joined as a
labeled direct sum (`src/experiment.py`):

```python
DirectSum(
    [
        circle.Sobolev(points, 1.0, floor, length=1.0),
        circle.Lebesgue(points, length=1.0),
        circle.Sobolev(points, scale.speed_space_order, floor, length=1.0),
    ],
    labels=("displacement", "velocity", "log_speed"),
)
```

Each Sobolev space has a short length scale of its own, `floor`: a floor on
roughness, kept below every length the priors carry.

## 2. The priors

Each prior is a measure on its summand in that summand's own metric. The
log speed's and the initial displacement's are Sobolev measures set by
where their correlation falls to 1/e, measured from the covariance; the
nominal length in the spectrum is solved for (`matched_spectrum`), since
its relation to the correlation depends on the smoothness and on the
metric. For the displacement (`src/experiment.py`):

```python
spectrum = matched_spectrum(
    displacement_space, scale.wave_smoothness, scale.wave_correlation
)
displacement = displacement_space.invariant_measure(spectrum)
```

where `matched_spectrum` normalizes `space.sobolev_symbol(-order, length)`
to unit pointwise variance with `space.pointwise_variance`.

The initial velocity's spectrum is the displacement's field spectrum times
the Laplacian's eigenvalues, which puts the kinetic energy equal to the
potential mode by mode at `c = 1`; its constant mode, which equipartition
leaves without variance, takes the slowest wave's, so that the joint prior
has a precision, which the Laplace approximation needs. The three are
independent, `product([displacement, velocity, speed], labels=LABELS)`, a
Gaussian on the direct sum. Part A draws each prior and compares the
correlation measured from draws with the exact one.

## 3. The model

`B(a) u = -(a u_x)_x` is the library's
`PeriodicBox.diffusion_operator(a)`. The stepper applies it in the same
direct form without building the operator, a Fourier derivative, a grid
product and the library's term on the Nyquist cosine
(`Leapfrog.coefficient_action`); part A checks the two agree to rounding.
The operator is linear in its coefficient, so the tangent's change of the
force, `B(a) du + B(da) u`, is one divergence, and the coefficient's
transpose is the grid product `u_x w_x` plus the Nyquist term.

The augmented system's propagator over a whole number of steps is an
`Operator` whose `_linearize` runs the steps keeping the displacements,
and returns the tangent and the discrete adjoint, both written on the grid,
where the `L2` inner product is the grid's dot product times the cell. The
adjoint in the state's mixed metric is then the library's
(`src/model.py`):

```python
formal = LinearOperator.from_callables(self._base, self._base, tangent, adjoint=adjoint)
derivative = LinearOperator.from_formal_adjoint(self.domain, self.codomain, formal)
return Linearization(x, value, derivative)
```

`self._base` is the direct sum of the three `L2` circles (or of two and a
one-dimensional Euclidean space, for one speed);
`from_formal_adjoint` supplies the Gram factors of `H^1`, `L^2` and `H^s`.
`WaveSpeedSystem` is an `AutonomousSystem` whose `propagator(t, s)` reads
the elapsed time as a whole number of steps, so that the propagators
compose exactly; `testing.check_propagator`, `check_derivative` and
`check_operator`, with the prior as their measure, check them in part A.

A speed above the one the step is stable at raises `SpeedTooHigh`, a
subclass of the library's `EvaluationError`: an optimizer's line search
treats the point as a step too far and retreats, a sampler rejects the
proposal, and the app's filter loops stop there.

## 4. The observations and the problem

The six receivers read the displacement through the circle's
`point_evaluation_operator`, composed with the state's projection and
assembled into a six-row matrix, so that a dense covariance meets a matrix
product at every analysis. Each observation carries a `CholeskySolver()`
for its six-by-six data-space system:

```python
reading = LinearForwardProblem(receivers, error=error)
...
return receivers, [(t, reading, CholeskySolver()) for t in times]
```

and `setup` joins them, `AssimilationProblem(system, record)`.

## 5. Part B: one speed, and its posterior

For one speed the log speed summand is `EuclideanSpace(1)` and the same
`WaveSpeedSystem` takes it. Given the speed the problem is linear in
`(u, v)`: `FixedSpeedSystem` is a `LinearAutonomousSystem` whose propagator
is the same steps at that speed, the transposed steps its formal adjoint,
assembled into a matrix once for the interval:

```python
formal = LinearOperator.from_callables(base, base, value, adjoint=adjoint)
return LinearOperator.from_formal_adjoint(space, space, formal).assembled()
```

`KalmanFilter(problem, prior, covariance=DenseCovariance(), evidence=True)`
then gives `p(data | s)` and, through `log_evidence_increments`, the
evidence of the data up to every analysis; the posterior on a grid of
speeds is the prior times that, normalized by the trapezoidal rule. The
grid is refined with `parallel_map` over speeds, and for an earlier
analysis's posterior with speeds run over the record up to it only.

The augmented filters run through their `start()` state, one `analyze` an
analysis, so that a run refused by `SpeedTooHigh` keeps what it made.

## 6. Part C: the record as one inverse problem

The library's `problem.batch_problem(constraint="strong")` composes the
record's forward map interval by interval, each interval's adjoint lifted
to the state's metric on its own. `RecordOperator` is the same map run over
the window in one sweep: the displacement read by the six-row matrix at
every analysis, the tangent reading the same way, and one backward sweep
with each analysis's weights injected as it passes, lifted once. It agrees
with the library's to rounding at half the cost of a gradient, and keeps the
library's data space and error:

```python
composed = experiment.problem.batch_problem(constraint="strong")
forward = record_operator(experiment, composed.data_space, experiment.times.size)
return ForwardProblem(forward, error=composed.error_measure)
```

The MAP is `LaplaceApproximation.from_problem` with the Gauss-Newton
curvature and Newton's method with conjugate gradients preconditioned by
the prior's covariance, which turns the inner system into the identity plus
the data's low-rank part:

```python
optimizer = NewtonCG(
    max_iterations=scale.map_iterations,
    max_cg_iterations=scale.map_cg_iterations,
    ftol=scale.map_ftol,
    preconditioner=prior.covariance,
)
laplace = LaplaceApproximation.from_problem(
    problem, prior, optimizer=optimizer, gauss_newton=True,
    rank=scale.laplace_rank, rng=rng, n_jobs=scale.n_jobs,
)
```

`rank=` gives the low-rank Laplace Gaussian, whose `eigenvalues` say where
it was cut. `laplace.reference(data, at=mode)` is that Gaussian as a
sampler's reference, and the chains are
`MonteCarloEstimator(problem, prior, sampler=Chains(HMC(...), ...), reference=..., record=...)`,
one process a chain, recording the log speed and the initial displacement
at the grid's points; `diagnostics()` gives each record's effective sample
size and R-hat. The MAP and the Laplace standard deviations are saved under
`results/` for parts D and E (`src/reference.py`).

## 7. Parts D and E: the filters against the batch answer

Part D runs `EnsembleKalmanFilter` in both forms and
`ExtendedKalmanFilter(..., covariance=DenseCovariance())` on the field. The
random walk of the speed is the problem's process error, the speed prior
scaled and carried onto the state's `log_speed` summand:

```python
put = space.inclusion("log_speed")

def over(t: float, s: float) -> Any:
    factor = scale.walk_std * np.sqrt(t - s) / scale.speed_std
    return (factor * put) @ experiment.speed_prior
```

One run has an ensemble several times the state's dimension, which shows
how much of the other runs' collapse is the sampling error of a small
ensemble. The library's inflation is one factor on the whole state;
inflating the speed's anomalies alone is done between analyses, each analysis a filter
of its own over one observation, started from the last one's members, an
`EnsembleMeasure`, with their speed's anomalies widened.

Part E groups the readings: an analysis every `L` is one observation whose
forward map is a `RecordOperator` over the stretch, from the state at its
start, with the product of the stretch's errors:

```python
errors = product([error] * count)
ForwardProblem(record_operator(experiment, errors.domain, count), error=errors)
```

The ensemble filter's analysis of a nonlinear observation runs the members
through it. The ensemble smoother is one such observation at the start
time, the whole record; multiple data assimilation repeats its analysis,
each time from the members the last one left, with the errors' variances
multiplied by the number of repeats.

## 8. Files

| file | what it is |
|---|---|
| `model.py`, `one_speed.py`, `batch.py`, `sequential.py`, `cadence.py`, `run_all.py` | parts A to E, and all in order |
| `src/scale.py` | the scale and its presets |
| `src/model.py` | the stepper, its tangent and adjoint, the systems, the record operator |
| `src/experiment.py` | the spaces, the priors, the receivers, the problem, the one-speed experiment and the batch problem |
| `src/reference.py` | the truth the parts share, and part C's answer kept for D and E |
| `src/common.py` | the command line, where a run writes, saving figures |
