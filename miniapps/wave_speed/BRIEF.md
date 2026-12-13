# Mini-app: a wave speed by assimilation, and as an inverse problem

The plan for `miniapps/wave_speed/`. One problem, two families of answers
side by side, neither argued for: the sequential (filters on an augmented
state) and the batch (a nonlinear inverse problem), over one set of physics
and operators.

## 1. The app

A 1-D scalar wave equation on a circle whose wave speed is unknown:

```
u_tt = (c(x)^2 u_x)_x
```

no damping and no forcing. The wave speed is made part of the state with
trivial dynamics, `theta(t) = theta(s)` with `theta = log c`: **state
augmentation**. The forecast builds a covariance between `theta` and the
observed `u`, and each analysis moves `theta` through it. The equation is
linear in `u` but the augmented problem is not: it is bilinear in `(c, u)`,
and through travel times strongly nonlinear in `c`.

What it shows:

- the cross-covariance mechanism by which unobserved parameters are learned;
- the sequential and the batch answers to one problem: `theta` has no
  dynamics, so its filtering marginal at the end of the window is the batch
  posterior's, and the gap between a filter's final `theta` and the batch
  posterior is that filter's approximation error;
- the cadence of analyses against the nonlinearity: small frequent updates
  keep each linearization valid, one large update from a broad prior may
  lock onto the wrong cycle;
- the collapse of the parameter ensemble, whose spread nothing renews, and
  its remedies;
- the same problem as a nonlinear inverse problem: the MAP, the Laplace
  approximation, sampling.

A toy in one dimension: small enough to run every method and to compare each
against a reference, not a real application.

## 2. Rules for the work

- Work on `develop`, uncommitted; David makes every commit. Suggest commit
  messages at stage ends.
- Mini-apps are for playing with methods, not production: state a limit
  once, no unasked tuning runs, diagnose at small scale before large.
- Priors and noise on function spaces are trace class; no identity
  covariance on a function space. The spaces come from the forward model
  and the data; the priors are measures on them, characterized by their
  measured correlation functions and draws.
- `MPLBACKEND=Agg` always. Figures saved as each step is built, to the
  app's git-ignored `results/`, their paths given to David.
- No dates, names or development history in any tracked file.
- `ruff format` and `ruff check` on every Python file written.
- Every setting is a scale option, with a command-line option of its own
  name, as in the other apps.
- Each stage: build, an independent break-it review, fix.
- Library code self-contained in its docstrings, American spelling, no
  decision citations.

## 3. The equation and its discretization

- **The state** `(u, v, theta)`, `v = u_t`, `theta = log c`, each a vector of
  the library's circle space (`pygeoinf.symmetric_space.circle`) on one
  grid: vectors are grid values, components orthonormal Fourier
  coefficients. The solver works on the space's own vectors, so the Gram and
  Riesz maps, the Matérn measures and point evaluation are exact, and
  nothing is projected between a numerical grid and the space.
- **The operator** `B(a) u = -(a u_x)_x`, `a = c^2 = exp(2 theta)`, from the
  library (section 6): on the circle the direct form `D^T diag(a) D` with
  `D` the Fourier derivative, symmetric and semidefinite, so the
  semi-discrete energy `(|v|^2 + <u, B(a) u>) / 2` is conserved. Products on
  the grid; aliasing costs accuracy only, and a twin experiment has no
  model error from it.
- **Time stepping** by Störmer-Verlet (leapfrog): explicit, second order,
  symplectic and reversible, the energy bounded with no drift:

  ```
  v <- v - dt/2 B(a) u;   u <- u + dt v;   v <- v - dt/2 B(a) u
  ```

- **A fixed step**, from leapfrog's stability bound `dt <= 2 / sqrt(lambda_max)`
  for a wave speed well above the prior's range (a bound `c_max`, a scale
  option, about 2, more than four prior standard deviations of `theta`),
  with a margin. The forward map is then smooth in `c`, as the extended
  filter and the batch MAP need; a run whose `c` exceeds the bound is
  refused, not run unstably.
- **Tangent and adjoint** by hand: the tangent in `(u, v, theta)`, with
  `delta B = B(2 a delta theta)` (the operator is linear in its
  coefficient); the discrete adjoint by the steps transposed in reverse.
  The trajectory is small enough to keep whole (no checkpoints).
- NumPy only. No C++, no MFEM.

## 4. The spaces and the priors

- A circle of circumference 1, mean wave speed 1: a circuit takes a unit of
  time.
- `u` in `H^1`, the energy space, where point values are bounded; `v` in
  `L^2`; `theta` in `H^s` with `s > 1/2`, so that `c` is continuous and can
  be read at points. Each space with a short length scale of its own, a
  floor on roughness.
- **The coefficient's prior**: a Matérn measure on `theta`, mean 0
  (`c = 1`), standard deviation about 0.15, length about a tenth of the
  circle, smoothness about 2.
- **The initial state's prior**: independent Matérn measures on `u_0` and
  `v_0`, lengths a few hundredths of the circle at full (a scale option,
  longer at quick so that 64 points resolve the wavelets), `v_0` scaled for
  equipartition, the kinetic and the potential energy equal in expectation.
  Wavelets short against the circuit make a 15% speed error skip a cycle
  within a circuit; the length tunes that.
- **The truth** is a draw of the joint prior: a twin experiment.

## 5. The observations and the problem

- Six fixed receivers at irregular positions reading `u` (point evaluation
  on the `u` summand); noise isotropic on the data space, about 5% of `u`'s
  prior standard deviation at a point.
- An analysis every 0.02 (fifty a circuit), all six read at each. A
  window of two circuits, 100 analyses.
- **One `AssimilationProblem`** on the direct sum `(u, v, theta)`, its
  system autonomous, the propagator `(u, v, theta) -> (Phi_theta(u, v),
  theta)` an `Operator` with its derivative. It gives the sequential
  filters, and through its strong-constraint batch problem the joint
  nonlinear inverse problem, the unknown the augmented initial state. A
  random walk for `theta` (part D) is the problem's process error on the
  `theta` summand alone.

## 6. The library addition: the elliptic operator

`-div(a grad u)` as a method of every symmetric space,
`diffusion_operator(coefficient)`, beside the variable-coefficient flexure
operator and built in the same way:

- on a box with a derivative operator (`PeriodicBox`, the circle among
  them), the direct form `sum_i D_i^T diag(a) D_i`, exactly symmetric and
  semidefinite; the derivative annihilates the self-conjugate Nyquist
  cosines, so a block `L^(1/2) P a P L^(1/2)` on those few modes keeps a
  constant `a` exactly `a L`;
- elsewhere (the sphere), the identity form
  `(a L u - u L a + L(a u)) / 2` from the positive Laplacian `L` and grid
  products, as `gradient_dot_product` gives `grad f . grad g`: exactly
  symmetric, nearly semidefinite, products aliased on the grid;
- self-adjoint in `L^2`, lifted on a Sobolev space as the flexure operator
  is; linear in `a`, so its derivative in the coefficient is itself with
  `delta a`.

Tests: self-adjointness against a dense matrix with a non-diagonal metric
where the space has one; `a L` for a constant `a`; the two forms against
each other on the circle and a torus for a smooth `a`; semidefiniteness on
a box; on the sphere the smallest eigenvalue at a smooth `a` bounded by a
small multiple of the largest. The stepper and the augmentation stay in the
app, written for any symmetric space, to be lifted into
`pygeoinf.assimilation` beside `DampedWave` once a second use appears.

## 7. The parts

Each a short script, its figures to `results/` (`results/quick/` at the
quick scale).

- **A, the model** (`model.py`). The energy over the window (bounded, no
  drift); leapfrog's dispersion against the exact per-mode solution at a
  constant `c` (each mode's phase error against `(omega dt)^2 / 24`);
  Taylor tests of the propagator's derivative in `u`, `v` and `theta`; the
  adjoints in the state's metric (`testing.check_operator` and
  `check_derivative` with the prior as their measure); the library's
  operator against the direct form. Figures: a draw of `c`, its measured
  correlation function, a wave field in `x`-`t`, the energy.
- **B, one wave speed** (`one_speed.py`). The coefficient restricted to a
  constant: the augmented state `(u, v, s)` with `theta = s` everywhere,
  through the app's own stepper, so that every part runs one
  discretization. Given `s` the problem is linear and Gaussian, so
  `KalmanFilter` with `DenseCovariance` and `evidence=` gives `p(y | s)`
  exactly for the model the filters run; on a grid of `s` with the prior,
  the exact posterior, which may have several modes where wavelets are
  short. Against it: the augmented `EnsembleKalmanFilter` in both forms and
  the augmented `ExtendedKalmanFilter`, their final laws for `s` and their
  running estimates; perhaps the `ParticleFilter`, whose weights collapse
  for the state's dimension, not the parameter's.
- **C, the field as a nonlinear inverse problem** (`batch.py`). The
  strong-constraint batch problem: the MAP (`Minimization`, adjoint
  gradients), then the `LaplaceApproximation` at it (dense at quick, low
  rank at full), then `MonteCarloEstimator` with `Chains(HMC(...))` and
  the Laplace approximation as its `reference=` (section 9). Figures: `c(x)`
  and `u_0` as truth, MAP, Laplace and sampled mean with two standard
  deviations; the sampler's effective sample size and R-hat; the cost of
  each.
- **D, the field sequentially** (`sequential.py`). The augmented
  `EnsembleKalmanFilter` in both forms and the `ExtendedKalmanFilter`
  (`DenseCovariance`); the final `theta` against C's posterior; the running
  error and spread of `theta`. The parameter ensemble's collapse: no
  remedy, inflation on `theta` alone, a small random walk. One run with a
  taper by distance, to show the bias a local taper puts on `theta` here
  (section 8), stated as one line of the results.
- **E, cadence** (`cadence.py`). The EnKF at analysis intervals 0.02, 0.1
  and 0.5; the ensemble smoother, all the data as one observation whose map
  runs the window; an iterated smoother (multiple data assimilation, the
  same data analysed several times with errors inflated so that the
  inflations' reciprocals sum to one), tried in the app first as repeated
  analyses. All against C's posterior.

## 8. The ensemble

- **No localization by distance.** A wave carries the influence of `c(x')`
  to `u(x)` along its path, so the true covariance between `theta(x')` and
  `u(x, t)` is large wherever the wave from `x'` has reached by `t`: a
  taper by distance, right for a smooth field, would cut real correlations
  here.
- 100 members at quick, 200 at full. Both forms.
- **Inflation on `theta` alone** as the collapse remedy (the dynamics renew
  the state's spread; nothing renews `theta`'s), about 1.02 an analysis.
  The filter's `inflation=` is one factor for the whole state: check
  whether a summand's own is reachable; if not, a small library addition,
  kept in the app if it cleanly can be.

## 9. The sampler

HMC on the joint unknown `(u_0, v_0, theta)` with the Laplace approximation
at the MAP as its reference: the posterior is far narrower than the prior
(600 data at 5% noise), so a prior reference would barely move, while the
Laplace reference already has the posterior's local shape; the Metropolis
correction keeps it exact whatever the step. Adjoint gradients. Chains as
processes (pure NumPy pickles). A mixture reference over several MAPs, or
SMC along the tempering path from the prior, kept as options for several
modes, used only if part B shows the field case has them.

## 10. Scales and costs

| | quick | full |
|---|---|---|
| grid points | 64 | 128 |
| augmented state | 192 | 384 |
| ensemble members | 100 | 200 |
| chains, samples each | 4, 500 | 4, 1000 |
| initial state's length | longer, resolved on 64 points | a few hundredths |

The window (two circuits) and the cadence (0.02) are the same at both. The
app is small on purpose: every method runs at both scales, the ones that
hold a dense covariance included, each part in minutes. The cost that sets
the scale is part B's reference, a Kalman filter with a dense covariance
over the record for each of some hundred and seventy speeds.

## 11. Layout

```
miniapps/wave_speed/
  BRIEF.md  README.md  IMPLEMENTATION.md
  model.py  one_speed.py  batch.py  sequential.py  cadence.py  run_all.py
  src/__init__.py
  src/scale.py        the scale and its presets
  src/model.py        the stepper, its tangent and adjoint, the augmented
                      propagator as an Operator with its derivative
  src/experiment.py   the spaces, the priors, the receivers, the truth and
                      the AssimilationProblem
tests/test_miniapp_wave_speed.py   slow: every part at a scale below quick
```

The library's operator and its tests go with the symmetric spaces
(`pygeoinf/symmetric_space/base.py`, `fourier.py`) and their test files.

## 12. Order of work

1. **The library operator** (section 6), its tests and docstrings. Review.
2. **The model and part A**: `src/scale.py`, `src/model.py`,
   `src/experiment.py`, `model.py`; costs measured at quick and full.
   Review.
3. **Part B.** Review.
4. **Part C.** First measure how the batch problem's derivative is applied
   through the library's composition over 200 intervals; if it recomputes
   the trajectory per interval, the app supplies the window's forward map
   with one adjoint run of its own. Review.
5. **Parts D and E**, with the check of a summand's inflation. Review.
6. **The documents**: README (results shown and what they mean, no
   development narrative), IMPLEMENTATION (library usage), the mini-apps
   README's row; `run_all.py` and the test; the quick run, then the full
   run.

## 13. Out of scope

- Two coefficient fields (density and stiffness, with their
  identifiability): noted, not a part.
- Set methods: the set-membership filter is for linear problems.
- A study of localization; tuning sweeps of the ensemble's size, its
  inflation or the cadence beyond part E's three.
- Real data, sources, damping.
