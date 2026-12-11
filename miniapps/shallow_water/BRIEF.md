# Brief: shallow water on the coastal sea, and the filters for it

The plan for `miniapps/shallow_water/` and for the shared code in
`miniapps/sea/` it builds on, agreed before any code and kept current as the
app is built. It is a working document for whoever builds the app; the
app's README and IMPLEMENTATION.md replace it when the app is complete.

## 1. The app

A twin experiment for `pygeoinf.assimilation` on the random-fields app's
map: the channel periodic east to west, two continents and an island.

- **The model.** Nonlinear shallow water on an f-plane, with linear bottom
  friction and a wind stress, over a shelf along every coast; discontinuous
  Galerkin, the residual MFEM's conservation-law integrator's from geometry
  tabulated once, the coasts reflecting walls. Its derivative and the derivative's adjoint are
  computed in C++ too, so that the nonlinear evolution is a nonlinear
  operator with a derivative. The **linear option** is that derivative at
  rest: a damped, rotating wave equation over the shelf.
- **The state.** Sea-surface height, the two transports and the two
  components of the wind stress, each in the random-fields app's space
  `H^{5/4}` of the sea. The DG solution lives inside a propagation only.
- **The measures.** The random-fields app's: the coast-following prior for
  the initial height, its extension prior for the wind.
- **The data.** Tide gauges and altimetry tracks every six hours, as point
  values of the height.
- **The answers.** The ensemble Kalman filter on the nonlinear model,
  localized with perturbed observations and in square-root form with
  inflation alone. The operators the Kalman filters and the extended filter
  need are built and checked (section 11), and the library gains the free
  forecast as a background for a low-rank Kalman filter (section 9), but the
  app does not run them.

What it shows: the ensemble filter needs the model forward only and scales
to a state of this size, where the Kalman filter, exact on the linear
option, is not viable over a real window, every exact Gaussian answer
costing about one run back and forth over the window for each datum. And
that the library does all of it with operators, while the backend may
optimize steps.

## 2. Rules for the work

- Work on `develop` in `~/dev/pygeoinf`, uncommitted. Nothing is committed
  by an agent. Stop at the end of each stage in section 13, run the fast
  suite and the apps' tests, report with numbers and figures, and suggest a
  commit message.
- Mini-apps are for playing with methods, not production: state limits
  once, run no unasked tuning sweeps, diagnose at the quick scale before the
  full one (quick, then one capped middle scale, then full).
- Priors and noise on function spaces are trace class; no identity
  covariance on a function space. Isotropic noise on the Euclidean data
  space is right.
- `MPLBACKEND=Agg` for every run; nothing is shown on screen. Figures are
  saved to the app's git-ignored `results/` at every stage, and their paths
  reported.
- No dates, names, planning or development history in any tracked file:
  docstrings, comments, README, IMPLEMENTATION.md, tests. Docstrings are
  self-contained.
- The library's naming and house rules (`docs/PRINCIPLES.md` section 2):
  American spelling in identifiers, `expectation`, `max_iterations`, `rng`,
  `n_jobs`, `solver`; every public function documented and annotated;
  optional arguments keyword-only.
- The Laplacian is the positive one, `Δ = −div grad`, in every formula.
- Assume nothing of the local machine: MFEM comes from
  `miniapps/install_mfem.py`, extras off by default.
- `ruff format` and `ruff check` on every Python file written, before each
  hand-off.
- If the library gets in the way (a refusal, a missing route, a defect),
  stop and report it. The one library change agreed is section 9's.
- Where a design question arises that this brief does not settle, stop and
  ask.
- Build with `--jobs` and run with `--threads` at about half the cores, and
  say when timings were taken under load.

## 3. Read first

- `miniapps/random_fields/` (README, IMPLEMENTATION.md, BRIEF.md sections 4
  to 8, `src/`) and the shared code in `miniapps/sea/` (its modules,
  `cpp/` and `build.py`). This app reuses the mesh, space, priors, point
  evaluation, coast potential and gauge and track places.
- `pygeoinf.assimilation`: `systems.py` (`DrivenSystem`,
  `AdditiveDrivenSystem`), `problem.py` (`AssimilationProblem`,
  `SimulatedTrajectory`), `kalman.py` (`KalmanFilter`, `KalmanSmoother`),
  `covariance.py` (the three representations and their costs),
  `extended.py` (`ExtendedKalmanFilter`), `ensemble.py`
  (`EnsembleKalmanFilter`, its forms `"stochastic"` and `"square_root"`,
  `Localization`); tutorials 16 and 17.
- `pygeoinf/parallel.py`: the threading backend chosen through
  `joblib.parallel_config`.
- `pygeoinf.testing`: `check_operator`, `check_derivative`,
  `check_propagator`, `check_measure`.
- MFEM (`~/dev/mfem` for reading only): `fem/hyperbolic.hpp` and `.cpp`
  (`FluxFunction`, `NumericalFlux`, `RusanovFlux`,
  `HyperbolicFormIntegrator` with `AssembleElementGrad` and
  `AssembleFaceGrad`), example 18 (DG conservation laws on a periodic
  mesh), and in `mesh/mesh.hpp` the overloads that fill caller-owned
  transformations: `GetElementTransformation(i, T)` and
  `GetFaceElementTransformations(face, FTr, T1, T2)`.

## 4. The shared code in `miniapps/sea/`

All the C++ of the two apps lives in one place, with one build, and the
apps call on it.

- **What it holds.** The random-fields app's C++ (its core, bindings and
  CMake file) and this app's DG sources, under `cpp/`; one binding file,
  one CMake file, one `build.py`, one extension module, built into that
  directory. And the Python that wraps the C++ into library objects: the
  domain and its layouts, the space, the rational functions, the priors,
  the coast potential, the gauge and track places, the map drawing, the
  command-line and figure helpers, and this app's state space and
  propagators.
- **What the apps keep.** Their parts, scales, observations and
  experiments.
- **How it is loaded.** `miniapps/sea/` is not a package of its own. An
  app's package `src` adds it to its own path in its `__init__.py`, so the shared modules are the package's
  too (`src.space`, `src.priors`) and the scripts import them as their own.
  The extension is imported as the top-level module `mfemfields` and stays
  in `sys.modules`: a nanobind extension cannot be initialized twice in one
  process, and the tests forget and re-import the package `src` between
  apps.
- **The move comes first**, before anything of this app (stage 1): the
  random-fields app's quick `run_all` prints the same numbers and writes
  byte-identical figures, and its slow test passes; its documents name the
  files where they are. The tests of the shared code (the map, the space,
  the rational functions, the places, threads) are in
  `tests/test_miniapp_sea.py`; the app's own (the torus through the
  ladder's helpers, the observations, the parts) in
  `tests/test_miniapp_random_fields.py`.
- `install_mfem.py` is unchanged. MFEM is built thread safe.

## 5. The model

**Equations.** With `η` the height of the surface above rest, `q = (hu, hv)`
the transport, `H` the depth at rest and `h = H + η`, in the pre-balanced
form:

```text
∂η/∂t + div q = 0
∂q/∂t + div( q qᵀ/h + g (η²/2 + H η) I ) = g η grad H − f k × q − r q + τ/ρ₀
```

At rest both the flux and the source vanish exactly, whatever the
quadrature and the curved geometry, so a lake at rest stays at rest to
rounding. MFEM's `ShallowWaterFlux` has no seabed and is not used; the flux
is this app's own, with `H(x)` read through the element transformation it
is given. `g = 9.81`, `f = 1e-4` per second, `r` a damping time of three
days, `ρ₀ = 1025` kg m⁻³.

**The shelf.** `H = H_deep − (H_deep − H_coast) ψ`, with `ψ` the
random-fields app's coast potential over its coastal band (`L_c = 150` km),
`H_deep = 200` m and `H_coast = 25` m. By the maximum principle `ψ` lies
between zero and one (on the main map its nodal values run from 0.078 to
one at every refinement), so the depth runs from 25 m at the coast to about
186 m where the sea is widest. The coastal depth stays well above the
largest surge: no wetting and drying.

**The discretization.** A DG space of the random-fields app's order on its
full mesh (sea and land attributes), the state the sea elements' unknowns.
The evaluation loop is this app's own, since MFEM's nonlinear form takes no
marker for interior faces:

- `HyperbolicFormIntegrator` on the sea elements and on the faces between
  two sea elements, the periodic seam included;
- a mirror-state wall on the coast faces (height and along-shore transport
  kept, normal transport reversed): the flux of mass across the coast is
  zero exactly, and the energy can only fall;
- the sources on the sea elements;
- the DG mass matrix inverted element by element (curved elements:
  dense element blocks, factored once).

**The numerical flux** is this app's own Rusanov flux, with an exact
derivative, the larger wave speed's included. MFEM 4.10's face gradient is
not the residual's: `HyperbolicFormIntegrator::AssembleFaceGrad` adds the
second side's block with the first side's sign (`fem/hyperbolic.cpp`, the
trial-side-2 weight), for every numerical flux; and `RusanovFlux::Grad`
leaves out the ½ that `Eval` puts on the flux Jacobian and holds the wave
speed fixed. A Taylor test of MFEM's gradient falls only in proportion to
the step. This app's `Grad` returns the second side's derivative negated,
so that MFEM's assembly gives the residual's derivative (second order in
the Taylor test, at the walls too); the walls use the derivative itself.
The tests keep MFEM's own gradient first order on record.

**Time stepping.** The three-stage strong-stability-preserving Runge-Kutta
method, written out so that the tangent and the adjoint follow the same
stages. A fixed step, a whole number of them to an hour, from the stability
limit of the deepest water with a margin of 5 m in height and 2 m/s in
speed, at a CFL number of 0.5.

**The linear option** is the derivative of the right-hand side at rest,
assembled once as a sparse matrix through the integrators' gradients; at
rest the Rusanov speed is `√(gH)`, independent of the state, so that matrix
is the linear DG operator exactly. One flux class serves both models.

**The tangent and the adjoint.** The tangent linear model of a run follows
its stages with the derivative at each stage's state; the adjoint is the
same steps transposed, in reverse order: the discrete adjoint, with no
reverse code derived by hand. For the nonlinear model the states are
checkpointed: the state every `√N`-th of an interval's `N` steps, each
segment recomputed going back, about `2√N` states held and one extra
forward run for each adjoint application. The linear option needs none.

## 6. The state space and the propagator

**The space.** The direct sum of five copies of the random-fields app's
`H^{5/4}` of the sea, for `η`, `hu`, `hv`, `τ_x`, `τ_y`. The space comes
from the observations: point values need an order above one, and the
linear dynamics keep a field in it. The copies are weighted so that the
units agree, `η` by `g` and the transports by `1/H_deep` as the energy of
small waves would, and the wind by a weight of its own; stage 3 settles the
weights and IMPLEMENTATION.md states them.

**The propagator over an interval**, for the height and transports:

1. copy into DG (exact: the random-fields app's continuous functions are DG
   functions of the same order on the same elements);
2. run the DG scheme over the interval, with the wind held at the state's
   wind;
3. project back by the `L²` projection onto the random-fields app's
   elements, one mass solve a field, which keeps `∫ η` exactly. The jumps of
   the DG solution between elements are dropped at each analysis time; for
   resolved waves they are of the size of the discretization error.

**The wind** decays through a run as `exp(−t / T_w)`, `T_w` a day, and is
renewed at the end of each interval, `τ_{k+1} = a τ_k + √(1 − a²) ξ_k` with
`a = exp(−Δt / T_w)` and `ξ_k` a draw of the wind's law: the process error,
added to the state. Both models are then autonomous systems with an
additive process error, and two propagators one after the other are one,
but for what the projection drops between them.

**Adjoints in the space's metric.** In coefficients the adjoint of an
operator is `G⁻¹ Pᵀ G`, with `G` the space's Gram product and `G⁻¹` its
Riesz map, each a rational function of multigrid solves. The library
composes them; in coefficients they cancel between a covariance and the
adjoint beside it, a step the backend could take and the library cannot
see. The point is made in IMPLEMENTATION.md.

## 7. The measures

- **The initial height**: the random-fields app's coast-following prior
  (`ℓ = 100` km, along-shore 250 km, `ν = 5/2`).
- **The initial transports**: balanced with the height,
  `q = (gH/f) k × grad η`, read back by the `L²` projection. The initial
  measure is the push-forward through `η ↦ (η, Bη)`, which costs one
  derivative: it is a measure on the state space when `ν > 9/4`. At the
  coasts the balanced flow crosses the coast wherever the height varies
  along the shore; the model's first hours adjust it with Kelvin waves, and
  the forecast carries that.
- **The wind**: the random-fields app's extension prior for each component
  (unit pointwise variance; the atmosphere does not see the coast), a few
  hundred kilometres long, the initial wind from it.
- **The amplitude.** One factor scales the initial height and the wind
  stress together. Part A measures the gap between the linear and the
  nonlinear model against it once, and the default is set from that: a
  surge on the shelf a sizeable fraction of its depth, below the point
  where bores form within the window (a bore is a jump, and leaves the
  space). The open sea stays nearly linear, and the README says so.
- **Wind off**: an option that removes the wind, leaving the free evolution
  of the initial state, whose covariance can only shrink.

## 8. The observations and the problem

- **One problem**: one truth, one record, one window.
- **Analyses every six hours.** At each, every gauge is read (the
  random-fields app's gauge places, 12 at quick and 20 at full), and the
  tracks passing in the interval are seen: the tracks split into as many
  groups as there are analyses in a day, one group an analysis (one of 4
  tracks at quick, two of 8 at full). About 25 and 55 data an analysis.
- **Point values of the height**, the random-fields app's point evaluation
  on the `η` copy. Noise isotropic on the data space: 0.02 m at the gauges,
  0.03 m on the tracks.
- **The window**: three days, twelve analyses, at the full scale; the quick
  scale's filters run over its first day, four.
- **The truth** is a run of the nonlinear model from a draw of the initial
  state's law, with the wind's kicks and the data's errors drawn in time
  order.

## 9. The library addition: the free-forecast background

`LowRankCovariance` holds `P = B + U S Uᵀ` with `B` fixed. It gains a second
kind of background: the **free forecast**, the prior carried forward with
the process noise and no data, `B_k = Φ_k B_{k−1} Φ_k* + Q_k`.

- Data only reduce the covariance, so the departure `P_k − B_k` is negative
  semidefinite, of rank at most the number of data so far.
- The process noise cancels from the departure, so a forecast carries it
  exactly by `U ← Φ U`.
- A truncation drops part of a reduction, so the covariance held is never
  below the exact one: the guarantee a stationary background gives, of
  which this is the general case (the free forecast of a stationary prior
  does not change).
- Applying `B_k` is one backward sweep of adjoints and one forward sweep,
  `2k` propagations, picking up each interval's `Q` on the way: linear in
  the analyses, against `ExactCovariance`'s doubling.
- For the extended filter it is carried through the filter's own
  derivatives, the propagators the representation is handed.

Built and tested in the library first (stage 4), against `ExactCovariance`
on a small linear system: equal when the rank holds every datum, never
below it when it does not; the smoother takes it too. Asked for as
`LowRankCovariance.free_forecast(rank=...)`. Two changes came with it, for
a state space without white noise and for the cost: the compressions draw
their probes from the background's own law where it can be drawn from (the
free forecast through its history, a fixed background given as a measure);
and where the data are no more than the rank and ten, an analysis forms the
reduction from its range, `P_f H*` and the factorized `S^-1`, at one
application of the forecast covariance a datum in place of five.

## 10. Threads

- The library's `n_jobs` loops do the parallelism: the ensemble's members,
  the data-space matrix column by column, the randomized probes. They run
  under joblib's threading backend, set by a `joblib.parallel_config`
  context in the app's scripts: MFEM objects cannot be pickled for
  processes.
- Every propagation, tangent and adjoint releases the GIL and takes an
  evaluator of its own (integrators, caller-owned transformations, work
  vectors) from a pool, one a thread. MFEM is thread safe in its work space,
  but `HyperbolicFormIntegrator` writes its largest wave speed into itself
  at every call, so no two threads share one; the residual itself reads
  geometry tabulated once and shared.
- One thread inside each propagation: no OpenMP there, so nothing nests;
  the random-fields app's solves called within it run on one thread.
- The shared C++ is safe to call concurrently: the space's and the
  priors' solves release the GIL and lease their work vectors from a pool,
  so calls on one object run together, bit for bit as one at a time, and a
  field is read and written only with the GIL held; the mesh's shared
  transformation objects are used only in setup, under the GIL. The
  ensemble's analysis applies the taper's correlation on threads so.
- Checks: concurrent propagations bit for bit against serial ones.

## 11. Parts

The app's runs are the ensemble filters. The Kalman filters on the linear
option (exact, the smoother and the batch posterior, and the low-rank filter
with the free-forecast background) and the extended filter on the nonlinear
model stay possible, since the operators they need are built and checked in
part A, but the app does not run them: measured at the quick scale they
cost too much to be part of it, which at this size is the point.

**Part A, the model.** Printed: a lake at rest over the shelf stays at rest;
the loop against MFEM's nonlinear form on an all-sea layout; mass conserved;
energy never rising unforced and without friction; the linear option the
derivative at rest; the residual's derivative by a Taylor test and the
propagator's by `check_derivative`'s central differences;
`check_operator`'s adjoint identities in the space's metric, linear and
tangent; `check_propagator`; concurrent against serial. The time step and
the cost of a propagation at both scales. The linear-nonlinear gap against
the amplitude, which sets its default. Figures: the shelf's depth, the gap,
and a free run (wind off) from a bump at the coast, a Kelvin wave
travelling with the coast on its right.

**Part B, the ensemble Kalman filter** on the nonlinear model, the truth a
run of the nonlinear model: with perturbed observations, localized, the
correlation the random-fields app's extension prior and the multiplication
that of values at the space's nodes; and in square-root form with inflation
alone (the library refuses a taper there). Each form's figure shows its own
forecast against its own analysis at four gauges; no head-to-head figure;
the numbers printed.

## 12. Scales

Both presets on the random-fields app's coarse mesh (100 km cells, 528 sea
elements, about 2,300 unknowns a field); `--refinements 1` refines it once
(8,797 a field), where part B's localized filter over the window takes
about 1¾ hours. Measured on one thread, order 2, quadrature of order
2p + 3 (lower orders lose the lake at rest at a raised level, by about
1e-7):

| | coarse mesh | refined once |
|---|---|---|
| DG unknowns | 31,536 | 126,144 |
| time step (CFL 0.5) | 62 s | 30 s |
| nonlinear model, a model hour | 0.21 s | 1.8 s |
| linear option's sparse product | 0.8 ms | 2.9 ms |

The nonlinear model reads its geometry from tables made once; through
MFEM's integrators, which recompute every transformation at every
evaluation, a model hour costs four times as much (0.88 s and 7.0 s), and
the derivative paths still go through them. Runs on threads scale about five times on
six. The Kalman filters on the linear option cost, at quick on eight
threads over the first two analyses, 202 s exact and 227 s low rank with
the free-forecast background; the exact filter's cost doubles with each
analysis and the low-rank filter's grows with the analyses behind it,
which is why the app leaves them out. The localized ensemble filter's
analysis costs `N m` applications of the taper's correlation, `N`
members and `m` data, run on threads; at quick, twenty members and
four analyses take about 3 minutes, and the full preset keeps twenty
members over the twelve analyses.

Every setting is an option of the scale, with a command-line option of its
own name, as in the random-fields app: the cadence, the window, the
analyses the filters run over, the wind's correlation time, wind on or off,
the amplitude, both depths, Coriolis, friction, the noise, the gauge and
track counts and the track spacing, the refinements and orders, the
ensemble's size, inflation and localization length, and the workers. `--quick` or
`--full` chooses the preset; `--outdir` and `--threads` as in the
random-fields app; one seed, one generator a part, the truth and the record
one of their own.

## 13. Order of work

Each stage ends with a stop and a report, and gets an independent review
(build, a break-it review against its own references, fix) before the next.

1. **The shared code.** The random-fields app's C++ and wrapping Python
   moved into `miniapps/sea/`, one build; that app unchanged bit for bit
   (section 4); its documents updated. An audit of the shared C++ for
   concurrent calls, and caller-owned transformations wherever an
   evaluation or a solve can run concurrently.
2. **The DG model, feasibility first.** The loop against MFEM's nonlinear
   form on an all-sea layout; a lake at rest over the shelf; mass; energy;
   the mirror wall; the Rusanov flux and its exact derivative by a Taylor
   test; `ψ`'s largest value; the time step and the cost of a propagation
   at both scales; concurrent against serial. Propose the scales' numbers
   from the measurements.
3. **The state space, the propagators and the measures; part A.** The
   copies and their weights, the projection, the wind's renewal, the linear
   option, the tangent and adjoint with checkpointing, the initial and
   wind measures, the amplitude's default.
4. **The library addition** of section 9, with its tests and documentation.
5. **Part B**, the ensemble filters.
6. **The app complete.** `run_all.py`, the app's slow test, README (what
   the app is, how to build and run it, the numbers at the full scale) and
   IMPLEMENTATION.md (how it uses the library, in the order of the other
   apps' implementation documents); the app's row in
   `miniapps/README.md`, and the shared code's paragraph there brought up to
   date; one full-scale run.

## 14. Out of scope

- The particle filter (tutorial 17 shows its weights collapsing; here they
  would collapse at the first analysis).
- Runs of the Kalman filters and of the extended filter (section 11).
- MPI.
- Wetting and drying, bores, limiters; a β-plane; tides.
- Nonlinear variational assimilation, MAP, point and set answers.
- Tuning sweeps of the ensemble's size, inflation or localization length:
  each set once and stated.
- Library changes beyond section 9.
