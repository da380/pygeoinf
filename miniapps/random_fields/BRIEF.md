# Brief: Gaussian random fields on a coastal domain, through MFEM

The plan for `miniapps/random_fields/`, agreed before any code and kept
current as the app is built. It is a working document for whoever builds
the app; the app's README and IMPLEMENTATION.md replace it when the app is
complete.

## 1. The app

Matérn Gaussian random fields built by the SPDE method, as library measures
on a finite element space of a coastal domain, with MFEM in C++ bound by
nanobind. The domain is a channel, periodic east to west, with straight
coasts to north and south, two continents and an island. The space is the
Sobolev space `H^{5/4}` of the sea, which admits point values and carries
no boundary condition, backed directly by MFEM with no coordinates. The app
shows what the SPDE's coastal condition does to a prior and two remedies for
it, builds a prior whose correlations follow the coast, and answers one
inverse problem with them, Bayesian only: tide gauges and altimetry tracks
observing a field read as sea-level anomaly, the posterior, its low-rank
form, and the evidence across scale, smoothness, anisotropy and coastal
treatment.

The mesh, the space, the priors, the rational functions, the coast
potential, the gauge and track places and the C++ extension are the
mini-apps' shared coastal code, in `miniapps/sea/`, written to be shared
with a shallow-water app; this app's package `src` takes those modules in
as its own (`src.space`, `src.priors`, ...). File names below beginning
`src/` for those modules are in `miniapps/sea/`, as are `cpp/` and
`build.py`.

## 2. Rules for the work

- Work on `develop` in `~/dev/pygeoinf`, uncommitted. Nothing is committed
  by an agent. Stop at the end of each stage in section 12, run the fast
  suite and the app's test, report with numbers and figures, and suggest a
  commit message.
- Mini-apps are for playing with methods, not production: state limits once,
  run no unasked tuning sweeps, diagnose at the quick scale before the full
  one (quick, then one capped middle scale, then full).
- Priors and noise on function spaces are trace class; no identity
  covariance on a function space. Isotropic noise on the Euclidean data
  space is right.
- `MPLBACKEND=Agg` for every run; nothing is shown on screen.
- No dates, names, planning or development history in any tracked file:
  docstrings, comments, README, IMPLEMENTATION.md, tests. Docstrings are
  self-contained.
- The library's naming and house rules (`docs/PRINCIPLES.md` section 2):
  American spelling in identifiers, `expectation`, `max_iterations`, `rng`,
  `n_jobs`, `solver`; every public function documented and annotated;
  optional arguments keyword-only.
- The Laplacian is the positive one, `Δ = −div grad`, in every formula.
- If the library gets in the way (a refusal, a missing route, a defect),
  stop and report it; do not change the library from this app without
  asking.
- Where a design question arises that this brief does not settle, stop and
  ask.

**Another agent shares the working tree.** New tutorials are being written
on `develop` in the same checkout at the same time.

- Touch nothing under `tutorials/`, and no file the other work is editing.
  Before editing a shared file (`.gitignore`, `miniapps/README.md`), read it
  again just before the edit, and keep the edit small and additive.
- Run no git command that changes the working tree or the index: no
  `stash`, `checkout`, `reset`, `clean`, `restore` or `add`. Read-only git
  (`status`, `diff`, `log`) is fine.
- Run the app's own test by path. When the fast suite fails in files this
  app did not touch, report the failure as the other work's; do not fix it.
- The machine is shared: build with `--jobs` and run with `--threads` at
  about half the cores, and say that timings were taken under load.

## 3. Read first

- `miniapps/README.md`: the layout every app follows.
- `miniapps/mfem/`: `src/hilbert_space.py` (`MfemHilbertSpace`, a
  `MassWeightedSpace` over a bare dof space: the pattern for this app's
  space), `src/matrix_space.py` (`matern_measure`: the SPDE measure and its
  normalisation), and IMPLEMENTATION.md, especially what PyMFEM needed
  worked around and why solves are tight.
- `miniapps/cpp_backend/`: `build.py`, `cpp/CMakeLists.txt`,
  `src/common.py` (the command line built from the scale), `run_all.py`.
- `miniapps/waveform/cpp/`: a larger C++ extension and its build.
- `docs/PRINCIPLES.md`, and tutorial 12 (the backend contract and the check
  ladder).
- MFEM (`~/dev/mfem` for reading only; the app builds its own): example 26
  (geometric multigrid, `OperatorChebyshevSmoother`,
  `FiniteElementSpaceHierarchy`), example 33 and `miniapps/spde`
  (the fractional SPDE, its normalisation constant), `Mesh::MakeCartesian2D`,
  `Mesh::MakePeriodic`, `Mesh::SetCurvature`, `Mesh::Transform`, `SubMesh`,
  `Mesh::FindPoints`, `WhiteGaussianNoiseDomainLFIntegrator`.
- The library: `pygeoinf.symmetric_space.torus` (`spectral_operator`,
  `wavevectors`), `pygeoinf.disk` (the annulus, `padding=`, `boundary=`,
  Robin coefficients as numbers), `pygeoinf.inference.gaussian`
  (`LinearGaussianInversion`, `log_evidence`,
  `LowRankGaussianPosterior.from_linear_problem`),
  `pygeoinf.numerics.functional_calculus.operator_power`, `pygeoinf.testing`
  (`check_space`, `check_white_noise`, `check_operator`, `check_traits`,
  `check_measure`).

## 4. The domain and the mesh

**The torus and the map.** A rectangle `Lx × Ly` in kilometres, periodic in
both directions as a mesh, on a design grid of square cells. Every element
has an attribute: sea or land. Land along the y-seam, a strip of whole
design cells either side of it, makes the sea a channel, periodic in x,
with straight north and south coasts. Land along both seams would make a
closed basin and none along either an open torus; the code must not assume
the channel.

**Continents by a block map** (the cubed-sphere construction, applied to a
square). Each continent, and the island, owns a square block of `n × n`
design cells, meshed as an O-grid: a land core of `n × n` Cartesian cells,
four land panels and four sea panels, the panels meeting along the block's
diagonals, `n` cells along each panel and as many layers across as asked
for. The land panels' outer edge is the coast. With the geometry raised to
cubic, one map is applied to every node: in each panel, by square radius
`s` and the panel's parameter, the core is fixed, the coast level goes onto
a star-shaped coast `r(θ)` (a radius and Gaussian bumps) at the
equiangular angle of the parameter, and the map blends linearly in `s` to
the identity at the block's edge, so that the background mesh and the
periodic seams are untouched. The map is smooth inside every panel, and
every coast vertex has two land and two sea elements about it. (A square of
land cells mapped onto a smooth coast does not work: each land corner cell
would have two edges on the coast, meeting at a straight angle.) Blocks do
not overlap and may not cross a seam; a block may share an edge with a land
row.

**Periodic by construction.** The mesh is made periodic by identifying
each vertex on the rectangle's east or north edge with its partner on the
west or south edge, read from the vertex table: MFEM's own
`CreatePeriodicVertexMapping` looks only at boundary elements' vertices,
and the mesh is built without boundary elements. A bare torus of `nx × ny`
cells has `nx · ny` linear and `4 nx · ny` quadratic degrees of freedom,
and the shifted solve matches the Fourier solution on it at `h⁴`.

**Two guards** refuse a coarse mesh, naming the block: the smallest ratio
of an element's Jacobian determinant to its mean, at Gauss-Lobatto points
(`min_quality`, default 0.05), and the largest distance between the mesh's
coast and the curve it follows, sampled along every coast face strictly
inside a block (`max_coast_error`, default a hundredth of a design cell).
The second catches a bump too narrow for the design cells, which the first
does not: the cubic coast then misses the curve without folding anything,
and the Robin term's curvature, taken from the curve, would no longer
belong to the mesh's coast.

**The hierarchy.** The map is applied on the coarse mesh, cubic geometry;
the levels are linear elements on it, the working order on it, then the
working order on each uniform refinement, which keeps the cubic coast.
That cubic curve is the coast of the problem.

**The map's features** (shapes and positions are the builder's, within the
guard; a starting point follows):

- a west continent with a bay (a concave stretch of coast) and a headland
  about 200 km wide at its base, narrower than the correlation distance;
- an east continent whose coast comes within about 100 km of the north
  coast, a strait narrower than a correlation distance;
- a circular island in open water.

The map as built: `Lx × Ly = 3200 × 2000` km, design cells of 100 km, the
land strip 400 km across the seam (land rows 0, 1, 18, 19; sea from
`y = 200` to `y = 1800`); the west continent in the block
`[100, 1300] × [400, 1600]`, radius 320 km with a headland (+140 km at
`-0.35π`, width 0.3) and a bay (-110 km at `0.6π`, width 0.45); the island
in `[1400, 1800] × [800, 1200]`, radius 130 km; the east continent in
`[1800, 3000] × [600, 1800]`, its block's top edge on the north coast,
radius 380 km with +120 km at `π/2` (width 0.5), leaving a 100 km strait.
The coarse mesh has 1168 elements, worst Jacobian ratio 0.39, coast error
9 m. The bay and the headland are gentle; part B may sharpen them within
the guards and Robin positivity.

**Robin positivity** (section 6): the Robin coefficient `c/ℓ + κ/2` falls
where the sea wraps round land (`κ < 0`), so every convex land feature
(the island, the headland's tip) must have a radius of curvature above
`ℓ / (2c)` for every `ℓ` used, `0.7 · 2 = 1.4`; at `ℓ ≤ 120` km that is
about 86 km. The prior refuses a negative coefficient anywhere.

**Test maps.** The same machinery builds the maps the exact checks need:
the bare torus (no land), the channel with no continents (two straight
coasts only), and the torus with the island alone.

**Units and conventions.** Positions `(x, y)` in km, `x` east, `y` north.
Plots draw `x` across and `y` up the page, coasts from the analytic shapes.

## 5. The space

**`H^s` of the sea, `s = 5/4`.** The finite element space is continuous
Lagrange (quadratic by default) on the sea elements, with the inner product

```
(u, v)_s = (A_s^s u, v)_L2,     A_s = 1 + ℓ_s² Δ   with the natural condition,
```

`ℓ_s` the space's own length, short (25 km by default): a floor on
roughness, not a prior's scale. Why this space:

- continuous piecewise polynomials lie in `H^s` only for `s < 3/2` (their
  kinks across element edges), so the finite element space is a genuine
  subspace of `H^s` there and of no `H^2`;
- for `s < 3/2` the natural condition is not felt: the domain of the
  Neumann operator's power `A_s^{s/2}` is all of `H^s(Ω)` (Grisvard), and
  the discrete norms are uniformly equivalent to it on finite element
  spaces (Bramble, Pasciak and Vassilevski, Math. Comp. 2000); the space
  carries no boundary condition, so every coastal treatment of section 6 is
  a measure on it;
- for `s > 1` a value at a point is bounded in two dimensions, at the coast
  as well (`H^s ⊂ C(Ω̄)`).

`s` is a scale option refused outside `(1, 3/2)`, except `s = 0`, which
gives `L²` (Gram matrix the mass matrix), used in part A's comparison and
as the white-noise space of the priors' factors.

**A prior is trace class on `H^s` exactly when `ν > s`** (its covariance
on the space is of order `ν + 1 − s` against the Laplacian, whose
eigenvalues grow linearly in two dimensions). Every prior refuses
`ν <= s`, and says so.

**Backed by MFEM, with no coordinates.** `SeaSpace` (`src/space.py`) is a
`HilbertSpace` whose vectors are the extension's opaque `Field` objects;
every operation is one C++ call into `SobolevSpace` (`cpp/core/fields.*`).
A `Field` holds a function's degree-of-freedom values, or the load `b` of
the representer `G⁻¹ b`, or both.

- **The Gram product and the Riesz map from one rational function.** With
  `ρ ≈ x^-(s - 1)` on `A_s`'s spectrum (a decreasing function: positive
  weights, negative poles, the safe kind for AAA), the Riesz map is
  `G⁻¹ = ρ(A) A⁻¹ M⁻¹` (one solve, then `ρ`) and the Gram product its exact
  reciprocal `G = (M + K) ρ⁻¹(A)`, with no mass solve. `ρ⁻¹`'s partial
  fractions come from `ρ`'s zeros, refined by Newton's method, with
  weights `1 / ρ'(z)`; `ρ · ρ⁻¹` is one to `1e-14` over the spectrum, and
  `Riesz(Gram(x))` returns `x` to `3e-12`, the solves' tolerance.
- **White noise** in the space's own metric: the finite element white noise
  (a load of covariance `M`, from each element's mass matrix's Cholesky
  factor and a seed) through `r(A) M⁻¹` with `r ≈ x^(-s/2)`; `L²` (order
  zero, Gram matrix `M`) is the same class, and is what a prior's factor
  draws from.
- **Representers held as their loads, a switchable shortcut.** An adjoint
  makes `from_load(b)`. The Gram product of such a field is `b` itself; an
  inner product with it is `b · values`; a sum of such fields stays a load.
  Values are computed (one Riesz map) only when something reads them. In a
  data-space product `A Q A*` the library applies the Riesz map and then the
  Gram product, which cancel: the shortcut skips both. With `lazy=False`
  (`--no-lazy`) the backend computes every one the library asks for, the
  data-space products agreeing to `6.9e-13` (part A, full scale). This is the app's example of a backend
  optimizing what the library does correctly from operators alone; part A
  prints both costs (quick scale: 17 solves against 41 a product).
- **One representation from the other, or one alone.** A field holds both
  values and a load only when one was computed from the other by `G` or
  `G⁻¹`; arithmetic on loads drops the values. Values and a load each
  updated by its own arithmetic carry independent rounding, and their cross
  product, a field's squared norm, can come out negative for a field that is
  rounding noise (`check_space` found exactly that).
- **Every field knows its space.** A load means `G⁻¹ load` in its own
  space's metric only, so every operation checks that a field is its own
  space's and of its size; a field of another space, even of the same
  size (the sea's `H^s` and `L²` are), is refused, as is any vector of the
  wrong size reaching C++ (which would otherwise read or write out of
  bounds).
- `is_function_space` true; no component map, so `matrix()` and the
  library's dense and diagonal routes refuse, and nothing in the app needs
  them.

**Functionals and operators on it**, each with its adjoint written:

- point evaluation at a list of points (`PointSet`): each point wrapped
  onto the torus, located through a bucket grid of element bounding boxes
  and MFEM's inverse transformation on the curved elements, the shape
  functions there its weights; the adjoint is the representer of the point
  loads, held as its load;
- a regional average over a disc: a load vector by quadrature, its
  representer the same way (parts D and E);
- evaluation on a regular plotting grid of sea points (`PlotGrid`), the
  bridge to arrays for figures.

**The norm of a value at a point** in `H^s` is bounded and converges, from
below, to the plane's `(4π ℓ_s² (s − 1))^(-1/2)`, slowly: its tail goes like
`(k ℓ_s)^(-1/2)`, so at `s = 5/4` and `ℓ_s = 25` km it reaches three
quarters of the limit at `h = 25` km. In `L²` it grows like `1/h`.

## 6. The priors

**The SPDE and its conventions.** With `A = 1 − div(Θ grad)` (`Θ = ℓ² I`
when isotropic) under a coastal condition,

```
A^{(ν+1)/2} u = η W,     covariance A^{-(ν+1)},   η = σ ℓ √(4πν),
```

so that in the plane (and on the bare torus, to the torus's wrap-around)
the pointwise standard deviation is `σ` and the correlation is Matérn,
`ρ(r) = 2^{1−ν}/Γ(ν) (r/ℓ)^ν K_ν(r/ℓ)`, whose correlation distance is
about `√(8ν) ℓ`. Check the normalisation against the bare torus rather than
trusting this line. Integer parts of every exponent are repeated solves;
only fractional parts are rational (section 7): `ν = 2` and `3` need no
approximation for the covariance. The factor's domain is the `L²` space of
the same mesh (`s = 0`), whose white noise is MFEM's load and one mass
solve. Each measure is a library `GaussianMeasure` given its covariance and
its covariance factor as operators built from C++ calls; no precision is
promised (a fractional power's precision is not offered), and the app must
not need one.

Report every prior by measurement, not only by its parameters: correlation
functions against the Matérn formula, the distance at which the measured
correlation falls to one half, draws.

**Coastal treatments**, all on the same mesh:

- **Neumann** (natural): assembled over sea elements only. Variance
  `σ²(1 + ρ(2d))` at distance `d` from a straight coast, twice the open
  sea's at the coast; more in a bay, less at a headland or round the
  island.
- **Dirichlet**: the coast's degrees of freedom held at zero. Variance
  `σ²(1 − ρ(2d))`, zero at the coast. A degenerate measure on the space,
  which is fine.
- **Extension**: the SPDE on the whole torus, continents filled, restricted
  to the sea. A covariance in components acts on loads, so the sea's
  measure is the torus SPDE applied to a load extended by zero over land,
  then restricted to the sea's degrees of freedom; the torus is never a
  Hilbert space of the app. Exactly stationary to the coast, and
  correlated across land.
- **Robin**: `∂ₙu + (c/ℓ + κ/2) u = 0` on the coast, `c = 0.7` (the
  library's rule for its disk and ball, `0.7/L ± 1/2r`), `κ` the coast's
  signed curvature, positive where the sea is locally convex (a bay, the
  inside of a circle) and negative where it wraps round land (a headland,
  an island), known analytically from the shapes; zero on the straight
  coasts. With anisotropy (below), `ℓ` is the cross-shore length, `n·Θn`
  at the coast. No calibration of `c`: what remains of the distortion is
  measured and reported. The coast is an interior interface of the full
  mesh: on a `SubMesh` of the sea it is a boundary and takes a boundary
  integrator; on the full mesh it needs integrators on interior faces
  between sea and land. Settle which at stage 1.

Variance normalisation (dividing by a computed pointwise standard
deviation) is left out: it fixes the variance and not the mirrored
correlation, and its variance field costs one covariance application per
point or carries sampling noise.

**The coast-following prior.** A coast potential `ψ` (`src/coast.py`) from
one multigrid solve of `(1 + L_c² Δ) ψ = 0` on the sea's interior degrees of
freedom, lifted by `ψ = 1` on the coast's, and

```
Θ(x) = ℓ² I + (ℓ_∥² − ℓ²) L_c² (∇^⊥ψ)(∇^⊥ψ)ᵀ,
```

`∇^⊥ψ` the gradient rotated a right angle, which runs along the coast. Near
a straight coast `ψ = e^{−d/L_c}` (measured: 0.937 at 10 km, 0.36 at 160 km
for `L_c = 150` km), the along-shore length is
`√(ℓ² + (ℓ_∥² − ℓ²) e^{−2d/L_c})` and the cross-shore length stays `ℓ`;
offshore `Θ → ℓ² I`. Smooth everywhere: where two coasts' influences meet,
as in the strait, the gradient shrinks instead of flipping. In C++ `ψ` is a
`SeaFunction` (the finest level's function, evaluated with its gradient at
any point through the shared `Locator`), and `CoastTensor` gives `Θ` at the
quadrature points of every multigrid level and of the coast's faces. The
locator and the function use transformation objects of their own: MFEM's
`Mesh::GetElementTransformation(i)` hands out one shared object, which the
assembly asking for `Θ` is holding, and borrowing it corrupted the
assembly wherever a quadrature point was not in the sea (on the whole torus
it changed the stiffness by 30%). A prior refuses a coast tensor on the
extension, which has no coast, and refuses a build in which the tensor met
a point of the sea it could not locate. Over the main map's coasts the
along-shore length 2 km offshore ranges from 125 km (in the strait, where
`L_c |∇ψ|` is about 0.35) to 333 km (south of the island, where it is
about 1.4); 250 km is its value at a straight coast. The coastal condition is Robin, with the rule above unchanged
(the cross-shore length at the coast is `ℓ`). The variance is held near
`σ²` by a weight on the factor, `L = η P_w A^{-α}` with `P_w = M⁻¹ M_w` the
`L²` projection of multiplication by `w = (det Θ)^{1/4} / ℓ`, its adjoint
`η A^{-α} M⁻¹ M_w M⁻¹ Rᵀ G`, and the covariance `L L*` (twice a factor's
solves and two mass solves): exact for constant `Θ` (against the unweighted
prior with a constant tensor, `5e-11`), and where `Θ` changes within a
correlation distance not: well offshore (`ψ < 0.45`) the coast-following
prior's exact variance over `σ²` runs from 0.85 to 0.99, median 0.94,
against 0.98 to 1.03 for the isotropic prior at the same points.

**What the treatments leave, measured at the quick scale** (`ℓ = 100` km,
`ν = 5/2`): at a straight coast the variance over `σ²` is 2.000 under
Neumann, 0 under Dirichlet, 1.000 under the extension (each within `1.5e-4`
of its image solution, `1e-5` at the full scale), and 0.50 under Robin with
`c = 0.7`, which damps: the library's rule is set for the operator's first
power and padding, and for a covariance `A^-(ν+1)` it is not transparent;
it is kept as it is, and reported. Round the island (radius 130 km) the
Neumann variance is 1.41 and the Robin 0.83 at the coast, within `3e-4` of
the library's annulus at the quick scale and `2e-5` at the full (the
annulus needs more radial modes than its default truncation keeps,
`max_eigenvalue=400`, to be converged to `1e-5`). The extension is
stationary but for the discretization: its exact variance at 40 random
points of the main map's sea lies in `[0.9990, 0.9999]`. The extension correlates
across land: beside the headland, the covariance with a point on its far
side over the variance is 0.19 under the extension, 0.02 under Robin.

**The land cores** of the blocks are as large as the guard allows
(`core = 0.85`), so that their cells are not much smaller than the coast's:
at `core = 0.5` multigrid on the whole torus (the extension's) took 45
iterations, at 0.85 it takes 28, the sea unchanged at 20. The sea's mesh does
not depend on the core.

**The annulus's measure** for the island check: `pygeoinf.disk`'s
`sobolev_measure(order)` is `amplitude² A^-order` in the space's own metric,
so on an annulus of order two the `L²` covariance `η² A^-(ν+1)` is
`sobolev_measure(ν − 1, amplitude=η)`.

## 7. Rational approximations, solvers and threads

**Rational approximations** of `x^{−β}`, `0 < β < 1`, on `[1, Λ]`, by
SciPy's AAA (`scipy.interpolate.AAA`, SciPy ≥ 1.15) in Python, on 4000
logarithmically spaced samples (`src/rational.py`). The partial fractions
the operators apply are taken from AAA's barycentric form exactly: each
pole refined by Newton's method on the denominator, its residue
`N(p) / D'(p)`, the constant the value at infinity, `Σ wⱼfⱼ / Σ wⱼ`. (The
residues SciPy reports, with a constant fitted at the ends, left the
partial fractions off by up to `1e-7` where the function is small, though
the barycentric form met `1e-10`; least squares on fixed poles is
ill-conditioned once twenty poles crowd together.) The error measured,
guarded and reported is the partial fractions' own, on a grid twenty times
denser than the samples. AAA's tolerance runs from a tenth of
`rational_rtol` down to `1e-14`; an iterate is a candidate only if it passes
every guard (poles real and negative, weights positive, constant
non-negative, every term finite), and the first candidate within
`rational_rtol` is taken. The partial fractions have an error floor near
`1e-10` that tighter tolerances do not lower (up to `6e-10` for exponents
near one and spectra near `1e6`), so the default is `1e-9`, far below any
discretization error: no exponent in `[0.05, 0.95]` and no spectrum up to
`1e6` is refused. `Λ` is one plus the largest eigenvalue of `K v = λ M v`,
by SciPy's Lanczos from a fixed start on the matrices the family exports,
times 1.02, rounded up to three significant figures, so that the same family
always gives the same approximation (ARPACK's own start changes from call to
call, and a prior's term count with it). Measured: 8 terms at `Λ = 20`, 10
at `185`, 14 to 15 at `2940`, about 17 at `1.3e4`, about 21 at `1e5`. The
reciprocal `1/ρ` from `ρ`'s Newton-refined zeros with weights `1/ρ'(z)` is
exact to `2e-14`, and a non-finite or inexact one is refused. A second
route: the library's Lanczos `operator_power` on the same operator, given
room to converge (2500 iterations), agrees to `1e-11`.

**Each term is a shifted solve** of `(1 + b) M + K_Θ` (plus the Robin
boundary term, or with the Dirichlet degrees of freedom eliminated), all
symmetric positive definite. The solver is conjugate gradients
preconditioned by MFEM's `Multigrid` on the hierarchy's levels: each
level's `(1 + b) M + K` assembled as a sparse matrix (quadratic elements in
two dimensions, where assembly costs no more than partial assembly, and the
matrices are read-only and shared safely by threads), the prolongations
assembled once and restricted to the domain, Chebyshev smoothing of order
2, V(1,1), and a dense Cholesky coarse solve by MFEM. One operator,
multigrid and solver per shift, every work vector allocated at setup. Tight
tolerance (default `1e-12`, an option): an adjoint holds only as well as
the solves. Jacobi-preconditioned conjugate gradients remain as an option.

Measured at stage 1 on the main map, `ℓ = 100` km, to a true relative
residual of `1e-12`, one thread:

| shift | sea, quick (8797 dofs) | sea, full (34493) | torus, full (74752) | Jacobi, sea, full |
|---|---|---|---|---|
| 0 | 24 iterations, 12 ms | 29, 63 ms | 56, 330 ms | 527, 147 ms |
| 1e2 | 13, 7 ms | 20, 45 ms | 42, 246 ms | 77, 21 ms |
| 1e4 | 11, 6 ms | 10, 25 ms | 10, 63 ms | 29, 8 ms |

Setup per shift is about 25 ms on the sea and 230 ms on the torus (the
dense coarse factorization of 1168 dofs). The iterations hardly grow with
refinement on the sea; Jacobi's double, and Jacobi is quicker only at the
large shifts. Robin and Dirichlet cost the same as Neumann.

**Threads across the shifted solves.** The terms of a rational function are
independent: an OpenMP loop over them inside each C++ call, the sum taken
in a fixed order so that the result is the same bit for bit at any thread
count. The threaded loop only does arithmetic on objects built at setup,
keeping MFEM's lazily built tables and allocations out of it; MFEM is built
thread safe with OpenMP. The thread count is `--threads` (default: the
OpenMP default); the test suite's `threadpoolctl` cap reaches OpenMP. Calls
into the backend may run on several threads at once, each solve leasing
work vectors of its own; the app leaves the library's `n_jobs` at one: one
level of parallelism, never nested. Measured
on 16 shifts from 0.02 to 5e4, bit for bit at every count: 0.14 s on one
thread and 0.06 s on four at the quick scale; 0.73 s on one, 0.38 s on
four and 0.41 s on eight at the full scale. Sparse products are limited by
memory bandwidth, so about four threads is the useful most on a laptop.

**Count solves.** Every part prints its wall time and the number of shifted
solves it ran, as the `mfem` app prints MFEM solves.

## 8. The MFEM install and the extension

**`miniapps/install_mfem.py`**, beside the apps (shared by design): builds a
pinned MFEM locally with the options the apps need.

- Source: the MFEM v4.10 release tarball, checked against a pinned SHA-256.
- Source, build and install under `miniapps/external/`, ignored by git
  (add it to `.gitignore`). `--prefix` or `PYGEOINF_MFEM_DIR` points
  elsewhere, including at an existing MFEM if it has the required options,
  which the script reads from its `config.hpp` and checks.
- Always on: `MFEM_USE_EXCEPTIONS` (an MFEM error reaches Python as
  `RuntimeError` instead of aborting the interpreter), `MFEM_USE_OPENMP`
  with `MFEM_THREAD_SAFE`, static, position-independent, Release, double
  precision.
- Off by default: `--lapack`, `--suitesparse`, `--eigen` (headers only),
  `--mpi` (downloads and builds hypre and METIS; needs an MPI compiler).
  `--no-openmp` for a compiler without OpenMP (Apple Clang without libomp);
  the app then runs single-threaded.
- Re-running is safe: it records its configuration in the prefix and skips
  a build that matches. `--jobs` for the build.
- Needs CMake ≥ 3.18 and a C++17 compiler.

**`miniapps/sea/build.py`** as in `cpp_backend`: CMake and
nanobind in a scratch directory, `find_package(MFEM)` from the install
prefix, the module copied into `miniapps/sea/`; `--check` imports it in a separate
interpreter. Without a suitable MFEM it says why. OpenMP is compiled in
only against an MFEM built thread safe with OpenMP; otherwise the solves
run one at a time.

The install script reads and checks an MFEM it did not build (at
`--prefix` or `PYGEOINF_MFEM_DIR`) and never builds over it; its report
refuses an MFEM older than 4.10, without exceptions, in single precision,
or parallel when serial is asked for.

**The Python surface.** The layout's pieces (`Bump`, `Coast`, `Block`,
`Layout`) are values, built whole by keyword constructors and read back as
copies. Setup (meshes, hierarchies, operator families, solvers) holds the
GIL, since MFEM's assembly shares each mesh's transformation objects; only
solves release it, each leasing its conjugate-gradient solver, multigrid
cycle and smoothers from a pool and sharing only what it reads, so calls on
several threads run together and give what they give one at a time; a
field is read and written only with the GIL held. A
smoother's eigenvalue estimate starts from a fixed vector, so setup is the
same however it is reached (MFEM's own estimate seeds C's global random
generator).

**C++ layout**: a core of sources (mesh and map, spaces and transfers,
shifted operators and multigrid, rational functions, white noise, point
location) in a namespace of its own, separate from the nanobind binding
file; one module for every app that uses it.

## 9. The inference

**The truth** is a draw from the coast-following Robin prior at `ℓ* = 100`
km, `ν* = 5/2` (fractional, so the rational path is exercised), `σ = 0.1`
m: a field read as sea-level anomaly.

**The data**, point values in `H^{5/4}`:

- tide gauges at points on the coasts: both straight coasts, every
  continent, the island, at least one in the bay and one at the headland;
- altimetry ground tracks: straight, ascending and descending at a fixed
  angle to the x axis, wrapping in x, evenly spaced, sampled at a fixed
  spacing along track, sea points only;
- Gaussian noise, one standard deviation per instrument (`2` cm at gauges,
  `3` cm on tracks by default), on the Euclidean data space.

**The answers**, Bayesian only, each figure the prior against the
posterior. The README says once that the app gives the measure answer only,
because it is an app about priors, and that the `mfem` app shows all three
answers on a finite element space.

- `LinearGaussianInversion`, its normal equations solved in the data space
  by Cholesky (`solver=CholeskySolver()`, set explicitly and said so in the
  part): the data space is small and every application of `A Q A*` is a
  covariance application, so the matrix is formed once (one covariance
  application a datum) and every later solve is free. Conjugate gradients,
  the default, take about as many iterations as there are data for the mean
  (60 data-space products for 63 data at the quick scale), and again for
  every posterior draw: 14 s a draw against 0.35 s. The model space stays
  matrix-free.
- The posterior mean, and the pointwise standard deviation of prior and
  posterior as sampled maps (with their standard errors), on the plotting
  grid.
- Two regional averages, prior against posterior marginals, exactly by
  pushing each measure forward: a disc of radius 40 km in the bay (a gauge
  on its coast), and a disc of open water in the southern channel at least
  200 km from any coast, placed as far from the tracks' samples as that
  allows.
- The low-rank posterior, `LowRankGaussianPosterior.from_linear_problem`:
  the spectrum of the prior-preconditioned misfit Hessian (how many
  directions the data inform; along-track points closer than a correlation
  distance are largely redundant), and its pointwise standard deviation
  against the full posterior's (both sampled). The space has no pointwise
  product, so pointwise quantities go through point evaluation, not
  `pointwise_variance_reduction`. The exact spectrum comes free from the
  data-space matrix the Cholesky solver already holds, `R^-1/2 (S − R)
  R^-1/2`, and checks the randomized eigenvalues. Measured at the quick
  scale: 43 of 63 eigenvalues above one, the largest 107; the two smallest,
  0.004, are track crossings, where an ascending and a descending track
  sample nearly the same point (at the full scale exactly the same point, at
  six places, and six eigenvalues are zero); rank 30 keeps 67% of the variance the data remove,
  and its eigenvalues agree with the exact ones to `1.5e-3`, relatively. At
  the full scale: 71 of 167 above one, the largest 202; rank 40 keeps 52%,
  and its standard deviation is 1.17 times the full posterior's (median).
- The evidence, `log_evidence`, an `Estimate`: over a grid of isotropic
  Robin priors in `ℓ` and `ν ∈ {3/2, 2, 5/2, 3}`; and at the truth's `ℓ`
  and `ν`, the coast-following Robin prior (the truth's own family), the
  isotropic Robin prior, the isotropic Neumann prior and the extension. The
  evidence then ranks
  anisotropy and coastal treatment as well as scale and smoothness. It
  costs two covariance applications a datum for each prior: the Cholesky
  solver forms the data-space matrix for the misfit, and the dense
  log-determinant forms it again, the library keeping no matrix it has
  probed. Measured at the quick scale (63 data): the coast-following Robin
  prior first, the extension 1.8 below it, the isotropic Neumann 4.0, the
  isotropic Robin at the same `ℓ` and `ν` 6.4, the grid's best 5.0. At the
  full scale (167 data, another draw of the truth): the extension and the
  coast-following prior level (0.05 apart), the Neumann 5.5 below, the
  isotropic Robin 6.4, the grid's best (`ℓ = 120` km, `ν = 2`) 5.0. One
  truth decides between priors this close; the evidence's spread over
  truths is not measured.

## 10. Parts

Each a short script with a `main()` and a `run(scale, *, outdir, ...)` that
`run_all.py` and the test call; figures titled with the app and the part,
written to `results/` (`results/quick/` at the quick scale).

- **A, the ladder** (`ladder.py`). The mesh with its blocks and coasts, and
  the Jacobian guard's smallest determinant. `H^{5/4}`: `check_space`, the
  Riesz consistency, `check_white_noise`; point evaluation's adjoint by
  `check_operator`. The rational approximations: the guards, the error
  curves, and the Lanczos second route. The norm of a value at a point
  under refinement, settling in `H^{5/4}` and growing like `1/h` in `L²`
  (the same class at `s = 0`). The bare torus against the library's exact
  periodic-box measure under refinement, isotropic and with a constant
  anisotropy (the symbol per wavevector through `spectral_operator`): the
  pointwise standard deviation and the correlation along both axes and a
  diagonal. `check_measure` on a prior.
- **B, the boundary** (`boundary.py`). Neumann, Dirichlet, extension and
  Robin: sampled standard-deviation maps on the main map; exact variance
  profiles (one covariance application a point), normal to a straight
  coast on the channel-only map against the images (Neumann `1 + ρ(2d)`,
  Dirichlet `1 − ρ(2d)`, extension 1) and radially from the island on the
  island-only map against the library's annulus (no inner padding; the
  natural condition, or the Robin coefficient `c/ℓ − 1/2R` as a number).
  The covariance with a point beside the west continent's headland under
  Robin and under the extension, the extension's drawn on the whole torus,
  land included: round the headland, or straight through it.
- **C, the coast-following prior** (`anisotropy.py`). `ψ` and `Θ`'s
  half-distance ellipses; draws of the isotropic and the coast-following
  Robin priors from the same white noise; the sampled standard deviation;
  and at four places (30 km off the straight coast, the island and the
  headland's tip, and the open sea) the distance at which the covariance
  with the place falls to half its variance, along the shore (the level
  curve of `ψ` through the place, by arc length; a straight line in the
  open sea, where `ψ`'s level curves bend towards distant coasts) and
  across it (straight offshore), for the isotropic Robin prior and the
  coast-following one, measured the same way. The coast itself shortens an
  isotropic prior's along-shore distance and lengthens its cross-shore one
  (207 and 298 km at the straight coast against 233 in the open sea), so the
  stretch the tensor makes is the coast-following prior's along-shore
  distance over the isotropic prior's at the same place, compared with the
  nominal `ℓ_along / ℓ` of `Θ` there. Measured at the quick scale: 1.80
  against 2.10 at the straight coast, 1.81 against 2.26 at the headland,
  1.04 against 1.02 in the open sea; round the island the coast-following
  covariance along the shore never falls to half within 500 km, reaching
  round to the far side. The field is stretched less than its local `Θ`
  says: the covariance at a point averages `Θ` over a correlation distance,
  more than the band is wide. Also the coast-following prior's exact
  variance well offshore against the isotropic one's, and the range of the
  along-shore length over the coasts.
- **D, the posterior** (`posterior.py`). The data over the truth, the
  posterior mean, prior and posterior standard deviation maps, the two
  regional marginals, the low-rank spectrum and its standard deviation
  against the full posterior's.
- **E, the evidence** (`evidence.py`). The `ℓ`, `ν` grid and four priors
  at the truth's `ℓ` and `ν` (coast-following Robin, isotropic Robin,
  isotropic Neumann, the extension), as a figure and a printed table, with
  each log evidence's misfit and `log det S` beside it.

`run_all.py` runs them in order. `tests/test_miniapp_random_fields.py`,
marked `slow`, skips with a reason when MFEM is not installed or the
extension not built; it tests the modules piece by piece (the map and its
guard, the space's checks, the rational guards, the torus check at a small
size, the thread count's bit-for-bit claim), builds the quick scale through
the same command line, and runs every part at it.

## 11. Scales

Measured cost of one data-space product `A Q A* e` (point values, the
isotropic Robin prior at `ν = 5/2`, four threads): 17 solves and 76 ms at
the quick scale, 19 solves and 0.42 s at the full; without the shortcut 40
and 46 solves, 0.13 s and 0.78 s. The coast-following prior's covariance,
`L L*`, takes 38 solves at the quick scale and 46 at the full. The
posterior's data-space matrix costs one covariance application a datum, and
each prior's evidence two, so the data count, the rank, the draws, the grid
and the evidence's own mesh are all options:

| | quick | full |
|---|---|---|
| mesh (`--refinements`) | `h = 50` km, 8.8k sea dofs | `h = 25` km, 34k sea dofs |
| data | 63: 12 gauges, 4 tracks sampled every 140 km | 167: 20 gauges, 8 tracks every 80 km |
| low-rank posterior (`--rank`) | 30 | 40 |
| draws a map (`--samples`) | 60 | 150 |
| evidence `ℓ` | `{80, 120}` km | `{60, 80, 100, 120}` km |
| evidence `ν` | `{2, 3}` | `{3/2, 2, 5/2, 3}` |
| evidence mesh (`--evidence-refinements`) | the quick mesh | the quick mesh |
| run time, parts A to E | 32 s, 72 s, 29 s, 101 s, 2 min: 6 min | 3, 7, 5, 28, 9 min: 52 min |

At the full scale part D's posterior mean takes 5.4 min (167 covariance
applications at 46 solves), the 450 draws of the three sampled maps 14 min,
and the rank-40 low-rank posterior 7.4 min. `--samples`, `--rank` and the
data's own options lower it.

The evidence on a coarser mesh than the truth's: at the quick design, on
the mesh of no refinements against one, the coast-following prior's log
evidence is 73.55 against 73.47 and the other variants' differences from it
move by at most 0.04. Domain, space (`s = 5/4`, `ℓ_s = 25` km), `σ = 0.1`
m, the noise, the truth's prior and the seed are the same at both scales;
the truth is drawn on the working mesh, so it differs between them. Every
field of the scale is an option of its own name, with `--quick` or `--full`
choosing the preset, `--outdir`, `--threads` and `--lazy/--no-lazy`; one
seed, one generator per part, and the truth and the data one of their own.

## 12. Order of work

Each stage ends with a stop and a report; each gets an independent review
(build, break-it review against its own brute-force references, fix)
before the next starts.

1. **Install and the core.** `install_mfem.py`; `build.py` and the CMake
   file; a binding that builds the mesh with its map and guard, the
   hierarchy, the sea's restriction and one shifted multigrid solve, with
   threads. Verify first, with the fallbacks named in sections 6 and 7:
   - a multigrid hierarchy on a periodic, curved mesh;
   - sea-only assembly: `SubMesh` of a periodic parent, or attribute
     markers with land-only degrees of freedom eliminated; the Robin term
     on the coast in whichever is chosen;
   - partial assembly with a matrix coefficient (the anisotropic torus
     check will catch it, but try it here);
   - threads bit for bit against one thread;
   - an MFEM error arriving as `RuntimeError`.

   Measure iterations and time per solve at the quick scale against
   Jacobi-preconditioned conjugate gradients, and propose the scales'
   numbers from the measurements.
2. **The space and part A.** The space, the rational functions, the ladder,
   the torus checks.
3. **The priors, parts B and C.**
4. **The inference, parts D and E.**
5. **The app complete.** `run_all.py`, the test, README (brief: what the
   app is, how to build and run it, the numbers at the full scale) and
   IMPLEMENTATION.md (how it uses the library, in the order of the other
   apps' implementation documents); the entry in `miniapps/README.md`'s
   table and a paragraph on `install_mfem.py` there; one full-scale run.

## 13. Out of scope

- Point and set answers.
- MPI (the install script's `--mpi` keeps the route open for later).
- A nonlinear observation, MAP, or the Laplace approximation.
- Variance normalisation, varying smoothness, calibrating the Robin
  constant.
- The shallow-water model and anything of the assimilation package.
- Changes to the library.
