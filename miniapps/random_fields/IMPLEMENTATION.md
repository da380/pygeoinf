# Gaussian random fields on a coastal domain: how it uses the library

The [README](README.md) says what the app builds and what it measures. This
document walks through how it is built on `pygeoinf`: a Sobolev space of the
sea held entirely in C++, with no coordinates, made into a Hilbert space the
library can only call; Matérn priors on it as library measures given their
covariance and their factor as operators; and one inverse problem answered
on it with the library's own estimators. It assumes the tutorials under
`tutorials/`, cited by number; tutorial 12 is the contract and the ladder of
checks this app applies to its backend. Code is quoted from the app's own
files and from the mini-apps' shared coastal code in `miniapps/sea/`, which
the app's package takes in as its own modules.

## 1. The spaces

The problem is posed on a space appropriate to its forward model: the data
are values at points, which in two dimensions are bounded on `H^s` only for
`s > 1`. The space is `H^{5/4}` of the sea, the order between one, which the
point values need, and three halves, below which continuous finite elements
lie in the space and the space carries no boundary condition, so that every
coastal treatment of a prior is a measure on the same space. The space has
its own length, `ℓ_s = 25` km, a floor on roughness and nothing more: the
priors carry their own lengths, and none of them is relative to `L²`.

**`SeaSpace`** (`miniapps/sea/space.py`) is a `HilbertSpace` with no component map. Its
vectors are the extension's `Field` objects, opaque to Python, and every
member of the contract of tutorial 12 is one call into C++:

```python
def inner_product(self, x: Any, y: Any) -> float:
    """``(x, y)`` in the space's metric: free when either is held as a load."""
    return float(self.native.inner(x, y))

def axpy(self, a: float, x: Any, y: Any) -> Any:
    """``y += a x`` in place, and return ``y``."""
    self.native.axpy(float(a), x, y)
    return y

...

def white_noise(self, *, rng: Generator | None = None) -> Any:
    """White noise in the space's own inner product, covariance ``G^-1``
    in values: the finite element white noise (a load of covariance
    ``M``) through ``A^(-s/2) M^-1``, or ``M^-1`` alone in ``L^2``."""
    return self.native.white_noise(int(resolve_rng(rng).integers(2**63)))
```

`dim`, `_key`, `zero`, `copy`, `scale_inplace` and `random` are the same
kind; `is_function_space` is true. The metric is `(A_s^s u, v)` in `L²`, with
`A_s = 1 + ℓ_s² Δ` under the natural condition (`Δ = −div grad`, the positive
Laplacian, in every formula here), and the backend never forms
it: its Gram product and its Riesz map are rational functions of `A_s`, each
term one shifted elliptic solve (section 4), the two exact reciprocals of
each other because both come from one approximation. Only a seed crosses
to C++ for a random vector, so a draw costs no Python loop.

**What the library never sees.** With no `to_components`, every dense route
of the library refuses this space: no `matrix()` on an operator of it, no
dense log-determinant on it, no `pointwise_variance_reduction` (it has no
pointwise product). Nothing in the app needs one. Pointwise quantities go
through point evaluation, and the only matrices formed are in the data
space, of the data's size.

**A representer held as its load.** The library's data-space products apply
the forward operator's adjoint, then the covariance; on a Sobolev space the
adjoint of point evaluation is the representer `G⁻¹ b` of the point loads
`b`, a Riesz map, and the covariance `Σ G` applies the Gram product to it
straight away. The two cancel. A `Field` may therefore hold a load instead of
values: the adjoint returns `from_load(b)`, the Gram product of such a field
is `b` itself, an inner product with it is `b · values`, and values are
computed only when something reads them. The library does nothing
differently; the backend skips the work. `--no-lazy` turns it off; part A
computes data-space products both ways, which agree to `6.9e-13`, and prints
what each costs. This is the app's example of a backend optimizing a step the
library already does correctly from operators alone.

**`L²` of the same mesh** is the same class at order zero, its Gram matrix the
mass matrix. It is where each prior's factor draws its white noise from
(section 3).

**The check ladder** (part A, `ladder.py`), with the probes drawn from a prior
wherever a check takes one:
`check_space` on the main map, `check_operator` on point evaluation and on
the prior's factor, the Riesz map of the Gram product against the identity,
and, on a small bare torus where many draws are cheap, `check_white_noise`
and `check_measure`:

```python
checks = {
    "check_space": testing.check_space(
        space, rng=rng, measure=prior.measure, trials=3
    ),
    "point evaluation": testing.check_operator(
        point_evaluation(space, OPEN_WATER),
        rng=rng,
        measure=prior.measure,
        trials=3,
    ),
    "the factor": testing.check_operator(
        prior.measure.covariance_factor,
        rng=rng,
        codomain_measure=prior.measure,
        trials=3,
    ),
}
```

A field never holds values and a load that were each updated by their own
arithmetic: the two would carry independent rounding, and a squared norm, a
cross product of the two, could come out negative for a field of rounding
noise, which `check_space` sees. Arithmetic on loads drops the values.

## 2. The operators

There is no forward model to wrap: the observations are the field itself at
points. Point evaluation is written with its adjoint and handed to the
library by `LinearOperator.from_callables`; everything else is composed from
it.

**Point evaluation** (`miniapps/sea/space.py`) locates each point in the curved mesh
once (a bucket grid over the elements and MFEM's inverse transformation),
and refuses a point on land:

```python
def apply(x: Any) -> np.ndarray:
    return located.evaluate(space.values(x))

def adjoint(y: Any) -> Any:
    return space.from_load(located.adjoint(np.ascontiguousarray(y, dtype=float)))

return LinearOperator.from_callables(space, data, apply, adjoint=adjoint)
```

The adjoint is the representer of the weighted point loads, held as its
load. `check_operator` holds it to `5e-16`.

**A regional average** (`src/data.py`) is a quadrature on a disc, its weights
a matrix on the values at the quadrature's points, composed with point
evaluation; its adjoint comes with the composition:

```python
evaluation = point_evaluation(space, region.points)
weights = LinearOperator.from_matrix(
    evaluation.codomain,
    EuclideanSpace(1),
    region.weights[None, :],
    form="components",
)
return weights @ evaluation
```

**Two instruments, one problem.** The gauges and the tracks are each a point
evaluation with its own noise on its own Euclidean data space, and the
library joins them, with their errors independent:

```python
for points, std in sets:
    evaluation = point_evaluation(space, points)
    noise = GaussianMeasure.from_standard_deviation(evaluation.codomain, float(std))
    instruments.append(LinearForwardProblem(evaluation, error=noise))
...
problem=(
    LinearForwardProblem.from_direct_sum(instruments)
    if len(instruments) > 1
    else instruments[0]
),
```

The data space is the direct sum of the two, gauges first; the truth's data
are `problem.synthetic_data(truth, rng=rng)`.

## 3. The priors and the error measures

**A Matérn prior by the SPDE method** (`miniapps/sea/priors.py`) solves
`A^{(ν+1)/2} u = η W` with `A = 1 − div(Θ grad)` under the coast's condition
and `W` white noise in `L²`. Its covariance in components is
`η² A^{-(ν+1)} M⁻¹`, and as an operator on `H^s` it is `Σ G`; its factor maps
`L²` of the prior's own domain (the sea, its interior for Dirichlet, the
whole torus for the extension) into the space. Both are C++ calls, and the
measure is given both, with the traits that are true of the covariance:

```python
definite = Traits.SELF_ADJOINT | (
    Traits.POSITIVE_SEMIDEFINITE
    if coast == "dirichlet"
    else Traits.POSITIVE_DEFINITE
)
covariance = LinearOperator.self_adjoint(space, native.covariance, traits=definite)
factor = LinearOperator.from_callables(
    white, space, native.factor, adjoint=native.factor_adjoint
)
measure = GaussianMeasure(space, covariance=covariance, covariance_factor=factor)
```

The factor's adjoint reads the load `G x`, which a representer already is,
so it too costs no Gram product. No precision is given: a fractional power's
inverse is not offered, and nothing the app asks of a measure needs one.
Sampling is the factor applied to the `L²` space's white noise; the
low-rank posterior (section 5) needs the factor and nothing else.

**Trace class.** The covariance is trace class on `H^s` exactly when `ν > s`;
`matern` refuses any smoothness at or below the space's order and says why.

**The coastal treatments** are four measures on the same space, differing in
the condition `A` carries: the natural one (Neumann), zero on the coast
(Dirichlet, a degenerate measure, which the library takes as it is), the
Robin condition with the library's own rule for its disk and ball, and the
extension, the SPDE of the whole torus restricted to the sea. Part B measures
what each leaves at a straight coast against image solutions and round the
island against the library's own annulus, `pygeoinf.disk.Sobolev` with the
same Robin coefficient: there `sobolev_measure(order)` is
`amplitude² A^-order` in the space's own metric, so on an annulus of order
two the `L²` covariance `η² A^-(ν+1)` is `sobolev_measure(ν − 1,
amplitude=η)`.

**The coast-following prior** replaces `ℓ² I` by a tensor field `Θ` built on a
coast potential, and weights its factor to hold the variance near `σ²`. Its
covariance is then the factor times its adjoint, and the measure is given the
same two operators; the library cannot tell it from the others.

**The error measures** are one isotropic Gaussian per instrument on its
Euclidean data space, `GaussianMeasure.from_standard_deviation`, 2 cm at a
gauge and 3 cm on a track by default: isotropic noise is right on a
Euclidean data space, and `from_direct_sum` makes the joint error the product
of the two.

## 4. The solvers

**Inside the backend.** Every fractional power is a rational function of `A`
in partial fractions (`miniapps/sea/rational.py`), from SciPy's AAA with every pole
real and negative and every weight positive, so that each term is a
symmetric positive definite shifted solve, `((1 + b) M + K) x = M u`, by
conjugate gradients preconditioned by geometric multigrid on the mesh's
levels. The terms are independent and run on OpenMP threads, summed in a
fixed order so the result is the same bit for bit at any thread count. The
library's own `operator_power`, by Lanczos on the same operator, is a second
route to the same power, and part A compares the two. The library sees none
of this: to it a covariance is one call.

**In the data space.** The posterior's normal equations are solved in the data
space, `A Q A* + R`, of the data's dimension (tutorial 4). The app passes a
direct solver:

```python
inversion = LinearGaussianInversion(problem, prior.measure, solver=CholeskySolver())
```

The default, conjugate gradients, is matrix-free there too, and would serve
the mean alone as well; but every posterior draw, by
randomize-then-optimize, is another solve, and each iteration is a
covariance application, dozens of shifted solves. At the quick scale a
draw costs 14 s by conjugate gradients against 0.35 s once the matrix is
factorized. `CholeskySolver` probes the matrix once, a covariance
application a datum, and every later solve is a pair of triangular solves.
Nothing of the model space is ever formed.

**The evidence** needs `log det (A Q A* + R)` as well as the misfit. The
library's `log_determinant` takes the dense route when the data are few, and
probes the matrix itself: the inversion's Cholesky solver keeps the factors
of the matrix it probed, not the matrix, so each prior's evidence costs two
covariance applications a datum. Part D reads the same factors for free
when it wants the exact spectrum: `inverse_normal_operator.matrix()` is
`S⁻¹` from the factors, with no application.

## 5. The estimators

All the answers are Bayesian; the app is about priors, and the `mfem` app
shows the point and set answers on a finite element space.

**The posterior** (part D, `posterior.py`) is `inversion(data)`, a
`GaussianPosterior`. Its mean is one application of the Kalman operator; its
draws come from the library's randomize-then-optimize sampler, and the
pointwise standard deviation is sampled on a plotting grid, since the space
has no pointwise product. Each regional average's marginal is exact, by
pushing the measure forward to the real line:

```python
def _marginal(measure: Any, operator: Any, /) -> tuple[float, float]:
    """The mean and standard deviation of a measure pushed to the real line."""
    pushed = measure.push_forward(operator)
    variance = float(np.asarray(pushed.covariance(np.array([1.0])))[0])
    return float(np.asarray(pushed.expectation)[0]), math.sqrt(variance)
```

The same function serves the prior, the posterior and the low-rank posterior.

**The low-rank posterior** is `LowRankGaussianPosterior.from_linear_problem`
at a fixed rank: the leading eigenpairs of the prior-preconditioned misfit
Hessian `L* A* R⁻¹ A L`, found by the library's randomized eigendecomposition
in the `L²` space the factor draws from, by Gram-Schmidt in its inner
product. It needs the prior's factor and nothing else; its draws cost a prior
draw. Its nonzero eigenvalues are those of `R^{-1/2}(S − R)R^{-1/2}` in the
data space, which the Cholesky solver's factors give exactly, so part D
checks the randomized eigenvalues against them.

**The evidence** (part E, `evidence.py`) is `log_evidence`, an `Estimate`,
with its two halves from `evidence_terms`:

```python
def _evidence(problem: Any, prior: Any, data: Any, /) -> tuple[float, float, float]:
    """The log evidence and its two halves, the misfit and ``log det S``."""
    inversion = LinearGaussianInversion(problem, prior.measure, solver=CholeskySolver())
    misfit, volume = inversion.evidence_terms(data)
    total = inversion.log_evidence(data)
    return float(total.value), float(misfit), float(volume.value)
```

The inversion memoizes the log-determinant and the residual solve, so the
total costs nothing more than its halves. One inversion per prior: the
grid of isotropic Robin priors over length and smoothness, and the four
priors at the truth's length and smoothness that differ in anisotropy and
coastal treatment. The evidence may be computed on a coarser mesh than the
truth's: the data are carried by their components, and the priors are built
on the coarser space.

## 6. What a reader would change

- **A finite element library of your own as a space with no coordinates**:
  the contract of tutorial 12 as calls into it, the Gram product and the
  Riesz map as the library's own operations (here rational functions of one
  operator, exact reciprocals of each other), and the ladder of checks with
  every probe drawn from a prior. A backend may skip work the library's
  operators would cancel, as the loads do here, so long as the answers do
  not change; keep the slow way as an option and compare.
- **A Sobolev space for point data**: an order above `d / 2`, and below three
  halves for continuous finite elements to lie in it; the length kept short,
  and every prior carrying its own.
- **A prior by the SPDE method**: give the measure its covariance and its
  factor, with the factor's white noise drawn from `L²` of the prior's own
  domain; refuse a smoothness that is not trace class on the space.
- **The solver**: a direct solver in the data space when the data are a few
  hundred and each application is expensive, and conjugate gradients when
  the data are many and only the mean is wanted.
