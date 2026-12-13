# The mantle from its toroidal modes: how it uses the library

The [README](README.md) says what the app shows. This document walks
through how it is built on `pygeoinf`: a spectral-element solver for the
toroidal modes, wrapped as an operator with derivatives on two layered
spaces of radial profiles; priors as library measures, and a constraint
imposed through a projection; the point and measure answers from the
library's estimators; the set answers from the nonlinear feasible set, on
the library's estimated claim and on a certified claim of the app's own,
derived in section 7. NumPy, SciPy and planetmodel only.

## 1. The solver

`src/toroidal.py` knows nothing of the library. For degree `l`, with
`k^2 = l(l + 1)`, a toroidal mode's tangential displacement is `W(r)` times
a vector spherical harmonic, and its elastic and kinetic energies, each
divided by `k^2`, are

```
int [ L (r W' - W)^2 + (k^2 - 2) N W^2 ] dr,     omega^2 int rho r^2 W^2 dr,
```

on the solid shell from the core-mantle boundary to the surface, both free
of traction, which the weak form leaves as natural conditions. The
stiffness is the toroidal part of a loading solver's bilinear form, its
tangential terms with no radial displacement; the mass sits beside it. The
mesh is planetmodel's `RadialMesh` with five Gauss-Lobatto-Legendre nodes
per element, restricted to the elements above the core, which lie within
PREM's layers, so a node on a boundary carries the one-sided values of
each element it belongs to. On those nodes the mass is diagonal, and each
degree's problem is banded and symmetric after scaling by `M^-1/2`
(`scipy.linalg.eig_banded` for the lowest few, `eigh` for the whole
spectrum). The mesh is fixed: the one of planetmodel's rule for degree 6,
37 elements and 149 nodes, is within 1e-9 of a mesh with nearly eight
times its elements for
every mode to 8 mHz and degree 40.

The unknowns are relative perturbations at the nodes:
`L = L0 (1 + m_mu)`, `N = N0 (1 + m_mu)`, `rho = rho0 (1 + m_rho)`, with
`L0 = N0` the Voigt average of PREM's moduli. Both matrices are sums of
positive semidefinite pieces, one per element node, each scaled by `1 + m`
there. Each eigenvalue is returned as its vector's Rayleigh quotient from
those sums of positive terms, which is accurate to the vector's rounding;
the eigensolver's own value carries the rounding of the largest eigenvalue
as well, which is millions of times larger at low degree, and a local
search stalls in that noise. With PREM's own transverse isotropy and its
physical dispersion put back, `(2 / (pi Q_mu)) ln(f / 1 Hz)` at each mode's
frequency, the solver gives PREM's published `0T2`-`0T5` to 1.4e-5.

The derivatives are exact for the discrete problem. For an `M`-normalized
eigenvector, `omega^2' [h] = w^T (K_h - omega^2 M_h) w`, the mode's energy
at each node times the node's weight. The second derivative is
second-order perturbation theory over the degree's whole discrete
spectrum,

```
omega^2''[h, g] = 2 sum_(j != n) (w_j A_h w_n)(w_j A_g w_n) / (omega_n^2 - omega_j^2)
                  - omega^2'[h] (w_n M_g w_n) - omega^2'[g] (w_n M_h w_n),
```

`A_h = K_h - omega_n^2 M_h`, from one dense decomposition per degree: a few
hundred unknowns, so the dense route is cheaper than a banded solve for
each mode and direction, and once a model's spectra are held a further
direction costs a few milliseconds. The frequency is `f = c sqrt(omega^2)`.

## 2. The spaces

Each field is a `pygeoinf.interval.radial.Layered`, radial profiles under
the volume measure `4 pi r^2 dr`, radius in Earth radii, with PREM's ten
layers above the core as its layers, of Sobolev order 1: the forward map
reads point values, which need an order above a half, and nothing more.
The model space is their labeled `DirectSum`. The forward operator reads a
field at the solver's element nodes, each element in its own layer, by one
matrix assembled from the layers' `basis_matrix`
(`src/problem.py: build_spaces`).

## 3. The priors and the constraint

Each prior is the layered space's `sobolev_measure` of order 2, independent
between layers, calibrated by `pointwise_std=` and by a nominal length
solved for so that its correlation, measured from the middle of the lower
mantle, falls to 1/e at 400 km (`matched_prior`). The joint prior is
`GaussianMeasure.from_product`.

With `--jump-fraction f` each field's prior is conditioned on its jump at
every interface, the layered space's `jump_operator`, being zero to within
`f` times its pointwise standard deviation: the Kalman update of its
covariance, `C - C J^T (J C J^T + s^2 I)^-1 J C`, held as a dense matrix by
`GaussianMeasure.from_covariance_matrix`, which carries its precision.
Observed with errors rather than exactly, the jumps leave the prior a
precision, which the MAP estimator needs; as `f` falls the fields become
continuous. Part A reports each prior's effective number of parameters,
`(tr C)^2 / tr(C^2)` in the space's metric.

With the core held at PREM, the changes of the mantle's mass and moment
of inertia are two linear functionals of the density's perturbation, by
the solver's own quadrature. Two projections onto the perturbations they
vanish on:

- with respect to the density prior's covariance `C`,
  `P_C = I - C B^T (B C B^T)^-1 B`. The prior pushed through it is the
  prior conditioned on the two functionals' vanishing, and the problem
  `F(P_C m)` under the unconditioned prior has a posterior whose push
  through `P_C` is the conditioned problem's. The unconditioned prior has a
  precision, which the MAP estimator needs and a conditioned one lacks;
  every model and law of the Bayesian parts is read through `P_C`
  (`experiment.bayesian_properties`), since its posterior over the raw
  model keeps the prior's spread in the two directions the constraint
  removes;
- orthogonal in the space's metric, through which the set part's
  constraint set is cut down to the models that keep the mass and moment.

## 4. The data

The modes of the given degrees whose frequency in the observed record, the
truth's plus its error, lies below the band's top are the data, and the
forward operator predicts those modes at any model: a degree's frequencies
are simple, so overtone number labels a continuous branch. A mode that
moves out of the band is still predicted, and the data space never
changes. Errors are Gaussian, independent, each with a standard deviation
of a fixed fraction of the mode's frequency on the reference. The data
chosen are checked against that finer mesh, and a choice the fixed
mesh does not resolve to a hundredth of the noise is refused, so that
`--degrees` and `--band` can ask for more data safely.

## 5. Parts B and C: point and measure

`MaximumAPosteriori` on the `ForwardProblem` of `F(P_C m)`, with
`NewtonCG(preconditioner=prior.covariance)` and `gauss_newton=True`, from
the reference. The linearized problem about the reference is a
`LinearForwardProblem` of the derivative there; `LinearGaussianInversion`
gives its posterior and `BackusGilbert` with the prior's covariance as the
weight on the models its averaging kernels, `X J`, read node by node
through the frequencies' derivative at the nodes, against each depth
range's box. On the models that keep the mass and moment a kernel's
density part is defined only up to the two constraint kernels, `rho0` and
`rho0 r^2`; each is drawn in the form closest to its target in the volume's
`L^2`. At `alpha = 1` with that weight the estimator is the
linearized posterior mean, and the two agree to rounding.

`LaplaceApproximation.from_problem` with the same optimizer gives the
Gauss-Newton Laplace Gaussian at the MAP, and its `reference(data, at=)`
the reference a `MonteCarloEstimator` with `Chains(HMC(...))` samples
about, a process per chain, recording the eight averages of `P_C m`.

## 6. Part D: sets

`src/setting.py` builds the set problem: `G(m) = F(P m) / sigma`, the data
scaled by their errors, a `Ball` of noise with the chi-squared quantile's
root as radius, and the constraint set from the conditioned prior's
`ambient_ball(level=, operator=W, inverse=W^-1)`, `W` weighting each field
by the inverse of its prior variance: an `Ellipsoid` with a covariance,
which the certificate and the dual take. `W`'s density block is a multiple
of the space's metric, so `P`, orthogonal in the space's metric, is
orthogonal in the ellipsoid's too, and `P(E)` is the ellipsoid's models
that keep the mass and moment. With `--jump-fraction` the correlation enters
through the prior, whose ambient ellipsoid in the same metric is the
smaller as its variance is; a penalty on the jumps in `W` itself would add
a term for each jump to a draw's expected size and so widen the ellipsoid
along every model the jumps do not see.

`NonlinearFeasiblePropertySet(G, T P, E, d / sigma, noise=ball)` answers
three ways: `linearized(0)`, the feasible set of the problem linearized at
the reference, by supports along the axes and on a fan in each depth
range's plane; and `support_sweep` along the axes with
`ConvexifiedDual(claim)`, which runs a local search, the certificate of
global optimality and the dual convexified over the ellipsoid, on two
claims: the library's `SampledRemainder`, estimated from the frequencies at
models sampled across each cell, and the app's certified one.

## 7. The certified claim

`src/claim.py: CertifiedRemainder`, a `RemainderBound` with
`certified=True`. It rests on one structure: `K(s) = sum_q s_q K_q` and
`M(s') = sum_q s'_q M_q`, positive semidefinite pieces scaled by
`s = 1 + u`, `u` a field's value at the node.

**Nodal bounds.** `u` at a node is a linear functional of the model, and
over a cell its departure from the center's value is at most the cell's
half-width along the functional's representer (`Cell.bounds_along`, with
the cell's slabs and radius), and, where the cell's center lies in the
constraint set, the set's reach along it. Each node's scale lies in
`[s_lo, s_hi]` over the cell, and along the segment from the center to any
model of the cell `u` changes by at most `a_q`.

**Eigenvalue enclosures.** `K(s_lo) <= K(s) <= K(s_hi)` in the order of
quadratic forms, and likewise the mass. By Courant-Fischer each eigenvalue
at any model of the cell lies between the eigenvalues of two bounding
models, the stiffness low and the mass high below, the reverse above: two
banded eigen solves per degree. Scaling every node by the worst one would
lose the modes that do not sense the thin crust, where a node's reach is
largest.

**The second derivative.** With `eta = max_q a_q / s_q` over the shear
nodes and `eta'` over the density nodes, the Cauchy-Schwarz inequality for
each positive semidefinite piece gives `|w_j K_h w_n| <= eta sqrt(lambda_j
lambda_n)`, `|w_j M_h w_n| <= eta'`, `sum_j (w_j K_h w_n)^2 / lambda_j <=
eta^2 lambda_n` and `sum_j (w_j M_h w_n)^2 <= eta'^2`. Splitting the sum
over the other modes at `n`, and bounding each part by the gap to the
nearest neighbor,

```
sum over j > n  <=  2 lambda_n [eta^2 / (1 - lambda_n / lambda_(n+1))
                               + eta'^2 lambda_n / (lambda_(n+1) - lambda_n)],
sum over j < n  <=  2 lambda_n [eta^2 lambda_(n-1) + eta'^2 lambda_n]
                               / (lambda_n - lambda_(n-1)),
|lambda_n'[h]|  <=  (eta + eta') lambda_n,
```

so that `lambda_n''[h, h]` lies between `-2 (sum above) - 2 |lambda'| eta'`
and `2 (sum below) + 2 |lambda'| eta'`, each eigenvalue and gap replaced
by its worst case from the enclosures. None of it depends on the mesh. The
frequency's `f'' = c [lambda'' / (2 sqrt(lambda)) - lambda'^2 / (4
lambda^(3/2))]`, and the remainder `int_0^1 (1 - t) f''[h, h] dt` lies
between half the least and half the largest value on the segment: a box,
datum by datum, scaled by the errors, that is `remainder_set`. A datum
whose enclosures do not keep its gaps open gets an infinite interval.

**The curvature bound.** Over the ellipsoid, for `h` of unit size in its
metric, the same intervals `lo_i <= g_i''[h, h] <= hi_i` give
`kappa(lambda) = sum_i max(-lambda_i lo_i, -lambda_i hi_i)`, convex and
positively homogeneous in the multiplier, with the subgradient taken term
by term: a `CurvatureBound` subclass, `curvature_bound`.

**How loose it is.** The bound runs through each node's largest possible
value over a cell. A ball of the order-1 space holds models far spikier
than the prior's draws, so that value is about twenty times a draw's, and
it enters squared; the coupling to the other modes is bounded mode by mode
at its worst. Part D measures the result on cells about models of the
ellipsoid: the box is thousands of times the largest remainder met. Cut by
slabs along a few directions, a cell keeps its reach along a node's
functional, so a search over cells does not tighten it either. A tighter
claim would bound the couplings by the smooth kernels the frequencies
integrate, which needs bounds on how far the eigenvectors move over a
cell; it is not attempted here.

## 8. Files

| file | what |
|---|---|
| `src/scale.py` | the settings and the two presets |
| `src/common.py` | the command line and figure helpers |
| `src/toroidal.py` | the solver, its kernels and second derivative |
| `src/problem.py` | the spaces, priors, constraint, properties and forward operator |
| `src/experiment.py` | the truth, the data and the forward problem |
| `src/plots.py` | radial profiles and depth ranges in figures |
| `src/claim.py` | the certified claim |
| `src/setting.py` | the set problem |
| `model.py`, `point.py`, `bayesian.py`, `sets.py` | parts A to D |
| `run_all.py` | every part in order |
