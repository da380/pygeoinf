# Mini-app: the mantle from its toroidal modes

The plan for `miniapps/toroidal_modes/`. The classical nonlinear problem of
Backus and Gilbert, eigenfrequencies to structure: the frequencies of a
radial Earth's toroidal free oscillations, observed with errors, and the
shear modulus and density of the mantle that produced them. One problem,
the point, measure and set answers to it, in that order; the set part is
the reason the app exists.

## 1. The app

The toroidal modes of a spherically symmetric, isotropic, non-rotating,
elastic mantle on PREM without its ocean, from the core-mantle boundary
(3480 km) to the surface, both free of traction. Real geometry, synthetic
data: the truth is PREM perturbed by a draw of the prior.

What it shows:

- a forward map defined by an eigenproblem, nonlinear, with exact
  derivatives from the eigenvectors and a second derivative from
  perturbation theory;
- the trade-off between two fields, shear modulus and density, that the
  frequencies constrain very differently, with the density held to keep
  the mantle's mass and moment of inertia;
- the classical Backus-Gilbert resolution: averaging kernels for depth
  averages;
- set answers to a nonlinear problem with a **certified** claim about its
  remainder, built from eigenvalue bounds, beside the library's estimated
  claim on the same cells, and what certainty costs.

A small example: the forward calculations are quick, and the data are cut
back wherever needed to keep the whole run to minutes, about ten for every
part at the full scale.

## 2. Rules for the work

- Work on `develop`, uncommitted; every commit is made by hand. Suggest a
  commit message at the end of each stage.
- Mini-apps are for playing with methods, not production: state a limit
  once, no unasked tuning runs, diagnose at small scale before large.
- Priors and noise on function spaces are trace class; no identity
  covariance on a function space. The spaces come from the forward model;
  the priors are measures on them, characterized by their measured
  correlation functions and draws. Set priors are ambient balls of the
  Bayesian priors, never their credible sets.
- `MPLBACKEND=Agg` always. Figures saved as each step is built, to the
  app's git-ignored `results/`, their paths reported.
- No dates, names, planning or development history in any tracked file;
  docstrings self-contained, American spelling.
- `ruff format` and `ruff check` on every Python file written.
- Every setting is a scale option with a command-line option of its own
  name, as in the other apps, except the mesh (section 3).
- Each stage: build, an independent break-it review, fix.
- The app does not import pyslfp. Its stiffness is adapted from pyslfp's
  Love-number assembly, and the app owns the copy.

## 3. The forward model

For degree `l`, with `k^2 = l(l + 1)`, the tangential displacement of a
toroidal mode is `W(r)` times a vector spherical harmonic. Divided by
`k^2`, the elastic and kinetic energies are

```
int [ mu (r W' - W)^2 + (k^2 - 2) mu W^2 ] dr,      omega^2 int rho r^2 W^2 dr,
```

the toroidal part of the bilinear form of pyslfp's loading solver (its
`V` terms with `U = 0`, `L = N = mu`), with the mass beside it. On
planetmodel's `RadialMesh` with Gauss-Lobatto-Legendre nodes the mass is
diagonal, and each degree's eigenproblem `K w = omega^2 M w` is banded and
symmetric after scaling by `M^-1/2` (`scipy.linalg.eig_banded`, the lowest
few). Elements lie within PREM's layers, so a node on a boundary carries
the one-sided values of each element it belongs to.

- **Reference.** PREM without the ocean, isotropic: `mu0` the Voigt average
  of PREM's transversely isotropic moduli (different from PREM's only above
  220 km), `rho0` PREM's.
- **Unknowns.** Relative perturbations linear in the unknown,
  `mu = mu0 (1 + m_mu)`, `rho = rho0 (1 + m_rho)`, read at the mesh's nodes.
  `K` is linear in `m_mu` and `M` in `m_rho`. A model with `1 + m <= 0` at a
  node, in either field, raises `EvaluationError`.
- **Data by mode identity.** The band's top and the list of degrees choose
  once which modes `(n, l)` are data: those in the band in the observed
  record. The forward map predicts those modes at any model, the `n`-th
  eigenvalue of degree `l`, whether or not it has left the band. A
  degree's frequencies are simple (a Sturm-Liouville problem), so overtone
  number labels a continuous, differentiable branch. Data are frequencies
  in mHz.
- **Derivatives.** The derivative of `omega^2` is the mode's energy at each
  node times its quadrature weight, `w^T (K_h - omega^2 M_h) w` for an
  `M`-normalized `w`; the frequency's by the chain rule. The second
  derivative from second-order perturbation theory over the degree's
  discrete modes (one dense eigendecomposition per degree, a few hundred
  unknowns) or, if cheaper, from one banded solve per mode and direction;
  measure both at stage 1 and keep the faster.
- **Degrees in parallel.** The degrees are independent: the forward map,
  its derivative and its second derivative take `n_jobs=` over degrees.
- **The mesh is fixed**, not an option: chosen once, at stage 1, so that
  every mode to 8 mHz (overtone 7) is within a small fraction of the
  noise of its value on a mesh several times finer, and as coarse as that
  allows. The mesh of the planetmodel rule for degree 40 (761 nodes) is
  within 2e-10 of one three times finer; a much coarser one will do.
- **Check.** With PREM's physical dispersion applied through `m_mu`
  (`(2 / (pi Q_mu)) ln(f / 1 Hz)` at each mode's own frequency, PREM's
  transverse isotropy kept for this check alone), the published
  `0T2`-`0T5` are recovered to 1e-5.

## 4. The spaces and the priors

- **Model space.** `pygeoinf.interval.radial.Layered` for each field, with
  breaks at PREM's skeleton boundaries above the core-mantle boundary (ten
  layers: D'', two in the lower mantle, two in the transition zone, the
  low-velocity zone, the lid, two crustal layers); the boundaries do not
  move. The model space is the direct sum of the two. Order 1 in each
  layer: the map needs point values at the nodes (order above one half)
  and nothing more. The space's own length scale is a short floor.
- **Priors.** Per layer and per field independent Sobolev-type Gaussians
  of order 2, so that draws lie in the model space. Scales by what they
  measure: a pointwise standard deviation of 2% for the shear modulus and
  1% for the density, a 1/e correlation length of about 400 km, each read
  off the prior's correlation function, each an option. Layers thinner
  than the length are close to a constant offset each. The two fields are
  independent a priori.
- **Mass and moment of inertia.** With the core held at PREM, the changes
  of the mass, `4 pi int rho0 m_rho r^2 dr`, and of the moment of inertia,
  `(8 pi / 3) int rho0 m_rho r^4 dr`, are two linear functionals of
  `m_rho`, held at zero exactly. The Bayesian parts use the prior
  conditioned on them (covariance `C - C B* (B C B*)^-1 B C`); the set part
  composes the forward map and the properties with the projection onto
  them orthogonal in the model space's metric (section 8).
- **Truth.** PREM plus one draw of the conditioned prior, from the seed,
  shared by every part.
- **Noise.** Independent Gaussian, standard deviation a fixed fraction of
  each mode's frequency on PREM, 0.1% by default: about the size of what
  a radial, non-rotating, elastic model leaves out, coarser than the
  catalogue errors of well-measured modes.

## 5. The properties

Volume averages of each field's relative perturbation over four depth
ranges, each a union of layers: the upper mantle (Moho to 400 km), the
transition zone (400 to 670 km), the lower mantle (670 km to the top of
D''), D''. Eight numbers, the same for every part. The whole mantle's mass
average of the density perturbation is zero under the mass constraint and
is not one of them. The ranges are an option.

## 6. The parts

Each a short script with a `main()`, its figures to `results/`
(`results/quick/` at the quick scale). Every part's figures are its own,
the prior against its answer, titled; no figure sets methods against each
other. Per region, a figure of the shear average against the density
average carries each part's answer.

- **A, the model** (`model.py`). PREM's toroidal spectrum in the band, and
  the published frequencies under PREM's dispersion; the shear and
  density kernels of a few modes (a low and a high fundamental, an
  overtone); the check ladder on the forward map (`check_derivative` with
  the prior as its measure, the second derivative, the adjoint); the
  concavity of the fundamentals along the shear modulus alone and its loss
  once the density moves; the mass and moment kept by the constraint; the
  priors' draws and measured correlation functions; the truth; the cost of
  one forward evaluation, a derivative and a second derivative.
- **B, point** (`point.py`). The MAP model by `Minimization` with
  Gauss-Newton and conjugate gradients preconditioned by the prior's
  covariance, from PREM; its eight averages against the truth; the MAP of
  the problem linearized about PREM beside it, which shows how much the
  nonlinearity matters at these amplitudes; the `BackusGilbert` point
  estimator's averaging kernels for the four depth ranges, each field's.
- **C, measure** (`bayesian.py`). The `LaplaceApproximation` at the MAP,
  low rank and exact (its rank is at most the number of data);
  `MonteCarloEstimator` with `Chains(HMC(...))` and the Laplace Gaussian as
  its reference, a process per chain; the marginals of the eight averages
  and, per region, the joint shear-density figure where the trade-off
  shows.
- **D, set** (`sets.py`). First the linear Backus-Gilbert brackets of the
  problem linearized about PREM (`LinearizedFeasiblePropertySet`), which
  need no claim. Then `NonlinearBackusGilbertParker` on the 95% ambient
  ellipsoid (section 8): the local search, the certificate, the
  convexified dual and the search over cells, with the certified claim
  (section 7) and then the library's `SampledRemainder` on the same cells.
  The brackets on the eight averages against the truth; per region, the
  outer shear-density set from supports on a fan of directions; what the
  certified bracket costs against the estimated one, in width and in
  time.

## 7. The certified claim

A `RemainderBound` of the app's own in `src/claim.py`, moved into the
library only if a second problem wants it. It rests on one structure:
`K` and `M` are sums of positive semidefinite pieces, one per quadrature
node, each scaled by `1 + m` at its node.

1. **Nodal bound.** On a cell, `|h|` at each node is at most the cell's
   radius times the norm of the node's point-evaluation representer, in
   the cell's metric: a finite list of numbers, computed once per metric.
   With the center's own `1 + m`, this bounds the relative change `eps` of
   each field at every node.
2. **Eigenvalue enclosures.** Then `(1 - eps_mu) K_c <= K <= (1 + eps_mu)
   K_c` and likewise `M` in the Loewner order, so by Courant-Fischer every
   eigenvalue over the cell lies within the corresponding factors of its
   value at the center, and so do the gaps to the neighboring overtones.
3. **Second derivative.** The second derivative of the `n`-th eigenvalue
   is a sum over the other modes of squared couplings over eigenvalue
   differences, with a mass term. The positive semidefinite structure
   bounds each coupling in the energy norm, which makes the sum converge
   independently of the mesh, to about `2 eps^2 lambda_n` times the larger
   gap ratio `lambda_(n+-1) / |lambda_(n+-1) - lambda_n|`, plus the mass
   terms. Derive it exactly, with every constant, in `IMPLEMENTATION.md`;
   check it against the second derivative itself on random cells before
   using it.
4. **What it gives.** For each datum, an interval for its remainder on a
   cell, by Taylor's theorem with the frequency's chain rule, shrinking
   like the radius squared as cells are split: a box in the data space,
   as `remainder_set`. And the curvature bound over the ellipsoid that the
   certificate and the dual need, `curvature_bound`. Along the shear
   modulus alone the fundamentals are concave, and their remainder's sign
   is known: keep it where it tightens the box.

The claim is certified in exact arithmetic, like the library's own.

## 8. The set prior

The 95% `ambient_ball` of the Bayesian prior, with an operator that weights
each field by its prior size, and its inverse, so that the set is an
`Ellipsoid` with a covariance, which the certificate and the dual take. A
single ball in the direct sum's norm would let the density take most of
its radius. The density's block of the weighting is a multiple of its own
space's metric, so the projection that keeps the mass and moment is
orthogonal in the ellipsoid's metric as well. The level is an option.

## 9. Scales and costs

| | quick | full |
|---|---|---|
| degrees | 2 to 20 | 2 to 40 |
| band's top | 3 mHz | 5 mHz |
| modes | 37 | 103 |
| chains, samples each | 4, a few hundred | 4, about a thousand |

Measure each part's cost at stage 1 and cut the data back (degrees, band)
wherever the whole run would exceed about ten minutes at the full scale;
quick runs in two or three.

## 10. Layout

```
miniapps/toroidal_modes/
  BRIEF.md  README.md  IMPLEMENTATION.md
  model.py  point.py  bayesian.py  sets.py  run_all.py
  src/__init__.py
  src/scale.py        the scale and its presets
  src/common.py       the command line and figure helpers
  src/toroidal.py     the solver: stiffness, mass, banded eigenproblems,
                      kernels, second derivative; NumPy and SciPy, no
                      library objects
  src/problem.py      the layered spaces, the priors, the constraint, the
                      forward operator wrapping the solver, the properties
  src/experiment.py   the truth, the data and the noise, shared by the parts
  src/claim.py        the certified remainder class
tests/test_miniapp_toroidal_modes.py   fast: the solver and the claim's
                                      bounds; slow: every part below quick
```

## 11. Order of work

1. **The solver, the spaces, the priors, the constraint and part A**: the
   mesh fixed, the second derivative's two routes measured, every part's
   cost estimated. Review.
2. **Part B.** Review.
3. **Part C.** Review.
4. **The certified claim and part D**: the bound derived, written into
   `IMPLEMENTATION.md`, checked on random cells, then used. Review.
5. **The documents**: README (results shown and what they mean, no
   development narrative), IMPLEMENTATION (library usage and the claim's
   derivation), the mini-apps README's row; `run_all.py` and the test; the
   quick run, then the full run.

## 12. Out of scope

- Spheroidal modes, a fluid core, rotation, ellipticity, attenuation.
- Moving boundaries; transverse isotropy as an unknown.
- Real data.
- The nonlinear-set tutorial, which follows the app as its reduced
  version (shear modulus alone, fundamentals only, a few degrees).
