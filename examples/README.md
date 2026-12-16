# Examples

Scripts meant to be read in order. The early ones are short, one idea each;
the later ones are worked problems on real geometries, longer because the
problem is. Every one runs on its own:

```
poetry run python examples/05_derivative_and_gradient.py
```

They are executed by the test suite, so an example that stops working is a
failing test rather than a surprise later.

## The sequence

**Spaces and operators**

| | | |
|---|---|---|
| 1 | `spaces` | vectors are raw backend objects; the space does the arithmetic |
| 2 | `coordinates` | a basis is a capability, not a requirement; the Gram matrix |
| 3 | `operators` | adjoints, and where the metric enters |
| 4 | `traits` | structure that survives the algebra |
| 5 | `derivative_and_gradient` | **the one to read twice** |
| 6 | `nonlinear` | `at()`, and why value and derivative come together |
| 7 | `no_coordinates` | a Hilbert space whose vectors are Python lists: conjugate gradients and a Gaussian run on it, and what needs coordinates refuses it by name |

**Numerics**

| | | |
|---|---|---|
| 8 | `solvers` | coordinate-free Krylov; declared preconditions |
| 9 | `functional_calculus` | `f(A)` without a matrix |
| 10 | `randomized` | low-rank factorization and trace estimation |
| 11 | `optimization` | why working in the metric changes the iteration count |
| 12 | `evaluation_failure` | a forward that cannot converge raises, a line search backs out, and an optimizer with nowhere to retreat returns its state instead of losing it |

**Measures**

| | | |
|---|---|---|
| 13 | `measures` | Gaussians, sampling, pushforward |
| 14 | `joint_law` | direct sums, and the joint law of model and data, linear and nonlinear |
| 15 | `correlated_product` | two fields tied through their latent noise: marginals unchanged, the cross-covariance `R_ij L_i L_j*`, and a field never measured informed through `R` alone |

**Sets**

| | | |
|---|---|---|
| 16 | `sets` | a convex set, its indicator and its support function as one object; proximal operators as geometry |
| 17 | `subspaces` | projectors, kernels, and linear constraints |
| 18 | `sets_in_three_dimensions` | convex sets drawn solid: an inscribed hull of supporting points, voxel rasters, and a 3-D slice of a 4-D ellipsoid checked against the exact one |

**Function spaces meet data**

| | | |
|---|---|---|
| 19 | `fields` | circles, tori, boxes, spheres |
| 20 | `observation` | where a function space meets an instrument |
| 21 | `flexure` | a coefficient that varies in space, and a picture of it |

**Inference: a point, a measure, a set**

| | | |
|---|---|---|
| 22 | `forward_problem` | the forward problem and its posterior, end to end on a small problem |
| 23 | `point_estimates` | least squares, the minimum-norm model and Backus-Gilbert, each once, as tools inside the methods that quantify uncertainty |
| 24 | `tomography` | a Bayesian inversion on the sphere, end to end |
| 25 | `low_rank_posterior` | the posterior as the prior corrected in the few directions the data inform: the eigenvalues, the rank, and a draw at the cost of a prior draw |
| 26 | `distributions` | looking at the answer: marginals and corner plots |
| 27 | `coupled_fields` | two unknowns, one shared physical chain |
| 28 | `preconditioning` | making a large solve finish, with a surrogate |
| 29 | `mixture` | a prior that cannot make up its mind, and a bimodal posterior |
| 30 | `feasible_set` | the third kind of answer: what the data cannot rule out, under a prior measure hardened into a ball and into an ellipsoid |
| 31 | `nonlinear_map` | when the forward map is not linear: the MAP estimator, and the Laplace approximation on it, full and low-rank |
| 42 | `nonlinear_feasible_set` | a set answer when the forward map is not linear: the linearized set, a local search and a search over cells compared, on two parameters drawn whole and on a field whose feasible models come in several parts |
| 43 | `nonlinear_ray_tomography` | a certified set on a function space: travel times through the exponential of a field, whose curvature no finite set of directions holds; the remainder bounded through the cell's reach at each node, and one cell whose slabs the data narrow; beside it, over the whole prior, a certificate of global optimality after a local search and a convexified dual |

**Spaces whose structure varies**

| | | |
|---|---|---|
| 32 | `varying_length_scale` | a correlation length that varies along an interval of the line, the padding that makes it possible, and a prior calibrated by a field |
| 33 | `disk` | a field on an annulus, drawn whole, and the variance surface data remove |
| 34 | `mantle` | a field in a mantle, cut three ways to be seen: a shell, a section by any plane, a profile; and what surface data do not reach |
| 35 | `density_profile` | a function of radius under `r² dr`: a planet's density from its mass and moment of inertia, and why they say nothing of the centre |
| 36 | `layered_planet` | fields that are smooth in each layer and jump between them: a direct sum of spaces that knows its layers are adjacent, data of three kinds at once, and continuity by conditioning |
| 40 | `flat_layers` | the disk and the ball laid flat: a strip and a slab, Fourier across and spectral elements in depth, a prior drawn as a depth section and as lateral maps, and how far down surface data reach |
| 41 | `layered_flat` | flat layers stacked in depth: a sediment over a basement, independent and so free to jump, then welded by conditioning on a vanishing jump; surface data say nothing of the basement until the layers are welded |

**Sampling**

| | | |
|---|---|---|
| 37 | `sampling` | the sampling moves, run by the Monte Carlo estimator, on a posterior with two modes: which chains cross the barrier, how the diagnostics say so, and tempering's evidence |
| 38 | `sampling_discretization_invariance` | one nonlinear problem on four grids: pCN, MALA and HMC accept at the same rate and settle on the same step on every one, while a random walk stops moving as the grid is refined |
| 39 | `splitting_schemes` | `HMC` taken apart into its dynamics, splitting scheme and correction, the same chains by hand, and two other words for the same dynamics: all second order, with error constants and stability ranges that decide what a gradient buys |
| 49 | `variational_inference` | the posterior approximated by the prior pushed through a fitted map: on a linear problem on a circle a Gaussian whose divergence from the exact posterior is computed exactly and recovered from the free energy, and on the quadratic scalar problem of 37, offset to where its two modes merge into example 50's flat-topped posterior, a fit within a few thousandths of a nat of the evidence, beside pCN |
| 50 | `variational_discretization_invariance` | one nonlinear datum on a circle at 32, 256 and 2048 points, its posterior unimodal but flat-topped: a `MeasureFamily` on the datum's smooth average, with three nats of contrast, fits with the same nine parameters, the same exact determinants and the same free energy on every grid, within a hundredth of a nat of the evidence; and the map fitted on the coarsest grid, used unchanged on the finest |
| 51 | `variational_measure_families` | one posterior with two modes, on two averages of a field on a circle, known by quadrature, fitted with `MeasureFamily` objects that differ in one property at a time: contrast from a Gaussian to four `tanh` stages, independent coordinates, a coarse resolution, a support of Laplacian modes that misses the averages; each family's divergence from the posterior exact, beside its parameter count, its sampling bias and its support's diagnostic |
| 52 | `variational_reference_for_pcn` | a variational fit as pCN's reference, on the two-mode problem of 37: pulled back through the fitted map, the posterior is a target on which pCN moves as on the prior wherever the fit is right; the fit holds nearly all its mass in one mode, but where the Laplace reference never leaves its mode, the chains on the pullback cross between them and correct the fit's bias, slowly, as their diagnostics warn |

**Systems that evolve**

| | | |
|---|---|---|
| 44 | `damped_wave_assimilation` | a damped wave on a circle, driven by noise and observed at a few points as it evolves: the whole record posed as one inverse problem, its weak-constraint posterior exact, and what taking the model as exact claims instead |
| 45 | `kalman_filter_and_smoother` | the same record taken one observation at a time: the Kalman filter and smoother against the batch posterior they equal, what each of three ways of holding the covariance costs, and why a low-rank one keeps a background |
| 46 | `ensemble_filters` | filters that carry an ensemble of states and one that linearizes: the two forms of the ensemble Kalman filter against the exact filter on a field carried around a circle, what a small ensemble gets wrong and what a taper of its covariance restores, and the extended and ensemble filters on the Lorenz-96 system, their error against the observations' and their spread against their error |
| 47 | `particle_filters` | a filter that weighs its states and assumes no Gaussian: a number seen through its square, whose law has two modes that the particle filter holds, with the spread of its masses and its evidence from seed to seed, against the exact answer on a grid and the single hump of the Kalman-type filters; and the Lorenz-96 system with more and more of its variables observed, over five records, where the effective sample size of the bootstrap filter falls to about two of four hundred, the optimal proposal keeps about a tenth, and an ensemble Kalman filter with a tenth of the members is as good or better once ten or more variables are observed |
| 48 | `set_membership_filter` | a filter given bounds in place of probabilities: a damped oscillator whose initial state, force and reading errors are each known only to lie within a bound, and at each time an ellipsoid certain to hold its state, over twenty records with the unknowns uniform within their bounds and twenty with the force at its bound; beside it the 95 % ellipse of a Kalman filter given Gaussians of the same variances, in the first family a sixth of the area and holding the state about as often as it says, in the second holding it less than half the time; and the size of the sets under the two criteria an ellipsoid is chosen by |

## The ones with optional dependencies

Each skips without what it needs. The list is the one `tests/test_examples.py`
enforces, so it cannot drift from what actually runs.

| needs | examples |
|---|---|
| `pyshtools` | 20, 26, 28, 34 |
| `cartopy` | 21, 24, 27, 30, 34 |

```
poetry install --extras sphere
```

Examples 21, 24, 27 and 30 draw coastlines, which makes cartopy fetch a
Natural Earth shapefile the first time; after that it is cached.

## Finite elements

A finite element space is the case the design was built for -- the mass
matrix *is* the Gram matrix, an assembled bilinear form *is* a Galerkin matrix,
and an assembled linear form *is* a derivative rather than a gradient. Through
MFEM, it is a mini-app rather than an example: `miniapps/mfem/`
wraps an MFEM function space as a Hilbert space, with and without
coordinates, and wraps an MFEM solve as an operator on the library's own
periodic box.

## If you read only one

Number 5. The distinction between a derivative and a gradient is the reason
most of the rest of the design looks the way it does, and it is the mistake the
library exists to make hard.
