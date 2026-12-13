# The mantle from its toroidal modes

How the app is built on the library is walked through in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## What it is

The classical nonlinear problem of Backus and Gilbert: eigenfrequencies to
structure. The toroidal free oscillations of a spherically symmetric,
isotropic, non-rotating, elastic mantle, PREM's without its ocean, from the
core-mantle boundary to the surface, observed with errors; the mantle's
shear modulus and density that produced them. Real geometry, synthetic data:
the truth is PREM perturbed by a draw of the prior.

**The model.** A toroidal mode of degree `l` is a tangential displacement
`W(r)` times a vector spherical harmonic; its frequency is an eigenvalue of
the mantle's stiffness against its mass, computed by spectral elements on a
fixed mesh of 149 nodes, which agrees with one of nearly eight times its
elements to 1e-9 for
every mode to 8 mHz and degree 40. With PREM's own anisotropy and physical
dispersion put back it gives PREM's published frequencies of `0T2`-`0T5` to
1.4e-5. The derivatives are exact for the discrete problem: the first from
each eigenvector, the second by perturbation theory.

**The unknowns** are relative perturbations of the shear modulus and of the
density, `mu = mu0 (1 + m_mu)` and `rho = rho0 (1 + m_rho)`, each a radial
profile on PREM's ten layers above the core that may jump at each of their
boundaries. The density is held to keep the mantle's mass and moment of
inertia, which gravity already fixes: it can be moved about, not added or
removed.

**The data** are the frequencies of the modes, at a set of degrees, whose
observed frequency lies below a band's top, each with an error of 0.1% of
its frequency: about what a radial, non-rotating, elastic model leaves out.
The modes are identified once, and the forward operator predicts the same
modes at any model, whether or not they leave the band.

**The question** asked of every answer is eight numbers: the average of each
field's perturbation over four depth ranges, D'' (the bottom 150 km), the
lower mantle (670 km to D''), the transition zone (400 to 670 km) and the
upper mantle (the Moho to 400 km).

**The priors**, on each layer and each field independent Gaussians with a
measured 1/e correlation of 400 km in the lower mantle and pointwise
standard deviations of 2% for the shear modulus and 1% for the density; the
density's conditioned on the mass and moment. The set answers take the
ellipsoid holding 95% of it, in the norm that weights each field by its
prior size.

## Run

```
python run_all.py            # every part, full scale, about 8 minutes
python run_all.py --quick    # every part, quick scale, about 3 minutes
python model.py --quick      # one part
python sets.py --help        # every option, with its preset values
```

Figures go to `results/` (`results/quick/` at the quick scale).

| option | quick | full |
|---|---|---|
| `--degrees` | 2 to 20 | 2 to 40 |
| `--band` (mHz) | 3: 37 modes | 5: 103 modes |
| `--noise-fraction` | 0.001 | 0.001 |
| `--shear-std`, `--density-std` | 0.02, 0.01 | 0.02, 0.01 |
| `--jump-fraction` | none | none |
| `--chains`, `--samples`, `--burn-in` | 4, 300, 100 | 4, 600, 200 |
| `--set-jobs` | 4 | 4 |

More data are a matter of `--degrees` and `--band`: to 8 mHz and degree 40
the fixed mesh holds every mode, 226 of them, far inside the noise; a run
that asks for modes it does not hold that well is refused with the reason.
`--jump-fraction` correlates the layers (below).

## The parts

### A, the model (`model.py`)

PREM's spectrum and the data chosen from it; the published frequencies; the
shear and density kernels of a few modes; the check ladder on the forward
operator, its derivative to 1e-7, its second derivative to 1e-7 and the
adjoint to rounding, with a Taylor table that falls as the step squared;
the priors' draws, standard deviations and measured correlations, and the
truth.

Along the shear modulus alone the fundamental modes' frequencies are
concave, the stiffness being linear in it and the mass fixed: no datum
curves upward along any of twenty draws. Along the density alone some do:
at the full scale a third of the fundamentals' values and half the
overtones', and along both fields together a few per cent. The
conditioned density prior is not the one it was made from: its
correlation falls to 1/e at 244 km in the lower mantle and its standard
deviation there to 0.7%, since the mass and moment take two directions out
of it.

### B, point (`point.py`)

The MAP model, by Gauss-Newton preconditioned by the prior's covariance,
in five iterations; the MAP of the problem linearized about PREM; and the
Backus-Gilbert estimator's averaging kernels on the linearized problem,
each average's kernel for each field against the box it is meant to be.

| scale | chi² per datum: PREM, MAP, truth | linearized MAP from the MAP |
|---|---|---|
| quick | 4.0, 0.94, 1.25 | at most 0.01 prior sd |
| full | 5.2, 0.89, 1.03 | at most 0.02 prior sd |

At these amplitudes the problem is nearly linear: the linearized answer is
the nonlinear one to a hundredth of a prior standard deviation. The kernels
show what the modes resolve: the lower mantle's and the upper mantle's
shear modulus, roughly their boxes; the lower mantle's density as a broad
average across it; the density of the transition zone and the upper mantle
hardly, their kernels reaching into the lower mantle, to which the mass and
moment tie them; D'' in neither field; and the density leaking into the
shear averages, most in the upper mantle. On the models that keep the mass
and moment a density kernel is defined only up to the two constraint
kernels, and each is drawn in its form closest to its target.

### C, measure (`bayesian.py`)

The Laplace Gaussian at the MAP and Hamiltonian Monte Carlo about it, four
chains in processes of their own; the posterior of the two fields, the
eight averages' marginals and, per depth range, shear against density.

| scale | acceptance | R-hat | effective sizes | sampled sd / Laplace sd |
|---|---|---|---|---|
| quick | 1.00 | ≤ 1.003 | 999 to 1228 | 0.93 to 1.02 |
| full | 1.00 | ≤ 1.001 | 2100 to 2539 | 0.99 to 1.03 |

The posterior is Gaussian to the sampler's resolution, which is what a
nearly linear problem gives. At the full scale the lower mantle's shear
average is known to 0.13% against a prior 1.09%, its density average to
0.07% against 0.16%; D'' learns little of either. The trade-off between the
fields is clearest in the transition zone, a correlation of -0.33 between
its shear and density averages. The truth's density average there is a
2.6 prior standard deviation draw, and lies 2.3 posterior standard
deviations from the posterior mean.

### D, set (`sets.py`)

Brackets on the eight averages over every model of the prior's ellipsoid
that fits the data to within the noise ball: the problem linearized about
PREM; the nonlinear problem on the library's claim about the remainder,
estimated from samples; and the nonlinear problem on a claim proved from
the structure of the eigenproblem, so that every outer value is a bound.

| scale | estimated claim | certified claim | certified box over the largest remainder met: median, least |
|---|---|---|---|
| quick | 16 of 16 brackets closed | none narrower than the ellipsoid's reach | 7700, 2500 |
| full | 16 of 16 closed | none narrower than the ellipsoid's reach | 6500, 2500 |

The estimated brackets close, close to the linearized ones; the truth lies
in every bracket of every kind. The certified claim holds every remainder
it was tested on, and bounds them a few thousand times too loosely: it runs
through the largest value a node can take over a cell, which a ball of the
model space lets spike far beyond the prior's draws, and it bounds each
mode's coupling to the others at its worst. Over the ellipsoid that leaves
some of the modes' gaps unresolved (ten of 37 at the quick scale) and a
curvature bound too large for the dual to use, so every certified bracket is the ellipsoid's own reach: here
certainty costs everything the data say. A tighter claim needs bounds on
how far the eigenvectors move over a cell; see IMPLEMENTATION.md.

## Correlated layers

`--jump-fraction f` conditions each field's prior on its jump at every
layer boundary being zero to within `f` of its pointwise standard
deviation, and penalizes the jumps in the set part's metric alike. The
layers become correlated, the thin ones tied to their neighbors: at
`f = 0.1` each field's prior has an effective number of parameters of 8.4
rather than 12.6, of 60 components, and its standard deviation in the thin
layers falls to as little as 0.9%. The set part's ellipsoid is that prior's
ambient one in the same metric, its reach along every average 0.72 of
the independent layers': the brackets narrow with it, the lower mantle's
shear average to [-1.41, +1.05]% at the quick scale. The posterior ties the
upper mantle's two averages more closely, a correlation of +0.49 against
+0.35. The certified claim still bounds no more than the ellipsoid: two of
the 37 modes' gaps stay unresolved over it, which is enough.

## Costs

The full scale's run takes about 8 minutes: parts A and B seconds, part C
about 3 minutes (the chains), part D about 5 (the estimated claim's sixteen
support solves, about 45 s each, on four workers). A forward evaluation of
103 modes takes 18 ms, with its derivative 19 ms; a second derivative in a
direction 61 ms at a new model and 8 ms in each further one.
