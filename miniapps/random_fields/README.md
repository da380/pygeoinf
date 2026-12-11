# Gaussian random fields on a coastal domain, through MFEM

How the app is built on the library is walked through in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## What it is

Matérn Gaussian random fields built by the SPDE method, as library measures
on a finite element space of a coastal domain, with MFEM in C++ bound by
nanobind. The domain is a channel 3200 km by 1600 km of sea, periodic east to
west, with straight coasts to north and south, two continents (one with a
bay and a headland, one leaving a 100 km strait to the north coast) and an
island of radius 130 km. Each continent and the island is a block of the
mesh mapped onto its coast like a cubed sphere onto a sphere, with the coast
cubic: no mesh generator is involved.

**The space** is the Sobolev space `H^{5/4}` of the sea, its own length
`ℓ_s = 25` km. Its order is above one, so a value at a point is bounded on
it, and below three halves, so continuous finite elements lie in it and it
carries no boundary condition: every coastal treatment of a prior is a
measure on the same space. It is a `HilbertSpace` with no coordinates whose
vectors live in C++; its Gram product and Riesz map are rational functions
of one elliptic operator, each term a shifted solve by multigrid, the terms
on threads.

**The priors** solve `A^{(ν+1)/2} u = η W` with `A = 1 − div(Θ grad)`, `Θ =
ℓ² I` when isotropic, `W` white noise; their covariance is trace class on the
space exactly when `ν > 5/4`. The SPDE needs a condition at the coast, and
the condition distorts the prior there: the app measures four (Neumann,
Dirichlet, Robin with the library's own rule, and the SPDE of the whole
torus restricted to the sea), and builds a prior whose correlations run
along the coast.

**The inverse problem**: a field read as sea-level anomaly, a draw of that
coast-following prior at `ℓ = 100` km, `ν = 5/2`, `σ = 10` cm, observed by
tide gauges just off the coasts (2 cm of noise) and by altimetry tracks
crossing the channel at 60 degrees (3 cm). The answers are Bayesian only,
because the app is about priors; the `mfem` app shows the point and set
answers on a finite element space.

## Build and run

The extension needs MFEM, which `miniapps/install_mfem.py` downloads,
checks and builds into `miniapps/external/` (git ignores it), with CMake and
a C++17 compiler:

```
python miniapps/install_mfem.py                # MFEM 4.10, serial, OpenMP
python miniapps/sea/build.py                   # the shared extension, into sea/
python miniapps/sea/build.py --check
cd miniapps/random_fields
MPLBACKEND=Agg python run_all.py               # every part, full scale (about 52 min)
MPLBACKEND=Agg python run_all.py --quick       # every part, small scale (about 6 min)
MPLBACKEND=Agg python posterior.py --quick     # one part; likewise ladder.py,
                                               # boundary.py, anisotropy.py,
                                               # evidence.py
```

Every script takes `--quick` or `--full` (the default) to pick a preset,
then every field of the scale as an option of its own name, and `--outdir`;
`--help` lists them. The ones that set the cost:

| option | quick | full |
|---|---|---|
| `--refinements` (the mesh) | 1: `h = 50` km, 8.8k sea degrees of freedom | 2: `h = 25` km, 34k |
| `--gauges`, `--tracks`, `--track-spacing` | 12, 4, 140 km: 63 data | 20, 8, 80 km: 167 data |
| `--samples` (draws a sampled map) | 60 | 150 |
| `--rank` (the low-rank posterior) | 30 | 40 |
| `--evidence-lengths`, `--evidence-smoothness` | 80 120, 2 3 | 60 80 100 120, 1.5 2 2.5 3 |
| `--evidence-refinements` | 1 | 1 (the quick mesh) |
| `--threads` | 4 | 4 |

`--no-lazy` makes the backend compute every Riesz map and Gram product the
library asks for (section A). Figures go to `results/` (`results/quick/` at
the quick scale), which git ignores, titled with the app and the part. The
times are for four threads on a laptop. The test is
`tests/test_miniapp_random_fields.py`, marked `slow` and skipped without the
extension: it tests the app's own pieces, builds the quick scale through the
same command line and runs every part at it. The shared pieces (the map, the
space, the rational functions, the places, threads) are tested on small
meshes in `tests/test_miniapp_sea.py`.

## The parts at the full scale

### A, the ladder (`ladder.py`)

The coarse mesh has 1168 elements; its worst Jacobian determinant is 0.39 of
its mean, and its coasts lie within 9 m of their curves. The working level
has 18688 elements and 34493 sea degrees of freedom.

- **The space.** `check_space` passes to `1.3e-13`; the Riesz map of the Gram
  product returns its argument to `5.9e-12`; point evaluation's adjoint holds
  to `4.7e-16` and the prior's factor's to `1.0e-12`; `check_white_noise`
  and `check_measure` pass on a small torus.
- **The rational functions** need 12 to 17 terms for an error of at most
  `2.2e-10` on spectra up to `1.27e4`; `A^{-1/2}` by its rational function
  agrees with the library's Lanczos `operator_power` to `6.2e-12`.
- **A value at a point** has a norm of 0.0106, 0.0142, 0.0172 and 0.0193 in
  `H^{5/4}` as the mesh goes from 100 to 12.5 km, rising slowly to the
  plane's 0.0226; in `L²` it grows like `1/h`, from 0.017 to 0.189: it is
  bounded on the space and not on `L²`.
- **The bare torus** against the library's exact measure on the periodic
  box: the covariance along three rays agrees to `3.9e-3`, `4.2e-4`,
  `5.3e-5` and `6.8e-6` of the variance on the four meshes (isotropic), and
  to `5.5e-3` down to `7.8e-6` with a constant anisotropy.
- **The shortcut.** One data-space product `A Q A* e` costs 19 solves and
  0.39 s with representers held as their loads, and 44 solves and 0.69 s
  with every Riesz map and Gram product computed, the two agreeing to
  `6.9e-13`: the library's operators are right either way, and the backend
  skips the pair that cancel.

Figures: `ladder_mesh.png` (the coarse mesh's sea and land, and the working
level near the island and the strait), `ladder_torus.png` (a value at a
point under refinement, and the bare torus against the exact measure),
`ladder_rational.png` (the rational approximations' errors).

### B, the boundary (`boundary.py`)

The variance over `σ²` at a straight coast, on the channel alone, against
the image solutions (`1 ± ρ(2d)`, `ρ` the Matérn correlation):

| coast | at the coast | at 100 km | largest difference from the images |
|---|---|---|---|
| Neumann | 2.000 | 1.586 | `1.0e-5` |
| Dirichlet | 0.000 | 0.414 | `5.6e-6` |
| the extension | 1.000 | 1.000 | `4.6e-6` |
| Robin, `c = 0.7` | 0.502 | 0.925 | no closed form |

Round the island, against the library's own annulus (`pygeoinf.disk`) with
the same conditions: Neumann 1.410 at the coast, Robin 0.830, each within
`3e-5`. The library's Robin rule is set for an operator's first power; for a
covariance `A^-(ν+1)` it halves the variance at a straight coast, and the app
reports that rather than calibrating it. The extension is stationary to the
discretization (its exact variance at 40 random points of the sea lies in
`[0.9999, 1.0000]`), but correlates across land: beside the headland, the
covariance with a point on its far side is 0.185 of the variance under the
extension and 0.022 under Robin.

Figures: `boundary_profiles.png` (the profiles against their references),
`boundary_std.png` (each treatment's standard deviation on the main map,
sampled, and for the extension `σ` to the discretization), `boundary_headland.png` (the covariance beside the headland, the
extension's over land).

### C, the coast-following prior (`anisotropy.py`)

A coast potential `ψ`, one solve of `(1 + L_c² Δ) ψ = 0` (`Δ = −div grad`, the
positive Laplacian) with `ψ = 1` on every
coast (`L_c = 150` km), gives `Θ = ℓ² I + (ℓ_∥² − ℓ²) L_c² ∇^⊥ψ ∇^⊥ψᵀ`: the
cross-shore length `ℓ = 100` km everywhere, the along-shore length 250 km at
a straight coast, fading offshore. A weight `(det Θ)^{1/4} / ℓ` on the
factor keeps the variance at `σ²` where `Θ` is constant; where it varies the
variance well offshore runs from 0.85 to 0.99 of `σ²` (median 0.94), against
0.98 to 1.03 for the isotropic prior.

The coast alone changes an isotropic prior's correlations (at the straight
coast the distance to half the variance is 207 km along the shore and 298
across, against 233 in open water), so the stretch the tensor makes is
measured against the isotropic Robin prior at the same place:

| place | stretch along the shore | `Θ`'s own `ℓ_∥ / ℓ` there |
|---|---|---|
| 30 km off the straight coast | 1.80 | 2.09 |
| 30 km off the headland | 1.81 | 2.26 |
| open sea | 1.04 | 1.02 |
| 30 km off the island | over 2.8 (reaches round the island) | 2.17 |

At the straight coast and the headland the field is stretched less than
its local `Θ` says, because a covariance averages `Θ` over a correlation
distance, wider than the coastal band; round the island the correlation
follows the coast all the way round, further than `Θ`'s length there.

Figures: `anisotropy_field.png` (`ψ` and `Θ`'s ellipses), `anisotropy_draws.png`
(a draw of each prior from the same white noise, and the sampled standard
deviation), `anisotropy_places.png` (the covariance at the four places).

### D, the posterior (`posterior.py`)

167 data: 20 gauges and 147 samples along 8 tracks. The posterior's normal
equations are solved in the data space by Cholesky: the matrix is formed
once (167 covariance applications), and every later solve in the data space
is a pair of triangular solves: a posterior draw then costs a prior draw and
one covariance application, where conjugate gradients would iterate again
for every draw.

- **The mean** is within 4.4 cm of the truth (root mean square over the map),
  whose own size is 11.6 cm; the truth lies within two posterior standard
  deviations at 95% of the map's points.
- **The standard deviation**, sampled with 150 draws: from 6.1 to 12.9 cm under
  the prior, from 1.3 to 8.8 cm under the posterior, smallest along the
  tracks and at the gauges.
- **Two regional averages** over discs of radius 40 km, exactly:

  | region | truth | prior | posterior | low rank (40) |
  |---|---|---|---|---|
  | the bay | -9.3 | 0 ± 8.9 | -6.4 ± 2.0 | -6.8 ± 2.2 |
  | open water | -16.8 | 0 ± 9.6 | -19.8 ± 6.1 | -15.4 ± 6.3 |

- **The low-rank posterior** at rank 40: 71 of the 167 eigenvalues of the
  prior-preconditioned misfit Hessian are above one, the largest 202; at the
  six points where an ascending and a descending track sample the same
  place the data are taken twice, and six eigenvalues are zero. The randomized eigenvalues agree
  with the exact ones, read from the data-space matrix, to `2.2e-3`; rank 40
  keeps 52% of the variance the data remove, and its standard deviation is
  1.17 times the full posterior's (median).

Figures: `posterior_data.png` (the data over the truth), `posterior_fields.png`
(the truth and the posterior mean; the prior's and the posterior's standard
deviation), `posterior_regions.png` (the regional marginals),
`posterior_low_rank.png` (the spectrum and the low-rank posterior's standard
deviation against the full one's).

### E, the evidence (`evidence.py`)

The same data, the priors on the quick mesh. The log evidence against the
best of all (a difference of 3 is a factor of 20):

| `ℓ` (km) | `ν = 1.5` | 2 | 2.5 | 3 |
|---|---|---|---|---|
| 60 | -37.2 | -27.4 | -21.2 | -17.6 |
| 80 | -22.2 | -14.0 | -10.1 | -9.1 |
| 100 | -12.9 | -7.2 | -6.4 | -9.3 |
| 120 | -7.5 | -5.0 | -8.3 | -16.4 |

At the truth's `ℓ` and `ν`: the extension 0, the coast-following Robin prior
(the truth's own family) -0.05, the isotropic Neumann -5.5, the isotropic
Robin -6.4. The data rank the coast's treatment and the anisotropy as well
as the scale and the smoothness; between the extension and the truth's own
family this one truth does not decide (at the quick scale, another draw of
the truth, the coast-following prior leads the extension by 1.8). Computing
the evidence on the quick mesh moves these differences by a few hundredths
(measured on the quick design, one refinement against none).

Figure: `evidence.png` (the grid and the four priors at the truth's `ℓ` and
`ν`).

## Choices

- **The Robin constant** is the library's, not calibrated; what it leaves is
  measured (section B).
- **The solver** is a direct one in the data space, set explicitly: the data
  are few and each application is expensive. The library's default,
  conjugate gradients, suits many data and a mean alone.
- **The evidence** costs two covariance applications a datum for each prior:
  the library's dense log-determinant probes the data-space matrix again,
  not keeping the one the Cholesky solver formed.
- **Sampled maps** carry a relative error of about `1 / sqrt(2 samples)`, 6%
  at the full scale; every number in the tables above that is not called
  sampled is exact.
- **Part D at the full scale** takes 28 minutes, most of it the 450 draws of
  the three sampled maps and the low-rank decomposition; `--samples`,
  `--rank` and the data's options lower it.

| file | what it is |
|---|---|
| `src/data.py`, `src/experiment.py` | the instruments and the regions; the truth and the data |
| `src/scale.py` | the scale and its presets |
| `ladder.py`, `boundary.py`, `anisotropy.py`, `posterior.py`, `evidence.py` | parts A to E |
| `run_all.py` | the parts in order |

The rest is the mini-apps' shared coastal code, in `miniapps/sea/`, which
the app's package `src` takes in as its own modules (`src.space`,
`src.priors`, ...):

| file in `miniapps/sea/` | what it is |
|---|---|
| `space.py` | `SeaSpace`, `H^s` and `L²` of the sea over the extension's vectors; point evaluation; the plotting grid |
| `priors.py` | Matérn priors by the SPDE method, the four coasts and the coast-following tensor |
| `rational.py` | fractional powers by AAA in partial fractions, with their guards |
| `domain.py` | the maps: the main one, the channel, the island, the bare torus |
| `coast.py` | the coast potential and its tensor |
| `places.py` | the gauge and track places |
| `common.py` | the command line built from a scale, and the figures |
| `cpp/`, `build.py` | the C++ core (mesh and map, hierarchy, shifted solves and multigrid, fields, priors, point location, the coast), its nanobind binding, and the build |
