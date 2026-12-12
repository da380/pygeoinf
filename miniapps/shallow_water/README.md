# Shallow water on the coastal sea, and the ensemble Kalman filter

How the app is built on the library is walked through in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## What it is

A twin experiment for `pygeoinf.assimilation` on the random-fields app's
map: a channel 3200 km by 1600 km of sea, periodic east to west, with two
continents and an island.

**The model** is nonlinear shallow water on an f-plane (`f = 1e-4` per
second), with linear bottom friction (a damping time of three days) and a
wind stress, over a shelf along every coast: the depth at rest runs from
25 m at the coast to 186 m where the sea is widest, built from the
random-fields app's coast potential. It is discretized by discontinuous
Galerkin of order 2 in MFEM, with a Rusanov flux of the app's own and the
coasts walls with a mirror state, and stepped by a three-stage
strong-stability-preserving Runge-Kutta method. The residual reads the
geometry tabulated once at every quadrature point, and equals bit for bit
MFEM's conservation-law integrator, kept to check against and for the
derivative. The equations are written in the height above rest, so that a lake
at rest stays at rest exactly. The model's derivative, the tangent run, and
the derivative's adjoint, the run's steps transposed with the state
recomputed from checkpoints, are computed in C++ too; the **linear option**,
the derivative at rest, is one sparse matrix.

**The state** is the height, the two transports and the two components of
the wind stress, each in the random-fields app's Sobolev space `H^{5/4}` of
the sea, where a value at a point is bounded: the data are point values. The
DG field lives inside a propagation only, copied in exactly and projected
back in `L²` at each analysis. The wind decays over a day and is renewed at
every analysis, `sqrt(1 - a²)` times a fresh draw of its law: the process
error.

**The measures** are the random-fields app's: the initial height its
coast-following prior (`ℓ = 100` km, along-shore 250 km, `ν = 5/2`), with
the transports in geostrophic balance with it; the wind, in each component,
its extension prior, the field of the whole torus restricted to the sea, a
few hundred kilometres long. An amplitude scales the height and the wind
together; at its default of three, over the window the nonlinear model's
height departs from the linear option's by about a tenth.

**The data**: tide gauges just off the coasts read the height every six
hours (2 cm of noise), and the altimetry tracks passing in each interval
are seen along their samples (3 cm), every track once a day.

**The answers** are the ensemble Kalman filter's, which needs the model
forward only: with perturbed observations and localization, and in
square-root form with inflation alone. The operators a Kalman filter or the
extended Kalman filter would need, the linear option, the tangent and the
adjoint, are built and checked in part A, and the library offers the free
forecast as the background of a low-rank Kalman filter; the app does not
run them, for their cost: at this size an exact Gaussian answer costs about
one run back and forth over the window for each datum
([IMPLEMENTATION.md](IMPLEMENTATION.md), section 5).

## Build and run

The model and the space are the mini-apps' shared coastal code, in
`miniapps/sea/`, with the C++ extension under them; MFEM is installed by
`miniapps/install_mfem.py` into `miniapps/external/`, which git ignores:

```
python miniapps/install_mfem.py                # MFEM 4.10, serial, OpenMP
python miniapps/sea/build.py                   # the shared extension
python miniapps/sea/build.py --check
cd miniapps/shallow_water
MPLBACKEND=Agg python run_all.py --quick       # both parts, small scale
MPLBACKEND=Agg python run_all.py               # both parts, full scale
MPLBACKEND=Agg python ensemble.py --quick      # one part; likewise model.py
MPLBACKEND=Agg python animate.py --quick       # the sea, animated
MPLBACKEND=Agg python animate_filter.py --quick  # the filter, animated
```

Every script takes `--quick` or `--full` (the default) to pick a preset,
then every field of the scale as an option of its own name, and `--outdir`;
figures go to `results/` (`results/quick/` at the quick scale), which git
ignores. Some of the options:

| option | quick | full |
|---|---|---|
| `--refinements` | 0: 528 sea elements, 2,285 unknowns a field | 0 |
| `--filter-analyses` | 4, a day | 12, the window |
| `--gauges`, `--tracks` | 12 and 4: 25 data an analysis | 20 and 8: about 55 |
| `--members` | 20 | 20 |
| `--amplitude` | 3 | 3 |
| `--n-jobs` | 8 | 8 |
| `--no-wind` | the free evolution of the initial state | |

The runs use joblib's threading backend: the ensemble's members propagate
at once, each run of the model on a thread of its own with the GIL released.
On eight threads part A takes 2½ minutes at the quick scale and part B 4½;
at the full scale, on the same mesh, part A 3 minutes and part B half an
hour, most of it the localized filter's analyses. Refined once
(`--refinements 1`) the state has 43,985 numbers, a model hour costs 1.8 s
on one thread, and part B's localized filter over the window takes 1¾
hours.
The tests are `tests/test_miniapp_shallow_water.py`, which runs both parts
at a setting smaller than the quick scale, and `tests/test_miniapp_sea.py`,
which tests the shared code and the model's runs, transposes and adjoints
on small meshes; both are marked `slow` and skip without the extension.

## The parts

### A, the model (`model.py`)

The same at both scales: on the coarse mesh the DG state has 31,536
numbers and the library's state 11,425; the time step is 62 s, 348 to an
analysis.

- **A lake at rest stays at rest**: its rate is zero at rest and 1.7e-15
  at a level 0.3 m up.
- **The app's evaluation loop is MFEM's nonlinear form**, on a torus of sea
  alone, where that form applies: they agree exactly.
- **The derivative is exact**: the residual's first-order Taylor remainder
  falls a hundredfold for each tenfold step (2.0e-7, 2.0e-9, 2.0e-11), the
  walls and sources included. MFEM's own derivative falls only tenfold
  (1.5e-1, 1.5e-2, 1.5e-3): its face gradient adds the second side's block
  with the first side's sign, and its Rusanov derivative leaves out the ½
  its flux has and holds the wave speed fixed. The app's flux gives MFEM's
  assembly the derivative it expects.
- **The walls keep the mass** to 1e-13 over a forced day; with no wind or
  friction the energy never rises, the flux's damping taking 7% of it in a
  day.
- **The operators**: the propagator's derivative by central differences to
  4e-6; the adjoints of the tangent and of the linear option, in the
  state's own metric, to 2e-14; the linear option the derivative at rest to
  2e-15; two propagators of an hour one propagator of two, but for what the
  projection drops between them, 1.7e-3; runs on threads the serial runs
  bit for bit.
- **The cost of a model hour**, one thread: nonlinear 0.21 s, tangent 3.3 s,
  adjoint 3.7 s, the linear option 0.12 s. The derivative paths go through
  MFEM's integrators, the nonlinear model through the tabulated geometry.
- **The two models apart**: over the window the nonlinear height departs
  from the linear option's by 4% at an amplitude of one, 12% at three
  (the largest height 9% of the depth) and 43% at ten (34%); at thirty the
  shelf runs dry.
- **A bump of water at a straight coast**, run free, leaves as a Kelvin
  wave travelling east along the south coast with the coast on its right,
  about 600 km in six hours.

Figures: `model_depth.png`, `model_gap.png`, `model_kelvin.png`.

### B, the ensemble Kalman filter (`ensemble.py`)

The truth is a run of the nonlinear model; its height at the observed
points is 0.45 m on average over the quick scale's first day and twelve
gauges, 0.67 m over the full scale's window and twenty. Twenty members:

| scale | form | the height's error at the points, first and last analysis | the members' spread | the truth within two standard deviations |
|---|---|---|---|---|
| quick, 4 analyses | perturbed observations, localized | 0.076 m, 0.105 m | 0.029 m | 84% |
| | square root, inflation alone | 0.487 m, 0.352 m | 0.016 m | 20% |
| full, 12 analyses | perturbed observations, localized | 0.080 m, 0.101 m | 0.018 m | 58% |
| | square root, inflation alone | 0.266 m, 2.109 m at the ninth | 0.013 m | 5% |

Localized, the filter follows the truth to a fifth of its size or better
through the window; its spread is narrow at an inflation of 1.05, the more
so with the full scale's twice as many data. Without a taper the twenty
members' covariance has nineteen directions on a state of 11,425 numbers,
its spurious long-range correlations move the whole sea at every analysis,
and the ensemble collapses: its spread is a twentieth of its error at the
quick scale. Over the window it diverges: at the ninth analysis its error
is three times the truth's height, and the forecast after it runs a member
dry. Where a member's run breaks, part B ends that form's record at the
analysis before and prints the break, as part A does at an amplitude of
thirty. The taper is the extension prior of 300 km, divided by its variance
as discretized (1.06 on this mesh). The localized analysis applies the
taper's correlation `N m` times, `N` members and `m` data, on threads: 3
minutes over the quick scale's four analyses and 26 over the full scale's
twelve; the square root a minute or two.

Figures: `ensemble_stochastic.png`, `ensemble_square_root.png`.

## Animations

Two scripts besides the parts write animations to `results/`.

**The sea** (`animate.py`). `python animate.py --quick` runs the nonlinear
model as the record's truth runs, from a draw of the initial state's law
with the wind renewed at every analysis, and writes
`results/quick/animation.gif`: the height in colour and the currents as
arrows, a frame every quarter hour over two days, eight frames a second,
in about a minute at the quick scale. `--animation-start bump --no-wind`
starts it instead from a bump of water at the south coast, at rest, and
lets it go: the Kelvin wave of part A.

**The filter** (`animate_filter.py`). `python animate_filter.py --quick`
runs part B's localized filter on part B's truth and record and writes
`results/quick/filter_stochastic.gif`: the truth and the estimate, the
members' mean, side by side on one colour scale, and beside them its
uncertainty, the members' standard deviation, on a logarithmic scale, since
it falls from about 0.4 m to a few centimetres; `--animation-error` adds the
estimate's error, the mean less the truth.
Between analyses the members are run on, a frame every quarter
hour, and the mean moves with the dynamics as the spread grows; at each
analysis the forecast is held with the data arriving, marked on the maps,
and then the analysis, the nudge they give, each for a second. The
members are run from the filter's own initial ensemble and analyses, which
the library's stepwise interface keeps, and end each interval where the
filter's forecast does:
the same mean to rounding, the spread in the ratio of the inflation, which
the script prints. It runs the filter afresh, about 5 minutes at the
quick scale; `--animation-form square_root` animates the other form.

Both take the resolution and the format as options:

| option | what it sets |
|---|---|
| `--animation-dpi` | pixels an inch: 100 gives the sea's 1000 by 600 and the filter's 1600 by 460 (1300 by 700 with the error), 200 twice that each way |
| `--animation-spacing` | the fields' sampling, km; by default one sample a pixel |
| `--animation-format` | `gif` (the default), `webp`, `png` (lossless), or `mp4` where ffmpeg is installed |
| `--frame-minutes`, `--frames-per-second` | the model time between frames, and the rate they play at |
| `--animation-hours`, `--animation-start` | the sea's length and its start, `draw` or `bump` |
| `--analysis-hold`, `--filter-analyses` | the filter's frames held at each forecast and analysis, and its analyses |
| `--animation-error` | the filter's estimate's error as a fourth map |

A GIF has 256 colours a frame, here one palette shared by the maps' colour
maps, each pixel taken to its nearest colour, so that the colours hold from
frame to frame; a WebP keeps every colour and is the smaller file at high
resolution: at the quick scale the sea's GIF at 100 dpi is 21 MB, its WebP
at 200 dpi 14 MB; the filter's GIF at 100 dpi 10 MB. `--frames-per-second`
alone sets how fast an animation plays at no cost in frames:
`--frame-minutes 30` halves the frames and the files.

## Choices

- **The state space comes from the data.** The DG solution is the model's,
  and the state is the space the point values need; each analysis projects
  the DG field onto it, dropping the jumps between elements.
- **The amplitude** is three, from part A's measurement: the nonlinearity
  matters (a tenth) and the shelf stays far from running dry.
- **The ensemble's size, its inflation and the localization's length** are
  set once (20, 1.05, 300 km) and not tuned.
- **The nonlinear model's evaluation** reads its geometry from tables made
  once, rather than through MFEM's integrators, which recompute every
  transformation at every evaluation: the same arithmetic in the same
  order, about four times faster. The derivative paths still go through
  the integrators.

| file | what it is |
|---|---|
| `model.py`, `ensemble.py`, `run_all.py` | parts A and B, and both in order |
| `animate.py`, `animate_filter.py` | the animations of the sea and of the filter |
| `src/filtering.py` | the filter of part B and its taper, shared with its animation |
| `src/movie.py` | the animations' writers, sampling and runs cut into frames |
| `src/scale.py` | the scale and its presets |
| `src/experiment.py` | the model on the main map and its measures |
| `src/observing.py` | the record: the instruments, the times, the problem |
| `../sea/water.py` | the state space, the propagators and their derivatives, the measures |
| `../sea/cpp/water/` | the DG model, its tangent and adjoint, and its bindings |
