# A wave speed by assimilation, and as an inverse problem

How the app is built on the library is walked through in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## What it is

One problem, two families of answers side by side: the sequential, filters
on an augmented state, and the batch, a nonlinear inverse problem, over one
set of physics and operators. The problem is small on purpose, so that every
method runs, the ones that hold a dense covariance and the samplers
included, and each can be compared with an exact or a batch answer.

**The model** is the 1-D wave equation `u_tt = (c(x)^2 u_x)_x` on a circle
of circumference one, with no damping and no forcing; a circuit takes a unit
of time at the mean speed. It is discretized on the library's circle space,
the speed's operator the library's divergence-form operator, and stepped by
leapfrog with a fixed step, stable up to a speed of 2; a run above it is
refused. The tangent and the discrete adjoint are written by hand.

**The state** is `(u, v, theta)`, the displacement in `H^1`, the velocity in
`L^2` and the log speed `theta = log c` in `H^1`, with `theta` constant in
time: **state augmentation**. The forecast builds a covariance between
`theta` and the displacement, and each analysis moves `theta` through it.

**The priors**: the log speed a Matérn field with a standard deviation of
0.15 and a correlation falling to 1/e at a tenth of the circle; the initial
displacement wavelets, correlation 0.04 (0.08 at the quick scale); the
initial velocity with the kinetic energy equal to the potential, mode by
mode. **The truth** is a draw of the joint prior.

**The data**: six receivers at irregular places read the displacement every
0.02 for two circuits, 600 readings, with errors of 5% of the displacement's
spread.

## Run

```
cd miniapps/wave_speed
MPLBACKEND=Agg python run_all.py --quick     # every part, small scale
MPLBACKEND=Agg python run_all.py             # every part, full scale
MPLBACKEND=Agg python batch.py --quick       # one part; likewise model.py,
                                             # one_speed.py, sequential.py, cadence.py
```

Every script takes `--quick` or `--full` (the default), then every field of
the scale as an option of its own name, and `--outdir`; figures go to
`results/` (`results/quick/` at the quick scale), which git ignores. NumPy
and SciPy only. Some of the options:

| option | quick | full |
|---|---|---|
| `--points` | 64: a state of 192 | 128: a state of 384 |
| `--wave-correlation` | 0.08 | 0.04 |
| `--members`, `--large-members` | 100, 800 | 200, 1600 |
| `--laplace-rank` | 192 | 300 |
| `--chains`, `--samples`, `--burn-in` | 4, 150, 50 | 4, 300, 100 |
| `--speed-std` | 0.15 | 0.15 |
| `--n-jobs` | 8 | 8 |

On eight cores `run_all.py --quick` takes about 3½ minutes and the full
scale about 15: part B's exact posterior and part C's sampler are most of it.
The test is `tests/test_miniapp_wave_speed.py`; its run of every part is
marked `slow`.

Parts C, D and E share one truth. Part C saves its MAP and Laplace standard
deviations under `results/`; D and E read them, and compute them if part C
has not run.

## The parts

### A, the model (`model.py`)

The priors' draws and their correlation functions, measured from draws
against the exact ones; the truth's speed and its wave field over the
window. Leapfrog keeps the energy within 0.15% over the window with no
drift; each mode's frequency measured from a run is the scheme's own to
1e-11, and the frequency error is `(omega dt)^2 / 24`. The stepper's
operator is the library's to 1e-15. Over the window the propagator is
linear in the displacement and the velocity, and the remainder of its
first-order expansion in the speed falls as the step squared; its
derivative agrees with finite differences to 1e-7 and its adjoint in the
state's metric holds to 1e-14, for the field and for one speed. A run over
the window takes 22 ms at the full scale, a tangent or an adjoint about
30 ms.

### B, one wave speed (`one_speed.py`)

The speed restricted to a constant `c = exp(s)`, the same stepper. Given `s`
the problem is linear and Gaussian, so the Kalman filter with a dense
covariance gives `p(data | s)` exactly for the model the filters run, and
with its increments the evidence of the data up to every analysis: on a
grid of `s` refined around the best speed, the exact posterior at every
analysis.

| scale | exact posterior at the end | truth | stochastic EnKF | square-root EnKF | extended KF |
|---|---|---|---|---|---|
| quick | -0.3938 ± 2.0e-4 | 1.35 sd off | 1.0 sd off, sd ×0.72 | 24 sd off, ×0.80 | 27 sd off, ×0.91 |
| full | -0.06547 ± 9.2e-5 | 0.97 sd off | 3.4 sd off, ×0.84 | 1.2 sd off, ×1.05 | 1.3 sd off, ×1.00 |

The posterior is unimodal: over the prior's range the next local maximum
of the record's evidence lies 10⁵ nats below. Early on, while the waves
have not crossed between the receivers, it is as wide as the prior; it
narrows by three orders of magnitude over the window. The filters follow it
while it is wide and, where they part from it, keep the spread of the right
size in the wrong place: which filter does depends on the record.

### C, the field as a nonlinear inverse problem (`batch.py`)

The whole record as one forward problem, its unknown the initial state
`(u_0, v_0, theta)`, run in one sweep with one adjoint sweep back. The MAP
by Gauss-Newton from the prior's mean, its inner solves preconditioned by
the prior's covariance; the low-rank Laplace Gaussian at it; Hamiltonian
Monte Carlo with that Gaussian as reference, four chains in processes.

| scale | MAP, chi² per datum | its speed's error | Laplace sd | sampled sd / Laplace | R-hat | effective sizes |
|---|---|---|---|---|---|---|
| quick | 0.71 | 0.0075 | 0.0083 | 0.91 to 1.16 | ≤ 1.06 | 52 to 399 |
| full | 0.68 | 0.0048 | 0.0065 | 0.95 to 1.16 | ≤ 1.03 | 130 to 503 |

The speed's error is the root mean square over the circle, against a prior
standard deviation of 0.15. The posterior is close to the Laplace Gaussian:
the sampled spread is within a sixth of it everywhere, and the sampled mean
within a quarter of its standard deviation of the MAP. Without the
preconditioner the search from the prior's mean stalls in a wrong basin,
the inner solves unable to cross a curvature spread over six orders of
magnitude.

### D, the field sequentially (`sequential.py`)

The same record an analysis at a time, on the augmented state, against
part C's answer: the gap between a filter's final mean and the MAP in
Laplace standard deviations, root mean square over the circle, and its
spread as a multiple of the Laplace one.

| run | quick: gap, spread | full: gap, spread |
|---|---|---|
| stochastic EnKF | stopped at t = 0.36 | 15.0, ×0.25 |
| stochastic, random walk | 15.2, ×0.41 | 5.8, ×0.63 |
| stochastic, speed inflated | 17.2, ×0.72 | 4.3, ×1.15 |
| square-root EnKF | 12.7, ×0.47 | 6.4, ×0.55 |
| square root, random walk | 15.7, ×0.54 | 8.5, ×0.63 |
| square root, speed inflated | stopped at t = 0.20 | 6.6, ×1.76 |
| square root, four times the state's dimension in members | 6.3, ×1.09 | 1.1, ×1.20 |
| extended KF | 22.3, ×0.53 | 25.7, ×0.29 |

Two things go wrong, and the runs tell them apart. **The ensemble's size**:
with members not much more numerous than the state's dimension and no taper,
the sample covariance's errors read as information, the speed's spread
collapses and the mean stops moving; the large ensemble lands on the batch
answer at the full scale, with its spread. Inflating the speed's anomalies
alone does more than the random walk. **The nonlinearity**: the extended
filter has no ensemble, and still ends far from the answer with a confident,
wrong field; with a narrower prior (`--speed-std 0.03`) it lands within half
a standard deviation of the MAP. A run stops when any one member's speed
passes 2, which a larger ensemble does more often.

The quick scale's truth is an unusual draw, its log speed 0.24 rms from the
prior's mean (the full scale's 0.12), which the quick numbers reflect.

No run tapers the covariance by distance: a wave carries the influence of
the speed at one place to the displacement wherever it has reached, and a
taper across the three summands of the state needs a correlation operator
coupling them, which this comparison does not.

### E, cadence (`cadence.py`)

The stochastic EnKF, its size fixed, analyzing every `L`, each analysis the
next `L`'s readings at once from the state at its start, so that every run
sees every datum; the ensemble smoother, the whole record at the start;
multiple data assimilation, the smoother's analysis four times with the
errors' variances quadrupled.

| run | quick: gap, spread | full: gap, spread |
|---|---|---|
| every 0.02 | 11.1, ×0.32 | 7.2, ×0.37 |
| every 0.1 | 27.0, ×0.21 | 11.7, ×0.41 |
| every 0.5 | stopped at t = 0.5 | 37.1, ×0.25 |
| smoother | 36.0, ×1.03 | 34.1, ×1.55 |
| smoother, 4 repeats | stopped at the second | 30.8, ×0.38 |

Small, frequent updates keep each linearization valid; one large update from
a broad prior moves the members a long way on a covariance the waves have
made nonlinear, and at the quick scale takes members beyond the speeds the
step allows. Repeating the smoother's analysis with inflated errors helps
little here.

## Choices

- **Small on purpose.** 128 points and an analysis every 0.02 at the full
  scale keep part B's hundred and seventy exact filters and part C's chains
  to minutes.
- **The stepper's operator in direct form.** The library's operator, built
  once a run, applied without its per-call cost; equal to it to rounding.
- **The record's forward map of the app's own.** The library's batch problem
  lifts each interval's adjoint to the state's metric; one run and one lift
  for the record is the same map at half the cost of a gradient.
- **The ensemble's size, the inflation of the speed (1.02 an analysis) and
  the random walk (0.005 a unit of time)** are set once and not tuned.
- **No localization.** A wave carries the speed's influence along its path
  around the circle, so the speed at one point is truly correlated with the
  field far from it; a taper by distance would cut those correlations. The
  large ensemble stands in for it, to show what the sampling error costs.
- **The largest speed stays 2.** A higher cap would need a shorter step and
  slow every part; a run stopped by a member past it is a result, the
  ensemble's update having moved that member somewhere the model cannot go.

## Files

| file | what it is |
|---|---|
| `model.py`, `one_speed.py`, `batch.py`, `sequential.py`, `cadence.py`, `run_all.py` | parts A to E, and all in order |
| `src/scale.py` | the scale and its presets |
| `src/model.py` | the stepper, its tangent and adjoint, the systems, the record's forward map |
| `src/experiment.py` | the spaces, the priors, the receivers, the problems |
| `src/reference.py` | the truth the parts share, and part C's answer kept for D and E |
| `src/common.py` | the command line, where a run writes, saving figures |
| `BRIEF.md` | the plan the app was built to |
