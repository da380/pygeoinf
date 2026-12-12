"""Part B, one wave speed: the exact posterior, and the filters against it.

The wave speed restricted to a constant ``c = exp(s)``, the augmented state
``(u, v, s)`` stepped by the same leapfrog as the field. Given ``s`` the
problem is linear and Gaussian in ``(u, v)``, so the Kalman filter with a
dense covariance gives the evidence ``p(data | s)`` exactly, for the model
the filters run, and with each analysis's increment the evidence of the data
up to every time. On a grid of ``s`` with the prior that is the exact
posterior of the speed, at the end of the window and at every analysis on
the way.

The grid starts over the prior, four standard deviations each side, and is
refined around the best speed until the posterior's width there is resolved;
a last grid then spans five widths each side of the best speed, finely. The
posterior's standard deviation is a small fraction of the prior's. The posterior
at a time is read from the union of the grids by the trapezoidal rule.

Against it, the augmented filters on ``(u, v, s)``: the ensemble Kalman
filter with perturbed observations and in square-root form, and the extended
Kalman filter with a dense covariance; the law each gives the speed at the
end and at every analysis. A filter whose mean or member reaches a speed the
time step is not stable at stops there, and its record ends.

``python one_speed.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf.assimilation import (
    DenseCovariance,
    EnsembleKalmanFilter,
    EnsembleMeasure,
    ExtendedKalmanFilter,
    KalmanFilter,
)
from pygeoinf.parallel import parallel_map
from src.common import parse, part_rng, save
from src.experiment import OneSpeed, one_speed, setup
from src.model import SpeedTooHigh
from src.scale import FULL, QUICK, Scale

TITLE = "Wave speed, part B"
# How many prior standard deviations the first grid reaches each side.
REACH = 4.0
# The most refinements of the grid.
ZOOMS = 8
# How many posterior widths the last grid reaches each side.
SPAN = 5.0
# The probability a cell between neighboring speeds may hold and still be
# wider than the resolution asks; and the most rounds of refinement.
MASS = 1e-3
REFINEMENTS = 12
COLORS = {
    "exact": "k",
    "stochastic EnKF": "tab:blue",
    "square-root EnKF": "tab:orange",
    "extended KF": "tab:green",
}


# ---------------------------------------------------------------------- #
#                         The exact posterior                            #
# ---------------------------------------------------------------------- #


def _cumulative_evidence(job: tuple[Scale, float, tuple]) -> np.ndarray:
    """The log evidence of the data up to each analysis of a record, at a
    log speed: the sums of the Kalman filter's increments on ``(u, v)`` at
    that speed, exact. The record may be the first few analyses' data only.
    A worker builds the experiment from the scale itself."""
    scale, log_speed, data = job
    one = one_speed(setup(scale))
    kalman = KalmanFilter(
        one.fixed(log_speed),
        one.wave_prior,
        covariance=DenseCovariance(),
        evidence=True,
    )
    result = kalman(list(data))
    increments = [float(step.value) for step in result.log_evidence_increments]
    return np.cumsum(increments)


@dataclasses.dataclass(frozen=True)
class ExactPosterior:
    """The exact posterior of the log speed on a grid, at every analysis.

    A speed of the grid may carry the evidence of the first few analyses
    only, laid to resolve the posterior at an earlier time; the posterior
    at an analysis is read from the speeds that reach it.

    Attributes:
        speeds: the grid of log speeds, increasing.
        log_prior: the prior's log density at each.
        cumulative: the log evidence of the data up to each analysis, one
            row a speed, one column an analysis; NaN past the analyses a
            speed was run over.
        next_maximum: how far below the final posterior's maximum its next
            local maximum on the first grid lies, in nats; infinite if
            there is none.
    """

    speeds: np.ndarray
    log_prior: np.ndarray
    cumulative: np.ndarray
    next_maximum: float

    def log_posterior(self, index: int = -1, /) -> tuple[np.ndarray, np.ndarray]:
        """The speeds that reach analysis *index*, and the log posterior
        there, unnormalized."""
        column = self.cumulative[:, index]
        reached = np.isfinite(column)
        return self.speeds[reached], self.log_prior[reached] + column[reached]

    def density(self, index: int = -1, /) -> tuple[np.ndarray, np.ndarray]:
        """The speeds that reach analysis *index*, and the posterior density
        there, normalized by the trapezoidal rule."""
        speeds, log = self.log_posterior(index)
        weights = np.exp(log - np.max(log))
        return speeds, weights / np.trapezoid(weights, speeds)

    def summary(self, index: int = -1, /) -> dict:
        """Mean, standard deviation and the 2.5, 50 and 97.5 per cent
        quantiles after analysis *index*."""
        s, density = self.density(index)
        mean = np.trapezoid(s * density, s)
        sd = np.sqrt(max(np.trapezoid((s - mean) ** 2 * density, s), 0.0))
        cumulative = np.concatenate([[0.0], np.cumsum(_cells(s, density))])
        cumulative /= cumulative[-1]
        quantiles = np.interp([0.025, 0.5, 0.975], cumulative, s)
        return {"mean": mean, "sd": sd, "quantiles": quantiles}


def _cells(speeds: np.ndarray, density: np.ndarray, /) -> np.ndarray:
    """The probability in each cell between neighboring speeds, by the
    trapezoidal rule."""
    return 0.5 * (density[1:] + density[:-1]) * np.diff(speeds)


def exact_posterior(one: OneSpeed, data: tuple, /) -> ExactPosterior:
    """The exact posterior of the log speed at every analysis.

    First the final posterior: a grid over the prior, finer grids around
    the best speed until its width is resolved, and a last grid across it.
    Then every analysis's posterior: wherever a cell between neighboring
    speeds holds more than a small probability and is wider than a fraction
    of that posterior's standard deviation, its midpoint is added, run over
    the record up to that analysis only, until none is left.

    Raises:
        RuntimeError: if the maximum is at the end of the prior's range, or
            the refinement does not converge.
    """
    scale = one.experiment.scale
    sd = scale.speed_std
    top = np.log(scale.max_speed)
    first = np.linspace(-REACH * sd, min(REACH * sd, 0.999 * top), scale.grid_points)
    data = tuple(data)
    count = len(data)
    found: dict[float, np.ndarray] = {}

    def evaluate(requests: dict[float, int]) -> None:
        """Run each speed over the record's first so many analyses, unless
        it has been run over as many already."""
        new = {
            s: length
            for s, length in requests.items()
            if s not in found or np.isnan(found[s][length - 1])
        }
        jobs = [(scale, s, data[:length]) for s, length in new.items()]
        rows = parallel_map(_cumulative_evidence, jobs, n_jobs=scale.n_jobs)
        for s, row in zip(new, rows):
            padded = np.full(count, np.nan)
            padded[: row.size] = row
            found[s] = padded

    def whole(grid: np.ndarray) -> None:
        evaluate({float(s): count for s in grid if s < top})

    def log_posterior(grid: np.ndarray) -> np.ndarray:
        return -0.5 * (grid / sd) ** 2 + np.array([found[float(s)][-1] for s in grid])

    started = time.perf_counter()
    whole(first)
    values = log_posterior(first)
    next_maximum = _next_maximum(values)
    best = int(np.argmax(values))
    if best in (0, first.size - 1):
        raise RuntimeError(
            f"The posterior's maximum is at the end of the grid over the "
            f"prior, s = {first[best]:+.4f}: the data put the speed beyond "
            "the prior's range, which this grid does not follow."
        )
    grid = first
    for _ in range(ZOOMS):
        values = log_posterior(grid)
        best = int(np.argmax(values))
        spacing = float(grid[1] - grid[0])
        width = _width(grid, values, best)
        print(
            f"  grid of {grid.size} from {grid[0]:+.6f} to {grid[-1]:+.6f}, "
            f"spacing {spacing:.2e}: best {grid[best]:+.6f}, local width "
            f"{width:.2e}"
        )
        if np.isfinite(width) and spacing <= 2.0 * width:
            # Three points within a couple of widths of the maximum: the width
            # is trusted, and the last grid spans the posterior, SPAN widths
            # each side of the parabola's vertex, at the resolution asked for.
            points = 2 * int(np.ceil(SPAN / scale.zoom_resolution)) + 1
            center = _vertex(grid, values, best)
            whole(np.linspace(center - SPAN * width, center + SPAN * width, points))
            break
        center = grid[best]
        grid = np.linspace(center - spacing, center + spacing, scale.zoom_points)
        grid = grid[grid < top]
        whole(grid)
    else:
        raise RuntimeError(
            f"The final posterior's width was not resolved in {ZOOMS} "
            "refinements of the grid."
        )
    final = len(found)
    rounds = 0
    for rounds in range(1, REFINEMENTS + 1):
        posterior = _assemble(found, sd, next_maximum)
        requests: dict[float, int] = {}
        for index in range(count):
            speeds, density = posterior.density(index)
            spread = posterior.summary(index)["sd"]
            cells = _cells(speeds, density)
            wide = (cells > MASS) & (np.diff(speeds) > scale.zoom_resolution * spread)
            for k in np.flatnonzero(wide):
                middle = float(0.5 * (speeds[k] + speeds[k + 1]))
                requests[middle] = max(requests.get(middle, 0), index + 1)
        if not requests:
            break
        evaluate(requests)
    else:
        raise RuntimeError(
            f"The posteriors at the analyses were not resolved in "
            f"{REFINEMENTS} rounds of refinement."
        )
    print(
        f"  {final} speeds over the whole record, {len(found) - final} more "
        f"over part of it in {rounds - 1} rounds for the earlier posteriors: "
        f"{time.perf_counter() - started:.1f} s"
    )
    return _assemble(found, sd, next_maximum)


def _assemble(
    found: dict[float, np.ndarray], sd: float, next_maximum: float, /
) -> ExactPosterior:
    """The posterior from the evidence found at each speed."""
    speeds = np.array(sorted(found))
    return ExactPosterior(
        speeds=speeds,
        log_prior=-0.5 * (speeds / sd) ** 2,
        cumulative=np.array([found[float(s)] for s in speeds]),
        next_maximum=next_maximum,
    )


def _next_maximum(values: np.ndarray, /) -> float:
    """How far below the largest the next local maximum of a sampled curve
    lies; infinite if there is no other."""
    inner = (values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])
    peaks = list(values[1:-1][inner])
    peaks += [values[0]] if values[0] > values[1] else []
    peaks += [values[-1]] if values[-1] > values[-2] else []
    peaks = sorted(peaks, reverse=True)
    return float(peaks[0] - peaks[1]) if len(peaks) > 1 else float("inf")


def _vertex(grid: np.ndarray, values: np.ndarray, best: int, /) -> float:
    """The vertex of the parabola through the best point and its two
    neighbors."""
    h = grid[1] - grid[0]
    low, middle, high = values[best - 1], values[best], values[best + 1]
    return float(grid[best] + 0.5 * h * (low - high) / (low - 2.0 * middle + high))


def _width(grid: np.ndarray, values: np.ndarray, best: int, /) -> float:
    """The standard deviation of the Gaussian through the best point and its
    two neighbors; infinite at an end of the grid or where the three do not
    curve down."""
    if best == 0 or best == grid.size - 1:
        return float("inf")
    h = grid[1] - grid[0]
    curvature = (values[best + 1] - 2.0 * values[best] + values[best - 1]) / h**2
    return float(1.0 / np.sqrt(-curvature)) if curvature < 0.0 else float("inf")


# ---------------------------------------------------------------------- #
#                              The filters                               #
# ---------------------------------------------------------------------- #


@dataclasses.dataclass
class FilterRecord:
    """A filter's law of the log speed at each analysis it made.

    Attributes:
        name: the filter.
        times: the analyses' times.
        means: the log speed's mean at each.
        sds: its standard deviation at each.
        members: an ensemble filter's log speeds at its last analysis.
        stopped: why the filter stopped before the end, or None.
        seconds: the time it took.
    """

    name: str
    times: list = dataclasses.field(default_factory=list)
    means: list = dataclasses.field(default_factory=list)
    sds: list = dataclasses.field(default_factory=list)
    members: np.ndarray | None = None
    stopped: str | None = None
    seconds: float = 0.0


def _speed_law(one: OneSpeed, measure: Any, /) -> tuple[float, float, Any]:
    """The log speed's mean and standard deviation under a filter's law, and
    an ensemble's members' log speeds."""
    if isinstance(measure, EnsembleMeasure):
        speeds = np.array([float(member[2][0]) for member in measure.members])
        return float(np.mean(speeds)), float(np.std(speeds, ddof=1)), speeds
    space = one.state_space
    unit = space.inclusion("log_speed")(np.ones(1))
    mean = float(measure.expectation[2][0])
    variance = space.inner_product(unit, measure.covariance(unit))
    return mean, float(np.sqrt(variance)), None


def run_filter(one: OneSpeed, name: str, kind: Any, data: tuple, /) -> FilterRecord:
    """Run a filter one analysis at a time, keeping the law of the speed,
    until the record ends or a run is refused."""
    record = FilterRecord(name)
    started = time.perf_counter()
    state = kind.start()
    for datum in data:
        try:
            measure = state.analyze(datum)
        except SpeedTooHigh as error:
            record.stopped = f"at t = {state.next_time:g}: {error}"
            break
        mean, sd, members = _speed_law(one, measure)
        record.times.append(state.time)
        record.means.append(mean)
        record.sds.append(sd)
        record.members = members
    record.seconds = time.perf_counter() - started
    return record


def filters(one: OneSpeed, data: tuple, rng: np.random.Generator, /) -> list:
    """The three augmented filters on the record."""
    scale = one.experiment.scale
    kinds = {
        "stochastic EnKF": EnsembleKalmanFilter(
            one.problem,
            one.prior,
            form="stochastic",
            size=scale.members,
            inflation=scale.inflation,
            rng=rng,
        ),
        "square-root EnKF": EnsembleKalmanFilter(
            one.problem,
            one.prior,
            form="square_root",
            size=scale.members,
            inflation=scale.inflation,
            rng=rng,
        ),
        "extended KF": ExtendedKalmanFilter(
            one.problem, one.prior, covariance=DenseCovariance()
        ),
    }
    records = []
    for name, kind in kinds.items():
        record = run_filter(one, name, kind, data)
        ending = "" if record.stopped is None else f"; stopped {record.stopped}"
        print(f"  {name}: {record.seconds:.1f} s{ending}")
        records.append(record)
    return records


# ---------------------------------------------------------------------- #
#                               Figures                                  #
# ---------------------------------------------------------------------- #


def evidence_figure(
    exact: ExactPosterior,
    records: list,
    times: np.ndarray,
    truth: float,
    outdir: pathlib.Path,
) -> None:
    """The log posterior over the prior's range at the end of the record,
    and the final posterior with each filter's final law, in units of the
    exact posterior's standard deviation from its mean."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    speeds, log = exact.log_posterior()
    left.semilogy(speeds, np.max(log) - log + 1.0, "k.-", lw=0.6, ms=3)
    left.axvline(truth, color="tab:red", lw=1.0, label="truth")
    if np.isfinite(exact.next_maximum):
        found = f"the next local maximum {exact.next_maximum:.3g} nats below"
    else:
        found = "no other local maximum"
    left.set(
        xlabel="log speed s",
        ylabel="1 + log posterior's drop below its maximum",
        title=f"the whole record, over the prior: {found}",
    )
    left.legend()

    summary = exact.summary()
    mean, sd = summary["mean"], summary["sd"]
    speeds, density = exact.density()
    standard = (speeds - mean) / sd
    inside = np.abs(standard) <= 5.0
    right.plot(standard[inside], density[inside] * sd, "k.-", label="exact")
    height = 0.42
    reach = 6.0
    for record in records:
        if not record.times:
            continue
        where = (record.means[-1] - mean) / sd
        reach = max(reach, abs(where) + record.sds[-1] / sd)
        right.errorbar(
            where,
            height,
            xerr=record.sds[-1] / sd,
            fmt="o",
            color=COLORS[record.name],
            capsize=3,
            label=f"{record.name} at t = {record.times[-1]:g}",
        )
        height -= 0.06
    right.axvline((truth - mean) / sd, color="tab:red", lw=1.0, label="truth")
    right.set_xscale("symlog", linthresh=5.0)
    right.set_xlim(-1.5 * reach, 1.5 * reach)
    right.set(
        xlabel="(s - exact mean) / exact sd",
        ylabel="density in those units",
        title=f"at t = {times[-1]:g}: exact {mean:+.5f} +/- {sd:.1e}; "
        "filters' mean +/- sd",
    )
    right.legend(fontsize=8, loc="lower left")
    save(fig, outdir / "one_speed_posterior.png", title=f"{TITLE}: the posterior")


def snapshots_figure(
    exact: ExactPosterior,
    times: np.ndarray,
    moments: tuple[float, ...],
    truth: float,
    outdir: pathlib.Path,
) -> None:
    """The exact posterior of the speed at a few times as the data come in,
    each over the range where it lives."""
    shown = [t for t in moments if times[0] - 1e-9 <= t <= times[-1] + 1e-9]
    if not shown:
        return
    fig, axes = plt.subplots(1, len(shown), figsize=(3.2 * len(shown), 3.6))
    axes = np.atleast_1d(axes)
    for ax, moment in zip(axes, shown):
        index = int(np.argmin(np.abs(times - moment)))
        speeds, density = exact.density(index)
        mass = np.concatenate([[0.0], np.cumsum(_cells(speeds, density))])
        low, high = np.interp([1e-4, 1.0 - 1e-4], mass / mass[-1], speeds)
        pad = 0.15 * (high - low)
        inside = (speeds >= low - pad) & (speeds <= high + pad)
        ax.plot(speeds[inside], density[inside], "k.-", ms=2, lw=0.7)
        ax.axvline(truth, color="tab:red", lw=0.8)
        ax.set(title=f"t = {times[index]:g}", xlabel="s")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2), useOffset=True)
    axes[0].set_ylabel("posterior density")
    save(
        fig,
        outdir / "one_speed_snapshots.png",
        title=f"{TITLE}: the exact posterior of the speed as the data come in",
    )


def running_figure(
    exact: ExactPosterior,
    records: list,
    times: np.ndarray,
    truth: float,
    outdir: pathlib.Path,
) -> None:
    """Each filter's running law of the speed against the exact one."""
    summaries = [exact.summary(k) for k in range(times.size)]
    means = np.array([item["mean"] for item in summaries])
    sds = np.array([item["sd"] for item in summaries])
    bands = np.array([item["quantiles"] for item in summaries])
    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    ax = axes[0]
    ax.fill_between(times, bands[:, 0], bands[:, 2], color="0.8", label="exact 95%")
    ax.plot(times, means, "k", lw=1.2, label="exact mean")
    for record in records:
        m, d = np.array(record.means), np.array(record.sds)
        color = COLORS[record.name]
        ax.plot(record.times, m, color=color, lw=1.0, label=record.name)
        ax.fill_between(
            record.times, m - 2 * d, m + 2 * d, color=color, alpha=0.15, lw=0
        )
    ax.axhline(truth, color="tab:red", lw=0.8, ls="--", label="truth")
    ax.set(ylabel="log speed s", title="mean and two standard deviations")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    ax.semilogy(times, sds, "k", lw=1.2, label="exact")
    for record in records:
        ax.semilogy(
            record.times, record.sds, color=COLORS[record.name], label=record.name
        )
    ax.set(ylabel="standard deviation of s", title="spread")
    ax.legend(fontsize=8)

    ax = axes[2]
    for record in records:
        count = len(record.times)
        gap = np.abs(np.array(record.means) - means[:count]) / sds[:count]
        ax.semilogy(record.times, gap, color=COLORS[record.name], label=record.name)
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set(
        xlabel="t",
        ylabel="|filter mean - exact mean| / exact sd",
        title="each filter's mean against the exact posterior's",
    )
    ax.legend(fontsize=8)
    save(fig, outdir / "one_speed_running.png", title=f"{TITLE}: the running law of s")


# ---------------------------------------------------------------------- #
#                                 Run                                    #
# ---------------------------------------------------------------------- #


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Part B at a scale."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "b")
    one = one_speed(setup(scale))
    truth = one.simulate(rng)
    data = tuple(truth.data)
    true_speed = float(truth.initial_state[2][0])
    times = one.experiment.times
    print(
        f"{TITLE} at the {scale.name} scale: {scale.points} points, "
        f"{times.size} analyses; the truth's log speed {true_speed:+.5f} "
        f"(c = {np.exp(true_speed):.4f}), the prior's sd {scale.speed_std:g}"
    )
    print("the exact posterior:")
    exact = exact_posterior(one, data)
    final = exact.summary()
    if np.isfinite(exact.next_maximum):
        print(
            f"  over the prior's range the next local maximum lies "
            f"{exact.next_maximum:.3g} nats below the largest"
        )
    print(
        f"  at t = {times[-1]:g}: {final['mean']:+.6f} +/- {final['sd']:.2e}, "
        f"the truth {(true_speed - final['mean']) / final['sd']:+.2f} sd from its mean"
    )
    print("the augmented filters:")
    records = filters(one, data, rng)
    results = {"exact": final, "truth": true_speed, "filters": {}}
    for record in records:
        if not record.times:
            continue
        index = len(record.times) - 1
        reference = exact.summary(index)
        gap = (record.means[-1] - reference["mean"]) / reference["sd"]
        ratio = record.sds[-1] / reference["sd"]
        print(
            f"  {record.name:17s} at t = {record.times[-1]:g}: "
            f"{record.means[-1]:+.6f} +/- {record.sds[-1]:.2e}; its mean "
            f"{gap:+.1f} exact sd from the exact mean, its sd {ratio:.2f} "
            "of the exact"
        )
        results["filters"][record.name] = {
            "mean": record.means[-1],
            "sd": record.sds[-1],
            "gap": gap,
            "ratio": ratio,
            "stopped": record.stopped,
            "seconds": record.seconds,
        }
    evidence_figure(exact, records, times, true_speed, outdir)
    snapshots_figure(exact, times, scale.snapshot_times, true_speed, outdir)
    running_figure(exact, records, times, true_speed, outdir)
    print(f"part B: {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    """Run part B from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
