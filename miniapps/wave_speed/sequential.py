"""Part D, the speed field sequentially: the augmented filters, and the
collapse of the speed's spread.

The same record as part C, assimilated an analysis at a time on the
augmented state ``(u, v, theta)``: the ensemble Kalman filter with perturbed
observations and in square-root form, and the extended Kalman filter with a
dense covariance. Since ``theta`` has no dynamics, a filter's law of it at
the end of the window answers the same question as the batch posterior, and
the gap between the two is the filter's approximation error. Part C's
answer, the MAP with the Laplace Gaussian's spread, is the yardstick.

Nothing renews an ensemble's spread in ``theta``: the dynamics move ``u``
and ``v`` and leave ``theta`` where it is, and every analysis shrinks it.
With no taper, an ensemble not much larger than the state's dimension
shrinks it too far: the sample covariance's errors read as information. One
run with an ensemble several times the state's dimension separates that from
the nonlinearity, which the extended filter, with no ensemble at all, shows
alone. Two remedies, each with both forms of the ensemble filter: inflation
of the speed's anomalies alone after every analysis, and a small random walk
of the speed, a process error on the ``theta`` summand shaped like its
prior. The walk makes the speed move in the model the filter runs, though it
does not in the truth.

A run stops where any member's speed passes the largest the time step is
stable at: one member out of range ends it, so a larger ensemble stops more
often, and a stop says little about the mean. The members are run one after
another: each run is a few milliseconds, which worker processes cost more
than they save.

No run tapers the ensemble's covariance by distance. A wave carries the
influence of the speed at one place to the displacement wherever it has
reached, so the covariance between ``theta(x')`` and ``u(x)`` is real at any
distance; and a taper across the three summands of the state would need a
correlation operator coupling them, which the comparison here does not
need.

``python sequential.py`` for the full scale, ``--quick`` for the small one;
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
    AssimilationProblem,
    DenseCovariance,
    EnsembleKalmanFilter,
    EnsembleMeasure,
    ExtendedKalmanFilter,
)
from src.common import parse, part_rng, save
from src.experiment import Experiment, observations, setup
from src.model import SpeedTooHigh
from src.reference import batch_reference, pointwise_sd, truth_of
from src.scale import FULL, QUICK, Scale

TITLE = "Wave speed, part D"


@dataclasses.dataclass
class Record:
    """A filter's law of the log speed at each analysis it made.

    Attributes:
        name: the run.
        times: the analyses' times.
        errors: the root mean square, over the grid, of the mean's error.
        spreads: the root mean square, over the grid, of the standard
            deviation.
        mean: the mean at the last analysis, at the grid's points.
        sd: the standard deviation there.
        stopped: why the run stopped before the end, or None.
        seconds: the time it took.
    """

    name: str
    times: list = dataclasses.field(default_factory=list)
    errors: list = dataclasses.field(default_factory=list)
    spreads: list = dataclasses.field(default_factory=list)
    mean: np.ndarray | None = None
    sd: np.ndarray | None = None
    stopped: str | None = None
    seconds: float = 0.0

    def keep(self, time_: float, mean: np.ndarray, sd: np.ndarray, truth: np.ndarray):
        """Keep the law at an analysis."""
        self.times.append(time_)
        self.errors.append(float(np.sqrt(np.mean((mean - truth) ** 2))))
        self.spreads.append(float(np.sqrt(np.mean(sd**2))))
        self.mean, self.sd = mean, sd


def speed_law(experiment: Experiment, measure: Any, /) -> tuple[np.ndarray, np.ndarray]:
    """The log speed's mean and standard deviation at the grid's points
    under a filter's law: from the members of an ensemble, from the
    covariance of a Gaussian."""
    if isinstance(measure, EnsembleMeasure):
        speeds = np.array([np.asarray(member[2]) for member in measure.members])
        return speeds.mean(axis=0), speeds.std(axis=0, ddof=1)
    sd = pointwise_sd(experiment, measure, labels=("log_speed",))
    return np.asarray(measure.expectation[2]), sd


def run_filter(
    experiment: Experiment, name: str, kind: Any, data: tuple, truth: np.ndarray, /
) -> Record:
    """Run a library filter an analysis at a time, until the record ends or
    a run is refused."""
    record = Record(name)
    started = time.perf_counter()
    state = kind.start()
    for datum in data:
        try:
            measure = state.analyze(datum)
        except SpeedTooHigh as error:
            record.stopped = f"at t = {state.next_time:g}: {error}"
            break
        record.keep(state.time, *speed_law(experiment, measure), truth)
    record.seconds = time.perf_counter() - started
    return record


def run_inflated(
    experiment: Experiment,
    name: str,
    form: str,
    data: tuple,
    truth: np.ndarray,
    rng: np.random.Generator,
    /,
) -> Record:
    """The ensemble filter with the log speed's anomalies alone inflated
    after every analysis.

    The library's filter inflates the whole state's anomalies by one
    factor. Here each analysis is a filter of its own over one observation,
    started from the ensemble the last one left with its speed's anomalies
    multiplied by the scale's factor: since the speed does not move between
    analyses, that is inflating its forecast anomalies alone."""
    scale = experiment.scale
    space = experiment.state_space
    _, entries = observations(space, scale, experiment.noise_std)
    record = Record(name)
    started = time.perf_counter()
    members = [experiment.prior.sample(rng=rng) for _ in range(scale.members)]
    ensemble = EnsembleMeasure(space, members)
    previous = 0.0
    for entry, datum in zip(entries, data):
        problem = AssimilationProblem(experiment.system, [entry], start=previous)
        kind = EnsembleKalmanFilter(
            problem, ensemble, form=form, inflation=scale.inflation, rng=rng
        )
        try:
            measure = kind.start().analyze(datum)
        except SpeedTooHigh as error:
            record.stopped = f"at t = {entry[0]:g}: {error}"
            break
        record.keep(entry[0], *speed_law(experiment, measure), truth)
        speeds = np.array([np.asarray(member[2]) for member in measure.members])
        center = speeds.mean(axis=0)
        widened = center + scale.speed_inflation * (speeds - center)
        ensemble = EnsembleMeasure(
            space,
            [(m[0], m[1], s) for m, s in zip(measure.members, widened)],
        )
        previous = entry[0]
    record.seconds = time.perf_counter() - started
    return record


def walk(experiment: Experiment, /) -> Any:
    """The random walk of the log speed over an interval: the speed prior's
    shape, the scale's standard deviation a unit of time, on the ``theta``
    summand of the state."""
    scale = experiment.scale
    space = experiment.state_space
    put = space.inclusion("log_speed")

    def over(t: float, s: float) -> Any:
        factor = scale.walk_std * np.sqrt(t - s) / scale.speed_std
        return (factor * put) @ experiment.speed_prior

    return over


def runs(experiment: Experiment, data: tuple, truth: np.ndarray, rng: Any, /) -> list:
    """Every run of part D."""
    scale = experiment.scale
    walked = AssimilationProblem(
        experiment.system,
        observations(experiment.state_space, scale, experiment.noise_std)[1],
        process_error=walk(experiment),
    )
    records = []
    for form, label in (("stochastic", "stochastic"), ("square_root", "square root")):
        for name, problem in (
            (f"{label} EnKF", experiment.problem),
            (f"{label}, walk", walked),
        ):
            kind = EnsembleKalmanFilter(
                problem,
                experiment.prior,
                form=form,
                size=scale.members,
                inflation=scale.inflation,
                rng=rng,
            )
            records.append(run_filter(experiment, name, kind, data, truth))
            _report(records[-1])
        records.append(
            run_inflated(experiment, f"{label}, inflated", form, data, truth, rng)
        )
        _report(records[-1])
    kind = EnsembleKalmanFilter(
        experiment.problem,
        experiment.prior,
        form="square_root",
        size=scale.large_members,
        inflation=scale.inflation,
        rng=rng,
    )
    name = f"square root, {scale.large_members} members"
    records.append(run_filter(experiment, name, kind, data, truth))
    _report(records[-1])
    kind = ExtendedKalmanFilter(
        experiment.problem, experiment.prior, covariance=DenseCovariance()
    )
    records.append(run_filter(experiment, "extended KF", kind, data, truth))
    _report(records[-1])
    return records


def _report(record: Record, /) -> None:
    ending = "" if record.stopped is None else f"; stopped {record.stopped}"
    print(f"  {record.name}: {record.seconds:.1f} s{ending}")


def running_figure(
    records: list, reference: dict, truth: np.ndarray, outdir: pathlib.Path
) -> None:
    """Each run's error and spread in the log speed through the record,
    against the batch answer's."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for k, record in enumerate(records):
        style = "-" if "EnKF" in record.name or "extended" in record.name else "--"
        color = f"C{k}"
        top.semilogy(record.times, record.errors, style, color=color, label=record.name)
        bottom.semilogy(
            record.times, record.spreads, style, color=color, label=record.name
        )
    error = float(np.sqrt(np.mean((reference["mode"] - truth) ** 2)))
    spread = float(np.sqrt(np.mean(reference["sd"] ** 2)))
    top.axhline(error, color="k", lw=1.2, label="the batch MAP")
    bottom.axhline(spread, color="k", lw=1.2, label="the batch Laplace sd")
    top.set(ylabel="rms error of the log speed", title="error against the truth")
    bottom.set(xlabel="t", ylabel="rms sd of the log speed", title="spread")
    top.legend(fontsize=7, ncol=2)
    save(fig, outdir / "sequential_running.png", title=f"{TITLE}: through the record")


def final_figure(
    experiment: Experiment,
    records: list,
    reference: dict,
    truth: np.ndarray,
    outdir: pathlib.Path,
) -> None:
    """Each run's final law of the log speed against the batch answer's."""
    grid = experiment.grid
    columns = 4
    rows = int(np.ceil(len(records) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 3.2 * rows), sharex=True, sharey=True
    )
    mode, band = reference["mode"], 2.0 * reference["sd"]
    for ax, record in zip(axes.flat, records):
        ax.fill_between(
            grid, mode - band, mode + band, color="tab:blue", alpha=0.3, lw=0
        )
        ax.plot(grid, truth, "k", lw=1.0)
        if record.mean is not None:
            ax.plot(grid, record.mean, color="tab:orange", lw=1.0)
            ax.fill_between(
                grid,
                record.mean - 2 * record.sd,
                record.mean + 2 * record.sd,
                color="tab:orange",
                alpha=0.3,
                lw=0,
            )
            gap, ratio = _against(record, reference)
            title = f"{record.name}\nt = {record.times[-1]:g}: {gap:.1f} sd off, spread x{ratio:.2f}"
        else:
            title = f"{record.name}\nno analysis"
        ax.set_title(title, fontsize=9)
    for ax in axes.flat[len(records) :]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("log speed")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    save(
        fig,
        outdir / "sequential_final.png",
        title=f"{TITLE}: the last analysis (orange, 2 sd) against the batch "
        "answer (blue, 2 sd) and the truth (black)",
    )


def _against(record: Record, reference: dict, /) -> tuple[float, float]:
    """The root mean square of the final mean's gap to the MAP, in Laplace
    standard deviations, and the mean ratio of the spreads."""
    scaled = (record.mean - reference["mode"]) / reference["sd"]
    return float(np.sqrt(np.mean(scaled**2))), float(
        np.mean(record.sd / reference["sd"])
    )


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Part D at a scale."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "d")
    experiment = setup(scale)
    truth = truth_of(experiment)
    data = tuple(truth.data)
    true = np.asarray(truth.initial_state[2])
    print(
        f"{TITLE} at the {scale.name} scale: a state of {experiment.state_space.dim}, "
        f"{len(data)} analyses, {scale.members} members"
    )
    reference = batch_reference(experiment, truth, outdir)
    print(
        f"  the batch answer: the MAP's log speed {np.sqrt(np.mean((reference['mode'] - true) ** 2)):.4f} "
        f"rms off the truth, the Laplace sd {np.sqrt(np.mean(reference['sd'] ** 2)):.4f} rms"
    )
    print(
        f"  the prior's mean, a speed of one everywhere, is "
        f"{np.sqrt(np.mean(true**2)):.4f} rms off the truth"
    )
    print("the filters:")
    records = runs(experiment, data, true, rng)
    results = {}
    print("at the last analysis, against the batch answer:")
    for record in records:
        if record.mean is None:
            continue
        gap, ratio = _against(record, reference)
        stopped = (
            "" if record.stopped is None else f", stopped at t = {record.times[-1]:g}"
        )
        print(
            f"  {record.name:24s} error {record.errors[-1]:.4f} rms; {gap:5.1f} "
            f"Laplace sd off the MAP, spread x{ratio:.2f} the Laplace{stopped}"
        )
        results[record.name] = {
            "gap": gap,
            "ratio": ratio,
            "error": record.errors[-1],
            "stopped": record.stopped,
        }
    results["prior error"] = float(np.sqrt(np.mean(true**2)))
    results["batch error"] = float(np.sqrt(np.mean((reference["mode"] - true) ** 2)))
    running_figure(records, reference, true, outdir)
    final_figure(experiment, records, reference, true, outdir)
    print(f"part D: {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    """Run part D from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
