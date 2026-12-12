"""Part E, cadence: how often to analyze, against the nonlinearity.

The same record and the same ensemble filter, with perturbed observations,
analyzing at different intervals. An analysis every ``L`` assimilates the
readings of the next ``L`` at once, from the state at its start: one
observation whose map runs the ensemble's members over the stretch and reads
them at each of its analysis times. So every cadence sees every datum, and
only how they are grouped changes. The analysis treats its map as if it
were linear in the members' spread: the longer the stretch, the further the
waves carry a speed error and the less that holds.

At the long end, the ensemble smoother: the whole record as one observation
at the start, the members run over the window once. And multiple data
assimilation, the iterated smoother: the same analysis of the whole record
repeated, each time with the errors' variances multiplied by the number of
repeats, so that the inflations' reciprocals sum to one and a linear
problem gets the smoother's answer, while a nonlinear one takes smaller
steps from members rerun between them.

Each is compared with part C's batch answer, the MAP with the Laplace
Gaussian's spread. The ensemble's size is the same throughout, so more
analyses also mean more of the sampling error that shrinks a small
ensemble's spread (part D); and a run stops where any member's speed passes
the largest the time step is stable at.

``python cadence.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import EuclideanSpace, ForwardProblem, GaussianMeasure
from pygeoinf.assimilation import (
    AssimilationProblem,
    EnsembleKalmanFilter,
    EnsembleMeasure,
)
from pygeoinf.probability.base import product
from src.common import parse, part_rng, save
from src.experiment import Experiment, record_operator, setup
from src.model import SpeedTooHigh
from src.reference import batch_reference, truth_of
from src.scale import FULL, QUICK, Scale

TITLE = "Wave speed, part E"


@dataclasses.dataclass
class Outcome:
    """What a run of the ensemble filter made of the log speed.

    Attributes:
        name: the run.
        mean: the members' mean log speed at the grid's points at the end.
        sd: their standard deviation there.
        analyses: how many analyses it made.
        stopped: why it stopped before the end, or None.
        seconds: the time it took.
    """

    name: str
    mean: np.ndarray | None = None
    sd: np.ndarray | None = None
    analyses: int = 0
    stopped: str | None = None
    seconds: float = 0.0


def _speeds(measure: EnsembleMeasure, /) -> tuple[np.ndarray, np.ndarray]:
    speeds = np.array([np.asarray(member[2]) for member in measure.members])
    return speeds.mean(axis=0), speeds.std(axis=0, ddof=1)


def stretch(
    experiment: Experiment, count: int, variance: float = 1.0, /
) -> ForwardProblem:
    """The readings of *count* analyses as one observation of the state at
    the start of the stretch, with the errors' variances multiplied by
    *variance*."""
    scale = experiment.scale
    error = GaussianMeasure.from_standard_deviation(
        EuclideanSpace(len(scale.receivers)), experiment.noise_std * np.sqrt(variance)
    )
    errors = product([error] * count)
    return ForwardProblem(
        record_operator(experiment, errors.domain, count), error=errors
    )


def at_cadence(
    experiment: Experiment, interval: float, data: tuple, rng: Any, /
) -> Outcome:
    """The ensemble filter analyzing every *interval*, each analysis the
    readings up to the next."""
    scale = experiment.scale
    count = round(interval / scale.cadence)
    blocks = len(data) // count
    if (
        count < 1
        or abs(count * scale.cadence - interval) > 1e-9
        or blocks * count != len(data)
    ):
        raise ValueError(
            f"An analysis every {interval:g} groups the readings, every "
            f"{scale.cadence:g} over {scale.window:g}: it must be a whole "
            "number of readings that divides the record."
        )
    observation = stretch(experiment, count)
    starts = interval * np.arange(blocks)
    problem = AssimilationProblem(
        experiment.system, [(float(t), observation) for t in starts]
    )
    kind = EnsembleKalmanFilter(
        problem,
        experiment.prior,
        form="stochastic",
        size=scale.members,
        inflation=scale.inflation,
        rng=rng,
    )
    outcome = Outcome(f"every {interval:g}")
    started = time.perf_counter()
    state = kind.start()
    for block in range(blocks):
        try:
            measure = state.analyze(tuple(data[block * count : (block + 1) * count]))
        except SpeedTooHigh as error:
            outcome.stopped = f"at t = {starts[block]:g}: {error}"
            break
        outcome.mean, outcome.sd = _speeds(measure)
        outcome.analyses += 1
    outcome.seconds = time.perf_counter() - started
    return outcome


def smoother(experiment: Experiment, repeats: int, data: tuple, rng: Any, /) -> Outcome:
    """The ensemble smoother, the whole record analyzed at the start; with
    *repeats* above one, multiple data assimilation."""
    scale = experiment.scale
    count = len(data)
    observation = stretch(experiment, count, float(repeats))
    problem = AssimilationProblem(experiment.system, [(0.0, observation)])
    name = "smoother" if repeats == 1 else f"smoother, {repeats} repeats"
    outcome = Outcome(name)
    started = time.perf_counter()
    prior: Any = experiment.prior
    for _ in range(repeats):
        options = {"size": scale.members} if prior is experiment.prior else {}
        kind = EnsembleKalmanFilter(
            problem,
            prior,
            form="stochastic",
            inflation=scale.inflation,
            rng=rng,
            **options,
        )
        try:
            prior = kind.start().analyze(tuple(data))
        except SpeedTooHigh as error:
            outcome.stopped = f"at analysis {outcome.analyses + 1}: {error}"
            break
        outcome.mean, outcome.sd = _speeds(prior)
        outcome.analyses += 1
    outcome.seconds = time.perf_counter() - started
    return outcome


def _against(outcome: Outcome, reference: dict, /) -> tuple[float, float]:
    scaled = (outcome.mean - reference["mode"]) / reference["sd"]
    return float(np.sqrt(np.mean(scaled**2))), float(
        np.mean(outcome.sd / reference["sd"])
    )


def final_figure(
    experiment: Experiment,
    outcomes: list,
    reference: dict,
    truth: np.ndarray,
    outdir: pathlib.Path,
) -> None:
    """Each run's law of the log speed at the end against the batch
    answer's."""
    grid = experiment.grid
    columns = min(len(outcomes), 3)
    rows = int(np.ceil(len(outcomes) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.5 * columns, 3.4 * rows), sharex=True, sharey=True
    )
    axes = np.atleast_2d(axes)
    mode, band = reference["mode"], 2.0 * reference["sd"]
    for ax, outcome in zip(axes.flat, outcomes):
        ax.fill_between(
            grid, mode - band, mode + band, color="tab:blue", alpha=0.3, lw=0
        )
        ax.plot(grid, truth, "k", lw=1.0)
        if outcome.mean is None:
            ax.set_title(f"{outcome.name}: no analysis", fontsize=9)
            continue
        ax.plot(grid, outcome.mean, color="tab:orange", lw=1.0)
        ax.fill_between(
            grid,
            outcome.mean - 2 * outcome.sd,
            outcome.mean + 2 * outcome.sd,
            color="tab:orange",
            alpha=0.3,
            lw=0,
        )
        gap, ratio = _against(outcome, reference)
        stopped = "" if outcome.stopped is None else ", stopped"
        ax.set_title(
            f"{outcome.name}{stopped}\n{gap:.1f} sd off, spread x{ratio:.2f}",
            fontsize=9,
        )
    for ax in axes.flat[len(outcomes) :]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("log speed")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    save(
        fig,
        outdir / "cadence_final.png",
        title=f"{TITLE}: the ensemble's last law (orange, 2 sd) against the "
        "batch answer (blue, 2 sd) and the truth (black)",
    )


def summary_figure(outcomes: list, reference: dict, outdir: pathlib.Path) -> None:
    """The gap to the batch answer and the spread, for every run."""
    names = [
        outcome.name + ("\n(stopped)" if outcome.stopped is not None else "")
        for outcome in outcomes
        if outcome.mean is not None
    ]
    pairs = [_against(o, reference) for o in outcomes if o.mean is not None]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    positions = np.arange(len(names))
    left.bar(positions, [gap for gap, _ in pairs], color="tab:orange")
    left.set(
        ylabel="rms of (mean - MAP) / Laplace sd",
        title="the gap to the batch answer",
        yscale="log",
    )
    right.bar(positions, [ratio for _, ratio in pairs], color="tab:blue")
    right.axhline(1.0, color="k", lw=0.8)
    right.set(ylabel="sd / Laplace sd", title="the spread")
    for ax in (left, right):
        ax.set_xticks(positions, names, rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    save(
        fig, outdir / "cadence_summary.png", title=f"{TITLE}: against the batch answer"
    )


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Part E at a scale."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "e")
    experiment = setup(scale)
    truth = truth_of(experiment)
    data = tuple(truth.data)
    true = np.asarray(truth.initial_state[2])
    print(
        f"{TITLE} at the {scale.name} scale: {len(data)} readings of the "
        f"receivers, {scale.members} members, the stochastic form"
    )
    reference = batch_reference(experiment, truth, outdir)
    print(
        f"  the prior's mean is {np.sqrt(np.mean(true**2)):.4f} rms off the truth, "
        f"the batch MAP {np.sqrt(np.mean((reference['mode'] - true) ** 2)):.4f}"
    )
    outcomes = [
        at_cadence(experiment, interval, data, rng) for interval in scale.cadences
    ]
    outcomes.append(smoother(experiment, 1, data, rng))
    outcomes.append(smoother(experiment, scale.mda_steps, data, rng))
    results = {}
    for outcome in outcomes:
        ending = "" if outcome.stopped is None else f"; stopped {outcome.stopped}"
        if outcome.mean is None:
            print(f"  {outcome.name:22s} no analysis{ending}")
            continue
        gap, ratio = _against(outcome, reference)
        error = float(np.sqrt(np.mean((outcome.mean - true) ** 2)))
        print(
            f"  {outcome.name:22s} {outcome.analyses:3d} analyses, "
            f"{outcome.seconds:5.1f} s: error {error:.4f} rms; {gap:6.1f} Laplace "
            f"sd off the MAP, spread x{ratio:.2f} the Laplace{ending}"
        )
        results[outcome.name] = {
            "gap": gap,
            "ratio": ratio,
            "error": error,
            "stopped": outcome.stopped,
        }
    final_figure(experiment, outcomes, reference, true, outdir)
    summary_figure(outcomes, reference, outdir)
    print(f"part E: {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    """Run part E from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
