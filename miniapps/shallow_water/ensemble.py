"""Part B, the ensemble Kalman filter on the nonlinear model.

The truth is a run of the nonlinear model from a draw of the initial state's
law, under a wind renewed at every analysis, observed by the tide gauges at
every analysis and by the altimetry tracks passing. The filter needs the
model forward only: its members run the nonlinear model, on threads, and
no derivative is asked for. In both forms, with multiplicative inflation:

- **perturbed observations** (``"stochastic"``), localized: the forecast
  covariance tapered by a correlation of unit variance, the random-fields
  app's extension prior of the localization's length, copied into every
  field so that it tapers the covariances between fields as it does those
  within one; members multiply field by field at the space's nodes;
- **the deterministic square root**, with inflation alone: it recombines
  the members' anomalies, which span fewer directions than a tapered
  covariance has, and takes no taper.

Each form's figure shows its own forecast against its own analysis at four
gauges; the numbers that compare them, the error of the height at points
against the truth, the members' spread and how often the truth lies within
two standard deviations, are printed. A filter whose spread has collapsed
moves its members out of the model's range: where a member's run breaks in
a forecast, the form's record ends at the analysis before, and the break is
printed.

``python ensemble.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.common import on_threads, parse, part_rng, save
from src.experiment import setup
from src.filtering import FORMS, OFFSHORE, assimilate, ensemble_filter, localization
from src.observing import record
from src.scale import FULL, QUICK, Scale
from src.space import point_evaluation
from src.water import HOUR


def _moments(ensemble: Any, evaluation: Any, /) -> tuple[np.ndarray, np.ndarray]:
    """An ensemble's mean and standard deviation at the points."""
    values = np.array([evaluation(member) for member in ensemble.members])
    return values.mean(axis=0), values.std(axis=0, ddof=1)


def _score(result: Any, truth: Any, evaluation: Any, /) -> dict:
    """At every analysis: the height's error at the points against the
    truth, the members' spread there, and how often the truth lies within
    two standard deviations."""
    errors, spreads, inside, total = [], [], 0, 0
    analyses = [_moments(a, evaluation) for a in result.analyses]
    forecasts = [_moments(f, evaluation) for f in result.forecasts]
    values = [evaluation(state) for state in truth.states]
    for k, (mean, std) in enumerate(analyses):
        value = values[k]
        errors.append(float(np.sqrt(np.mean((value - mean) ** 2))))
        spreads.append(float(np.sqrt(np.mean(std**2))))
        inside += int(np.sum(np.abs(value - mean) <= 2.0 * std))
        total += len(mean)
    return {
        "errors": errors,
        "spreads": spreads,
        "coverage": inside / total if total else math.nan,
        "analyses": analyses,
        "forecasts": forecasts,
        "truth": values,
    }


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part B and write its figures."""
    started = time.perf_counter()
    print(f"Part B, the ensemble Kalman filter ({scale.name} scale)")
    s = setup(scale)
    r = record(s, scale, linear=False)
    count = min(scale.filter_analyses, len(r.times))
    problem = r.first(count)
    truth = problem.simulate(s.initial, rng=part_rng(scale.seed, "t"))
    points = np.vstack([r.gauges, np.asarray(OFFSHORE)])
    evaluation = point_evaluation(s.space, points) @ s.water.height()
    print(
        f"  {count} analyses every {scale.cadence / HOUR:g} h with "
        f"{', '.join(str(len(r.points(k))) for k in range(len(r.groups)))} data "
        f"in turn; {scale.members} members of {s.water.state.dim} numbers; the "
        f"truth's height at the points {np.sqrt(np.mean([evaluation(x) ** 2 for x in truth.states])):.3f} m "
        "on average"
    )
    results: dict[str, Any] = {"points": points, "truth": truth}
    with on_threads():
        taper, variance = localization(scale, s)
        results["correlation_variance"] = variance
        print(
            f"  the localization's prior, of unit variance in the plane, has variance "
            f"{variance:.4f} at the offshore points on this mesh, and is divided by it"
        )
        for form in FORMS:
            clock = time.perf_counter()
            result, broke = assimilate(
                ensemble_filter(scale, s, problem, form, taper).start(), truth.data
            )
            score = _score(result, truth, evaluation)
            score["time"] = time.perf_counter() - clock
            score["broke"] = broke
            results[form] = score
            print(_line(FORMS[form], score, count))
    for form, title in FORMS.items():
        _figure(scale, r, results[form], form, title, outdir)
    print(f"  part B: {time.perf_counter() - started:.1f} s")
    return results


def _line(title: str, score: dict, count: int, /) -> str:
    """A form's printed line: its scores, and where a member's run broke."""
    errors, spreads, made = score["errors"], score["spreads"], len(score["errors"])
    line = f"  {title}: "
    if made:
        line += (
            f"the height's error at the points {errors[0]:.3f} m at the first "
            f"analysis and {errors[-1]:.3f} m at the last, the members' spread "
            f"{spreads[-1]:.3f} m; the truth within two standard deviations at "
            f"{100 * score['coverage']:.0f}% of the points; "
        )
    if score["broke"] is not None:
        line += (
            f"after {made} of {count} analyses a member's forecast broke "
            f"({score['broke']}); "
        )
    return line + f"{score['time']:.0f} s"


def _figure(
    scale: Scale,
    r: Any,
    score: dict,
    form: str,
    title: str,
    outdir: pathlib.Path,
    /,
) -> None:
    """The forecast and the analysis at the first four gauges, the first
    four of the points the score is taken at."""
    count = len(score["analyses"])
    hours = np.asarray(r.times[:count]) / HOUR
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.5), constrained_layout=True)
    for g, ax in enumerate(axes.ravel()):
        for laws, color, label, shift in (
            (score["forecasts"], "#9aa5b1", "forecast", -0.15),
            (score["analyses"], "#1f5fa8", "analysis", 0.15),
        ):
            mean = np.array([law[0][g] for law in laws])
            std = np.array([law[1][g] for law in laws])
            ax.errorbar(
                hours + shift,
                mean,
                yerr=2 * std,
                fmt="o",
                color=color,
                markersize=4,
                capsize=3,
                label=f"{label}, two standard deviations",
            )
        truth_here = [float(value[g]) for value in score["truth"][:count]]
        ax.plot(hours, truth_here, "k_", markersize=12, label="truth")
        ax.set_title(f"gauge {g + 1}", loc="left")
        ax.set_xlabel("hours")
        ax.set_ylabel("height (m)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    broke = (
        ""
        if score["broke"] is None
        else f"; a member's forecast broke after analysis {count}"
        if count
        else "; a member's first forecast broke"
    )
    save(
        fig,
        outdir / f"ensemble_{form}.png",
        title=f"shallow_water, part B: the ensemble filter, {title} ({scale.name})"
        f"{broke}",
    )


def main() -> None:
    """Run part B from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
