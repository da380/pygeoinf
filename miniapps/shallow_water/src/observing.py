"""The record: what is observed, when, and the problem it makes with the model.

An analysis every ``cadence`` seconds over the window. At each, every tide
gauge reads the height at its point, and the altimetry tracks passing in
the interval are seen along their samples: the tracks split into as many
groups as there are analyses in a day, taken in turn, so that every track is
seen once a day. Each instrument is a point evaluation of the state's height
with isotropic Gaussian noise on its own data space, the two joined into one
problem whose errors are independent; each observation carries a Cholesky
factorization as its solver, its data few enough to factorize once.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from pygeoinf.assimilation import (
    AssimilationProblem,
    AutonomousSystem,
    LinearAutonomousSystem,
)
from pygeoinf.inference.problem import LinearForwardProblem
from pygeoinf.numerics.solvers import CholeskySolver
from pygeoinf.probability.gaussian import GaussianMeasure

from . import places
from .experiment import Setup
from .scale import Scale
from .space import point_evaluation

__all__ = ["Record", "record"]

DAY = 86400.0


@dataclasses.dataclass(frozen=True)
class Record:
    """The instruments, the observation times and the problem.

    Attributes:
        gauges: the gauges' points, km.
        groups: the tracks' points, km, group by group: the tracks seen at
            the first analysis of a day, at the second, and so on.
        times: the analyses' times, s.
        problem: the assimilation problem.
    """

    gauges: np.ndarray
    groups: list[np.ndarray]
    times: list[float]
    problem: AssimilationProblem

    def points(self, k: int, /) -> np.ndarray:
        """The points observed at the k-th analysis, gauges first."""
        group = self.groups[k % len(self.groups)]
        return np.vstack([self.gauges, group]) if len(group) else self.gauges

    def first(self, count: int, /) -> AssimilationProblem:
        """The problem of the first *count* analyses."""
        problem = self.problem
        entries = list(zip(problem.times, problem.forward_problems, problem.solvers))
        return AssimilationProblem(
            problem.system,
            entries[:count],
            process_error=problem.process_error,
        )


def _instrument(s: Setup, points: np.ndarray, std: float, /) -> LinearForwardProblem:
    evaluation = point_evaluation(s.space, points) @ s.water.height()
    noise = GaussianMeasure.from_standard_deviation(evaluation.codomain, float(std))
    return LinearForwardProblem(evaluation, error=noise)


def record(s: Setup, scale: Scale, /, *, linear: bool) -> Record:
    """The scale's record on the setup's model: its linear option, or the
    nonlinear model."""
    gauges = places.gauge_points(s.main, scale.gauges)
    tracks = places.track_points(s.main, scale.tracks, scale.track_spacing)
    per_day = max(1, round(DAY / scale.cadence))
    groups = []
    for j in range(per_day):
        members = [tracks[i] for i in range(len(tracks)) if i % per_day == j]
        groups.append(np.vstack(members) if members else np.zeros((0, 2)))
    problems = []
    for group in groups:
        instruments = [_instrument(s, gauges, scale.gauge_noise)]
        if len(group):
            instruments.append(_instrument(s, group, scale.track_noise))
        problems.append(
            LinearForwardProblem.from_direct_sum(instruments)
            if len(instruments) > 1
            else instruments[0]
        )
    count = round(scale.window / scale.cadence)
    times = [scale.cadence * (k + 1) for k in range(count)]
    observations = [
        (time, problems[k % per_day], CholeskySolver()) for k, time in enumerate(times)
    ]
    water = s.water
    system: Any = (
        LinearAutonomousSystem(water.state, propagator=water.linear_propagator)
        if linear
        else AutonomousSystem(water.state, propagator=water.propagator)
    )
    process_error = (
        water.process_error(s.wind.measure, scale.cadence) if scale.wind else None
    )
    problem = AssimilationProblem(system, observations, process_error=process_error)
    return Record(gauges=gauges, groups=groups, times=times, problem=problem)
