"""The ensemble filter of part B, shared with its animation: its two forms,
its taper, the filter itself and its run through the data."""

from __future__ import annotations

from typing import Any

import numpy as np

from pygeoinf.assimilation import (
    AssimilationProblem,
    EnsembleFilterResult,
    EnsembleKalmanFilter,
    Localization,
)

from .common import part_rng
from .native import mfemfields
from .priors import matern
from .scale import Scale
from .space import point_evaluation

# Points offshore where the laws are compared besides the gauges, km.
OFFSHORE = ((1600.0, 500.0), (1000.0, 1500.0), (2800.0, 600.0), (2000.0, 1600.0))

FORMS = {
    "stochastic": "perturbed observations, localized",
    "square_root": "square root, inflated alone",
}


def localization(scale: Scale, s: Any, /) -> tuple[Localization, float]:
    """The taper, and the pointwise variance of the discretized prior it is
    built from, measured offshore: the prior is divided by it, since a taper
    must have unit variance and the prior's discretization does not quite."""
    correlation = matern(
        s.space,
        length=scale.localization_length,
        smoothness=scale.wind_smoothness,
        std=1.0,
        coast="extension",
        rational_rtol=scale.rational_rtol,
        solver_rtol=scale.solver_rtol,
        threads=scale.threads,
    )
    covariance = correlation.measure.covariance
    evaluation = point_evaluation(s.space, np.asarray(OFFSHORE))
    pushed = (evaluation @ covariance @ evaluation.adjoint).matrix(form="components")
    variance = float(np.mean(np.diag(pushed)))
    taper = Localization(
        s.water.copies((1.0 / variance) * covariance),
        multiplication=s.water.multiplication,
    )
    return taper, variance


def ensemble_filter(
    scale: Scale,
    s: Any,
    problem: AssimilationProblem,
    form: str,
    taper: Localization,
    /,
) -> EnsembleKalmanFilter:
    """The ensemble filter of a form: localized by the taper with perturbed
    observations, inflated alone in square-root form."""
    if form not in FORMS:
        raise ValueError(
            f"The filter's form is one of {', '.join(FORMS)}, not {form!r}."
        )
    return EnsembleKalmanFilter(
        problem,
        s.initial,
        form=form,
        size=scale.members,
        inflation=scale.inflation,
        localization=taper if form == "stochastic" else None,
        rng=part_rng(scale.seed, "b"),
        n_jobs=scale.n_jobs,
    )


def assimilate(state: Any, data: Any, /) -> tuple[EnsembleFilterResult, str | None]:
    """A started filter through the data in turn, stopping where a member's
    run breaks in a forecast: what was assimilated before it, and the
    model's error, or None when every datum was assimilated.

    A filter whose spread has collapsed can move its members out of the
    model's range: the forecast after such an analysis runs a member dry,
    and the model raises its ``ModelBreak``. Errors of any other kind are
    raised.
    """
    for datum in data:
        try:
            state.analyze(datum)
        except mfemfields.ModelBreak as error:
            return state.result(), str(error)
    return state.result(), None
