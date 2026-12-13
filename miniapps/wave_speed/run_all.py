"""Every part in order: A to E.

A, the model: the wave equation with its speed in the state, leapfrog's
energy and dispersion, and its derivative and adjoint checked. B, one wave
speed: its exact posterior from the Kalman filter's evidence, and the
augmented filters against it. C, the speed field as a nonlinear inverse
problem: the MAP, the Laplace approximation and Hamiltonian Monte Carlo.
D, the field sequentially: the augmented filters and the collapse of the
speed's spread, against C's answer. E, cadence: the ensemble filter
analyzing at different intervals, the ensemble smoother and multiple data
assimilation, against C's answer.

``python run_all.py`` for the full scale, ``--quick`` for the small one; the
scale's fields are options, applied to the preset and passed to every part.
"""

from __future__ import annotations

import pathlib
import time

import batch
import cadence
import model
import one_speed
import sequential
from src.common import parse
from src.scale import FULL, QUICK, Scale

PARTS = (
    ("a", model),
    ("b", one_speed),
    ("c", batch),
    ("d", sequential),
    ("e", cadence),
)


def run_all(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run the parts in order and return what each produced."""
    started = time.perf_counter()
    results = {}
    for part, module in PARTS:
        results[part] = module.run(scale, outdir=outdir)
        print()
    print(f"total {time.perf_counter() - started:.1f} s; figures in {outdir}")
    return results


def main() -> None:
    """Run every part from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run_all(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
