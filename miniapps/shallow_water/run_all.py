"""Every part in order: A and B.

A, the model: shallow water on the coastal sea, its checks and its costs,
the two models against the amplitude, and a Kelvin wave. B, the ensemble
Kalman filter on the nonlinear model, localized with perturbed observations
and in square-root form with inflation alone.

``python run_all.py`` for the full scale, ``--quick`` for the small one; the
scale's fields are options, applied to the preset and passed to every part.
"""

from __future__ import annotations

import pathlib
import time

import ensemble
import model
from src.common import parse
from src.scale import FULL, QUICK, Scale


def run_all(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run the parts in order and return what each produced."""
    started = time.perf_counter()
    results = {}
    for part, module in (("a", model), ("b", ensemble)):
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
