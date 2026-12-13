"""Every part of the toroidal_modes app, in order: the model, the point, the
measure and the set answers.

Run as ``python run_all.py [--quick] [options]``; ``--help`` lists them.
"""

from __future__ import annotations

import pathlib
import time

import bayesian
import model
import point
import sets
from src.common import parse
from src.scale import FULL, QUICK, Scale

PARTS = (
    ("a", model),
    ("b", point),
    ("c", bayesian),
    ("d", sets),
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
