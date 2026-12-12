"""Every part in order: A to E.

A, the ladder: the mesh, the space, white noise, the measure and the
rational functions, checked. B, the boundary: what each coastal condition
does to a prior. C, the coast-following prior. D, the posterior from gauges
and altimetry tracks. E, the evidence across scale, smoothness, anisotropy
and coastal treatment.

``python run_all.py`` for the full scale, ``--quick`` for the small one; the
scale's fields are options, applied to the preset and passed to every part.
"""

from __future__ import annotations

import pathlib
import time

import anisotropy
import boundary
import evidence
import ladder
import posterior
from src.common import parse
from src.scale import FULL, QUICK, Scale


def run_all(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run the parts in order and return what each produced."""
    started = time.perf_counter()
    results = {}
    for part, module in (
        ("a", ladder),
        ("b", boundary),
        ("c", anisotropy),
        ("d", posterior),
        ("e", evidence),
    ):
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
