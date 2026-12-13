"""Part D, set: brackets on the eight averages over every model the prior's
ellipsoid holds that fits the data to within the noise ball.

The data scaled by their errors, so that the noise set is the ball holding
the scaled error with the given probability; the constraint set the ambient
ellipsoid of the prior conditioned on the mantle's mass and moment of
inertia, the fields weighted by their prior sizes; the forward operator
composed with the projection orthogonal in the ellipsoid's metric onto the
perturbations that keep them. Three answers:

- **linearized about the reference**, the Backus-Gilbert-Parker set of the
  problem linearized there: exact for that problem and neither inside nor
  outside the nonlinear one, and drawn per depth range from supports on a
  fan of directions;
- **the nonlinear set on an estimated claim**: a local search, the
  certificate of global optimality and the dual convexified over the
  ellipsoid, the claim about the forward operator's remainder estimated
  from the frequencies at sampled models;
- **the nonlinear set on a certified claim**: the same, the claim proved
  from the structure of the discrete eigenproblem (``src/claim.py``), so
  that every outer value is a bound.

And how loose the certified claim is: on cells about models of the
ellipsoid, its box against the largest remainder met at models drawn in
the cell.

Shown: each average's brackets against the truth; per depth range, the
shear average against the density average, the ellipsoid's reach and the
linearized set, the nonlinear brackets, the truth. Printed: the brackets,
what the certified ones cost against the estimated ones, the certified
claim's looseness, the time.

Run as ``python sets.py [--quick] [options]``; ``--help`` lists them.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np

from pygeoinf.geometry.nonlinear import (
    Cell,
    ConvexifiedDual,
    NonlinearFeasiblePropertySet,
    SampledRemainder,
)
from src.common import parse, part_rng, plt, save
from src.experiment import Experiment, setup
from src.scale import FULL, QUICK, Scale
from src.setting import SetProblem, set_problem


def brackets(results: list, count: int, /) -> np.ndarray:
    """``(lower, upper)`` outer values, and the attained ones, from the
    supports along ``+e_i`` then ``-e_i``."""
    upper = np.array([r.value for r in results[:count]])
    lower = -np.array([r.value for r in results[count:]])
    upper_in = np.array([r.inner for r in results[:count]])
    lower_in = -np.array([r.inner for r in results[count:]])
    return np.vstack([lower, upper, lower_in, upper_in])


def axes_directions(count: int, /) -> list[np.ndarray]:
    eye = np.eye(count)
    return [eye[i] for i in range(count)] + [-eye[i] for i in range(count)]


def prior_reach(experiment: Experiment, problem: SetProblem, /) -> np.ndarray:
    """The ellipsoid's reach along each average, ``sqrt(q T P C P* T* q)``."""
    space = experiment.model_space
    gram_inverse = np.linalg.inv(space.gram_matrix())
    covariance = (
        gram_inverse @ problem.prior.covariance.matrix(form="galerkin") @ gram_inverse
    )
    rows = problem.properties.matrix(form="components")
    return np.sqrt(np.einsum("ij,jk,ik->i", rows, covariance, rows)), rows, covariance


def solve(experiment: Experiment, problem: SetProblem, *, estimated: bool, rng) -> dict:
    """The linearized set's brackets and fans, and the nonlinear brackets on
    the certified claim and, if asked, on the estimated one."""
    scale = experiment.scale
    feasible = NonlinearFeasiblePropertySet(
        problem.forward,
        problem.properties,
        problem.prior,
        problem.data,
        noise=problem.noise,
    )
    count = len(experiment.property_names)
    directions = axes_directions(count)
    found: dict = {}

    started = time.perf_counter()
    linear = feasible.linearized(experiment.model_space.zero())
    found["linear"] = brackets([linear.support_result(q) for q in directions], count)
    regions = count // 2
    angles = np.linspace(0.0, 2.0 * np.pi, scale.fan_directions, endpoint=False)
    fans = []
    for k in range(regions):
        values = []
        for angle in angles:
            q = np.zeros(count)
            q[k], q[k + regions] = np.cos(angle), np.sin(angle)
            values.append(linear.support_result(q).value)
        fans.append((angles, np.array(values)))
    found["fans"] = fans
    found["linear seconds"] = time.perf_counter() - started

    claims = {"certified": problem.claim}
    if estimated:
        claims["estimated"] = SampledRemainder(
            problem.forward,
            samples=scale.sampled_samples,
            safety=scale.sampled_safety,
            rng=rng,
            across=lambda: experiment.conditioning(experiment.prior.sample(rng=rng)),
            within=problem.prior,
        )
    for name, claim in claims.items():
        started = time.perf_counter()
        results = feasible.support_sweep(
            directions, via=ConvexifiedDual(claim), n_jobs=scale.set_jobs
        ).results
        found[name] = brackets(results, count)
        found[name + " closed"] = [bool(r.converged) for r in results]
        found[name + " seconds"] = time.perf_counter() - started
    return found


def brackets_figure(
    runs: list[tuple[str, Experiment, dict, np.ndarray]], outdir: pathlib.Path
) -> None:
    """Each average's brackets as fractions of the ellipsoid's reach along
    it, which is printed beside the average's name."""
    fig, axes = plt.subplots(
        1, len(runs), figsize=(8 * len(runs), 5.5), layout="constrained", sharey=True
    )
    for ax, (title, experiment, found, reach) in zip(np.atleast_1d(axes), runs):
        names = experiment.property_names
        y = np.arange(len(names))[::-1]
        ax.axvspan(-1.0, 1.0, color="0.94", label="the ellipsoid's reach")
        offsets = {"linear": 0.22, "estimated": 0.0, "certified": -0.22}
        styles = {
            "linear": dict(color="C0", label="linearized about the reference"),
            "estimated": dict(color="C1", label="nonlinear, estimated claim"),
            "certified": dict(color="C3", label="nonlinear, certified claim"),
        }
        for key, offset in offsets.items():
            if key not in found:
                continue
            lower, upper = found[key][0] / reach, found[key][1] / reach
            for k in range(len(names)):
                ax.plot(
                    [lower[k], upper[k]],
                    [y[k] + offset] * 2,
                    lw=4,
                    solid_capstyle="butt",
                    **(styles[key] if k == 0 else {"color": styles[key]["color"]}),
                )
        ax.plot(experiment.true_properties / reach, y, "k*", ms=9, label="truth")
        labels = [f"{name} (±{100 * r:.2g}%)" for name, r in zip(names, reach)]
        ax.set_yticks(y, labels)
        ax.axvline(0.0, color="k", lw=0.4)
        ax.set_xlim(-1.1, 1.1)
        ax.set_xlabel("depth average, as a fraction of the ellipsoid's reach along it")
        ax.set_title(title, fontsize=10)
    fig.legend(
        *np.atleast_1d(axes)[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        fontsize=8,
    )
    save(fig, outdir / "d_brackets.png", title="Sets: brackets on the eight averages")


def regions_figure(
    experiment: Experiment,
    problem: SetProblem,
    found: dict,
    outdir: pathlib.Path,
) -> None:
    names = experiment.property_names
    regions = len(names) // 2
    _, rows, covariance = prior_reach(experiment, problem)
    fig, axes = plt.subplots(
        1, regions, figsize=(4.2 * regions, 4.4), layout="constrained"
    )
    circle = np.linspace(0.0, 2.0 * np.pi, 200)
    for k, ax in enumerate(np.atleast_1d(axes)):
        pair = [k, k + regions]
        block = rows[pair] @ covariance @ rows[pair].T
        root = np.linalg.cholesky(block)
        ellipse = 100.0 * root @ np.vstack([np.cos(circle), np.sin(circle)])
        ax.fill(ellipse[0], ellipse[1], color="0.92", label="the ellipsoid's reach")
        angles, values = found["fans"][k]
        # The polygon cut out by the fan's half-planes, by its vertices.
        normals = np.vstack([np.cos(angles), np.sin(angles)]).T
        vertices = []
        for i in range(len(angles)):
            j = (i + 1) % len(angles)
            matrix = normals[[i, j]]
            vertices.append(np.linalg.solve(matrix, values[[i, j]]))
        vertices = 100.0 * np.array(vertices + vertices[:1])
        ax.fill(
            vertices[:, 0],
            vertices[:, 1],
            color="C0",
            alpha=0.35,
            label="linearized set",
        )
        for key, color, ls in (("estimated", "C1", "-"), ("certified", "C3", "--")):
            if key not in found:
                continue
            low, high = 100.0 * found[key][0][pair], 100.0 * found[key][1][pair]
            ax.plot(
                [low[0], high[0], high[0], low[0], low[0]],
                [low[1], low[1], high[1], high[1], low[1]],
                color=color,
                ls=ls,
                label=f"nonlinear brackets, {key} claim",
            )
        ax.plot(
            100.0 * experiment.true_properties[pair[0]],
            100.0 * experiment.true_properties[pair[1]],
            "k*",
            ms=10,
            label="truth",
        )
        ax.set_title(names[k].split(" ", 1)[1], fontsize=10)
        ax.set_xlabel("shear modulus average (%)")
        ax.set_ylabel("density average (%)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    save(
        fig,
        outdir / "d_regions.png",
        title="Sets: shear against density, region by region",
    )


def claim_looseness(
    experiment: Experiment,
    problem: SetProblem,
    rng,
    /,
    *,
    cells: int = 3,
    draws: int = 10,
    radius: float = 0.1,
) -> dict:
    """The certified claim's box against the remainders met in a few cells:
    each cell about a model of the ellipsoid, of radius a fraction of a
    prior draw's size, the remainder of the scaled frequencies at models
    drawn in it, and for each datum the box's half-width over the largest
    remainder met."""
    space = experiment.model_space
    size = experiment.draw_size()
    forward, claim = problem.forward, problem.claim
    ratios, held = [], True
    for _ in range(cells):
        draw = experiment.conditioning(experiment.prior.sample(rng=rng))
        center = space.scale(0.5, draw)
        cell = Cell(space, center, radius=radius * size)
        box = claim.remainder_set(cell)
        lower, upper = np.asarray(box.lower), np.asarray(box.upper)
        local = forward.at(center)
        largest = np.zeros(len(lower))
        for _ in range(draws):
            step = experiment.prior.sample(rng=rng)
            step = space.scale(radius * size / space.norm(step), step)
            remainder = (
                forward(space.add(center, step)) - local.value - local.derivative(step)
            )
            held &= bool(np.all((lower <= remainder) & (remainder <= upper)))
            largest = np.maximum(largest, np.abs(remainder))
        ratios.append(np.maximum(-lower, upper) / largest)
    ratios = np.concatenate(ratios)
    return {
        "median": float(np.median(ratios)),
        "least": float(np.min(ratios)),
        "data": len(experiment.modes),
        "cells": cells,
        "radius": radius,
        "held": held,
    }


def report(experiment: Experiment, found: dict, reach: np.ndarray, /) -> dict:
    names, truth = experiment.property_names, experiment.true_properties
    keys = [key for key in ("linear", "estimated", "certified") if key in found]
    print("brackets (%), " + ", ".join(keys) + "; the ellipsoid's reach; the truth")
    for k, name in enumerate(names):
        cells = "  ".join(
            f"[{100 * found[key][0][k]:+7.3f}, {100 * found[key][1][k]:+7.3f}]"
            for key in keys
        )
        print(f"  {name:<26s} {cells}  {100 * reach[k]:6.3f}  {100 * truth[k]:+7.3f}")
    out: dict = {}
    for key in keys:
        lower, upper = found[key][0], found[key][1]
        out[key + " outer"] = (lower, upper)
        out[key + " attained"] = (found[key][2], found[key][3])
        out[key + " holds truth"] = bool(
            np.all((lower <= truth + 1e-12) & (truth <= upper + 1e-12))
        )
        out[key + " width"] = upper - lower
    if "certified" in found:
        attained = found["certified"][3] - found["certified"][2]
        out["certified over attained"] = out["certified width"] / np.where(
            attained > 0.0, attained, np.nan
        )
        out["certified over reach"] = out["certified width"] / (2.0 * reach)
        print(
            "the certified brackets' widths over the attained ones: "
            + ", ".join(f"{v:.2f}" for v in out["certified over attained"])
        )
        print(
            "the certified brackets' widths over the ellipsoid's reach: "
            + ", ".join(f"{v:.2f}" for v in out["certified over reach"])
        )
    for key in keys:
        print(f"the truth within every {key} bracket: {out[key + ' holds truth']}")
    return out


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    started = time.perf_counter()
    print(f"\n=== D. Set ({scale.name} scale) ===")
    experiment = setup(scale)
    rng = part_rng(scale.seed, "d")
    problem = set_problem(experiment, level=scale.set_level)
    reach, _, _ = prior_reach(experiment, problem)
    distance = float(np.linalg.norm(problem.forward(experiment.truth) - problem.data))
    print(
        f"noise ball radius {problem.noise.radius:.2f} in scaled data, the truth's "
        f"misfit {distance:.2f}; the truth in the ellipsoid: "
        f"{problem.prior.contains(experiment.truth)}"
    )
    found = solve(experiment, problem, estimated=True, rng=rng)
    print(
        f"linearized set {found['linear seconds']:.1f} s; nonlinear, estimated "
        f"claim {found['estimated seconds']:.1f} s ({sum(found['estimated closed'])} "
        f"of {len(found['estimated closed'])} closed), certified claim "
        f"{found['certified seconds']:.1f} s ({sum(found['certified closed'])} closed)"
    )
    results = report(experiment, found, reach)

    looseness = claim_looseness(experiment, problem, rng)
    results["looseness"] = looseness
    print(
        "the certified claim's box over the largest remainder met, on cells of "
        f"radius {looseness['radius']:g} of a prior draw: median "
        f"{looseness['median']:.3g}, least {looseness['least']:.3g}, over "
        f"{looseness['data']} data on {looseness['cells']} cells; no remainder "
        f"outside its box: {looseness['held']}"
    )

    brackets_figure(
        [
            (
                f"priors of {100 * scale.shear_std:g}% (shear) and "
                f"{100 * scale.density_std:g}% (density)",
                experiment,
                found,
                reach,
            )
        ],
        outdir,
    )
    regions_figure(experiment, problem, found, outdir)
    print(f"part D took {time.perf_counter() - started:.1f} s")
    return results


def main() -> None:
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
