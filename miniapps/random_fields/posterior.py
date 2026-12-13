"""Part D, the posterior: tide gauges and altimetry tracks observing a field
read as sea-level anomaly, and what they say about it.

The truth is a draw of the coast-following Robin prior (``src/experiment.py``);
the data are its values at the gauges and along the tracks, with 2 cm of
noise at a gauge and 3 cm on a track by default. The prior is the truth's
own, and the answer is the posterior measure, from the library's
``LinearGaussianInversion``.

The inversion solves its normal equations in the data space, ``A Q A* + R``,
of the data's dimension, by Cholesky. Conjugate gradients, the library's
default, would be matrix-free there too, but every posterior draw would then
be a fresh iterative solve; with the data few and each application of ``A Q
A*`` a covariance application, forming that matrix once (one covariance
application a datum) and factorizing it makes every later solve free. The
model space stays matrix-free: nothing of it is ever assembled.

Shown, prior against posterior throughout: the data over the truth; the
posterior mean beside the truth; the prior's and the posterior's pointwise
standard deviation, each sampled (their relative error about ``1 /
sqrt(2 samples)``); the marginals of two regional averages, a disc in the bay
and a disc of open water between tracks, exactly; and the low-rank posterior
(``LowRankGaussianPosterior.from_linear_problem``): the spectrum of the
prior-preconditioned misfit Hessian, its randomized eigenvalues against the
exact ones read from the data-space matrix, and its sampled standard
deviation against the full posterior's. The space has no pointwise product,
so every pointwise quantity goes through point evaluation.

``python posterior.py`` for the full scale, ``--quick`` for the small one;
every field of the scale is an option.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from pygeoinf import CholeskySolver, LinearGaussianInversion
from pygeoinf.inference.gaussian import LowRankGaussianPosterior
from src import data as dt
from src.common import draw_land, frame_map, land_polygons, parse, part_rng, save, tidy
from src.experiment import experiment
from src.native import mfemfields as mf
from src.scale import FULL, QUICK, Scale
from src.space import PlotGrid


def _sampled_std(measure: Any, grid: PlotGrid, samples: int, rng: Any, /) -> np.ndarray:
    """A measure's pointwise standard deviation on the grid, from draws
    about its own mean."""
    expectation = grid(measure.expectation)
    total = np.zeros(grid.found.shape)
    for _ in range(samples):
        total += (grid(measure.sample(rng=rng)) - expectation) ** 2
    return np.sqrt(total / samples)


def _marginal(measure: Any, operator: Any, /) -> tuple[float, float]:
    """The mean and standard deviation of a measure pushed to the real line."""
    pushed = measure.push_forward(operator)
    variance = float(np.asarray(pushed.covariance(np.array([1.0])))[0])
    return float(np.asarray(pushed.expectation)[0]), math.sqrt(variance)


def run(scale: Scale, /, *, outdir: pathlib.Path) -> dict:
    """Run part D and return its numbers."""
    started = time.perf_counter()
    rng = part_rng(scale.seed, "d")
    results: dict[str, Any] = {}
    print(f"Part D, the posterior ({scale.name} scale)")
    ex = experiment(scale)
    space, prior, problem = ex.space, ex.prior, ex.observed.problem
    count = ex.observed.count
    # The low-rank posterior keeps at most as many directions as there are data.
    rank = min(scale.rank, count)
    print(
        f"  {count} data: {len(ex.gauges)} gauges ({scale.gauge_noise * 100:g} cm), "
        f"{len(ex.tracks)} tracks ({scale.track_noise * 100:g} cm) every "
        f"{scale.track_spacing:g} km, {count - len(ex.gauges)} samples; the truth a "
        f"draw of the coast-following Robin prior, l = {scale.length:g} km, nu = "
        f"{scale.smoothness:g}, sigma = {scale.std:g} m"
    )
    grid = PlotGrid(space, ex.main.lengths, spacing=scale.plot_spacing)
    sea = grid.found

    # The posterior.
    inversion = LinearGaussianInversion(problem, prior.measure, solver=CholeskySolver())
    mf.reset_solves()
    clock = time.perf_counter()
    posterior = inversion(ex.data)
    mean = posterior.expectation
    print(
        f"  the posterior mean in {time.perf_counter() - clock:.1f} s: {mf.solves()} "
        f"solves, the data-space matrix formed by {count} covariance applications of "
        f"{prior.covariance_terms} solves, then factorized"
    )
    truth_map, mean_map = grid(ex.truth), grid(mean)
    error = mean_map - truth_map
    rms = float(np.sqrt(np.nanmean(error[sea] ** 2)))
    size = float(np.sqrt(np.nanmean(truth_map[sea] ** 2)))
    print(
        f"  the posterior mean against the truth on the map: root-mean-square error "
        f"{rms * 100:.2f} cm, the truth's own {size * 100:.2f} cm"
    )
    results["mean_error"] = (rms, size)

    # Sampled pointwise standard deviations.
    clock = time.perf_counter()
    prior_std = _sampled_std(prior.measure, grid, scale.samples, rng)
    prior_time = time.perf_counter() - clock
    clock = time.perf_counter()
    posterior_std = _sampled_std(posterior, grid, scale.samples, rng)
    posterior_time = time.perf_counter() - clock
    sampling = 1.0 / math.sqrt(2 * scale.samples)
    inside = np.abs(error[sea]) <= 2.0 * posterior_std[sea]
    print(
        f"  {scale.samples} draws each (sampling error about {sampling:.0%}): the prior's "
        f"standard deviation from {np.nanmin(prior_std) * 100:.1f} to "
        f"{np.nanmax(prior_std) * 100:.1f} cm in {prior_time:.1f} s, the posterior's "
        f"from {np.nanmin(posterior_std) * 100:.1f} to "
        f"{np.nanmax(posterior_std) * 100:.1f} cm in {posterior_time:.1f} s"
    )
    print(
        f"  the truth within two posterior standard deviations of the mean at "
        f"{inside.mean():.0%} of the map's points: 95% expected, and for one truth a "
        "few per cent either way"
    )
    results["std"] = (prior_std, posterior_std)
    results["coverage"] = float(inside.mean())

    # The low-rank posterior, and the exact spectrum from the data-space matrix.
    mf.reset_solves()
    clock = time.perf_counter()
    low = LowRankGaussianPosterior.from_linear_problem(
        problem, prior.measure, ex.data, rank=rank, rng=rng
    )
    low_time = time.perf_counter() - clock
    low_solves = mf.solves()
    # The data-space matrix S = A Q A* + R from the factors the Cholesky solver
    # holds, and the noise covariance R from the problem: the nonzero
    # eigenvalues of L* A* R^-1 A L are those of R^-1/2 (S - R) R^-1/2.
    inverse = inversion.inverse_normal_operator.matrix(form="components")
    noise = problem.error_measure.covariance.matrix(form="components")
    stds = np.sqrt(np.diag(noise))
    whitened = (np.linalg.inv(inverse) - noise) / np.outer(stds, stds)
    # Wherever an ascending and a descending track sample the same point, A Q
    # A* is singular, and rounding takes each zero eigenvalue just below zero.
    exact = np.clip(
        np.sort(np.linalg.eigvalsh(0.5 * (whitened + whitened.T)))[::-1], 0.0, None
    )
    reduction = exact / (1.0 + exact)
    kept = float(reduction[:rank].sum() / reduction.sum())
    agreement = float(
        np.max(np.abs(low.eigenvalues - exact[: low.rank]) / exact[: low.rank])
    )
    print(
        f"  the prior-preconditioned misfit Hessian: {int((exact > 1.0).sum())} of its "
        f"{count} eigenvalues above one, the largest {exact[0]:.3g}, number {rank} "
        f"{exact[rank - 1]:.3g}, the smallest {exact[-1]:.2g}; "
        f"{int((exact < 1e-10 * exact[0]).sum())} zero, one for each point two tracks "
        "sample"
    )
    print(
        f"  the low-rank posterior at rank {low.rank} in {low_time:.1f} s ({low_solves} "
        f"solves): its eigenvalues within {agreement:.1e} of the exact ones, "
        f"relatively; it keeps "
        f"{kept:.0%} of the variance the data remove, summed over the directions"
    )
    clock = time.perf_counter()
    low_std = _sampled_std(low, grid, scale.samples, rng)
    ratio = low_std / posterior_std
    print(
        f"  its standard deviation over the full posterior's, {scale.samples} draws in "
        f"{time.perf_counter() - clock:.1f} s: median {np.nanmedian(ratio):.2f}, from "
        f"{np.nanpercentile(ratio, 5):.2f} to {np.nanpercentile(ratio, 95):.2f} (5 to 95 "
        f"per cent; the ratio's sampling error about {math.sqrt(2) * sampling:.0%})"
    )
    results["spectrum"] = exact
    results["low_rank"] = (low.eigenvalues, kept, float(np.nanmedian(ratio)))

    # The regional averages.
    marginals = {}
    print("  the regional averages, mean and standard deviation (cm):")
    print(
        "    region          truth     prior            posterior        "
        f"low rank ({low.rank})"
    )
    for region in dt.regions(ex.main, ex.tracks):
        average = dt.region_average(space, region)
        truth_value = float(np.asarray(average(ex.truth))[0])
        values = {
            "prior": _marginal(prior.measure, average),
            "posterior": _marginal(posterior, average),
            "low rank": _marginal(low, average),
        }
        marginals[region.name] = (region, truth_value, values)
        cells = "  ".join(
            f"{m * 100:6.2f} +- {s * 100:4.2f}" for m, s in values.values()
        )
        print(f"    {region.name:14s} {truth_value * 100:6.2f}   {cells}")
    results["regions"] = {
        name: (truth_value, values)
        for name, (_, truth_value, values) in marginals.items()
    }

    _figures(
        scale,
        outdir,
        ex,
        grid,
        truth_map,
        mean_map,
        prior_std,
        posterior_std,
        low_std,
        exact,
        low,
        marginals,
    )
    print(f"  part D: {time.perf_counter() - started:.1f} s")
    return results


def _figures(
    scale: Scale,
    outdir: pathlib.Path,
    ex: Any,
    grid: PlotGrid,
    truth_map: np.ndarray,
    mean_map: np.ndarray,
    prior_std: np.ndarray,
    posterior_std: np.ndarray,
    low_std: np.ndarray,
    exact: np.ndarray,
    low: Any,
    marginals: dict,
) -> None:
    from matplotlib.patches import Circle

    main = ex.main
    polygons = land_polygons(main.coarse)
    extent = (0.0, main.lengths[0], 0.0, main.lengths[1])
    data = ex.observed.problem.data_space.to_components(ex.data)
    top = float(np.nanmax(np.abs(truth_map)))

    def field(ax: Any, values: np.ndarray, title: str, **style: Any) -> Any:
        image = ax.imshow(
            values,
            origin="lower",
            extent=extent,
            interpolation="bilinear",
            **style,
        )
        draw_land(ax, polygons)
        frame_map(ax, main.lengths)
        ax.set_title(title, fontsize=11)
        return image

    def instruments(ax: Any, /, *, colored: bool) -> None:
        points = ex.observed.points
        gauges = len(ex.gauges)
        style = (
            dict(c=data, cmap="RdBu_r", vmin=-top, vmax=top)
            if colored
            else dict(c="black")
        )
        for chosen, marker, size in (
            (slice(0, gauges), "^", 70),
            (slice(gauges, None), "o", 22),
        ):
            colors = dict(style, c=style["c"][chosen]) if colored else style
            ax.scatter(
                points[chosen, 0],
                points[chosen, 1],
                marker=marker,
                s=size,
                edgecolors="black",
                linewidths=0.6,
                zorder=6,
                **colors,
            )

    # The data over the truth.
    fig, ax = plt.subplots(figsize=(11, 6.6))
    image = field(
        ax,
        truth_map,
        "the truth, and the data (gauges as triangles, track samples as dots)",
        cmap="RdBu_r",
        vmin=-top,
        vmax=top,
    )
    instruments(ax, colored=True)
    for region, _, _ in marginals.values():
        ax.add_patch(
            Circle(
                region.center, region.radius, fill=False, ec="#2a6a3a", lw=1.6, zorder=7
            )
        )
    fig.colorbar(image, ax=ax, shrink=0.7, label="sea-level anomaly (m)")
    save(
        fig,
        outdir / "posterior_data.png",
        title=f"random_fields, part D: the data over the truth ({scale.name})",
    )

    # The truth and the mean, and the standard deviations, prior against posterior.
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    image = field(
        axes[0, 0],
        truth_map,
        "the truth (the prior's mean is zero)",
        cmap="RdBu_r",
        vmin=-top,
        vmax=top,
    )
    field(
        axes[0, 1],
        mean_map,
        "the posterior mean",
        cmap="RdBu_r",
        vmin=-top,
        vmax=top,
    )
    fig.colorbar(image, ax=axes[0, :], shrink=0.8, label="m")
    std_top = float(np.nanmax(prior_std))
    image = field(
        axes[1, 0],
        prior_std,
        f"the prior's standard deviation, {scale.samples} draws",
        cmap="viridis",
        vmin=0.0,
        vmax=std_top,
    )
    field(
        axes[1, 1],
        posterior_std,
        f"the posterior's standard deviation, {scale.samples} draws",
        cmap="viridis",
        vmin=0.0,
        vmax=std_top,
    )
    instruments(axes[1, 1], colored=False)
    fig.colorbar(image, ax=axes[1, :], shrink=0.8, label="m")
    save(
        fig,
        outdir / "posterior_fields.png",
        title=f"random_fields, part D: prior and posterior ({scale.name})",
    )

    # The regional averages.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    styles = {
        "prior": dict(color="#7a7a7a", ls="-"),
        "posterior": dict(color="#1f5fa8", ls="-"),
        "low rank": dict(color="#d07a1e", ls="--"),
    }
    for ax, (name, (region, truth_value, values)) in zip(axes, marginals.items()):
        prior_mean, prior_sd = values["prior"]
        x = np.linspace(prior_mean - 3.5 * prior_sd, prior_mean + 3.5 * prior_sd, 400)
        for label, (m, s) in values.items():
            density = np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
            shown = label if label != "low rank" else f"low rank ({low.rank})"
            ax.plot(x * 100, density / 100, lw=2.0, label=shown, **styles[label])
        ax.axvline(truth_value * 100, color="black", lw=1.2, label="the truth")
        ax.set_xlabel("average sea-level anomaly over the disc (cm)")
        ax.set_ylabel("density (per cm)")
        ax.set_title(
            f"{name}: a disc of radius {region.radius:g} km at "
            f"({region.center[0]:.0f}, {region.center[1]:.0f}) km",
            fontsize=11,
        )
        tidy(ax)
        ax.legend(frameon=False, fontsize=9)
    save(
        fig,
        outdir / "posterior_regions.png",
        title=f"random_fields, part D: two regional averages ({scale.name})",
    )

    # The low-rank posterior.
    fig = plt.figure(figsize=(16, 11))
    spectrum = fig.add_subplot(2, 2, 1)
    index = np.arange(1, len(exact) + 1)
    spectrum.semilogy(index, exact, color="#1f5fa8", lw=2.0, label="exact")
    spectrum.semilogy(
        np.arange(1, low.rank + 1),
        low.eigenvalues,
        "o",
        color="#d07a1e",
        ms=4,
        label=f"randomized, rank {low.rank}",
    )
    spectrum.axhline(1.0, color="#7a7a7a", lw=1.0, ls=":")
    spectrum.set_xlabel("index")
    spectrum.set_ylabel("eigenvalue")
    spectrum.set_title(
        "the prior-preconditioned misfit Hessian's eigenvalues", fontsize=11
    )
    tidy(spectrum)
    spectrum.legend(frameon=False)
    ratio_ax = fig.add_subplot(2, 2, 2)
    image = field(
        ratio_ax,
        low_std / posterior_std,
        f"rank {low.rank} over the full posterior, standard deviation",
        cmap="RdBu_r",
        vmin=0.5,
        vmax=1.5,
    )
    instruments(ratio_ax, colored=False)
    fig.colorbar(image, ax=ratio_ax, shrink=0.8)
    std_top = float(np.nanmax(prior_std))
    for position, values, title in (
        (3, posterior_std, "the full posterior's standard deviation"),
        (4, low_std, f"the rank-{low.rank} posterior's standard deviation"),
    ):
        ax = fig.add_subplot(2, 2, position)
        image = field(
            ax,
            values,
            f"{title}, {scale.samples} draws",
            cmap="viridis",
            vmin=0.0,
            vmax=std_top,
        )
        fig.colorbar(image, ax=ax, shrink=0.8, label="m")
    save(
        fig,
        outdir / "posterior_low_rank.png",
        title=f"random_fields, part D: the low-rank posterior ({scale.name})",
    )


def main() -> None:
    """Run part D from the command line."""
    arguments = parse(__doc__, quick=QUICK, full=FULL)
    run(arguments.scale, outdir=arguments.outdir)


if __name__ == "__main__":
    main()
