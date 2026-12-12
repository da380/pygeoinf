"""
43. Travel times through the exponential of a field: a certified set on a function space.

Example 42 bracketed a nonlinear feasible set by cutting the prior into
cells. There the forward map curved along a handful of directions, and the
cells could be thin in all of them. Here the unknown is a field on a
square, ``m = log(slowness)``, and a datum is a travel time along a straight
ray,

    d_i = integral over ray i of exp(m) ds,

so the map curves along every variation of the field on a ray: no finite
set of directions holds its curvature. Two things make a certified bound
possible all the same.

The first is where the remainder is bounded from. The model space is a
Sobolev space on which a point value is a bounded functional, so a model of
a given norm cannot be large anywhere, and the remainder of the exponential
along a ray is bounded by the cell's reach at each node of the quadrature:
through the cell's slabs along the directions they are cut in, and through
its radius across them.

The second is that the data, not halving, narrow the slabs. Along a
direction the rays sample well, the feasible models of a cell lie within a
range far smaller than the prior allows; cutting the slab back to that
range shrinks the remainder, which shrinks the range again. One cell,
tightened so, is the whole of that computation here.

Beside the cell stand two bounds that cut nothing, each over the whole
prior ball and each taking from the same claim a bound on the map's
curvature there. The first is a certificate of global optimality: at a
local search's answer, one more evaluation of the map and its derivative
gives an outer value, which meets the attained one where the prior's
multiplier at that answer is at least the curvature bound at the search's
data multiplier. Where it is not, the outer value still bounds, and is
looser. The second goes on from there: the same bound minimized over the
data multiplier, each multiplier a concave maximization over the ball
that applies the map's second derivative, which the map is therefore
given. Every multiplier met gives an outer value, and the least is
reported. What it cannot close is the gap of the convexification itself,
which only cutting the prior closes.

Both count an end closed when its outer and attained values differ by no
more than ``rtol`` times the prior's width along the property, 0.001
unless given. That default is a fraction of the prior's width, and is not
a sensible value where the answer is a small fraction of that width, as
here, where it is about a tenth: a real application sets the tolerance
for its problem, as is done below.

The space's order and length scale, the number of slabs and that
tolerance are set at the top of the script, with what to expect of a
rougher space.

Needs matplotlib.
"""

import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from pygeoinf import (
    BackusGilbertParker,
    EuclideanSpace,
    EvaluationError,
    ForwardProblem,
    GaussianMeasure,
    LinearOperator,
    Operator,
    plotting,
)
from pygeoinf.geometry import (
    BranchAndPrune,
    ComponentwiseRemainder,
    ConvexifiedDual,
    OptimalityCertificate,
)
from pygeoinf.inference import NonlinearBackusGilbertParker
from pygeoinf.symmetric_space import plane

rng = np.random.default_rng(1)

# ---------------------------------------------------------------------------
# What to change: the space, how many slabs the cell is cut along, and the
# gap at which a bound over the whole prior counts as meeting what is attained.
# ---------------------------------------------------------------------------

# The order and the scale decide how hard a certified bound is. A rougher
# space, or a shorter scale, lets a model of a given norm be larger at a
# point, and the remainder over a cell grows with it. With the values below
# the tightened cell's remainder set is about four fifths of the noise
# ball, and the certified interval is 1.2 times as wide as the attained one.
# With ORDER = 2.0 and SCALE = 0.2 the remainder set stays near seven times
# the noise ball whether 4, 16 or 48 slabs are taken, and the certified
# interval is 1.45 to 1.6 times as wide as the attained one. A slab costs
# two support solves in each sweep of the tightening, so more of them also
# take longer.
ORDER = 3.0  # the Sobolev order of the model space, above one for point values
SCALE = 0.25  # its length scale, in units of the square's side
SLABS = 4  # the directions the cell is cut along

# The certificate and the convexified dual call an end closed when its outer
# and attained values differ by no more than RTOL times the prior's width
# along the property. Their default, 0.001, is a fraction of that width and
# is not a sensible value where the answer is a small fraction of it, as
# here: the feasible values span about a tenth of the prior's width, so the
# default would pass a gap of a hundredth of the answer's own. A real
# application sets the tolerance for its problem; this one asks for a
# hundredth of the default.
RTOL = 1e-5

# ---------------------------------------------------------------------------
# The problem: a field on a square, rays across it, travel times.
# ---------------------------------------------------------------------------

X = plane.Sobolev((16, 16), ORDER, SCALE, bounds=((0.0, 1.0), (0.0, 1.0)))
belief = X.sobolev_measure(ORDER, SCALE, pointwise_std=0.05)
truth = belief.sample(rng=rng)


def on_the_edge() -> np.ndarray:
    """A point just inside one of the square's four sides."""
    along = rng.uniform(0.05, 0.95)
    return np.array(
        [(along, 0.02), (along, 0.98), (0.02, along), (0.98, along)][rng.integers(4)]
    )


paths = []
while len(paths) < 30:
    start, end = on_the_edge(), on_the_edge()
    if np.linalg.norm(start - end) > 0.5:
        paths.append((start, end))

# The quadrature written out: the field at the nodes of every ray, the
# exponential of each value, and the weights that sum a ray's nodes.
nodes, lengths, owner = [], [], []
for ray, (start, end) in enumerate(paths):
    points, weights = X.geodesic_quadrature(start, end, count=12)
    nodes += list(points)
    lengths += list(weights)
    owner += [ray] * len(points)
evaluation = X.point_evaluation_operator(nodes, route="dense")
N, D = evaluation.codomain, EuclideanSpace(len(paths))
weight_matrix = np.zeros((D.dim, N.dim))
weight_matrix[owner, np.arange(N.dim)] = lengths
integrate = LinearOperator.from_matrix(N, D, weight_matrix, form="components")


def exponential(values: np.ndarray) -> np.ndarray:
    """The slowness at the nodes; a search far from the prior is told so."""
    values = np.asarray(values)
    if np.any(values > 50.0):
        raise EvaluationError("The exponential overflows at this model.")
    return np.exp(values)


def at_the_nodes(entries: np.ndarray) -> LinearOperator:
    """Multiplication of the nodes' values by one number each."""
    return LinearOperator.from_matrix(N, N, np.diag(entries), form="components")


# The exponential acts node by node, so its derivative multiplies a step by
# exp(m) at each node and its second derivative, at a step u, multiplies a
# further step by exp(m) u. Composed with the evaluation and the weights
# these are the ray's quadrature of exp(m) v and of exp(m) u v: the
# composition carries both, the other two factors being linear.
pointwise = Operator.from_callables(
    N,
    N,
    exponential,
    derivative=lambda values: at_the_nodes(np.exp(np.asarray(values))),
    second_derivative=lambda values, step: at_the_nodes(
        np.exp(np.asarray(values)) * np.asarray(step)
    ),
)
forward = integrate @ pointwise @ evaluation

clean = forward(truth)
signal = clean - weight_matrix.sum(axis=1)
noise = GaussianMeasure.from_standard_deviation(D, 0.1 * float(np.std(signal)))
data = clean + noise.sample(rng=rng)

# The property: the field at the middle of the square.
where = np.array([0.5, 0.5])
T = X.point_evaluation_operator([where])
up = np.array([1.0])

prior = belief.ambient_ball(level=0.95)
problem = ForwardProblem(forward, error=noise)
feasible = NonlinearBackusGilbertParker(problem, T, prior)(data)
print(f"a field of dimension {X.dim} seen along {len(paths)} rays;")
print(f"  prior ball of radius {prior.radius:.4f}, noise ball of radius")
print(f"  {feasible.noise.radius:.4f}; the travel times depart from the rays'")
print(f"  lengths by {np.std(signal):.4f} (root mean square)")
print()

# ---------------------------------------------------------------------------
# Three uncertified answers, then the certified ones: by cells, and over the
# whole prior.
# ---------------------------------------------------------------------------


def both_ends(support) -> tuple[dict, float]:
    """A support result each way along the property, and the seconds the two took."""
    started = time.perf_counter()
    results = {sign: support(sign * up) for sign in (1.0, -1.0)}
    return results, time.perf_counter() - started


alone = prior.support_function()(T.adjoint(up))
anchor = feasible.fitting_model()
flat = BackusGilbertParker(problem, T, prior, model=anchor)(data)
searched, search_time = both_ends(feasible.support_result)

# The claim. A node's value enters through the exponential, whose second
# derivative over an interval lies between its values at the ends; the
# weights carry the nodes' remainders to the rays. It is a theorem about
# this map, the quadrature being part of the map's definition.
claim = ComponentwiseRemainder(
    D, evaluation, lambda low, high: (np.exp(low), np.exp(high)), then=integrate
)

# The slab directions: the models the rays sample most, the leading
# eigenvectors of B* W B, with B the evaluation and W the weights.
sampled = evaluation.matrix(form="components")
coverage = sampled.T @ (np.array(lengths)[:, None] * sampled)
metric = LinearOperator.identity(X).matrix(form="galerkin")
values, vectors = eigh(coverage, metric)
leading = np.argsort(-values)[:SLABS]
directions = [X.from_components(vectors[:, index]) for index in leading]

root = BranchAndPrune(claim, directions=directions).root(feasible)
started = time.perf_counter()
tight = feasible.tightened_cell(root, claim, sweeps=2)
tightening_time = time.perf_counter() - started
whole, whole_time = both_ends(lambda q: feasible.cell_support_result(q, root, claim))
bound, bound_time = both_ends(lambda q: feasible.cell_support_result(q, tight, claim))

# The two bounds over the whole prior. Each begins with a local search of
# its own from the fitting model and bounds the whole feasible set from
# where that ends; the curvature bound is the claim's, over the prior ball.
# The certificate needs the map's derivative alone; the dual applies its
# second derivative.
by_certificate = OptimalityCertificate(claim, rtol=RTOL)
by_dual = ConvexifiedDual(claim, rtol=RTOL)
certificate, certificate_time = both_ends(
    lambda q: feasible.support_result(q, via=by_certificate)
)
convexified, dual_time = both_ends(lambda q: feasible.support_result(q, via=by_dual))


def standing(results: dict) -> str:
    """What the two results of a row say of their outer values."""
    proved = all(result.certified for result in results.values())
    refuted = any(result.refuted for result in results.values())
    return (
        f"{'certified' if proved else 'estimated'}, "
        f"{'refuted' if refuted else 'not refuted'}"
    )


def evaluations(results: dict) -> int:
    """The evaluations the two results of a row count between them."""
    return sum(result.evaluations for result in results.values())


def say(words: str, first: int = 2, rest: int = 2) -> None:
    """Print a paragraph wrapped, its first line and the rest indented by so much."""
    print(
        textwrap.fill(
            words, 74, initial_indent=first * " ", subsequent_indent=rest * " "
        )
    )


print(f"the field at the middle of the square, {T(truth)[0]:+.4f} in truth:")
rows = [
    ("the prior alone", -alone, alone),
    ("linearized about a fitting model", -flat.support(-up), flat.support(up)),
    ("attained by local searches", -searched[-1.0].inner, searched[1.0].inner),
    ("certified, the prior as one cell", -whole[-1.0].value, whole[1.0].value),
    ("certified, the cell tightened", -bound[-1.0].value, bound[1.0].value),
    (
        "certified, optimality certificate",
        -certificate[-1.0].value,
        certificate[1.0].value,
    ),
    (
        "certified, the convexified dual",
        -convexified[-1.0].value,
        convexified[1.0].value,
    ),
]
told = [
    "",
    "",
    f"{search_time:5.1f} s",
    f"{whole_time:5.1f} s  {standing(whole)}",
    f"{tightening_time + bound_time:5.1f} s  {standing(bound)}",
    f"{certificate_time:5.1f} s  {standing(certificate)}",
    f"{dual_time:5.1f} s  {standing(convexified)}",
]
for (label, low, high), said in zip(rows, told):
    print(f"  {label:34s} [{low:+.4f}, {high:+.4f}] {said}".rstrip())
say(
    "a row's time is for its two ends, the tightened cell's with the "
    f"{tightening_time:.1f} s of its tightening; the last column is what the "
    "row's two results say of their outer values",
    first=4,
    rest=4,
)
print()
before, after = claim.remainder_set(root).radius, claim.remainder_set(tight).radius
size = feasible.noise.radius
print(
    f"the remainder set's radius is {before / size:.1f} times the noise ball's over the"
)
print(f"  whole prior, and {after / size:.2f} times over the tightened cell: the")
print("  linearized problem's noise is grown by that much to hold every feasible")
print("  model. The linearized interval sits inside the certified one: here the")
print("  map is mild enough for linearization to be nearly right, and the")
print("  certified bound is what says how nearly.")
print()


def end(result) -> str:
    """Whether an end's bracket closed, as its result says, and the gap where not."""
    return "closed" if result.converged else f"open by {result.gap:.4f}"


say(
    "the last two rows cut nothing: each is a bound over the whole prior "
    "ball, worked out from a local search's answer. The certificate closes "
    "an end where the prior's multiplier at that answer is at least the "
    "curvature bound at the search's data multiplier, and the dual goes on "
    "from an end left open:",
    first=0,
)
print("           multiplier  curvature  certificate     convexified dual")
for sign, name in ((1.0, "above"), (-1.0, "below")):
    result = certificate[sign]
    print(
        f"    {name}  {result.prior_multiplier:9.3f}  {result.curvature:9.3f}"
        f"   {end(result):14s}  {end(convexified[sign])}"
    )
spent = {
    name: sum(getattr(result, name) for result in convexified.values())
    for name in ("iterations", "inner_iterations", "hessian_applications")
}
say(
    f"The dual was bounded at {spent['iterations']} multipliers in all, by "
    f"{spent['inner_iterations']} steps of concave maximization and "
    f"{spent['hessian_applications']} applications of the second derivative; "
    "an end the certificate closes costs it none."
)
for sign, name in ((1.0, "above"), (-1.0, "below")):
    result = convexified[sign]
    if not result.converged:
        say(
            f"The end {name} stays open, its outer value "
            f"{sign * result.value:+.4f} against {sign * result.inner:+.4f} "
            "attained, and its result says why:"
        )
        say(result.message, first=6, rest=6)
        say(
            "It is printed as it stands: no search over cells is run to "
            "close it, and nothing is tuned."
        )
print()
say(
    f"with their searches the certificate took {certificate_time:.1f} s and "
    f"{evaluations(certificate)} evaluations, and the dual {dual_time:.1f} s "
    f"and {evaluations(convexified)}; the one cell took {whole_time:.1f} s "
    f"and {evaluations(whole)}, and the tightened cell "
    f"{tightening_time + bound_time:.1f} s, with {evaluations(bound)} "
    "evaluations after its tightening. A count is each result's own: of the "
    "forward operator by a search and by the dual, and for a cell those of "
    "its linearized dual as well. The dual's interval lies inside the "
    "tightened cell's.",
    first=0,
)
print()

# ---------------------------------------------------------------------------
# Three figures: the problem, the slabs, the intervals.
# ---------------------------------------------------------------------------

figure, ax = plotting.subplots(X, figsize=(5.5, 5.0), layout="constrained")
plotting.plot(X, truth, ax=ax, cmap="RdBu_r", symmetric=True, colorbar_label="m")
for start, end in paths:
    ax.plot([start[0], end[0]], [start[1], end[1]], color="black", lw=0.5, alpha=0.5)
ax.plot(*where, "*", color="black", ms=14)
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_title("The field, the rays, and the point asked about")

figure, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
index = np.arange(len(directions))
ax.bar(index - 0.2, root.half_widths, width=0.4, color="0.7", label="the prior's reach")
ax.bar(index + 0.2, tight.half_widths, width=0.4, color="C0", label="after tightening")
ax.set_yscale("log")
ax.set_xticks(index, [f"{i + 1}" for i in index])
ax.set_xlabel("slab direction, by how well the rays sample it")
ax.set_ylabel("half-width of the slab")
ax.set_title("The data narrow the slabs; no cell is split")
ax.legend()

figure, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
colors = ["0.7", "C3", "C0", "0.3", "black", "C1", "C2"]
for height, ((label, low, high), color) in enumerate(
    zip(reversed(rows), reversed(colors))
):
    ax.plot([low, high], [height, height], color=color, lw=6, solid_capstyle="butt")
ax.set_yticks(range(len(rows)), [row[0] for row in reversed(rows)])
ax.axvline(T(truth)[0], color="black", lw=0.8, ls=":")
ax.set_xlabel("the field at the middle of the square")
ax.set_title("What each answer says the value can be")

print("three figures drawn")

plotting.show()
