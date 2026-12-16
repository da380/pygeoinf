"""
Variational inference on function spaces, by transport of a Gaussian
reference.

The posterior is approximated by ``q == T # nu``, a Gaussian reference
``nu`` equivalent to the prior, sent through a map ``T``. The map is chosen
from a family to minimize the free energy
``F == E_q[Phi_ref] + KL(q || nu) == KL(q || mu) - log Z``. Every member of
a family moves the model only within the reference's Cameron-Martin space,
by stages ``u -> u + K J* f(u)`` that contract by construction. So ``q`` is
equivalent to the reference at any resolution, its density has a limit under
refinement, and each stage is invertible. As with the samplers, nothing here
is a finite-dimensional method applied to a discretization.

The package is an engine, as :mod:`pygeoinf.sampling` is. It fits a family
to a :class:`~pygeoinf.sampling.target.Target`, the residual potential
against a reference, and knows nothing of forward problems.
:class:`~pygeoinf.inference.variational.VariationalApproximation` builds the
target for a problem's data and fits a family to it::

    family = MeasureFamily(LikelihoodInformed(), contrast=3.0)
    laplace = LaplaceApproximation.from_problem(problem, prior, rank=20)
    estimator = VariationalApproximation(
        problem, prior, family=family, reference=laplace
    )
    posterior = estimator(data)
    print(posterior.measure_family.describe())

A family is a set of measures equivalent to the prior, and a
:class:`MeasureFamily` (:mod:`.families`) describes it by what it contains:
its support, the directions it may change; how far it may narrow the
reference; its contrast, how deep a dip between two modes it may make, in
nats; its resolution, the narrowest feature it may make; and whether the
support's coordinates interact. It builds the transport map that realizes
it. The transport maps are the flexible layer beneath, as splitting schemes
are for the samplers: any family can be built, or changed, by hand::

    transport = TransportMap(stages=4, contraction=0.5)
    fit = SampleAverage(draws=64, rng=rng, n_jobs=4)
    posterior = VariationalApproximation(problem, prior, transport=transport, fit=fit)(data)

An approximation is built from four parts:

1. a **transport family** (:mod:`.transport`): stages, each a coupling
   (:mod:`.couplings`), a bounded linear operator from a family indexed by
   parameters, and a pointwise response (:mod:`.responses`), with exact
   derivatives in the model and the parameters. A coupling of finite rank,
   such as one that reads the field through the data's functionals, makes
   a stage that acts only along its range, with an exact determinant of
   the rank's size;
2. the **determinants** (:mod:`.determinants`): each stage's Fredholm
   determinant, by Sylvester's identity on a factor of the covariance,
   all of it or its leading directions, or by its power series with
   Hutchinson probes, with its gradient;
3. a **fit** (:mod:`.fitting`): the free energy over a fixed sample of
   draws, minimized by an optimizer of :mod:`pygeoinf.numerics`;
4. the **result** (:mod:`.results`): a :class:`VariationalPosterior`, which
   draws exactly from ``q``, carries the exact posterior's density against
   the prior, and reports the free energy.

The free energy's gradient is assembled from the derivatives of the pieces,
each a linear operator with its adjoint. The coupling's derivative in its
parameters, the response's slope as a multiplication operator, the
inclusion into the pairing space and the reference's covariance are
composed by the operator algebra, and the reverse pass applies their
adjoints. Nothing is differentiated numerically.

A reference fitted to the posterior lets the map correct only what is not
Gaussian. It is given to the estimator as a measure, or as an estimator
fitted to the data at each call::

    laplace = LaplaceApproximation.from_problem(problem, prior, rank=50)
    VariationalApproximation(problem, prior, transport=transport, reference=laplace)

The same fit by hand, on a target built for the data::

    target = Target(problem.potential(data), prior)
    posterior = SampleAverage(draws=64, rng=rng)(target, TransportMap(stages=4))
"""

from .couplings import (
    Coupling,
    CouplingAt,
    DenseCoupling,
    SandwichCoupling,
    SpectralCoupling,
    SubspaceCoupling,
)
from .determinants import (
    ExactDeterminant,
    LogDeterminant,
    ProjectedDeterminant,
    SeriesDeterminant,
)
from .families import (
    Band,
    FiniteSupport,
    Functionals,
    LikelihoodInformed,
    MeasureFamily,
    ResolvedFamily,
    Support,
    WholeSpace,
)
from .fitting import Fit, FreeEnergy, SampleAverage
from .responses import LinearResponse, Response, TanhResponse
from .results import SupportError, VariationalPosterior
from .transport import Displacement, DrawTerms, TransportFamily, TransportMap

__all__ = [
    "Band",
    "Coupling",
    "CouplingAt",
    "DenseCoupling",
    "Displacement",
    "DrawTerms",
    "ExactDeterminant",
    "FiniteSupport",
    "Fit",
    "FreeEnergy",
    "Functionals",
    "LikelihoodInformed",
    "LinearResponse",
    "LogDeterminant",
    "MeasureFamily",
    "ProjectedDeterminant",
    "ResolvedFamily",
    "Response",
    "SandwichCoupling",
    "SampleAverage",
    "SeriesDeterminant",
    "SpectralCoupling",
    "SubspaceCoupling",
    "Support",
    "SupportError",
    "TanhResponse",
    "TransportFamily",
    "TransportMap",
    "VariationalPosterior",
    "WholeSpace",
]
