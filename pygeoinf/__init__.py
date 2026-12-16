"""
pygeoinf 2.2.3: inference on Hilbert spaces.

Vectors are whatever objects a backend provides, and every algorithm works
through the space's inner product, so the same estimator runs on a Euclidean
space, a spherical-harmonic field or a finite element space. The subpackages:

* ``algebra`` -- Hilbert spaces, direct sums and tensor products, linear and
  nonlinear operators;
* ``numerics`` -- linear solvers, preconditioners, randomized methods, the
  operator calculus, optimization and convex solvers;
* ``geometry`` -- convex sets, subsets and subspaces;
* ``probability`` -- measures, Gaussian and otherwise, and the references a
  sampler is built on;
* ``sampling`` -- function-space Markov chain Monte Carlo: moves, and the
  chains and tempered populations that run them;
* ``variational`` -- variational inference by transport of a Gaussian
  reference: transport families, and the fits that choose a member;
* ``inference`` -- forward problems and the estimators built on them;
* ``symmetric_space``, ``interval``, ``ball``, ``disk``, ``slab`` and ``strip``
  -- concrete function spaces, all but the first on the ``spectral_element``
  core;
* ``plotting`` -- figures for fields, measures and sets.

The names a typical workflow needs are also exported here, flat, except
the spaces, which are reached by geometry: ``symmetric_space.sphere.Sobolev``,
``symmetric_space.line.Lebesgue``, ``interval.Sobolev``, and so on, every
geometry naming its own ``Lebesgue`` and ``Sobolev``.
``datasets`` and ``testing`` are imported separately.
"""

# The subpackages, so that ``gi.inference.X`` works without a separate import.
# datasets and testing are deliberately not pulled in.
from . import (
    algebra,
    ball,
    disk,
    geometry,
    inference,
    interval,
    numerics,
    plotting,
    probability,
    sampling,
    slab,
    spectral_element,
    strip,
    symmetric_space,
    variational,
)
from .algebra.diagonal import DiagonalLinearOperator
from .algebra.direct_sum import (
    BlockDiagonalLinearOperator,
    BlockDiagonalOperator,
    BlockLinearOperator,
    BlockOperator,
    ColumnLinearOperator,
    ColumnOperator,
    DirectSum,
    RowLinearOperator,
    RowOperator,
)
from .algebra.linearization import Linearization, QuadraticModel
from .algebra.tensor_product import TensorProduct, TensorProductLinearOperator
from .algebra.operators import (
    AffineOperator,
    EvaluationError,
    Functional,
    LinearFunctional,
    LinearOperator,
    MatrixLinearOperator,
    Operator,
    require_coordinates,
)
from .algebra.spaces import (
    ArrayVectorMixin,
    CoordinateSpace,
    DiagonalMetricSpace,
    EuclideanSpace,
    HilbertModule,
    HilbertSpace,
    MassWeightedSpace,
    OrthonormalSpace,
    Reals,
    require_module,
)
from .geometry import (
    AffineSubspace,
    Ball,
    BallSurface,
    ConvexSet,
    Ellipsoid,
    EllipsoidSurface,
    EmptySet,
    HalfSpace,
    Hyperplane,
    LevelSet,
    LinearCertificate,
    LinearSubspace,
    OrthogonalProjector,
    Polytope,
    SublevelSet,
    Subset,
    UniversalSet,
    enclosing_ellipsoid,
    sum_of_ellipsoids,
)
from .inference import (
    BackusGilbert,
    BackusGilbertParker,
    ConstrainedLeastSquares,
    ConstrainedMinimumNorm,
    ComposedPointEstimator,
    ConstrainedMinimization,
    FeasiblePropertySet,
    ForwardProblem,
    GaussianPosterior,
    LaplaceApproximation,
    LowRankGaussianPosterior,
    LaplaceResult,
    LinearizedFeasiblePropertySet,
    LeastSquares,
    LinearForwardProblem,
    LinearGaussianInversion,
    LinearGaussianMixtureInversion,
    MaximumAPosteriori,
    Minimization,
    MonteCarloEstimator,
    NonlinearLeastSquares,
    Occam,
    MinimumNorm,
    NormalDiagonalPreconditioner,
    NormalOperator,
    TikhonovFamily,
    TikhonovNormalOperator,
    VariationalApproximation,
)
from .sampling import (
    HMC,
    MALA,
    PCN,
    SMC,
    Chains,
    GeneralizedHMC,
    Gibbs,
    SampledPosterior,
    WeightedEnsemble,
)
from .variational import (
    MeasureFamily,
    SampleAverage,
    TransportMap,
    VariationalPosterior,
)
from .numerics.preconditioners import (
    BandedPreconditioner,
    IdentityPreconditioner,
    JacobiPreconditioner,
    LocalizedPreconditioner,
    SpectralPreconditioner,
    WoodburyPreconditioner,
)
from .numerics.solvers import (
    BiCGStabSolver,
    CGSolver,
    CholeskySolver,
    EigenSolver,
    FlexibleCGSolver,
    GMRESSolver,
    LSQRSolver,
    LUSolver,
    MinResSolver,
    ModelSpace,
    ProgressCallback,
    SolutionTrackingCallback,
    SolveResult,
    SolveStep,
)
from .plotting import plot, plot_corner, plot_densities, plot_points, subplots
from .probability.absolutely_continuous import AbsolutelyContinuousMeasure
from .probability.base import (
    ProbabilityMeasure,
    ProductMeasure,
    PushForwardMeasure,
    product,
)
from .probability.gaussian import GaussianMeasure
from .probability.mixture import GaussianMixture
from .traits import Traits

__all__ = [
    # subpackages
    "algebra",
    "geometry",
    "inference",
    "numerics",
    "plotting",
    "probability",
    "sampling",
    "variational",
    "symmetric_space",
    "spectral_element",
    "interval",
    "ball",
    "disk",
    "strip",
    "slab",
    # inference: the workflow, flat
    "BackusGilbert",
    "BackusGilbertParker",
    "FeasiblePropertySet",
    "ConstrainedLeastSquares",
    "ConstrainedMinimumNorm",
    "ComposedPointEstimator",
    "ConstrainedMinimization",
    "ForwardProblem",
    "LeastSquares",
    "LinearForwardProblem",
    "LaplaceApproximation",
    "LaplaceResult",
    "LinearizedFeasiblePropertySet",
    "GaussianPosterior",
    "LowRankGaussianPosterior",
    "LinearGaussianInversion",
    "MaximumAPosteriori",
    "Minimization",
    "MonteCarloEstimator",
    "NonlinearLeastSquares",
    "Occam",
    "LinearGaussianMixtureInversion",
    "MinimumNorm",
    "NormalOperator",
    "TikhonovFamily",
    "TikhonovNormalOperator",
    "VariationalApproximation",
    # sampling: the moves, the runs and what they return
    "Chains",
    "GeneralizedHMC",
    "Gibbs",
    "HMC",
    "MALA",
    "PCN",
    "SMC",
    "SampledPosterior",
    "WeightedEnsemble",
    # variational: the family, the fit and what it returns
    "MeasureFamily",
    "SampleAverage",
    "TransportMap",
    "VariationalPosterior",
    # solvers and preconditioners
    "BandedPreconditioner",
    "BiCGStabSolver",
    "CGSolver",
    "CholeskySolver",
    "EigenSolver",
    "FlexibleCGSolver",
    "GMRESSolver",
    "IdentityPreconditioner",
    "JacobiPreconditioner",
    "LocalizedPreconditioner",
    "LSQRSolver",
    "LUSolver",
    "MinResSolver",
    "ModelSpace",
    "NormalDiagonalPreconditioner",
    "ProgressCallback",
    "SolutionTrackingCallback",
    "SolveResult",
    "SolveStep",
    "SpectralPreconditioner",
    "WoodburyPreconditioner",
    # plotting
    "plot",
    "plot_corner",
    "plot_densities",
    "plot_points",
    "subplots",
    # algebra.spaces
    "ArrayVectorMixin",
    "CoordinateSpace",
    "DiagonalMetricSpace",
    "EuclideanSpace",
    "HilbertModule",
    "HilbertSpace",
    "MassWeightedSpace",
    "OrthonormalSpace",
    "Reals",
    "require_module",
    # algebra.operators
    "AffineOperator",
    "EvaluationError",
    "Functional",
    "LinearFunctional",
    "LinearOperator",
    "MatrixLinearOperator",
    "Operator",
    "require_coordinates",
    # algebra.diagonal
    "DiagonalLinearOperator",
    # algebra.direct_sum
    "BlockDiagonalLinearOperator",
    "BlockDiagonalOperator",
    "BlockLinearOperator",
    "BlockOperator",
    "ColumnLinearOperator",
    "ColumnOperator",
    "DirectSum",
    "RowLinearOperator",
    "RowOperator",
    # algebra.linearization
    "Linearization",
    "QuadraticModel",
    # algebra.tensor_product
    "TensorProduct",
    "TensorProductLinearOperator",
    # geometry
    "AffineSubspace",
    "Ball",
    "BallSurface",
    "ConvexSet",
    "Ellipsoid",
    "EllipsoidSurface",
    "EmptySet",
    "HalfSpace",
    "Hyperplane",
    "LinearCertificate",
    "LinearSubspace",
    "OrthogonalProjector",
    "Polytope",
    "enclosing_ellipsoid",
    "sum_of_ellipsoids",
    "Subset",
    "SublevelSet",
    "LevelSet",
    "UniversalSet",
    # probability
    "AbsolutelyContinuousMeasure",
    "GaussianMeasure",
    "GaussianMixture",
    "ProbabilityMeasure",
    "ProductMeasure",
    "PushForwardMeasure",
    "product",
    # traits
    "Traits",
]
