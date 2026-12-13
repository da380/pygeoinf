# Mini-apps

Mini-apps are small, complete applications of `pygeoinf`: each is a self-contained directory with a README stating the problem,
real or realistic data, several features of the library composed into one
inverse problem, and a run of at most a few minutes that prints its numbers
and saves its figure. They live beside the package, not in it, and are not
imported by it; they are read, built where they need building, and run as scripts,
from their own directory or by path from any other. The test suite runs each
one that can be run on the machine at hand and skips the rest with a reason.

Every app is laid out the same way: its modules in a package `src/`, its
part scripts, `run_all.py`, `README.md` and `IMPLEMENTATION.md` at the top,
the sources and build of a C++ extension in `cpp/` (for the apps on the
coastal sea, in the shared `sea/`, below), and whatever a run
writes in `results/` (`results/quick/` at the quick scale), which git
ignores. Every script takes `--quick` or `--full` (the default) to pick a
preset scale, then every field of the app's scale as an option of its own
name (`--noise-std`, `--length-scale`, ...), so that the resolution, the
counts, the noise and the prior can be changed from the command line;
`--help` lists them with the preset's values.

Forward code that more than one app runs lives beside them, outside every app
and outside the library. `raytracer/` is the ray tracer of the tomography and
banana-doughnut apps and of any app to come that traces rays, written without
the library: rays in a planet whose velocity depends on radius alone,
integrated piece by piece between its discontinuities, between a source and a
receiver at any radius, with a node wherever a ray crosses a discontinuity, so
that its path integrals stay second order across them, with the closed form of
a medium whose rays are circles to check it against; dynamic ray tracing along
a ray, the Hessians of the travel time across it from its two ends and the
ray-centered frame in which they are diagonal, which a finite-frequency kernel
needs; and a shooting tracer for a medium that is not radial. An app loads it as it would load an external code: its `src/rays.py`
puts the directory on the path for the import, takes it off again and
re-exports the tracer, so the app's scripts and tests import `src.rays` and
nothing else. The tracer's own tests need only NumPy and SciPy and run with
the fast suite, in `tests/test_miniapp_raytracer.py`.

The apps on the coastal sea, `random_fields/` and `shallow_water/`, share
their code in `sea/`, beside them: the map and its mesh, the Sobolev space
of the sea, the rational functions, the Matérn priors, the coast potential,
the gauge and track places, the shallow-water model as library objects,
the command line and figure helpers, and the C++ extension under them all,
with one CMake file and one `build.py`. It is not a package of its own.
An app's package `src` adds `sea/` to its own path in its `__init__.py`,
so the shared modules are the package's too (`src.space`, `src.priors`)
and the app's scripts import them as their own. The extension is imported
once, as the top-level module `mfemfields`, whichever app asks first. Its
tests are in `tests/test_miniapp_sea.py`.

MFEM, which the shared extension compiles against, is installed by a
script beside the apps rather than assumed of the machine. `install_mfem.py`
downloads a pinned MFEM release, checks it against a pinned checksum and
builds it into `external/`, which git ignores: exceptions always on, so that
an MFEM error reaches Python as a `RuntimeError`; OpenMP, with MFEM built
thread safe, on unless `--no-openmp` (for a compiler without it); and the
rest off unless asked for (`--lapack`, `--suitesparse`, `--eigen`, `--mpi`,
the last building hypre and METIS with the machine's MPI compilers). It
needs CMake and a C++17 compiler. A second run with the same options does
nothing, and `--check` reports what is installed. `--prefix` or
`PYGEOINF_MFEM_DIR` says where to install, or names an existing MFEM, which
it checks and never builds over. `sea/build.py` then compiles the shared
extension against that MFEM.

| directory | problem |
|---|---|
| `banana_doughnut/` | a traveltime as two linear functionals on one model space, the mantle in `H^2`: ray theory's along the ray, and finite-frequency theory's from the paraxial banana-doughnut kernel, a quadrature of our own in ray-centered coordinates composed with point evaluation as the ray's is; the two `L2` kernels, nothing alike, beside their Sobolev gradients and their representers under Sobolev priors with measured correlation distances; and the priors pushed forward to the two delays, which agree to a per cent where the prior's correlation distance is a few wavelengths and part ways below one, ray theory's breakdown, with the two theories' laws over a fan of distances compared by their divergence; no inversion |
| `cpp_backend/` | a C++ vector type, bound with nanobind and exposed as `H^1` on an interval, a `HilbertSpace` with no array underneath whose inner product and Riesz map are computed in C++: the check ladder on the space, its operators and a Matérn-type prior on it, then the point, measure and set answers on two local averages from a dozen point values, with a tally of every call the library made of the backend |
| `dynamical_system/` | the parameters of a system of a few variables from partial, irregular readings of its solution, on a double pendulum: the forward operator as a composition of a parameter map, a solution operator that integrates any rule with an adaptive integrator and differentiates the differential equation (tangent, adjoint and sensitivity equations, the rule's derivatives by the complex step), a lift to a trajectory in `H^1` of time through a tensor product, and an observation operator; with an unknown forcing as a further argument; three instruments, linear and not; the check ladder on each piece with first and second adjoints, and the growth of sensitivity with time that separates a regular motion from a chaotic one; then the point and measure answers for the parameters, a direction the data cannot see left to the prior, and the same with the forcing unknown, inferred jointly as a function of time |
| `llsvp/` | the large low-shear-velocity provinces at the base of the mantle, from synthetic travel times and normal modes on a thin shell, a sampling app: three coupled thermal fields, a sharp level set whose positive part is the provinces, and the chemical contrasts inside them; every sampler against the exact posterior of the thermal-only problem and across a ladder of truncation degrees, then `Gibbs` on the whole problem and the nonlinear answers it gives |
| `mfem/` | MFEM two ways: a finite element space as a `HilbertSpace`, through its matrices and with no coordinates at all, with an inverse problem on each; and an MFEM solve as an operator on the library's own periodic box, its adjoint proved by the check ladder, with the point, measure and set answers on it |
| `planet_density/` | the Earth's radial density from its mass and moment of inertia on a space of PREM's own layers, the truth PREM plus a draw from a tight prior about it: the point, measure and set answers under that prior and under a deliberately wide bound, each marked against the truth; and the inner-core and core-mantle boundary radii as nonlinear unknowns, by the MAP model, the Laplace Gaussian and Occam |
| `point_data/` | a field on the sphere observed at tens of thousands of ocean points under a Sobolev prior: the one solve behind every answer at scale (plain against surrogate-preconditioned conjugate gradients), then the point, Bayesian and set answers on the same regional averages, and a non-stationary prior as an extension |
| `random_fields/` | Matérn fields by the SPDE method on a coastal domain, through MFEM in C++ bound by nanobind: a channel periodic east to west with two continents and an island, meshed by a block map with curved coasts; the Sobolev space `H^{5/4}` of the sea as a `HilbertSpace` with no coordinates, its Gram product and Riesz map rational functions of one elliptic operator applied by multigrid on threads, representers held as their loads as a switchable shortcut; Neumann, Dirichlet, Robin and extended-domain coasts measured against image solutions and the library's annulus, and a prior whose correlations follow the coast; then tide gauges and altimetry tracks: the posterior, its low-rank form and the evidence across scale, smoothness, anisotropy and coastal treatment |
| `shallow_water/` | a twin experiment for the assimilation package on the random-fields app's map: nonlinear shallow water on an f-plane with friction, a wind stress and a shelf along every coast, by discontinuous Galerkin in MFEM with walls at the coasts, its tangent and discrete adjoint in C++, as a state space of five fields of that app's `H^{5/4}`, every operator checked; a Kelvin wave, and the linear and nonlinear models apart as the forcing grows; then tide gauges and altimetry tracks assimilated by the ensemble Kalman filter, localized with perturbed observations and in square-root form with inflation; animations of the sea and of the filter, its mean, error and spread through the analyses |
| `tomography/` | travel times through a radially layered planet from a user's own ray tracer, wrapped as a path-integral operator on the layered disk through point evaluation at the ray nodes: the point, Bayesian and set answers on the mean slowness under good coverage, poor coverage and a core no ray enters; a plume at one of five candidate places as a mixture prior, whose posterior weights are the candidates' evidence ratios, across a sweep of the noise; the three answers again in a ball with its stations spread over the sphere, seen in sections by three planes and a shell; and with the rays re-traced in the model by shooting, the derivative by Fermat's principle and the MAP model by Gauss-Newton |
| `toroidal_modes/` | the classical nonlinear problem of Backus and Gilbert: the mantle's shear modulus and density from the frequencies of its toroidal free oscillations, on PREM's mantle by spectral elements, with exact derivatives and a second derivative from perturbation theory, on layered spaces of radial profiles that may jump at PREM's boundaries, the density held to keep the mantle's mass and moment of inertia; data by mode identity at a set of degrees below a band's top; the MAP model, the problem linearized about PREM and its Backus-Gilbert averaging kernels; the Laplace Gaussian and Hamiltonian Monte Carlo about it, and the trade-off between the two fields; and set answers on four depth averages of each field, linearized and nonlinear, on the library's estimated claim and on a certified claim of the app's own, proved from the structure of the eigenproblem |
| `wave_speed/` | a wave speed by state augmentation and as a nonlinear inverse problem, small enough to run every method: a 1-D wave equation on the library's circle, the log speed in the state, leapfrog with its tangent and discrete adjoint by hand; one constant speed's exact posterior from the Kalman filter's evidence with a dense covariance, and the augmented ensemble and extended filters against it; the speed field's MAP by Gauss-Newton preconditioned by the prior, its low-rank Laplace Gaussian and Hamiltonian Monte Carlo about it; the filters on the field, with inflation of the speed alone and a random walk, and the cadence of analyses, the ensemble smoother and multiple data assimilation, against the batch answer |
| `waveform/` | two-dimensional acoustic waveform inversion on a finite-difference solver written in C++ and bound with nanobind, with its linearization and its first and second adjoints proved by the check ladder: the MAP model by Newton-CG on the Gauss-Newton and the exact Hessian, Occam's inversion, and the Laplace Gaussian on box means through a randomized-eigendecomposition preconditioner; the posterior sampled by `HMC` about the low-rank Laplace Gaussian on each Hessian; and the same solver with its grid split across MPI ranks by halo exchange, which gives the serial answers bit for bit |
