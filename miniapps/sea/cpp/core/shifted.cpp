#include "shifted.hpp"

#include "fields.hpp"

#include <cmath>
#include <exception>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rf {

namespace {

// Theta as an MFEM matrix coefficient.
class TensorCoefficient : public mfem::MatrixCoefficient {
public:
    explicit TensorCoefficient(const std::function<void(double, double, double*)>& tensor)
        : mfem::MatrixCoefficient(2, true), tensor_(tensor) {}
    void Eval(mfem::DenseMatrix& K, mfem::ElementTransformation& T,
              const mfem::IntegrationPoint& ip) override {
        double x[2];
        mfem::Vector point(x, 2);
        T.Transform(ip, point);
        double t[3];
        tensor_(x[0], x[1], t);
        K.SetSize(2);
        K(0, 0) = t[0];
        K(0, 1) = K(1, 0) = t[1];
        K(1, 1) = t[2];
    }

private:
    std::function<void(double, double, double*)> tensor_;
};

// n.Theta.n (constant / l_n + kappa / 2) at a point of the coast.
class RobinCoefficient : public mfem::Coefficient {
public:
    RobinCoefficient(const Coefficients& c, const Layout& layout) : c_(c), layout_(layout) {}
    double Eval(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
        double x[2];
        mfem::Vector point(x, 2);
        T.Transform(ip, point);
        // The face's unit normal.
        const mfem::DenseMatrix& J = T.Jacobian();
        double nx = J(1, 0), ny = -J(0, 0);
        const double norm = std::hypot(nx, ny);
        nx /= norm;
        ny /= norm;
        double theta_nn = c_.length * c_.length;
        if (c_.tensor) {
            double t[3];
            c_.tensor(x[0], x[1], t);
            theta_nn = nx * nx * t[0] + 2.0 * nx * ny * t[1] + ny * ny * t[2];
        }
        const double kappa = coast_curvature(layout_, x[0], x[1]);
        const double value = theta_nn * (c_.robin_constant / std::sqrt(theta_nn) + 0.5 * kappa);
        if (!(value >= 0.0)) {
            std::ostringstream message;
            message << "The Robin coefficient is negative at (" << x[0] << ", " << x[1]
                    << "): the coast curves round the land more tightly than the length "
                       "scale allows. Use a shorter length or a gentler coast.";
            throw std::invalid_argument(message.str());
        }
        return value;
    }

private:
    const Coefficients& c_;
    const Layout& layout_;
};

std::unique_ptr<mfem::SparseMatrix> assemble(mfem::BilinearForm& form) {
    form.Assemble(0);
    form.Finalize(0);
    return std::unique_ptr<mfem::SparseMatrix>(form.LoseMat());
}

// The element marker MFEM asks for: one entry per attribute up to the
// mesh's largest, which is SEA alone on a layout with no land.
mfem::Array<int> marker_for(const mfem::Mesh& mesh, Domain domain) {
    mfem::Array<int> marker(mesh.attributes.Max());
    marker = 0;
    marker[SEA - 1] = 1;
    if (domain == Domain::Torus && marker.Size() >= LAND) marker[LAND - 1] = 1;
    return marker;
}

// The largest eigenvalue of D^{-1} A by ten steps of the power method from a
// fixed start, so that a smoother's setup is the same however and wherever
// it is built (MFEM's own estimate seeds C's global random generator).
double largest_eigenvalue(const mfem::SparseMatrix& A, const mfem::Vector& diagonal) {
    const int n = A.Height();
    mfem::Vector v(n), w(n);
    for (int i = 0; i < n; ++i) v(i) = 1.0 + 0.5 * std::sin(0.7 * i + 0.3);
    v /= v.Norml2();
    double estimate = 0.0;
    for (int step = 0; step < 10; ++step) {
        A.Mult(v, w);
        for (int i = 0; i < n; ++i) w(i) /= diagonal(i);
        estimate = v * w;
        const double norm = w.Norml2();
        if (!(norm > 0.0)) break;
        v.Set(1.0 / norm, w);
    }
    return estimate;
}

}  // namespace

OperatorFamily::OperatorFamily(const Hierarchy& hierarchy, Domain domain,
                               const Coefficients& coefficients)
    : hierarchy_(hierarchy), domain_(domain) {
    if (!(coefficients.length > 0.0) || !std::isfinite(coefficients.length))
        throw std::invalid_argument("The length must be positive and finite.");
    if (coefficients.robin && domain != Domain::Sea)
        throw std::invalid_argument("A Robin condition belongs to the sea with its coast.");
    if (coefficients.robin &&
        (!(coefficients.robin_constant > 0.0) || !std::isfinite(coefficients.robin_constant)))
        throw std::invalid_argument("The Robin constant must be positive and finite.");
    for (int level = 0; level < hierarchy.levels(); ++level) {
        mfem::FiniteElementSpace& space = hierarchy.space(level);
        mfem::Mesh& mesh = *space.GetMesh();
        mfem::Array<int> marker = marker_for(mesh, domain);

        mfem::BilinearForm mass(&space);
        mass.AddDomainIntegrator(new mfem::MassIntegrator(), marker);
        auto M = assemble(mass);

        mfem::BilinearForm stiffness(&space);
        mfem::ConstantCoefficient isotropic(coefficients.length * coefficients.length);
        std::unique_ptr<TensorCoefficient> tensor;
        if (coefficients.tensor) {
            tensor = std::make_unique<TensorCoefficient>(coefficients.tensor);
            stiffness.AddDomainIntegrator(new mfem::DiffusionIntegrator(*tensor), marker);
        } else {
            stiffness.AddDomainIntegrator(new mfem::DiffusionIntegrator(isotropic), marker);
        }
        auto K = assemble(stiffness);

        if (coefficients.robin) {
            RobinCoefficient robin(coefficients, hierarchy.layout());
            mfem::MassIntegrator face_mass(robin);
            mfem::DenseMatrix block;
            mfem::Array<int> dofs;
            for (int f : hierarchy.coast(level)) {
                const mfem::FiniteElement* element = space.GetFaceElement(f);
                mfem::ElementTransformation* T = mesh.GetFaceTransformation(f);
                space.GetFaceDofs(f, dofs);
                face_mass.AssembleElementMatrix(*element, *T, block);
                K->AddSubMatrix(dofs, dofs, block, 0);
            }
        }

        const Subset& subset = hierarchy.subset(level, domain);
        mass_.push_back(submatrix(*M, subset, subset));
        stiffness_.push_back(submatrix(*K, subset, subset));
    }
}

ShiftedSolver::ShiftedSolver(const OperatorFamily& family, double shift,
                             const SolveSettings& settings)
    : shift_(shift),
      settings_(settings),
      family_(family),
      pool_([this] { return make_work(); }) {
    if (!(shift >= 0.0) || !std::isfinite(shift))
        throw std::invalid_argument("A shift must be finite and non-negative, so that the "
                                    "operator is at least the mass matrix.");
    if (!(settings.rtol > 0.0 && settings.rtol < 1.0))
        throw std::invalid_argument("rtol must lie in (0, 1).");
    if (settings.max_iterations < 1)
        throw std::invalid_argument("max_iterations must be at least one.");
    if (settings.smoother_order < 1 || settings.smoothing_steps < 1)
        throw std::invalid_argument("The smoother's order and steps must be at least one.");
    if (settings.method != "multigrid" && settings.method != "jacobi")
        throw std::invalid_argument("The method is 'multigrid' or 'jacobi'.");
    const int levels = family.levels();
    for (int level = 0; level < levels; ++level)
        matrices_.emplace_back(
            mfem::Add(1.0 + shift, family.mass(level), 1.0, family.stiffness(level)));
    diagonals_.resize(levels);
    eigenvalues_.assign(levels, 0.0);
    for (int level = 0; level < levels; ++level) {
        matrices_[level]->GetDiag(diagonals_[level]);
        if (settings.method == "multigrid" && level > 0)
            eigenvalues_[level] = largest_eigenvalue(*matrices_[level], diagonals_[level]);
    }
    if (settings.method == "multigrid") {
        coarse_.reset(matrices_[0]->ToDenseMatrix());
        coarse_inverse_ = std::make_unique<mfem::DenseMatrixInverse>(*coarse_, true);
    }
    // One set of work vectors made now, so that a bad setting shows here.
    Pool<Work>::Lease first(pool_);
}

std::unique_ptr<ShiftedSolver::Work> ShiftedSolver::make_work() const {
    auto work = std::make_unique<Work>();
    const int levels = static_cast<int>(matrices_.size());
    if (settings_.method == "multigrid") {
        mfem::Array<mfem::Operator*> operators(levels);
        mfem::Array<mfem::Solver*> smoothers(levels);
        mfem::Array<mfem::Operator*> prolongations(levels - 1);
        // The coarse level's factors are only read by a solve, and shared.
        smoothers[0] = coarse_inverse_.get();
        for (int level = 1; level < levels; ++level) {
            work->smoothers.push_back(std::make_unique<mfem::OperatorChebyshevSmoother>(
                *matrices_[level], diagonals_[level], none_, settings_.smoother_order,
                eigenvalues_[level]));
            smoothers[level] = work->smoothers.back().get();
        }
        for (int level = 0; level < levels; ++level) {
            operators[level] = matrices_[level].get();
            if (level > 0)
                prolongations[level - 1] = const_cast<mfem::SparseMatrix*>(
                    &family_.hierarchy().prolongation(level, family_.domain()));
        }
        mfem::Array<bool> owned_operators(levels), owned_smoothers(levels),
            owned_prolongations(levels - 1);
        owned_operators = false;
        owned_smoothers = false;
        owned_prolongations = false;
        auto multigrid = std::make_unique<mfem::Multigrid>(
            operators, smoothers, prolongations, owned_operators, owned_smoothers,
            owned_prolongations);
        multigrid->SetCycleType(mfem::Multigrid::CycleType::VCYCLE, settings_.smoothing_steps,
                                settings_.smoothing_steps);
        work->preconditioner = std::move(multigrid);
    } else {
        work->preconditioner =
            std::make_unique<mfem::OperatorJacobiSmoother>(diagonals_.back(), none_, 1.0);
    }
    work->cg.SetOperator(*matrices_.back());
    work->cg.SetPreconditioner(*work->preconditioner);
    work->cg.SetRelTol(settings_.rtol);
    work->cg.SetAbsTol(0.0);
    work->cg.SetMaxIter(settings_.max_iterations);
    work->cg.SetPrintLevel(mfem::IterativeSolver::PrintLevel().None());
    work->cg.iterative_mode = false;
    return work;
}

ShiftedSolver::~ShiftedSolver() = default;

SolveReport ShiftedSolver::solve(const mfem::Vector& b, mfem::Vector& x) const {
    if (b.Size() != size())
        throw std::invalid_argument("The load has " + std::to_string(b.Size()) +
                                    " entries, not the " + std::to_string(size()) + " expected.");
    Pool<Work>::Lease work(pool_);
    x.SetSize(b.Size());
    x = 0.0;
    work->cg.Mult(b, x);
    count_solve();
    SolveReport report{work->cg.GetNumIterations(), work->cg.GetFinalRelNorm(),
                       work->cg.GetConverged()};
    if (!report.converged) {
        std::ostringstream message;
        message << "A shifted solve (shift " << shift_ << ") did not converge in "
                << report.iterations << " iterations; its relative residual is "
                << report.relative_residual << " against " << settings_.rtol << ".";
        throw std::runtime_error(message.str());
    }
    return report;
}

ShiftedSum::ShiftedSum(const OperatorFamily& family, const std::vector<double>& shifts,
                       const std::vector<double>& weights, const SolveSettings& settings)
    : size_(0), weights_(weights) {
    if (shifts.size() != weights.size())
        throw std::invalid_argument("A shifted sum needs one weight per shift.");
    for (double weight : weights)
        if (!std::isfinite(weight)) throw std::invalid_argument("Every weight must be finite.");
    for (double shift : shifts) solvers_.push_back(std::make_unique<ShiftedSolver>(family, shift, settings));
    size_ = family.size(family.levels() - 1);
    reports_.resize(shifts.size());
}

std::vector<SolveReport> ShiftedSum::reports() const {
    std::lock_guard<std::mutex> guard(reports_lock_);
    return reports_;
}

void ShiftedSum::apply(const mfem::Vector& b, mfem::Vector& y, int threads) const {
    if (b.Size() != size_)
        throw std::invalid_argument("The load has " + std::to_string(b.Size()) +
                                    " entries, not the " + std::to_string(size_) + " expected.");
    const int terms = static_cast<int>(solvers_.size());
    std::vector<mfem::Vector> solutions(terms);
    std::vector<SolveReport> reports(terms);
    std::vector<std::exception_ptr> errors(terms);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::max(1, threads))
#endif
    for (int k = 0; k < terms; ++k) {
        try {
            reports[k] = solvers_[k]->solve(b, solutions[k]);
        } catch (...) {
            errors[k] = std::current_exception();
        }
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
    y.SetSize(b.Size());
    y = 0.0;
    for (int k = 0; k < terms; ++k) y.Add(weights_[k], solutions[k]);
    std::lock_guard<std::mutex> guard(reports_lock_);
    reports_ = std::move(reports);
}

int default_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // namespace rf
