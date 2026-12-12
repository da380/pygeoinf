#include "fields.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace rf {

namespace {

std::atomic<long long> solve_count{0};

// The lower Cholesky factor of a small symmetric positive definite matrix.
mfem::DenseMatrix cholesky(const mfem::DenseMatrix& A) {
    const int n = A.Height();
    mfem::DenseMatrix L(n);
    L = 0.0;
    for (int j = 0; j < n; ++j) {
        double d = A(j, j);
        for (int k = 0; k < j; ++k) d -= L(j, k) * L(j, k);
        if (!(d > 0.0)) throw std::runtime_error("An element mass matrix is not positive definite.");
        L(j, j) = std::sqrt(d);
        for (int i = j + 1; i < n; ++i) {
            double s = A(i, j);
            for (int k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
            L(i, j) = s / L(j, j);
        }
    }
    return L;
}

bool in_domain(int attribute, Domain domain) {
    return domain == Domain::Torus || attribute == SEA;
}

}  // namespace

long long solves() { return solve_count.load(); }
void reset_solves() { solve_count.store(0); }
void count_solve() { solve_count.fetch_add(1); }

MassSolver::MassSolver(const OperatorFamily& family, double rtol)
    : mass_(family.mass(family.levels() - 1)), rtol_(rtol), pool_([this] { return make_work(); }) {
    mass_.GetDiag(diagonal_);
}

std::unique_ptr<MassSolver::Work> MassSolver::make_work() const {
    auto work = std::make_unique<Work>();
    work->jacobi = std::make_unique<mfem::OperatorJacobiSmoother>(diagonal_, none_, 1.0);
    work->cg.SetOperator(mass_);
    work->cg.SetPreconditioner(*work->jacobi);
    work->cg.SetRelTol(rtol_);
    work->cg.SetAbsTol(0.0);
    work->cg.SetMaxIter(2000);
    work->cg.SetPrintLevel(mfem::IterativeSolver::PrintLevel().None());
    work->cg.iterative_mode = false;
    return work;
}

void MassSolver::solve(const mfem::Vector& b, mfem::Vector& x) const {
    Pool<Work>::Lease work(pool_);
    x.SetSize(b.Size());
    x = 0.0;
    work->cg.Mult(b, x);
    count_solve();
    if (!work->cg.GetConverged()) throw std::runtime_error("A mass solve did not converge.");
}

PowerOperator::PowerOperator(const OperatorFamily& family, int power, const Rational& rational,
                             const SolveSettings& settings, MassSolver* mass_solver)
    : family_(family), power_(power), rational_(rational), mass_solver_(mass_solver) {
    if (power < 0) throw std::invalid_argument("The integer power cannot be negative.");
    if (rational.weights.size() != rational.shifts.size())
        throw std::invalid_argument("A rational function needs one shift per weight.");
    base_ = std::make_unique<ShiftedSolver>(family, 0.0, settings);
    if (!rational.weights.empty())
        sum_ = std::make_unique<ShiftedSum>(family, rational.shifts, rational.weights, settings);
}

void PowerOperator::rational_values(const mfem::Vector& u, mfem::Vector& out) const {
    out.SetSize(u.Size());
    if (!sum_) {
        out.Set(rational_.constant, u);
        return;
    }
    mfem::Vector load(u.Size()), part;
    family_.mass(family_.levels() - 1).Mult(u, load);
    sum_->apply(load, part, threads_);
    out.Set(rational_.constant, u);
    out += part;
}

void PowerOperator::apply_values(const mfem::Vector& u, mfem::Vector& out) const {
    if (u.Size() != family_.size(family_.levels() - 1))
        throw std::invalid_argument("The values have " + std::to_string(u.Size()) +
                                    " entries, not the " +
                                    std::to_string(family_.size(family_.levels() - 1)) +
                                    " of the operator's domain.");
    const mfem::SparseMatrix& M = family_.mass(family_.levels() - 1);
    mfem::Vector v(u), load(u.Size());
    for (int k = 0; k < power_; ++k) {
        M.Mult(v, load);
        base_->solve(load, v);
    }
    rational_values(v, out);
}

void PowerOperator::apply_load(const mfem::Vector& b, mfem::Vector& out) const {
    if (b.Size() != family_.size(family_.levels() - 1))
        throw std::invalid_argument("The load has " + std::to_string(b.Size()) +
                                    " entries, not the " +
                                    std::to_string(family_.size(family_.levels() - 1)) +
                                    " of the operator's domain.");
    if (power_ == 0) {
        if (!mass_solver_) throw std::logic_error("A load needs a mass solver at power zero.");
        mfem::Vector u;
        mass_solver_->solve(b, u);
        apply_values(u, out);
        return;
    }
    const mfem::SparseMatrix& M = family_.mass(family_.levels() - 1);
    mfem::Vector v, load(b.Size());
    base_->solve(b, v);
    for (int k = 1; k < power_; ++k) {
        M.Mult(v, load);
        base_->solve(load, v);
    }
    rational_values(v, out);
}

SobolevSpace::SobolevSpace(const OperatorFamily& family, double order, const Rational& gram,
                           const Rational& riesz, const Rational& noise,
                           const SolveSettings& settings, bool lazy)
    : family_(family), order_(order), lazy_(lazy) {
    if (!(order == 0.0 || (order > 1.0 && order < 1.5)))
        throw std::invalid_argument(
            "The order is 0 (L^2) or lies strictly between 1 and 3/2: above 1 a value at a "
            "point is bounded, and below 3/2 the space carries no boundary condition and "
            "contains the finite element space.");
    const int fine = family.levels() - 1;
    dim_ = family.size(fine);
    mass_solver_ = std::make_unique<MassSolver>(family, settings.rtol);
    if (order > 0.0) {
        gram_ = std::make_unique<PowerOperator>(family, 0, gram, settings, mass_solver_.get());
        riesz_ = std::make_unique<PowerOperator>(family, 1, riesz, settings, mass_solver_.get());
        noise_ = std::make_unique<PowerOperator>(family, 0, noise, settings, mass_solver_.get());
    }
    // The element mass matrices' factors, for white noise.
    const Hierarchy& hierarchy = family.hierarchy();
    mfem::FiniteElementSpace& space = hierarchy.space(fine);
    mfem::Mesh& mesh = *space.GetMesh();
    const Subset& subset = hierarchy.subset(fine, family.domain());
    mfem::MassIntegrator integrator;
    mfem::DenseMatrix element;
    mfem::Array<int> dofs;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        if (!in_domain(mesh.GetAttribute(e), family.domain())) continue;
        integrator.AssembleElementMatrix(*space.GetFE(e), *mesh.GetElementTransformation(e), element);
        factors_.push_back(cholesky(element));
        space.GetElementDofs(e, dofs);
        std::vector<int> local(dofs.Size());
        for (int k = 0; k < dofs.Size(); ++k) local[k] = subset.local[dofs[k]];
        element_dofs_.push_back(std::move(local));
    }
}

void SobolevSpace::set_threads(int threads) {
    for (PowerOperator* op : {gram_.get(), riesz_.get(), noise_.get()})
        if (op) op->set_threads(threads);
}

void SobolevSpace::check(const Field& x) const {
    if (x.owner != this)
        throw std::invalid_argument(
            "The vector belongs to another space: a vector held as a load means G^{-1} "
            "load in its own space's metric only.");
    if ((x.has_values && x.values.Size() != dim_) || (x.has_load && x.load.Size() != dim_) ||
        !(x.has_values || x.has_load))
        throw std::invalid_argument("The vector is not of the space's size.");
}

Field SobolevSpace::zero() const {
    Field x;
    x.owner = this;
    x.values.SetSize(dim_);
    x.values = 0.0;
    x.has_values = true;
    if (lazy_) {
        x.load.SetSize(dim_);
        x.load = 0.0;
        x.has_load = true;
    }
    return x;
}

Field SobolevSpace::from_values(const mfem::Vector& values) const {
    if (values.Size() != dim_)
        throw std::invalid_argument("The values have " + std::to_string(values.Size()) +
                                    " entries, not the space's " + std::to_string(dim_) + ".");
    Field x;
    x.values = values;
    x.has_values = true;
    x.owner = this;
    return x;
}

Field SobolevSpace::from_load(const mfem::Vector& load) {
    if (load.Size() != dim_)
        throw std::invalid_argument("The load has " + std::to_string(load.Size()) +
                                    " entries, not the space's " + std::to_string(dim_) + ".");
    Field x;
    x.load = load;
    x.has_load = true;
    x.owner = this;
    if (!lazy_) {
        riesz(x.load, x.values);
        x.has_values = true;
        x.has_load = false;
    }
    return x;
}

const mfem::Vector& SobolevSpace::values(Field& x) {
    check(x);
    if (!x.has_values) {
        riesz(x.load, x.values);
        x.has_values = true;
    }
    return x.values;
}

const mfem::Vector& SobolevSpace::load(Field& x) {
    check(x);
    if (x.has_load) return x.load;
    gram(x.values, x.load);
    // Kept only when the space is lazy: otherwise every request computes it.
    x.has_load = lazy_;
    return x.load;
}

double SobolevSpace::inner(Field& x, Field& y) {
    check(x);
    check(y);
    if (lazy_) {
        if (x.has_load && y.has_values) return x.load * y.values;
        if (x.has_values && y.has_load) return x.values * y.load;
        if (x.has_load && y.has_load) return x.load * values(y);
    }
    const mfem::Vector& u = values(x);
    return u * load(y);
}

void SobolevSpace::axpy(double a, Field& x, Field& y) {
    check(x);
    check(y);
    if (lazy_ && x.has_load && y.has_load) {
        // The sum is kept as its load alone. Values updated alongside would
        // carry rounding of their own, and the pair would no longer be
        // related by G: their cross product, the inner product of a field
        // with itself, could then come out negative for a field that is
        // rounding noise. A field holds both only when one was computed from
        // the other.
        y.load.Add(a, x.load);
        y.has_values = false;
        ++y.generation;
        return;
    }
    const mfem::Vector& u = values(x);
    values(y);
    y.values.Add(a, u);
    y.has_load = false;
    ++y.generation;
}

void SobolevSpace::scale(double a, Field& x) {
    check(x);
    if (x.has_values) x.values *= a;
    if (x.has_load) x.load *= a;
    ++x.generation;
}

mfem::Vector SobolevSpace::noise_load(std::uint64_t seed) const {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    mfem::Vector load(dim_), z, part;
    load = 0.0;
    for (std::size_t e = 0; e < factors_.size(); ++e) {
        const mfem::DenseMatrix& L = factors_[e];
        z.SetSize(L.Width());
        for (int k = 0; k < z.Size(); ++k) z(k) = normal(engine);
        part.SetSize(L.Height());
        L.Mult(z, part);
        for (int k = 0; k < part.Size(); ++k)
            if (element_dofs_[e][k] >= 0) load(element_dofs_[e][k]) += part(k);
    }
    return load;
}

Field SobolevSpace::white_noise(std::uint64_t seed) const {
    const mfem::Vector xi = noise_load(seed);
    Field x;
    if (order_ == 0.0)
        mass_solver_->solve(xi, x.values);
    else
        noise_->apply_load(xi, x.values);
    x.has_values = true;
    x.owner = this;
    return x;
}

Field SobolevSpace::random(std::uint64_t seed) const {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Field x;
    x.values.SetSize(dim_);
    for (int k = 0; k < dim_; ++k) x.values(k) = normal(engine);
    x.has_values = true;
    x.owner = this;
    return x;
}

void SobolevSpace::gram(const mfem::Vector& u, mfem::Vector& b) const {
    const mfem::SparseMatrix& M = family_.mass(family_.levels() - 1);
    b.SetSize(u.Size());
    if (order_ == 0.0) {
        M.Mult(u, b);
        return;
    }
    // G u = M A rho^{-1}(A) u = (M + K) rho^{-1}(A) u.
    mfem::Vector v;
    gram_->apply_values(u, v);
    gram_->base_matrix().Mult(v, b);
}

void SobolevSpace::riesz(const mfem::Vector& b, mfem::Vector& u) const {
    if (order_ == 0.0) {
        mass_solver_->solve(b, u);
        return;
    }
    // G^{-1} b = rho(A) A^{-1} M^{-1} b, the exact reciprocal of gram.
    riesz_->apply_load(b, u);
}

}  // namespace rf
