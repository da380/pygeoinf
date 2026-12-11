// Functions of the operator A = M^{-1} (M + K) of a family, and the spaces
// built from them: L^2 of a domain, under the mass matrix, and H^s, under
// G = M A^s with A = 1 + l_s^2 Laplacian and the natural condition.
//
// With rho ~ x^{-(s - 1)}, the Riesz map is G^{-1} = rho(A) A^{-1} M^{-1} and
// the Gram product its exact reciprocal, G = (M + K) rho^{-1}(A): their
// product is the identity as rational functions of A, so the two are
// inverse to the solves' tolerance whatever the approximation's error.
//
// A vector of a space is a Field: the values of its degrees of freedom, or a
// load b standing for the function G^{-1} b, or both. A representer (the
// adjoint of a point evaluation, the gradient of a linear form) is made as
// its load, and its values are computed only when something reads them;
// the Gram operator applied to it returns the load itself, and an inner
// product with it is the load's action, with no solve at all. The space can
// be told not to do this, and then computes every Riesz map and Gram
// product the library asks for.
#pragma once

#include "pool.hpp"
#include "shifted.hpp"

#include "mfem.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace rf {

// r(x) = constant + sum_i weights[i] / (x + shifts[i]).
struct Rational {
    double constant = 1.0;
    std::vector<double> weights;
    std::vector<double> shifts;
};

// The number of conjugate-gradient solves run so far, of every kind.
long long solves();
void reset_solves();
void count_solve();

// Mass solves on a family's finest level, by Jacobi-preconditioned conjugate
// gradients; calls on several threads at once each lease a solver of their
// own.
class MassSolver {
public:
    MassSolver(const OperatorFamily& family, double rtol);
    MassSolver(const MassSolver&) = delete;
    MassSolver& operator=(const MassSolver&) = delete;
    void solve(const mfem::Vector& b, mfem::Vector& x) const;

private:
    struct Work {
        std::unique_ptr<mfem::OperatorJacobiSmoother> jacobi;
        mfem::CGSolver cg;
    };
    std::unique_ptr<Work> make_work() const;

    const mfem::SparseMatrix& mass_;
    double rtol_;
    // The diagonal a smoother keeps a reference to, and no essential dofs.
    mfem::Vector diagonal_;
    const mfem::Array<int> none_;
    mutable Pool<Work> pool_;
};

// r(A) A^{-power}, applied to values or to a load (the function M^{-1} b);
// calls on several threads at once are safe, their solves leasing work
// vectors of their own.
class PowerOperator {
public:
    PowerOperator(const OperatorFamily& family, int power, const Rational& rational,
                  const SolveSettings& settings, MassSolver* mass_solver);
    PowerOperator(const PowerOperator&) = delete;
    PowerOperator& operator=(const PowerOperator&) = delete;

    void apply_values(const mfem::Vector& u, mfem::Vector& out) const;
    void apply_load(const mfem::Vector& b, mfem::Vector& out) const;
    // M + K, the operator at shift zero.
    const mfem::SparseMatrix& base_matrix() const { return base_->matrix(); }
    // Set before any solve: the solves read it without a lock.
    void set_threads(int threads) { threads_ = threads; }
    int terms() const { return sum_ ? sum_->terms() : 0; }

private:
    void rational_values(const mfem::Vector& u, mfem::Vector& out) const;

    const OperatorFamily& family_;
    int power_;
    Rational rational_;
    MassSolver* mass_solver_;
    std::unique_ptr<ShiftedSolver> base_;
    std::unique_ptr<ShiftedSum> sum_;
    int threads_ = 1;
};

// A vector of a space: values, a load, or both (then values == G^{-1} load),
// and the space that made it, which every operation checks: a load means
// G^{-1} load only in its own space's metric.
//
// Its generation counts the writes that change the vector it stands for
// (axpy into it, scaling it), and not those that only fill in the other
// form: what is computed from a field without the GIL is kept in it only if
// no such write came in the meantime.
struct Field {
    mfem::Vector values;
    mfem::Vector load;
    bool has_values = false;
    bool has_load = false;
    const void* owner = nullptr;
    std::uint64_t generation = 0;
};

class SobolevSpace {
public:
    // order 0 is L^2 and needs no rationals; otherwise riesz is rho ~
    // x^{-(order - 1)}, gram its reciprocal 1 / rho, noise ~ x^{-order / 2}.
    SobolevSpace(const OperatorFamily& family, double order, const Rational& gram,
                 const Rational& riesz, const Rational& noise, const SolveSettings& settings,
                 bool lazy);
    SobolevSpace(const SobolevSpace&) = delete;
    SobolevSpace& operator=(const SobolevSpace&) = delete;

    int dim() const { return dim_; }
    double order() const { return order_; }
    bool lazy() const { return lazy_; }
    const OperatorFamily& family() const { return family_; }
    MassSolver& mass_solver() { return *mass_solver_; }
    void set_threads(int threads);

    Field zero() const;
    Field from_values(const mfem::Vector& values) const;
    // The representer of the functional x -> load . x.
    Field from_load(const mfem::Vector& load);
    const mfem::Vector& values(Field& x);
    const mfem::Vector& load(Field& x);
    double inner(Field& x, Field& y);
    void axpy(double a, Field& x, Field& y);
    void scale(double a, Field& x);
    // White noise in the space's own inner product, and independent standard
    // normal values, both from a seed.
    Field white_noise(std::uint64_t seed) const;
    Field random(std::uint64_t seed) const;
    // A load with covariance M, from a seed: the finite element white noise.
    mfem::Vector noise_load(std::uint64_t seed) const;
    // Raises std::invalid_argument unless x is this space's and of its size.
    void check(const Field& x) const;

    // The Gram product of values, b = G u, and the Riesz map of a load,
    // u = G^{-1} b: on vectors rather than fields, and safe on several
    // threads at once.
    void gram(const mfem::Vector& u, mfem::Vector& b) const;
    void riesz(const mfem::Vector& b, mfem::Vector& u) const;

private:

    const OperatorFamily& family_;
    double order_;
    bool lazy_;
    int dim_;
    std::unique_ptr<MassSolver> mass_solver_;
    std::unique_ptr<PowerOperator> gram_, riesz_, noise_;
    // The finite element white noise: each element's mass matrix's Cholesky
    // factor and its degrees of freedom in the domain (-1 where dropped).
    std::vector<mfem::DenseMatrix> factors_;
    std::vector<std::vector<int>> element_dofs_;
};

}  // namespace rf
