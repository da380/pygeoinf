// Shifted elliptic solves on a domain of the hierarchy: the matrices of
// (1 + shift) M + K + R at every level, with K the stiffness of
// -div(Theta grad) and R the Robin term on the coast, solved by conjugate
// gradients preconditioned by geometric multigrid (or by Jacobi, for
// comparison); and sums of such solves over several shifts, the solves run
// on threads. Solves may be called from several threads at once: each call
// leases work vectors of its own from a pool, and shares only what it reads.
#pragma once

#include "hierarchy.hpp"
#include "layout.hpp"
#include "pool.hpp"

#include "mfem.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rf {

// Theta, the coefficient of the second-order term: length^2 times the
// identity, or a tensor field given by its components (xx, xy, yy) at a
// point. The Robin term, if asked for, has coefficient
// n.Theta.n (constant / l_n + kappa / 2) on the coast, l_n^2 = n.Theta.n and
// kappa the coast's curvature seen from the sea, read from the hierarchy's
// layout.
struct Coefficients {
    double length = 1.0;
    std::function<void(double, double, double*)> tensor;
    bool robin = false;
    double robin_constant = 0.7;
};

class OperatorFamily {
public:
    OperatorFamily(const Hierarchy& hierarchy, Domain domain, const Coefficients& coefficients);
    OperatorFamily(const OperatorFamily&) = delete;
    OperatorFamily& operator=(const OperatorFamily&) = delete;

    const Hierarchy& hierarchy() const { return hierarchy_; }
    Domain domain() const { return domain_; }
    int levels() const { return static_cast<int>(mass_.size()); }
    int size(int level) const { return mass_[level]->Height(); }
    const mfem::SparseMatrix& mass(int level) const { return *mass_[level]; }
    // K + R, restricted to the domain.
    const mfem::SparseMatrix& stiffness(int level) const { return *stiffness_[level]; }

private:
    const Hierarchy& hierarchy_;
    Domain domain_;
    std::vector<std::unique_ptr<mfem::SparseMatrix>> mass_;
    std::vector<std::unique_ptr<mfem::SparseMatrix>> stiffness_;
};

struct SolveSettings {
    std::string method = "multigrid";
    double rtol = 1e-12;
    int max_iterations = 2000;
    int smoother_order = 2;
    int smoothing_steps = 1;
};

struct SolveReport {
    int iterations = 0;
    double relative_residual = 0.0;
    bool converged = false;
};

// (1 + shift) M + K + R on the finest level, and its solver.
class ShiftedSolver {
public:
    ShiftedSolver(const OperatorFamily& family, double shift, const SolveSettings& settings);
    ~ShiftedSolver();
    ShiftedSolver(const ShiftedSolver&) = delete;
    ShiftedSolver& operator=(const ShiftedSolver&) = delete;

    // x = A^{-1} b; raises std::runtime_error if the solve does not converge.
    // Calls on several threads at once each lease a conjugate-gradient
    // solver, a multigrid cycle and smoothers of their own; the matrices and
    // the coarse level's factors are shared, and only read.
    SolveReport solve(const mfem::Vector& b, mfem::Vector& x) const;
    int size() const { return matrices_.back()->Height(); }
    const mfem::SparseMatrix& matrix() const { return *matrices_.back(); }
    double shift() const { return shift_; }

private:
    // What a solve writes to: the conjugate-gradient solver, the
    // preconditioner and the smoothers above the coarse level.
    struct Work {
        std::vector<std::unique_ptr<mfem::Solver>> smoothers;
        std::unique_ptr<mfem::Solver> preconditioner;
        mfem::CGSolver cg;
    };
    std::unique_ptr<Work> make_work() const;

    double shift_;
    SolveSettings settings_;
    const OperatorFamily& family_;
    std::vector<std::unique_ptr<mfem::SparseMatrix>> matrices_;
    // Each level's diagonal and the smoother's eigenvalue estimate, made
    // once: a smoother keeps a reference to its diagonal.
    std::vector<mfem::Vector> diagonals_;
    std::vector<double> eigenvalues_;
    const mfem::Array<int> none_;
    std::unique_ptr<mfem::DenseMatrix> coarse_;
    std::unique_ptr<mfem::DenseMatrixInverse> coarse_inverse_;
    mutable Pool<Work> pool_;
};

// y = sum_k weights[k] A_k^{-1} b, with A_k the operator shifted by
// shifts[k]; each solve on its own thread, the sum taken in a fixed order,
// so that the result does not depend on the number of threads.
class ShiftedSum {
public:
    ShiftedSum(const OperatorFamily& family, const std::vector<double>& shifts,
               const std::vector<double>& weights, const SolveSettings& settings);
    ShiftedSum(const ShiftedSum&) = delete;
    ShiftedSum& operator=(const ShiftedSum&) = delete;

    // Calls on several threads at once are safe, each with solutions of its
    // own.
    void apply(const mfem::Vector& b, mfem::Vector& y, int threads) const;
    // The reports of the last call to finish.
    std::vector<SolveReport> reports() const;
    int terms() const { return static_cast<int>(solvers_.size()); }
    int size() const { return size_; }

private:
    int size_;
    std::vector<std::unique_ptr<ShiftedSolver>> solvers_;
    std::vector<double> weights_;
    mutable std::vector<SolveReport> reports_;
    mutable std::mutex reports_lock_;
};

// The number of threads OpenMP would use, or 1 without OpenMP.
int default_threads();

}  // namespace rf
