// A Matern Gaussian measure on a Sobolev space of the sea, by the SPDE
// method: with A = M^{-1} (M + K) the operator 1 - div(Theta grad) of the
// prior's own family (on the sea under Neumann or Robin, on its interior
// under Dirichlet, or on the whole torus for the extension),
//
//     covariance (components)  eta^2 A^{-(nu + 1)} M^{-1}, transferred to the sea
//     factor (from L^2 of the prior's domain)  eta A^{-(nu + 1) / 2}, transferred
//
// each power an integer part by repeated solves and a rational part. As
// operators on the space, Q = Sigma G and L* = eta A^{-alpha} M^{-1} R^T G:
// both start from the load G x, which a representer already is.
#pragma once

#include "fields.hpp"

#include "mfem.hpp"

#include <memory>
#include <vector>

namespace rf {

class MaternPrior {
public:
    MaternPrior(SobolevSpace& space, SobolevSpace& white, const OperatorFamily& family, double eta,
                int covariance_power, const Rational& covariance_rational, int factor_power,
                const Rational& factor_rational, const SolveSettings& settings);
    MaternPrior(const MaternPrior&) = delete;
    MaternPrior& operator=(const MaternPrior&) = delete;

    // Q x, a vector of the space (values).
    Field covariance(Field& x);
    // L w, w a vector of the white-noise space.
    Field factor(Field& w);
    // L* x, a vector of the white-noise space.
    Field factor_adjoint(Field& x);
    void set_threads(int threads);
    double eta() const { return eta_; }

private:
    // A load on the space's degrees of freedom to one on the prior's, and
    // values on the prior's to values on the space's: zero where a domain
    // lacks a degree of freedom the other has.
    mfem::Vector load_to_prior(const mfem::Vector& load) const;
    mfem::Vector values_to_space(const mfem::Vector& values) const;

    SobolevSpace& space_;
    SobolevSpace& white_;
    double eta_;
    std::unique_ptr<PowerOperator> covariance_, factor_;
    std::vector<int> prior_of_space_;  // for each prior dof, the space dof or -1
    std::vector<int> space_of_prior_;  // for each space dof, the prior dof or -1
};

}  // namespace rf
