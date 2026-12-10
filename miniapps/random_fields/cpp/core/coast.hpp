// The coast-following anisotropy: a function of the sea on the finest level
// (the coast potential psi, from a screened Poisson problem with psi = 1 on
// the coast), evaluated with its gradient anywhere, and the tensor
//
//     Theta(x) = l^2 I + (l_along^2 - l^2) L_c^2 (grad^perp psi)(grad^perp psi)^T,
//
// whose along-shore length at a straight coast, where |grad psi| = 1 / L_c,
// is l_along and whose cross-shore length is l everywhere; offshore it
// returns to l^2 I. Its weight (det Theta)^(1/4) / l restores the pointwise
// variance a varying Theta changes.
#pragma once

#include "hierarchy.hpp"
#include "locator.hpp"

#include "mfem.hpp"

#include <atomic>

namespace rf {

class SeaFunction {
public:
    // Values on the finest level's sea degrees of freedom.
    SeaFunction(const Hierarchy& hierarchy, const mfem::Vector& sea_values);
    SeaFunction(const SeaFunction&) = delete;
    SeaFunction& operator=(const SeaFunction&) = delete;

    // The value and gradient at (x, y); false, and zeros, off the sea.
    bool evaluate(double x, double y, double& value, double& gx, double& gy) const;
    // Evaluations that found no sea element, since construction.
    long long misses() const { return misses_.load(); }

private:
    Locator locator_;
    mfem::GridFunction function_;
    mutable std::atomic<long long> misses_{0};
};

class CoastTensor {
public:
    CoastTensor(const SeaFunction& potential, double length, double along, double band);

    // Theta's components (xx, xy, yy) at (x, y).
    void tensor(double x, double y, double* t) const;
    // (det Theta)^(1/4) / l at (x, y).
    double weight(double x, double y) const;
    double length() const { return length_; }
    // The potential's count of points it could not locate.
    long long potential_misses() const { return potential_.misses(); }

private:
    const SeaFunction& potential_;
    double length_, extra_;
};

}  // namespace rf
