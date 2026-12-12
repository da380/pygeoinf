// Values at points of a domain's finite element functions, on the finest
// level: each point located in an element of the domain (positions wrapped
// onto the torus), its reference coordinates found by MFEM's inverse
// transformation, and the element's shape functions there as weights on the
// domain's degrees of freedom.
#pragma once

#include "hierarchy.hpp"

#include "mfem.hpp"

#include <vector>

namespace rf {

class PointSet {
public:
    // xy holds x0, y0, x1, y1, ...
    PointSet(const Hierarchy& hierarchy, Domain domain, const std::vector<double>& xy);

    int size() const { return static_cast<int>(found_.size()); }
    int columns() const { return columns_; }
    // Whether each point lies in an element of the domain.
    const std::vector<char>& found() const { return found_; }
    // out_i = sum_j W_ij u_j, zero at points not found.
    void evaluate(const mfem::Vector& u, mfem::Vector& out) const;
    // b = W^T y.
    void adjoint(const mfem::Vector& y, mfem::Vector& b) const;

private:
    int columns_;
    std::vector<char> found_;
    std::vector<int> start_;
    std::vector<int> index_;
    std::vector<double> weight_;
};

}  // namespace rf
