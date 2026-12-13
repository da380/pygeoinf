#include "points.hpp"

#include "locator.hpp"

#include <cmath>
#include <stdexcept>

namespace rf {

PointSet::PointSet(const Hierarchy& hierarchy, Domain domain, const std::vector<double>& xy) {
    if (xy.size() % 2 != 0) throw std::invalid_argument("Points come as x, y pairs.");
    for (double v : xy)
        if (!std::isfinite(v)) throw std::invalid_argument("A point's coordinates must be finite.");
    const Locator locator(hierarchy, domain);
    mfem::FiniteElementSpace& space = locator.space();
    const Subset& subset = hierarchy.subset(hierarchy.levels() - 1, domain);
    columns_ = subset.size();
    const int n = static_cast<int>(xy.size() / 2);
    found_.assign(n, 0);
    start_.assign(1, 0);
    mfem::Vector shape;
    mfem::Array<int> dofs;
    for (int p = 0; p < n; ++p) {
        int element;
        mfem::IntegrationPoint ip;
        if (locator.locate(xy[2 * p], xy[2 * p + 1], element, ip)) {
            const mfem::FiniteElement* fe = space.GetFE(element);
            shape.SetSize(fe->GetDof());
            fe->CalcShape(ip, shape);
            space.GetElementDofs(element, dofs);
            for (int k = 0; k < dofs.Size(); ++k) {
                const int column = subset.local[dofs[k]];
                if (column < 0 || shape(k) == 0.0) continue;
                index_.push_back(column);
                weight_.push_back(shape(k));
            }
            found_[p] = 1;
        }
        start_.push_back(static_cast<int>(index_.size()));
    }
}

void PointSet::evaluate(const mfem::Vector& u, mfem::Vector& out) const {
    if (u.Size() != columns_)
        throw std::invalid_argument("The vector does not belong to the points' domain.");
    out.SetSize(size());
    for (int p = 0; p < size(); ++p) {
        double value = 0.0;
        for (int k = start_[p]; k < start_[p + 1]; ++k) value += weight_[k] * u(index_[k]);
        out(p) = value;
    }
}

void PointSet::adjoint(const mfem::Vector& y, mfem::Vector& b) const {
    if (y.Size() != size()) throw std::invalid_argument("One value per point is needed.");
    b.SetSize(columns_);
    b = 0.0;
    for (int p = 0; p < size(); ++p)
        for (int k = start_[p]; k < start_[p + 1]; ++k) b(index_[k]) += weight_[k] * y(p);
}

}  // namespace rf
