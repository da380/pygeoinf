#include "points.hpp"

#include "layout.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rf {

namespace {

struct Box {
    double x0, x1, y0, y1;
};

}  // namespace

PointSet::PointSet(const Hierarchy& hierarchy, Domain domain, const std::vector<double>& xy) {
    if (xy.size() % 2 != 0) throw std::invalid_argument("Points come as x, y pairs.");
    for (double v : xy)
        if (!std::isfinite(v)) throw std::invalid_argument("A point's coordinates must be finite.");
    const int fine = hierarchy.levels() - 1;
    mfem::FiniteElementSpace& space = hierarchy.space(fine);
    mfem::Mesh& mesh = *space.GetMesh();
    const Subset& subset = hierarchy.subset(fine, domain);
    columns_ = subset.size();
    const double lx = hierarchy.layout().length_x(), ly = hierarchy.layout().length_y();

    // Each element's bounding box, from its geometry sampled on a 5 x 5 grid,
    // and a grid of buckets over the rectangle holding the elements that reach
    // into each.
    const int ne = mesh.GetNE();
    std::vector<Box> boxes(ne);
    double largest = 0.0;
    double xy2[2];
    mfem::Vector point(xy2, 2);
    for (int e = 0; e < ne; ++e) {
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        Box box{mfem::infinity(), -mfem::infinity(), mfem::infinity(), -mfem::infinity()};
        for (int i = 0; i <= 4; ++i)
            for (int j = 0; j <= 4; ++j) {
                mfem::IntegrationPoint ip;
                ip.Set2(i / 4.0, j / 4.0);
                T->Transform(ip, point);
                box.x0 = std::min(box.x0, xy2[0]);
                box.x1 = std::max(box.x1, xy2[0]);
                box.y0 = std::min(box.y0, xy2[1]);
                box.y1 = std::max(box.y1, xy2[1]);
            }
        const double pad = 0.05 * std::max(box.x1 - box.x0, box.y1 - box.y0);
        box.x0 -= pad;
        box.x1 += pad;
        box.y0 -= pad;
        box.y1 += pad;
        boxes[e] = box;
        largest = std::max(largest, std::max(box.x1 - box.x0, box.y1 - box.y0));
    }
    const int bx = std::max(1, static_cast<int>(lx / largest)), by = std::max(1, static_cast<int>(ly / largest));
    std::vector<std::vector<int>> buckets(static_cast<std::size_t>(bx) * by);
    auto bucket_x = [&](double x) { return std::clamp(static_cast<int>(std::floor(x / lx * bx)), 0, bx - 1); };
    auto bucket_y = [&](double y) { return std::clamp(static_cast<int>(std::floor(y / ly * by)), 0, by - 1); };
    for (int e = 0; e < ne; ++e) {
        if (domain != Domain::Torus && mesh.GetAttribute(e) != SEA) continue;
        for (int i = bucket_x(boxes[e].x0); i <= bucket_x(boxes[e].x1); ++i)
            for (int j = bucket_y(boxes[e].y0); j <= bucket_y(boxes[e].y1); ++j)
                buckets[static_cast<std::size_t>(j) * bx + i].push_back(e);
    }

    const int n = static_cast<int>(xy.size() / 2);
    found_.assign(n, 0);
    start_.assign(1, 0);
    mfem::Vector shape;
    mfem::Array<int> dofs;
    for (int p = 0; p < n; ++p) {
        double x = std::fmod(xy[2 * p], lx), y = std::fmod(xy[2 * p + 1], ly);
        if (x < 0.0) x += lx;
        if (y < 0.0) y += ly;
        xy2[0] = x;
        xy2[1] = y;
        for (int e : buckets[static_cast<std::size_t>(bucket_y(y)) * bx + bucket_x(x)]) {
            const Box& box = boxes[e];
            if (x < box.x0 || x > box.x1 || y < box.y0 || y > box.y1) continue;
            mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
            mfem::InverseElementTransformation inverse(T);
            inverse.SetInitialGuessType(mfem::InverseElementTransformation::ClosestPhysNode);
            inverse.SetElementTol(1e-9);
            inverse.SetPhysicalRelTol(1e-13);
            inverse.SetMaxIter(50);
            mfem::IntegrationPoint ip;
            if (inverse.Transform(point, ip) != mfem::InverseElementTransformation::Inside) continue;
            const mfem::FiniteElement* fe = space.GetFE(e);
            shape.SetSize(fe->GetDof());
            fe->CalcShape(ip, shape);
            space.GetElementDofs(e, dofs);
            for (int k = 0; k < dofs.Size(); ++k) {
                const int column = subset.local[dofs[k]];
                if (column < 0 || shape(k) == 0.0) continue;
                index_.push_back(column);
                weight_.push_back(shape(k));
            }
            found_[p] = 1;
            break;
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
