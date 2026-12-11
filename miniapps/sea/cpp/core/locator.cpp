#include "locator.hpp"

#include "layout.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rf {

Locator::Locator(const Hierarchy& hierarchy, Domain domain)
    : space_(hierarchy.space(hierarchy.levels() - 1)),
      mesh_(*space_.GetMesh()),
      lx_(hierarchy.layout().length_x()),
      ly_(hierarchy.layout().length_y()) {
    const int ne = mesh_.GetNE();
    boxes_.resize(ne);
    double largest = 0.0;
    double xy[2];
    mfem::Vector point(xy, 2);
    mfem::IsoparametricTransformation transformation;
    for (int e = 0; e < ne; ++e) {
        mesh_.GetElementTransformation(e, &transformation);
        mfem::ElementTransformation* T = &transformation;
        Box box{mfem::infinity(), -mfem::infinity(), mfem::infinity(), -mfem::infinity()};
        for (int i = 0; i <= 4; ++i)
            for (int j = 0; j <= 4; ++j) {
                mfem::IntegrationPoint ip;
                ip.Set2(i / 4.0, j / 4.0);
                T->Transform(ip, point);
                box.x0 = std::min(box.x0, xy[0]);
                box.x1 = std::max(box.x1, xy[0]);
                box.y0 = std::min(box.y0, xy[1]);
                box.y1 = std::max(box.y1, xy[1]);
            }
        const double pad = 0.05 * std::max(box.x1 - box.x0, box.y1 - box.y0);
        box.x0 -= pad;
        box.x1 += pad;
        box.y0 -= pad;
        box.y1 += pad;
        boxes_[e] = box;
        largest = std::max(largest, std::max(box.x1 - box.x0, box.y1 - box.y0));
    }
    bx_ = std::max(1, static_cast<int>(lx_ / largest));
    by_ = std::max(1, static_cast<int>(ly_ / largest));
    buckets_.resize(static_cast<std::size_t>(bx_) * by_);
    for (int e = 0; e < ne; ++e) {
        if (domain != Domain::Torus && mesh_.GetAttribute(e) != SEA) continue;
        for (int i = bucket_x(boxes_[e].x0); i <= bucket_x(boxes_[e].x1); ++i)
            for (int j = bucket_y(boxes_[e].y0); j <= bucket_y(boxes_[e].y1); ++j)
                buckets_[static_cast<std::size_t>(j) * bx_ + i].push_back(e);
    }
}

int Locator::bucket_x(double x) const {
    return std::clamp(static_cast<int>(std::floor(x / lx_ * bx_)), 0, bx_ - 1);
}

int Locator::bucket_y(double y) const {
    return std::clamp(static_cast<int>(std::floor(y / ly_ * by_)), 0, by_ - 1);
}

bool Locator::locate(double x, double y, int& element, mfem::IntegrationPoint& ip) const {
    if (!std::isfinite(x) || !std::isfinite(y))
        throw std::invalid_argument("A point's coordinates must be finite.");
    x = std::fmod(x, lx_);
    y = std::fmod(y, ly_);
    if (x < 0.0) x += lx_;
    if (y < 0.0) y += ly_;
    double xy[2] = {x, y};
    mfem::Vector point(xy, 2);
    // A transformation of this call's own: the mesh's shared one may be in
    // use by an assembly that is asking for this point.
    mfem::IsoparametricTransformation T;
    for (int e : buckets_[static_cast<std::size_t>(bucket_y(y)) * bx_ + bucket_x(x)]) {
        const Box& box = boxes_[e];
        if (x < box.x0 || x > box.x1 || y < box.y0 || y > box.y1) continue;
        mesh_.GetElementTransformation(e, &T);
        mfem::InverseElementTransformation inverse(&T);
        inverse.SetInitialGuessType(mfem::InverseElementTransformation::ClosestPhysNode);
        inverse.SetPhysicalRelTol(1e-13);
        inverse.SetMaxIter(50);
        if (inverse.Transform(point, ip) != mfem::InverseElementTransformation::Inside) continue;
        element = e;
        return true;
    }
    return false;
}

}  // namespace rf
