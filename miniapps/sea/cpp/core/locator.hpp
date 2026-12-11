// Points of the torus located in the finest level's elements of a domain:
// positions wrapped onto the torus, a grid of buckets over the elements'
// bounding boxes (their curved geometry sampled), and MFEM's inverse
// transformation for the reference coordinates. It uses transformation
// objects of its own, never the mesh's shared one, so that it can be asked
// for points while an assembly on the same mesh is under way.
#pragma once

#include "hierarchy.hpp"

#include "mfem.hpp"

#include <vector>

namespace rf {

class Locator {
public:
    Locator(const Hierarchy& hierarchy, Domain domain);

    // The element of the domain holding (x, y) and the reference point
    // there; false if none does.
    bool locate(double x, double y, int& element, mfem::IntegrationPoint& ip) const;
    mfem::FiniteElementSpace& space() const { return space_; }

private:
    struct Box {
        double x0, x1, y0, y1;
    };
    int bucket_x(double x) const;
    int bucket_y(double y) const;

    mfem::FiniteElementSpace& space_;
    mfem::Mesh& mesh_;
    double lx_, ly_;
    int bx_, by_;
    std::vector<Box> boxes_;
    std::vector<std::vector<int>> buckets_;
};

}  // namespace rf
