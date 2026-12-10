// The coastal domain: a rectangle periodic in both directions, on a grid of
// square design cells, with land rows or columns along the seams and
// continents built block by block in the manner of a cubed sphere.
#pragma once

#include "mfem.hpp"

#include <string>
#include <vector>

namespace rf {

// Element attributes.
constexpr int SEA = 1;
constexpr int LAND = 2;

// A Gaussian bump in a coast's radius: amplitude in km (negative for a bay),
// the angle of its centre and its angular width, in radians.
struct Bump {
    double amplitude = 0.0;
    double angle = 0.0;
    double width = 0.3;
};

// A star-shaped coast about its block's centre: r(theta) is the radius plus
// the bumps.
struct Coast {
    double radius = 100.0;
    std::vector<Bump> bumps;

    double r(double theta) const;
    double dr(double theta) const;
    double d2r(double theta) const;
    // The curvature of the curve r(theta), positive for a circle: 1 / radius.
    double curvature(double theta) const;
    double min_radius() const;
    double max_radius() const;
};

// A continent or an island: a square block of n by n design cells whose
// lower-left cell is (i0, j0). Inside it, a land core, four land panels and
// four sea panels, the panels meeting along the block's diagonals; the
// panels' common edge is the coast.
struct Block {
    int i0 = 0;
    int j0 = 0;
    int n = 4;
    int land_layers = 2;
    int sea_layers = 3;
    // The land core's half-width as a fraction of the largest it may be, the
    // coast's smallest radius over the square root of two.
    double core = 0.5;
    Coast coast;
};

struct Layout {
    double cell = 100.0;
    int nx = 32;
    int ny = 20;
    std::vector<int> land_rows;
    std::vector<int> land_columns;
    std::vector<Block> blocks;
    int geometry_order = 3;
    // The guard: the smallest ratio of an element's Jacobian determinant to
    // its mean that is accepted, over Gauss-Lobatto points.
    double min_quality = 0.05;
    // The largest distance, in km, accepted between the mesh's coast and the
    // coast it is built to follow; a negative value means a hundredth of a
    // design cell.
    double max_coast_error = -1.0;

    double length_x() const { return nx * cell; }
    double length_y() const { return ny * cell; }
    // Raises std::invalid_argument naming what is wrong.
    void validate() const;
};

// Where a block sits and its reference levels: the core's half-width b, the
// coast's reference level c and the block's half-width a.
struct BlockGeometry {
    double cx = 0.0, cy = 0.0, a = 0.0, b = 0.0, c = 0.0;
};
BlockGeometry block_geometry(const Layout& layout, const Block& block);

// The index of the block whose closed square contains (x, y), or -1.
int block_at(const Layout& layout, double x, double y);

// The index of the block whose square contains (x, y) strictly inside, away
// from its edges, or -1: a point on a block's edge, such as a straight coast
// the block touches, belongs to no block's curve.
int block_inside(const Layout& layout, double x, double y);

// The block map: a point of the straight-sided mesh to its place.
void map_point(const Layout& layout, const mfem::Vector& x, mfem::Vector& y);

// The curvature of the coast nearest a point on it, as seen from the sea:
// negative where the sea wraps round land, zero on a straight coast.
double coast_curvature(const Layout& layout, double x, double y);

struct Quality {
    double worst_ratio = 1.0;
    double smallest_determinant = 0.0;
    int worst_element = -1;
    int worst_block = -1;
    // The largest distance between the mesh's coast and the coast it follows,
    // and the block where it is largest.
    double coast_error = 0.0;
    int coast_block = -1;
};

// The worst ratio of an element's Jacobian determinant at Gauss-Lobatto
// points to its mean, over the mesh.
Quality mesh_quality(mfem::Mesh& mesh, const Layout& layout);

// The coarse mesh: periodic in x and y, sea and land attributes, curved to
// the layout's geometry order. Raises std::invalid_argument if the guard
// refuses it.
mfem::Mesh coarse_mesh(const Layout& layout);

}  // namespace rf
