#include "layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace rf {

namespace {

constexpr double PI = 3.14159265358979323846;

// An angle difference brought into (-pi, pi].
double wrap(double d) {
    d = std::fmod(d + PI, 2.0 * PI);
    if (d < 0.0) d += 2.0 * PI;
    return d - PI;
}

std::string block_name(int index) {
    std::ostringstream out;
    out << "block " << index;
    return out.str();
}

// A point of a panel at square radius s and parameter phi in [-1, 1], in the
// block's own coordinates. Panel 0 faces east, 1 north, 2 west, 3 south;
// each is the one before turned a right angle anticlockwise.
void panel_point(int side, double s, double phi, double& xi, double& eta) {
    switch (side) {
        case 0: xi = s; eta = s * phi; break;
        case 1: xi = -s * phi; eta = s; break;
        case 2: xi = -s; eta = -s * phi; break;
        default: xi = s * phi; eta = -s; break;
    }
}

// The coast's angle at a panel parameter: equiangular, the panel's centre
// facing its side and its ends at the diagonals.
double panel_angle(int side, double phi) { return side * PI / 2.0 + phi * PI / 4.0; }

// The panel, square radius and parameter of a point in block coordinates.
void decode(double xi, double eta, int& side, double& s, double& phi) {
    s = std::max(std::abs(xi), std::abs(eta));
    if (xi >= std::abs(eta)) {
        side = 0;
        phi = eta / s;
    } else if (eta >= std::abs(xi)) {
        side = 1;
        phi = -xi / s;
    } else if (-xi >= std::abs(eta)) {
        side = 2;
        phi = -eta / s;
    } else {
        side = 3;
        phi = xi / s;
    }
}

// Vertices shared by position, to a millionth of a kilometre.
class Vertices {
public:
    int get(double x, double y) {
        const auto key = std::make_pair(std::llround(x * 1e6), std::llround(y * 1e6));
        const auto found = index_.find(key);
        if (found != index_.end()) return found->second;
        const int id = static_cast<int>(coordinates_.size());
        coordinates_.push_back({x, y});
        index_.emplace(key, id);
        return id;
    }
    // The index of the vertex at (x, y), or -1.
    int find(double x, double y) const {
        const auto found = index_.find(std::make_pair(std::llround(x * 1e6), std::llround(y * 1e6)));
        return found == index_.end() ? -1 : found->second;
    }
    const std::vector<std::array<double, 2>>& coordinates() const { return coordinates_; }

private:
    std::map<std::pair<long long, long long>, int> index_;
    std::vector<std::array<double, 2>> coordinates_;
};

}  // namespace

double Coast::r(double theta) const {
    double value = radius;
    for (const Bump& bump : bumps) {
        const double d = wrap(theta - bump.angle);
        value += bump.amplitude * std::exp(-0.5 * d * d / (bump.width * bump.width));
    }
    return value;
}

double Coast::dr(double theta) const {
    double value = 0.0;
    for (const Bump& bump : bumps) {
        const double d = wrap(theta - bump.angle);
        const double w2 = bump.width * bump.width;
        value += bump.amplitude * std::exp(-0.5 * d * d / w2) * (-d / w2);
    }
    return value;
}

double Coast::d2r(double theta) const {
    double value = 0.0;
    for (const Bump& bump : bumps) {
        const double d = wrap(theta - bump.angle);
        const double w2 = bump.width * bump.width;
        value += bump.amplitude * std::exp(-0.5 * d * d / w2) * (d * d / (w2 * w2) - 1.0 / w2);
    }
    return value;
}

double Coast::curvature(double theta) const {
    const double r0 = r(theta), r1 = dr(theta), r2 = d2r(theta);
    return (r0 * r0 + 2.0 * r1 * r1 - r0 * r2) / std::pow(r0 * r0 + r1 * r1, 1.5);
}

double Coast::min_radius() const {
    double value = r(0.0);
    for (int k = 1; k < 7200; ++k) value = std::min(value, r(2.0 * PI * k / 7200.0));
    return value;
}

double Coast::max_radius() const {
    double value = r(0.0);
    for (int k = 1; k < 7200; ++k) value = std::max(value, r(2.0 * PI * k / 7200.0));
    return value;
}

void Layout::validate() const {
    auto fail = [](const std::string& what) { throw std::invalid_argument(what); };
    if (!(cell > 0.0)) fail("The design cell must have a positive size.");
    if (nx < 2 || ny < 2) fail("The design grid needs at least two cells each way.");
    if (geometry_order < 1) fail("The geometry order must be at least one.");
    if (!(min_quality > 0.0 && min_quality < 1.0)) fail("min_quality must lie in (0, 1).");
    for (int row : land_rows)
        if (row < 0 || row >= ny) fail("A land row lies outside the design grid.");
    for (int column : land_columns)
        if (column < 0 || column >= nx) fail("A land column lies outside the design grid.");
    std::set<std::pair<int, int>> taken;
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        const Block& block = blocks[k];
        const std::string name = block_name(static_cast<int>(k));
        if (block.n < 2) fail(name + " needs at least two design cells a side.");
        if (block.i0 < 0 || block.j0 < 0 || block.i0 + block.n > nx || block.j0 + block.n > ny)
            fail(name + " does not fit in the design grid; blocks may not cross a seam.");
        if (block.land_layers < 1 || block.sea_layers < 1)
            fail(name + " needs at least one land layer and one sea layer.");
        if (!(block.core > 0.0 && block.core < 1.0)) fail(name + ": core must lie in (0, 1).");
        for (const Bump& bump : block.coast.bumps)
            if (!(bump.width > 0.0)) fail(name + ": every bump needs a positive width.");
        const double smallest = block.coast.min_radius();
        const double largest = block.coast.max_radius();
        const double a = 0.5 * block.n * cell;
        if (!(smallest > 0.0)) fail(name + ": the coast's radius must stay positive.");
        if (!(largest < a))
            fail(name + ": the coast reaches the edge of its block; enlarge the block "
                        "or shrink the coast.");
        for (int i = block.i0; i < block.i0 + block.n; ++i) {
            if (std::find(land_columns.begin(), land_columns.end(), i) != land_columns.end())
                fail(name + " overlaps a land column.");
            for (int j = block.j0; j < block.j0 + block.n; ++j) {
                if (std::find(land_rows.begin(), land_rows.end(), j) != land_rows.end())
                    fail(name + " overlaps a land row.");
                if (!taken.insert({i, j}).second) fail(name + " overlaps another block.");
            }
        }
    }
}

BlockGeometry block_geometry(const Layout& layout, const Block& block) {
    BlockGeometry g;
    g.a = 0.5 * block.n * layout.cell;
    g.cx = (block.i0 + 0.5 * block.n) * layout.cell;
    g.cy = (block.j0 + 0.5 * block.n) * layout.cell;
    g.b = block.core * block.coast.min_radius() / std::sqrt(2.0);
    const double layers = block.land_layers + block.sea_layers;
    g.c = g.b + (g.a - g.b) * block.land_layers / layers;
    return g;
}

int block_at(const Layout& layout, double x, double y) {
    const double tolerance = 1e-9 * layout.cell;
    for (std::size_t k = 0; k < layout.blocks.size(); ++k) {
        const BlockGeometry g = block_geometry(layout, layout.blocks[k]);
        if (std::abs(x - g.cx) <= g.a + tolerance && std::abs(y - g.cy) <= g.a + tolerance)
            return static_cast<int>(k);
    }
    return -1;
}

int block_inside(const Layout& layout, double x, double y) {
    const double margin = 1e-6 * layout.cell;
    for (std::size_t k = 0; k < layout.blocks.size(); ++k) {
        const BlockGeometry g = block_geometry(layout, layout.blocks[k]);
        if (std::abs(x - g.cx) < g.a - margin && std::abs(y - g.cy) < g.a - margin)
            return static_cast<int>(k);
    }
    return -1;
}

void map_point(const Layout& layout, const mfem::Vector& x, mfem::Vector& y) {
    y = x;
    const int k = block_at(layout, x(0), x(1));
    if (k < 0) return;
    const Block& block = layout.blocks[k];
    const BlockGeometry g = block_geometry(layout, block);
    const double xi = x(0) - g.cx, eta = x(1) - g.cy;
    int side;
    double s, phi;
    decode(xi, eta, side, s, phi);
    if (s <= g.b || s >= g.a) return;
    const double theta = panel_angle(side, phi);
    const double radius = block.coast.r(theta);
    const double coast_x = radius * std::cos(theta), coast_y = radius * std::sin(theta);
    double X, Y;
    if (s <= g.c) {
        const double t = (s - g.b) / (g.c - g.b);
        X = (1.0 - t) * (g.b / s) * xi + t * coast_x;
        Y = (1.0 - t) * (g.b / s) * eta + t * coast_y;
    } else {
        const double t = (s - g.c) / (g.a - g.c);
        X = (1.0 - t) * coast_x + t * (g.a / s) * xi;
        Y = (1.0 - t) * coast_y + t * (g.a / s) * eta;
    }
    y(0) = g.cx + X;
    y(1) = g.cy + Y;
}

double coast_curvature(const Layout& layout, double x, double y) {
    const int k = block_inside(layout, x, y);
    if (k < 0) return 0.0;
    const BlockGeometry g = block_geometry(layout, layout.blocks[k]);
    const double theta = std::atan2(y - g.cy, x - g.cx);
    return -layout.blocks[k].coast.curvature(theta);
}

Quality mesh_quality(mfem::Mesh& mesh, const Layout& layout) {
    mfem::IntegrationRules lobatto(0, mfem::Quadrature1D::GaussLobatto);
    const int order = 2 * std::max(1, layout.geometry_order);
    Quality quality;
    quality.smallest_determinant = mfem::infinity();
    mfem::Vector centre(2);
    for (int e = 0; e < mesh.GetNE(); ++e) {
        const mfem::IntegrationRule& rule = lobatto.Get(mesh.GetElementBaseGeometry(e), order);
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        double smallest = mfem::infinity(), total = 0.0;
        for (int q = 0; q < rule.GetNPoints(); ++q) {
            const mfem::IntegrationPoint& point = rule.IntPoint(q);
            T->SetIntPoint(&point);
            const double w = T->Weight();
            smallest = std::min(smallest, w);
            total += w;
        }
        const double ratio = smallest / (total / rule.GetNPoints());
        quality.smallest_determinant = std::min(quality.smallest_determinant, smallest);
        if (ratio < quality.worst_ratio) {
            quality.worst_ratio = ratio;
            quality.worst_element = e;
            mesh.GetElementCenter(e, centre);
            quality.worst_block = block_at(layout, centre(0), centre(1));
        }
    }
    // The coast: each face between sea and land inside a block, sampled and
    // compared with the block's curve in polar coordinates about its centre.
    double xy[2];
    mfem::Vector point(xy, 2);
    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0 || (mesh.GetAttribute(e1) == SEA) == (mesh.GetAttribute(e2) == SEA))
            continue;
        mfem::ElementTransformation* T = mesh.GetFaceTransformation(f);
        for (int k = 0; k <= 8; ++k) {
            mfem::IntegrationPoint ip;
            ip.Set1w(k / 8.0, 1.0);
            T->Transform(ip, point);
            const int b = block_inside(layout, xy[0], xy[1]);
            if (b < 0) continue;
            const BlockGeometry g = block_geometry(layout, layout.blocks[b]);
            const double theta = std::atan2(xy[1] - g.cy, xy[0] - g.cx);
            const double error =
                std::abs(std::hypot(xy[0] - g.cx, xy[1] - g.cy) - layout.blocks[b].coast.r(theta));
            if (error > quality.coast_error) {
                quality.coast_error = error;
                quality.coast_block = b;
            }
        }
    }
    return quality;
}

mfem::Mesh coarse_mesh(const Layout& layout) {
    layout.validate();
    const int nx = layout.nx, ny = layout.ny;
    const double h = layout.cell;
    std::vector<int> owner(static_cast<std::size_t>(nx) * ny, -1);
    for (std::size_t k = 0; k < layout.blocks.size(); ++k) {
        const Block& block = layout.blocks[k];
        for (int i = block.i0; i < block.i0 + block.n; ++i)
            for (int j = block.j0; j < block.j0 + block.n; ++j)
                owner[static_cast<std::size_t>(j) * nx + i] = static_cast<int>(k);
    }
    auto is_land_row = [&](int j) {
        return std::find(layout.land_rows.begin(), layout.land_rows.end(), j) !=
               layout.land_rows.end();
    };
    auto is_land_column = [&](int i) {
        return std::find(layout.land_columns.begin(), layout.land_columns.end(), i) !=
               layout.land_columns.end();
    };

    Vertices vertices;
    std::vector<std::array<int, 4>> quads;
    std::vector<int> attributes;

    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            if (owner[static_cast<std::size_t>(j) * nx + i] >= 0) continue;
            quads.push_back({vertices.get(i * h, j * h), vertices.get((i + 1) * h, j * h),
                             vertices.get((i + 1) * h, (j + 1) * h),
                             vertices.get(i * h, (j + 1) * h)});
            attributes.push_back(is_land_row(j) || is_land_column(i) ? LAND : SEA);
        }

    for (const Block& block : layout.blocks) {
        const BlockGeometry g = block_geometry(layout, block);
        const int n = block.n;
        auto at = [&](double xi, double eta) { return vertices.get(g.cx + xi, g.cy + eta); };
        // The core, Cartesian on [-b, b]^2.
        for (int q = 0; q < n; ++q)
            for (int p = 0; p < n; ++p) {
                auto coordinate = [&](int k) { return -g.b + 2.0 * g.b * k / n; };
                quads.push_back({at(coordinate(p), coordinate(q)), at(coordinate(p + 1), coordinate(q)),
                                 at(coordinate(p + 1), coordinate(q + 1)),
                                 at(coordinate(p), coordinate(q + 1))});
                attributes.push_back(LAND);
            }
        // The panels: land from s = b to s = c, sea from c to a.
        auto ring = [&](double inner, double outer, int layers, int attribute) {
            for (int side = 0; side < 4; ++side)
                for (int k = 0; k < layers; ++k) {
                    const double s0 = inner + (outer - inner) * k / layers;
                    const double s1 = inner + (outer - inner) * (k + 1) / layers;
                    for (int i = 0; i < n; ++i) {
                        const double phi0 = -1.0 + 2.0 * i / n, phi1 = -1.0 + 2.0 * (i + 1) / n;
                        double x[4], y[4];
                        panel_point(side, s0, phi0, x[0], y[0]);
                        panel_point(side, s1, phi0, x[1], y[1]);
                        panel_point(side, s1, phi1, x[2], y[2]);
                        panel_point(side, s0, phi1, x[3], y[3]);
                        quads.push_back({at(x[0], y[0]), at(x[1], y[1]), at(x[2], y[2]), at(x[3], y[3])});
                        attributes.push_back(attribute);
                    }
                }
        };
        ring(g.b, g.c, block.land_layers, LAND);
        ring(g.c, g.a, block.sea_layers, SEA);
    }

    if (std::find(attributes.begin(), attributes.end(), SEA) == attributes.end())
        throw std::invalid_argument("The layout has no sea: every design cell is land.");
    const auto& coordinates = vertices.coordinates();
    mfem::Mesh mesh(2, static_cast<int>(coordinates.size()), static_cast<int>(quads.size()), 0, 2);
    for (const auto& c : coordinates) mesh.AddVertex(c[0], c[1]);
    for (std::size_t e = 0; e < quads.size(); ++e)
        mesh.AddQuad(quads[e][0], quads[e][1], quads[e][2], quads[e][3], attributes[e]);
    mesh.FinalizeQuadMesh(1, 0, true);

    // The periodic identification: a vertex on the east or north edge of the
    // rectangle is its partner on the west or south edge. (MFEM's
    // CreatePeriodicVertexMapping looks only at the vertices of boundary
    // elements, which this mesh has none of.) Blocks never touch the edges, so
    // every edge vertex is a vertex of the design grid and has its partner.
    std::vector<int> identified(coordinates.size());
    const double lx = layout.length_x(), ly = layout.length_y(), near = 1e-6;
    for (std::size_t v = 0; v < coordinates.size(); ++v) {
        double x = coordinates[v][0], y = coordinates[v][1];
        if (std::abs(x - lx) < near) x = 0.0;
        if (std::abs(y - ly) < near) y = 0.0;
        const int partner = vertices.find(x, y);
        if (partner < 0) throw std::logic_error("A vertex on the rectangle's edge has no partner.");
        identified[v] = partner;
    }
    mfem::Mesh periodic = mfem::Mesh::MakePeriodic(mesh, identified);
    periodic.SetCurvature(layout.geometry_order, true, 2, mfem::Ordering::byVDIM);
    periodic.Transform([&layout](const mfem::Vector& x, mfem::Vector& y) { map_point(layout, x, y); });

    const Quality quality = mesh_quality(periodic, layout);
    if (!(quality.smallest_determinant > 0.0) || quality.worst_ratio < layout.min_quality) {
        std::ostringstream message;
        message << "The block map distorts element " << quality.worst_element;
        if (quality.worst_block >= 0) message << " in " << block_name(quality.worst_block);
        message << ": its smallest Jacobian determinant is " << quality.worst_ratio
                << " of its mean, below min_quality = " << layout.min_quality
                << ". Give the coast more room in its block, smooth its bumps, or add layers.";
        throw std::invalid_argument(message.str());
    }
    const double allowed = layout.max_coast_error >= 0.0 ? layout.max_coast_error : 0.01 * layout.cell;
    if (quality.coast_error > allowed) {
        std::ostringstream message;
        message << "The mesh's coast departs from the coast of " << block_name(quality.coast_block)
                << " by " << quality.coast_error << " km, more than the " << allowed
                << " km allowed: its bumps are too narrow for the design cells. Widen them, "
                   "or use smaller cells or more geometry order.";
        throw std::invalid_argument(message.str());
    }
    return periodic;
}

}  // namespace rf
