// The Python module mfemfields: the coastal layout and its mesh, the
// multigrid hierarchy and its domains, and shifted solves, bound with
// nanobind. Vectors cross as NumPy arrays of a domain's degrees of freedom.
#include "core/hierarchy.hpp"
#include "core/layout.hpp"
#include "core/shifted.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>
#include <stdexcept>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Input = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Array = nb::ndarray<nb::numpy, double>;

// A new NumPy array of the given shape, owning its memory, and a pointer to
// write it through.
Array owned(std::initializer_list<std::size_t> shape, double*& data) {
    std::size_t total = 1;
    for (std::size_t s : shape) total *= s;
    data = new double[total == 0 ? 1 : total];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return Array(data, shape.size(), shape.begin(), owner);
}

mfem::Vector wrap(const Input& x) {
    return mfem::Vector(const_cast<double*>(x.data()), static_cast<int>(x.shape(0)));
}

void require_size(const Input& x, int size, const char* what) {
    if (static_cast<int>(x.shape(0)) != size)
        throw std::invalid_argument(std::string(what) + " has " + std::to_string(x.shape(0)) +
                                    " entries, not the " + std::to_string(size) + " expected.");
}

// The coarse mesh, with the layout it was built from.
struct CoarseMesh {
    explicit CoarseMesh(const rf::Layout& layout) : layout(layout), mesh(rf::coarse_mesh(layout)) {}
    rf::Layout layout;
    mfem::Mesh mesh;
};

nb::tuple quality_of(CoarseMesh& self) {
    const rf::Quality q = rf::mesh_quality(self.mesh, self.layout);
    return nb::make_tuple(q.worst_ratio, q.smallest_determinant, q.worst_element, q.worst_block,
                          q.coast_error, q.coast_block);
}

// Each element's four edges, sampled at the given number of points.
Array outlines(mfem::Mesh& mesh, int samples) {
    double* out;
    Array result = owned({std::size_t(mesh.GetNE()), 4, std::size_t(samples), 2}, out);
    const double corners[5][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 0}};
    double xy[2];
    mfem::Vector point(xy, 2);
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        for (int side = 0; side < 4; ++side)
            for (int k = 0; k < samples; ++k) {
                const double t = samples > 1 ? double(k) / (samples - 1) : 0.0;
                mfem::IntegrationPoint ip;
                ip.Set2((1 - t) * corners[side][0] + t * corners[side + 1][0],
                        (1 - t) * corners[side][1] + t * corners[side + 1][1]);
                T->Transform(ip, point);
                double* at = out + (((std::size_t(e) * 4 + side) * samples + k) * 2);
                at[0] = xy[0];
                at[1] = xy[1];
            }
    }
    return result;
}

Array attributes(mfem::Mesh& mesh) {
    double* out;
    Array result = owned({std::size_t(mesh.GetNE())}, out);
    for (int e = 0; e < mesh.GetNE(); ++e) out[e] = mesh.GetAttribute(e);
    return result;
}

// The positions of a domain's degrees of freedom at a level (nodal elements).
Array dof_positions(const rf::Hierarchy& hierarchy, int level, rf::Domain domain) {
    mfem::FiniteElementSpace& space = hierarchy.space(level);
    const rf::Subset& subset = hierarchy.subset(level, domain);
    double* out;
    Array result = owned({std::size_t(subset.size()), 2}, out);
    for (int c = 0; c < 2; ++c) {
        mfem::GridFunction coordinate(&space);
        mfem::FunctionCoefficient f([c](const mfem::Vector& x) { return x(c); });
        coordinate.ProjectCoefficient(f);
        for (int k = 0; k < subset.size(); ++k) out[2 * k + c] = coordinate(subset.dofs[k]);
    }
    return result;
}

void check_level(const rf::Hierarchy& h, int level) {
    if (level < 0 || level >= h.levels())
        throw std::invalid_argument("The level must lie in [0, " + std::to_string(h.levels()) + ").");
}

rf::SolveSettings settings_of(const std::string& method, double rtol, int max_iterations,
                              int smoother_order) {
    rf::SolveSettings s;
    s.method = method;
    s.rtol = rtol;
    s.max_iterations = max_iterations;
    s.smoother_order = smoother_order;
    return s;
}

}  // namespace

NB_MODULE(mfemfields, m) {
    m.doc() = "MFEM's coastal mesh, multigrid hierarchy and shifted solves for the random_fields app.";

    nb::enum_<rf::Domain>(m, "Domain")
        .value("SEA", rf::Domain::Sea)
        .value("SEA_INTERIOR", rf::Domain::SeaInterior)
        .value("TORUS", rf::Domain::Torus);

    // The layout's pieces are values: built whole by their constructors and
    // read back as copies, so that nothing in Python holds a view into a C++
    // vector that a later assignment could free.
    nb::class_<rf::Bump>(m, "Bump")
        .def("__init__",
             [](rf::Bump* self, double amplitude, double angle, double width) {
                 new (self) rf::Bump{amplitude, angle, width};
             },
             "amplitude"_a, "angle"_a, "width"_a)
        .def_prop_ro("amplitude", [](const rf::Bump& b) { return b.amplitude; })
        .def_prop_ro("angle", [](const rf::Bump& b) { return b.angle; })
        .def_prop_ro("width", [](const rf::Bump& b) { return b.width; });

    nb::class_<rf::Coast>(m, "Coast")
        .def("__init__",
             [](rf::Coast* self, double radius, const std::vector<rf::Bump>& bumps) {
                 new (self) rf::Coast{radius, bumps};
             },
             "radius"_a, "bumps"_a = std::vector<rf::Bump>())
        .def_prop_ro("radius", [](const rf::Coast& c) { return c.radius; })
        .def_prop_ro("bumps", [](const rf::Coast& c) { return c.bumps; })
        .def("r", &rf::Coast::r, "theta"_a)
        .def("curvature", &rf::Coast::curvature, "theta"_a)
        .def("min_radius", &rf::Coast::min_radius)
        .def("max_radius", &rf::Coast::max_radius);

    nb::class_<rf::Block>(m, "Block")
        .def("__init__",
             [](rf::Block* self, int i0, int j0, int n, const rf::Coast& coast, int land_layers,
                int sea_layers, double core) {
                 new (self) rf::Block{i0, j0, n, land_layers, sea_layers, core, coast};
             },
             "i0"_a, "j0"_a, "n"_a, "coast"_a, "land_layers"_a = 2, "sea_layers"_a = 3,
             "core"_a = 0.5)
        .def_prop_ro("i0", [](const rf::Block& b) { return b.i0; })
        .def_prop_ro("j0", [](const rf::Block& b) { return b.j0; })
        .def_prop_ro("n", [](const rf::Block& b) { return b.n; })
        .def_prop_ro("land_layers", [](const rf::Block& b) { return b.land_layers; })
        .def_prop_ro("sea_layers", [](const rf::Block& b) { return b.sea_layers; })
        .def_prop_ro("core", [](const rf::Block& b) { return b.core; })
        .def_prop_ro("coast", [](const rf::Block& b) { return b.coast; });

    nb::class_<rf::Layout>(m, "Layout")
        .def("__init__",
             [](rf::Layout* self, double cell, int nx, int ny, const std::vector<int>& land_rows,
                const std::vector<int>& land_columns, const std::vector<rf::Block>& blocks,
                int geometry_order, double min_quality, double max_coast_error) {
                 rf::Layout layout;
                 layout.cell = cell;
                 layout.nx = nx;
                 layout.ny = ny;
                 layout.land_rows = land_rows;
                 layout.land_columns = land_columns;
                 layout.blocks = blocks;
                 layout.geometry_order = geometry_order;
                 layout.min_quality = min_quality;
                 layout.max_coast_error = max_coast_error;
                 layout.validate();
                 new (self) rf::Layout(std::move(layout));
             },
             "cell"_a = 100.0, "nx"_a = 32, "ny"_a = 20, "land_rows"_a = std::vector<int>(),
             "land_columns"_a = std::vector<int>(), "blocks"_a = std::vector<rf::Block>(),
             "geometry_order"_a = 3, "min_quality"_a = 0.05, "max_coast_error"_a = -1.0)
        .def_prop_ro("cell", [](const rf::Layout& l) { return l.cell; })
        .def_prop_ro("nx", [](const rf::Layout& l) { return l.nx; })
        .def_prop_ro("ny", [](const rf::Layout& l) { return l.ny; })
        .def_prop_ro("land_rows", [](const rf::Layout& l) { return l.land_rows; })
        .def_prop_ro("land_columns", [](const rf::Layout& l) { return l.land_columns; })
        .def_prop_ro("blocks", [](const rf::Layout& l) { return l.blocks; })
        .def_prop_ro("geometry_order", [](const rf::Layout& l) { return l.geometry_order; })
        .def_prop_ro("min_quality", [](const rf::Layout& l) { return l.min_quality; })
        .def_prop_ro("max_coast_error", [](const rf::Layout& l) { return l.max_coast_error; })
        .def_prop_ro("length_x", &rf::Layout::length_x)
        .def_prop_ro("length_y", &rf::Layout::length_y)
        .def("coast_curvature",
             [](const rf::Layout& self, double x, double y) { return rf::coast_curvature(self, x, y); },
             "x"_a, "y"_a);

    nb::class_<CoarseMesh>(m, "CoarseMesh")
        .def(nb::init<const rf::Layout&>(), "layout"_a)
        .def_prop_ro("elements", [](CoarseMesh& self) { return self.mesh.GetNE(); })
        .def("quality", &quality_of,
             "(worst ratio, smallest determinant, worst element, its block or -1, the largest "
             "distance between the mesh's coast and its curve, and that block).")
        .def("outlines", [](CoarseMesh& self, int samples) { return outlines(self.mesh, samples); },
             "samples"_a = 9)
        .def("attributes", [](CoarseMesh& self) { return attributes(self.mesh); });

    nb::class_<rf::Hierarchy>(m, "Hierarchy")
        .def("__init__",
             [](rf::Hierarchy* self, const CoarseMesh& coarse, int refinements, int order) {
                 new (self) rf::Hierarchy(coarse.mesh, coarse.layout, refinements, order);
             },
             "coarse"_a, "refinements"_a, "order"_a)
        .def_prop_ro("layout", [](const rf::Hierarchy& self) { return self.layout(); })
        .def_prop_ro("levels", &rf::Hierarchy::levels)
        .def_prop_ro("order", &rf::Hierarchy::order)
        .def("size",
             [](const rf::Hierarchy& self, int level, rf::Domain domain) {
                 check_level(self, level);
                 return self.subset(level, domain).size();
             },
             "level"_a, "domain"_a)
        .def("coast_faces",
             [](const rf::Hierarchy& self, int level) {
                 check_level(self, level);
                 return static_cast<int>(self.coast(level).size());
             },
             "level"_a)
        .def("elements",
             [](const rf::Hierarchy& self, int level) {
                 check_level(self, level);
                 return self.mesh(level).GetNE();
             },
             "level"_a)
        .def("outlines",
             [](const rf::Hierarchy& self, int level, int samples) {
                 check_level(self, level);
                 return outlines(self.mesh(level), samples);
             },
             "level"_a, "samples"_a = 5)
        .def("dof_positions",
             [](const rf::Hierarchy& self, int level, rf::Domain domain) {
                 check_level(self, level);
                 return dof_positions(self, level, domain);
             },
             "level"_a, "domain"_a);

    // Setup holds the GIL: assembly uses each mesh's shared transformation
    // objects, so two families on one hierarchy must not be built at once.
    // Only the solves release it.
    nb::class_<rf::OperatorFamily>(m, "OperatorFamily")
        .def("__init__",
             [](rf::OperatorFamily* self, const rf::Hierarchy& hierarchy, rf::Domain domain,
                double length, bool robin, double robin_constant) {
                 rf::Coefficients c;
                 c.length = length;
                 c.robin = robin;
                 c.robin_constant = robin_constant;
                 new (self) rf::OperatorFamily(hierarchy, domain, c);
             },
             "hierarchy"_a, "domain"_a, "length"_a, "robin"_a = false, "robin_constant"_a = 0.7,
             nb::keep_alive<1, 2>())
        .def_prop_ro("size", [](const rf::OperatorFamily& self) { return self.size(self.levels() - 1); })
        .def("mass",
             [](const rf::OperatorFamily& self, const Input& x) {
                 const int n = self.size(self.levels() - 1);
                 require_size(x, n, "The vector");
                 double* out;
                 Array result = owned({std::size_t(n)}, out);
                 mfem::Vector y(out, n);
                 self.mass(self.levels() - 1).Mult(wrap(x), y);
                 return result;
             },
             "x"_a, "The mass matrix on the finest level times x.")
        .def("stiffness",
             [](const rf::OperatorFamily& self, const Input& x) {
                 const int n = self.size(self.levels() - 1);
                 require_size(x, n, "The vector");
                 double* out;
                 Array result = owned({std::size_t(n)}, out);
                 mfem::Vector y(out, n);
                 self.stiffness(self.levels() - 1).Mult(wrap(x), y);
                 return result;
             },
             "x"_a, "K + R on the finest level times x.");

    nb::class_<rf::ShiftedSolver>(m, "ShiftedSolver")
        .def("__init__",
             [](rf::ShiftedSolver* self, const rf::OperatorFamily& family, double shift,
                const std::string& method, double rtol, int max_iterations, int smoother_order) {
                 new (self) rf::ShiftedSolver(family, shift,
                                              settings_of(method, rtol, max_iterations, smoother_order));
             },
             "family"_a, "shift"_a, "method"_a = "multigrid", "rtol"_a = 1e-12,
             "max_iterations"_a = 2000, "smoother_order"_a = 2, nb::keep_alive<1, 2>())
        .def("solve",
             [](rf::ShiftedSolver& self, const Input& b) {
                 const int n = self.size();
                 require_size(b, n, "The load");
                 double* out;
                 Array result = owned({std::size_t(n)}, out);
                 mfem::Vector x(out, n);
                 rf::SolveReport report;
                 {
                     nb::gil_scoped_release release;
                     report = self.solve(wrap(b), x);
                 }
                 return nb::make_tuple(result, report.iterations, report.relative_residual);
             },
             "b"_a, "(x, iterations, relative residual) for (1 + shift) M + K + R x = b.");

    nb::class_<rf::ShiftedSum>(m, "ShiftedSum")
        .def("__init__",
             [](rf::ShiftedSum* self, const rf::OperatorFamily& family, const std::vector<double>& shifts,
                const std::vector<double>& weights, const std::string& method, double rtol,
                int max_iterations, int smoother_order) {
                 new (self) rf::ShiftedSum(family, shifts, weights,
                                           settings_of(method, rtol, max_iterations, smoother_order));
             },
             "family"_a, "shifts"_a, "weights"_a, "method"_a = "multigrid", "rtol"_a = 1e-12,
             "max_iterations"_a = 2000, "smoother_order"_a = 2, nb::keep_alive<1, 2>())
        .def("apply",
             [](rf::ShiftedSum& self, const Input& b, int threads) {
                 const int n = self.size();
                 require_size(b, n, "The load");
                 double* out;
                 Array result = owned({std::size_t(n)}, out);
                 mfem::Vector y(out, n);
                 {
                     nb::gil_scoped_release release;
                     self.apply(wrap(b), y, threads);
                 }
                 return result;
             },
             "b"_a, "threads"_a, "sum_k w_k A_k^{-1} b, the solves on threads.")
        .def("iterations", [](const rf::ShiftedSum& self) {
            std::vector<int> counts;
            for (const auto& r : self.reports()) counts.push_back(r.iterations);
            return counts;
        });

    m.def("default_threads", &rf::default_threads);
    m.def("raise_mfem_error", []() { MFEM_VERIFY(false, "an error raised inside MFEM"); },
          "Raise MFEM's own error, to check that it arrives as a Python exception.");
}
