// The Python module mfemfields: the coastal layout and its mesh, the
// multigrid hierarchy and its domains, shifted solves, the Sobolev spaces of
// a domain and their vectors, Matern priors and point evaluation, and the
// shallow-water model (water/bind.cpp), bound with nanobind. Arrays cross as
// NumPy arrays of a domain's degrees of freedom; a
// space's vectors are opaque Field objects that only the space reads.
#include "core/coast.hpp"
#include "core/fields.hpp"
#include "core/hierarchy.hpp"
#include "core/layout.hpp"
#include "core/points.hpp"
#include "core/prior.hpp"
#include "core/shifted.hpp"
#include "arrays.hpp"
#include "water/bind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using bind::Array;
using bind::copied;
using bind::csr;
using bind::Input;
using bind::owned;
using bind::require_size;
using bind::wrap;

// A field's values and load, computed where a solve is needed without the
// GIL, on a copy of what the field holds, and kept in the field with the GIL
// held again: the solves of several threads overlap, and a field is changed
// only while the GIL is held, as Python's own objects are. Where another
// thread wrote to the field during the solve (its generation moved on), the
// solve is done again from what the field now holds, so that a call is as if
// it ran at one moment.
mfem::Vector values_of(rf::SobolevSpace& space, rf::Field& x) {
    for (;;) {
        space.check(x);
        if (x.has_values) return x.values;
        const std::uint64_t generation = x.generation;
        const mfem::Vector load(x.load);
        mfem::Vector values;
        {
            nb::gil_scoped_release release;
            space.riesz(load, values);
        }
        if (x.generation != generation) continue;
        if (!x.has_values) {
            x.values = values;
            x.has_values = true;
        }
        return x.values;
    }
}

// As the space's own load: kept in the field only when the space is lazy.
mfem::Vector load_of(rf::SobolevSpace& space, rf::Field& x) {
    for (;;) {
        space.check(x);
        if (x.has_load) return x.load;
        const std::uint64_t generation = x.generation;
        const mfem::Vector values(x.values);
        mfem::Vector load;
        {
            nb::gil_scoped_release release;
            space.gram(values, load);
        }
        if (x.generation != generation) continue;
        if (space.lazy() && !x.has_load) {
            x.load = load;
            x.has_load = true;
        }
        return load;
    }
}

// The space's inner product, by the same cases, its solves without the GIL.
double inner_of(rf::SobolevSpace& space, rf::Field& x, rf::Field& y) {
    space.check(x);
    space.check(y);
    if (space.lazy()) {
        if (x.has_load && y.has_values) return x.load * y.values;
        if (x.has_values && y.has_load) return x.values * y.load;
        if (x.has_load && y.has_load) return x.load * values_of(space, y);
    }
    const mfem::Vector u = values_of(space, x);
    return u * load_of(space, y);
}

// The space's axpy, by the same cases, its solves without the GIL.
// The sum is added with the GIL held, to y as it is then: where a solve for
// y's values let another write to y in, it is done again.
void axpy_of(rf::SobolevSpace& space, double a, rf::Field& x, rf::Field& y) {
    for (;;) {
        space.check(x);
        space.check(y);
        if (space.lazy() && x.has_load && y.has_load) {
            y.load.Add(a, x.load);
            y.has_values = false;
            ++y.generation;
            return;
        }
        const mfem::Vector u = values_of(space, x);
        const std::uint64_t generation = y.generation;
        values_of(space, y);
        if (y.generation != generation) continue;
        y.values.Add(a, u);
        y.has_load = false;
        ++y.generation;
        return;
    }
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
    m.doc() = "MFEM's coastal mesh, multigrid hierarchy and shifted solves for the mini-apps on the coastal sea.";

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
        .def("dofs",
             [](const rf::Hierarchy& self, int level, rf::Domain domain) {
                 check_level(self, level);
                 return self.subset(level, domain).dofs;
             },
             "level"_a, "domain"_a, "The full indices of a domain's degrees of freedom, sorted.")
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
                double length, bool robin, double robin_constant,
                std::optional<std::tuple<double, double, double>> tensor,
                const rf::CoastTensor* coast_tensor) {
                 rf::Coefficients c;
                 c.length = length;
                 c.robin = robin;
                 c.robin_constant = robin_constant;
                 if (tensor) {
                     const auto [xx, xy, yy] = *tensor;
                     if (!(std::isfinite(xx) && std::isfinite(xy) && std::isfinite(yy) && xx > 0.0 &&
                           yy > 0.0 && xx * yy - xy * xy > 0.0))
                         throw std::invalid_argument("The tensor must be finite and positive definite.");
                     c.tensor = [xx, xy, yy](double, double, double* t) {
                         t[0] = xx;
                         t[1] = xy;
                         t[2] = yy;
                     };
                 }
                 if (coast_tensor) {
                     if (tensor) throw std::invalid_argument("Give a tensor or a coast tensor, not both.");
                     c.tensor = [coast_tensor](double x, double y, double* t) {
                         coast_tensor->tensor(x, y, t);
                     };
                 }
                 new (self) rf::OperatorFamily(hierarchy, domain, c);
             },
             "hierarchy"_a, "domain"_a, "length"_a, "robin"_a = false, "robin_constant"_a = 0.7,
             "tensor"_a = nb::none(), "coast_tensor"_a = nb::none(), nb::keep_alive<1, 2>())
        .def("matrices",
             [](const rf::OperatorFamily& self) {
                 const int fine = self.levels() - 1;
                 return nb::make_tuple(csr(self.mass(fine)), csr(self.stiffness(fine)));
             },
             "((indptr, indices, data) of M, the same of K + R) on the finest level.")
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


    nb::class_<rf::Rational>(m, "Rational")
        .def("__init__",
             [](rf::Rational* self, double constant, const std::vector<double>& weights,
                const std::vector<double>& shifts) {
                 if (weights.size() != shifts.size())
                     throw std::invalid_argument("A rational function needs one shift per weight.");
                 new (self) rf::Rational{constant, weights, shifts};
             },
             "constant"_a, "weights"_a = std::vector<double>(), "shifts"_a = std::vector<double>())
        .def_prop_ro("constant", [](const rf::Rational& r) { return r.constant; })
        .def_prop_ro("weights", [](const rf::Rational& r) { return r.weights; })
        .def_prop_ro("shifts", [](const rf::Rational& r) { return r.shifts; });

    nb::class_<rf::PowerOperator>(m, "PowerOperator")
        .def("__init__",
             [](rf::PowerOperator* self, const rf::OperatorFamily& family, int power,
                const rf::Rational& rational, double rtol) {
                 new (self) rf::PowerOperator(family, power, rational,
                                              settings_of("multigrid", rtol, 2000, 2), nullptr);
             },
             "family"_a, "power"_a, "rational"_a, "rtol"_a = 1e-12, nb::keep_alive<1, 2>())
        .def("set_threads", &rf::PowerOperator::set_threads, "threads"_a)
        .def_prop_ro("terms", &rf::PowerOperator::terms)
        .def("apply_values",
             [](const rf::PowerOperator& self, const Input& u) {
                 // A copy, made with the GIL held: the caller's array may
                 // change once it is released.
                 const mfem::Vector view = wrap(u);
                 const mfem::Vector values(view);
                 mfem::Vector out;
                 {
                     nb::gil_scoped_release release;
                     self.apply_values(values, out);
                 }
                 return copied(out);
             },
             "values"_a, "r(A) A^{-power} applied to a function's values.");

    nb::class_<rf::Field>(m, "Field")
        .def_prop_ro("has_values", [](const rf::Field& f) { return f.has_values; })
        .def_prop_ro("has_load", [](const rf::Field& f) { return f.has_load; });

    nb::class_<rf::SobolevSpace>(m, "SobolevSpace")
        .def("__init__",
             [](rf::SobolevSpace* self, const rf::OperatorFamily& family, double order,
                const rf::Rational& gram, const rf::Rational& riesz, const rf::Rational& noise,
                double rtol, bool lazy) {
                 new (self) rf::SobolevSpace(family, order, gram, riesz, noise,
                                             settings_of("multigrid", rtol, 2000, 2), lazy);
             },
             "family"_a, "order"_a, "gram"_a, "riesz"_a, "noise"_a, "rtol"_a = 1e-12,
             "lazy"_a = true, nb::keep_alive<1, 2>())
        .def_prop_ro("dim", &rf::SobolevSpace::dim)
        .def_prop_ro("order", &rf::SobolevSpace::order)
        .def_prop_ro("lazy", &rf::SobolevSpace::lazy)
        .def("set_threads", &rf::SobolevSpace::set_threads, "threads"_a)
        .def("zero", &rf::SobolevSpace::zero)
        .def("copy",
             [](const rf::SobolevSpace& self, const rf::Field& x) {
                 self.check(x);
                 return rf::Field(x);
             },
             "x"_a)
        .def("from_values",
             [](const rf::SobolevSpace& self, const Input& v) {
                 return self.from_values(mfem::Vector(wrap(v)));
             },
             "values"_a)
        .def("from_load",
             [](rf::SobolevSpace& self, const Input& b) { return self.from_load(mfem::Vector(wrap(b))); },
             "load"_a)
        .def("values", [](rf::SobolevSpace& self, rf::Field& x) { return copied(values_of(self, x)); },
             "x"_a)
        .def("load", [](rf::SobolevSpace& self, rf::Field& x) { return copied(load_of(self, x)); },
             "x"_a)
        .def("inner", &inner_of, "x"_a, "y"_a)
        .def("axpy", &axpy_of, "a"_a, "x"_a, "y"_a)
        .def("scale", &rf::SobolevSpace::scale, "a"_a, "x"_a)
        .def("white_noise",
             [](const rf::SobolevSpace& self, std::uint64_t seed) {
                 nb::gil_scoped_release release;
                 return self.white_noise(seed);
             },
             "seed"_a)
        .def("random", &rf::SobolevSpace::random, "seed"_a)
        .def("noise_load", [](const rf::SobolevSpace& self, std::uint64_t seed) {
            return copied(self.noise_load(seed));
        }, "seed"_a);

    nb::class_<rf::MaternPrior>(m, "MaternPrior")
        .def("__init__",
             [](rf::MaternPrior* self, rf::SobolevSpace& space, rf::SobolevSpace& white,
                const rf::OperatorFamily& family, double eta, int covariance_power,
                const rf::Rational& covariance_rational, int factor_power,
                const rf::Rational& factor_rational, double rtol, const rf::CoastTensor* weight) {
                 std::function<double(double, double)> w;
                 if (weight) w = [weight](double x, double y) { return weight->weight(x, y); };
                 new (self) rf::MaternPrior(space, white, family, eta, covariance_power,
                                            covariance_rational, factor_power, factor_rational,
                                            settings_of("multigrid", rtol, 2000, 2), w);
             },
             "space"_a, "white"_a, "family"_a, "eta"_a, "covariance_power"_a,
             "covariance_rational"_a, "factor_power"_a, "factor_rational"_a, "rtol"_a = 1e-12,
             "weight"_a = nb::none(), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
             nb::keep_alive<1, 4>())
        .def_prop_ro("weighted", &rf::MaternPrior::weighted)
        .def_prop_ro("eta", &rf::MaternPrior::eta)
        .def("set_threads", &rf::MaternPrior::set_threads, "threads"_a)
        // Each reads what its argument holds with the GIL, and solves without
        // it.
        .def("covariance",
             [](const rf::MaternPrior& self, rf::Field& x) {
                 const mfem::Vector load = load_of(self.space(), x);
                 nb::gil_scoped_release release;
                 return self.covariance_of_load(load);
             },
             "x"_a)
        .def("factor",
             [](const rf::MaternPrior& self, rf::Field& w) {
                 const mfem::Vector values = values_of(self.white(), w);
                 nb::gil_scoped_release release;
                 return self.factor_of_values(values);
             },
             "w"_a)
        .def("factor_adjoint",
             [](const rf::MaternPrior& self, rf::Field& x) {
                 const mfem::Vector load = load_of(self.space(), x);
                 nb::gil_scoped_release release;
                 return self.factor_adjoint_of_load(load);
             },
             "x"_a);

    nb::class_<rf::PointSet>(m, "PointSet")
        .def("__init__",
             [](rf::PointSet* self, const rf::Hierarchy& hierarchy, rf::Domain domain,
                nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> points) {
                 std::vector<double> xy(points.data(), points.data() + 2 * points.shape(0));
                 new (self) rf::PointSet(hierarchy, domain, xy);
             },
             "hierarchy"_a, "domain"_a, "points"_a)
        .def_prop_ro("size", &rf::PointSet::size)
        .def("found",
             [](const rf::PointSet& self) {
                 double* out;
                 Array result = owned({std::size_t(self.size())}, out);
                 for (int p = 0; p < self.size(); ++p) out[p] = self.found()[p];
                 return result;
             })
        .def("evaluate",
             [](const rf::PointSet& self, const Input& u) {
                 mfem::Vector out;
                 self.evaluate(wrap(u), out);
                 return copied(out);
             },
             "values"_a, "The values at the points of the function with these dof values.")
        .def("adjoint",
             [](const rf::PointSet& self, const Input& y) {
                 mfem::Vector b;
                 self.adjoint(wrap(y), b);
                 return copied(b);
             },
             "y"_a, "The load W^T y.");

    nb::class_<rf::SeaFunction>(m, "SeaFunction")
        .def("__init__",
             [](rf::SeaFunction* self, const rf::Hierarchy& hierarchy, const Input& values) {
                 new (self) rf::SeaFunction(hierarchy, mfem::Vector(wrap(values)));
             },
             "hierarchy"_a, "values"_a, nb::keep_alive<1, 2>())
        .def("evaluate",
             [](const rf::SeaFunction& self,
                nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> points) {
                 const std::size_t n = points.shape(0);
                 double *v, *gx, *gy, *f;
                 Array value = owned({n}, v), x = owned({n}, gx), y = owned({n}, gy),
                       found = owned({n}, f);
                 for (std::size_t p = 0; p < n; ++p)
                     f[p] = self.evaluate(points.data()[2 * p], points.data()[2 * p + 1], v[p], gx[p],
                                          gy[p]);
                 return nb::make_tuple(value, x, y, found);
             },
             "points"_a, "(value, d/dx, d/dy, found) at each point.")
        .def_prop_ro("misses", &rf::SeaFunction::misses);

    nb::class_<rf::CoastTensor>(m, "CoastTensor")
        .def(nb::init<const rf::SeaFunction&, double, double, double>(), "potential"_a,
             "length"_a, "along"_a, "band"_a, nb::keep_alive<1, 2>())
        .def_prop_ro("length", &rf::CoastTensor::length)
        .def("potential_misses", &rf::CoastTensor::potential_misses,
             "Points the coast potential has been asked for and could not locate.")
        .def("tensor",
             [](const rf::CoastTensor& self,
                nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> points) {
                 const std::size_t n = points.shape(0);
                 double* out;
                 Array result = owned({n, 3}, out);
                 for (std::size_t p = 0; p < n; ++p)
                     self.tensor(points.data()[2 * p], points.data()[2 * p + 1], out + 3 * p);
                 return result;
             },
             "points"_a, "Theta's (xx, xy, yy) at each point.")
        .def("weight",
             [](const rf::CoastTensor& self,
                nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> points) {
                 const std::size_t n = points.shape(0);
                 double* out;
                 Array result = owned({n}, out);
                 for (std::size_t p = 0; p < n; ++p)
                     out[p] = self.weight(points.data()[2 * p], points.data()[2 * p + 1]);
                 return result;
             },
             "points"_a, "(det Theta)^(1/4) / l at each point.");

    m.def("solves", &rf::solves, "Conjugate-gradient solves run so far.");
    m.def("reset_solves", &rf::reset_solves);
    m.def("default_threads", &rf::default_threads);
    m.def("raise_mfem_error", []() { MFEM_VERIFY(false, "an error raised inside MFEM"); },
          "Raise MFEM's own error, to check that it arrives as a Python exception.");

    bind_water(m);
}
