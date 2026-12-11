// The shallow-water model's part of the module mfemfields. DG states cross as
// NumPy arrays of the DG space's unknowns, three components ordered by nodes;
// continuous fields as arrays of the sea's degrees of freedom. Runs and
// projections release the GIL and take an evaluator of their own, so that
// threads may run them at once.
#include "bind.hpp"

#include "../arrays.hpp"
#include "shallow.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <optional>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using bind::Array;
using bind::copied;
using bind::Input;
using bind::require_size;
using bind::wrap;

// The wind tabulated for an evaluator, or none when neither component is given.
std::optional<std::vector<double>> wind_of(sw::Evaluator& evaluator,
                                           const std::optional<Input>& wind_x,
                                           const std::optional<Input>& wind_y) {
    if (!wind_x && !wind_y) return std::nullopt;
    if (!wind_x || !wind_y) throw std::invalid_argument("The wind needs both components.");
    return evaluator.wind_table(wrap(*wind_x), wrap(*wind_y));
}

}  // namespace

void bind_water(nb::module_& m) {
    nb::class_<sw::ShallowWater>(m, "ShallowWater")
        .def(
            "__init__",
            [](sw::ShallowWater* self, const rf::Hierarchy& hierarchy, const Input& psi,
               double gravity, double coriolis, double friction, double density, double deep,
               double coast, int offset) {
                sw::Physics physics;
                physics.gravity = gravity;
                physics.coriolis = coriolis;
                physics.friction = friction;
                physics.density = density;
                physics.deep = deep;
                physics.coast = coast;
                new (self) sw::ShallowWater(hierarchy, wrap(psi), physics, offset);
            },
            "hierarchy"_a, "psi"_a, "gravity"_a = 9.81, "coriolis"_a = 1.0e-4,
            "friction"_a = 1.0 / 259200.0, "density"_a = 1025.0, "deep"_a = 200.0,
            "coast"_a = 25.0, "offset"_a = 3, nb::keep_alive<1, 2>(),
            "Shallow water on the hierarchy's finest mesh, the coast potential psi on the sea's "
            "degrees of freedom; the quadrature of order 2p + offset.")
        .def_prop_ro("size", &sw::ShallowWater::size, "The DG state's unknowns.")
        .def_prop_ro("sea_size", &sw::ShallowWater::sea_size,
                     "The sea's continuous degrees of freedom.")
        .def_prop_ro("sea_elements", &sw::ShallowWater::sea_elements)
        .def_prop_ro("coast_faces", &sw::ShallowWater::coast_faces)
        .def_prop_ro("smallest_length", &sw::ShallowWater::smallest_length,
                     "The smallest length across a sea element, km.")
        .def_prop_ro("largest_depth", &sw::ShallowWater::largest_depth,
                     "The largest depth at rest, m.")
        .def(
            "copy_in",
            [](const sw::ShallowWater& self, const Input& eta, const Input& qx, const Input& qy) {
                mfem::Vector u;
                self.copy_in(wrap(eta), wrap(qx), wrap(qy), u);
                return copied(u);
            },
            "eta"_a, "qx"_a, "qy"_a, "The DG state of continuous fields, exactly.")
        .def(
            "project",
            [](const sw::ShallowWater& self, const Input& u) {
                require_size(u, self.size(), "The state");
                mfem::Vector fields[3];
                {
                    nb::gil_scoped_release release;
                    sw::ShallowWater::Lease evaluator(self);
                    for (int c = 0; c < 3; ++c) evaluator->project(wrap(u), c, fields[c]);
                }
                return nb::make_tuple(copied(fields[0]), copied(fields[1]), copied(fields[2]));
            },
            "u"_a, "The L2 projections of the three components onto the continuous sea space.")
        .def(
            "residual",
            [](const sw::ShallowWater& self, const Input& u, bool sources,
               const std::optional<Input>& wind_x, const std::optional<Input>& wind_y) {
                require_size(u, self.size(), "The state");
                sw::ShallowWater::Lease evaluator(self);
                const auto wind = wind_of(*evaluator, wind_x, wind_y);
                mfem::Vector r;
                evaluator->residual(wrap(u), wind ? &*wind : nullptr, sources, r);
                return copied(r);
            },
            "u"_a, "sources"_a = true, "wind_x"_a = nb::none(), "wind_y"_a = nb::none(),
            "M du/dt: the flux, the walls and, if asked, the sources.")
        .def(
            "rate",
            [](const sw::ShallowWater& self, const Input& u, const std::optional<Input>& wind_x,
               const std::optional<Input>& wind_y) {
                require_size(u, self.size(), "The state");
                sw::ShallowWater::Lease evaluator(self);
                const auto wind = wind_of(*evaluator, wind_x, wind_y);
                mfem::Vector dudt;
                evaluator->rate(wrap(u), wind ? &*wind : nullptr, dudt);
                return copied(dudt);
            },
            "u"_a, "wind_x"_a = nb::none(), "wind_y"_a = nb::none(), "du/dt.")
        .def(
            "gradient",
            [](const sw::ShallowWater& self, const Input& u, bool sources) {
                require_size(u, self.size(), "The state");
                sw::ShallowWater::Lease evaluator(self);
                return bind::csr(*evaluator->gradient(wrap(u), sources));
            },
            "u"_a, "sources"_a = true,
            "The derivative of the residual with respect to the state, as CSR arrays.")
        .def(
            "run",
            [](const sw::ShallowWater& self, const Input& u, int steps, double dt,
               const std::optional<Input>& wind_x, const std::optional<Input>& wind_y) {
                require_size(u, self.size(), "The state");
                // A copy: wrap shares the array's memory, and a run writes its
                // state. Assigned from a named vector, so that it is copied and
                // not moved.
                const mfem::Vector given = wrap(u);
                mfem::Vector state(self.size());
                state = given;
                {
                    nb::gil_scoped_release release;
                    sw::ShallowWater::Lease evaluator(self);
                    const auto wind = wind_of(*evaluator, wind_x, wind_y);
                    evaluator->run(state, wind ? &*wind : nullptr, steps, dt);
                }
                return copied(state);
            },
            "u"_a, "steps"_a, "dt"_a, "wind_x"_a = nb::none(), "wind_y"_a = nb::none(),
            "The state after the given steps of length dt (s), the wind (Pa) held.")
        .def(
            "mass", [](const sw::ShallowWater& self, const Input& u) { return self.mass(wrap(u)); },
            "u"_a, "The integral of eta over the sea, m^3.")
        .def(
            "energy",
            [](const sw::ShallowWater& self, const Input& u) { return self.energy(wrap(u)); },
            "u"_a, "The integral of g eta^2/2 + |q|^2/(2h) over the sea, m^5/s^2.")
        .def(
            "reference_residual",
            [](const sw::ShallowWater& self, const Input& u) {
                require_size(u, self.size(), "The state");
                mfem::Vector r;
                self.reference_residual(wrap(u), r);
                return copied(r);
            },
            "u"_a, "The flux's residual by MFEM's own nonlinear form, on a map of sea alone.")
        .def(
            "reference_gradient",
            [](const sw::ShallowWater& self, const Input& u, bool mfem_rusanov) {
                require_size(u, self.size(), "The state");
                return bind::csr(*self.reference_gradient(wrap(u), mfem_rusanov));
            },
            "u"_a, "mfem_rusanov"_a = false,
            "The flux's derivative by MFEM's own nonlinear form, with this module's Rusanov "
            "flux or MFEM's.");
}
