// The shallow-water model's part of the module mfemfields. DG states cross as
// NumPy arrays of the DG space's unknowns, three components ordered by nodes;
// continuous fields as arrays of the sea's degrees of freedom; a wind stress
// as one array of both components on them, x before y, in Pa. Runs,
// projections and their linearizations take an evaluator of their own and
// release the GIL where MFEM allows several threads at once.
#include "bind.hpp"

#include "../arrays.hpp"
#include "shallow.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <optional>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using bind::copied;
using bind::Input;
using bind::require_size;
using bind::wrap;

// Whether MFEM may be called from several threads at once: built thread
// safe, the work space of its elements and integrators is local to a call,
// and with OpenMP its integration rules are made under a lock. (A curved
// mesh's element transformation still writes one field of the nodes'
// space, the same value from every thread.) Otherwise the GIL is kept and
// calls run one at a time.
#if defined(MFEM_THREAD_SAFE) && defined(MFEM_USE_OPENMP)
constexpr bool CONCURRENT = true;
#else
constexpr bool CONCURRENT = false;
#endif

// The GIL released for the scope, where MFEM allows it.
struct Released {
    Released() {
        if (CONCURRENT) release.emplace();
    }
    std::optional<nb::gil_scoped_release> release;
};

// A copy of an array, for a vector that a call writes: wrap shares the
// array's memory. Assigned from a named vector, so that it is copied and not
// moved.
mfem::Vector copy_of(const Input& x) {
    const mfem::Vector given = wrap(x);
    mfem::Vector out(given.Size());
    out = given;
    return out;
}

// The wind, checked, or none.
std::optional<mfem::Vector> wind_of(const sw::ShallowWater& self, const std::optional<Input>& tau) {
    if (!tau) return std::nullopt;
    require_size(*tau, 2 * self.sea_size(), "The wind stress");
    return wrap(*tau);
}

nb::tuple fields_of(const mfem::Vector fields[3]) {
    return nb::make_tuple(copied(fields[0]), copied(fields[1]), copied(fields[2]));
}

}  // namespace

void bind_water(nb::module_& m) {
    nb::exception<sw::ModelBreak>(m, "ModelBreak", PyExc_RuntimeError);
    nb::class_<sw::ShallowWater>(m, "ShallowWater")
        .def(
            "__init__",
            [](sw::ShallowWater* self, const rf::Hierarchy& hierarchy, const Input& psi,
               double gravity, double coriolis, double friction, double density, double deep,
               double coast, double wind_time, int offset) {
                sw::Physics physics;
                physics.gravity = gravity;
                physics.coriolis = coriolis;
                physics.friction = friction;
                physics.density = density;
                physics.deep = deep;
                physics.coast = coast;
                physics.wind_time = wind_time;
                new (self) sw::ShallowWater(hierarchy, wrap(psi), physics, offset);
            },
            "hierarchy"_a, "psi"_a, "gravity"_a = 9.81, "coriolis"_a = 1.0e-4,
            "friction"_a = 1.0 / 259200.0, "density"_a = 1025.0, "deep"_a = 200.0,
            "coast"_a = 25.0, "wind_time"_a = 86400.0, "offset"_a = 3, nb::keep_alive<1, 2>(),
            "Shallow water on the hierarchy's finest mesh, the coast potential psi on the sea's "
            "degrees of freedom; the quadrature of order 2p + offset.")
        .def_prop_ro_static(
            "concurrent", [](nb::handle) { return CONCURRENT; },
            "Whether runs and projections release the GIL: MFEM built thread safe with OpenMP.")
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
            "linear_matrix", [](const sw::ShallowWater& self) { return bind::csr(self.linear()); },
            "The linear option's operator, M^-1 times the residual's derivative at rest, as CSR "
            "arrays.")
        .def(
            "copy_in",
            [](const sw::ShallowWater& self, const Input& eta, const Input& qx, const Input& qy) {
                mfem::Vector u;
                self.copy_in(wrap(eta), wrap(qx), wrap(qy), u);
                return copied(u);
            },
            "eta"_a, "qx"_a, "qy"_a, "The DG state of continuous fields, exactly.")
        .def(
            "copy_in_transpose",
            [](const sw::ShallowWater& self, const Input& u) {
                mfem::Vector fields[3];
                self.copy_in_transpose(wrap(u), fields);
                return fields_of(fields);
            },
            "u"_a, "The transpose of copy_in: three arrays on the sea's degrees of freedom.")
        .def(
            "project",
            [](const sw::ShallowWater& self, const Input& u) {
                require_size(u, self.size(), "The state");
                mfem::Vector fields[3];
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    for (int c = 0; c < 3; ++c) evaluator->project(wrap(u), c, fields[c]);
                }
                return fields_of(fields);
            },
            "u"_a, "The L2 projections of the three components onto the continuous sea space.")
        .def(
            "project_transpose",
            [](const sw::ShallowWater& self, const Input& eta, const Input& qx, const Input& qy) {
                for (const Input* field : {&eta, &qx, &qy})
                    require_size(*field, self.sea_size(), "A field");
                const mfem::Vector a = wrap(eta), b = wrap(qx), c = wrap(qy);
                const mfem::Vector* fields[3] = {&a, &b, &c};
                mfem::Vector u;
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->project_transpose(fields, u);
                }
                return copied(u);
            },
            "eta"_a, "qx"_a, "qy"_a, "The transpose of the projection of the three components.")
        .def(
            "balance",
            [](const sw::ShallowWater& self, const Input& eta) {
                require_size(eta, self.sea_size(), "The height");
                mfem::Vector qx, qy;
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->balance(wrap(eta), qx, qy);
                }
                return nb::make_tuple(copied(qx), copied(qy));
            },
            "eta"_a,
            "The transport in geostrophic balance with a height, (gH/f) k x grad eta, projected.")
        .def(
            "balance_transpose",
            [](const sw::ShallowWater& self, const Input& qx, const Input& qy) {
                require_size(qx, self.sea_size(), "A transport");
                require_size(qy, self.sea_size(), "A transport");
                mfem::Vector eta;
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->balance_transpose(wrap(qx), wrap(qy), eta);
                }
                return copied(eta);
            },
            "qx"_a, "qy"_a, "The transpose of the balance.")
        .def(
            "residual",
            [](const sw::ShallowWater& self, const Input& u, bool sources, bool by_mfem) {
                require_size(u, self.size(), "The state");
                sw::ShallowWater::Lease evaluator(self);
                mfem::Vector r;
                if (by_mfem)
                    evaluator->residual_by_mfem(wrap(u), sources, r);
                else
                    evaluator->residual(wrap(u), sources, r);
                return copied(r);
            },
            "u"_a, "sources"_a = true, "by_mfem"_a = false,
            "M du/dt but the wind's: the flux, the walls and, if asked, the other sources; "
            "from the tabulated geometry, or by MFEM's integrator.")
        .def(
            "rate",
            [](const sw::ShallowWater& self, const Input& u, const std::optional<Input>& tau) {
                require_size(u, self.size(), "The state");
                const auto wind = wind_of(self, tau);
                sw::ShallowWater::Lease evaluator(self);
                mfem::Vector dudt;
                evaluator->rate(wrap(u), wind ? &*wind : nullptr, dudt);
                return copied(dudt);
            },
            "u"_a, "tau"_a = nb::none(), "du/dt.")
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
               const std::optional<Input>& tau) {
                require_size(u, self.size(), "The state");
                const auto wind = wind_of(self, tau);
                mfem::Vector state = copy_of(u);
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->run(state, wind ? &*wind : nullptr, steps, dt);
                }
                return copied(state);
            },
            "u"_a, "steps"_a, "dt"_a, "tau"_a = nb::none(),
            "The nonlinear model's state after the given steps of length dt (s), the wind (Pa at "
            "the start) decaying as exp(-t / wind_time).")
        .def(
            "tangent_run",
            [](const sw::ShallowWater& self, const Input& u, const Input& du, int steps, double dt,
               const std::optional<Input>& tau, const std::optional<Input>& dtau) {
                require_size(u, self.size(), "The state");
                require_size(du, self.size(), "The tangent");
                const auto wind = wind_of(self, tau);
                const auto dwind = wind_of(self, dtau);
                mfem::Vector state = copy_of(u), tangent = copy_of(du);
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->tangent_run(state, tangent, wind ? &*wind : nullptr,
                                           dwind ? &*dwind : nullptr, steps, dt);
                }
                return nb::make_tuple(copied(state), copied(tangent));
            },
            "u"_a, "du"_a, "steps"_a, "dt"_a, "tau"_a = nb::none(), "dtau"_a = nb::none(),
            "The state and the tangent after the given steps.")
        .def(
            "adjoint_run",
            [](const sw::ShallowWater& self, const Input& u, const Input& ubar, int steps,
               double dt, const std::optional<Input>& tau) {
                require_size(u, self.size(), "The state");
                require_size(ubar, self.size(), "The cotangent");
                const auto wind = wind_of(self, tau);
                mfem::Vector back = copy_of(ubar), taubar;
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->adjoint_run(wrap(u), wind ? &*wind : nullptr, back, taubar, steps,
                                           dt);
                }
                return nb::make_tuple(copied(back), copied(taubar));
            },
            "u"_a, "ubar"_a, "steps"_a, "dt"_a, "tau"_a = nb::none(),
            "The run's derivative transposed, at the initial state u, applied to a cotangent of "
            "its final state: the cotangents of the initial state and of the wind.")
        .def(
            "linear_run",
            [](const sw::ShallowWater& self, const Input& u, int steps, double dt,
               const std::optional<Input>& tau) {
                require_size(u, self.size(), "The state");
                const auto wind = wind_of(self, tau);
                mfem::Vector state = copy_of(u);
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->linear_run(state, wind ? &*wind : nullptr, steps, dt);
                }
                return copied(state);
            },
            "u"_a, "steps"_a, "dt"_a, "tau"_a = nb::none(),
            "The linear option's state after the given steps, the wind decaying.")
        .def(
            "linear_run_transpose",
            [](const sw::ShallowWater& self, const Input& ubar, int steps, double dt) {
                require_size(ubar, self.size(), "The cotangent");
                mfem::Vector back = copy_of(ubar), taubar;
                {
                    Released released;
                    sw::ShallowWater::Lease evaluator(self);
                    evaluator->linear_run_transpose(back, taubar, steps, dt);
                }
                return nb::make_tuple(copied(back), copied(taubar));
            },
            "ubar"_a, "steps"_a, "dt"_a,
            "The linear run's transpose: the cotangents of the initial state and of the wind.")
        .def(
            "mass",
            [](const sw::ShallowWater& self, const Input& u) {
                require_size(u, self.size(), "The state");
                return self.mass(wrap(u));
            },
            "u"_a, "The integral of eta over the sea, m^3.")
        .def(
            "energy",
            [](const sw::ShallowWater& self, const Input& u) {
                require_size(u, self.size(), "The state");
                return self.energy(wrap(u));
            },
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
