// Shallow water on the coastal sea, by discontinuous Galerkin.
//
// The state is the surface height above rest eta, in m, and the transport
// q = (hu, hv), in m^2/s, with h = H + eta the depth and H the depth at rest,
// which runs from the coast's depth at the coast to the deep sea's offshore
// as H = deep - (deep - coast) psi, psi the coast potential. The equations,
// in the pre-balanced form, on an f-plane with linear friction and a wind
// stress tau:
//
//   d eta/dt + div q = 0
//   d q/dt + div( q q^T/h + g (eta^2/2 + H eta) I ) = g eta grad H - f k x q - r q + tau/rho
//
// At rest flux and source vanish exactly. The mesh is in km and the
// equations in SI units: the flux is divided by KM so that its divergence on
// the mesh is a rate per second, and the wave speeds it reports are in km/s.
//
// The DG space is the hierarchy's finest mesh with a nodal basis at the
// Gauss-Legendre points, three components ordered by nodes; the state is the
// sea elements' unknowns, the land's left at zero. The flux terms are MFEM's
// HyperbolicFormIntegrator on the sea elements and on the faces between two
// sea elements, the periodic seam included, with this file's flux and an
// exact Rusanov numerical flux; the coasts are walls with a mirror state;
// the sources are integrated here. The residual is assembled by this file's
// own loop, since MFEM's nonlinear form takes no marker for interior faces.
#pragma once

#include "../core/hierarchy.hpp"

#include "mfem.hpp"

#include <memory>
#include <mutex>
#include <vector>

namespace sw {

// The mesh's unit in m.
constexpr double KM = 1000.0;
constexpr int EQUATIONS = 3;

struct Physics {
    double gravity = 9.81;           // m/s^2
    double coriolis = 1.0e-4;        // 1/s
    double friction = 1.0 / 259200;  // 1/s: a damping time of three days
    double density = 1025.0;         // kg/m^3
    double deep = 200.0;             // m, the depth at rest where psi = 0
    double coast = 25.0;             // m, the depth at rest at the coast, psi = 1
};

// The depth at rest at the quadrature points of every sea element (with its
// gradient, per km) and of every face that touches the sea, tabulated once.
// The flux reads it by the transformation's element or face number and the
// point's index, so it holds for MFEM's own nonlinear form too.
struct DepthTable {
    std::vector<int> element_start;  // per element, -1 off the sea
    std::vector<double> element_depth, element_dx, element_dy;
    std::vector<int> face_start;  // per face, -1 for a face that touches no sea
    std::vector<double> face_depth;

    double depth(const mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) const;
};

// The flux of the pre-balanced equations, over KM.
class ShelfFlux : public mfem::FluxFunction {
public:
    ShelfFlux(const Physics& physics, const DepthTable& depth)
        : mfem::FluxFunction(EQUATIONS, 2), physics_(physics), depth_(depth) {}

    mfem::real_t ComputeFlux(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                             mfem::DenseMatrix& flux) const override;
    mfem::real_t ComputeFluxDotN(const mfem::Vector& state, const mfem::Vector& normal,
                                 mfem::FaceElementTransformations& Tr,
                                 mfem::Vector& flux) const override;
    void ComputeFluxJacobian(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                             mfem::DenseTensor& J) const override;
    void ComputeFluxJacobianDotN(const mfem::Vector& state, const mfem::Vector& normal,
                                 mfem::ElementTransformation& Tr,
                                 mfem::DenseMatrix& JDotN) const override;

    // The normal flux and the wave speed along a normal of any length, in
    // km/s, with the speed's derivative with respect to the state, at a
    // depth at rest given.
    double normal_flux(const mfem::Vector& state, const mfem::Vector& normal, double depth,
                       mfem::Vector& flux) const;
    double speed(const mfem::Vector& state, const mfem::Vector& normal, double depth,
                 double* derivative) const;
    double depth_at(mfem::ElementTransformation& T) const {
        return depth_.depth(T, T.GetIntPoint());
    }
    const Physics& physics() const { return physics_; }

private:
    double total_depth(const mfem::Vector& state, double depth) const;
    Physics physics_;
    const DepthTable& depth_;
};

// Rusanov's flux, 1/2 (F1 n + F2 n) + 1/2 lambda |n| (U1 - U2) with lambda
// the larger wave speed, and its exact derivative: MFEM's RusanovFlux::Grad
// holds lambda fixed.
class ExactRusanov : public mfem::NumericalFlux {
public:
    explicit ExactRusanov(const ShelfFlux& flux) : mfem::NumericalFlux(flux), shelf_(flux) {}

    mfem::real_t Eval(const mfem::Vector& state1, const mfem::Vector& state2,
                      const mfem::Vector& normal, mfem::FaceElementTransformations& Tr,
                      mfem::Vector& flux) const override;
    void Grad(int side, const mfem::Vector& state1, const mfem::Vector& state2,
              const mfem::Vector& normal, mfem::FaceElementTransformations& Tr,
              mfem::DenseMatrix& grad) const override;

private:
    const ShelfFlux& shelf_;
};

class ShallowWater;

// What one thread needs to evaluate the equations: its own integrator (MFEM's
// writes its largest wave speed into itself), transformations and work
// space. Built by the model; one is lent to each evaluation at a time.
class Evaluator {
public:
    explicit Evaluator(const ShallowWater& model);
    Evaluator(const Evaluator&) = delete;
    Evaluator& operator=(const Evaluator&) = delete;

    // M du/dt from the flux and the walls, and the sources if asked; the
    // wind, when given, is tabulated at the sea elements' quadrature points.
    void residual(const mfem::Vector& u, const std::vector<double>* wind, bool sources,
                  mfem::Vector& r);
    // du/dt.
    void rate(const mfem::Vector& u, const std::vector<double>* wind, mfem::Vector& dudt);
    // The derivative of the residual with respect to the state.
    std::unique_ptr<mfem::SparseMatrix> gradient(const mfem::Vector& u, bool sources);
    // The state after a run of the given steps and step length, the wind held.
    void run(mfem::Vector& u, const std::vector<double>* wind, int steps, double dt);
    // The wind's two components given on the sea's continuous degrees of
    // freedom, tabulated at the sea elements' quadrature points.
    std::vector<double> wind_table(const mfem::Vector& wind_x, const mfem::Vector& wind_y);
    // The L2 projection of a DG field's component onto the continuous sea space.
    void project(const mfem::Vector& u, int component, mfem::Vector& sea_values);

private:
    void walls(const mfem::Vector& u, mfem::Vector& r, mfem::SparseMatrix* J);
    void source_terms(const mfem::Vector& u, const std::vector<double>* wind, mfem::Vector& r,
                      mfem::SparseMatrix* J);

    const ShallowWater& model_;
    std::unique_ptr<mfem::HyperbolicFormIntegrator> integrator_;
    mfem::IsoparametricTransformation T_, T1_, T2_;
    mfem::FaceElementTransformations face_;
    mfem::Array<int> vdofs_, vdofs2_, both_;
    mfem::Vector elfun_, elvect_, stage1_, stage2_, rate_, residual_;
    mfem::DenseMatrix elmat_;
    mfem::CGSolver cg_;
    mfem::DSmoother jacobi_;
};

class ShallowWater {
public:
    // The model on the hierarchy's finest mesh at its order, the coast
    // potential psi given on the sea's continuous degrees of freedom. The
    // quadrature is of order 2p + offset.
    ShallowWater(const rf::Hierarchy& hierarchy, const mfem::Vector& psi, const Physics& physics,
                 int offset);
    ShallowWater(const ShallowWater&) = delete;
    ShallowWater& operator=(const ShallowWater&) = delete;

    int size() const { return dg_space_->GetVSize(); }
    int sea_size() const { return sea_.size(); }
    int sea_elements() const { return static_cast<int>(sea_elements_.size()); }
    int coast_faces() const { return static_cast<int>(coast_.size()); }
    const Physics& physics() const { return physics_; }
    // The smallest length across a sea element, km, and the largest depth at
    // rest, m.
    double smallest_length() const { return smallest_length_; }
    double largest_depth() const { return largest_depth_; }

    // The DG state of continuous fields given on the sea's degrees of freedom:
    // their values at the DG nodes, exactly.
    void copy_in(const mfem::Vector& eta, const mfem::Vector& qx, const mfem::Vector& qy,
                 mfem::Vector& u) const;
    // The integral of eta and the energy, int g eta^2/2 + |q|^2/(2h), over the
    // sea, in SI units.
    double mass(const mfem::Vector& u) const;
    double energy(const mfem::Vector& u) const;

    // An evaluator lent from the pool, returned when the lease ends.
    class Lease {
    public:
        Lease(const ShallowWater& model);
        ~Lease();
        Evaluator& operator*() { return *evaluator_; }
        Evaluator* operator->() { return evaluator_.get(); }

    private:
        const ShallowWater& model_;
        std::unique_ptr<Evaluator> evaluator_;
    };

    // MFEM's own nonlinear form on every element and interior face, for a map
    // with no coast: the residual of the flux, and its derivative with this
    // file's numerical flux or with MFEM's RusanovFlux.
    void reference_residual(const mfem::Vector& u, mfem::Vector& r) const;
    std::unique_ptr<mfem::SparseMatrix> reference_gradient(const mfem::Vector& u,
                                                           bool mfem_rusanov) const;

private:
    friend class Evaluator;

    const rf::Hierarchy& hierarchy_;
    mfem::Mesh& mesh_;
    Physics physics_;
    int order_, offset_;
    const rf::Subset& sea_;
    std::unique_ptr<mfem::L2_FECollection> dg_collection_;
    std::unique_ptr<mfem::FiniteElementSpace> dg_space_;  // three components
    std::vector<int> sea_elements_;
    std::vector<int> interior_;                // faces between two sea elements
    std::vector<std::pair<int, bool>> coast_;  // coast faces, sea the first element or not
    DepthTable depth_;
    std::unique_ptr<ShelfFlux> flux_;
    std::unique_ptr<ExactRusanov> rusanov_;
    const mfem::IntegrationRule* element_rule_;
    // Reference shapes at the element rule's points, (points, dofs): DG and
    // continuous; the DG nodes' continuous shapes, (DG dofs, continuous dofs).
    mfem::DenseMatrix dg_shape_, h1_shape_, h1_at_nodes_;
    // Per sea element: the weights times the Jacobian at the rule's points,
    // and the inverse of the DG mass matrix.
    std::vector<double> weight_;
    std::vector<mfem::DenseMatrix> mass_inverse_;
    // The continuous sea space's mass matrix by the same quadrature.
    std::unique_ptr<mfem::SparseMatrix> sea_mass_;
    double smallest_length_ = 0.0, largest_depth_ = 0.0;

    mutable std::mutex pool_lock_;
    mutable std::vector<std::unique_ptr<Evaluator>> pool_;
};

}  // namespace sw
