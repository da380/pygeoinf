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
// The wind stress decays through a run as exp(-t / T_w) from its value at
// the run's start, so that two runs one after the other are one run.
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
// own loop, since MFEM's nonlinear form takes no marker for interior faces,
// from the geometry tabulated once at every quadrature point (the shapes,
// their physical gradients, the normals, the weights and the depths): the
// same arithmetic as MFEM's integrator, in the same order, without
// recomputing a transformation at every evaluation. MFEM's integrator itself
// is kept, to check against and for the derivative.
#pragma once

#include "../core/hierarchy.hpp"

#include "mfem.hpp"

#include <memory>
#include <mutex>
#include <stdexcept>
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
    double wind_time = 86400.0;      // s, the wind's decay time T_w; zero holds it
};

// The depth at rest at the quadrature points of every sea element (with its
// gradient, per km) and of every face that touches the sea, tabulated once.
// The flux reads it by the transformation's element or face number and the
// point's index, so it holds for MFEM's own nonlinear form too.
struct DepthTable {
    int element_points = 0, face_points = 0;  // the rules' points
    std::vector<int> element_start;           // per element, -1 off the sea
    std::vector<double> element_depth, element_dx, element_dy;
    std::vector<int> face_start;  // per face, -1 for a face that touches no sea
    std::vector<double> face_depth;

    double depth(const mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) const;
};

// A run that leaves the model's range: the depth is not positive at a point
// of a rule, or a number of the state is not finite. In Python it is
// mfemfields.ModelBreak, a RuntimeError.
struct ModelBreak : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The flux of the pre-balanced equations, over KM.
class ShelfFlux : public mfem::FluxFunction {
public:
    ShelfFlux(const Physics& physics, const DepthTable& depth)
        : mfem::FluxFunction(EQUATIONS, 2), physics_(physics), depth_(depth) {}

    mfem::real_t ComputeFlux(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                             mfem::DenseMatrix& flux) const override;
    // The flux, (equations, 2), at a depth at rest given, and the wave speed.
    double volume_flux(const mfem::Vector& state, double depth, mfem::DenseMatrix& flux) const;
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
    void normal_jacobian(const mfem::Vector& state, const mfem::Vector& normal, double depth,
                         mfem::DenseMatrix& JDotN) const;
    double depth_at(mfem::ElementTransformation& T) const {
        return depth_.depth(T, T.GetIntPoint());
    }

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
    // The same at a depth at rest given.
    double flux_at(const mfem::Vector& state1, const mfem::Vector& state2,
                   const mfem::Vector& normal, double depth, mfem::Vector& flux) const;
    // For MFEM's face assembly, which adds the second side's block with the
    // wrong sign: the second side's derivative is returned negated, so that
    // the gradient MFEM assembles is the residual's.
    void Grad(int side, const mfem::Vector& state1, const mfem::Vector& state2,
              const mfem::Vector& normal, mfem::FaceElementTransformations& Tr,
              mfem::DenseMatrix& grad) const override;
    // The derivative of the flux with respect to one side's state, at a depth
    // at rest given.
    void derivative(int side, const mfem::Vector& state1, const mfem::Vector& state2,
                    const mfem::Vector& normal, double depth, mfem::DenseMatrix& grad) const;

private:
    const ShelfFlux& shelf_;
};

class ShallowWater;

// Where the local matrices of a linearization go: into a sparse matrix, or
// applied to a vector (or transposed) and added to another.
class MatrixSink {
public:
    virtual ~MatrixSink() = default;
    virtual void add(const mfem::Array<int>& vdofs, const mfem::DenseMatrix& elmat) = 0;
};

// What one thread needs to evaluate the equations: its own integrator (MFEM's
// writes its largest wave speed into itself), transformations and work
// space. Built by the model; one is lent to each evaluation at a time.
//
// Rates are du/dt = M^-1 (R(u) + S(u)) + W tau, R the flux's and the walls'
// residual, S the sources but the wind, and W the wind's, tau the wind stress
// on the sea's continuous degrees of freedom, x before y.
class Evaluator {
public:
    explicit Evaluator(const ShallowWater& model);
    Evaluator(const Evaluator&) = delete;
    Evaluator& operator=(const Evaluator&) = delete;

    // M du/dt from the flux and the walls, and the sources but the wind if asked:
    // from the tables, and by MFEM's integrator, which it equals.
    void residual(const mfem::Vector& u, bool sources, mfem::Vector& r);
    void residual_by_mfem(const mfem::Vector& u, bool sources, mfem::Vector& r);
    // du/dt, with the wind if one is given, scaled.
    void rate(const mfem::Vector& u, const mfem::Vector* tau, mfem::Vector& dudt,
              double wind_scale = 1.0);
    // The derivative of the residual (with the sources) with respect to the
    // state: assembled, or applied to a vector or by its transpose.
    std::unique_ptr<mfem::SparseMatrix> gradient(const mfem::Vector& u, bool sources);
    void gradient_apply(const mfem::Vector& u, const mfem::Vector& v, bool transpose,
                        mfem::Vector& out);

    // The nonlinear model over the given steps, the wind decaying as
    // exp(-t / T_w) from its value at the start; its tangent,
    // carried with it; and its adjoint, which recomputes the run from
    // checkpoints every sqrt(steps) steps. On return the adjoint's ubar is the
    // initial state's and taubar the wind's. A run that leaves the model's
    // range throws ModelBreak: at any stage, and for the nonlinear run at its
    // end too, so that the state it returns has passed every stage's checks.
    void run(mfem::Vector& u, const mfem::Vector* tau, int steps, double dt);
    void tangent_run(mfem::Vector& u, mfem::Vector& du, const mfem::Vector* tau,
                     const mfem::Vector* dtau, int steps, double dt);
    void adjoint_run(const mfem::Vector& u, const mfem::Vector* tau, mfem::Vector& ubar,
                     mfem::Vector& taubar, int steps, double dt);
    // The linear option over the given steps, and its transpose.
    void linear_run(mfem::Vector& u, const mfem::Vector* tau, int steps, double dt);
    void linear_run_transpose(mfem::Vector& ubar, mfem::Vector& taubar, int steps, double dt);

    // The L2 projection of a DG field's component onto the continuous sea
    // space, and the transpose of the projection of the three.
    void project(const mfem::Vector& u, int component, mfem::Vector& sea_values);
    void project_transpose(const mfem::Vector* fields[3], mfem::Vector& u);
    // The transport in geostrophic balance with a height, q = (gH/f) k x grad
    // eta, projected; and the transpose.
    void balance(const mfem::Vector& eta, mfem::Vector& qx, mfem::Vector& qy);
    void balance_transpose(const mfem::Vector& qx, const mfem::Vector& qy, mfem::Vector& eta);

private:
    void linearize(const mfem::Vector& u, bool sources, MatrixSink& sink);
    // The flux's terms on the elements and the faces between them, and the
    // walls', from the tables.
    void flux_terms(const mfem::Vector& u, mfem::Vector& r);
    void wall_terms(const mfem::Vector& u, mfem::Vector& r);
    void walls(const mfem::Vector& u, mfem::Vector* r, MatrixSink* sink);
    void source_terms(const mfem::Vector& u, mfem::Vector* r, MatrixSink* sink);
    // The step's stages: u -> (u1, u2, the step's end) and the rate's
    // derivative applied.
    void tangent_rate(const mfem::Vector& u, const mfem::Vector& du, const mfem::Vector* dtau,
                      mfem::Vector& out, double wind_scale);
    // The wind's scale at a time into a run: exp(-t / T_w), its decay.
    double wind_at(double t) const;
    void sea_solve(const mfem::Vector& b, mfem::Vector& x);

    const ShallowWater& model_;
    std::unique_ptr<mfem::HyperbolicFormIntegrator> integrator_;
    mfem::IsoparametricTransformation T_, T1_, T2_;
    mfem::FaceElementTransformations face_;
    mfem::Array<int> vdofs_, vdofs2_, both_;
    mfem::Vector elfun_, elvect_, stage1_, stage2_, rate_, residual_, work_;
    mfem::Vector shape_, state1_, state2_, flux_normal_;
    mfem::DenseMatrix flux_;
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
    // The linear option's operator, M^-1 times the residual's derivative at
    // rest, and the wind's, W.
    const mfem::SparseMatrix& linear() const { return *linear_; }
    const mfem::SparseMatrix& wind() const { return *wind_; }

    // The DG state of continuous fields given on the sea's degrees of freedom:
    // their values at the DG nodes, exactly; and the transpose.
    void copy_in(const mfem::Vector& eta, const mfem::Vector& qx, const mfem::Vector& qy,
                 mfem::Vector& u) const;
    void copy_in_transpose(const mfem::Vector& u, mfem::Vector fields[3]) const;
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
    // Reference shapes at the element rule's points, (points, dofs): DG and
    // continuous; the DG nodes' continuous shapes, (DG dofs, continuous dofs).
    mfem::DenseMatrix dg_shape_, h1_shape_, h1_at_nodes_;
    // Per sea element: the weights times the Jacobian at the rule's points,
    // the DG mass matrix and its inverse.
    std::vector<double> weight_;
    // The residual's tables. Per sea element, its DG degrees of freedom
    // (dofs times equations) and, at each point of the rule, the shapes'
    // physical gradients, (dofs, 2) by columns. The face rule's weights;
    // per face between two sea elements, the two elements' indices among the
    // sea's and at each point both sides' shapes, the normal (its length the
    // face's Jacobian, out of the first) and the depth at rest; per coast
    // face, the sea element's index and at each point its shapes, the normal
    // out of the sea and the depth at rest.
    std::vector<int> element_vdofs_;
    std::vector<double> element_dshape_;
    std::vector<double> face_weight_;
    std::vector<int> face_elements_;
    std::vector<double> face_shape1_, face_shape2_, face_normal_, face_depth_;
    std::vector<int> wall_element_;
    std::vector<double> wall_shape_, wall_normal_, wall_depth_;
    std::vector<mfem::DenseMatrix> mass_, mass_inverse_;
    // The continuous sea space's mass matrix by the same quadrature; the
    // linear option's operator; the wind's; the balance's loads, (sea, sea).
    std::unique_ptr<mfem::SparseMatrix> sea_mass_, linear_, wind_, balance_x_, balance_y_;
    // The DG mass matrix and its inverse, block diagonal.
    std::unique_ptr<mfem::SparseMatrix> dg_mass_, mass_inverse_matrix_;
    double smallest_length_ = 0.0, largest_depth_ = 0.0;

    mutable std::mutex pool_lock_;
    mutable std::vector<std::unique_ptr<Evaluator>> pool_;
};

}  // namespace sw
