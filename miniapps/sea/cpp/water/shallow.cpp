#include "shallow.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sw {

namespace {

// The rule of the given geometry and order.
const mfem::IntegrationRule& rule(mfem::Geometry::Type geometry, int order) {
    return mfem::IntRules.Get(geometry, order);
}

// The mirror of a state across a wall of the given normal: the height and the
// transport along the wall kept, the transport across it reversed.
void mirror(const mfem::Vector& state, const mfem::Vector& normal, mfem::Vector& image) {
    const double nn = normal * normal;
    const double across = (state(1) * normal(0) + state(2) * normal(1)) / nn;
    image = state;
    image(1) -= 2.0 * across * normal(0);
    image(2) -= 2.0 * across * normal(1);
}

}  // namespace

double DepthTable::depth(const mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip) const {
    if (T.ElementType == mfem::ElementTransformation::ELEMENT) {
        const int start = element_start.at(T.ElementNo);
        if (start < 0) throw std::logic_error("The depth was asked for on a land element.");
        return element_depth[start + ip.index];
    }
    if (T.ElementType == mfem::ElementTransformation::FACE) {
        const int start = face_start.at(T.ElementNo);
        if (start < 0) throw std::logic_error("The depth was asked for on a face off the sea.");
        return face_depth[start + ip.index];
    }
    throw std::logic_error("The depth is tabulated on elements and faces only.");
}

double ShelfFlux::total_depth(const mfem::Vector& state, double depth) const {
    const double h = depth + state(0);
    if (!(h > 0.0))
        throw std::runtime_error("The sea ran dry: a depth of " + std::to_string(h) +
                                 " m, at a depth at rest of " + std::to_string(depth) + " m.");
    return h;
}

mfem::real_t ShelfFlux::ComputeFlux(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                                    mfem::DenseMatrix& flux) const {
    const double H = depth_at(Tr), eta = state(0), qx = state(1), qy = state(2);
    const double h = total_depth(state, H), g = physics_.gravity;
    const double p = g * (0.5 * eta * eta + H * eta);
    flux.SetSize(EQUATIONS, 2);
    flux(0, 0) = qx / KM;
    flux(0, 1) = qy / KM;
    flux(1, 0) = (qx * qx / h + p) / KM;
    flux(1, 1) = qx * qy / h / KM;
    flux(2, 0) = qx * qy / h / KM;
    flux(2, 1) = (qy * qy / h + p) / KM;
    return (std::sqrt(qx * qx + qy * qy) / h + std::sqrt(g * h)) / KM;
}

double ShelfFlux::normal_flux(const mfem::Vector& state, const mfem::Vector& normal, double depth,
                              mfem::Vector& flux) const {
    const double eta = state(0), qx = state(1), qy = state(2);
    const double h = total_depth(state, depth), g = physics_.gravity;
    const double p = g * (0.5 * eta * eta + depth * eta);
    const double qn = qx * normal(0) + qy * normal(1);
    flux.SetSize(EQUATIONS);
    flux(0) = qn / KM;
    flux(1) = (qx * qn / h + p * normal(0)) / KM;
    flux(2) = (qy * qn / h + p * normal(1)) / KM;
    return speed(state, normal, depth, nullptr);
}

double ShelfFlux::speed(const mfem::Vector& state, const mfem::Vector& normal, double depth,
                        double* derivative) const {
    const double h = total_depth(state, depth), g = physics_.gravity;
    const double length = std::sqrt(normal * normal);
    const double across = (state(1) * normal(0) + state(2) * normal(1)) / (h * length);
    const double wave = std::sqrt(g * h);
    if (derivative) {
        const double sign = across > 0.0 ? 1.0 : (across < 0.0 ? -1.0 : 0.0);
        derivative[0] = (-sign * across / h + 0.5 * g / wave) / KM;
        derivative[1] = sign * normal(0) / (h * length) / KM;
        derivative[2] = sign * normal(1) / (h * length) / KM;
    }
    return (std::fabs(across) + wave) / KM;
}

mfem::real_t ShelfFlux::ComputeFluxDotN(const mfem::Vector& state, const mfem::Vector& normal,
                                        mfem::FaceElementTransformations& Tr,
                                        mfem::Vector& flux) const {
    return normal_flux(state, normal, depth_at(Tr), flux);
}

void ShelfFlux::ComputeFluxJacobian(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                                    mfem::DenseTensor& J) const {
    const double H = depth_at(Tr), qx = state(1), qy = state(2);
    const double h = total_depth(state, H), g = physics_.gravity;
    J.SetSize(EQUATIONS, EQUATIONS, 2);
    J = 0.0;
    // J(i, j, d) = dF_id / du_j.
    J(0, 1, 0) = 1.0;
    J(0, 2, 1) = 1.0;
    J(1, 0, 0) = -qx * qx / (h * h) + g * h;
    J(1, 1, 0) = 2.0 * qx / h;
    J(1, 0, 1) = -qx * qy / (h * h);
    J(1, 1, 1) = qy / h;
    J(1, 2, 1) = qx / h;
    J(2, 0, 0) = -qx * qy / (h * h);
    J(2, 1, 0) = qy / h;
    J(2, 2, 0) = qx / h;
    J(2, 0, 1) = -qy * qy / (h * h) + g * h;
    J(2, 2, 1) = 2.0 * qy / h;
    for (int d = 0; d < 2; ++d)
        for (int j = 0; j < EQUATIONS; ++j)
            for (int i = 0; i < EQUATIONS; ++i) J(i, j, d) /= KM;
}

void ShelfFlux::ComputeFluxJacobianDotN(const mfem::Vector& state, const mfem::Vector& normal,
                                        mfem::ElementTransformation& Tr,
                                        mfem::DenseMatrix& JDotN) const {
    const double H = depth_at(Tr), qx = state(1), qy = state(2);
    const double h = total_depth(state, H), g = physics_.gravity;
    const double nx = normal(0), ny = normal(1), qn = qx * nx + qy * ny;
    JDotN.SetSize(EQUATIONS);
    JDotN(0, 0) = 0.0;
    JDotN(0, 1) = nx;
    JDotN(0, 2) = ny;
    JDotN(1, 0) = -qx * qn / (h * h) + g * h * nx;
    JDotN(1, 1) = qn / h + qx * nx / h;
    JDotN(1, 2) = qx * ny / h;
    JDotN(2, 0) = -qy * qn / (h * h) + g * h * ny;
    JDotN(2, 1) = qy * nx / h;
    JDotN(2, 2) = qn / h + qy * ny / h;
    JDotN *= 1.0 / KM;
}

mfem::real_t ExactRusanov::Eval(const mfem::Vector& state1, const mfem::Vector& state2,
                                const mfem::Vector& normal,
                                mfem::FaceElementTransformations& Tr, mfem::Vector& flux) const {
    const double H = shelf_.depth_at(Tr);
    mfem::Vector f1(EQUATIONS), f2(EQUATIONS);
    const double s1 = shelf_.normal_flux(state1, normal, H, f1);
    const double s2 = shelf_.normal_flux(state2, normal, H, f2);
    const double lambda = std::max(s1, s2), length = std::sqrt(normal * normal);
    flux.SetSize(EQUATIONS);
    for (int i = 0; i < EQUATIONS; ++i)
        flux(i) = 0.5 * (f1(i) + f2(i)) + 0.5 * lambda * length * (state1(i) - state2(i));
    return lambda;
}

void ExactRusanov::Grad(int side, const mfem::Vector& state1, const mfem::Vector& state2,
                        const mfem::Vector& normal, mfem::FaceElementTransformations& Tr,
                        mfem::DenseMatrix& grad) const {
    const double H = shelf_.depth_at(Tr);
    double d1[EQUATIONS], d2[EQUATIONS];
    const double s1 = shelf_.speed(state1, normal, H, d1);
    const double s2 = shelf_.speed(state2, normal, H, d2);
    const double lambda = std::max(s1, s2), length = std::sqrt(normal * normal);
    shelf_.ComputeFluxJacobianDotN(side == 1 ? state1 : state2, normal, Tr, grad);
    grad *= 0.5;
    const double sign = side == 1 ? 1.0 : -1.0;
    for (int i = 0; i < EQUATIONS; ++i) grad(i, i) += sign * 0.5 * lambda * length;
    // lambda's own derivative, through whichever side's speed it is.
    const double* dlambda = nullptr;
    if (side == 1 && s1 >= s2) dlambda = d1;
    if (side == 2 && s2 > s1) dlambda = d2;
    if (dlambda)
        for (int i = 0; i < EQUATIONS; ++i)
            for (int j = 0; j < EQUATIONS; ++j)
                grad(i, j) += 0.5 * length * (state1(i) - state2(i)) * dlambda[j];
    // MFEM's HyperbolicFormIntegrator::AssembleFaceGrad adds the second
    // side's block with the sign of the first's reversed: it takes from Grad
    // the derivative with respect to the second state negated.
    if (side == 2) grad.Neg();
}

Evaluator::Evaluator(const ShallowWater& model)
    : model_(model),
      integrator_(std::make_unique<mfem::HyperbolicFormIntegrator>(*model.rusanov_, model.offset_)) {
    jacobi_.SetOperator(*model.sea_mass_);
    cg_.SetOperator(*model.sea_mass_);
    cg_.SetPreconditioner(jacobi_);
    cg_.SetRelTol(1e-14);
    cg_.SetAbsTol(0.0);
    cg_.SetMaxIter(2000);
    cg_.SetPrintLevel(mfem::IterativeSolver::PrintLevel().None());
    cg_.iterative_mode = false;
}

void Evaluator::residual(const mfem::Vector& u, const std::vector<double>* wind, bool sources,
                         mfem::Vector& r) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::Mesh& mesh = model_.mesh_;
    if (u.Size() != fes.GetVSize())
        throw std::invalid_argument("The state has " + std::to_string(u.Size()) +
                                    " entries, not the " + std::to_string(fes.GetVSize()) +
                                    " expected.");
    r.SetSize(fes.GetVSize());
    r = 0.0;
    for (int e : model_.sea_elements_) {
        fes.GetElementVDofs(e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        mesh.GetElementTransformation(e, &T_);
        integrator_->AssembleElementVector(*fes.GetFE(e), T_, elfun_, elvect_);
        r.AddElementVector(vdofs_, elvect_);
    }
    for (int f : model_.interior_) {
        mesh.GetFaceElementTransformations(f, face_, T1_, T2_);
        fes.GetElementVDofs(face_.Elem1No, vdofs_);
        fes.GetElementVDofs(face_.Elem2No, vdofs2_);
        both_ = vdofs_;
        both_.Append(vdofs2_);
        u.GetSubVector(both_, elfun_);
        integrator_->AssembleFaceVector(*fes.GetFE(face_.Elem1No), *fes.GetFE(face_.Elem2No),
                                        face_, elfun_, elvect_);
        r.AddElementVector(both_, elvect_);
    }
    walls(u, r, nullptr);
    if (sources) source_terms(u, wind, r, nullptr);
}

void Evaluator::walls(const mfem::Vector& u, mfem::Vector& r, mfem::SparseMatrix* J) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::Mesh& mesh = model_.mesh_;
    const ExactRusanov& rusanov = *model_.rusanov_;
    mfem::Vector shape, s1(EQUATIONS), s2(EQUATIONS), fn(EQUATIONS), normal(2);
    mfem::DenseMatrix G1, G2, G(EQUATIONS), reflect(EQUATIONS);
    for (const auto& [f, sea_first] : model_.coast_) {
        mesh.GetFaceElementTransformations(f, face_, T1_, T2_);
        const int e = sea_first ? face_.Elem1No : face_.Elem2No;
        const mfem::FiniteElement& el = *fes.GetFE(e);
        const int dof = el.GetDof();
        fes.GetElementVDofs(e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        elvect_.SetSize(dof * EQUATIONS);
        elvect_ = 0.0;
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        if (J) {
            elmat_.SetSize(dof * EQUATIONS);
            elmat_ = 0.0;
        }
        shape.SetSize(dof);
        const mfem::IntegrationRule& ir =
            rule(face_.GetGeometryType(), 2 * model_.order_ + model_.offset_);
        for (int k = 0; k < ir.GetNPoints(); ++k) {
            const mfem::IntegrationPoint& ip = ir.IntPoint(k);
            face_.SetAllIntPoints(&ip);
            el.CalcShape(sea_first ? face_.GetElement1IntPoint() : face_.GetElement2IntPoint(),
                         shape);
            U.MultTranspose(shape, s1);
            mfem::CalcOrtho(face_.Jacobian(), normal);
            if (!sea_first) normal.Neg();
            mirror(s1, normal, s2);
            rusanov.Eval(s1, s2, normal, face_, fn);
            mfem::AddMult_a_VWt(-ip.weight, shape, fn, R);
            if (J) {
                rusanov.Grad(1, s1, s2, normal, face_, G1);
                rusanov.Grad(2, s1, s2, normal, face_, G2);
                // d image / d state: the identity with the transport reflected.
                const double nn = normal * normal;
                reflect = 0.0;
                reflect(0, 0) = 1.0;
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        reflect(1 + a, 1 + b) =
                            (a == b ? 1.0 : 0.0) - 2.0 * normal(a) * normal(b) / nn;
                // Grad gives the second side's derivative negated.
                mfem::Mult(G2, reflect, G);
                G.Neg();
                G += G1;
                for (int c = 0; c < EQUATIONS; ++c)
                    for (int d = 0; d < EQUATIONS; ++d)
                        for (int i = 0; i < dof; ++i)
                            for (int j = 0; j < dof; ++j)
                                elmat_(i + c * dof, j + d * dof) -=
                                    ip.weight * G(c, d) * shape(i) * shape(j);
            }
        }
        r.AddElementVector(vdofs_, elvect_);
        if (J) J->AddSubMatrix(vdofs_, vdofs_, elmat_);
    }
}

void Evaluator::source_terms(const mfem::Vector& u, const std::vector<double>* wind,
                             mfem::Vector& r, mfem::SparseMatrix* J) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    const Physics& physics = model_.physics_;
    const DepthTable& depth = model_.depth_;
    const mfem::DenseMatrix& shapes = model_.dg_shape_;
    const int points = shapes.Height(), dof = shapes.Width();
    const double g = physics.gravity, f = physics.coriolis, friction = physics.friction;
    mfem::Vector shape(dof), state(EQUATIONS);
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        const int e = model_.sea_elements_[n];
        fes.GetElementVDofs(e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        elvect_.SetSize(dof * EQUATIONS);
        elvect_ = 0.0;
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        if (J) {
            elmat_.SetSize(dof * EQUATIONS);
            elmat_ = 0.0;
        }
        const int start = depth.element_start[e];
        for (int k = 0; k < points; ++k) {
            shapes.GetRow(k, shape);
            U.MultTranspose(shape, state);
            const double w = model_.weight_[n * points + k];
            const double dx = depth.element_dx[start + k] / KM;
            const double dy = depth.element_dy[start + k] / KM;
            double sx = g * state(0) * dx + f * state(2) - friction * state(1);
            double sy = g * state(0) * dy - f * state(1) - friction * state(2);
            if (wind) {
                sx += (*wind)[2 * (n * points + k)] / physics.density;
                sy += (*wind)[2 * (n * points + k) + 1] / physics.density;
            }
            for (int i = 0; i < dof; ++i) {
                R(i, 1) += w * sx * shape(i);
                R(i, 2) += w * sy * shape(i);
            }
            if (J) {
                const double ds[2][EQUATIONS] = {{g * dx, -friction, f}, {g * dy, -f, -friction}};
                for (int c = 1; c < EQUATIONS; ++c)
                    for (int d = 0; d < EQUATIONS; ++d)
                        for (int i = 0; i < dof; ++i)
                            for (int j = 0; j < dof; ++j)
                                elmat_(i + c * dof, j + d * dof) +=
                                    w * ds[c - 1][d] * shape(i) * shape(j);
            }
        }
        r.AddElementVector(vdofs_, elvect_);
        if (J) J->AddSubMatrix(vdofs_, vdofs_, elmat_);
    }
}

void Evaluator::rate(const mfem::Vector& u, const std::vector<double>* wind, mfem::Vector& dudt) {
    residual(u, wind, true, residual_);
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    dudt.SetSize(u.Size());
    dudt = 0.0;
    mfem::Vector local, solved;
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        fes.GetElementVDofs(model_.sea_elements_[n], vdofs_);
        residual_.GetSubVector(vdofs_, elfun_);
        const mfem::DenseMatrix& inverse = model_.mass_inverse_[n];
        const int dof = inverse.Height();
        elvect_.SetSize(elfun_.Size());
        for (int c = 0; c < EQUATIONS; ++c) {
            local.SetDataAndSize(elfun_.GetData() + c * dof, dof);
            solved.SetDataAndSize(elvect_.GetData() + c * dof, dof);
            inverse.Mult(local, solved);
        }
        dudt.SetSubVector(vdofs_, elvect_);
    }
}

void Evaluator::run(mfem::Vector& u, const std::vector<double>* wind, int steps, double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    if (!(dt > 0.0) && steps > 0) throw std::invalid_argument("A time step must be positive.");
    for (int n = 0; n < steps; ++n) {
        // The three-stage strong-stability-preserving Runge-Kutta method.
        rate(u, wind, rate_);
        stage1_ = u;
        stage1_.Add(dt, rate_);
        rate(stage1_, wind, rate_);
        stage2_ = stage1_;
        stage2_.Add(dt, rate_);
        stage2_ *= 0.25;
        stage2_.Add(0.75, u);
        rate(stage2_, wind, rate_);
        stage2_.Add(dt, rate_);
        u *= 1.0 / 3.0;
        u.Add(2.0 / 3.0, stage2_);
    }
}

std::unique_ptr<mfem::SparseMatrix> Evaluator::gradient(const mfem::Vector& u, bool sources) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::Mesh& mesh = model_.mesh_;
    auto J = std::make_unique<mfem::SparseMatrix>(fes.GetVSize());
    for (int e : model_.sea_elements_) {
        fes.GetElementVDofs(e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        mesh.GetElementTransformation(e, &T_);
        integrator_->AssembleElementGrad(*fes.GetFE(e), T_, elfun_, elmat_);
        J->AddSubMatrix(vdofs_, vdofs_, elmat_);
    }
    for (int f : model_.interior_) {
        mesh.GetFaceElementTransformations(f, face_, T1_, T2_);
        fes.GetElementVDofs(face_.Elem1No, vdofs_);
        fes.GetElementVDofs(face_.Elem2No, vdofs2_);
        both_ = vdofs_;
        both_.Append(vdofs2_);
        u.GetSubVector(both_, elfun_);
        integrator_->AssembleFaceGrad(*fes.GetFE(face_.Elem1No), *fes.GetFE(face_.Elem2No), face_,
                                      elfun_, elmat_);
        J->AddSubMatrix(both_, both_, elmat_);
    }
    mfem::Vector unused(fes.GetVSize());
    walls(u, unused, J.get());
    if (sources) source_terms(u, nullptr, unused, J.get());
    J->Finalize();
    return J;
}

std::vector<double> Evaluator::wind_table(const mfem::Vector& wind_x, const mfem::Vector& wind_y) {
    const rf::Subset& sea = model_.sea_;
    if (wind_x.Size() != sea.size() || wind_y.Size() != sea.size())
        throw std::invalid_argument("The wind is given on the sea's " +
                                    std::to_string(sea.size()) + " degrees of freedom.");
    mfem::FiniteElementSpace& h1 = model_.hierarchy_.space(model_.hierarchy_.levels() - 1);
    mfem::Vector full_x(h1.GetVSize()), full_y(h1.GetVSize());
    full_x = 0.0;
    full_y = 0.0;
    for (int k = 0; k < sea.size(); ++k) {
        full_x(sea.dofs[k]) = wind_x(k);
        full_y(sea.dofs[k]) = wind_y(k);
    }
    const mfem::DenseMatrix& shapes = model_.h1_shape_;
    const int points = shapes.Height();
    std::vector<double> table(2 * model_.sea_elements_.size() * points);
    mfem::Array<int> dofs;
    mfem::Vector lx, ly, shape;
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        h1.GetElementDofs(model_.sea_elements_[n], dofs);
        full_x.GetSubVector(dofs, lx);
        full_y.GetSubVector(dofs, ly);
        for (int k = 0; k < points; ++k) {
            shapes.GetRow(k, shape);
            table[2 * (n * points + k)] = shape * lx;
            table[2 * (n * points + k) + 1] = shape * ly;
        }
    }
    return table;
}

void Evaluator::project(const mfem::Vector& u, int component, mfem::Vector& sea_values) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::FiniteElementSpace& h1 = model_.hierarchy_.space(model_.hierarchy_.levels() - 1);
    const mfem::DenseMatrix &dg = model_.dg_shape_, &cg = model_.h1_shape_;
    const int points = dg.Height(), dof = dg.Width();
    mfem::Vector load(h1.GetVSize()), values(points), local(cg.Width()), shape;
    load = 0.0;
    mfem::Array<int> dofs;
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        const int e = model_.sea_elements_[n];
        fes.GetElementVDofs(e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        const mfem::Vector part(elfun_.GetData() + component * dof, dof);
        dg.Mult(part, values);
        for (int k = 0; k < points; ++k) values(k) *= model_.weight_[n * points + k];
        cg.MultTranspose(values, local);
        h1.GetElementDofs(e, dofs);
        load.AddElementVector(dofs, local);
    }
    const rf::Subset& sea = model_.sea_;
    mfem::Vector b(sea.size());
    for (int k = 0; k < sea.size(); ++k) b(k) = load(sea.dofs[k]);
    sea_values.SetSize(sea.size());
    sea_values = 0.0;
    cg_.Mult(b, sea_values);
    if (!cg_.GetConverged()) throw std::runtime_error("The projection's mass solve did not converge.");
}

ShallowWater::ShallowWater(const rf::Hierarchy& hierarchy, const mfem::Vector& psi,
                           const Physics& physics, int offset)
    : hierarchy_(hierarchy),
      mesh_(hierarchy.mesh(hierarchy.levels() - 1)),
      physics_(physics),
      order_(hierarchy.order()),
      offset_(offset),
      sea_(hierarchy.subset(hierarchy.levels() - 1, rf::Domain::Sea)) {
    if (offset < 0) throw std::invalid_argument("The quadrature's offset cannot be negative.");
    if (!(physics.deep > 0.0 && physics.coast > 0.0))
        throw std::invalid_argument("The depths at rest must be positive.");
    if (psi.Size() != sea_.size())
        throw std::invalid_argument("The coast potential is given on the sea's " +
                                    std::to_string(sea_.size()) + " degrees of freedom, not " +
                                    std::to_string(psi.Size()) + ".");
    const int top = hierarchy.levels() - 1;
    mfem::FiniteElementSpace& h1 = hierarchy.space(top);
    dg_collection_ =
        std::make_unique<mfem::L2_FECollection>(order_, 2, mfem::BasisType::GaussLegendre);
    dg_space_ = std::make_unique<mfem::FiniteElementSpace>(&mesh_, dg_collection_.get(), EQUATIONS,
                                                           mfem::Ordering::byNODES);

    // The sea's elements, the faces between two of them and the coast's.
    for (int e = 0; e < mesh_.GetNE(); ++e) {
        if (mesh_.GetAttribute(e) != rf::SEA) continue;
        if (mesh_.GetElementBaseGeometry(e) != mfem::Geometry::SQUARE)
            throw std::logic_error("The sea's elements are quadrilaterals.");
        sea_elements_.push_back(e);
    }
    for (int f = 0; f < mesh_.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh_.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) continue;
        const bool sea1 = mesh_.GetAttribute(e1) == rf::SEA, sea2 = mesh_.GetAttribute(e2) == rf::SEA;
        if (sea1 && sea2) interior_.push_back(f);
        else if (sea1 || sea2) coast_.emplace_back(f, sea1);
    }

    // The coast potential as a continuous function, and the depth at rest.
    mfem::GridFunction potential(&h1);
    potential = 0.0;
    for (int k = 0; k < sea_.size(); ++k) potential(sea_.dofs[k]) = psi(k);
    const double drop = physics.deep - physics.coast;
    element_rule_ = &rule(mfem::Geometry::SQUARE, 2 * order_ + offset_);
    const int points = element_rule_->GetNPoints();
    depth_.element_start.assign(mesh_.GetNE(), -1);
    depth_.face_start.assign(mesh_.GetNumFaces(), -1);
    mfem::IsoparametricTransformation T;
    mfem::Vector gradient(2);
    smallest_length_ = INFINITY;
    largest_depth_ = 0.0;
    const mfem::FiniteElement& dg_fe =
        *dg_collection_->FiniteElementForGeometry(mfem::Geometry::SQUARE);
    const mfem::FiniteElement& h1_fe = *h1.GetFE(sea_elements_.empty() ? 0 : sea_elements_[0]);
    const int dg_dof = dg_fe.GetDof(), h1_dof = h1_fe.GetDof();
    dg_shape_.SetSize(points, dg_dof);
    h1_shape_.SetSize(points, h1_dof);
    mfem::Vector shape;
    for (int k = 0; k < points; ++k) {
        shape.SetSize(dg_dof);
        dg_fe.CalcShape(element_rule_->IntPoint(k), shape);
        dg_shape_.SetRow(k, shape);
        shape.SetSize(h1_dof);
        h1_fe.CalcShape(element_rule_->IntPoint(k), shape);
        h1_shape_.SetRow(k, shape);
    }
    const mfem::IntegrationRule& nodes = dg_fe.GetNodes();
    h1_at_nodes_.SetSize(dg_dof, h1_dof);
    for (int i = 0; i < dg_dof; ++i) {
        h1_fe.CalcShape(nodes.IntPoint(i), shape);
        h1_at_nodes_.SetRow(i, shape);
    }

    mfem::SparseMatrix full_mass(h1.GetVSize());
    mfem::Array<int> dofs;
    mfem::DenseMatrix mass(dg_dof), local_mass(h1_dof);
    for (int e : sea_elements_) {
        mesh_.GetElementTransformation(e, &T);
        depth_.element_start[e] = static_cast<int>(depth_.element_depth.size());
        mass = 0.0;
        local_mass = 0.0;
        for (int k = 0; k < points; ++k) {
            const mfem::IntegrationPoint& ip = element_rule_->IntPoint(k);
            T.SetIntPoint(&ip);
            const double w = ip.weight * T.Weight();
            weight_.push_back(w);
            const double value = potential.GetValue(T, ip);
            potential.GetGradient(T, gradient);
            const double H = physics.deep - drop * value;
            depth_.element_depth.push_back(H);
            depth_.element_dx.push_back(-drop * gradient(0));
            depth_.element_dy.push_back(-drop * gradient(1));
            largest_depth_ = std::max(largest_depth_, H);
            smallest_length_ = std::min(smallest_length_, T.Jacobian().CalcSingularvalue(1));
            for (int i = 0; i < dg_dof; ++i)
                for (int j = 0; j < dg_dof; ++j) mass(i, j) += w * dg_shape_(k, i) * dg_shape_(k, j);
            for (int i = 0; i < h1_dof; ++i)
                for (int j = 0; j < h1_dof; ++j)
                    local_mass(i, j) += w * h1_shape_(k, i) * h1_shape_(k, j);
        }
        mfem::DenseMatrixInverse inverse(mass);
        mass_inverse_.emplace_back();
        inverse.GetInverseMatrix(mass_inverse_.back());
        h1.GetElementDofs(e, dofs);
        full_mass.AddSubMatrix(dofs, dofs, local_mass);
    }
    full_mass.Finalize();
    sea_mass_ = rf::submatrix(full_mass, sea_, sea_);

    mfem::FaceElementTransformations face;
    mfem::IsoparametricTransformation T1, T2;
    auto tabulate = [&](int f) {
        mesh_.GetFaceElementTransformations(f, face, T1, T2);
        const bool sea_first = mesh_.GetAttribute(face.Elem1No) == rf::SEA;
        const mfem::IntegrationRule& ir = rule(face.GetGeometryType(), 2 * order_ + offset_);
        depth_.face_start[f] = static_cast<int>(depth_.face_depth.size());
        for (int k = 0; k < ir.GetNPoints(); ++k) {
            face.SetAllIntPoints(&ir.IntPoint(k));
            const double value =
                sea_first ? potential.GetValue(*face.Elem1, face.GetElement1IntPoint())
                          : potential.GetValue(*face.Elem2, face.GetElement2IntPoint());
            depth_.face_depth.push_back(physics.deep - drop * value);
        }
    };
    for (int f : interior_) tabulate(f);
    for (const auto& [f, sea_first] : coast_) tabulate(f);

    flux_ = std::make_unique<ShelfFlux>(physics_, depth_);
    rusanov_ = std::make_unique<ExactRusanov>(*flux_);

    // One evaluation in this thread first, so that anything MFEM builds on
    // first use is built before evaluators run concurrently.
    auto first = std::make_unique<Evaluator>(*this);
    mfem::Vector rest(size()), r;
    rest = 0.0;
    first->residual(rest, nullptr, true, r);
    pool_.push_back(std::move(first));
}

void ShallowWater::copy_in(const mfem::Vector& eta, const mfem::Vector& qx,
                           const mfem::Vector& qy, mfem::Vector& u) const {
    const mfem::Vector* fields[EQUATIONS] = {&eta, &qx, &qy};
    for (const mfem::Vector* field : fields)
        if (field->Size() != sea_.size())
            throw std::invalid_argument("A field is given on the sea's " +
                                        std::to_string(sea_.size()) + " degrees of freedom.");
    mfem::FiniteElementSpace& h1 = hierarchy_.space(hierarchy_.levels() - 1);
    u.SetSize(size());
    u = 0.0;
    mfem::Vector full(h1.GetVSize()), local, nodal(h1_at_nodes_.Height());
    mfem::Array<int> dofs, vdofs;
    const int dof = h1_at_nodes_.Height();
    for (int c = 0; c < EQUATIONS; ++c) {
        full = 0.0;
        for (int k = 0; k < sea_.size(); ++k) full(sea_.dofs[k]) = (*fields[c])(k);
        for (int e : sea_elements_) {
            h1.GetElementDofs(e, dofs);
            full.GetSubVector(dofs, local);
            h1_at_nodes_.Mult(local, nodal);
            dg_space_->GetElementVDofs(e, vdofs);
            for (int i = 0; i < dof; ++i) u(vdofs[c * dof + i]) = nodal(i);
        }
    }
}

double ShallowWater::mass(const mfem::Vector& u) const {
    const int points = dg_shape_.Height(), dof = dg_shape_.Width();
    mfem::Array<int> vdofs;
    mfem::Vector local, values(points);
    double total = 0.0;
    for (std::size_t n = 0; n < sea_elements_.size(); ++n) {
        dg_space_->GetElementVDofs(sea_elements_[n], vdofs);
        u.GetSubVector(vdofs, local);
        const mfem::Vector eta(local.GetData(), dof);
        dg_shape_.Mult(eta, values);
        for (int k = 0; k < points; ++k) total += weight_[n * points + k] * values(k);
    }
    return total * KM * KM;
}

double ShallowWater::energy(const mfem::Vector& u) const {
    const int points = dg_shape_.Height(), dof = dg_shape_.Width();
    mfem::Array<int> vdofs;
    mfem::Vector local, shape(dof), state(EQUATIONS);
    double total = 0.0;
    for (std::size_t n = 0; n < sea_elements_.size(); ++n) {
        const int e = sea_elements_[n];
        dg_space_->GetElementVDofs(e, vdofs);
        u.GetSubVector(vdofs, local);
        const mfem::DenseMatrix U(local.GetData(), dof, EQUATIONS);
        const int start = depth_.element_start[e];
        for (int k = 0; k < points; ++k) {
            dg_shape_.GetRow(k, shape);
            U.MultTranspose(shape, state);
            const double h = depth_.element_depth[start + k] + state(0);
            total += weight_[n * points + k] *
                     (0.5 * physics_.gravity * state(0) * state(0) +
                      0.5 * (state(1) * state(1) + state(2) * state(2)) / h);
        }
    }
    return total * KM * KM;
}

ShallowWater::Lease::Lease(const ShallowWater& model) : model_(model) {
    {
        std::lock_guard<std::mutex> guard(model.pool_lock_);
        if (!model.pool_.empty()) {
            evaluator_ = std::move(model.pool_.back());
            model.pool_.pop_back();
        }
    }
    if (!evaluator_) evaluator_ = std::make_unique<Evaluator>(model);
}

ShallowWater::Lease::~Lease() {
    std::lock_guard<std::mutex> guard(model_.pool_lock_);
    model_.pool_.push_back(std::move(evaluator_));
}

void ShallowWater::reference_residual(const mfem::Vector& u, mfem::Vector& r) const {
    if (!coast_.empty() || static_cast<int>(sea_elements_.size()) != mesh_.GetNE())
        throw std::invalid_argument("The reference is MFEM's nonlinear form on a map of sea alone.");
    mfem::NonlinearForm form(dg_space_.get());
    mfem::HyperbolicFormIntegrator integrator(*rusanov_, offset_);
    form.AddDomainIntegrator(&integrator);
    form.AddInteriorFaceIntegrator(&integrator);
    form.UseExternalIntegrators();
    r.SetSize(size());
    form.Mult(u, r);
}

std::unique_ptr<mfem::SparseMatrix> ShallowWater::reference_gradient(const mfem::Vector& u,
                                                                     bool mfem_rusanov) const {
    if (!coast_.empty() || static_cast<int>(sea_elements_.size()) != mesh_.GetNE())
        throw std::invalid_argument("The reference is MFEM's nonlinear form on a map of sea alone.");
    mfem::RusanovFlux theirs(*flux_);
    const mfem::NumericalFlux& numerical =
        mfem_rusanov ? static_cast<const mfem::NumericalFlux&>(theirs) : *rusanov_;
    mfem::NonlinearForm form(dg_space_.get());
    mfem::HyperbolicFormIntegrator integrator(numerical, offset_);
    form.AddDomainIntegrator(&integrator);
    form.AddInteriorFaceIntegrator(&integrator);
    form.UseExternalIntegrators();
    auto& gradient = dynamic_cast<mfem::SparseMatrix&>(form.GetGradient(u));
    return std::make_unique<mfem::SparseMatrix>(gradient);
}

}  // namespace sw
