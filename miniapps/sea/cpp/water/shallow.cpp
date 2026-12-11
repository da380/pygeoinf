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

// An element's degrees of freedom, with a transformation object of the
// caller's: the two-argument overloads write one that the space holds, which
// concurrent evaluators would share.
void element_vdofs(const mfem::FiniteElementSpace& space, int e, mfem::Array<int>& vdofs) {
    mfem::DofTransformation transformation;
    space.GetElementVDofs(e, vdofs, transformation);
}

void element_dofs(const mfem::FiniteElementSpace& space, int e, mfem::Array<int>& dofs) {
    mfem::DofTransformation transformation;
    space.GetElementDofs(e, dofs, transformation);
}

}  // namespace

double DepthTable::depth(const mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip) const {
    if (T.ElementType == mfem::ElementTransformation::ELEMENT) {
        const int start = element_start.at(T.ElementNo);
        if (start < 0) throw std::logic_error("The depth was asked for on a land element.");
        if (ip.index < 0 || ip.index >= element_points)
            throw std::logic_error("The depth was asked for at a point of another rule.");
        return element_depth[start + ip.index];
    }
    if (T.ElementType == mfem::ElementTransformation::FACE) {
        const int start = face_start.at(T.ElementNo);
        if (start < 0) throw std::logic_error("The depth was asked for on a face off the sea.");
        if (ip.index < 0 || ip.index >= face_points)
            throw std::logic_error("The depth was asked for at a point of another rule.");
        return face_depth[start + ip.index];
    }
    throw std::logic_error("The depth is tabulated on elements and faces only.");
}

double ShelfFlux::total_depth(const mfem::Vector& state, double depth) const {
    const double h = depth + state(0);
    if (std::isnan(h))
        throw ModelBreak("The state is not a number: a run became unstable.");
    if (!(h > 0.0))
        throw ModelBreak("The sea ran dry: a depth of " + std::to_string(h) +
                                 " m, at a depth at rest of " + std::to_string(depth) + " m.");
    return h;
}

mfem::real_t ShelfFlux::ComputeFlux(const mfem::Vector& state, mfem::ElementTransformation& Tr,
                                    mfem::DenseMatrix& flux) const {
    return volume_flux(state, depth_at(Tr), flux);
}

double ShelfFlux::volume_flux(const mfem::Vector& state, double H, mfem::DenseMatrix& flux) const {
    const double eta = state(0), qx = state(1), qy = state(2);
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
    normal_jacobian(state, normal, depth_at(Tr), JDotN);
}

void ShelfFlux::normal_jacobian(const mfem::Vector& state, const mfem::Vector& normal,
                                double H, mfem::DenseMatrix& JDotN) const {
    const double qx = state(1), qy = state(2);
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
    return flux_at(state1, state2, normal, shelf_.depth_at(Tr), flux);
}

double ExactRusanov::flux_at(const mfem::Vector& state1, const mfem::Vector& state2,
                             const mfem::Vector& normal, double H, mfem::Vector& flux) const {
    double data1[EQUATIONS], data2[EQUATIONS];
    mfem::Vector f1(data1, EQUATIONS), f2(data2, EQUATIONS);
    const double s1 = shelf_.normal_flux(state1, normal, H, f1);
    const double s2 = shelf_.normal_flux(state2, normal, H, f2);
    const double lambda = std::max(s1, s2), length = std::sqrt(normal * normal);
    flux.SetSize(EQUATIONS);
    for (int i = 0; i < EQUATIONS; ++i)
        flux(i) = 0.5 * (f1(i) + f2(i)) + 0.5 * lambda * length * (state1(i) - state2(i));
    return lambda;
}

void ExactRusanov::derivative(int side, const mfem::Vector& state1, const mfem::Vector& state2,
                              const mfem::Vector& normal, double H,
                              mfem::DenseMatrix& grad) const {
    double d1[EQUATIONS], d2[EQUATIONS];
    const double s1 = shelf_.speed(state1, normal, H, d1);
    const double s2 = shelf_.speed(state2, normal, H, d2);
    const double lambda = std::max(s1, s2), length = std::sqrt(normal * normal);
    shelf_.normal_jacobian(side == 1 ? state1 : state2, normal, H, grad);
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
}

void ExactRusanov::Grad(int side, const mfem::Vector& state1, const mfem::Vector& state2,
                        const mfem::Vector& normal, mfem::FaceElementTransformations& Tr,
                        mfem::DenseMatrix& grad) const {
    derivative(side, state1, state2, normal, shelf_.depth_at(Tr), grad);
    // MFEM's HyperbolicFormIntegrator::AssembleFaceGrad adds the second
    // side's block with the sign of the first's, where the face residual has
    // the opposite: the derivative it is given for the second side must be
    // negated for the gradient it assembles to be the residual's.
    if (side == 2) grad.Neg();
}

namespace {

// A sink that assembles the local matrices into a sparse matrix.
class Assembled : public MatrixSink {
public:
    explicit Assembled(mfem::SparseMatrix& J) : J_(J) {}
    void add(const mfem::Array<int>& vdofs, const mfem::DenseMatrix& elmat) override {
        J_.AddSubMatrix(vdofs, vdofs, elmat);
    }

private:
    mfem::SparseMatrix& J_;
};

// A sink that applies the local matrices, or their transposes, to a vector
// and adds the products to another.
class Applied : public MatrixSink {
public:
    Applied(const mfem::Vector& v, bool transpose, mfem::Vector& out)
        : v_(v), transpose_(transpose), out_(out) {}
    void add(const mfem::Array<int>& vdofs, const mfem::DenseMatrix& elmat) override {
        v_.GetSubVector(vdofs, local_);
        product_.SetSize(local_.Size());
        if (transpose_) elmat.MultTranspose(local_, product_);
        else elmat.Mult(local_, product_);
        out_.AddElementVector(vdofs, product_);
    }

private:
    const mfem::Vector& v_;
    bool transpose_;
    mfem::Vector& out_;
    mfem::Vector local_, product_;
};

// The three-stage strong-stability-preserving Runge-Kutta step's weights:
// u1 = u + dt F(u); u2 = 3/4 u + 1/4 (u1 + dt F(u1)); u+ = 1/3 u + 2/3 (u2 + dt F(u2)).

}  // namespace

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

void Evaluator::sea_solve(const mfem::Vector& b, mfem::Vector& x) {
    x.SetSize(b.Size());
    x = 0.0;
    cg_.Mult(b, x);
    if (!cg_.GetConverged())
        throw std::runtime_error("A mass solve on the continuous sea space did not converge.");
}

void Evaluator::residual(const mfem::Vector& u, bool sources, mfem::Vector& r) {
    const int size = model_.dg_space_->GetVSize();
    if (u.Size() != size)
        throw std::invalid_argument("The state has " + std::to_string(u.Size()) +
                                    " entries, not the " + std::to_string(size) + " expected.");
    r.SetSize(size);
    r = 0.0;
    flux_terms(u, r);
    wall_terms(u, r);
    if (sources) source_terms(u, &r, nullptr);
}

void Evaluator::flux_terms(const mfem::Vector& u, mfem::Vector& r) {
    const ShallowWater& m = model_;
    const int dof = m.dg_shape_.Width(), points = m.dg_shape_.Height();
    const int width = dof * EQUATIONS;
    const int face_points = static_cast<int>(m.face_weight_.size());
    const ShelfFlux& shelf = *m.flux_;
    const ExactRusanov& rusanov = *m.rusanov_;
    shape_.SetSize(dof);
    state1_.SetSize(EQUATIONS);
    state2_.SetSize(EQUATIONS);
    flux_normal_.SetSize(EQUATIONS);
    flux_.SetSize(EQUATIONS, 2);
    // The elements: (F(u), grad v), as MFEM's integrator adds it.
    elfun_.SetSize(width);
    elvect_.SetSize(width);
    for (std::size_t n = 0; n < m.sea_elements_.size(); ++n) {
        const mfem::Array<int> vdofs(const_cast<int*>(m.element_vdofs_.data() + n * width), width);
        u.GetSubVector(vdofs, elfun_);
        elvect_ = 0.0;
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        const int start = m.depth_.element_start[m.sea_elements_[n]];
        for (int k = 0; k < points; ++k) {
            const std::size_t at = n * points + k;
            m.dg_shape_.GetRow(k, shape_);
            U.MultTranspose(shape_, state1_);
            shelf.volume_flux(state1_, m.depth_.element_depth[start + k], flux_);
            const mfem::DenseMatrix dshape(const_cast<double*>(m.element_dshape_.data() + at * dof * 2),
                                           dof, 2);
            mfem::AddMult_a_ABt(m.weight_[at], dshape, flux_, R);
        }
        r.AddElementVector(vdofs, elvect_);
    }
    // The faces between two sea elements: the numerical flux, out of the first.
    elfun_.SetSize(2 * width);
    elvect_.SetSize(2 * width);
    both_.SetSize(2 * width);
    for (std::size_t j = 0; j < m.interior_.size(); ++j) {
        const int n1 = m.face_elements_[2 * j], n2 = m.face_elements_[2 * j + 1];
        for (int i = 0; i < width; ++i) {
            both_[i] = m.element_vdofs_[n1 * width + i];
            both_[width + i] = m.element_vdofs_[n2 * width + i];
        }
        u.GetSubVector(both_, elfun_);
        elvect_ = 0.0;
        const mfem::DenseMatrix U1(elfun_.GetData(), dof, EQUATIONS);
        const mfem::DenseMatrix U2(elfun_.GetData() + width, dof, EQUATIONS);
        mfem::DenseMatrix R1(elvect_.GetData(), dof, EQUATIONS);
        mfem::DenseMatrix R2(elvect_.GetData() + width, dof, EQUATIONS);
        for (int k = 0; k < face_points; ++k) {
            const std::size_t at = j * face_points + k;
            const mfem::Vector shape1(const_cast<double*>(m.face_shape1_.data() + at * dof), dof);
            const mfem::Vector shape2(const_cast<double*>(m.face_shape2_.data() + at * dof), dof);
            const mfem::Vector normal(const_cast<double*>(m.face_normal_.data() + at * 2), 2);
            U1.MultTranspose(shape1, state1_);
            U2.MultTranspose(shape2, state2_);
            rusanov.flux_at(state1_, state2_, normal, m.face_depth_[at], flux_normal_);
            mfem::AddMult_a_VWt(-m.face_weight_[k], shape1, flux_normal_, R1);
            mfem::AddMult_a_VWt(+m.face_weight_[k], shape2, flux_normal_, R2);
        }
        r.AddElementVector(both_, elvect_);
    }
}

void Evaluator::wall_terms(const mfem::Vector& u, mfem::Vector& r) {
    const ShallowWater& m = model_;
    const int dof = m.dg_shape_.Width(), width = dof * EQUATIONS;
    const int face_points = static_cast<int>(m.face_weight_.size());
    const ExactRusanov& rusanov = *m.rusanov_;
    state1_.SetSize(EQUATIONS);
    state2_.SetSize(EQUATIONS);
    flux_normal_.SetSize(EQUATIONS);
    elfun_.SetSize(width);
    elvect_.SetSize(width);
    for (std::size_t j = 0; j < m.wall_element_.size(); ++j) {
        const int n = m.wall_element_[j];
        const mfem::Array<int> vdofs(const_cast<int*>(m.element_vdofs_.data() + n * width), width);
        u.GetSubVector(vdofs, elfun_);
        elvect_ = 0.0;
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        for (int k = 0; k < face_points; ++k) {
            const std::size_t at = j * face_points + k;
            const mfem::Vector shape(const_cast<double*>(m.wall_shape_.data() + at * dof), dof);
            const mfem::Vector normal(const_cast<double*>(m.wall_normal_.data() + at * 2), 2);
            U.MultTranspose(shape, state1_);
            mirror(state1_, normal, state2_);
            rusanov.flux_at(state1_, state2_, normal, m.wall_depth_[at], flux_normal_);
            mfem::AddMult_a_VWt(-m.face_weight_[k], shape, flux_normal_, R);
        }
        r.AddElementVector(vdofs, elvect_);
    }
}

void Evaluator::residual_by_mfem(const mfem::Vector& u, bool sources, mfem::Vector& r) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::Mesh& mesh = model_.mesh_;
    if (u.Size() != fes.GetVSize())
        throw std::invalid_argument("The state has " + std::to_string(u.Size()) +
                                    " entries, not the " + std::to_string(fes.GetVSize()) +
                                    " expected.");
    r.SetSize(fes.GetVSize());
    r = 0.0;
    for (int e : model_.sea_elements_) {
        element_vdofs(fes, e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        mesh.GetElementTransformation(e, &T_);
        integrator_->AssembleElementVector(*fes.GetFE(e), T_, elfun_, elvect_);
        r.AddElementVector(vdofs_, elvect_);
    }
    for (int f : model_.interior_) {
        mesh.GetFaceElementTransformations(f, face_, T1_, T2_);
        element_vdofs(fes, face_.Elem1No, vdofs_);
        element_vdofs(fes, face_.Elem2No, vdofs2_);
        both_ = vdofs_;
        both_.Append(vdofs2_);
        u.GetSubVector(both_, elfun_);
        integrator_->AssembleFaceVector(*fes.GetFE(face_.Elem1No), *fes.GetFE(face_.Elem2No),
                                        face_, elfun_, elvect_);
        r.AddElementVector(both_, elvect_);
    }
    walls(u, &r, nullptr);
    if (sources) source_terms(u, &r, nullptr);
}

void Evaluator::walls(const mfem::Vector& u, mfem::Vector* r, MatrixSink* sink) {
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
        element_vdofs(fes, e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        elvect_.SetSize(dof * EQUATIONS);
        elvect_ = 0.0;
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        if (sink) {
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
            if (r) {
                rusanov.Eval(s1, s2, normal, face_, fn);
                mfem::AddMult_a_VWt(-ip.weight, shape, fn, R);
            }
            if (sink) {
                const double H = model_.flux_->depth_at(face_);
                rusanov.derivative(1, s1, s2, normal, H, G1);
                rusanov.derivative(2, s1, s2, normal, H, G2);
                // d image / d state: the identity with the transport reflected.
                const double nn = normal * normal;
                reflect = 0.0;
                reflect(0, 0) = 1.0;
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        reflect(1 + a, 1 + b) =
                            (a == b ? 1.0 : 0.0) - 2.0 * normal(a) * normal(b) / nn;
                mfem::Mult(G2, reflect, G);
                G += G1;
                for (int c = 0; c < EQUATIONS; ++c)
                    for (int d = 0; d < EQUATIONS; ++d)
                        for (int i = 0; i < dof; ++i)
                            for (int j = 0; j < dof; ++j)
                                elmat_(i + c * dof, j + d * dof) -=
                                    ip.weight * G(c, d) * shape(i) * shape(j);
            }
        }
        if (r) r->AddElementVector(vdofs_, elvect_);
        if (sink) sink->add(vdofs_, elmat_);
    }
}

void Evaluator::source_terms(const mfem::Vector& u, mfem::Vector* r, MatrixSink* sink) {
    const Physics& physics = model_.physics_;
    const DepthTable& depth = model_.depth_;
    const mfem::DenseMatrix& shapes = model_.dg_shape_;
    const int points = shapes.Height(), dof = shapes.Width();
    const double g = physics.gravity, f = physics.coriolis, friction = physics.friction;
    const int width = dof * EQUATIONS;
    mfem::Vector shape(dof), state(EQUATIONS);
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        const int e = model_.sea_elements_[n];
        const mfem::Array<int> vdofs(const_cast<int*>(model_.element_vdofs_.data() + n * width),
                                     width);
        u.GetSubVector(vdofs, elfun_);
        const mfem::DenseMatrix U(elfun_.GetData(), dof, EQUATIONS);
        elvect_.SetSize(dof * EQUATIONS);
        elvect_ = 0.0;
        mfem::DenseMatrix R(elvect_.GetData(), dof, EQUATIONS);
        if (sink) {
            elmat_.SetSize(dof * EQUATIONS);
            elmat_ = 0.0;
        }
        const int start = depth.element_start[e];
        for (int k = 0; k < points; ++k) {
            shapes.GetRow(k, shape);
            const double w = model_.weight_[n * points + k];
            const double dx = depth.element_dx[start + k] / KM;
            const double dy = depth.element_dy[start + k] / KM;
            if (r) {
                U.MultTranspose(shape, state);
                const double sx = g * state(0) * dx + f * state(2) - friction * state(1);
                const double sy = g * state(0) * dy - f * state(1) - friction * state(2);
                for (int i = 0; i < dof; ++i) {
                    R(i, 1) += w * sx * shape(i);
                    R(i, 2) += w * sy * shape(i);
                }
            }
            if (sink) {
                const double ds[2][EQUATIONS] = {{g * dx, -friction, f}, {g * dy, -f, -friction}};
                for (int c = 1; c < EQUATIONS; ++c)
                    for (int d = 0; d < EQUATIONS; ++d)
                        for (int i = 0; i < dof; ++i)
                            for (int j = 0; j < dof; ++j)
                                elmat_(i + c * dof, j + d * dof) +=
                                    w * ds[c - 1][d] * shape(i) * shape(j);
            }
        }
        if (r) r->AddElementVector(vdofs, elvect_);
        if (sink) sink->add(vdofs, elmat_);
    }
}

void Evaluator::rate(const mfem::Vector& u, const mfem::Vector* tau, mfem::Vector& dudt,
                     double wind_scale) {
    residual(u, true, residual_);
    dudt.SetSize(residual_.Size());
    model_.mass_inverse_matrix_->Mult(residual_, dudt);
    if (tau) model_.wind_->AddMult(*tau, dudt, wind_scale);
}

void Evaluator::linearize(const mfem::Vector& u, bool sources, MatrixSink& sink) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::Mesh& mesh = model_.mesh_;
    for (int e : model_.sea_elements_) {
        element_vdofs(fes, e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        mesh.GetElementTransformation(e, &T_);
        integrator_->AssembleElementGrad(*fes.GetFE(e), T_, elfun_, elmat_);
        sink.add(vdofs_, elmat_);
    }
    for (int f : model_.interior_) {
        mesh.GetFaceElementTransformations(f, face_, T1_, T2_);
        element_vdofs(fes, face_.Elem1No, vdofs_);
        element_vdofs(fes, face_.Elem2No, vdofs2_);
        both_ = vdofs_;
        both_.Append(vdofs2_);
        u.GetSubVector(both_, elfun_);
        integrator_->AssembleFaceGrad(*fes.GetFE(face_.Elem1No), *fes.GetFE(face_.Elem2No), face_,
                                      elfun_, elmat_);
        sink.add(both_, elmat_);
    }
    walls(u, nullptr, &sink);
    if (sources) source_terms(u, nullptr, &sink);
}

std::unique_ptr<mfem::SparseMatrix> Evaluator::gradient(const mfem::Vector& u, bool sources) {
    auto J = std::make_unique<mfem::SparseMatrix>(model_.dg_space_->GetVSize());
    Assembled sink(*J);
    linearize(u, sources, sink);
    J->Finalize();
    return J;
}

void Evaluator::gradient_apply(const mfem::Vector& u, const mfem::Vector& v, bool transpose,
                               mfem::Vector& out) {
    out.SetSize(u.Size());
    out = 0.0;
    Applied sink(v, transpose, out);
    linearize(u, true, sink);
}

void Evaluator::tangent_rate(const mfem::Vector& u, const mfem::Vector& du,
                             const mfem::Vector* dtau, mfem::Vector& out, double wind_scale) {
    gradient_apply(u, du, false, work_);
    out.SetSize(work_.Size());
    model_.mass_inverse_matrix_->Mult(work_, out);
    if (dtau) model_.wind_->AddMult(*dtau, out, wind_scale);
}

double Evaluator::wind_at(double t) const {
    return model_.physics_.wind_time > 0.0 ? std::exp(-t / model_.physics_.wind_time) : 1.0;
}

void Evaluator::run(mfem::Vector& u, const mfem::Vector* tau, int steps, double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    if (!(dt > 0.0) && steps > 0) throw std::invalid_argument("A time step must be positive.");
    for (int n = 0; n < steps; ++n) {
        // The stages at t, t + dt and t + dt/2, the wind decaying through them.
        const double t = n * dt;
        rate(u, tau, rate_, wind_at(t));
        stage1_ = u;
        stage1_.Add(dt, rate_);
        rate(stage1_, tau, rate_, wind_at(t + dt));
        stage2_ = stage1_;
        stage2_.Add(dt, rate_);
        stage2_ *= 0.25;
        stage2_.Add(0.75, u);
        rate(stage2_, tau, rate_, wind_at(t + 0.5 * dt));
        stage2_.Add(dt, rate_);
        u *= 1.0 / 3.0;
        u.Add(2.0 / 3.0, stage2_);
    }
    // The state returned passes what every stage's does: every number finite,
    // and the depth positive at every point of the rules, which the flux's
    // terms check.
    if (steps > 0) {
        if (u.CheckFinite() > 0)
            throw ModelBreak("The state is not a number: a run became unstable.");
        residual(u, false, residual_);
    }
}

void Evaluator::tangent_run(mfem::Vector& u, mfem::Vector& du, const mfem::Vector* tau,
                            const mfem::Vector* dtau, int steps, double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    mfem::Vector u1, u2, du1, du2, rate, drate;
    for (int n = 0; n < steps; ++n) {
        const double t = n * dt;
        this->rate(u, tau, rate, wind_at(t));
        tangent_rate(u, du, dtau, drate, wind_at(t));
        u1 = u;
        u1.Add(dt, rate);
        du1 = du;
        du1.Add(dt, drate);
        this->rate(u1, tau, rate, wind_at(t + dt));
        tangent_rate(u1, du1, dtau, drate, wind_at(t + dt));
        u2 = u1;
        u2.Add(dt, rate);
        u2 *= 0.25;
        u2.Add(0.75, u);
        du2 = du1;
        du2.Add(dt, drate);
        du2 *= 0.25;
        du2.Add(0.75, du);
        this->rate(u2, tau, rate, wind_at(t + 0.5 * dt));
        tangent_rate(u2, du2, dtau, drate, wind_at(t + 0.5 * dt));
        u2.Add(dt, rate);
        du2.Add(dt, drate);
        u *= 1.0 / 3.0;
        u.Add(2.0 / 3.0, u2);
        du *= 1.0 / 3.0;
        du.Add(2.0 / 3.0, du2);
    }
}

void Evaluator::adjoint_run(const mfem::Vector& u0, const mfem::Vector* tau, mfem::Vector& ubar,
                            mfem::Vector& taubar, int steps, double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    const mfem::SparseMatrix& Minv = *model_.mass_inverse_matrix_;
    const mfem::SparseMatrix& W = *model_.wind_;
    // The forcing's cotangent, on the DG space, turned into the wind's at the end.
    mfem::Vector wbar(u0.Size());
    wbar = 0.0;
    // Checkpoints every `every` steps: the states at those steps. A step is
    // a run of one from its start, at its own time.
    const int every = std::max(1, static_cast<int>(std::ceil(std::sqrt(double(steps)))));
    std::vector<mfem::Vector> checkpoints;
    mfem::Vector u = u0;
    auto advance = [&](mfem::Vector& state, int n) {
        // One step from time n dt: the wind scaled as the run would scale it.
        const double t = n * dt;
        rate(state, tau, rate_, wind_at(t));
        stage1_ = state;
        stage1_.Add(dt, rate_);
        rate(stage1_, tau, rate_, wind_at(t + dt));
        stage2_ = stage1_;
        stage2_.Add(dt, rate_);
        stage2_ *= 0.25;
        stage2_.Add(0.75, state);
        rate(stage2_, tau, rate_, wind_at(t + 0.5 * dt));
        stage2_.Add(dt, rate_);
        state *= 1.0 / 3.0;
        state.Add(2.0 / 3.0, stage2_);
    };
    for (int n = 0; n < steps; ++n) {
        if (n % every == 0) checkpoints.push_back(u);
        if (n + 1 < steps) advance(u, n);
    }
    // Back through the segments, the last first, each recomputed from its
    // checkpoint with every step's starting state kept.
    std::vector<mfem::Vector> starts;
    mfem::Vector u1, u2, rate, ub, ub1, ub2, scaled(u0.Size()), back;
    for (int segment = static_cast<int>(checkpoints.size()) - 1; segment >= 0; --segment) {
        const int first = segment * every, last = std::min(steps, first + every);
        starts.clear();
        mfem::Vector state = checkpoints[segment];
        for (int n = first; n < last; ++n) {
            starts.push_back(state);
            if (n + 1 < last) advance(state, n);
        }
        for (int n = last - 1; n >= first; --n) {
            const mfem::Vector& s = starts[n - first];
            const double t = n * dt;
            // The stages of this step.
            this->rate(s, tau, rate, wind_at(t));
            u1 = s;
            u1.Add(dt, rate);
            this->rate(u1, tau, rate, wind_at(t + dt));
            u2 = u1;
            u2.Add(dt, rate);
            u2 *= 0.25;
            u2.Add(0.75, s);
            // The rate's derivative is M^-1 J, its transpose J^T M^-T.
            // u+ = 1/3 u + 2/3 u2 + 2/3 dt F(u2)
            ub2 = ubar;
            ub2 *= 2.0 / 3.0;
            Minv.MultTranspose(ubar, scaled);
            gradient_apply(u2, scaled, true, back);
            ub2.Add(2.0 / 3.0 * dt, back);
            wbar.Add(2.0 / 3.0 * dt * wind_at(t + 0.5 * dt), ubar);
            ub = ubar;
            ub *= 1.0 / 3.0;
            // u2 = 3/4 u + 1/4 u1 + 1/4 dt F(u1)
            ub.Add(0.75, ub2);
            ub1 = ub2;
            ub1 *= 0.25;
            Minv.MultTranspose(ub2, scaled);
            gradient_apply(u1, scaled, true, back);
            ub1.Add(0.25 * dt, back);
            wbar.Add(0.25 * dt * wind_at(t + dt), ub2);
            // u1 = u + dt F(u)
            ub.Add(1.0, ub1);
            Minv.MultTranspose(ub1, scaled);
            gradient_apply(s, scaled, true, back);
            ub.Add(dt, back);
            wbar.Add(dt * wind_at(t), ub1);
            ubar = ub;
        }
    }
    taubar.SetSize(W.Width());
    W.MultTranspose(wbar, taubar);
}

void Evaluator::linear_run(mfem::Vector& u, const mfem::Vector* tau, int steps, double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    const mfem::SparseMatrix& L = *model_.linear_;
    mfem::Vector forcing(u.Size());
    forcing = 0.0;
    if (tau) model_.wind_->Mult(*tau, forcing);
    rate_.SetSize(u.Size());
    for (int n = 0; n < steps; ++n) {
        const double t = n * dt;
        L.Mult(u, rate_);
        rate_.Add(wind_at(t), forcing);
        stage1_ = u;
        stage1_.Add(dt, rate_);
        L.Mult(stage1_, rate_);
        rate_.Add(wind_at(t + dt), forcing);
        stage2_ = stage1_;
        stage2_.Add(dt, rate_);
        stage2_ *= 0.25;
        stage2_.Add(0.75, u);
        L.Mult(stage2_, rate_);
        rate_.Add(wind_at(t + 0.5 * dt), forcing);
        stage2_.Add(dt, rate_);
        u *= 1.0 / 3.0;
        u.Add(2.0 / 3.0, stage2_);
    }
}

void Evaluator::linear_run_transpose(mfem::Vector& ubar, mfem::Vector& taubar, int steps,
                                     double dt) {
    if (steps < 0) throw std::invalid_argument("A run cannot have fewer than no steps.");
    const mfem::SparseMatrix& L = *model_.linear_;
    mfem::Vector wbar(ubar.Size()), ub, ub1, ub2, back(ubar.Size());
    wbar = 0.0;
    // The steps transposed, the last first: the wind's scale is the step's.
    for (int n = steps - 1; n >= 0; --n) {
        const double t = n * dt;
        // u+ = 1/3 u + 2/3 (u2 + dt (L u2 + s w))
        ub2 = ubar;
        ub2 *= 2.0 / 3.0;
        L.MultTranspose(ubar, back);
        ub2.Add(2.0 / 3.0 * dt, back);
        wbar.Add(2.0 / 3.0 * dt * wind_at(t + 0.5 * dt), ubar);
        ub = ubar;
        ub *= 1.0 / 3.0;
        // u2 = 3/4 u + 1/4 (u1 + dt (L u1 + s w))
        ub.Add(0.75, ub2);
        ub1 = ub2;
        ub1 *= 0.25;
        L.MultTranspose(ub2, back);
        ub1.Add(0.25 * dt, back);
        wbar.Add(0.25 * dt * wind_at(t + dt), ub2);
        // u1 = u + dt (L u + s w)
        ub.Add(1.0, ub1);
        L.MultTranspose(ub1, back);
        ub.Add(dt, back);
        wbar.Add(dt * wind_at(t), ub1);
        ubar = ub;
    }
    taubar.SetSize(model_.wind_->Width());
    model_.wind_->MultTranspose(wbar, taubar);
}

void Evaluator::project(const mfem::Vector& u, int component, mfem::Vector& sea_values) {
    const mfem::FiniteElementSpace& fes = *model_.dg_space_;
    mfem::FiniteElementSpace& h1 = model_.hierarchy_.space(model_.hierarchy_.levels() - 1);
    const mfem::DenseMatrix &dg = model_.dg_shape_, &cg = model_.h1_shape_;
    const int points = dg.Height(), dof = dg.Width();
    mfem::Vector load(h1.GetVSize()), values(points), local(cg.Width());
    load = 0.0;
    mfem::Array<int> dofs;
    for (std::size_t n = 0; n < model_.sea_elements_.size(); ++n) {
        const int e = model_.sea_elements_[n];
        element_vdofs(fes, e, vdofs_);
        u.GetSubVector(vdofs_, elfun_);
        const mfem::Vector part(elfun_.GetData() + component * dof, dof);
        dg.Mult(part, values);
        for (int k = 0; k < points; ++k) values(k) *= model_.weight_[n * points + k];
        cg.MultTranspose(values, local);
        element_dofs(h1, e, dofs);
        load.AddElementVector(dofs, local);
    }
    const rf::Subset& sea = model_.sea_;
    mfem::Vector b(sea.size());
    for (int k = 0; k < sea.size(); ++k) b(k) = load(sea.dofs[k]);
    sea_solve(b, sea_values);
}

void Evaluator::project_transpose(const mfem::Vector* fields[3], mfem::Vector& u) {
    // The projection is M_s^-1 E^T M_DG: its transpose M_DG E M_s^-1.
    mfem::Vector solved[3];
    for (int c = 0; c < EQUATIONS; ++c) sea_solve(*fields[c], solved[c]);
    mfem::Vector copied;
    model_.copy_in(solved[0], solved[1], solved[2], copied);
    u.SetSize(copied.Size());
    model_.dg_mass_->Mult(copied, u);
}

void Evaluator::balance(const mfem::Vector& eta, mfem::Vector& qx, mfem::Vector& qy) {
    if (model_.physics_.coriolis == 0.0)
        throw std::invalid_argument("A balance needs the Coriolis parameter, which is zero.");
    mfem::Vector load;
    load.SetSize(eta.Size());
    model_.balance_x_->Mult(eta, load);
    sea_solve(load, qx);
    model_.balance_y_->Mult(eta, load);
    sea_solve(load, qy);
}

void Evaluator::balance_transpose(const mfem::Vector& qx, const mfem::Vector& qy,
                                  mfem::Vector& eta) {
    if (model_.physics_.coriolis == 0.0)
        throw std::invalid_argument("A balance needs the Coriolis parameter, which is zero.");
    mfem::Vector solved;
    eta.SetSize(qx.Size());
    sea_solve(qx, solved);
    model_.balance_x_->MultTranspose(solved, eta);
    sea_solve(qy, solved);
    model_.balance_y_->AddMultTranspose(solved, eta);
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
        if (e1 < 0 || e2 < 0) {
            if (mesh_.GetAttribute(e1 < 0 ? e2 : e1) == rf::SEA)
                throw std::logic_error("A sea element has a boundary face: the mesh must be periodic.");
            continue;
        }
        const bool sea1 = mesh_.GetAttribute(e1) == rf::SEA, sea2 = mesh_.GetAttribute(e2) == rf::SEA;
        if (sea1 && sea2) interior_.push_back(f);
        else if (sea1 || sea2) coast_.emplace_back(f, sea1);
    }

    // The coast potential as a continuous function, and the depth at rest.
    mfem::GridFunction potential(&h1);
    potential = 0.0;
    for (int k = 0; k < sea_.size(); ++k) potential(sea_.dofs[k]) = psi(k);
    const double drop = physics.deep - physics.coast;
    const mfem::IntegrationRule* element_rule = &rule(mfem::Geometry::SQUARE, 2 * order_ + offset_);
    const int points = element_rule->GetNPoints();
    depth_.element_points = points;
    depth_.face_points = rule(mfem::Geometry::SEGMENT, 2 * order_ + offset_).GetNPoints();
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
        dg_fe.CalcShape(element_rule->IntPoint(k), shape);
        dg_shape_.SetRow(k, shape);
        shape.SetSize(h1_dof);
        h1_fe.CalcShape(element_rule->IntPoint(k), shape);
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
            const mfem::IntegrationPoint& ip = element_rule->IntPoint(k);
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
        mass_.push_back(mass);
        mfem::DenseMatrixInverse inverse(mass);
        mass_inverse_.emplace_back();
        inverse.GetInverseMatrix(mass_inverse_.back());
        element_dofs(h1, e, dofs);
        full_mass.AddSubMatrix(dofs, dofs, local_mass);
    }
    full_mass.Finalize();
    sea_mass_ = rf::submatrix(full_mass, sea_, sea_);

    // The DG mass matrix and its inverse as block-diagonal sparse matrices;
    // the wind's operator, W tau = M^-1 int phi tau / rho, on the transports;
    // the balance's loads, int phi (gH/f) k x grad eta.
    const int n_dg = dg_space_->GetVSize(), n_sea = sea_.size();
    dg_mass_ = std::make_unique<mfem::SparseMatrix>(n_dg);
    mass_inverse_matrix_ = std::make_unique<mfem::SparseMatrix>(n_dg);
    wind_ = std::make_unique<mfem::SparseMatrix>(n_dg, 2 * n_sea);
    mfem::SparseMatrix full_x(h1.GetVSize()), full_y(h1.GetVSize());
    const bool balanced = physics.coriolis != 0.0;
    mfem::Array<int> vdofs, rows(dg_dof), columns(h1_dof);
    mfem::DenseMatrix coupling(dg_dof, h1_dof), forced(dg_dof, h1_dof), dshape(h1_dof, 2);
    mfem::DenseMatrix bx(h1_dof), by(h1_dof);
    mfem::Vector h1_row(h1_dof);
    for (std::size_t n = 0; n < sea_elements_.size(); ++n) {
        const int e = sea_elements_[n];
        element_vdofs(*dg_space_, e, vdofs);
        element_dofs(h1, e, dofs);
        for (int c = 0; c < EQUATIONS; ++c) {
            for (int i = 0; i < dg_dof; ++i) rows[i] = vdofs[c * dg_dof + i];
            dg_mass_->AddSubMatrix(rows, rows, mass_[n]);
            mass_inverse_matrix_->AddSubMatrix(rows, rows, mass_inverse_[n]);
        }
        coupling = 0.0;
        bx = 0.0;
        by = 0.0;
        mesh_.GetElementTransformation(e, &T);
        const int start = depth_.element_start[e];
        for (int k = 0; k < points; ++k) {
            const double w = weight_[n * points + k];
            for (int i = 0; i < dg_dof; ++i)
                for (int j = 0; j < h1_dof; ++j)
                    coupling(i, j) += w * dg_shape_(k, i) * h1_shape_(k, j) / physics.density;
            if (balanced) {
                const mfem::IntegrationPoint& ip = element_rule->IntPoint(k);
                T.SetIntPoint(&ip);
                h1_fe.CalcPhysDShape(T, dshape);
                const double scale = physics.gravity * depth_.element_depth[start + k] /
                                     (physics.coriolis * KM);
                for (int i = 0; i < h1_dof; ++i)
                    for (int j = 0; j < h1_dof; ++j) {
                        bx(i, j) -= w * scale * h1_shape_(k, i) * dshape(j, 1);
                        by(i, j) += w * scale * h1_shape_(k, i) * dshape(j, 0);
                    }
            }
        }
        mfem::Mult(mass_inverse_[n], coupling, forced);
        for (int j = 0; j < h1_dof; ++j) columns[j] = sea_.local[dofs[j]];
        for (int c = 1; c < EQUATIONS; ++c) {
            for (int i = 0; i < dg_dof; ++i) rows[i] = vdofs[c * dg_dof + i];
            if (c == 2)
                for (int j = 0; j < h1_dof; ++j) columns[j] = n_sea + sea_.local[dofs[j]];
            wind_->AddSubMatrix(rows, columns, forced);
        }
        if (balanced) {
            full_x.AddSubMatrix(dofs, dofs, bx);
            full_y.AddSubMatrix(dofs, dofs, by);
        }
    }
    dg_mass_->Finalize();
    mass_inverse_matrix_->Finalize();
    wind_->Finalize();
    full_x.Finalize();
    full_y.Finalize();
    if (balanced) {
        balance_x_ = rf::submatrix(full_x, sea_, sea_);
        balance_y_ = rf::submatrix(full_y, sea_, sea_);
    }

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
    // The residual's tables, from the transformations MFEM's integrator
    // builds, at the points of the rules it takes.
    std::vector<int> sea_index(mesh_.GetNE(), -1);
    for (std::size_t n = 0; n < sea_elements_.size(); ++n)
        sea_index[sea_elements_[n]] = static_cast<int>(n);
    {
        mfem::DenseMatrix dshape(dg_dof, 2);
        for (int e : sea_elements_) {
            element_vdofs(*dg_space_, e, vdofs);
            if (vdofs.Size() != dg_dof * EQUATIONS)
                throw std::logic_error("A sea element's degrees of freedom are not the tables' count.");
            element_vdofs_.insert(element_vdofs_.end(), vdofs.begin(), vdofs.end());
            mesh_.GetElementTransformation(e, &T);
            for (int k = 0; k < points; ++k) {
                T.SetIntPoint(&element_rule->IntPoint(k));
                dg_space_->GetFE(e)->CalcPhysDShape(T, dshape);
                element_dshape_.insert(element_dshape_.end(), dshape.Data(),
                                       dshape.Data() + dg_dof * 2);
            }
        }
        const mfem::IntegrationRule& face_rule =
            rule(mfem::Geometry::SEGMENT, 2 * order_ + offset_);
        const int face_points = face_rule.GetNPoints();
        for (int k = 0; k < face_points; ++k) face_weight_.push_back(face_rule.IntPoint(k).weight);
        mfem::Vector shape1(dg_dof), shape2(dg_dof), normal(2);
        auto append = [](std::vector<double>& table, const mfem::Vector& v) {
            table.insert(table.end(), v.GetData(), v.GetData() + v.Size());
        };
        for (int f : interior_) {
            mesh_.GetFaceElementTransformations(f, face, T1, T2);
            face_elements_.push_back(sea_index[face.Elem1No]);
            face_elements_.push_back(sea_index[face.Elem2No]);
            const int start = depth_.face_start[f];
            for (int k = 0; k < face_points; ++k) {
                const mfem::IntegrationPoint& ip = face_rule.IntPoint(k);
                if (ip.index != k) throw std::logic_error("A face rule's points are out of order.");
                face.SetAllIntPoints(&ip);
                dg_space_->GetFE(face.Elem1No)->CalcShape(face.GetElement1IntPoint(), shape1);
                dg_space_->GetFE(face.Elem2No)->CalcShape(face.GetElement2IntPoint(), shape2);
                mfem::CalcOrtho(face.Jacobian(), normal);
                append(face_shape1_, shape1);
                append(face_shape2_, shape2);
                append(face_normal_, normal);
                face_depth_.push_back(depth_.face_depth[start + k]);
            }
        }
        for (const auto& [f, sea_first] : coast_) {
            mesh_.GetFaceElementTransformations(f, face, T1, T2);
            const int e = sea_first ? face.Elem1No : face.Elem2No;
            wall_element_.push_back(sea_index[e]);
            const int start = depth_.face_start[f];
            for (int k = 0; k < face_points; ++k) {
                face.SetAllIntPoints(&face_rule.IntPoint(k));
                dg_space_->GetFE(e)->CalcShape(
                    sea_first ? face.GetElement1IntPoint() : face.GetElement2IntPoint(), shape1);
                mfem::CalcOrtho(face.Jacobian(), normal);
                if (!sea_first) normal.Neg();
                append(wall_shape_, shape1);
                append(wall_normal_, normal);
                wall_depth_.push_back(depth_.face_depth[start + k]);
            }
        }
    }

    flux_ = std::make_unique<ShelfFlux>(physics_, depth_);
    rusanov_ = std::make_unique<ExactRusanov>(*flux_);

    // One evaluation in this thread first, so that anything MFEM builds on
    // first use is built before evaluators run concurrently.
    auto first = std::make_unique<Evaluator>(*this);
    mfem::Vector rest(size()), r;
    rest = 0.0;
    first->residual(rest, true, r);
    // The linear option: M^-1 times the residual's derivative at rest.
    const auto at_rest = first->gradient(rest, true);
    linear_.reset(mfem::Mult(*mass_inverse_matrix_, *at_rest));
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
            element_dofs(h1, e, dofs);
            full.GetSubVector(dofs, local);
            h1_at_nodes_.Mult(local, nodal);
            element_vdofs(*dg_space_, e, vdofs);
            for (int i = 0; i < dof; ++i) u(vdofs[c * dof + i]) = nodal(i);
        }
    }
}

void ShallowWater::copy_in_transpose(const mfem::Vector& u, mfem::Vector fields[3]) const {
    if (u.Size() != size())
        throw std::invalid_argument("The state has " + std::to_string(u.Size()) +
                                    " entries, not the " + std::to_string(size()) + " expected.");
    mfem::FiniteElementSpace& h1 = hierarchy_.space(hierarchy_.levels() - 1);
    mfem::Vector full(h1.GetVSize()), nodal(h1_at_nodes_.Height()), local(h1_at_nodes_.Width());
    mfem::Array<int> dofs, vdofs;
    const int dof = h1_at_nodes_.Height();
    for (int c = 0; c < EQUATIONS; ++c) {
        full = 0.0;
        for (int e : sea_elements_) {
            element_vdofs(*dg_space_, e, vdofs);
            for (int i = 0; i < dof; ++i) nodal(i) = u(vdofs[c * dof + i]);
            h1_at_nodes_.MultTranspose(nodal, local);
            element_dofs(h1, e, dofs);
            full.AddElementVector(dofs, local);
        }
        fields[c].SetSize(sea_.size());
        for (int k = 0; k < sea_.size(); ++k) fields[c](k) = full(sea_.dofs[k]);
    }
}

double ShallowWater::mass(const mfem::Vector& u) const {
    const int points = dg_shape_.Height(), dof = dg_shape_.Width();
    mfem::Array<int> vdofs;
    mfem::Vector local, values(points);
    double total = 0.0;
    for (std::size_t n = 0; n < sea_elements_.size(); ++n) {
        element_vdofs(*dg_space_, sea_elements_[n], vdofs);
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
        element_vdofs(*dg_space_, e, vdofs);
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
