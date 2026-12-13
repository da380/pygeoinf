#include "prior.hpp"

#include "layout.hpp"

#include <stdexcept>

namespace rf {

MaternPrior::MaternPrior(SobolevSpace& space, SobolevSpace& white, const OperatorFamily& family,
                         double eta, int covariance_power, const Rational& covariance_rational,
                         int factor_power, const Rational& factor_rational,
                         const SolveSettings& settings, std::function<double(double, double)> weight)
    : space_(space), white_(white), eta_(eta) {
    if (!(eta > 0.0)) throw std::invalid_argument("The amplitude eta must be positive.");
    if (covariance_power < 1 || factor_power < 1)
        throw std::invalid_argument(
            "The integer parts of the covariance's and the factor's powers must be at least "
            "one: the smoothness must be at least one.");
    if (&white.family() != &family || white.order() != 0.0)
        throw std::invalid_argument("The white-noise space is L^2 of the prior's own family.");
    const Hierarchy& hierarchy = family.hierarchy();
    if (&space.family().hierarchy() != &hierarchy)
        throw std::invalid_argument("The space and the prior must share one hierarchy.");
    const int fine = hierarchy.levels() - 1;
    const Subset& mine = hierarchy.subset(fine, family.domain());
    const Subset& theirs = hierarchy.subset(fine, space.family().domain());
    prior_of_space_.resize(mine.size());
    for (int d = 0; d < mine.size(); ++d) prior_of_space_[d] = theirs.local[mine.dofs[d]];
    space_of_prior_.resize(theirs.size());
    for (int s = 0; s < theirs.size(); ++s) space_of_prior_[s] = mine.local[theirs.dofs[s]];
    // A weighted prior's covariance is L L*; only an unweighted one has its
    // own covariance operator.
    if (!weight)
        covariance_ = std::make_unique<PowerOperator>(family, covariance_power,
                                                      covariance_rational, settings, nullptr);
    factor_ = std::make_unique<PowerOperator>(family, factor_power, factor_rational, settings,
                                              nullptr);
    if (weight) {
        // M_w on the prior's domain at the finest level.
        mfem::FiniteElementSpace& fes = hierarchy.space(fine);
        mfem::Mesh& mesh = *fes.GetMesh();
        mfem::Array<int> marker(mesh.attributes.Max());
        marker = 0;
        marker[SEA - 1] = 1;
        if (family.domain() == Domain::Torus && marker.Size() >= LAND) marker[LAND - 1] = 1;
        mfem::FunctionCoefficient coefficient(
            [&weight](const mfem::Vector& x) { return weight(x(0), x(1)); });
        mfem::BilinearForm form(&fes);
        form.AddDomainIntegrator(new mfem::MassIntegrator(coefficient), marker);
        form.Assemble(0);
        form.Finalize(0);
        std::unique_ptr<mfem::SparseMatrix> full(form.LoseMat());
        weighted_mass_ = submatrix(*full, mine, mine);
    }
}

mfem::Vector MaternPrior::load_to_prior(const mfem::Vector& load) const {
    mfem::Vector out(static_cast<int>(prior_of_space_.size()));
    for (std::size_t d = 0; d < prior_of_space_.size(); ++d)
        out(static_cast<int>(d)) = prior_of_space_[d] >= 0 ? load(prior_of_space_[d]) : 0.0;
    return out;
}

mfem::Vector MaternPrior::values_to_space(const mfem::Vector& values) const {
    mfem::Vector out(static_cast<int>(space_of_prior_.size()));
    for (std::size_t s = 0; s < space_of_prior_.size(); ++s)
        out(static_cast<int>(s)) = space_of_prior_[s] >= 0 ? values(space_of_prior_[s]) : 0.0;
    return out;
}

void MaternPrior::set_threads(int threads) {
    if (covariance_) covariance_->set_threads(threads);
    factor_->set_threads(threads);
}

Field MaternPrior::covariance(Field& x) { return covariance_of_load(space_.load(x)); }

Field MaternPrior::factor(Field& w) { return factor_of_values(white_.values(w)); }

Field MaternPrior::factor_adjoint(Field& x) { return factor_adjoint_of_load(space_.load(x)); }

Field MaternPrior::covariance_of_load(const mfem::Vector& load) const {
    if (weighted_mass_) {
        const Field w = factor_adjoint_of_load(load);
        return factor_of_values(w.values);
    }
    mfem::Vector u;
    covariance_->apply_load(load_to_prior(load), u);
    u *= eta_ * eta_;
    return space_.from_values(values_to_space(u));
}

Field MaternPrior::factor_of_values(const mfem::Vector& values) const {
    mfem::Vector u;
    factor_->apply_values(values, u);
    if (weighted_mass_) {
        mfem::Vector load(u.Size());
        weighted_mass_->Mult(u, load);
        white_.mass_solver().solve(load, u);
    }
    u *= eta_;
    return space_.from_values(values_to_space(u));
}

Field MaternPrior::factor_adjoint_of_load(const mfem::Vector& load) const {
    mfem::Vector u;
    mfem::Vector prior_load = load_to_prior(load);
    if (weighted_mass_) {
        mfem::Vector v;
        white_.mass_solver().solve(prior_load, v);
        weighted_mass_->Mult(v, prior_load);
    }
    factor_->apply_load(prior_load, u);
    u *= eta_;
    return white_.from_values(u);
}

}  // namespace rf
