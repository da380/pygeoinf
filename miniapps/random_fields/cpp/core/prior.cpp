#include "prior.hpp"

#include <stdexcept>

namespace rf {

MaternPrior::MaternPrior(SobolevSpace& space, SobolevSpace& white, const OperatorFamily& family,
                         double eta, int covariance_power, const Rational& covariance_rational,
                         int factor_power, const Rational& factor_rational,
                         const SolveSettings& settings)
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
    covariance_ = std::make_unique<PowerOperator>(family, covariance_power, covariance_rational,
                                                  settings, nullptr);
    factor_ = std::make_unique<PowerOperator>(family, factor_power, factor_rational, settings,
                                              nullptr);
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
    covariance_->set_threads(threads);
    factor_->set_threads(threads);
}

Field MaternPrior::covariance(Field& x) {
    mfem::Vector u;
    covariance_->apply_load(load_to_prior(space_.load(x)), u);
    u *= eta_ * eta_;
    return space_.from_values(values_to_space(u));
}

Field MaternPrior::factor(Field& w) {
    mfem::Vector u;
    factor_->apply_values(white_.values(w), u);
    u *= eta_;
    return space_.from_values(values_to_space(u));
}

Field MaternPrior::factor_adjoint(Field& x) {
    mfem::Vector u;
    factor_->apply_load(load_to_prior(space_.load(x)), u);
    u *= eta_;
    return white_.from_values(u);
}

}  // namespace rf
