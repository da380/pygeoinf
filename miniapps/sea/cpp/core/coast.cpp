#include "coast.hpp"

#include <cmath>
#include <stdexcept>

namespace rf {

SeaFunction::SeaFunction(const Hierarchy& hierarchy, const mfem::Vector& sea_values)
    : locator_(hierarchy, Domain::Sea), function_(&hierarchy.space(hierarchy.levels() - 1)) {
    const Subset& sea = hierarchy.subset(hierarchy.levels() - 1, Domain::Sea);
    if (sea_values.Size() != sea.size())
        throw std::invalid_argument("The values must be one per sea degree of freedom.");
    function_ = 0.0;
    for (int k = 0; k < sea.size(); ++k) function_(sea.dofs[k]) = sea_values(k);
}

bool SeaFunction::evaluate(double x, double y, double& value, double& gx, double& gy) const {
    int element;
    mfem::IntegrationPoint ip;
    if (!locator_.locate(x, y, element, ip)) {
        misses_.fetch_add(1);
        value = gx = gy = 0.0;
        return false;
    }
    mfem::Mesh& mesh = *locator_.space().GetMesh();
    // A transformation of its own: this is called from inside assemblies on
    // the same mesh, which hold the mesh's shared one.
    mfem::IsoparametricTransformation T;
    mesh.GetElementTransformation(element, &T);
    T.SetIntPoint(&ip);
    double g[2];
    mfem::Vector gradient(g, 2);
    function_.GetGradient(T, gradient);
    value = function_.GetValue(element, ip);
    gx = g[0];
    gy = g[1];
    return true;
}

CoastTensor::CoastTensor(const SeaFunction& potential, double length, double along, double band)
    : potential_(potential), length_(length) {
    if (!(length > 0.0 && along >= length && band > 0.0) || !std::isfinite(along) ||
        !std::isfinite(band) || !std::isfinite(length))
        throw std::invalid_argument(
            "The coast tensor needs 0 < length <= along-shore length and a positive band, "
            "all finite.");
    extra_ = (along * along - length * length) * band * band;
}

void CoastTensor::tensor(double x, double y, double* t) const {
    double value, gx, gy;
    potential_.evaluate(x, y, value, gx, gy);
    // grad^perp psi = (-gy, gx), along the coast.
    t[0] = length_ * length_ + extra_ * gy * gy;
    t[1] = -extra_ * gx * gy;
    t[2] = length_ * length_ + extra_ * gx * gx;
}

double CoastTensor::weight(double x, double y) const {
    double t[3];
    tensor(x, y, t);
    return std::pow(t[0] * t[2] - t[1] * t[1], 0.25) / length_;
}

}  // namespace rf
