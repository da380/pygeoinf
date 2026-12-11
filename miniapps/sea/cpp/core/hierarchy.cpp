#include "hierarchy.hpp"

#include "layout.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace rf {

namespace {

Subset make_subset(std::vector<int> dofs, int total) {
    std::sort(dofs.begin(), dofs.end());
    dofs.erase(std::unique(dofs.begin(), dofs.end()), dofs.end());
    Subset subset;
    subset.local.assign(total, -1);
    for (std::size_t k = 0; k < dofs.size(); ++k) subset.local[dofs[k]] = static_cast<int>(k);
    subset.dofs = std::move(dofs);
    return subset;
}

std::array<Subset, DOMAINS> subsets_of(const mfem::FiniteElementSpace& space,
                                       const std::vector<int>& coast) {
    const mfem::Mesh& mesh = *space.GetMesh();
    const int total = space.GetNDofs();
    std::vector<int> sea, all(total);
    mfem::Array<int> dofs;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        if (mesh.GetAttribute(e) != SEA) continue;
        space.GetElementDofs(e, dofs);
        sea.insert(sea.end(), dofs.begin(), dofs.end());
    }
    std::vector<char> on_coast(total, 0);
    for (int f : coast) {
        space.GetFaceDofs(f, dofs);
        for (int d : dofs) on_coast[d] = 1;
    }
    std::vector<int> interior;
    for (int d : sea)
        if (!on_coast[d]) interior.push_back(d);
    for (int d = 0; d < total; ++d) all[d] = d;
    return {make_subset(sea, total), make_subset(interior, total), make_subset(all, total)};
}

}  // namespace

std::unique_ptr<mfem::SparseMatrix> submatrix(const mfem::SparseMatrix& A, const Subset& rows,
                                              const Subset& columns, double tolerance) {
    const int* I = A.GetI();
    const int* J = A.GetJ();
    const double* V = A.GetData();
    const int m = rows.size(), n = columns.size();
    int* Ip = new int[m + 1];
    Ip[0] = 0;
    for (int r = 0; r < m; ++r) {
        const int row = rows.dofs[r];
        int count = 0;
        for (int k = I[row]; k < I[row + 1]; ++k)
            if (columns.local[J[k]] >= 0) ++count;
        Ip[r + 1] = Ip[r] + count;
    }
    int* Jp = new int[Ip[m]];
    double* Vp = new double[Ip[m]];
    for (int r = 0; r < m; ++r) {
        const int row = rows.dofs[r];
        int at = Ip[r];
        double largest = 0.0, dropped = 0.0;
        for (int k = I[row]; k < I[row + 1]; ++k) {
            largest = std::max(largest, std::abs(V[k]));
            const int c = columns.local[J[k]];
            if (c >= 0) {
                Jp[at] = c;
                Vp[at] = V[k];
                ++at;
            } else {
                dropped = std::max(dropped, std::abs(V[k]));
            }
        }
        if (tolerance >= 0.0 && dropped > tolerance * largest) {
            delete[] Ip;
            delete[] Jp;
            delete[] Vp;
            std::ostringstream message;
            message << "Restricting a matrix to a subset drops an entry of relative size "
                    << dropped / largest << " in row " << row << ".";
            throw std::runtime_error(message.str());
        }
    }
    auto result = std::make_unique<mfem::SparseMatrix>(Ip, Jp, Vp, m, n);
    result->SortColumnIndices();
    return result;
}

std::vector<int> coast_faces(const mfem::Mesh& mesh) {
    std::vector<int> faces;
    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) continue;
        if ((mesh.GetAttribute(e1) == SEA) != (mesh.GetAttribute(e2) == SEA)) faces.push_back(f);
    }
    return faces;
}

Hierarchy::Hierarchy(const mfem::Mesh& coarse, const Layout& layout, int refinements, int order)
    : layout_(layout), order_(order) {
    if (order < 1) throw std::invalid_argument("The element order must be at least one.");
    if (refinements < 0) throw std::invalid_argument("The refinements cannot be negative.");
    meshes_.push_back(std::make_unique<mfem::Mesh>(coarse, true));
    for (int r = 0; r < refinements; ++r) {
        auto fine = std::make_unique<mfem::Mesh>(*meshes_.back(), true);
        fine->UniformRefinement();
        meshes_.push_back(std::move(fine));
    }
    for (const auto& mesh : meshes_) coast_faces_.push_back(coast_faces(*mesh));

    // Linear elements on the coarse mesh, then the working order on every mesh.
    auto add_level = [&](int mesh_index, int level_order) {
        collections_.push_back(std::make_unique<mfem::H1_FECollection>(level_order, 2));
        spaces_.push_back(std::make_unique<mfem::FiniteElementSpace>(meshes_[mesh_index].get(),
                                                                     collections_.back().get()));
        mesh_of_level_.push_back(mesh_index);
    };
    add_level(0, 1);
    if (order > 1) add_level(0, order);
    for (int r = 1; r <= refinements; ++r) add_level(r, order);

    for (int level = 0; level < levels(); ++level)
        subsets_.push_back(subsets_of(*spaces_[level], coast_faces_[mesh_of_level_[level]]));

    restricted_.resize(levels());
    for (int level = 1; level < levels(); ++level) {
        mfem::FiniteElementSpace& fine = *spaces_[level];
        mfem::FiniteElementSpace& coarse_space = *spaces_[level - 1];
        std::unique_ptr<mfem::SparseMatrix> full;
        if (mesh_of_level_[level] == mesh_of_level_[level - 1]) {
            mfem::DiscreteLinearOperator interpolation(&coarse_space, &fine);
            interpolation.AddDomainInterpolator(new mfem::IdentityInterpolator());
            interpolation.Assemble();
            interpolation.Finalize();
            full.reset(interpolation.LoseMat());
        } else {
            mfem::OperatorHandle handle(mfem::Operator::MFEM_SPARSEMAT);
            fine.GetTransferOperator(coarse_space, handle);
            handle.SetOperatorOwner(false);
            full.reset(handle.As<mfem::SparseMatrix>());
        }
        for (int d = 0; d < DOMAINS; ++d) {
            // The sea's fine degrees of freedom depend on the sea's coarse ones
            // alone, and the coast is held at zero where it is dropped.
            const double tolerance = d == static_cast<int>(Domain::SeaInterior) ? -1.0 : 1e-12;
            restricted_[level][d] =
                submatrix(*full, subsets_[level][d], subsets_[level - 1][d], tolerance);
            restricted_[level][d]->BuildTranspose();
        }
    }
}

}  // namespace rf
