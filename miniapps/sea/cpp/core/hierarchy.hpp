// A hierarchy of finite element spaces on the coastal mesh, for multigrid:
// linear elements on the coarse mesh, the working order on the coarse mesh,
// then the working order on each uniform refinement. Each level knows its
// sea, its sea without the coast, and the whole torus as subsets of its
// degrees of freedom, and the prolongations between levels restricted to
// each.
#pragma once

#include "layout.hpp"

#include "mfem.hpp"

#include <array>
#include <memory>
#include <vector>

namespace rf {

enum class Domain { Sea = 0, SeaInterior = 1, Torus = 2 };
constexpr int DOMAINS = 3;

// A subset of a level's degrees of freedom: the full indices, sorted, and
// the map from a full index to its place in the subset (-1 if absent).
struct Subset {
    std::vector<int> dofs;
    std::vector<int> local;
    int size() const { return static_cast<int>(dofs.size()); }
};

// The block of A with rows in one subset and columns in another, as a new
// matrix in the subsets' numbering. Entries in dropped columns larger than
// tolerance times the row's largest raise std::runtime_error.
std::unique_ptr<mfem::SparseMatrix> submatrix(const mfem::SparseMatrix& A, const Subset& rows,
                                              const Subset& columns, double tolerance = -1.0);

// The faces between a sea element and a land element.
std::vector<int> coast_faces(const mfem::Mesh& mesh);

class Hierarchy {
public:
    // The coarse mesh and the layout it was built from, which the Robin term
    // reads the coast's curvature from.
    Hierarchy(const mfem::Mesh& coarse, const Layout& layout, int refinements, int order);
    Hierarchy(const Hierarchy&) = delete;
    Hierarchy& operator=(const Hierarchy&) = delete;

    const Layout& layout() const { return layout_; }
    int levels() const { return static_cast<int>(spaces_.size()); }
    int order() const { return order_; }
    int refinements() const { return static_cast<int>(meshes_.size()) - 1; }
    mfem::Mesh& mesh(int level) const { return *meshes_[mesh_of_level_[level]]; }
    mfem::FiniteElementSpace& space(int level) const { return *spaces_[level]; }
    const Subset& subset(int level, Domain domain) const {
        return subsets_[level][static_cast<int>(domain)];
    }
    const std::vector<int>& coast(int level) const { return coast_faces_[mesh_of_level_[level]]; }
    // The prolongation from level - 1 to level within a domain.
    const mfem::SparseMatrix& prolongation(int level, Domain domain) const {
        return *restricted_[level][static_cast<int>(domain)];
    }

private:
    Layout layout_;
    int order_;
    std::vector<std::unique_ptr<mfem::Mesh>> meshes_;
    std::vector<std::vector<int>> coast_faces_;
    std::vector<int> mesh_of_level_;
    std::vector<std::unique_ptr<mfem::FiniteElementCollection>> collections_;
    std::vector<std::unique_ptr<mfem::FiniteElementSpace>> spaces_;
    std::vector<std::array<Subset, DOMAINS>> subsets_;
    std::vector<std::array<std::unique_ptr<mfem::SparseMatrix>, DOMAINS>> restricted_;
};

}  // namespace rf
