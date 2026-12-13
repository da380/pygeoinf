// What the binding files share: the NumPy arrays that cross into C++ and
// come back, made and checked.
#pragma once

#include "mfem.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace bind {

namespace nb = nanobind;

using Input = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Array = nb::ndarray<nb::numpy, double>;

// A new NumPy array of the given shape, owning its memory, and a pointer to
// write it through.
inline Array owned(std::initializer_list<std::size_t> shape, double*& data) {
    std::size_t total = 1;
    for (std::size_t s : shape) total *= s;
    data = new double[total == 0 ? 1 : total];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return Array(data, shape.size(), shape.begin(), owner);
}

inline mfem::Vector wrap(const Input& x) {
    return mfem::Vector(const_cast<double*>(x.data()), static_cast<int>(x.shape(0)));
}

inline void require_size(const Input& x, int size, const char* what) {
    if (static_cast<int>(x.shape(0)) != size)
        throw std::invalid_argument(std::string(what) + " has " + std::to_string(x.shape(0)) +
                                    " entries, not the " + std::to_string(size) + " expected.");
}

// A copy of an MFEM vector as a new NumPy array.
inline Array copied(const mfem::Vector& v) {
    double* out;
    Array result = owned({std::size_t(v.Size())}, out);
    std::memcpy(out, v.GetData(), sizeof(double) * v.Size());
    return result;
}

// A sparse matrix's CSR arrays, (indptr, indices, data), as NumPy arrays.
inline nb::tuple csr(const mfem::SparseMatrix& A) {
    const int n = A.Height(), nnz = A.NumNonZeroElems();
    double *ip, *jp, *vp;
    Array indptr = owned({std::size_t(n + 1)}, ip), indices = owned({std::size_t(nnz)}, jp),
          data = owned({std::size_t(nnz)}, vp);
    for (int i = 0; i <= n; ++i) ip[i] = A.GetI()[i];
    for (int k = 0; k < nnz; ++k) {
        jp[k] = A.GetJ()[k];
        vp[k] = A.GetData()[k];
    }
    return nb::make_tuple(indptr, indices, data);
}

}  // namespace bind
