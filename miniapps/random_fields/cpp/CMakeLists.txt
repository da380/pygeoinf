cmake_minimum_required(VERSION 3.18...3.30)
project(mfemfields LANGUAGES CXX)

# The stable ABI needs CPython 3.12 or later; build.py passes the interpreter,
# nanobind's CMake package and the MFEM that install_mfem.py built.
find_package(Python 3.12 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
find_package(nanobind CONFIG REQUIRED)
find_package(MFEM CONFIG REQUIRED)
# Solves on threads only against an MFEM built thread safe with OpenMP;
# build.py reads that from MFEM's configuration and says so here.
option(RANDOM_FIELDS_THREADS "Run independent solves on OpenMP threads" OFF)
if(RANDOM_FIELDS_THREADS)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

# The core, in sources of its own so that another app can compile them into
# its module; then the binding.
set(CORE core/layout.cpp core/hierarchy.cpp core/shifted.cpp core/fields.cpp core/prior.cpp
    core/locator.cpp core/points.cpp core/coast.cpp)

# STABLE_ABI: one module serves every CPython from 3.12.
# NB_STATIC: nanobind's small runtime is linked into the module.
nanobind_add_module(mfemfields STABLE_ABI NB_STATIC bindings.cpp ${CORE})
target_include_directories(mfemfields PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${MFEM_INCLUDE_DIRS})
target_link_libraries(mfemfields PRIVATE mfem)
if(RANDOM_FIELDS_THREADS)
  target_link_libraries(mfemfields PRIVATE OpenMP::OpenMP_CXX)
endif()
