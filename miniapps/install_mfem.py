"""Build a pinned MFEM for the mini-apps that compile against it.

``python install_mfem.py`` downloads the MFEM release named below, checks it
against its SHA-256, and builds and installs it with CMake under
``miniapps/external/``, which git ignores: the source in
``external/src/``, the build in ``external/build/``, the library in
``external/mfem/``. The build is the one the apps need from MFEM: static,
position-independent (so that it links into a Python extension), Release,
double precision, exceptions on (an MFEM error reaches Python as an exception
instead of ending the interpreter), and OpenMP with MFEM's thread-safe
option (so that independent solves can run on threads).

Options, each off by default:

- ``--lapack``: MFEM's LAPACK routines, against the system's LAPACK.
- ``--suitesparse``: MFEM's SuiteSparse solvers, against the system's
  SuiteSparse.
- ``--eigen``: Eigen's headers, under the prefix's ``include/eigen3``.
  MFEM does not use them; an app may, for a sparse direct solve.
- ``--mpi``: the parallel MFEM, with hypre and METIS downloaded and built
  beside it, installed to ``external/mfem-mpi/`` so that the serial build
  stays as it is. Needs an MPI compiler wrapper: ``MPICXX`` and ``MPICC``
  if set, otherwise ``mpicxx`` and ``mpicc`` on the path.
- ``--no-openmp``: for a compiler without OpenMP (Apple's clang without
  libomp); an app then runs its solves one at a time.

The configuration is recorded in the prefix, and running the script again
with the same options does nothing. ``--prefix`` or the environment variable
``PYGEOINF_MFEM_DIR`` installs elsewhere, or points at an MFEM built some
other way, which the script reads and checks and never builds over;
``--check`` reports whether the MFEM at the prefix has what the apps need,
and exits with status 1 if it does not. ``--jobs`` sets the
build's parallelism (default half the cores). Runs from any directory.
Needs ``cmake`` (3.18 or later) and a C++17 compiler on the path, and the
network for the downloads.

The apps import this file for :func:`installed_prefix` and :func:`report`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
EXTERNAL = HERE / "external"
# Where an unpacked source and a build tree go, and the tarballs.
SOURCES = EXTERNAL / "src"
BUILDS = EXTERNAL / "build"
DOWNLOADS = EXTERNAL / "downloads"
# The record of how an installation was configured, in its prefix.
RECORD = "pygeoinf-mfem.json"
ENVIRONMENT = "PYGEOINF_MFEM_DIR"

# The pinned sources: file name, URL, SHA-256, and the directory it unpacks to.
MFEM = (
    "mfem-4.10.tar.gz",
    "https://github.com/mfem/mfem/archive/refs/tags/v4.10.tar.gz",
    "d5aabe991b8b5569aa26e2b5d4b59ac617ee10ebac3d45fd6ff9c74b2c1a47dd",
    "mfem-4.10",
)
HYPRE = (
    "hypre-2.32.0.tar.gz",
    "https://github.com/hypre-space/hypre/archive/refs/tags/v2.32.0.tar.gz",
    "2277b6f01de4a7d0b01cfe12615255d9640eaa02268565a7ce1a769beab25fa1",
    "hypre-2.32.0",
)
METIS = (
    "metis-4.0.3.tar.gz",
    "https://github.com/mfem/tpls/raw/gh-pages/metis-4.0.3.tar.gz",
    "5efa35de80703c1b2c4d0de080fafbcf4e0d363a21149a1ad2f96e0144841a55",
    "metis-4.0.3",
)
EIGEN = (
    "eigen-3.4.0.tar.gz",
    "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz",
    "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72",
    "eigen-3.4.0",
)
VERSION = "4.10"
# The oldest MFEM whose interfaces the apps use.
OLDEST = (4, 10)

# What every app needs of MFEM, as the macros of its configuration header.
REQUIRED = ("MFEM_USE_EXCEPTIONS",)
# What the apps' threads need; without it they run single-threaded.
THREADED = ("MFEM_USE_OPENMP", "MFEM_THREAD_SAFE")


def default_prefix(*, mpi: bool = False) -> pathlib.Path:
    """``external/mfem/``, or ``external/mfem-mpi/`` for the parallel build."""
    return EXTERNAL / ("mfem-mpi" if mpi else "mfem")


def installed_prefix(*, mpi: bool = False) -> pathlib.Path:
    """The prefix the apps build against: ``PYGEOINF_MFEM_DIR`` if set,
    otherwise the default of :func:`default_prefix`."""
    given = os.environ.get(ENVIRONMENT)
    return (
        pathlib.Path(given).expanduser().resolve() if given else default_prefix(mpi=mpi)
    )


def cmake_dir(prefix: pathlib.Path) -> pathlib.Path | None:
    """The directory holding ``MFEMConfig.cmake`` under *prefix*, if any."""
    for candidate in ("lib/cmake/mfem", "lib64/cmake/mfem", "share/mfem", ""):
        if (prefix / candidate / "MFEMConfig.cmake").is_file():
            return prefix / candidate
    return None


def configuration(prefix: pathlib.Path) -> dict[str, bool | str] | None:
    """The macros of the configuration header MFEM installed under *prefix*:
    each ``MFEM_USE_*`` and ``MFEM_THREAD_SAFE`` as defined or not, and
    ``MFEM_VERSION_STRING``; ``None`` if there is no header."""
    for name in ("include/mfem/config/_config.hpp", "include/config/_config.hpp"):
        header = prefix / name
        if header.is_file():
            text = header.read_text()
            found: dict[str, bool | str] = {}
            for macro in re.findall(
                r"^\s*(?:#define|/\* #undef)\s+(MFEM_\w+)", text, re.M
            ):
                defined = re.search(rf"^\s*#define\s+{macro}\b", text, re.M) is not None
                found[macro] = defined
            version = re.search(r'#define\s+MFEM_VERSION_STRING\s+"([^"]+)"', text)
            if version:
                found["MFEM_VERSION_STRING"] = version[1]
            return found
    return None


def threaded(prefix: pathlib.Path) -> bool:
    """Whether the MFEM at *prefix* is built for solves on threads."""
    macros = configuration(prefix) or {}
    return all(macros.get(name) for name in THREADED)


def report(prefix: pathlib.Path, *, mpi: bool = False) -> tuple[bool, str]:
    """Whether the MFEM at *prefix* has what the apps need, serial unless
    *mpi*, and a sentence saying so or saying what is wrong."""
    elsewhere = (
        "Run miniapps/install_mfem.py with --prefix naming an empty directory "
        "for a build that has it."
    )
    if cmake_dir(prefix) is None:
        return False, (
            f"No MFEM installation at {prefix}. Run miniapps/install_mfem.py, "
            f"or set {ENVIRONMENT} to an MFEM install prefix."
        )
    macros = configuration(prefix)
    if macros is None:
        return False, f"The MFEM at {prefix} has no configuration header to read."
    version = str(macros.get("MFEM_VERSION_STRING", "0"))
    numbers = tuple(int(part) for part in re.findall(r"\d+", version)[:2])
    if numbers < OLDEST:
        return False, (
            f"The MFEM at {prefix} is version {version}; the apps need "
            f"{OLDEST[0]}.{OLDEST[1]} or later. {elsewhere}"
        )
    missing = [name for name in REQUIRED if not macros.get(name)]
    if missing:
        return (
            False,
            f"The MFEM at {prefix} was built without {', '.join(missing)}. {elsewhere}",
        )
    if macros.get("MFEM_USE_SINGLE"):
        return (
            False,
            f"The MFEM at {prefix} is single precision; the apps need double. {elsewhere}",
        )
    if bool(macros.get("MFEM_USE_MPI")) != mpi:
        wanted = "parallel" if mpi else "serial"
        return (
            False,
            f"The MFEM at {prefix} is not the {wanted} build asked for. {elsewhere}",
        )
    note = (
        "threads available"
        if threaded(prefix)
        else "single-threaded (not a thread-safe OpenMP build)"
    )
    return True, f"MFEM {version} at {prefix}, {note}."


def _fetch(spec: tuple[str, str, str, str]) -> pathlib.Path:
    """The tarball of *spec*, downloaded once into ``external/downloads/`` and
    checked against its SHA-256 every time."""
    name, url, digest, _ = spec
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    path = DOWNLOADS / name
    if not path.is_file():
        print(f"downloading {url}")
        request = urllib.request.Request(
            url, headers={"User-Agent": "pygeoinf-miniapps"}
        )
        with urllib.request.urlopen(request) as response, open(path, "wb") as out:
            shutil.copyfileobj(response, out)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != digest:
        path.unlink()
        raise RuntimeError(
            f"{name} has SHA-256 {found}, not the pinned {digest}; the file "
            f"was removed. Download it again, and if the digest still differs "
            f"the source at {url} has changed."
        )
    return path


def _unpack(spec: tuple[str, str, str, str]) -> pathlib.Path:
    """The source tree of *spec* under ``external/src/``, unpacked once, into
    a scratch directory first, so that an interrupted unpacking leaves
    nothing that looks complete."""
    tarball = _fetch(spec)
    directory = SOURCES / spec[3]
    if not directory.is_dir():
        SOURCES.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SOURCES, prefix=".unpacking-") as scratch:
            with tarfile.open(tarball) as archive:
                archive.extractall(scratch, filter="data")
            os.replace(pathlib.Path(scratch) / spec[3], directory)
    return directory


def _run(command: list[str], /, **kwargs: object) -> None:
    """Run a build command, echoing it."""
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)  # type: ignore[arg-type]


def _build_metis(jobs: int) -> pathlib.Path:
    """METIS 4, built in its source tree with position-independent code."""
    source = _unpack(METIS)
    if not (source / "libmetis.a").is_file():
        flags = "-O2 -fPIC -Wno-implicit-function-declaration -Wno-incompatible-pointer-types"
        _run(["make", f"-j{jobs}", f"OPTFLAGS={flags}"], cwd=source)
    return source


def _build_hypre(jobs: int, mpicc: str) -> pathlib.Path:
    """hypre, configured without Fortran and with position-independent code,
    installed in its source tree's ``src/hypre``."""
    source = _unpack(HYPRE) / "src"
    installed = source / "hypre"
    if not (installed / "lib" / "libHYPRE.a").is_file():
        environment = dict(os.environ, CC=mpicc, CFLAGS="-O2 -fPIC")
        _run(
            ["./configure", "--disable-fortran", "--with-MPI"],
            cwd=source,
            env=environment,
        )
        _run(["make", f"-j{jobs}", "install"], cwd=source, env=environment)
    return installed


def _install_eigen(prefix: pathlib.Path) -> None:
    """Eigen's headers copied to ``prefix/include/eigen3``."""
    source = _unpack(EIGEN)
    target = prefix / "include" / "eigen3"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copytree(source / "Eigen", target / "Eigen")
    shutil.copytree(source / "unsupported", target / "unsupported")


def install(
    *,
    prefix: pathlib.Path,
    jobs: int,
    lapack: bool = False,
    suitesparse: bool = False,
    eigen: bool = False,
    mpi: bool = False,
    openmp: bool = True,
    force: bool = False,
) -> None:
    """Build and install MFEM at *prefix* with the options given, unless an
    installation with the same options is already there."""
    options = {
        "version": VERSION,
        "lapack": lapack,
        "suitesparse": suitesparse,
        "eigen": eigen,
        "mpi": mpi,
        "openmp": openmp,
    }
    record = prefix / RECORD
    if not record.is_file() and cmake_dir(prefix) is not None:
        # An MFEM this script did not build: read it, check it, leave it be.
        ok, sentence = report(prefix, mpi=mpi)
        print(sentence)
        print(f"{prefix} holds an MFEM this script did not build; it is left as it is.")
        raise SystemExit(0 if ok else 1)
    if record.is_file() and not force:
        recorded = json.loads(record.read_text())
        if recorded == options:
            print(report(prefix, mpi=mpi)[1])
            print("already installed with these options; nothing to do")
            return
        raise SystemExit(
            f"{prefix} holds an MFEM installed with {recorded}, not {options}. "
            f"Pass --force to rebuild it, or --prefix to install elsewhere."
        )

    source = _unpack(MFEM)
    build = BUILDS / prefix.name
    if force:
        # Clear the build tree and what this script installed before, so that
        # nothing of the previous configuration survives.
        if build.exists():
            shutil.rmtree(build)
        for part in ("include", "lib", "lib64", "share", RECORD):
            target = prefix / part
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
    configure = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DMFEM_PRECISION=double",
        "-DMFEM_USE_EXCEPTIONS=ON",
        "-DMFEM_THREAD_SAFE=ON",
        f"-DMFEM_USE_OPENMP={'ON' if openmp else 'OFF'}",
        f"-DMFEM_USE_LAPACK={'ON' if lapack else 'OFF'}",
        f"-DMFEM_USE_SUITESPARSE={'ON' if suitesparse else 'OFF'}",
        "-DMFEM_ENABLE_EXAMPLES=OFF",
        "-DMFEM_ENABLE_MINIAPPS=OFF",
        "-DMFEM_ENABLE_TESTING=OFF",
    ]
    if mpi:
        mpicxx = os.environ.get("MPICXX", "mpicxx")
        mpicc = os.environ.get("MPICC", "mpicc")
        for wrapper in (mpicxx, mpicc):
            if shutil.which(wrapper) is None:
                raise SystemExit(
                    f"--mpi needs the MPI compiler wrapper {wrapper!r} on the path, "
                    f"or MPICXX and MPICC naming them."
                )
        metis = _build_metis(jobs)
        hypre = _build_hypre(jobs, mpicc)
        configure += [
            "-DMFEM_USE_MPI=ON",
            "-DMFEM_USE_METIS=ON",
            f"-DMETIS_DIR={metis}",
            f"-DHYPRE_DIR={hypre}",
            f"-DMPI_CXX_COMPILER={shutil.which(mpicxx)}",
            f"-DMPI_C_COMPILER={shutil.which(mpicc)}",
        ]
    else:
        configure += ["-DMFEM_USE_MPI=OFF", "-DMFEM_USE_METIS=OFF"]
    _run(configure)
    _run(["cmake", "--build", str(build), "--parallel", str(jobs)])
    _run(["cmake", "--install", str(build)])
    if eigen:
        _install_eigen(prefix)
    record.write_text(json.dumps(options, indent=2) + "\n")
    ok, sentence = report(prefix, mpi=mpi)
    print(sentence)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--prefix", type=pathlib.Path, default=None, help="where to install"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="build parallelism",
    )
    parser.add_argument("--lapack", action="store_true", help="MFEM with LAPACK")
    parser.add_argument(
        "--suitesparse", action="store_true", help="MFEM with SuiteSparse"
    )
    parser.add_argument(
        "--eigen", action="store_true", help="Eigen's headers in the prefix"
    )
    parser.add_argument(
        "--mpi", action="store_true", help="the parallel MFEM, with hypre and METIS"
    )
    parser.add_argument("--no-openmp", action="store_true", help="MFEM without OpenMP")
    parser.add_argument(
        "--force", action="store_true", help="rebuild what is at the prefix"
    )
    parser.add_argument(
        "--check", action="store_true", help="only report on the prefix"
    )
    arguments = parser.parse_args()
    prefix = (
        arguments.prefix.expanduser().resolve()
        if arguments.prefix is not None
        else installed_prefix(mpi=arguments.mpi)
    )
    if arguments.check:
        ok, sentence = report(prefix, mpi=arguments.mpi)
        print(sentence)
        sys.exit(0 if ok else 1)
    install(
        prefix=prefix,
        jobs=arguments.jobs,
        lapack=arguments.lapack,
        suitesparse=arguments.suitesparse,
        eigen=arguments.eigen,
        mpi=arguments.mpi,
        openmp=not arguments.no_openmp,
        force=arguments.force,
    )


if __name__ == "__main__":
    main()
