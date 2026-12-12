"""Build the ``mfemfields`` extension, with CMake, nanobind and MFEM.

``python build.py`` configures the ``CMakeLists.txt`` in ``cpp/`` in a scratch
directory, pointing CMake at the running interpreter, at nanobind's CMake
package and at the MFEM that ``miniapps/install_mfem.py`` installed (or the
one ``PYGEOINF_MFEM_DIR`` names), builds it in Release mode and copies the
module (``mfemfields.abi3.so``, or ``.pyd`` on Windows) into this
directory, beside the shared modules that import it. Independent solves run
on OpenMP threads only if that MFEM was built thread safe with OpenMP;
otherwise the module is built without OpenMP and runs them one at a time. Without a
suitable MFEM it says why and exits with status 1.

``python build.py --check`` imports the module, in a separate interpreter,
and exits with status 1 if it does not import. ``--jobs`` sets the build's
parallelism (default half the cores). Runs from any directory. Needs
``cmake`` and a C++17 compiler on the path.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
# The C++ sources and their CMake file.
SOURCES = HERE / "cpp"
# Where the built module goes: beside the shared modules that import it.
DESTINATION = HERE
SUFFIXES = (".so", ".pyd", ".dylib")
NAME = "mfemfields"


def _installer() -> types.ModuleType:
    """``miniapps/install_mfem.py``, loaded as a module from beside the apps."""
    path = HERE.parent / "install_mfem.py"
    spec = importlib.util.spec_from_file_location("install_mfem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def importable() -> bool:
    """Whether ``mfemfields`` imports from where the build puts it, tried in a
    separate interpreter so that a broken module cannot take this one down."""
    probe = f"import sys; sys.path.insert(0, {str(DESTINATION)!r}); import {NAME}"
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    return result.returncode == 0


def _clangd(prefix: pathlib.Path) -> None:
    """Write ``cpp/.clangd``, the include flags an editor's clangd needs to read
    the sources: this machine's paths, so git ignores the file."""
    import sysconfig

    import nanobind

    flags = [
        "-std=c++17",
        f"-I{SOURCES}",
        f"-I{prefix / 'include'}",
        f"-I{prefix / 'include' / 'mfem'}",
        f"-I{nanobind.include_dir()}",
        f"-I{sysconfig.get_paths()['include']}",
    ]
    lines = ["CompileFlags:", "  Add:"] + [f"    - {flag}" for flag in flags]
    (SOURCES / ".clangd").write_text("\n".join(lines) + "\n")


def build(*, jobs: int) -> None:
    """Configure, build and copy the module into this directory."""
    import nanobind

    installer = _installer()
    prefix = installer.installed_prefix()
    ok, sentence = installer.report(prefix)
    if not ok:
        raise SystemExit(sentence)
    print(sentence)
    threads = "ON" if installer.threaded(prefix) else "OFF"
    _clangd(prefix)
    with tempfile.TemporaryDirectory(prefix="mfemfields_build_") as scratch:
        configure = [
            "cmake",
            "-S",
            str(SOURCES),
            "-B",
            scratch,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nanobind.cmake_dir()}",
            f"-DMFEM_DIR={installer.cmake_dir(prefix)}",
            f"-DSEA_THREADS={threads}",
        ]
        subprocess.run(configure, check=True)
        subprocess.run(
            [
                "cmake",
                "--build",
                scratch,
                "--config",
                "Release",
                "--parallel",
                str(jobs),
            ],
            check=True,
        )
        built = [
            path
            for path in pathlib.Path(scratch).rglob(f"{NAME}*")
            if path.suffix in SUFFIXES and "CMakeFiles" not in path.parts
        ]
        if not built:
            raise RuntimeError(f"The build produced no module under {scratch}.")
        DESTINATION.mkdir(exist_ok=True)
        for path in built:
            # Copied beside the old module and renamed over it: a process that
            # has the old one loaded keeps its file, where a copy in place
            # would rewrite it under that process.
            staged = DESTINATION / (path.name + ".new")
            shutil.copy(path, staged)
            os.replace(staged, DESTINATION / path.name)
            print(f"copied {path.name} to {DESTINATION}")


def main() -> None:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="only check that the module imports"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="build parallelism",
    )
    arguments = parser.parse_args()
    if arguments.check:
        ok = importable()
        print(f"{NAME} imports" if ok else f"{NAME} does not import; run build.py")
        sys.exit(0 if ok else 1)
    build(jobs=arguments.jobs)


if __name__ == "__main__":
    main()
