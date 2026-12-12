"""The shared C++ extension, ``mfemfields``, built by ``build.py`` into this
directory; importing this module without it says how to build it.

The extension is imported as the top-level module ``mfemfields``, whatever
package the shared modules are loaded into, and stays in ``sys.modules``
under that name. A nanobind extension cannot be initialized twice in one
process, so a package that is forgotten and imported again, as the tests do
between apps, must find the same module object and not load the file again.
"""

from __future__ import annotations

import importlib
import pathlib
import sys

NAME = "mfemfields"

if NAME in sys.modules:
    mfemfields = sys.modules[NAME]
else:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    try:
        mfemfields = importlib.import_module(NAME)
    except ImportError as error:  # pragma: no cover - depends on the build
        raise ImportError(
            "The mini-apps' MFEM extension is not built: run "
            "`python miniapps/install_mfem.py` once, then "
            "`python miniapps/sea/build.py`."
        ) from error
    finally:
        sys.path.pop(0)

__all__ = ["mfemfields"]
