"""The app's C++ extension, ``mfemfields``, built by ``build.py`` into this
package; importing this module without it says how to build it."""

from __future__ import annotations

try:
    from . import mfemfields
except ImportError as error:  # pragma: no cover - depends on the build
    raise ImportError(
        "The random_fields extension is not built: run "
        "`python miniapps/install_mfem.py` once, then "
        "`python miniapps/random_fields/build.py`."
    ) from error

__all__ = ["mfemfields"]
