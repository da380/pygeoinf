"""The random_fields app's modules: its scale, its observations and its
experiment.

The coastal domain, the Sobolev spaces of the sea backed by MFEM, the
rational approximations of fractional powers, the Matérn priors by the SPDE
method, the coast potential, the gauge and track places and what the part
scripts share are the mini-apps' shared code, in ``miniapps/sea/`` with the
C++ extension they wrap. This package's path includes that directory, so
they are its modules too, ``src.space`` or ``src.priors``, and the scripts
and the modules here import them as their own.
"""

import pathlib

__path__.append(str(pathlib.Path(__file__).resolve().parents[2] / "sea"))
