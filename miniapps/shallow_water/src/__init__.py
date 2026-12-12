"""The shallow_water app's modules: its scale, its experiment and its record.

The coastal domain, the Sobolev spaces of the sea backed by MFEM, the Matérn
priors, the coast potential, the gauge and track places, the shallow-water
model as library objects and what the part scripts share are the mini-apps'
shared code, in ``miniapps/sea/`` with the C++ extension they wrap. This
package's path includes that directory, so they are its modules too,
``src.water`` or ``src.priors``, and the scripts and the modules here import
them as their own.
"""

import pathlib

__path__.append(str(pathlib.Path(__file__).resolve().parents[2] / "sea"))
