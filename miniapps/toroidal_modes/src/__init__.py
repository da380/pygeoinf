"""The toroidal_modes app's modules: its scale, the solver, the problem and
the experiment.

The solver computes the toroidal modes of a radial mantle by spectral
elements, with NumPy, SciPy and planetmodel alone; the problem wraps it as an
operator on two layered spaces of radial profiles, with the priors, the
constraint that keeps the mantle's mass and moment of inertia, and the
properties; the experiment draws the truth and the data from a scale.
"""
