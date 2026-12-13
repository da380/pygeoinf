"""The wave_speed app's modules: its scale, the model and the experiment.

The model is a 1-D wave equation on a circle whose wave speed is part of the
state, integrated by leapfrog on the library's circle space, with its tangent
and discrete adjoint; the experiment builds the spaces, the priors, the
receivers, the truth and the assimilation problem from a scale. NumPy only.
"""
