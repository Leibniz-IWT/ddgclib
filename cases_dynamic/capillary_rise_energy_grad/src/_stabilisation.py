"""Case-level alias of :mod:`ddgclib.operators.stabilisation`.

The gradient-corrected density diffusion was developed here (2026-09-26)
and promoted into the library; this module re-exports it so that the
case scripts and the driver keep their import path.
"""
from ddgclib.operators.stabilisation import density_diffusion_step

__all__ = ["density_diffusion_step"]
