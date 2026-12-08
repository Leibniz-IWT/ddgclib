"""Decay of a shear wave in an x-periodic channel on a moving mesh.

    du/dt = nu d2u/dy2,   u(0, t) = u(H, t) = 0,   u(y, 0) = U sin(k y),
    u(y, t) = U sin(k y) exp(-nu k^2 t),   k = pi / H.

Preset ``PRESETS['shear_wave_2D']``: cotangent (simplex-gradient) viscous
flux on the periodic Delaunay mesh that moves with the fluid, step bounded
by the current stencil (``viscous_dt_factor=0.5``).  Mesh convergence over
the refinements on a mesh at rest and on the moving mesh; error norm and
outputs in ``src/_channel.py`` and ``README.md``.

    python cases_dynamic/shear_verification/shear_wave_2D.py             # ~15 min
    python cases_dynamic/shear_verification/shear_wave_2D.py --refinements 2 3
"""
from __future__ import annotations

import os
import sys

import numpy as np

# the case directory first: src/ is this case's own package, and the
# results go next to the script that runs (also in a scratch copy)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src._channel import (  # noqa: E402
    H, NU, ShearCase, main,
)

K = np.pi / H


def exact(y: np.ndarray, t: float) -> np.ndarray:
    return np.sin(K * y) * np.exp(-NU * K * K * t)


def wall(y: np.ndarray, t: float) -> np.ndarray:
    return np.zeros_like(y)


CASE = ShearCase(name='shear_wave_2D', U=0.5, t_end=5.0, exact=exact,
                 wall=wall, init_from_exact=True)

if __name__ == '__main__':
    main(CASE)
