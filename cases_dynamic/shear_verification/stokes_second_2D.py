"""Stokes' second problem (oscillating wall) in an x-periodic channel on a
moving mesh.

    du/dt = nu d2u/dy2,   u(0, t) = U cos(omega t),   u(H, t) = 0,
    u(y, t) = Re[ U sinh(kappa (H - y)) / sinh(kappa H) exp(i omega t) ],
    kappa = (1 + i) / delta,   delta = sqrt(2 nu / omega) = 0.1 H,

started from the exact periodic state and run for two periods.  Preset
``PRESETS['stokes_second_2D']``; see ``shear_wave_2D.py`` and ``README.md``.

    python cases_dynamic/shear_verification/stokes_second_2D.py          # ~20 min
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

OMEGA = 2.0
KAPPA = (1.0 + 1.0j) / np.sqrt(2.0 * NU / OMEGA)


def exact(y: np.ndarray, t: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return np.real(np.sinh(KAPPA * (H - y)) / np.sinh(KAPPA * H)
                   * np.exp(1j * OMEGA * t))


def wall(y: np.ndarray, t: float) -> np.ndarray:
    return np.where(np.asarray(y) < 0.5 * H, np.cos(OMEGA * t), 0.0)


CASE = ShearCase(name='stokes_second_2D', U=0.5, t_end=2.0 * np.pi,
                 exact=exact, wall=wall, init_from_exact=True)

if __name__ == '__main__':
    main(CASE)
