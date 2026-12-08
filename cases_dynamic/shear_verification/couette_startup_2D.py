"""Couette start-up in an x-periodic channel on a moving mesh.

    du/dt = nu d2u/dy2,   u(0, t) = 0,   u(H, t) = U (t > 0),   u(y, 0) = 0,
    u(y, t) = U y / H + sum_{n >= 1} 2 U / (n pi) (-1)^n sin(n pi y / H)
              exp(-n^2 pi^2 nu t / H^2).

The impulsive start is a discontinuity, so the score is the largest error
over t nu / H^2 >= 0.02.  Preset ``PRESETS['couette_startup_2D']``; see
``shear_wave_2D.py`` and ``README.md``.

    python cases_dynamic/shear_verification/couette_startup_2D.py        # ~25 min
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


def exact(y: np.ndarray, t: float) -> np.ndarray:
    """Series solution; terms below exp(-40) are dropped (t > 0)."""
    y = np.asarray(y, dtype=float)
    n_max = int(min(2000, np.ceil(np.sqrt(40.0 / (np.pi ** 2 * NU * t
                                                  / H ** 2))) + 1))
    n = np.arange(1, n_max + 1)
    c = 2.0 / (n * np.pi) * (-1.0) ** n * np.exp(-(n * np.pi / H) ** 2 * NU * t)
    out = y / H
    for k in range(0, len(y), 4096):          # bounded memory
        out[k:k + 4096] = out[k:k + 4096] + np.sin(
            np.outer(y[k:k + 4096], n) * np.pi / H) @ c
    return out


def wall(y: np.ndarray, t: float) -> np.ndarray:
    return np.where(np.asarray(y) > 0.5 * H, 1.0, 0.0)


CASE = ShearCase(name='couette_startup_2D', U=0.2, t_end=10.0, exact=exact,
                 wall=wall, init_from_exact=False, t_err_min=0.02 * H ** 2 / NU)

if __name__ == '__main__':
    main(CASE)
