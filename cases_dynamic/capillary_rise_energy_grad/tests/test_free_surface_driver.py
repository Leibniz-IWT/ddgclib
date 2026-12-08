"""Regression tests for the full Lagrangian capillary-rise driver
(``cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py``).

1. The structured strip's top corner vertices have two neighbours (the
   property that made the orphan cleanup delete them) and the surface
   chain must include them and be flat.
2. Quiescent column: with no flow and no capillary drive the driver must
   stay quiet (EOS pressure noise of a few Pa, velocities of a few cm/s
   from draining under gravity) - the 2026-09-25 root-cause regression.
3. The discrete Young-Laplace surface pressure equals -gamma/R on a
   uniformly sampled circular arc (integrated-over-integrated identity).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, os.path.abspath(_ROOT))

from cases_dynamic.capillary_rise.src._setup_dynca import build_strip_2d, extract_surface_chain  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._free_surface_bc import (  # noqa: E402
    discrete_young_laplace_pressure,
)
from cases_dynamic.capillary_rise_energy_grad.src._meshes import chain_mesh_2d  # noqa: E402


def test_strip_corners_and_flat_chain():
    width, H_res, h0, nx = 5e-4, 2e-3, 4.4e-3, 4
    HC, meta = build_strip_2d(width, -H_res, h0, nx)
    dx = meta["dx"]
    corners = [v for v in HC.V if abs(v.x_a[1] - h0) < 1e-12
               and (v.x_a[0] < 1e-12 or abs(v.x_a[0] - width) < 1e-12)]
    assert len(corners) == 2
    assert all(len(v.nn) in (2, 3) for v in corners)   # legitimately low valence
    chain = extract_surface_chain(HC, width, -H_res, 0.05 * dx)
    assert chain is not None and len(chain) == nx + 1
    assert chain[0] in corners and chain[-1] in corners
    assert np.ptp([v.x_a[1] for v in chain]) < 1e-12


@pytest.mark.parametrize("n", [8, 32])
def test_discrete_young_laplace_pressure_on_arc(n):
    a, theta = 2.5e-4, math.radians(30.0)
    P, chain, contact = chain_mesh_2d(a, n, theta)
    gamma = 0.0728
    p = discrete_young_laplace_pressure(P[chain][:, :2], gamma)
    Rc = a / math.cos(theta)
    # uniform arc sampling with turning angle dphi per segment: the
    # half-cell balance gives exactly the equilibrium pressure of the
    # inscribed polygon, p = -gamma / (R cos(dphi/2)) (second-order close
    # to the continuum -gamma/R)
    dphi = (math.pi - 2.0 * theta) / n
    p_poly = -gamma / (Rc * math.cos(0.5 * dphi))
    assert np.abs(p[1:-1] - p_poly).max() < 1e-12 * gamma / Rc
    assert abs(p_poly + gamma / Rc) < 0.5 * dphi ** 2 * gamma / Rc   # 2nd order
    assert p[0] == p[1] and p[-1] == p[-2]


@pytest.mark.slow
def test_quiescent_column_stays_quiet(tmp_path):
    """~15 s: run the driver for 0.8 ms of a column at rest."""
    from cases_dynamic.capillary_rise.capillary_rise_2D_dynCA import main
    out = main(fluid="water", R_mm=0.5, t0=0.01, t_end=0.0108, nx=4,
               drive_mode="body", quiescent=True, tag="_test_quiet",
               record_dt=1e-4)
    p_std = np.array(out["p_col_std"][1:])
    assert p_std.max() < 25.0                      # was ~1800 Pa before the fix
    assert out["mass_err"] < 1e-12
    # corner vertices survived the maintenance: the chain ends are the
    # topmost wall vertices at the surface height
    from ddgclib.data import load_state
    res = load_state(out["_final_state"]) if "_final_state" in out else None
    if res is not None:
        HC = res[0]
        ys_wall = [v.x_a[1] for v in HC.V if v.x_a[0] < 1e-9 or v.x_a[0] > 5e-4 - 1e-9]
        ys_all = [v.x_a[1] for v in HC.V]
        assert max(ys_wall) > max(ys_all) - 0.3 * 1.25e-4
