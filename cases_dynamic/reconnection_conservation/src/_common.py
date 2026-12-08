"""Shared pieces of the reconnection conservation study (2026-12-08).

A parcel i carries a fixed mass m_i, a nodal velocity u_i and a barycentric
dual volume V_i.  The equation of state is the linear Tait law (n = 1,
P0 = 0)

    p_i = K (rho_i / rho0 - 1),   rho_i = m_i / V_i,   K = rho0 c^2,

whose specific internal energy is exact:

    e(rho) = int_rho0^rho p / r^2 dr = (K / rho0) ln(rho / rho0)
             + K (1 / rho - 1 / rho0)  ~  (K / rho0) (rho / rho0 - 1)^2 / 2.

The pressure force on fixed connectivity is the exact gradient of
E_int = sum_i m_i e(m_i / V_i) (laneK), so KE + E_int changes only through
the viscous dissipation, the time discretization and the reconnection.
"""
from __future__ import annotations

import csv
import os
import sys
from typing import Any

import numpy as np

CASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_ROOT = os.path.abspath(os.path.join(CASE_DIR, '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULTS = os.path.join(CASE_DIR, 'results')
FIG = os.path.join(CASE_DIR, 'fig')

RHO0 = 1.0       # reference density
NU = 0.01        # kinematic viscosity, mu = RHO0 NU
JITTER = 0.25    # interior offset of the initial grid, fraction of h per axis


def make_eos(c: float) -> Any:
    """Linear Tait law of sound speed *c*, no clipping."""
    from ddgclib.eos import TaitMurnaghan
    return TaitMurnaghan(rho0=RHO0, P0=0.0, K=RHO0 * c * c, n=1.0,
                         rho_clip=None)


def specific_energy(rho: np.ndarray, c: float) -> np.ndarray:
    """e(rho) of the linear Tait law (module docstring)."""
    K = RHO0 * c * c
    return (K / RHO0) * np.log(rho / RHO0) + K * (1.0 / rho - 1.0 / RHO0)


def jittered_box(dim: int, n: int, seed: int = 0) -> tuple[Any, set]:
    """(n+1)^dim grid of the unit box, every coordinate that is not on a
    wall offset by up to JITTER h (wall vertices move within their wall,
    so no four wall points are cocircular and the 3D wall diagonals do
    not flip on ties), connected by the integrators' Delaunay retopology;
    the hull is the frozen set bV.  Returns ``(HC, bV)``."""
    from hyperct import Complex
    from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
    rng = np.random.default_rng(seed)
    g = np.linspace(0.0, 1.0, n + 1)
    X = np.stack(np.meshgrid(*([g] * dim), indexing='ij'), -1).reshape(-1, dim)
    free = (X > 1e-12) & (X < 1.0 - 1e-12)
    X += free * rng.uniform(-JITTER / n, JITTER / n, size=X.shape)
    HC = Complex(dim, domain=[(0.0, 1.0)] * dim)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(dim)
        v.p = 0.0
    bV = {v for v in HC.V
          if np.any(np.abs(v.x_a) < 1e-12) or np.any(np.abs(v.x_a - 1) < 1e-12)}
    _retopologize(HC, bV, dim,
                  edge_area_source='p_ij_simplex' if dim == 3 else None)
    return HC, bV


def jittered_periodic_square(n: int, seed: int = 0
                             ) -> tuple[Any, set, list[tuple[float, float]]]:
    """n x n points of the doubly periodic unit square, each offset by up
    to JITTER h per axis and wrapped, connected by the periodic Delaunay
    rebuild.  Returns ``(HC, bV, bounds)`` (bV empty: no wall)."""
    from hyperct import Complex
    from ddgclib.geometry.periodic import retopologize_periodic
    rng = np.random.default_rng(seed)
    g = (np.arange(n) + 0.5) / n
    X = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
    X = np.mod(X + rng.uniform(-JITTER / n, JITTER / n, size=X.shape), 1.0)
    HC = Complex(2, domain=[(0.0, 1.0)] * 2)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(2)
        v.p = 0.0
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    bV: set = set()
    retopologize_periodic(HC, bV, 2, [0, 1], bounds)
    return HC, bV, bounds


def periods_of(HC: Any, dim: int) -> list[float] | None:
    """Periods per axis of a periodic complex (``None`` otherwise), as
    ``cache_dual_volumes`` reads them."""
    axes = getattr(HC, '_periodic_axes', None)
    if not axes:
        return None
    per = [0.0] * dim
    for ax in axes:
        lo, hi = HC._periodic_bounds[ax]
        per[ax] = hi - lo
    return per


def geometric_volumes(HC: Any, dim: int) -> dict:
    """Exact barycentric dual volume of every vertex on the CURRENT
    simplex cache at the CURRENT positions (hull cells included)."""
    from hyperct.ddg import simplex_dual_volumes
    return simplex_dual_volumes(HC, dim, periods=periods_of(HC, dim))


def totals(HC: Any, dim: int) -> dict[str, Any]:
    """Total mass, linear momentum, angular momentum about the origin and
    kinetic energy of the parcels."""
    m = np.array([float(v.m) for v in HC.V])
    u = np.array([np.asarray(v.u[:dim], dtype=float) for v in HC.V])
    x = np.array([np.asarray(v.x_a[:dim], dtype=float) for v in HC.V])
    P = (m[:, None] * u).sum(0)
    if dim == 2:
        L = float(np.sum(m * (x[:, 0] * u[:, 1] - x[:, 1] * u[:, 0])))
    else:
        L = (m[:, None] * np.cross(x, u)).sum(0)
    return dict(M=float(m.sum()), P=P, L=L,
                KE=float(0.5 * np.sum(m * np.sum(u * u, axis=1))))


def edge_set(HC: Any) -> set[tuple[int, int]]:
    """Undirected edges by vertex identity (the remap's comparison)."""
    from ddgclib.operators.mass_redistribution import connectivity_edges
    return connectivity_edges(HC)


def voronoi_volume(v: Any, HC: Any, dim: int) -> float:
    """Signed circumcentric (Voronoi) cell volume of an interior vertex,
    (1 / (2 dim)) sum_k w_k |d_k|^2 with the two-point Voronoi weights
    w_k = |S_k| / |d_k|; continuous through a Delaunay flip."""
    from ddgclib.operators.stress import voronoi_edge_weights
    verts, w = voronoi_edge_weights(v, HC, dim)
    d2 = np.array([float(np.sum((nb.x_a[:dim] - v.x_a[:dim]) ** 2))
                   for nb in verts])
    return float(np.sum(np.asarray(w) * d2) / (2 * dim))


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> list[dict[str, Any]]:
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        d: dict[str, Any] = {}
        for k, val in r.items():
            try:
                d[k] = float(val)
            except (TypeError, ValueError):
                d[k] = val
        out.append(d)
    return out
