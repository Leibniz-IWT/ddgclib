"""Discrete Young-Laplace pressure boundary condition for a 2D free-surface
chain in the weakly compressible Lagrangian solver.

In ``capillary_rise_2D_dynCA.py`` the pressure of a free-surface half-cell
is a *derived* quantity (EOS of ``m / dual_vol``) and the surface tension
is a force on the vertex; the surface cell therefore carries a stiff,
weakly damped acoustic mode (half mass, full-face stiffness) that every
remesh / mass-reset event kicks.  Here the surface pressure is instead
imposed as a **Dirichlet condition** through the EOS, exactly as the wall
film density is prescribed hydrostatically ("dummy particle" treatment):

    p_i = - (F_st_i . A_open_i) / |A_open_i|^2

where ``F_st_i = gamma (t_next - t_prev)`` is the exact length gradient
(the integrated curvature normal of ``ddgclib.operators.curvature_2d``)
and ``A_open_i = 1/2 R90 (x_{i+1} - x_{i-1})`` is the exact free-surface
vector area of the truncated barycentric half cell (``dV/dx_i`` of the
enclosed liquid volume; ``run_free_surface_static_check.py`` verifies to
4e-15 that the production stress operator's faces close the cell with
exactly this vector).  ``p_i`` is thus the pressure for which the
half-cell's *normal* force balance is exact by construction - a ratio of
two integrated quantities on the same dual segment, no pointwise
curvature.  On a uniformly sampled circle (turning angle ``dphi`` per
segment) it equals ``-gamma / (R cos(dphi/2))``, the exact equilibrium
pressure of the inscribed polygon, second-order close to ``-gamma/R``.
The tangential part of ``F_st`` (mesh-regularising) is left to the
momentum equation.  The two contact vertices take the pressure of their
neighbouring surface cell.  Mass changes are returned so that the caller
can book them to the exchange ledger.
"""
from __future__ import annotations

import numpy as np

__all__ = ["chain_surface_geometry", "discrete_young_laplace_pressure",
           "young_laplace_mass_reset"]


def chain_surface_geometry(X: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(F_st, A_open)`` for an open chain ``X`` (n, 2) ordered along
    the surface with the liquid on the right-hand side of the traversal
    (left wall -> right wall, liquid below).  Ends use one-sided vectors."""
    n = len(X)
    F = np.zeros((n, 2))
    A = np.zeros((n, 2))
    seg = X[1:] - X[:-1]
    t = seg / np.linalg.norm(seg, axis=1)[:, None]
    F[:-1] += gamma * t                 # pull toward next
    F[1:] -= gamma * t                  # pull toward prev
    for i in range(n):
        xl = X[max(i - 1, 0)]
        xr = X[min(i + 1, n - 1)]
        c = 0.5 * (xr - xl) if 0 < i < n - 1 else (xr - xl)
        A[i] = (-c[1], c[0])            # rotate +90 deg: outward (+y for liquid below)
    return F, A


def discrete_young_laplace_pressure(X: np.ndarray, gamma: float) -> np.ndarray:
    """Discrete Young-Laplace pressure ``p_i`` per chain vertex (n,)."""
    F, A = chain_surface_geometry(np.asarray(X, float), gamma)
    n = len(X)
    p = np.zeros(n)
    for i in range(1, n - 1):
        a2 = float(A[i] @ A[i])
        p[i] = -float(F[i] @ A[i]) / a2 if a2 > 0.0 else 0.0
    if n >= 3:
        p[0], p[-1] = p[1], p[-2]
    return p


def young_laplace_mass_reset(chain, eos, gamma: float, frozen) -> tuple[float, np.ndarray]:
    """Prescribe the surface half-cell masses ``m_i = rho(p_i) dual_vol_i``.

    Returns ``(net mass added, p array)``.  Vertices in ``frozen`` and
    vertices without a positive cached ``dual_vol`` are skipped.
    """
    X = np.array([v.x_a[:2] for v in chain], float)
    p = discrete_young_laplace_pressure(X, gamma)
    added = 0.0
    for v, p_i in zip(chain, p):
        vol = getattr(v, "dual_vol", 0.0)
        if vol <= 0.0 or v in frozen:
            continue
        m_new = float(eos.density(p_i)) * vol
        added += m_new - v.m
        v.m = m_new
        v.p = float(p_i)
    return added, p
