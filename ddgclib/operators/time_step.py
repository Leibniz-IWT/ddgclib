"""Explicit time-step bounds read from the current mesh.

The multiphase two-point flux has its edge-length bound
:func:`ddgclib.operators.multiphase_stress.explicit_viscous_dt` (computed
once on the set-up mesh by the droplet runners).  This module holds the
bound of the single-phase simplex-gradient (cotangent) viscous flux, which
``SolverMethods(viscous_dt_factor=c)`` evaluates after the retopology of
every step (method axis ``viscous_dt_factor``).
"""
from __future__ import annotations

import numpy as np

from ddgclib.operators.stress import (
    _SIMPLEX_FLAT_TOL, _simplex_fan, voronoi_edge_weights,
)


def simplex_viscous_dt(HC, verts, dim: int, mu: float,
                       c_visc: float = 0.5,
                       viscous_flux: str = 'simplex_gradient') -> float:
    """Viscous restriction of an explicit step on the current simplices::

        dt_visc = c_visc * min_{i in verts} m_i / K_ii,
        K_ii    = mu * sum_{T contains i} |T| |grad(phi_i)|^2

    ``K_ii`` is the diagonal of the stiffness matrix ``K`` of
    :func:`ddgclib.operators.stress.viscous_force_simplex_gradient`
    (``F = -K u``), on the same simplices: minimum-image edge vectors on
    a periodic complex, flat simplices left out by the same rule.
    Symplectic Euler is explicit in the velocity and stable for
    ``dt lambda_max(M^{-1} K) <= 2``.  ``c_visc <= 1`` is sufficient
    when every edge weight is non-negative (Gershgorin, e.g. a 2D
    Delaunay mesh); ``c_visc > 2`` is unstable (the Rayleigh quotient of
    the unit vector of the deciding vertex).  On a moving mesh ``K``
    follows the connectivity while ``m_i`` stays the set-up mass, so the
    bound has to be taken on the current mesh (2026-12-07, the shear
    flows of ``cases_dynamic/shear_verification``).

    *verts* are the integrated vertices (``m_i`` read from ``v.m``);
    ``inf`` if none of them has a stiffness.

    ``viscous_flux='two_point_voronoi'`` (2026-12-07) takes
    ``K_ii = mu sum_j |w_ij|`` with the Voronoi weights of
    :func:`ddgclib.operators.stress.voronoi_edge_weights`: the diagonal
    where every weight is nonnegative, and with the absolute values the
    Gershgorin bound ``lambda_max <= 2 max_i K_ii / m_i`` holds for any
    signs, so ``c_visc <= 1`` stays sufficient.
    """
    if viscous_flux not in ('simplex_gradient', 'two_point_voronoi'):
        raise ValueError(f"no step bound for viscous_flux={viscous_flux!r}")
    limit = float('inf')
    for v in verts:
        fan = _simplex_fan(v, HC, dim)
        if fan is None:
            continue
        if viscous_flux == 'two_point_voronoi':
            k_ii = mu * float(np.abs(
                voronoi_edge_weights(v, HC, dim, _fan=fan)[1]).sum())
            if k_ii > 0.0:
                limit = min(limit, float(v.m) / k_ii)
            continue
        _, _, X, vol, b = fan
        # the flat-simplex filter of viscous_force_simplex_gradient
        l2 = np.einsum('tkc,tkc->tk', X, X).min(axis=1)
        for i in range(dim):
            for j in range(i + 1, dim):
                e = X[:, i] - X[:, j]
                l2 = np.minimum(l2, np.einsum('tc,tc->t', e, e))
        keep = vol > _SIMPLEX_FLAT_TOL * l2 ** (0.5 * dim)
        b_v = b[keep].sum(axis=1)                   # -|T| grad(phi_v)
        k_ii = mu * float(np.sum(np.einsum('tc,tc->t', b_v, b_v)
                                 / vol[keep]))
        if k_ii > 0.0:
            limit = min(limit, float(v.m) / k_ii)
    return c_visc * limit
