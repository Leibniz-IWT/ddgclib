"""
Integrated comparison utilities for dynamic case validation.

Replaces point-wise ``abs(v.p - P_analytical(v.x_a))`` with
integrated comparisons over dual cells using the divergence theorem
framework.

For a scalar field (e.g. pressure)::

    point-wise:   err_i = |f_i - f_analytical(x_i)|
    integrated:   err_i = |f_i * Vol_i - ∫_{V_i} f_analytical dV|

The integrated form is mathematically consistent with the FVM
discretization: it compares volume-averaged quantities over the
same dual cells.

Usage::

    from ddgclib.analytical._integrated_comparison import (
        integrated_pressure_error,
        integrated_l2_norm,
        compare_stress_force,
    )

    # Pressure error at each interior vertex
    errs = integrated_pressure_error(HC, interior, P_analytical, dim=2)
    print(f"Max integrated pressure error: {max(errs):.4e}")

    # Weighted L2 norm
    l2 = integrated_l2_norm(HC, interior, P_analytical, dim=2)
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _dual_cell_pressure_integral_1d(
    P_analytical: Callable,
    v,
    n_gauss: int = 10,
) -> float:
    """Integrate P_analytical over 1D dual cell of v.

    Returns ∫_{V_i} P(x) dx = ∫_a^b P(x) dx via Gauss quadrature.
    Falls back to point-wise * dual_vol for boundary/degenerate vertices.
    """
    from ddgclib.analytical._divergence_theorem import _gauss_legendre_01

    try:
        from hyperct.ddg import dual_cell_vertices_1d
        a, b = dual_cell_vertices_1d(v)
    except (ValueError, AttributeError):
        # Boundary or degenerate vertex — use point-wise approximation
        vol = getattr(v, 'dual_vol', 0.0)
        return P_analytical(v.x_a[:1]) * vol

    nodes, weights = _gauss_legendre_01(n_gauss)
    result = 0.0
    length = b - a
    for t, w in zip(nodes, weights):
        x = a + t * length
        result += w * P_analytical(np.array([x])) * length
    return result


def _dual_cell_pressure_integral_2d(
    P_analytical: Callable,
    v,
    polygon_method: str = "barycentric_dual_p_ij",
    n_gauss: int = 10,
) -> float:
    """Integrate P_analytical over 2D dual cell polygon of v.

    Uses the identity: ∫_V P dV = (for a polygon, triangulate from
    centroid and sum triangle integrals).
    """
    from hyperct.ddg import dual_cell_polygon_2d
    from ddgclib.analytical._divergence_theorem import _gauss_legendre_01

    include_midpts = (polygon_method == "barycentric_dual_p_ij")
    polygon = dual_cell_polygon_2d(v, include_edge_midpoints=include_midpts)
    N = len(polygon)
    centroid = polygon.mean(axis=0)

    nodes, weights = _gauss_legendre_01(n_gauss)
    result = 0.0

    for k in range(N):
        # Triangle: centroid, polygon[k], polygon[(k+1)%N]
        A = centroid
        B = polygon[k]
        C = polygon[(k + 1) % N]
        # Area of triangle via cross product
        tri_area = 0.5 * abs(
            (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])
        )
        if tri_area < 1e-30:
            continue
        # Duffy (collapsed-square) map from the unit square onto the
        # triangle: l1 = ti, l2 = tj*(1-ti), Jacobian dl1 dl2 =
        # (1-ti) dti dtj.  With Gauss-Legendre weights summing to 1 on
        # [0,1] this gives ∫_T P dA = 2*Area * Σ wi*wj*(1-ti)*P(x)
        # (2*Area is the reference-triangle -> physical-triangle
        # Jacobian; here the factor 2 IS correct, unlike the
        # weights-sum-to-1 rule in ``_triangle_quadrature_points``).
        # NOTE(2026-07-02): the old ``if ti + tj > 1.0: continue``
        # erroneously skipped valid quadrature points — the Duffy map
        # already keeps every (ti, tj) in the unit square inside the
        # triangle — under-integrating by ~1/3.
        for ti, wi in zip(nodes, weights):
            for tj, wj in zip(nodes, weights):
                l1 = ti
                l2 = tj * (1.0 - ti)
                l3 = 1.0 - l1 - l2
                x = l1 * A + l2 * B + l3 * C
                result += wi * wj * (1.0 - ti) * P_analytical(x) * 2.0 * tri_area

    return result


def _dual_cell_pressure_integral_2d_simple(
    P_analytical: Callable,
    v,
    polygon_method: str = "barycentric_dual_p_ij",
    n_gauss: int = 7,
) -> float:
    """Integrate P_analytical over 2D dual cell using triangle quadrature.

    Triangulates the polygon from its centroid and uses symmetric
    quadrature on each sub-triangle.
    """
    from hyperct.ddg import dual_cell_polygon_2d
    from ddgclib.analytical._divergence_theorem import (
        _triangle_quadrature_points,
    )

    include_midpts = (polygon_method == "barycentric_dual_p_ij")
    try:
        polygon = dual_cell_polygon_2d(v, include_edge_midpoints=include_midpts)
    except (ValueError, AttributeError, IndexError):
        # Degenerate dual cell — fall back to point-wise
        vol = getattr(v, 'dual_vol', 0.0)
        return P_analytical(v.x_a[:2]) * vol

    N = len(polygon)
    if N < 3:
        vol = getattr(v, 'dual_vol', 0.0)
        return P_analytical(v.x_a[:2]) * vol

    centroid = polygon.mean(axis=0)

    quad = _triangle_quadrature_points(n_gauss)
    result = 0.0

    for k in range(N):
        A = centroid
        B = polygon[k]
        C = polygon[(k + 1) % N]
        tri_area = 0.5 * abs(
            (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])
        )
        if tri_area < 1e-30:
            continue
        # The Dunavant weights from ``_triangle_quadrature_points`` sum
        # to 1, so ∫_T P dA ≈ Area * Σ w_i P(x_i).
        # NOTE(2026-07-02): the old ``2.0 * tri_area`` factor doubled
        # every 2D dual-cell integral (audit
        # docs_temp/audit/gravity-bodyforce.md §3e: this made
        # ``volume_averaged_scalar(1) == 2`` and every vol-avg pressure
        # IC assign 2x the pressure whenever duals were present).
        for l1, l2, l3, w in quad:
            x = l1 * A + l2 * B + l3 * C
            result += w * P_analytical(x) * tri_area

    return result


def _subtriangle_quadrature(HC, dim: int, n_gauss: int):
    """Quadrature on the six barycentric sub-triangles of every simplex
    of ``HC._simplices`` (2D), the seam simplices of a periodic complex
    unwrapped about their first vertex by the minimum-image rule.

    Returns ``(verts, T, parts)``: ``T[t]`` the indices in *verts* of
    simplex ``t`` and *parts* six tuples ``(k, X, lam, w)``, one per
    sub-triangle ``(x_k, m_ko, g_T)`` (vertex ``k`` of ``T``, the
    midpoint of an edge at it, the barycentre): points ``X`` of shape
    ``(q, nT, 2)``, their barycentric coordinates ``lam`` in ``T``
    (``(q, nT, 3)``) and weights ``w`` (``(q, nT)``, the sub-triangle
    area ``|T| / 6`` included).  Rule ``_triangle_quadrature_points(
    n_gauss)``, degree 5 for ``n_gauss >= 5``.
    """
    from ddgclib.analytical._divergence_theorem import (
        _triangle_quadrature_points,
    )

    if dim != 2:
        raise NotImplementedError("the simplex cell quadrature is 2D only")
    simplices = getattr(HC, '_simplices', None)
    if simplices is None:
        raise ValueError("the simplex cell quadrature needs HC._simplices")
    verts = list({id(w): w for s in simplices for w in s}.values())
    index = {id(w): k for k, w in enumerate(verts)}
    T = np.array([[index[id(w)] for w in s] for s in simplices])
    P = np.array([w.x_a[:2] for w in verts])[T]           # (nT, 3, 2)
    d = P - P[:, :1, :]
    for ax in getattr(HC, '_periodic_axes', None) or ():
        lb, ub = HC._periodic_bounds[ax]
        d[..., ax] -= (ub - lb) * np.round(d[..., ax] / (ub - lb))
    P = P[:, :1, :] + d
    g = P.mean(axis=1)                                    # (nT, 2)
    area = 0.5 * np.abs(d[:, 1, 0] * d[:, 2, 1] - d[:, 1, 1] * d[:, 2, 0])
    quad = np.array(_triangle_quadrature_points(n_gauss))  # (q, 4)
    l1, l2, l3 = (quad[:, c, None] for c in range(3))      # (q, 1)
    parts = []
    for k in range(3):
        for o in ((k + 1) % 3, (k + 2) % 3):
            # point l1 x_k + l2 (x_k + x_o) / 2 + l3 g
            lam = np.zeros((len(quad), len(T), 3))
            lam[:, :, :] = (l3 / 3.0)[:, :, None]
            lam[:, :, k] += l1 + 0.5 * l2
            lam[:, :, o] += 0.5 * l2
            X = np.einsum('qtk,tkc->qtc', lam, P)
            parts.append((k, X, lam, quad[:, 3, None] * area / 6.0))
    return verts, T, parts


def dual_cell_integrals(HC, f: Callable, dim: int = 2,
                        n_gauss: int = 7) -> dict:
    """``{vertex: ∫_{V_i} f dV}`` over the barycentric dual cells, read
    from the top-simplex cache ``HC._simplices`` (2D).

    Inside a triangle ``T = (a, b, c)`` the cell of ``a`` is the
    quadrilateral ``(x_a, m_ab, g_T, m_ca)`` of the edge midpoints and
    the barycentre: two triangles of area ``|T| / 6`` each, integrated
    with the symmetric rule of ``_triangle_quadrature_points(n_gauss)``
    (degree 5 for ``n_gauss >= 5``).  The cells are those of
    ``cache_dual_volumes`` (``∫_{V_i} 1 dV = v.dual_vol``), so a hull
    vertex gets its half cell.  On a periodic complex
    (``HC._periodic_axes``) every simplex is unwrapped about its first
    vertex by the minimum-image rule before *f* is evaluated, so *f*
    must be periodic along those axes.

    *f* is vectorized: ``f(X) -> (N,)`` for points ``X`` of shape
    ``(N, dim)``.
    """
    verts, T, parts = _subtriangle_quadrature(HC, dim, n_gauss)
    out = np.zeros(len(verts))
    for k, X, _lam, w in parts:
        vals = np.asarray(f(X.reshape(-1, 2)), dtype=float).reshape(w.shape)
        np.add.at(out, T[:, k], (w * vals).sum(axis=0))
    return {v: float(out[i]) for i, v in enumerate(verts)}


def interpolant_l2_error(HC, f: Callable, value: Callable, dim: int = 2,
                         n_gauss: int = 7) -> float:
    """L2 error of nodal vertex values against an exact field::

        E = ( ∫_Ω (u_h - f)^2 dV / ∫_Ω dV )^(1/2),
        u_h = sum_k value(v_k) phi_k

    ``u_h`` is the piecewise-linear interpolant of the nodal values
    ``value(v)`` on the simplices of ``HC._simplices`` (``phi_k`` the hat
    functions) and Ω their union.  The integral is taken over the six
    barycentric sub-triangles of every simplex with the rule of
    :func:`dual_cell_integrals` (2D; the seam simplices of a periodic
    complex unwrapped, so *f* must be periodic along those axes).  It is
    the norm for NODAL values: a nodal field equal to the exact one at
    the vertices has the interpolation error ``O(h^2)`` only, whereas
    comparing nodal values with exact cell averages
    (:func:`integrated_l2_norm`) adds ``grad f . (c_i - x_i)``, first
    order wherever the cell centroid ``c_i`` is off the vertex.

    *f* is vectorized, ``f(X) -> (N,)`` for ``X`` of shape ``(N, dim)``.

    ``dim=3`` (2026-12-07): the 14-point degree-5 rule
    (:data:`_TET_RULE_5`) on every tetrahedron, *n_gauss* not read; the
    seam simplices of a periodic complex unwrapped as in 2D (2026-12-08).
    """
    if dim == 3:
        return _interpolant_l2_error_3d(HC, f, value)
    verts, T, parts = _subtriangle_quadrature(HC, dim, n_gauss)
    nodal = np.array([float(value(v)) for v in verts])[T]   # (nT, 3)
    num = vol = 0.0
    for _k, X, lam, w in parts:
        vals = np.asarray(f(X.reshape(-1, 2)), dtype=float).reshape(w.shape)
        u_h = np.einsum('qtk,tk->qt', lam, nodal)
        num += float(np.sum(w * (u_h - vals) ** 2))
        vol += float(np.sum(w))
    return float(np.sqrt(num / vol))


def _tet_rule_5() -> tuple[np.ndarray, np.ndarray]:
    """14-point rule of degree 5 on a tetrahedron, positive weights
    (Walkington): barycentric points ``(14, 4)`` and weights summing to 1
    (multiply by the volume)."""
    lam, w = [], []
    for a, wa in ((0.0927352503108912264, 0.0734930431163619495),
                  (0.3108859192633006097, 0.1126879257180158507)):
        for k in range(4):
            p = np.full(4, a)
            p[k] = 1.0 - 3.0 * a
            lam.append(p)
            w.append(wa)
    c, wc = 0.0455037041256496494, 0.0425460207770814664
    for i in range(4):
        for j in range(i + 1, 4):
            p = np.full(4, 0.5 - c)
            p[[i, j]] = c
            lam.append(p)
            w.append(wc)
    return np.array(lam), np.array(w)


_TET_RULE_5 = _tet_rule_5()


def _interpolant_l2_error_3d(HC, f: Callable, value: Callable) -> float:
    """3D branch of :func:`interpolant_l2_error`."""
    simplices = getattr(HC, '_simplices', None)
    if simplices is None:
        raise ValueError("interpolant_l2_error needs HC._simplices")
    verts = list({id(w): w for s in simplices for w in s}.values())
    index = {id(w): k for k, w in enumerate(verts)}
    T = np.array([[index[id(w)] for w in s] for s in simplices])
    P = np.array([w.x_a[:3] for w in verts])[T]             # (nT, 4, 3)
    d = P - P[:, :1]
    # seam simplices unwrapped about their first vertex (2026-12-08)
    for ax in getattr(HC, '_periodic_axes', None) or ():
        lb, ub = HC._periodic_bounds[ax]
        d[..., ax] -= (ub - lb) * np.round(d[..., ax] / (ub - lb))
    P = P[:, :1] + d
    vol = np.abs(np.linalg.det(d[:, 1:])) / 6.0
    lam, wq = _TET_RULE_5
    X = np.einsum('qk,tkc->qtc', lam, P)
    nodal = np.array([float(value(v)) for v in verts])[T]   # (nT, 4)
    u_h = np.einsum('qk,tk->qt', lam, nodal)
    vals = np.asarray(f(X.reshape(-1, 3)), dtype=float).reshape(u_h.shape)
    w = wq[:, None] * vol[None, :]
    return float(np.sqrt(np.sum(w * (u_h - vals) ** 2) / np.sum(w)))


def volume_averaged_scalar(
    f_analytical: Callable,
    v,
    dim: int = 2,
    polygon_method: str = "barycentric_dual_p_ij",
    n_gauss: int = 7,
) -> float:
    """Volume-averaged value of a scalar field over the dual cell.

    Computes ``(1/Vol_i) * ∫_{V_i} f(x) dV``.

    This is the correct FVM cell-averaged value to assign to ``v.p``
    (or any other FVM scalar field) so that ``v.p * Vol_i = ∫ f dV``.

    Parameters
    ----------
    f_analytical : callable
        Scalar field ``f(x_a) -> float``.
    v : vertex object
        Must have ``v.vd`` populated.
    dim : int
        Spatial dimension.
    polygon_method : str
        Dual cell polygon formulation.
    n_gauss : int
        Quadrature points.

    Returns
    -------
    float
        Volume-averaged scalar value.
    """
    from ddgclib.operators.stress import _get_dual_vol

    vol = _get_dual_vol(v, None, dim)
    if vol < 1e-30:
        return f_analytical(v.x_a[:dim])

    if dim == 1:
        integral = _dual_cell_pressure_integral_1d(
            f_analytical, v, n_gauss=n_gauss
        )
    elif dim == 2:
        integral = _dual_cell_pressure_integral_2d_simple(
            f_analytical, v,
            polygon_method=polygon_method, n_gauss=n_gauss,
        )
    elif dim == 3:
        # 3D: use point-wise approximation (exact integration deferred)
        integral = f_analytical(v.x_a[:3]) * vol
    else:
        raise NotImplementedError(f"dim={dim}")

    return integral / vol


def integrated_pressure_error(
    HC,
    interior_vertices: list,
    P_analytical: Callable,
    dim: int = 2,
    polygon_method: str = "barycentric_dual_p_ij",
    n_gauss: int = 7,
) -> list[float]:
    """Integrated pressure error per interior vertex.

    Computes ``|p_i * Vol_i - ∫_{V_i} P_analytical dV|`` for each vertex.

    Parameters
    ----------
    HC : Complex
        Simplicial complex with duals computed.
    interior_vertices : list
        Interior vertex objects.
    P_analytical : callable
        Analytical pressure field ``P(x_a) -> float``.
    dim : int
        Spatial dimension.
    polygon_method : str
        Dual cell polygon formulation.
    n_gauss : int
        Quadrature points.

    Returns
    -------
    list of float
        Absolute integrated error per vertex.
    """
    from ddgclib.operators.stress import _get_dual_vol

    errors = []
    for v in interior_vertices:
        vol = _get_dual_vol(v, HC, dim)
        p_numerical_integrated = float(v.p) * vol

        if dim == 1:
            p_analytical_integrated = _dual_cell_pressure_integral_1d(
                P_analytical, v, n_gauss=n_gauss
            )
        elif dim == 2:
            p_analytical_integrated = _dual_cell_pressure_integral_2d_simple(
                P_analytical, v,
                polygon_method=polygon_method, n_gauss=n_gauss,
            )
        elif dim == 3:
            # For 3D, use the point-wise value * volume as approximation
            # (exact 3D dual cell integration via faces is deferred)
            p_analytical_integrated = P_analytical(v.x_a[:3]) * vol
        else:
            raise NotImplementedError(f"dim={dim}")

        errors.append(abs(p_numerical_integrated - p_analytical_integrated))

    return errors


def integrated_l2_norm(
    HC,
    interior_vertices: list,
    P_analytical: Callable,
    dim: int = 2,
    polygon_method: str = "barycentric_dual_p_ij",
    n_gauss: int = 7,
    value: Callable | None = None,
) -> float:
    """Volume-weighted L2 norm of pressure error.

    Computes::

        sqrt(sum_i (p_i - <P>_i)^2 * Vol_i / sum_i Vol_i)

    where ``<P>_i = ∫_{V_i} P dV / Vol_i`` is the volume-averaged
    analytical pressure over the dual cell.

    Parameters
    ----------
    HC : Complex
        Simplicial complex with duals computed.
    interior_vertices : list
        Interior vertex objects.
    P_analytical : callable
        Analytical pressure ``P(x_a) -> float``.  With
        ``polygon_method='simplex'`` it is vectorized, ``P(X) -> (N,)``
        for ``X`` of shape ``(N, dim)`` (:func:`dual_cell_integrals`).
    dim : int
        Spatial dimension.
    polygon_method : str
        ``'simplex'`` (2D, 2026-12-07) integrates over the barycentric
        cells read from ``HC._simplices`` with :func:`dual_cell_integrals`,
        which unwraps the seam simplices of a periodic complex; the
        polygon methods walk ``v.vd`` and do not.
    value : callable or None
        Nodal value ``value(v) -> float`` compared with ``<P>_i``
        (e.g. ``lambda v: v.u[0]``); ``None`` reads ``v.p``.

    Returns
    -------
    float
        L2 norm of pressure error.
    """
    from ddgclib.operators.stress import _get_dual_vol

    sum_sq_vol = 0.0
    sum_vol = 0.0
    if value is None:
        def value(v):
            return float(v.p)
    cells = (dual_cell_integrals(HC, P_analytical, dim, n_gauss)
             if polygon_method == 'simplex' else None)

    for v in interior_vertices:
        vol = _get_dual_vol(v, HC, dim)
        if vol < 1e-30:
            continue

        if cells is not None:
            p_int = cells[v]
        elif dim == 1:
            p_int = _dual_cell_pressure_integral_1d(
                P_analytical, v, n_gauss=n_gauss
            )
        elif dim == 2:
            p_int = _dual_cell_pressure_integral_2d_simple(
                P_analytical, v,
                polygon_method=polygon_method, n_gauss=n_gauss,
            )
        elif dim == 3:
            # Point-wise approximation for 3D (exact 3D integration deferred)
            p_int = P_analytical(v.x_a[:3]) * vol
        else:
            raise NotImplementedError(f"dim={dim}")

        p_avg_analytical = p_int / vol
        err = value(v) - p_avg_analytical
        sum_sq_vol += err ** 2 * vol
        sum_vol += vol

    if sum_vol < 1e-30:
        return 0.0
    return float(np.sqrt(sum_sq_vol / sum_vol))


def compare_stress_force(
    HC,
    interior_vertices: list,
    dim: int = 2,
    mu: float = 1e-3,
) -> dict:
    """Compute stress force diagnostics for interior vertices.

    Returns summary dict with force norms, useful for checking
    equilibrium (all forces should be near zero).
    """
    from ddgclib.operators.stress import stress_force as _sf

    F_norms = []
    for v in interior_vertices:
        F = _sf(v, dim=dim, mu=mu, HC=HC)
        F_norms.append(float(np.linalg.norm(F)))

    F_norms = np.array(F_norms)
    return {
        "max_F": float(np.max(F_norms)) if len(F_norms) > 0 else 0.0,
        "mean_F": float(np.mean(F_norms)) if len(F_norms) > 0 else 0.0,
        "median_F": float(np.median(F_norms)) if len(F_norms) > 0 else 0.0,
        "F_norms": F_norms,
    }


def integrated_phase_pressure_jump(HC, phase_in: int, phase_out: int,
                                   bulk_only: bool = True) -> float:
    """Volume-weighted mean pressure of *phase_in* minus that of
    *phase_out*: the integrated Laplace jump of a sharp-interface
    multiphase state, to compare with ``gamma * (dim - 1) / R`` of a
    circular / spherical interface (laneG, 2026-10-06).

    Each phase mean is ``sum_i p_phase[k] dual_vol_phase[k] / sum_i
    dual_vol_phase[k]``; with *bulk_only* (default) the sums run over
    the bulk vertices of the phase (``v.phase == k`` and not interface),
    otherwise over every sub-volume of the phase, interface cells
    included.  Needs ``v.p_phase`` and ``v.dual_vol_phase``
    (``MultiphaseSystem.refresh``).
    """
    means = []
    for k in (phase_in, phase_out):
        num = den = 0.0
        for v in HC.V:
            vol_k = float(v.dual_vol_phase[k])
            if vol_k <= 1e-30:
                continue
            if bulk_only and (v.phase != k
                              or getattr(v, 'is_interface', False)):
                continue
            num += float(v.p_phase[k]) * vol_k
            den += vol_k
        if den <= 0.0:
            raise ValueError(f"phase {k} has no "
                             f"{'bulk ' if bulk_only else ''}sub-volume")
        means.append(num / den)
    return means[0] - means[1]
