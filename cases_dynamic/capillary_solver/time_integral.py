# MIT License
#
# Copyright (c) 2023 Leibniz Institute for Materials Engineering — IWT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Standalone native Case175 Blend time integration and pressure solve.

All required scientific Python operators are defined directly in this file.
Dependencies: NumPy and SciPy; explicit FHeron helpers additionally use public ddgclib and HyperCT. Native optional PyAMG has its original fallback.
No original case folder, sibling module, JSON, dynamic source loader or
repository path is used at runtime. The exact native pressure-MINI/axisymmetric
Blend restrictions and arithmetic are preserved.

QUICK START
-----------
    python -m pip install numpy scipy
    from time_integral import advance_blend
    result = advance_blend(
        points=q, tets=tets, velocities_m_s=u_old,
        external_forces_n=assembled_force_n, masses_kg=used_nodal_mass_kg,
        viscosity_pa_s=mu, dt_s=dt)

Supply the actual constraint mask, tangents, optional film-closure object and
already time-scaled additional_stiffness_n_s_m=h*K_gamma when active. The
kernel applies beta itself: Fnum=-beta*h*K_gamma*u_new. No mass floor is added.
The native Blend branch requires exact axisymmetry and pressure-only MINI;
it rejects full transient bubble momentum. These restrictions are retained.

Use help(advance_blend), choose_blend and NativeTimestepController for input,
controller and result details. The returned cache includes actual acceleration
snapshots and same-matrix force/velocity callbacks for coupled Cox solves.
After a cached update, read its latest snapshot. No mesh vertices are
transported by this function. All geometry, material, force and time inputs
use SI units. Use python -B for caller scripts to avoid local bytecode caches.

Native Heron helpers
-------------------
Explicit Heron helpers require installed public ddgclib and HyperCT in addition
to the pressure/time kernel's NumPy/SciPy dependencies. They evaluate the actual
surface-vertex stars using:
    HNdA_i, Adual_i = ddg.hndA_i(surface_vertex_i)
    FHeron[i] = -gamma * HNdA_i
The force is not divided by dual area, normalized, filtered or capped. The
legacy cotangent_surface_tension_forces name calls this same native rule; its
second return is barycentric area for interface compatibility. The optional
cotangent_surface_tension_stiffness helper computes a centered numerical
-dFHeron/dx from those native forces. It is not automatically called by the
pressure/time wrappers, which use the external load supplied by their caller.

For a tested public-repository installation of these optional helpers:
    python -m pip install numpy scipy matplotlib \
      "hyperct @ https://github.com/stefan-endres/hyperct/archive/d112a3db00417d0834737bbb19b60bbf02eb7fd0.zip" \
      "ddgclib @ https://github.com/Leibniz-IWT/ddgclib/archive/824f1579b79378ab2b5cea5108a82d3cc787eca8.zip"
These are a tested installation recipe, not runtime version/checksum locks.
Compatible installed libraries are not rejected by a function fingerprint.
"""
from __future__ import annotations

# FHeron helpers below use native hndA_i, then exactly -gamma * HNdA_i.
# The pressure/time wrappers still use only the explicitly supplied external load.

# Preserved native mesh/pressure/viscous operators
"""Mesh-dynamic operators for ddgclib tetra/free-surface calculations.

This module is the reusable mesh side of the PR33/PR35/PR37 workflow.  It
keeps the state as vertices and tetrahedra, computes force-driven vertex
velocities, applies a sparse tetra-volume pressure projection, and supplies
the geometric constraints needed by sphere/film contact-line cases.
"""


from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

try:  # Optional but substantially improves large tetra solves.
    import pyamg
except ImportError:  # pragma: no cover - exercised by minimal installations.
    pyamg = None


def _krylov_preconditioner(matrix: sparse.csr_matrix) -> spla.LinearOperator:
    """Return an AMG preconditioner, with a diagonal fallback."""

    if pyamg is not None and matrix.shape[0] >= 500:
        hierarchy = pyamg.smoothed_aggregation_solver(
            matrix,
            symmetry="symmetric",
            max_coarse=200,
        )
        return hierarchy.aspreconditioner(cycle="V")
    diagonal = matrix.diagonal()
    diagonal = np.where(np.abs(diagonal) > 1.0e-300, diagonal, 1.0)
    return spla.LinearOperator(matrix.shape, matvec=lambda x: x / diagonal)


@dataclass(frozen=True)
class PressureProjectionResult:
    """Diagnostics returned by the sparse tetra pressure projection."""

    pressure_pa: np.ndarray
    residual_before_m3_s: float
    residual_after_m3_s: float
    pressure_l2_pa: float
    pressure_linf_pa: float
    solver_info: int
    mini_bubble_velocity_m_s: np.ndarray | None = None
    p2_edges: np.ndarray | None = None
    p2_edge_velocity_m_s: np.ndarray | None = None
    # PR33 pressure contribution to the vertex momentum equation.  This is
    # stored explicitly so callers do not hide it inside a recovered PR35
    # Cauchy residual.
    pressure_force_n: np.ndarray | None = None
    # Optional force-space reaction for a velocity upper-bound active set.
    # This is deliberately separate from ``pressure_force_n=B.T*p``.
    constraint_force_n: np.ndarray | None = None
    constraint_multiplier_n: np.ndarray | None = None
    upper_velocity_constraint_active: bool = False
    unconstrained_upper_velocity_value_m_s: np.ndarray | None = None
    upper_velocity_constraint_residual_m_s: np.ndarray | None = None


def tetra_mini_bubble_velocity(
    points: np.ndarray,
    tets: np.ndarray,
    pressure_pa: np.ndarray,
    *,
    viscosity_pa_s: float,
    density_kg_m3: float,
    dt_s: float,
    viscous_form: str = "vector_laplacian",
) -> np.ndarray:
    """Reconstruct the condensed MINI velocity bubble in every tetrahedron.

    The pressure stabilization used by the MINI element is obtained by
    eliminating the element-interior velocity ``b*u_b``.  The same ``u_b``
    must be restored when evaluating volume fluxes; otherwise the algebraic
    pressure solve is stable but the physical velocity field is missing its
    through-element mode.  The normalized bubble is
    ``b=256*lambda0*lambda1*lambda2*lambda3``.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.shape != (len(pts),):
        raise ValueError("pressure_pa must contain one P1 value per vertex")
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    result = np.zeros((len(tet_arr), 3), dtype=float)
    if not np.any(valid):
        return result
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    bubble_divergence = (-(32.0 / 105.0) * volume)[:, None, None] * grad
    pressure_load = np.einsum(
        "tia,ti->ta", bubble_divergence, pressure[nodes]
    )
    if _normalize_viscous_form(viscous_form) == "vector_laplacian":
        result[valid] = -pressure_load / np.maximum(
            scalar_momentum[:, None], 1.0e-300
        )
    else:
        bubble_momentum = (
            scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
            + mu * bubble_gradient_tensor
        )
        result[valid] = -np.linalg.solve(
            bubble_momentum, pressure_load[:, :, None]
        )[:, :, 0]
    return result


@dataclass(frozen=True)
class _MiniBubbleMomentumData:
    """Element data for an exact transient MINI-bubble condensation.

    The historical MINI path condensed only ``B_b A_b^-1 B_b.T`` into the
    pressure block.  That is sufficient for a steady, unloaded bubble, but a
    transient body-force problem also has the exact element terms

    ``A_vb = rho/dt * integral(lambda_i*b) I``,
    ``f_b  = integral(b*f_body) + rho/dt*integral(b*u_old)``,

    where ``b=256*lambda0*lambda1*lambda2*lambda3``.  Keeping these values in
    one object makes the condensed solve and the reconstructed bubble use the
    identical quadrature-free coefficients.
    """

    valid_tet_indices: np.ndarray
    nodes: np.ndarray
    bubble_momentum_n_s_m: np.ndarray
    inverse_bubble_momentum_m_s_n: np.ndarray
    bubble_divergence_m2: np.ndarray
    vertex_bubble_inertia_n_s_m: np.ndarray
    bubble_rhs_n: np.ndarray
    previous_bubble_velocity_m_s: np.ndarray


def _mini_bubble_momentum_data(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    previous_vertex_velocity_m_s: np.ndarray,
    previous_bubble_velocity_m_s: np.ndarray | None,
    body_force_density_n_m3: np.ndarray | None,
    viscosity_pa_s: float,
    inertia_density_kg_m3: float,
    dt_s: float,
    viscous_form: str,
) -> _MiniBubbleMomentumData:
    """Return exact local MINI momentum, body-load, and history terms."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    old_vertex = np.asarray(previous_vertex_velocity_m_s, dtype=float)
    if old_vertex.shape != pts.shape:
        raise ValueError("previous_vertex_velocity_m_s must match points")
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    valid_indices = np.flatnonzero(valid)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    tet_count = len(tet_arr)

    if previous_bubble_velocity_m_s is None:
        old_bubble_all = np.zeros((tet_count, 3), dtype=float)
    else:
        old_bubble_all = np.asarray(previous_bubble_velocity_m_s, dtype=float)
        if old_bubble_all.shape != (tet_count, 3):
            raise ValueError(
                "mini_bubble_previous_velocity_m_s must have shape "
                "(n_tets, 3)"
            )
    old_bubble = old_bubble_all[valid]

    if body_force_density_n_m3 is None:
        body_density = np.zeros((len(nodes), 3), dtype=float)
    else:
        supplied_body = np.asarray(body_force_density_n_m3, dtype=float)
        if supplied_body.shape == (3,):
            body_density = np.broadcast_to(supplied_body, (len(nodes), 3)).copy()
        elif supplied_body.shape == (tet_count, 3):
            body_density = supplied_body[valid].copy()
        else:
            raise ValueError(
                "mini_bubble_body_force_density_n_m3 must have shape (3,) "
                "or (n_tets, 3)"
            )
    if not np.all(np.isfinite(body_density)):
        raise ValueError("MINI bubble body-force density must be finite")

    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(inertia_density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    bubble_momentum = (
        scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
    )
    if _normalize_viscous_form(viscous_form) == "symmetric_gradient":
        bubble_momentum = bubble_momentum + mu * bubble_gradient_tensor
    inverse_bubble_momentum = np.linalg.inv(bubble_momentum)

    bubble_integral = (32.0 / 105.0) * volume
    vertex_bubble_mass = (8.0 / 105.0) * volume
    bubble_divergence = -bubble_integral[:, None, None] * grad
    vertex_bubble_inertia = density * vertex_bubble_mass / dt

    # Exact backward-Euler history tested with b: the old P1 field contributes
    # four equal int(lambda_i*b) terms, and the old bubble contributes int(b^2).
    old_vertex_sum = np.sum(old_vertex[nodes], axis=1)
    bubble_rhs = bubble_integral[:, None] * body_density
    bubble_rhs += (density / dt) * (
        vertex_bubble_mass[:, None] * old_vertex_sum
        + bubble_mass[:, None] * old_bubble
    )
    return _MiniBubbleMomentumData(
        valid_tet_indices=valid_indices,
        nodes=nodes,
        bubble_momentum_n_s_m=bubble_momentum,
        inverse_bubble_momentum_m_s_n=inverse_bubble_momentum,
        bubble_divergence_m2=bubble_divergence,
        vertex_bubble_inertia_n_s_m=vertex_bubble_inertia,
        bubble_rhs_n=bubble_rhs,
        previous_bubble_velocity_m_s=old_bubble,
    )


def _apply_exact_mini_bubble_condensation(
    momentum: sparse.csr_matrix,
    divergence: sparse.csr_matrix,
    full_momentum_rhs: np.ndarray,
    data: _MiniBubbleMomentumData,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Condense loaded transient MINI bubbles into the P1 mixed system."""

    nodes = np.asarray(data.nodes, dtype=int)
    n_vertices = int(divergence.shape[0])
    n_dofs = 3 * n_vertices
    if len(nodes) == 0:
        return (
            momentum,
            divergence,
            np.asarray(full_momentum_rhs, dtype=float).copy(),
            np.zeros(n_vertices, dtype=float),
        )
    inverse = np.asarray(data.inverse_bubble_momentum_m_s_n, dtype=float)
    cross = np.asarray(data.vertex_bubble_inertia_n_s_m, dtype=float)
    bubble_divergence = np.asarray(data.bubble_divergence_m2, dtype=float)
    inverse_rhs = np.einsum("tab,tb->ta", inverse, data.bubble_rhs_n)

    # A_hat = A_vv - A_vb A_bb^-1 A_bv.  Assemble nine component
    # blocks separately to avoid a (n_tet,4,3,4,3) temporary on large meshes.
    node_rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    node_columns = np.tile(nodes, (1, 4)).reshape(-1)
    momentum_correction = sparse.csr_matrix((n_dofs, n_dofs), dtype=float)
    for component_a in range(3):
        for component_b in range(3):
            local_scalar = (
                cross * cross * inverse[:, component_a, component_b]
            )
            local = np.broadcast_to(
                local_scalar[:, None, None], (len(nodes), 4, 4)
            )
            block = sparse.coo_matrix(
                (
                    local.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=(n_dofs, n_dofs),
            ).tocsr()
            momentum_correction = momentum_correction + block
    condensed_momentum = (momentum - momentum_correction).tocsr()

    # B_hat = B_v - B_b A_bb^-1 A_bv.  Every one of the four local P1
    # velocity nodes has the same scalar vertex-bubble mass coupling.
    divergence_factor = np.einsum(
        "tia,tab,t->tib", bubble_divergence, inverse, cross
    )
    divergence_correction = sparse.csr_matrix(
        divergence.shape, dtype=float
    )
    pressure_rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    for component in range(3):
        local = np.broadcast_to(
            divergence_factor[:, :, component, None],
            (len(nodes), 4, 4),
        )
        block = sparse.coo_matrix(
            (
                local.reshape(-1),
                (
                    pressure_rows,
                    3 * node_columns + component,
                ),
            ),
            shape=divergence.shape,
        ).tocsr()
        divergence_correction = divergence_correction + block
    condensed_divergence = (divergence - divergence_correction).tocsr()

    # The vertex equation has the old-bubble cross-mass load before
    # condensation, while eliminating the new bubble subtracts
    # A_vb*A_bb^-1*f_b.  Both are exact element contributions.
    rhs = np.asarray(full_momentum_rhs, dtype=float).copy()
    vertex_local_rhs = cross[:, None] * (
        data.previous_bubble_velocity_m_s - inverse_rhs
    )
    for local_vertex in range(4):
        for component in range(3):
            np.add.at(
                rhs,
                3 * nodes[:, local_vertex] + component,
                vertex_local_rhs[:, component],
            )

    # B_hat*u - S*p = -B_b*A_bb^-1*f_b.
    continuity_rhs = np.zeros(n_vertices, dtype=float)
    local_continuity_rhs = -np.einsum(
        "tia,ta->ti", bubble_divergence, inverse_rhs
    )
    for local_pressure in range(4):
        np.add.at(
            continuity_rhs,
            nodes[:, local_pressure],
            local_continuity_rhs[:, local_pressure],
        )
    return condensed_momentum, condensed_divergence, rhs, continuity_rhs


def _reconstruct_exact_mini_bubble_velocity(
    data: _MiniBubbleMomentumData,
    tets: np.ndarray,
    vertex_velocity_m_s: np.ndarray,
    pressure_pa: np.ndarray,
) -> np.ndarray:
    """Reconstruct bubbles from the same loaded transient local equation."""

    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(vertex_velocity_m_s, dtype=float)
    pressure = np.asarray(pressure_pa, dtype=float)
    result = np.zeros((len(tet_arr), 3), dtype=float)
    if len(data.nodes) == 0:
        return result
    current_vertex_sum = np.sum(velocity[data.nodes], axis=1)
    vertex_coupling = (
        data.vertex_bubble_inertia_n_s_m[:, None] * current_vertex_sum
    )
    pressure_load = np.einsum(
        "tia,ti->ta", data.bubble_divergence_m2, pressure[data.nodes]
    )
    local_rhs = data.bubble_rhs_n - vertex_coupling - pressure_load
    result[data.valid_tet_indices] = np.einsum(
        "tab,tb->ta", data.inverse_bubble_momentum_m_s_n, local_rhs
    )
    return result


@dataclass(frozen=True)
class ViscousVelocityResult:
    """Forces and convergence data returned by the tetra-viscous solve."""

    residual_l2_n: float
    velocity_linf_m_s: float
    solver_info: int
    operator_diagonal_n_s_m: np.ndarray
    # Direct PR35 Case-12 Newtonian Cauchy force used by the momentum solver:
    #
    #   sigma = mu * (grad(u) + grad(u).T),
    #   F_i = -sum_T |T| * sigma_T @ grad(N_i) = -K_mu @ u.
    #
    # This is a solver force, not a residual-based diagnostic.
    cauchy_force_n: np.ndarray | None = None
    # Physical right-hand-side force associated with any explicit linear
    # velocity-constraint multiplier in the saddle system.
    constraint_force_n: np.ndarray | None = None


def _axisymmetric_ring_indices(
    points: np.ndarray,
    *,
    tolerance_m: float = 1.0e-11,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return cylindrical radii and one ring index per spatial point."""

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_points, 3)")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius = np.hypot(pts[:, 0], pts[:, 1])
    meridian = np.column_stack((radius, pts[:, 2]))
    keys = np.rint(meridian / tolerance).astype(np.int64)
    _unique, ring = np.unique(keys, axis=0, return_inverse=True)
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0
    return radius, ring, ring_count


def _exact_axisymmetric_pressure_transform(
    points: np.ndarray,
    *,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Map one reduced P1 pressure coefficient to each meridian ring."""

    pts = np.asarray(points, dtype=float)
    _radius, ring, ring_count = _axisymmetric_ring_indices(
        pts, tolerance_m=tolerance_m
    )
    transform = sparse.coo_matrix(
        (
            np.ones(len(pts), dtype=float),
            (np.arange(len(pts), dtype=int), ring),
        ),
        shape=(len(pts), ring_count),
    ).tocsr()
    return transform, ring


def _exact_axisymmetric_velocity_transform(
    points: np.ndarray,
    constrained_dofs: np.ndarray,
    *,
    tangent_vertex_directions: np.ndarray | None = None,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return a Cartesian velocity basis for an axisymmetric node set.

    Vertices of a revolved tetra mesh are grouped by their common ``(r, z)``
    meridian coordinate.  Each unconstrained off-axis ring receives one
    radial and one axial velocity degree of freedom.  Axis vertices retain
    only axial velocity, which is the regular axisymmetric limit.  A nonzero
    tangent direction replaces the two meridional velocity degrees of freedom
    by one sliding degree of freedom, allowing a contact-line no-penetration
    condition to be imposed in the saddle-point system rather than projected
    afterward.

    ``points`` may contain either the P1 mesh vertices or the complete P2
    velocity-node set (vertices followed by tetra-edge midpoints).  Thus the
    same construction constrains every Taylor--Hood velocity degree of
    freedom, not merely the returned vertex velocities.
    """

    pts = np.asarray(points, dtype=float)
    constrained = np.asarray(constrained_dofs, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_vertices, 3)")
    if constrained.shape != (3 * len(pts),):
        raise ValueError("constrained_dofs must contain three entries per vertex")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius, geometric_ring, _geometric_ring_count = _axisymmetric_ring_indices(
        pts, tolerance_m=tolerance
    )

    vertex_constrained = constrained.reshape((-1, 3))
    if np.any(vertex_constrained != vertex_constrained[:, :1]):
        raise ValueError(
            "Exact axisymmetric reduction currently requires whole-vertex constraints"
        )
    vertex_fixed = vertex_constrained[:, 0]

    tangent = None
    tangent_active = np.zeros(len(pts), dtype=bool)
    if tangent_vertex_directions is not None:
        tangent = np.asarray(tangent_vertex_directions, dtype=float)
        if tangent.shape != pts.shape:
            raise ValueError("tangent_vertex_directions must match points")
        tangent_norm = np.linalg.norm(tangent, axis=1)
        tangent_active = tangent_norm > 1.0e-14
        tangent = tangent.copy()
        tangent[tangent_active] /= tangent_norm[tangent_active, None]

    # Coincident geometric nodes may legitimately belong to different
    # boundary spaces (for example a fixed solid seed node and a free PR37
    # contact-line node).  Pressure remains one coefficient per geometric
    # (r,z) ring, but velocity groups must also respect fixed/free and
    # tangent/free classifications.
    velocity_key = np.column_stack(
        (
            geometric_ring,
            vertex_fixed.astype(np.int8),
            tangent_active.astype(np.int8),
        )
    )
    _unique_velocity_key, ring = np.unique(
        velocity_key, axis=0, return_inverse=True
    )
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0

    radial_column = np.full(ring_count, -1, dtype=int)
    axial_column = np.full(ring_count, -1, dtype=int)
    tangent_column = np.full(ring_count, -1, dtype=int)
    velocity_dofs = 0
    for group in range(ring_count):
        members = np.flatnonzero(ring == group)
        if members.size == 0 or vertex_fixed[members[0]]:
            continue
        if tangent_active[members[0]]:
            tangent_column[group] = velocity_dofs
            velocity_dofs += 1
            continue
        if float(np.mean(radius[members])) > 2.0 * tolerance:
            radial_column[group] = velocity_dofs
            velocity_dofs += 1
        axial_column[group] = velocity_dofs
        velocity_dofs += 1

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for vertex in range(len(pts)):
        group = int(ring[vertex])
        if vertex_fixed[vertex]:
            continue
        if tangent_column[group] >= 0:
            assert tangent is not None
            column = int(tangent_column[group])
            for component in range(3):
                value = float(tangent[vertex, component])
                if abs(value) > 1.0e-15:
                    rows.append(3 * vertex + component)
                    columns.append(column)
                    values.append(value)
            continue
        if radial_column[group] >= 0:
            inverse_radius = 1.0 / max(float(radius[vertex]), tolerance)
            column = int(radial_column[group])
            rows.extend((3 * vertex, 3 * vertex + 1))
            columns.extend((column, column))
            values.extend(
                (
                    float(pts[vertex, 0]) * inverse_radius,
                    float(pts[vertex, 1]) * inverse_radius,
                )
            )
        if axial_column[group] >= 0:
            rows.append(3 * vertex + 2)
            columns.append(int(axial_column[group]))
            values.append(1.0)

    velocity_transform = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(3 * len(pts), velocity_dofs),
    ).tocsr()
    return velocity_transform, ring


def _exact_axisymmetric_transforms(
    points: np.ndarray,
    constrained_dofs: np.ndarray,
    *,
    tangent_vertex_directions: np.ndarray | None = None,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Return velocity and pressure transforms for a P1 axisymmetric solve.

    Galerkin reduction with both transforms constrains velocity *and* pressure
    during the solve; it is not an a-posteriori azimuthal average.
    """

    velocity_transform, velocity_ring = _exact_axisymmetric_velocity_transform(
        points,
        constrained_dofs,
        tangent_vertex_directions=tangent_vertex_directions,
        tolerance_m=tolerance_m,
    )
    pressure_transform, pressure_ring = _exact_axisymmetric_pressure_transform(
        points, tolerance_m=tolerance_m
    )
    # Velocity rings may be split by boundary-condition class while pressure
    # retains one coefficient per geometric meridian ring.  The mixed
    # Galerkin products below support these distinct bases directly.
    return velocity_transform, pressure_transform, velocity_ring


def implicit_tetra_stokes_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    inertia_weight: float = 1.0,
    continuity_source_m3_s: np.ndarray | None = None,
    continuity_velocity_coupling: sparse.spmatrix | None = None,
    mini_bubble_consistent_momentum: bool = False,
    mini_bubble_body_force_density_n_m3: np.ndarray | None = None,
    mini_bubble_previous_velocity_m_s: np.ndarray | None = None,
    constrained_vertices: np.ndarray | None = None,
    prescribed_vertex_velocities_m_s: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    linear_velocity_constraints: sparse.spmatrix | None = None,
    linear_velocity_constraint_rhs_m_s: np.ndarray | None = None,
    pressure_stabilization_coefficient: float = 1.0 / 12.0,
    pressure_stabilization_method: str = "mini",
    pressure_relative_regularization: float = 1.0e-10,
    rtol: float = 1.0e-8,
    maxiter: int = 500,
    symmetric_equilibration_steps: int = 0,
    linear_system_cache: dict | None = None,
    case_pressure_continuity_model: object | None = None,
    linear_residual_refinement_steps: int = 0,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Solve the coupled PR33/PR35 velocity-pressure system on P1 tetrahedra.

    The earlier split projection replaced the inverse viscous operator in the
    pressure Schur complement by its diagonal.  That approximation is poor in
    a thin film and can leave alternating radial fluxes.  This routine solves
    the stabilized saddle-point system directly:

    ``[A  B.T; B  -S] [u, p] = [M u_old / dt + F, 0]``.

    ``A`` contains inertia, PR35 viscosity, and optional implicit capillarity;
    ``B`` is the PR33 weak divergence, and ``S`` is the standard equal-order
    pressure stabilization.  ``continuity_source_m3_s`` supplies the weak
    conservative transfer row in ``B u-S p=q``; omitting it gives ``q=0``.
    No case-specific profile or validation datum is used by this operator.

    An optional case-owned thin-film pressure/continuity reduction may supply
    a conservative flux RHS and a reduced pressure basis. It never replaces
    B.T or K_mu in momentum or the named pressure/Cauchy force arrays. Its
    default is None, retaining the original PR33/PR35 equations exactly.

    ``mini_bubble_consistent_momentum`` is deliberately opt-in so historical
    cases retain their original algebra.  When enabled with MINI pressure
    stabilization, the solver also condenses the exact bubble body-force
    load, vertex--bubble inertial cross block, and previous P1/bubble history.
    The caller supplies a volumetric force density (for gravity,
    ``rho*[0,0,-g]``) in addition to its ordinary assembled P1 vertex loads.
    """

    points_arr = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocity.shape != points_arr.shape or force.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (len(points_arr),):
        raise ValueError("masses_kg must have one entry per vertex.")

    dt = max(float(dt_s), 1.0e-30)
    inertia = max(float(inertia_weight), 0.0)
    mass_diagonal = np.repeat(inertia * np.maximum(masses, 0.0) / dt, 3)
    viscosity_scalar = float(
        np.asarray(viscosity_pa_s, dtype=float).reshape(-1)[0]
    )
    assembly_cache = (
        linear_system_cache.setdefault("operator_assembly", {})
        if linear_system_cache is not None
        else None
    )
    assembly_key = (
        int(points_arr.__array_interface__["data"][0]),
        points_arr.shape,
        int(tet_arr.__array_interface__["data"][0]),
        tet_arr.shape,
        float(viscosity_scalar),
        str(viscous_form),
        float(dt),
        float(inertia),
        str(pressure_stabilization_method).lower(),
        float(pressure_stabilization_coefficient),
        bool(mini_bubble_consistent_momentum),
    )
    reuse_assembly = bool(
        assembly_cache is not None
        and assembly_cache.get("key") == assembly_key
    )
    if reuse_assembly:
        viscous_stiffness = assembly_cache["viscous_stiffness"]
    else:
        viscous_stiffness = tetra_viscous_stiffness_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s,
            viscous_form=viscous_form,
        )
    momentum = viscous_stiffness + sparse.diags(
        mass_diagonal, format="csr"
    )
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != momentum.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        momentum = momentum + extra

    stabilization_method = str(pressure_stabilization_method).lower()
    if bool(mini_bubble_consistent_momentum) and stabilization_method != "mini":
        raise ValueError(
            "mini_bubble_consistent_momentum requires MINI stabilization"
        )
    if (
        not bool(mini_bubble_consistent_momentum)
        and (
            mini_bubble_body_force_density_n_m3 is not None
            or mini_bubble_previous_velocity_m_s is not None
        )
    ):
        raise ValueError(
            "MINI bubble body/history data require "
            "mini_bubble_consistent_momentum=True"
        )

    constrained = constrained_dof_mask(len(points_arr), constrained_vertices)
    prescribed_velocity = np.zeros_like(points_arr)
    if prescribed_vertex_velocities_m_s is not None:
        prescribed_velocity = np.asarray(
            prescribed_vertex_velocities_m_s, dtype=float
        ).copy()
        if prescribed_velocity.shape != points_arr.shape:
            raise ValueError(
                "prescribed_vertex_velocities_m_s must match points"
            )
        prescribed_dof_mask = np.linalg.norm(
            prescribed_velocity, axis=1
        ) > 0.0
        constrained_vertex_mask = constrained.reshape((-1, 3))[:, 0]
        if np.any(prescribed_dof_mask & ~constrained_vertex_mask):
            raise ValueError(
                "nonzero prescribed velocity requires a constrained vertex"
            )
    prescribed_vector = prescribed_velocity.reshape(-1)
    free = ~constrained
    divergence = (
        assembly_cache["divergence"]
        if reuse_assembly
        else tet_vertex_divergence_matrix(points_arr, tet_arr)
    )
    continuity_source = (
        np.zeros(len(points_arr), dtype=float)
        if continuity_source_m3_s is None
        else np.asarray(continuity_source_m3_s, dtype=float)
    )
    if continuity_source.shape != (len(points_arr),):
        raise ValueError(
            "continuity_source_m3_s must have one value per pressure vertex"
        )
    mini_momentum_data = None
    cached_stabilization = (
        assembly_cache.get("stabilization")
        if reuse_assembly
        else None
    )
    cached_density = (
        assembly_cache.get("density")
        if reuse_assembly
        else None
    )
    if cached_stabilization is not None:
        stabilization = cached_stabilization
        density = float(cached_density)
    elif stabilization_method == "mini":
        valid_tet, tet_volume, _tet_gradient = _tet_shape_gradients(
            points_arr, tet_arr
        )
        liquid_volume = float(np.sum(tet_volume[valid_tet]))
        density = float(np.sum(masses)) / max(liquid_volume, 1.0e-300)
        stabilization = tetra_mini_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
    else:
        stabilization = tetra_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            coefficient=float(pressure_stabilization_coefficient),
        )
        density = 0.0
    if assembly_cache is not None and not reuse_assembly:
        assembly_cache.clear()
        assembly_cache.update(
            {
                "key": assembly_key,
                "viscous_stiffness": viscous_stiffness,
                "divergence": divergence,
                "stabilization": stabilization,
                "density": float(density),
            }
        )
        linear_system_cache["operator_assembly_builds"] = int(
            linear_system_cache.get("operator_assembly_builds", 0)
        ) + 1
    elif reuse_assembly and linear_system_cache is not None:
        linear_system_cache["operator_assembly_reuses"] = int(
            linear_system_cache.get("operator_assembly_reuses", 0)
        ) + 1
    full_momentum_rhs = (
        mass_diagonal * velocity.reshape(-1) + force.reshape(-1)
    )
    bubble_continuity_rhs = np.zeros(len(points_arr), dtype=float)
    if bool(mini_bubble_consistent_momentum):
        mini_momentum_data = _mini_bubble_momentum_data(
            points_arr,
            tet_arr,
            previous_vertex_velocity_m_s=velocity,
            previous_bubble_velocity_m_s=mini_bubble_previous_velocity_m_s,
            body_force_density_n_m3=mini_bubble_body_force_density_n_m3,
            viscosity_pa_s=viscosity_scalar,
            inertia_density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
        (
            momentum,
            divergence,
            full_momentum_rhs,
            bubble_continuity_rhs,
        ) = _apply_exact_mini_bubble_condensation(
            momentum,
            divergence,
            full_momentum_rhs,
            mini_momentum_data,
        )
    pressure_offset = np.zeros(len(points_arr), dtype=float)
    continuity_stabilization = stabilization
    velocity_transform = None
    pressure_transform = None
    if case_pressure_continuity_model is not None:
        if (not bool(enforce_exact_axisymmetry)
                or stabilization_method != "mini"
                or mini_bubble_consistent_momentum):
            raise ValueError("Case thin-film reduction requires axisymmetric P1/MINI without bubble momentum condensation")
        velocity_transform, pressure_transform, _ring = _exact_axisymmetric_transforms(
            points_arr, constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            tolerance_m=float(axisymmetry_tolerance_m),
        )
        pressure_transform, pressure_offset, film_gradient, film_stabilization = (
            case_pressure_continuity_model.prepare(
                points=points_arr, tets=tet_arr,
                pressure_transform=pressure_transform,
                viscosity_pa_s=viscosity_scalar,
                inertia_density_kg_m3=inertia * density,
                dt_s=dt, viscous_form=viscous_form,
            )
        )
        # Conservative case RHS: replace the film's condensed radial flux,
        # rather than adding a Reynolds flux to the existing FEM flux.
        continuity_stabilization = (stabilization - film_stabilization).tocsr()
        continuity_operator = (divergence + film_gradient).tocsr()
    else:
        continuity_operator = divergence
    if continuity_velocity_coupling is not None:
        velocity_coupling = sparse.csr_matrix(
            continuity_velocity_coupling
        )
        if velocity_coupling.shape != divergence.shape:
            raise ValueError(
                "continuity_velocity_coupling must have shape "
                "(n_pressure_vertices, 3*n_vertices)"
            )
        continuity_operator = (continuity_operator - velocity_coupling).tocsr()
    divergence_free = divergence[:, free].tocsr()
    continuity_free = continuity_operator[:, free].tocsr()
    schur_scale = continuity_free @ sparse.diags(
        1.0 / np.maximum(np.abs(momentum.diagonal()[free]), 1.0e-300),
        format="csr",
    ) @ divergence_free.T
    pressure_scale = (
        float(np.mean(np.abs((schur_scale + stabilization).diagonal())))
        if stabilization.shape[0]
        else 0.0
    )
    pressure_regularization = max(
        float(pressure_relative_regularization) * max(pressure_scale, 1.0e-30),
        1.0e-30,
    )
    pressure_block = -(
        continuity_stabilization
        + pressure_regularization
        * sparse.eye(stabilization.shape[0], format="csr")
    )
    # Eliminate the nonhomogeneous Dirichlet trace u=g from both mixed
    # equations.  Omitting either term makes the pressure solve compensate a
    # boundary motion that is absent from its algebraic continuity equation:
    #
    #   A_ff u_f + B_f.T p = f_f - A_fc g_c
    #   B_f u_f - S p     =       - B_c g_c.
    momentum_rhs = (
        full_momentum_rhs
        - np.asarray(divergence.T @ pressure_offset).ravel()
        - np.asarray(momentum @ prescribed_vector).ravel()
    )[free]
    continuity_rhs = (
        bubble_continuity_rhs
        + continuity_source
        - np.asarray(pressure_block @ pressure_offset).ravel()
        - np.asarray(
            continuity_operator @ prescribed_vector, dtype=float
        ).ravel()
    )
    constraint_free = None
    constraint_rhs = np.empty(0, dtype=float)
    if linear_velocity_constraints is not None:
        constraint = sparse.csr_matrix(linear_velocity_constraints)
        if constraint.shape[1] != 3 * len(points_arr):
            raise ValueError(
                "linear_velocity_constraints must have 3*n_vertices columns"
            )
        supplied_rhs = np.asarray(
            linear_velocity_constraint_rhs_m_s, dtype=float
        ).reshape(-1)
        if supplied_rhs.shape != (constraint.shape[0],):
            raise ValueError(
                "linear_velocity_constraint_rhs_m_s must match constraint rows"
            )
        constraint_rhs = supplied_rhs - np.asarray(
            constraint @ prescribed_vector, dtype=float
        ).ravel()
        constraint_free = constraint[:, free].tocsr()
    if bool(enforce_exact_axisymmetry):
        if velocity_transform is None:
            velocity_transform, pressure_transform, _ring = (
                _exact_axisymmetric_transforms(
                    points_arr,
                    constrained,
                    tangent_vertex_directions=tangent_vertex_directions,
                    tolerance_m=float(axisymmetry_tolerance_m),
                )
            )
        velocity_transform_free = velocity_transform[free, :].tocsr()
        reduced_momentum = (
            velocity_transform_free.T
            @ momentum[free][:, free]
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_gradient = (
            pressure_transform.T
            @ divergence_free
            @ velocity_transform_free
        ).tocsr()
        reduced_continuity = (
            pressure_transform.T
            @ continuity_free
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_block = (
            pressure_transform.T @ pressure_block @ pressure_transform
        ).tocsr()
        if case_pressure_continuity_model is not None:
            reduced_pressure_block = (reduced_pressure_block
                                      - case_pressure_continuity_model.reynolds_laplacian).tocsr()
        reduced_constraint = (
            constraint_free @ velocity_transform_free
            if constraint_free is not None
            else None
        )
        if reduced_constraint is None:
            system = sparse.bmat(
                (
                    (reduced_momentum, reduced_pressure_gradient.T),
                    (reduced_continuity, reduced_pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (reduced_pressure_block.shape[0], reduced_constraint.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (reduced_constraint.shape[0], reduced_constraint.shape[0])
            )
            system = sparse.bmat(
                (
                    (
                        reduced_momentum,
                        reduced_pressure_gradient.T,
                        reduced_constraint.T,
                    ),
                    (reduced_continuity, reduced_pressure_block, zero_pc),
                    (reduced_constraint, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        reduced_momentum_rhs = np.asarray(
            velocity_transform_free.T @ momentum_rhs, dtype=float
        ).ravel()
        reduced_continuity_rhs = np.asarray(
            pressure_transform.T @ continuity_rhs, dtype=float
        ).ravel()
        rhs = np.concatenate(
            (reduced_momentum_rhs, reduced_continuity_rhs, constraint_rhs)
        )
        velocity_unknowns = int(velocity_transform.shape[1])
        pressure_unknowns = int(pressure_transform.shape[1])
    else:
        reduced_momentum = momentum[free][:, free].tocsr()
        if constraint_free is None:
            system = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T),
                    (continuity_free, pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (pressure_block.shape[0], constraint_free.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (constraint_free.shape[0], constraint_free.shape[0])
            )
            system = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T, constraint_free.T),
                    (continuity_free, pressure_block, zero_pc),
                    (constraint_free, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        rhs = np.concatenate((momentum_rhs, continuity_rhs, constraint_rhs))
        velocity_unknowns = int(np.count_nonzero(free))
        pressure_unknowns = int(pressure_block.shape[0])

    info = 0
    direct_factor = None
    solution_scaling = np.ones(system.shape[0], dtype=float)
    factor_system = system.tocsc()
    factor_rhs = np.asarray(rhs, dtype=float).copy()
    for _ in range(max(int(symmetric_equilibration_steps), 0)):
        row_maximum = np.asarray(
            np.abs(factor_system).max(axis=1).toarray(),
            dtype=float,
        ).reshape(-1)
        diagonal_scaling = 1.0 / np.sqrt(
            np.maximum(row_maximum, 1.0e-300)
        )
        diagonal_scaling = np.clip(
            diagonal_scaling,
            1.0e-12,
            1.0e12,
        )
        scaling_matrix = sparse.diags(
            diagonal_scaling,
            format="csc",
        )
        factor_system = (
            scaling_matrix @ factor_system @ scaling_matrix
        ).tocsc()
        factor_rhs *= diagonal_scaling
        solution_scaling *= diagonal_scaling
    if system.shape[0] <= 100000:
        if linear_system_cache is None:
            solution = solution_scaling * spla.spsolve(
                factor_system,
                factor_rhs,
            )
        else:
            system_csc = factor_system
            # A nonlinear PR37 solve can alternate between the unconstrained
            # and sphere-active-set matrices while changing only the RHS.
            # Retaining only the most recent LU factorization therefore
            # refactorized both matrices on every Cox iteration.  Keep a small
            # exact matrix cache; equality is still bitwise, so no factor is
            # ever reused for a changed operator.
            factor_caches = linear_system_cache.setdefault(
                "factorizations_cached", []
            )
            matching_factor = None
            for cached in factor_caches:
                cached_system = cached.get("system_csc")
                cached_factor = cached.get("factor")
                if (
                    cached_system is not None
                    and cached_factor is not None
                    and cached_system.shape == system_csc.shape
                    and np.array_equal(
                        cached_system.indptr, system_csc.indptr
                    )
                    and np.array_equal(
                        cached_system.indices, system_csc.indices
                    )
                    and np.array_equal(
                        cached_system.data, system_csc.data
                    )
                ):
                    matching_factor = cached_factor
                    break
            if matching_factor is not None:
                solution = solution_scaling * matching_factor.solve(
                    factor_rhs
                )
                direct_factor = matching_factor
                linear_system_cache["hits"] = int(
                    linear_system_cache.get("hits", 0)
                ) + 1
            else:
                factor = spla.splu(system_csc)
                solution = solution_scaling * factor.solve(factor_rhs)
                direct_factor = factor
                factor_caches.append(
                    {
                        "system_csc": system_csc,
                        "factor": factor,
                    }
                )
                if len(factor_caches) > 16:
                    del factor_caches[0]
                linear_system_cache["factorizations"] = int(
                    linear_system_cache.get("factorizations", 0)
                ) + 1
    else:
        diagonal = np.maximum(np.abs(system.diagonal()), 1.0e-30)
        solution, info = spla.minres(
            system,
            rhs,
            M=sparse.diags(1.0 / diagonal, format="csr"),
            rtol=float(rtol),
            maxiter=int(maxiter),
        )
    if info != 0 or not np.all(np.isfinite(solution)):
        solution = spla.lsmr(
            system,
            rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )[0]
        info = -abs(int(info)) if int(info) != 0 else 0

    def refine_linear_solution(values, target_rhs):
        """Numerical residual correction with the same matrix and force RHS.

        Row equilibration balances pressure-continuity and momentum units;
        refinement never changes an operator, source, or prescribed motion.
        Defaults to zero steps for all historical PR33/PR35 callers.
        """
        result = np.asarray(values, dtype=float)
        if direct_factor is None:
            return result
        residual = np.asarray(target_rhs - system @ result).ravel()
        score = float(np.max(np.abs(solution_scaling * residual)))
        for _ in range(max(int(linear_residual_refinement_steps), 0)):
            correction = solution_scaling * direct_factor.solve(solution_scaling * residual)
            candidate = result + correction
            trial_residual = np.asarray(target_rhs - system @ candidate).ravel()
            trial_score = float(np.max(np.abs(solution_scaling * trial_residual)))
            if not np.all(np.isfinite(candidate)) or trial_score >= score:
                break
            result, residual, score = candidate, trial_residual, trial_score
        return result

    solution = refine_linear_solution(solution, rhs)

    if linear_system_cache is not None and direct_factor is not None:
        constraint_count = int(
            0
            if linear_velocity_constraints is None
            else sparse.csr_matrix(linear_velocity_constraints).shape[0]
        )

        def build_velocity_increment_rhs(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            force_increment = np.zeros(3 * len(points_arr), dtype=float)
            if external_forces_increment_n is not None:
                supplied_force = np.asarray(
                    external_forces_increment_n,
                    dtype=float,
                )
                if supplied_force.shape != points_arr.shape:
                    raise ValueError(
                        "external_forces_increment_n must match points"
                    )
                force_increment = supplied_force.reshape(-1)
            source_increment = np.zeros(len(points_arr), dtype=float)
            if continuity_source_increment_m3_s is not None:
                source_increment = np.asarray(
                    continuity_source_increment_m3_s,
                    dtype=float,
                ).reshape(-1)
                if source_increment.shape != (len(points_arr),):
                    raise ValueError(
                        "continuity_source_increment_m3_s must have one "
                        "value per pressure vertex"
                    )
            constraint_increment = np.zeros(
                constraint_count,
                dtype=float,
            )
            if linear_velocity_constraint_rhs_increment_m_s is not None:
                constraint_increment = np.asarray(
                    linear_velocity_constraint_rhs_increment_m_s,
                    dtype=float,
                ).reshape(-1)
                if constraint_increment.shape != (constraint_count,):
                    raise ValueError(
                        "linear_velocity_constraint_rhs_increment_m_s "
                        "must match the active constraint rows"
                    )

            if bool(enforce_exact_axisymmetry):
                assert velocity_transform is not None
                assert pressure_transform is not None
                increment_momentum_rhs = np.asarray(
                    velocity_transform_free.T
                    @ force_increment[free],
                    dtype=float,
                ).ravel()
                increment_continuity_rhs = np.asarray(
                    pressure_transform.T @ source_increment,
                    dtype=float,
                ).ravel()
            else:
                increment_momentum_rhs = force_increment[free]
                increment_continuity_rhs = source_increment
            return np.concatenate(
                (
                    increment_momentum_rhs,
                    increment_continuity_rhs,
                    constraint_increment,
                )
            )

        def velocity_from_increment_solution(
            increment_solution: np.ndarray,
        ) -> np.ndarray:
            supplied_solution = np.asarray(
                increment_solution,
                dtype=float,
            ).reshape(-1)
            if not np.all(np.isfinite(supplied_solution)):
                raise RuntimeError(
                    "cached PR35 RHS-increment solve is not finite"
                )
            increment_velocity = np.zeros(
                3 * len(points_arr),
                dtype=float,
            )
            if bool(enforce_exact_axisymmetry):
                increment_velocity = np.asarray(
                    velocity_transform
                    @ supplied_solution[:velocity_unknowns],
                    dtype=float,
                ).ravel()
            else:
                increment_velocity[free] = supplied_solution[
                    :velocity_unknowns
                ]
            return increment_velocity.reshape(points_arr.shape)

        def solve_velocity_increment(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            """Apply the current exact LU to one physical RHS increment."""

            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=external_forces_increment_n,
                continuity_source_increment_m3_s=(
                    continuity_source_increment_m3_s
                ),
                linear_velocity_constraint_rhs_increment_m_s=(
                    linear_velocity_constraint_rhs_increment_m_s
                ),
            )
            increment_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            increment_solution = refine_linear_solution(increment_solution, increment_rhs)
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + 1
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return velocity_from_increment_solution(increment_solution)

        def solve_velocity_increments(
            increments: list[dict[str, np.ndarray | None]],
        ) -> np.ndarray:
            """Apply one multi-RHS LU solve to several physical increments."""

            if not increments:
                return np.empty((0,) + points_arr.shape, dtype=float)
            rhs_columns = [
                build_velocity_increment_rhs(
                    external_forces_increment_n=increment.get(
                        "external_forces_increment_n"
                    ),
                    continuity_source_increment_m3_s=increment.get(
                        "continuity_source_increment_m3_s"
                    ),
                    linear_velocity_constraint_rhs_increment_m_s=(
                        increment.get(
                            "linear_velocity_constraint_rhs_increment_m_s"
                        )
                    ),
                )
                for increment in increments
            ]
            solved_columns = np.asarray(
                direct_factor.solve(
                    solution_scaling[:, None]
                    * np.column_stack(rhs_columns)
                ),
                dtype=float,
            )
            solved_columns *= solution_scaling[:, None]
            if solved_columns.ndim == 1:
                solved_columns = solved_columns[:, None]
            for column, column_rhs in enumerate(rhs_columns):
                solved_columns[:, column] = refine_linear_solution(solved_columns[:, column], column_rhs)
            result = np.stack(
                [
                    velocity_from_increment_solution(
                        solved_columns[:, column]
                    )
                    for column in range(solved_columns.shape[1])
                ],
                axis=0,
            )
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + len(increments)
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return result

        linear_system_cache["solve_velocity_increment"] = (
            solve_velocity_increment
        )
        linear_system_cache["solve_velocity_increments"] = (
            solve_velocity_increments
        )

    if bool(enforce_exact_axisymmetry):
        assert velocity_transform is not None and pressure_transform is not None
        velocity_vec = prescribed_vector + np.asarray(
            velocity_transform @ solution[:velocity_unknowns], dtype=float
        ).ravel()
        pressure = np.asarray(
            pressure_transform
            @ solution[
                velocity_unknowns : velocity_unknowns + pressure_unknowns
            ],
            dtype=float,
        ).ravel()
    else:
        velocity_vec = prescribed_vector.copy()
        velocity_vec[free] = solution[:velocity_unknowns]
        pressure = np.asarray(
            solution[velocity_unknowns : velocity_unknowns + pressure_unknowns],
            dtype=float,
        )
    constraint_multipliers = np.asarray(
        solution[velocity_unknowns + pressure_unknowns :],
        dtype=float,
    )
    pressure = pressure + pressure_offset
    if linear_velocity_constraints is None:
        constraint_force = np.zeros(3 * len(points_arr), dtype=float)
    else:
        constraint_force = -np.asarray(
            sparse.csr_matrix(linear_velocity_constraints).T
            @ constraint_multipliers,
            dtype=float,
        ).reshape(-1)
    projected = velocity_vec.reshape(points_arr.shape)
    continuity = (
        continuity_operator @ velocity_vec
        - stabilization @ pressure
        - bubble_continuity_rhs
        - continuity_source
    )
    if case_pressure_continuity_model is not None:
        case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
            np.max(np.abs(divergence @ velocity_vec - stabilization @ pressure
                          - bubble_continuity_rhs - continuity_source)))
        continuity = np.asarray(
            reduced_continuity @ solution[:velocity_unknowns]
            + reduced_pressure_block @ solution[velocity_unknowns:velocity_unknowns + pressure_unknowns]
            - reduced_continuity_rhs,
        ).ravel()
        case_pressure_continuity_model.record_solution(
            continuity, solution[velocity_unknowns:velocity_unknowns + pressure_unknowns],
            velocity_vec, pressure, divergence @ velocity_vec)
    momentum_residual = (
        momentum @ velocity_vec
        + divergence.T @ pressure
        - constraint_force
        - full_momentum_rhs
    )
    mini_bubble_velocity = None
    if stabilization_method == "mini":
        if mini_momentum_data is not None:
            mini_bubble_velocity = _reconstruct_exact_mini_bubble_velocity(
                mini_momentum_data,
                tet_arr,
                projected,
                pressure,
            )
        else:
            mini_bubble_velocity = tetra_mini_bubble_velocity(
                points_arr,
                tet_arr,
                pressure,
                viscosity_pa_s=viscosity_scalar,
                density_kg_m3=inertia * density,
                dt_s=dt,
                viscous_form=viscous_form,
            )
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(
            np.sqrt(
                np.mean(
                    (
                        divergence @ velocity.reshape(-1)
                        - continuity_source
                    )
                    ** 2
                )
            )
        ),
        residual_after_m3_s=float(np.sqrt(np.mean(continuity**2))),
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))),
        pressure_linf_pa=float(np.max(np.abs(pressure))),
        solver_info=int(info),
        mini_bubble_velocity_m_s=mini_bubble_velocity,
        pressure_force_n=np.asarray(
            -divergence.T @ pressure, dtype=float
        ).reshape(points_arr.shape),
    )
    # This is exactly the Case-12 tetra-Cauchy force.  ``viscous_stiffness`` is
    # the same K_mu already present in the solved momentum block, so this force
    # is part of the solver equation rather than a post-hoc residual split.
    cauchy_force = -np.asarray(
        viscous_stiffness @ velocity_vec, dtype=float
    ).reshape(points_arr.shape)
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(np.sqrt(np.mean(momentum_residual[free] ** 2)))
        if np.any(free)
        else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(projected, axis=1))),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(momentum.diagonal(), dtype=float),
        cauchy_force_n=cauchy_force,
        constraint_force_n=constraint_force.reshape(points_arr.shape),
    )
    if linear_system_cache is not None and direct_factor is not None:
        def solve_updated_external_forces(
            updated_external_forces_n: np.ndarray,
        ) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
            """Solve a changed force RHS with the exact current PR35 matrix.

            Only the external nodal force may change.  All geometry,
            constraints, continuity data, and operator coefficients remain
            those of the factorized current step.  Named pressure and Cauchy
            forces are evaluated directly from that accepted solution.
            """

            updated_force = np.asarray(updated_external_forces_n, dtype=float)
            if updated_force.shape != points_arr.shape:
                raise ValueError("updated_external_forces_n must match points")
            force_increment = updated_force - force
            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=force_increment,
            )
            increment_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            updated_solution = refine_linear_solution(solution + increment_solution, rhs + increment_rhs)
            if bool(enforce_exact_axisymmetry):
                updated_velocity_vec = prescribed_vector + np.asarray(
                    velocity_transform
                    @ updated_solution[:velocity_unknowns],
                    dtype=float,
                ).ravel()
                updated_pressure = np.asarray(
                    pressure_transform
                    @ updated_solution[
                        velocity_unknowns : velocity_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                ).ravel()
            else:
                updated_velocity_vec = prescribed_vector.copy()
                updated_velocity_vec[free] = updated_solution[
                    :velocity_unknowns
                ]
                updated_pressure = np.asarray(
                    updated_solution[
                        velocity_unknowns : velocity_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                )
            updated_multipliers = np.asarray(
                updated_solution[
                    velocity_unknowns + pressure_unknowns :
                ],
                dtype=float,
            )
            updated_pressure = updated_pressure + pressure_offset
            if linear_velocity_constraints is None:
                updated_constraint_force = np.zeros(
                    3 * len(points_arr), dtype=float
                )
            else:
                updated_constraint_force = -np.asarray(
                    sparse.csr_matrix(linear_velocity_constraints).T
                    @ updated_multipliers,
                    dtype=float,
                ).reshape(-1)
            updated_velocity = updated_velocity_vec.reshape(points_arr.shape)
            updated_continuity = (
                continuity_operator @ updated_velocity_vec
                - stabilization @ updated_pressure
                - bubble_continuity_rhs
                - continuity_source
            )
            if case_pressure_continuity_model is not None:
                case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
                    np.max(np.abs(divergence @ updated_velocity_vec - stabilization @ updated_pressure
                                  - bubble_continuity_rhs - continuity_source)))
                updated_continuity = np.asarray(
                    reduced_continuity @ updated_solution[:velocity_unknowns]
                    + reduced_pressure_block @ updated_solution[velocity_unknowns:velocity_unknowns + pressure_unknowns]
                    - reduced_continuity_rhs,
                ).ravel()
                case_pressure_continuity_model.record_solution(
                    updated_continuity,
                    updated_solution[velocity_unknowns:velocity_unknowns + pressure_unknowns],
                    updated_velocity_vec, updated_pressure, divergence @ updated_velocity_vec)
            updated_momentum_residual = (
                momentum @ updated_velocity_vec
                + divergence.T @ updated_pressure
                - updated_constraint_force
                - full_momentum_rhs
                - force_increment.reshape(-1)
            )
            updated_bubble_velocity = None
            if stabilization_method == "mini":
                if mini_momentum_data is not None:
                    updated_bubble_velocity = (
                        _reconstruct_exact_mini_bubble_velocity(
                            mini_momentum_data,
                            tet_arr,
                            updated_velocity,
                            updated_pressure,
                        )
                    )
                else:
                    updated_bubble_velocity = tetra_mini_bubble_velocity(
                        points_arr,
                        tet_arr,
                        updated_pressure,
                        viscosity_pa_s=viscosity_scalar,
                        density_kg_m3=inertia * density,
                        dt_s=dt,
                        viscous_form=viscous_form,
                    )
            updated_pressure_result = PressureProjectionResult(
                pressure_pa=updated_pressure,
                residual_before_m3_s=pressure_result.residual_before_m3_s,
                residual_after_m3_s=float(
                    np.sqrt(np.mean(updated_continuity**2))
                ),
                pressure_l2_pa=float(
                    np.sqrt(np.mean(updated_pressure**2))
                ),
                pressure_linf_pa=float(np.max(np.abs(updated_pressure))),
                solver_info=int(info),
                mini_bubble_velocity_m_s=updated_bubble_velocity,
                pressure_force_n=np.asarray(
                    -divergence.T @ updated_pressure,
                    dtype=float,
                ).reshape(points_arr.shape),
            )
            updated_cauchy_force = -np.asarray(
                viscous_stiffness @ updated_velocity_vec,
                dtype=float,
            ).reshape(points_arr.shape)
            updated_viscous_result = ViscousVelocityResult(
                residual_l2_n=float(
                    np.sqrt(np.mean(updated_momentum_residual[free] ** 2))
                ) if np.any(free) else 0.0,
                velocity_linf_m_s=float(
                    np.max(np.linalg.norm(updated_velocity, axis=1))
                ),
                solver_info=int(info),
                operator_diagonal_n_s_m=np.asarray(
                    momentum.diagonal(), dtype=float
                ),
                cauchy_force_n=updated_cauchy_force,
                constraint_force_n=updated_constraint_force.reshape(
                    points_arr.shape
                ),
            )
            linear_system_cache["cached_force_rhs_updates"] = int(
                linear_system_cache.get("cached_force_rhs_updates", 0)
            ) + 1
            return (
                updated_velocity,
                updated_pressure_result,
                updated_viscous_result,
            )

        linear_system_cache["solve_updated_external_forces"] = (
            solve_updated_external_forces
        )
    return projected, pressure_result, viscous_result


def _tetra_p2_velocity_topology(
    tets: np.ndarray,
    n_vertices: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return global P2 edges and the ten scalar velocity nodes per tetra."""

    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    local_edges = np.sort(tet_arr[:, edge_pairs], axis=2)
    edges, inverse = np.unique(
        local_edges.reshape((-1, 2)), axis=0, return_inverse=True
    )
    edge_nodes = int(n_vertices) + inverse.reshape((-1, 6))
    local_nodes = np.concatenate((tet_arr, edge_nodes), axis=1)
    return edges, local_edges, local_nodes


def _tetra_p2_stiffness_and_divergence(
    points: np.ndarray,
    tets: np.ndarray,
    viscosity_pa_s: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Assemble the exact degree-two Taylor-Hood tetra operators.

    Four symmetric tetra quadrature points integrate the products of linear
    P2 gradients, and ``P1 * grad(P2)``, exactly.  The returned divergence has
    one continuous P1 pressure row per original mesh vertex.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    if not np.all(valid):
        tet_arr = tet_arr[valid]
        volumes = volumes[valid]
        gradients = gradients[valid]
    else:
        volumes = volumes.copy()
        gradients = gradients.copy()
    edges, _local_edges, local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    n_velocity_nodes = len(pts) + len(edges)
    if len(tet_arr) == 0:
        return (
            sparse.csr_matrix((3 * n_velocity_nodes, 3 * n_velocity_nodes)),
            sparse.csr_matrix((len(pts), 3 * n_velocity_nodes)),
            edges,
            local_nodes,
        )

    large = 0.5854101966249685
    small = 0.1381966011250105
    barycentric = np.full((4, 4), small, dtype=float)
    np.fill_diagonal(barycentric, large)
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    local_stiffness = np.zeros((len(tet_arr), 10, 10), dtype=float)
    local_divergence = np.zeros((len(tet_arr), 4, 10, 3), dtype=float)
    for lam in barycentric:
        grad_basis = np.empty((len(tet_arr), 10, 3), dtype=float)
        grad_basis[:, :4] = (
            (4.0 * lam - 1.0)[None, :, None] * gradients
        )
        for local_edge, (first, second) in enumerate(edge_pairs):
            grad_basis[:, 4 + local_edge] = 4.0 * (
                lam[first] * gradients[:, second]
                + lam[second] * gradients[:, first]
            )
        local_stiffness += 0.25 * np.einsum(
            "tia,tja->tij", grad_basis, grad_basis
        )
        local_divergence += 0.25 * np.einsum(
            "i,tja->tija", lam, grad_basis
        )
    local_stiffness *= (
        float(viscosity_pa_s) * volumes[:, None, None]
    )
    local_divergence *= volumes[:, None, None, None]

    stiffness_rows = np.repeat(local_nodes, 10, axis=1).reshape(-1)
    stiffness_cols = np.tile(local_nodes, (1, 10)).reshape(-1)
    scalar_stiffness = sparse.coo_matrix(
        (
            local_stiffness.reshape(-1),
            (stiffness_rows, stiffness_cols),
        ),
        shape=(n_velocity_nodes, n_velocity_nodes),
    ).tocsr()
    momentum = sparse.kron(
        scalar_stiffness, sparse.eye(3, format="csr"), format="csr"
    )

    pressure_nodes = tet_arr
    divergence_rows = np.broadcast_to(
        pressure_nodes[:, :, None, None], local_divergence.shape
    ).reshape(-1)
    divergence_cols = np.broadcast_to(
        3 * local_nodes[:, None, :, None]
        + np.arange(3)[None, None, None, :],
        local_divergence.shape,
    ).reshape(-1)
    divergence = sparse.coo_matrix(
        (
            local_divergence.reshape(-1),
            (divergence_rows, divergence_cols),
        ),
        shape=(len(pts), 3 * n_velocity_nodes),
    ).tocsr()
    return momentum, divergence, edges, local_nodes


def _tetra_p2_consistent_mass(
    points: np.ndarray,
    tets: np.ndarray,
    density_kg_m3: float | np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return the exact degree-four P2 tetra mass matrix and global edges."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, _gradients = _tet_shape_gradients(pts, tet_arr)
    density = np.asarray(density_kg_m3, dtype=float)
    if density.ndim == 0:
        density_tet = np.full(len(tet_arr), float(density), dtype=float)
    elif density.shape == (len(tet_arr),):
        density_tet = density
    else:
        raise ValueError(
            "density_kg_m3 must be scalar or one value per tetrahedron"
        )
    if not np.all(valid):
        tet_arr = tet_arr[valid]
        volumes = volumes[valid]
        density_tet = density_tet[valid]
    edges, _local_edges, local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    n_velocity_nodes = len(pts) + len(edges)
    if len(tet_arr) == 0:
        return sparse.csr_matrix((0, 0)), edges

    centroid = np.full(4, 0.25, dtype=float)
    first = 0.7857142857142857
    second = 0.07142857142857143
    paired_large = 0.3994035761667992
    paired_small = 0.1005964238332008
    barycentric: list[np.ndarray] = [centroid]
    weights: list[float] = [-0.07893333333333333]
    for index in range(4):
        value = np.full(4, second, dtype=float)
        value[index] = first
        barycentric.append(value)
        weights.append(0.04573333333333333)
    for first_index in range(4):
        for second_index in range(first_index + 1, 4):
            value = np.full(4, paired_small, dtype=float)
            value[first_index] = paired_large
            value[second_index] = paired_large
            barycentric.append(value)
            weights.append(0.14933333333333335)
    local_mass = np.zeros((len(tet_arr), 10, 10), dtype=float)
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    for lam, weight in zip(barycentric, weights):
        basis = np.empty(10, dtype=float)
        basis[:4] = lam * (2.0 * lam - 1.0)
        basis[4:] = np.asarray(
            [4.0 * lam[i] * lam[j] for i, j in edge_pairs], dtype=float
        )
        local_mass += float(weight) * basis[None, :, None] * basis[None, None, :]
    local_mass *= density_tet[:, None, None] * volumes[:, None, None]
    rows = np.repeat(local_nodes, 10, axis=1).reshape(-1)
    cols = np.tile(local_nodes, (1, 10)).reshape(-1)
    scalar_mass = sparse.coo_matrix(
        (local_mass.reshape(-1), (rows, cols)),
        shape=(n_velocity_nodes, n_velocity_nodes),
    ).tocsr()
    return sparse.kron(
        scalar_mass, sparse.eye(3, format="csr"), format="csr"
    ), edges


def p2_consistent_surface_force(
    points: np.ndarray,
    tets: np.ndarray,
    surface_faces: np.ndarray,
    vertex_surface_force_n: np.ndarray,
    vertex_surface_area_m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a DDG nodal surface force into the conforming P2 test space.

    The input nodal surface load is computed by native hndA_i. A
    Taylor-Hood momentum solve must not apply that load only to its vertex
    basis functions: doing so excites an artificial vertex/edge mode.  This
    routine only maps an already supplied nodal load; it reconstructs the P1 traction ``force/dual_area`` and integrates
    it exactly against every quadratic triangle basis function.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    faces = np.asarray(surface_faces, dtype=int).reshape((-1, 3))
    force = np.asarray(vertex_surface_force_n, dtype=float)
    area = np.asarray(vertex_surface_area_m2, dtype=float)
    edges, _local_edges, _local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    result = np.zeros((len(pts) + len(edges), 3), dtype=float)
    if len(faces) == 0:
        return result, edges
    traction = np.divide(
        force,
        np.maximum(area, 1.0e-300)[:, None],
        out=np.zeros_like(force),
        where=area[:, None] > 1.0e-300,
    )
    face_edges = np.sort(
        np.vstack(
            (
                faces[:, (0, 1)],
                faces[:, (0, 2)],
                faces[:, (1, 2)],
            )
        ),
        axis=1,
    )
    unique_face_edges, edge_count = np.unique(
        face_edges, axis=0, return_counts=True
    )
    boundary_vertices = np.unique(unique_face_edges[edge_count == 1])
    # At an open free-surface boundary the integrated native nodal load contains a
    # line traction.  It is balanced by the solid/contact-line reaction and
    # must remain on that boundary DOF; smearing it into adjacent P2 face
    # modes creates a false capillary jet.
    traction[boundary_vertices] = 0.0
    edge_lookup = {
        (int(first), int(second)): index
        for index, (first, second) in enumerate(edges)
    }
    face_edge_pairs = ((0, 1), (0, 2), (1, 2))
    face_nodes = np.empty((len(faces), 6), dtype=int)
    face_nodes[:, :3] = faces
    for face_index, face in enumerate(faces):
        for local_edge, (first, second) in enumerate(face_edge_pairs):
            key = tuple(sorted((int(face[first]), int(face[second]))))
            face_nodes[face_index, 3 + local_edge] = (
                len(pts) + edge_lookup[key]
            )
    face_points = pts[faces]
    face_area = 0.5 * np.linalg.norm(
        np.cross(
            face_points[:, 1] - face_points[:, 0],
            face_points[:, 2] - face_points[:, 0],
        ),
        axis=1,
    )
    barycentric = [
        np.asarray((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
        np.asarray((0.6, 0.2, 0.2)),
        np.asarray((0.2, 0.6, 0.2)),
        np.asarray((0.2, 0.2, 0.6)),
    ]
    weights = (-27.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0)
    local_force = np.zeros((len(faces), 6, 3), dtype=float)
    for lam, weight in zip(barycentric, weights):
        basis = np.asarray(
            (
                lam[0] * (2.0 * lam[0] - 1.0),
                lam[1] * (2.0 * lam[1] - 1.0),
                lam[2] * (2.0 * lam[2] - 1.0),
                4.0 * lam[0] * lam[1],
                4.0 * lam[0] * lam[2],
                4.0 * lam[1] * lam[2],
            ),
            dtype=float,
        )
        local_traction = np.einsum(
            "i,fia->fa", lam, traction[faces]
        )
        local_force += (
            float(weight)
            * face_area[:, None, None]
            * basis[None, :, None]
            * local_traction[:, None, :]
        )
    for local_node in range(6):
        np.add.at(result, face_nodes[:, local_node], local_force[:, local_node])
    result[boundary_vertices] += force[boundary_vertices]
    return result, edges


def implicit_tetra_taylor_hood_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    viscosity_pa_s: float,
    density_kg_m3: float = 0.0,
    dt_s: float = 1.0,
    inertia_weight: float = 0.0,
    p2_external_forces_n: np.ndarray | None = None,
    p2_body_force_density_n_m3: np.ndarray | None = None,
    continuity_source_m3_s: np.ndarray | None = None,
    continuity_velocity_coupling: sparse.spmatrix | None = None,
    constrained_vertices: np.ndarray | None = None,
    prescribed_vertex_velocities_m_s: np.ndarray | None = None,
    tangent_vertex_directions: np.ndarray | None = None,
    p2_edge_constrained_vertices: np.ndarray | None = None,
    p2_constrained_edges: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    pressure_relative_regularization: float = 1.0e-12,
    rtol: float = 2.0e-7,
    maxiter: int = 1200,
    direct_solve_threshold: int = 90000,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Creeping-flow P2/P1 Taylor-Hood solve on a tetrahedral liquid mesh.

    The quadratic velocity space resolves the parabolic thin-film mode that a
    one-layer P1/MINI mesh cannot represent.  Pressure remains continuous P1,
    so this is a parameter-free inf-sup-stable alternative to pressure
    stabilization; no experimental bridge data enter the operator.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    if velocity.shape != pts.shape or force.shape != pts.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points")
    viscous_momentum, divergence, edges, _local_nodes = (
        _tetra_p2_stiffness_and_divergence(
            pts, tet_arr, float(viscosity_pa_s)
        )
    )
    n_vertices = len(pts)
    n_velocity_nodes = n_vertices + len(edges)
    inertia = max(float(inertia_weight), 0.0)
    dt = max(float(dt_s), 1.0e-30)
    mass = sparse.csr_matrix(viscous_momentum.shape, dtype=float)
    if inertia > 0.0:
        mass, mass_edges = _tetra_p2_consistent_mass(
            pts, tet_arr, float(density_kg_m3)
        )
        if not np.array_equal(mass_edges, edges):
            raise RuntimeError("P2 mass and stiffness edge topologies differ")
    momentum = viscous_momentum + (inertia / dt) * mass
    if additional_stiffness_n_s_m is not None:
        extra = sparse.coo_matrix(additional_stiffness_n_s_m)
        if extra.shape == momentum.shape:
            momentum = momentum + extra.tocsr()
        elif extra.shape == (3 * n_vertices, 3 * n_vertices):
            expanded = sparse.coo_matrix(
                (extra.data, (extra.row, extra.col)),
                shape=(3 * n_velocity_nodes, 3 * n_velocity_nodes),
            ).tocsr()
            momentum = momentum + expanded
        else:
            raise ValueError(
                "additional_stiffness_n_s_m must act on either the P1 "
                "vertices or the complete P2 velocity space"
            )

    fixed_vertex = np.zeros(n_vertices, dtype=bool)
    if constrained_vertices is not None:
        values = np.asarray(constrained_vertices)
        if values.dtype == bool:
            fixed_vertex[:] = values
        else:
            fixed_vertex[np.asarray(values, dtype=int)] = True
    tangent_direction = np.zeros((n_velocity_nodes, 3), dtype=float)
    tangent_vertex = np.zeros(n_velocity_nodes, dtype=bool)
    if tangent_vertex_directions is not None:
        supplied_tangent = np.asarray(
            tangent_vertex_directions, dtype=float
        )
        if supplied_tangent.shape == (n_vertices, 3):
            tangent_direction[:n_vertices] = supplied_tangent
            vertex_tangent = (
                np.linalg.norm(supplied_tangent, axis=1) > 0.0
            )
            edge_tangent = np.all(vertex_tangent[edges], axis=1)
            if np.any(edge_tangent):
                edge_ids = n_vertices + np.flatnonzero(edge_tangent)
                tangent_direction[edge_ids] = (
                    supplied_tangent[edges[edge_tangent, 0]]
                    + supplied_tangent[edges[edge_tangent, 1]]
                )
        elif supplied_tangent.shape == (n_velocity_nodes, 3):
            tangent_direction[:] = supplied_tangent
        else:
            raise ValueError(
                "tangent_vertex_directions must match either the P1 "
                "vertices or all P2 velocity nodes"
            )
        tangent_norm = np.linalg.norm(tangent_direction, axis=1)
        tangent_vertex = tangent_norm > 0.0
        if np.any(fixed_vertex & tangent_vertex[:n_vertices]):
            raise ValueError(
                "a velocity vertex cannot be both fixed and tangent-constrained"
            )
        tangent_direction[tangent_vertex] /= tangent_norm[tangent_vertex, None]

    fixed_scalar = np.zeros(n_velocity_nodes, dtype=bool)
    fixed_scalar[:n_vertices] = fixed_vertex
    fixed_scalar[n_vertices:] = np.all(fixed_vertex[edges], axis=1)
    if p2_edge_constrained_vertices is not None:
        edge_constraint_vertex = np.asarray(
            p2_edge_constrained_vertices, dtype=bool
        )
        if edge_constraint_vertex.shape != (n_vertices,):
            raise ValueError(
                "p2_edge_constrained_vertices must match the P1 vertices"
            )
        fixed_scalar[n_vertices:] |= np.all(
            edge_constraint_vertex[edges], axis=1
        )
    if p2_constrained_edges is not None:
        edge_constraint = np.asarray(p2_constrained_edges, dtype=bool)
        if edge_constraint.shape != (len(edges),):
            raise ValueError(
                "p2_constrained_edges must contain one value per P2 edge"
            )
        fixed_scalar[n_vertices:] |= edge_constraint
    if np.any(fixed_scalar & tangent_vertex):
        raise ValueError(
            "a P2 velocity node cannot be both fixed and tangent-constrained"
        )
    fixed_dof = np.repeat(fixed_scalar, 3)
    prescribed_nodes = np.zeros((n_velocity_nodes, 3), dtype=float)
    if prescribed_vertex_velocities_m_s is not None:
        prescribed_vertices = np.asarray(
            prescribed_vertex_velocities_m_s, dtype=float
        )
        if prescribed_vertices.shape != (n_vertices, 3):
            raise ValueError(
                "prescribed_vertex_velocities_m_s must match the P1 vertices"
            )
        if np.any(np.linalg.norm(prescribed_vertices[~fixed_vertex], axis=1) > 0.0):
            raise ValueError(
                "nonzero prescribed velocity requires a constrained vertex"
            )
        prescribed_nodes[:n_vertices] = prescribed_vertices
        if len(edges):
            prescribed_nodes[n_vertices:] = 0.5 * (
                prescribed_vertices[edges[:, 0]]
                + prescribed_vertices[edges[:, 1]]
            )
    prescribed_dof = prescribed_nodes.reshape(-1)

    # Build a sparse velocity basis.  In the ordinary 3-D solve each free P2
    # node contributes three Cartesian columns (or one prescribed tangent
    # column at the P1 contact line).  The exact-axisymmetric solve instead
    # groups *all* P2 nodes, including tetra-edge midpoints, by cylindrical
    # (r,z) rings and gives each ring one radial and one axial coefficient.
    if bool(enforce_exact_axisymmetry):
        p2_points = np.vstack(
            (pts, 0.5 * (pts[edges[:, 0]] + pts[edges[:, 1]]))
        )
        velocity_basis, _p2_velocity_ring = (
            _exact_axisymmetric_velocity_transform(
                p2_points,
                fixed_dof,
                tangent_vertex_directions=tangent_direction,
                tolerance_m=float(axisymmetry_tolerance_m),
            )
        )
        reduced_velocity_dofs = int(velocity_basis.shape[1])
    else:
        basis_rows: list[int] = []
        basis_columns: list[int] = []
        basis_values: list[float] = []
        reduced_velocity_dofs = 0
        for node in range(n_velocity_nodes):
            if fixed_scalar[node]:
                continue
            if tangent_vertex[node]:
                for component in range(3):
                    value = float(tangent_direction[node, component])
                    if value != 0.0:
                        basis_rows.append(3 * node + component)
                        basis_columns.append(reduced_velocity_dofs)
                        basis_values.append(value)
                reduced_velocity_dofs += 1
            else:
                for component in range(3):
                    basis_rows.append(3 * node + component)
                    basis_columns.append(reduced_velocity_dofs)
                    basis_values.append(1.0)
                    reduced_velocity_dofs += 1
        velocity_basis = sparse.coo_matrix(
            (basis_values, (basis_rows, basis_columns)),
            shape=(3 * n_velocity_nodes, reduced_velocity_dofs),
        ).tocsr()
    reduced_momentum = (
        velocity_basis.T @ momentum @ velocity_basis
    ).tocsr()

    continuity_source = (
        np.zeros(n_vertices, dtype=float)
        if continuity_source_m3_s is None
        else np.asarray(continuity_source_m3_s, dtype=float)
    )
    if continuity_source.shape != (n_vertices,):
        raise ValueError(
            "continuity_source_m3_s must have one value per P1 pressure node"
        )
    if continuity_velocity_coupling is None:
        continuity_operator = divergence
    else:
        supplied_coupling = sparse.coo_matrix(
            continuity_velocity_coupling
        )
        if supplied_coupling.shape == (
            n_vertices,
            3 * n_vertices,
        ):
            continuity_coupling = sparse.coo_matrix(
                (
                    supplied_coupling.data,
                    (
                        supplied_coupling.row,
                        supplied_coupling.col,
                    ),
                ),
                shape=(n_vertices, 3 * n_velocity_nodes),
            ).tocsr()
        elif supplied_coupling.shape == divergence.shape:
            continuity_coupling = supplied_coupling.tocsr()
        else:
            raise ValueError(
                "continuity_velocity_coupling must act on either the P1 "
                "vertices or the complete P2 velocity space"
            )
        continuity_operator = (
            divergence - continuity_coupling
        ).tocsr()

    # Pin one pressure coefficient to remove only the constant null mode.  In
    # exact-axisymmetric mode the coefficients belong to P1 (r,z) rings, so
    # both pressure trial and test spaces are reduced during the solve.
    if bool(enforce_exact_axisymmetry):
        full_pressure_basis, pressure_ring = (
            _exact_axisymmetric_pressure_transform(
                pts, tolerance_m=float(axisymmetry_tolerance_m)
            )
        )
        pressure_coefficient_free = np.ones(
            full_pressure_basis.shape[1], dtype=bool
        )
        if pressure_coefficient_free.size:
            pressure_coefficient_free[int(pressure_ring[0])] = False
        pressure_basis = full_pressure_basis[
            :, pressure_coefficient_free
        ].tocsr()
        reduced_pressure_gradient = (
            pressure_basis.T @ divergence @ velocity_basis
        ).tocsr()
        reduced_continuity = (
            pressure_basis.T @ continuity_operator @ velocity_basis
        ).tocsr()
    else:
        pressure_free = np.ones(n_vertices, dtype=bool)
        pressure_free[0] = False
        pressure_basis = sparse.eye(n_vertices, format="csr")[
            :, pressure_free
        ].tocsr()
        reduced_pressure_gradient = (
            pressure_basis.T @ divergence @ velocity_basis
        ).tocsr()
        reduced_continuity = (
            pressure_basis.T @ continuity_operator @ velocity_basis
        ).tocsr()
    inverse_momentum_diagonal = 1.0 / np.maximum(
        np.abs(reduced_momentum.diagonal()), 1.0e-300
    )
    schur_diagonal = np.asarray(
        (
            reduced_continuity
            @ sparse.diags(inverse_momentum_diagonal, format="csr")
            @ reduced_pressure_gradient.T
        ).diagonal(),
        dtype=float,
    )
    pressure_scale = (
        float(np.mean(np.abs(schur_diagonal)))
        if schur_diagonal.size
        else 1.0
    )
    # P2/P1 is inf-sup stable and one pressure value is pinned above.  Any
    # diagonal pressure block would turn exact incompressibility into
    # ``B u = epsilon p`` and, in a thin film, that tiny algebraic leakage
    # integrates into a large false bridge volume.  Keep the saddle block
    # identically zero.
    pressure_regularization = 0.0
    pressure_block = sparse.csr_matrix(
        (
            pressure_basis.shape[1],
            pressure_basis.shape[1],
        ),
        dtype=float,
    )
    system = sparse.bmat(
        (
            (reduced_momentum, reduced_pressure_gradient.T),
            (reduced_continuity, pressure_block),
        ),
        format="csr",
    )
    if p2_external_forces_n is None:
        rhs_velocity = np.zeros((n_velocity_nodes, 3), dtype=float)
        rhs_velocity[:n_vertices] = force
    else:
        rhs_velocity = np.asarray(p2_external_forces_n, dtype=float).copy()
        if rhs_velocity.shape != (n_velocity_nodes, 3):
            raise ValueError(
                "p2_external_forces_n must contain one vector per P2 node: "
                f"got {rhs_velocity.shape}, expected {(n_velocity_nodes, 3)}, "
                f"vertices={n_vertices}, edges={len(edges)}"
            )
    if p2_body_force_density_n_m3 is not None:
        body_force_density = np.asarray(
            p2_body_force_density_n_m3,
            dtype=float,
        )
        if body_force_density.shape != (3,):
            raise ValueError(
                "p2_body_force_density_n_m3 must have shape (3,)"
            )
        if not np.all(np.isfinite(body_force_density)):
            raise ValueError(
                "p2_body_force_density_n_m3 must be finite"
            )
        unit_volume_mass, body_force_edges = _tetra_p2_consistent_mass(
            pts,
            tet_arr,
            1.0,
        )
        if not np.array_equal(body_force_edges, edges):
            raise RuntimeError(
                "P2 body-force and stiffness edge topologies differ"
            )
        rhs_velocity += np.asarray(
            unit_volume_mass
            @ np.tile(body_force_density, n_velocity_nodes)
        ).reshape((-1, 3))
    old_velocity = np.zeros((n_velocity_nodes, 3), dtype=float)
    old_velocity[:n_vertices] = velocity
    if len(edges):
        old_velocity[n_vertices:] = 0.5 * (
            velocity[edges[:, 0]] + velocity[edges[:, 1]]
        )
    momentum_rhs = (
        rhs_velocity.reshape(-1)
        + (inertia / dt) * np.asarray(mass @ old_velocity.reshape(-1)).ravel()
    )
    momentum_rhs_after_constraints = (
        momentum_rhs - np.asarray(momentum @ prescribed_dof).ravel()
    )
    reduced_velocity_rhs = np.asarray(
        velocity_basis.T @ momentum_rhs_after_constraints
    ).ravel()
    reduced_continuity_rhs = np.asarray(
        pressure_basis.T @ continuity_source
    ).ravel()
    if np.any(fixed_dof):
        reduced_continuity_rhs -= np.asarray(
            pressure_basis.T
            @ continuity_operator
            @ prescribed_dof
        ).ravel()
    rhs = np.concatenate((reduced_velocity_rhs, reduced_continuity_rhs))

    info = 0
    if system.shape[0] <= max(0, int(direct_solve_threshold)):
        solution = spla.spsolve(system.tocsc(), rhs)
        if not np.all(np.isfinite(solution)):
            solution = spla.lsmr(
                system,
                rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -1
    else:
        preconditioner_diagonal = np.concatenate(
            (
                np.maximum(np.abs(reduced_momentum.diagonal()), 1.0e-30),
                np.maximum(schur_diagonal, 1.0e-30),
            )
        )
        if continuity_velocity_coupling is None:
            solution, info = spla.minres(
                system,
                rhs,
                M=sparse.diags(
                    1.0 / preconditioner_diagonal, format="csr"
                ),
                rtol=float(rtol),
                maxiter=int(maxiter),
            )
        else:
            solution, info = spla.gmres(
                system,
                rhs,
                M=sparse.diags(
                    1.0 / preconditioner_diagonal, format="csr"
                ),
                rtol=float(rtol),
                atol=0.0,
                restart=80,
                maxiter=int(maxiter),
            )
        if info != 0 or not np.all(np.isfinite(solution)):
            solution = spla.lsmr(
                system,
                rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) else 0
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Taylor-Hood tetra solve returned non-finite values")

    free_count = int(reduced_velocity_dofs)
    velocity_all = prescribed_dof + np.asarray(
        velocity_basis @ solution[:free_count]
    ).ravel()
    pressure = np.asarray(
        pressure_basis @ solution[free_count:], dtype=float
    ).ravel()
    vertex_velocity = velocity_all[: 3 * n_vertices].reshape((-1, 3))
    edge_velocity = velocity_all[3 * n_vertices :].reshape((-1, 3))
    continuity = (
        continuity_operator @ velocity_all - continuity_source
    )
    reduced_continuity = np.asarray(
        pressure_basis.T @ continuity, dtype=float
    ).ravel()
    continuity_diagnostic = (
        reduced_continuity
        if bool(enforce_exact_axisymmetry)
        else continuity
    )
    momentum_residual = (
        momentum @ velocity_all
        + divergence.T @ pressure
        - momentum_rhs
    )
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(
            np.sqrt(
                np.mean(
                    (
                        continuity_operator[:, : 3 * n_vertices]
                        @ velocity.reshape(-1)
                        - continuity_source
                    )
                    ** 2
                )
            )
        ),
        residual_after_m3_s=float(
            np.sqrt(np.mean(continuity_diagnostic**2))
            if continuity_diagnostic.size
            else 0.0
        ),
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))),
        pressure_linf_pa=float(np.max(np.abs(pressure))),
        solver_info=int(info),
        p2_edges=edges,
        p2_edge_velocity_m_s=edge_velocity,
    )
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(
            np.sqrt(
                np.mean(
                    np.asarray(
                        velocity_basis.T @ momentum_residual
                    ).ravel()
                    ** 2
                )
            )
        ),
        velocity_linf_m_s=float(
            max(
                np.max(np.linalg.norm(vertex_velocity, axis=1)),
                np.max(np.linalg.norm(edge_velocity, axis=1))
                if len(edge_velocity)
                else 0.0,
            )
        ),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(
            momentum.diagonal()[: 3 * n_vertices], dtype=float
        ),
    )
    return vertex_velocity, pressure_result, viscous_result


def implicit_tetra_stokes_p0_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    inertia_weight: float = 1.0,
    target_tet_volumes_m3: np.ndarray | None = None,
    constrained_vertices: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    pressure_relative_regularization: float = 1.0e-12,
    rtol: float = 1.0e-8,
    maxiter: int = 1000,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Solve PR35 momentum with one PR33 pressure unknown per tetrahedron.

    The continuity row is the exact Lagrangian tetra-volume rate
    ``B u=(V_target-V)/dt``.  Omitting ``target_tet_volumes_m3`` recovers
    ``B u=0``.

    ``inertia_weight=1`` gives the backward-Euler transient equation
    ``(M/dt+K)u+B.T*p=M*u_old/dt+F``.  ``inertia_weight=0`` gives its
    quasi-static Stokes limit without changing the pressure or force
    operators.

    Unlike an equal-order vertex-pressure formulation, this operator does not
    require a mesh-dependent pressure-Laplacian stabilization that can absorb
    capillary suction in a very thin film.  The tiny diagonal term only fixes
    redundant pressure modes; it is scaled from ``B diag(A)^-1 B.T`` and tends
    to zero without changing the velocity constraint.
    """

    points_arr = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocity.shape != points_arr.shape or force.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (len(points_arr),):
        raise ValueError("masses_kg must have one entry per vertex.")

    dt = max(float(dt_s), 1.0e-30)
    inertia = max(float(inertia_weight), 0.0)
    mass_diagonal = np.repeat(
        inertia * np.maximum(masses, 0.0) / dt,
        3,
    )
    viscous_stiffness = tetra_viscous_stiffness_matrix(
        points_arr,
        tet_arr,
        viscosity_pa_s,
        viscous_form=viscous_form,
    )
    momentum = viscous_stiffness + sparse.diags(
        mass_diagonal, format="csr"
    )
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != momentum.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        momentum = momentum + extra

    constrained = constrained_dof_mask(len(points_arr), constrained_vertices)
    free = ~constrained
    volumes, volume_gradient = tet_volume_matrix_sparse(points_arr, tet_arr)
    target_volumes = (
        volumes
        if target_tet_volumes_m3 is None
        else np.asarray(target_tet_volumes_m3, dtype=float)
    )
    if target_volumes.shape != volumes.shape:
        raise ValueError(
            "target_tet_volumes_m3 must have one value per tetrahedron"
        )
    target_volume_rate = (target_volumes - volumes) / dt
    divergence_free = volume_gradient[:, free].tocsr()
    velocity_transform = None
    if bool(enforce_exact_axisymmetry):
        velocity_transform, _ring = _exact_axisymmetric_velocity_transform(
            points_arr,
            constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            tolerance_m=float(axisymmetry_tolerance_m),
        )
        velocity_transform_free = velocity_transform[free, :].tocsr()
        reduced_momentum = (
            velocity_transform_free.T
            @ momentum[free][:, free]
            @ velocity_transform_free
        ).tocsr()
        reduced_divergence = (
            divergence_free @ velocity_transform_free
        ).tocsr()
    else:
        reduced_momentum = momentum[free][:, free].tocsr()
        reduced_divergence = divergence_free
    inverse_diagonal = sparse.diags(
        1.0 / np.maximum(np.abs(reduced_momentum.diagonal()), 1.0e-300),
        format="csr",
    )
    schur_diagonal = np.asarray(
        (
            reduced_divergence
            @ inverse_diagonal
            @ reduced_divergence.T
        ).diagonal(),
        dtype=float,
    )
    pressure_scale = float(np.mean(np.abs(schur_diagonal))) if schur_diagonal.size else 0.0
    pressure_regularization = max(
        float(pressure_relative_regularization) * max(pressure_scale, 1.0e-30),
        1.0e-30,
    )
    pressure_block = -pressure_regularization * sparse.eye(
        len(tet_arr), format="csr"
    )
    system = sparse.bmat(
        (
            (reduced_momentum, reduced_divergence.T),
            (reduced_divergence, pressure_block),
        ),
        format="csr",
    )
    full_momentum_rhs = (
        mass_diagonal * velocity.reshape(-1) + force.reshape(-1)
    )
    momentum_rhs = full_momentum_rhs[free]
    if velocity_transform is not None:
        momentum_rhs = np.asarray(
            velocity_transform_free.T @ momentum_rhs,
            dtype=float,
        ).reshape(-1)
    rhs = np.concatenate((momentum_rhs, target_volume_rate))

    info = 0
    if system.shape[0] <= 100000:
        solution = spla.spsolve(system.tocsc(), rhs)
    else:
        diagonal = np.maximum(np.abs(system.diagonal()), 1.0e-30)
        solution = spla.lsmr(
            system,
            rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
            x0=np.zeros(system.shape[1], dtype=float),
        )[0]
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Monolithic P0 tetra Stokes solve returned non-finite values")

    velocity_unknowns = int(reduced_momentum.shape[0])
    if velocity_transform is not None:
        velocity_vec = np.asarray(
            velocity_transform @ solution[:velocity_unknowns],
            dtype=float,
        ).reshape(-1)
    else:
        velocity_vec = np.zeros(3 * len(points_arr), dtype=float)
        velocity_vec[free] = solution[:velocity_unknowns]
    pressure = np.asarray(solution[velocity_unknowns:], dtype=float)
    projected = velocity_vec.reshape(points_arr.shape)
    continuity_before = (
        volume_gradient @ velocity.reshape(-1) - target_volume_rate
    )
    continuity_after = volume_gradient @ velocity_vec - target_volume_rate
    momentum_residual = (
        momentum @ velocity_vec
        + volume_gradient.T @ pressure
        - full_momentum_rhs
    )
    pressure_force = -np.asarray(
        volume_gradient.T @ pressure,
        dtype=float,
    ).reshape(points_arr.shape)
    cauchy_force = -np.asarray(
        viscous_stiffness @ velocity_vec,
        dtype=float,
    ).reshape(points_arr.shape)
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(np.sqrt(np.mean(continuity_before**2)))
        if continuity_before.size
        else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(continuity_after**2)))
        if continuity_after.size
        else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
        pressure_force_n=pressure_force,
    )
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(
            np.sqrt(
                np.mean(
                    (
                        np.asarray(
                            velocity_transform_free.T
                            @ momentum_residual[free],
                            dtype=float,
                        ).reshape(-1)
                        if velocity_transform is not None
                        else momentum_residual[free]
                    )
                    ** 2
                )
            )
        )
        if np.any(free)
        else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(projected, axis=1))),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(momentum.diagonal(), dtype=float),
        cauchy_force_n=cauchy_force,
        constraint_force_n=momentum_residual.reshape(points_arr.shape),
    )
    return projected, pressure_result, viscous_result


def tet_cell_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Return absolute tetrahedron volumes for an indexed volume mesh."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    if tet_arr.size == 0:
        return np.zeros(0, dtype=float)
    p0 = pts[tet_arr[:, 0]]
    p1 = pts[tet_arr[:, 1]]
    p2 = pts[tet_arr[:, 2]]
    p3 = pts[tet_arr[:, 3]]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    return np.abs(triple) / 6.0


def tet_volume_matrix_sparse(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Return tet volumes and sparse volume-gradient matrix ``B``.

    ``B[t, 3*i:3*i+3]`` stores ``dV_t/dx_i``.  Therefore ``B @ u`` is the
    discrete Lagrangian volume rate of each tetrahedron.  This is the same
    pressure/continuity operator used by PR33, represented sparsely so it can
    be used by large liquid-bridge meshes.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    n_tets = tet_arr.shape[0]
    n_vertices = pts.shape[0]
    if n_tets == 0:
        return np.zeros(0, dtype=float), sparse.csr_matrix((0, 3 * n_vertices), dtype=float)

    tet_pts = pts[tet_arr]
    p0 = tet_pts[:, 0]
    p1 = tet_pts[:, 1]
    p2 = tet_pts[:, 2]
    p3 = tet_pts[:, 3]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    sign = np.where(triple >= 0.0, 1.0, -1.0)
    volumes = np.abs(triple) / 6.0
    g1 = sign[:, None] * np.cross(p2 - p0, p3 - p0) / 6.0
    g2 = sign[:, None] * np.cross(p3 - p0, p1 - p0) / 6.0
    g3 = sign[:, None] * np.cross(p1 - p0, p2 - p0) / 6.0
    g0 = -(g1 + g2 + g3)
    grads = np.stack((g0, g1, g2, g3), axis=1)

    rows = np.repeat(np.arange(n_tets, dtype=int), 12)
    component_offsets = np.arange(3, dtype=int)
    cols = (3 * tet_arr[:, :, None] + component_offsets[None, None, :]).reshape(-1)
    data = grads.reshape(-1)
    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(n_tets, 3 * n_vertices)).tocsr()
    return volumes, matrix


def lump_tet_masses(
    n_vertices: int,
    tets: np.ndarray,
    tet_volumes: np.ndarray,
    density_kg_m3: float,
    floor_kg: float = 1.0e-18,
) -> np.ndarray:
    """Barycentric tetra-volume mass lumping onto mesh vertices."""

    masses = np.zeros(int(n_vertices), dtype=float)
    for tet, volume in zip(np.asarray(tets, dtype=int), np.asarray(tet_volumes, dtype=float)):
        share = 0.25 * float(density_kg_m3) * float(volume)
        for vertex_idx in tet:
            masses[int(vertex_idx)] += share
    return np.maximum(masses, float(floor_kg))


def constrained_dof_mask(n_vertices: int, constrained_vertices: np.ndarray | None = None) -> np.ndarray:
    """Expand a vertex mask or an (N,3) Cartesian constraint mask."""

    mask = np.zeros(3 * int(n_vertices), dtype=bool)
    if constrained_vertices is None:
        return mask
    vertices = np.asarray(constrained_vertices, dtype=bool)
    if vertices.shape == (n_vertices, 3):
        return vertices.ravel().copy()
    if vertices.size != n_vertices:
        raise ValueError("constrained_vertices must have one entry per vertex.")
    for component in range(3):
        mask[component::3] = vertices.ravel()
    return mask


def sphere_tangent_projectors(
    points: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Return per-vertex xyz projectors with sphere-tangent blocks on ``vertices``.

    All unselected vertices receive the identity projector.  The selected
    blocks are ``I - n n^T`` and therefore retain both tangent directions while
    removing penetration into a fixed sphere.  These blocks can be supplied
    directly to :func:`sparse_pressure_projection`.
    """

    pts = np.asarray(points, dtype=float)
    projectors = np.broadcast_to(np.eye(3, dtype=float), (pts.shape[0], 3, 3)).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return projectors
    if np.any(idx < 0) or np.any(idx >= pts.shape[0]):
        raise ValueError("vertices contains an out-of-range vertex index.")
    center = np.asarray(
        [0.0, 0.0, float(sphere_tip_z_m) + float(sphere_radius_m)],
        dtype=float,
    )
    normal = pts[idx] - center[None, :]
    norm = np.linalg.norm(normal, axis=1)
    valid = norm > 1.0e-30
    normal[valid] /= norm[valid, None]
    normal[~valid] = 0.0
    projectors[idx] = np.eye(3, dtype=float)[None, :, :] - np.einsum(
        "ni,nj->nij", normal, normal
    )
    return projectors


def _mobility_matrix(
    masses_kg: np.ndarray,
    constrained_vertices: np.ndarray | None,
    vertex_projectors: np.ndarray | None,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build the block vertex mobility used by the PR33 pressure projection."""

    masses = np.asarray(masses_kg, dtype=float)
    n_vertices = masses.shape[0]
    constrained = constrained_dof_mask(n_vertices, constrained_vertices)
    if vertex_projectors is None:
        inv_mass = np.repeat(1.0 / np.maximum(masses, 1.0e-300), 3)
        inv_mass[constrained] = 0.0
        return sparse.diags(inv_mass, format="csr"), constrained

    projectors = np.asarray(vertex_projectors, dtype=float)
    if projectors.shape != (n_vertices, 3, 3):
        raise ValueError("vertex_projectors must have shape (n_vertices, 3, 3).")
    if not np.all(np.isfinite(projectors)):
        raise ValueError("vertex_projectors must contain only finite values.")
    # A symmetric mobility is required for the pressure Schur complement.
    projectors = 0.5 * (projectors + np.swapaxes(projectors, 1, 2))
    blocks = projectors / np.maximum(masses, 1.0e-300)[:, None, None]
    if constrained_vertices is not None:
        fixed = np.asarray(constrained_vertices, dtype=bool)
        if fixed.size != n_vertices:
            raise ValueError("constrained_vertices must have one entry per vertex.")
        blocks[fixed] = 0.0
    rows = np.repeat(np.arange(3 * n_vertices, dtype=int).reshape(n_vertices, 3), 3, axis=1).reshape(-1)
    cols = np.tile(np.arange(3 * n_vertices, dtype=int).reshape(n_vertices, 3), (1, 3)).reshape(-1)
    mobility = sparse.coo_matrix(
        (blocks.reshape(-1), (rows, cols)),
        shape=(3 * n_vertices, 3 * n_vertices),
    ).tocsr()
    mobility.eliminate_zeros()
    return mobility, constrained


def _tet_shape_gradients(
    points: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid-tet mask, volumes, and linear shape-function gradients."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    if tet_arr.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0), np.zeros((0, 4, 3))
    tet_pts = pts[tet_arr]
    p0 = tet_pts[:, 0]
    p1 = tet_pts[:, 1]
    p2 = tet_pts[:, 2]
    p3 = tet_pts[:, 3]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    sign = np.where(triple >= 0.0, 1.0, -1.0)
    volumes = np.abs(triple) / 6.0
    volume_grads = np.empty((tet_arr.shape[0], 4, 3), dtype=float)
    volume_grads[:, 1] = sign[:, None] * np.cross(p2 - p0, p3 - p0) / 6.0
    volume_grads[:, 2] = sign[:, None] * np.cross(p3 - p0, p1 - p0) / 6.0
    volume_grads[:, 3] = sign[:, None] * np.cross(p1 - p0, p2 - p0) / 6.0
    volume_grads[:, 0] = -np.sum(volume_grads[:, 1:], axis=1)
    valid = np.isfinite(volumes) & (volumes > 1.0e-30)
    gradients = np.zeros_like(volume_grads)
    gradients[valid] = volume_grads[valid] / volumes[valid, None, None]
    return valid, volumes, gradients


def _normalize_viscous_form(viscous_form: str) -> str:
    """Return the canonical tetra viscous bilinear-form name."""

    form = str(viscous_form).strip().lower()
    if form in {
        "vector_laplacian",
        "laplacian",
        "component_gradient",
        "grad_grad",
    }:
        return "vector_laplacian"
    if form in {
        "symmetric_gradient",
        "cauchy",
        "newtonian_cauchy",
        "strain_rate",
        "2d_d",
    }:
        return "symmetric_gradient"
    raise ValueError(
        "viscous_form must be 'vector_laplacian' or 'symmetric_gradient'"
    )


def tetra_viscous_stiffness_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    *,
    viscous_form: str = "vector_laplacian",
) -> sparse.csr_matrix:
    """Assemble a linear-tetra viscous operator.

    ``vector_laplacian`` preserves the historical component-wise form
    ``mu*integral(grad(u):grad(v))``.  ``symmetric_gradient`` assembles the
    Newtonian Cauchy-stress form ``2*mu*integral(D(u):D(v))``.  The two bulk
    operators are equivalent only after using exact incompressibility together
    with boundary conditions that remove the integration-by-parts boundary
    term; they are not generally interchangeable on a traction-free surface.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = pts.shape[0]
    if not np.any(valid):
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices), dtype=float)
    tet_nodes = tet_arr[valid]
    tet_volumes = volumes[valid]
    tet_gradients = gradients[valid]
    mu = np.asarray(viscosity_pa_s, dtype=float)
    if mu.ndim == 0:
        mu_tet = np.full(tet_nodes.shape[0], float(mu), dtype=float)
    elif mu.shape == (tet_arr.shape[0],):
        mu_tet = mu[valid]
    else:
        raise ValueError("viscosity_pa_s must be scalar or one value per tetrahedron.")
    form = _normalize_viscous_form(viscous_form)
    gradient_dot = np.einsum("tia,tja->tij", tet_gradients, tet_gradients)
    if form == "vector_laplacian":
        local = (
            mu_tet[:, None, None]
            * tet_volumes[:, None, None]
            * gradient_dot
        )
        rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
        cols = np.tile(tet_nodes, (1, 4)).reshape(-1)
        scalar = sparse.coo_matrix(
            (local.reshape(-1), (rows, cols)),
            shape=(n_vertices, n_vertices),
        ).tocsr()
        return sparse.kron(
            scalar, sparse.eye(3, format="csr"), format="csr"
        )

    # With the node-major component ordering (i,a),
    #
    #   2 D(N_i e_a):D(N_j e_b)
    #     = delta_ab grad(N_i).grad(N_j)
    #       + d_b(N_i) d_a(N_j).
    #
    # This directly assembles the full 12-by-12 elemental Cauchy-stress block
    # and therefore retains the component coupling absent from the historical
    # vector Laplacian.
    # Assemble one component block at a time.  Materializing the full
    # ``(n_tet,4,3,4,3)`` tensor plus matching COO indices has a large transient
    # memory cost on the refined bridge meshes, while the nine 4-by-4 blocks
    # below are algebraically identical.
    weighted_volume = mu_tet * tet_volumes
    node_rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
    node_columns = np.tile(tet_nodes, (1, 4)).reshape(-1)
    matrix = sparse.csr_matrix(
        (3 * n_vertices, 3 * n_vertices), dtype=float
    )
    for component_a in range(3):
        for component_b in range(3):
            local = (
                tet_gradients[:, :, component_b, None]
                * tet_gradients[:, None, :, component_a]
            )
            if component_a == component_b:
                local = local + gradient_dot
            local *= weighted_volume[:, None, None]
            block = sparse.coo_matrix(
                (
                    local.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=(3 * n_vertices, 3 * n_vertices),
            ).tocsr()
            matrix = matrix + block
    matrix.eliminate_zeros()
    return matrix


def tetra_depth_averaged_lubrication_stiffness(
    points: np.ndarray,
    tets: np.ndarray,
    gap_height_m: float | np.ndarray,
    viscosity_pa_s: float,
    *,
    mobility_coefficient: float = 3.0,
    substrate_normal: np.ndarray = np.asarray((0.0, 0.0, 1.0)),
    velocity_order: int = 1,
) -> sparse.csr_matrix:
    """Assemble a gap-dependent depth-averaged lubrication resistance.

    For a no-slip substrate below a shear-free liquid interface,

    ``q = -(h**3/(3*mu))*grad_parallel(p)``

    gives the in-plane Brinkman coefficient ``beta=3*mu/h**2``. This
    routine integrates ``beta*u_parallel.v_parallel`` with a consistent P1
    or P2 tetra mass matrix. Its result has units N s/m and can therefore be
    added directly to a PR35 momentum stiffness matrix as ``K_lub(h)``.

    ``mobility_coefficient`` is exposed so another independently derived
    boundary condition can replace the shear-free value 3. The gap is never
    clipped: non-positive or non-finite values are rejected.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    n_vertices = len(pts)
    shape = (3 * n_vertices, 3 * n_vertices)
    if tet_arr.size == 0:
        return sparse.csr_matrix(shape, dtype=float)
    if np.any(tet_arr < 0) or np.any(tet_arr >= n_vertices):
        raise ValueError("tets contains a vertex outside points")

    viscosity = float(viscosity_pa_s)
    coefficient = float(mobility_coefficient)
    if not math.isfinite(viscosity) or viscosity <= 0.0:
        raise ValueError("viscosity_pa_s must be positive and finite")
    if not math.isfinite(coefficient) or coefficient <= 0.0:
        raise ValueError(
            "mobility_coefficient must be positive and finite"
        )

    gap = np.asarray(gap_height_m, dtype=float)
    if gap.ndim == 0:
        gap_tet = np.full(len(tet_arr), float(gap), dtype=float)
    elif gap.shape == (len(tet_arr),):
        gap_tet = gap
    else:
        raise ValueError(
            "gap_height_m must be scalar or one value per tetrahedron"
        )
    if np.any(~np.isfinite(gap_tet)) or np.any(gap_tet <= 0.0):
        raise ValueError(
            "gap_height_m must remain positive and finite; no gap cap is "
            "applied by the lubrication operator"
        )

    normal = np.asarray(substrate_normal, dtype=float).reshape(3)
    normal_norm = float(np.linalg.norm(normal))
    if not math.isfinite(normal_norm) or normal_norm <= 0.0:
        raise ValueError("substrate_normal must be finite and nonzero")
    normal /= normal_norm
    parallel_projector = np.eye(3, dtype=float) - np.outer(normal, normal)

    valid, volumes, _gradients = _tet_shape_gradients(pts, tet_arr)
    if not np.any(valid):
        return sparse.csr_matrix(shape, dtype=float)
    beta_all = coefficient * viscosity / gap_tet**2
    if int(velocity_order) == 2:
        isotropic_mass, _edges = _tetra_p2_consistent_mass(
            pts,
            tet_arr,
            beta_all,
        )
        n_velocity_nodes = isotropic_mass.shape[0] // 3
        projector = sparse.kron(
            sparse.eye(n_velocity_nodes, format="csr"),
            sparse.csr_matrix(parallel_projector),
            format="csr",
        )
        matrix = (
            projector @ isotropic_mass @ projector
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix
    if int(velocity_order) != 1:
        raise ValueError("velocity_order must be 1 or 2")

    active_tets = tet_arr[valid]
    beta = beta_all[valid]
    local_mass = (
        beta[:, None, None]
        * volumes[valid, None, None]
        * (
            np.ones((4, 4), dtype=float)
            + np.eye(4, dtype=float)[None, :, :]
        )
        / 20.0
    )
    node_rows = np.repeat(active_tets, 4, axis=1).reshape(-1)
    node_columns = np.tile(active_tets, (1, 4)).reshape(-1)
    matrix = sparse.csr_matrix(shape, dtype=float)
    for component_a in range(3):
        for component_b in range(3):
            projector_value = float(
                parallel_projector[component_a, component_b]
            )
            if abs(projector_value) <= 1.0e-15:
                continue
            block = sparse.coo_matrix(
                (
                    projector_value * local_mass.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=shape,
            ).tocsr()
            matrix = matrix + block
    matrix.sum_duplicates()
    return matrix


def tet_vertex_divergence_matrix(
    points: np.ndarray,
    tets: np.ndarray,
) -> sparse.csr_matrix:
    """Assemble the weak P1 velocity-to-vertex-pressure divergence matrix.

    The previous one-pressure-per-tetra projection is an unstable P1/P0 pair
    on these unstructured meshes and develops checkerboard pressure modes.
    Vertex pressure gives a continuous P1 projection with one constant null
    mode, removed by the projection regularization.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, 3 * n_vertices), dtype=float)
    nodes = tet_arr[valid]
    local = (
        volumes[valid, None, None, None]
        * 0.25
        * np.broadcast_to(
            gradients[valid, None, :, :],
            (len(nodes), 4, 4, 3),
        )
    )
    rows = np.broadcast_to(nodes[:, :, None, None], local.shape).reshape(-1)
    cols = np.broadcast_to(
        3 * nodes[:, None, :, None] + np.arange(3)[None, None, None, :],
        local.shape,
    ).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, 3 * n_vertices),
    ).tocsr()


def tetra_boundary_surface_pressure_forces(
    points: np.ndarray,
    tets: np.ndarray,
    boundary_faces: np.ndarray,
    pressure_pa: float | np.ndarray,
) -> np.ndarray:
    """Assemble outward P1 pressure forces on tetrahedral boundary faces.

    For face ``f=(i,j,k)``, this is the same triangle integration used by
    Case 12 of PR35:

    ``F_i^f = F_j^f = F_k^f = p_f * A_f / 3``,

    where ``A_f`` is oriented outward from the adjacent liquid tetrahedron.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    faces = np.asarray(boundary_faces, dtype=int).reshape((-1, 3))
    force = np.zeros_like(pts)
    if len(faces) == 0:
        return force
    if len(tet_arr) == 0:
        raise ValueError("Boundary pressure force requires tetrahedra")
    if np.any(faces < 0) or np.any(faces >= len(pts)):
        raise ValueError("boundary_faces contain an invalid vertex index")

    local_faces = np.stack(
        (
            tet_arr[:, (1, 2, 3)],
            tet_arr[:, (0, 2, 3)],
            tet_arr[:, (0, 1, 3)],
            tet_arr[:, (0, 1, 2)],
        ),
        axis=1,
    ).reshape((-1, 3))
    local_keys = np.sort(local_faces, axis=1)
    face_keys = np.sort(faces, axis=1)
    key_dtype = np.dtype((np.void, local_keys.dtype.itemsize * 3))
    local_view = np.ascontiguousarray(local_keys).view(key_dtype).reshape(-1)
    face_view = np.ascontiguousarray(face_keys).view(key_dtype).reshape(-1)
    order = np.argsort(local_view)
    sorted_view = local_view[order]
    location = np.searchsorted(sorted_view, face_view)
    if np.any(location >= len(sorted_view)) or np.any(
        sorted_view[np.minimum(location, len(sorted_view) - 1)] != face_view
    ):
        raise ValueError("A pressure boundary face has no adjacent tetrahedron")
    adjacent_tet = order[location] // 4

    triangle = pts[faces]
    area_vector = 0.5 * np.cross(
        triangle[:, 1] - triangle[:, 0],
        triangle[:, 2] - triangle[:, 0],
    )
    face_centroid = np.mean(triangle, axis=1)
    tet_centroid = np.mean(pts[tet_arr[adjacent_tet]], axis=1)
    reverse = np.sum(
        area_vector * (face_centroid - tet_centroid), axis=1
    ) < 0.0
    area_vector[reverse] *= -1.0

    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.ndim == 0:
        pressure = np.full(len(faces), float(pressure), dtype=float)
    elif pressure.shape != (len(faces),):
        raise ValueError(
            "pressure_pa must be scalar or one value per boundary face"
        )
    if not np.all(np.isfinite(pressure)):
        raise ValueError("pressure_pa must be finite")
    local_force = pressure[:, None] * area_vector / 3.0
    for local_vertex in range(3):
        np.add.at(force, faces[:, local_vertex], local_force)
    return force


def tetra_pressure_stabilization_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    viscosity_pa_s: float,
    coefficient: float = 1.0 / 12.0,
) -> sparse.csr_matrix:
    """Brezzi-Pitkaranta pressure stabilization for equal-order tetrahedra."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    # Use the minimum tetra altitude, not a volume-equivalent isotropic size.
    # The bridge-film mesh is deliberately anisotropic (micron-scale normal
    # layers and much longer tangential edges).  A cube-root volume length
    # over-stabilizes pressure by orders of magnitude in that setting and can
    # suppress the physical capillary-pressure gradient.  The minimum altitude
    # is the directional resolution relevant to the pressure mode.
    tet_points = pts[nodes]
    face_area = np.stack(
        (
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 2] - tet_points[:, 1],
                    tet_points[:, 3] - tet_points[:, 1],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 2] - tet_points[:, 0],
                    tet_points[:, 3] - tet_points[:, 0],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 1] - tet_points[:, 0],
                    tet_points[:, 3] - tet_points[:, 0],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 1] - tet_points[:, 0],
                    tet_points[:, 2] - tet_points[:, 0],
                ),
                axis=1,
            ),
        ),
        axis=1,
    )
    element_length = 3.0 * volume / np.maximum(
        np.max(face_area, axis=1), 1.0e-300
    )
    scale = (
        float(coefficient)
        * element_length**2
        / max(float(viscosity_pa_s), 1.0e-30)
    )
    local = (
        scale[:, None, None]
        * volume[:, None, None]
        * np.einsum("tia,tja->tij", grad, grad)
    )
    rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    cols = np.tile(nodes, (1, 4)).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()


def tetra_mini_pressure_stabilization_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    viscosity_pa_s: float,
    density_kg_m3: float,
    dt_s: float,
    viscous_form: str = "vector_laplacian",
) -> sparse.csr_matrix:
    """Static-condensation pressure block for the tetrahedral MINI element.

    Each tetra receives the normalized interior velocity bubble
    ``b=256*lambda0*lambda1*lambda2*lambda3``.  Eliminating its three velocity
    coefficients gives ``B_b A_b^-1 B_b.T`` on the continuous P1 pressure
    space.  All integrals are analytic barycentric monomial integrals, so the
    stabilization is parameter-free and naturally respects anisotropic
    tetrahedra.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)

    # Exact integrals for the normalized quartic bubble.
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    coupling_scale = -(32.0 / 105.0) * volume
    bubble_divergence = coupling_scale[:, None, None] * grad
    if _normalize_viscous_form(viscous_form) == "vector_laplacian":
        local = np.einsum(
            "tia,tja->tij", bubble_divergence, bubble_divergence
        ) / np.maximum(scalar_momentum[:, None, None], 1.0e-300)
    else:
        bubble_momentum = (
            scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
            + mu * bubble_gradient_tensor
        )
        inverse_bubble_momentum = np.linalg.inv(bubble_momentum)
        local = np.einsum(
            "tia,tab,tjb->tij",
            bubble_divergence,
            inverse_bubble_momentum,
            bubble_divergence,
        )
    rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    cols = np.tile(nodes, (1, 4)).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()


def vertex_pressure_projection(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    masses_kg: np.ndarray,
    dt_s: float,
    velocity_operator_diagonal_n_s_m: np.ndarray | None = None,
    viscosity_pa_s: float | None = None,
    pressure_stabilization_coefficient: float = 1.0 / 12.0,
    constrained_vertices: np.ndarray | None = None,
    vertex_projectors: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    relative_regularization: float = 1.0e-9,
    rtol: float = 1.0e-8,
    maxiter: int = 300,
) -> tuple[np.ndarray, PressureProjectionResult]:
    """Project a tetra velocity field with continuous vertex pressure."""

    velocity = np.asarray(velocities_m_s, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    dt = max(float(dt_s), 1.0e-30)
    divergence = tet_vertex_divergence_matrix(points, tets)
    if velocity_operator_diagonal_n_s_m is None:
        mobility, constrained = _mobility_matrix(
            masses, constrained_vertices, vertex_projectors
        )
        mobility = dt * mobility
    else:
        diagonal = np.asarray(velocity_operator_diagonal_n_s_m, dtype=float)
        if diagonal.shape != (3 * len(masses),):
            raise ValueError(
                "velocity_operator_diagonal_n_s_m must have one value per velocity DOF"
            )
        constrained = constrained_dof_mask(len(masses), constrained_vertices)
        if vertex_projectors is None:
            inverse = 1.0 / np.maximum(np.abs(diagonal), 1.0e-300)
            inverse[constrained] = 0.0
            mobility = sparse.diags(inverse, format="csr")
        else:
            projectors = np.asarray(vertex_projectors, dtype=float)
            blocks = np.zeros_like(projectors)
            for vertex in range(len(masses)):
                local_scale = float(np.mean(np.abs(diagonal[3 * vertex : 3 * vertex + 3])))
                blocks[vertex] = projectors[vertex] / max(local_scale, 1.0e-300)
                if np.all(constrained[3 * vertex : 3 * vertex + 3]):
                    blocks[vertex] = 0.0
            row = np.repeat(np.arange(3 * len(masses)), 3)
            column = np.concatenate(
                [
                    np.tile(3 * vertex + np.arange(3), 3)
                    for vertex in range(len(masses))
                ]
            )
            mobility = sparse.coo_matrix(
                (blocks.reshape(-1), (row, column)),
                shape=(3 * len(masses), 3 * len(masses)),
            ).tocsr()
    velocity_vec = velocity.reshape(-1)
    velocity_transform = None
    pressure_transform = None
    if bool(enforce_exact_axisymmetry):
        velocity_transform, pressure_transform, _ring = (
            _exact_axisymmetric_transforms(
                np.asarray(points, dtype=float),
                constrained,
                tangent_vertex_directions=tangent_vertex_directions,
                tolerance_m=float(axisymmetry_tolerance_m),
            )
        )
        transform_norm = np.asarray(
            velocity_transform.power(2).sum(axis=0)
        ).reshape(-1)
        coefficients = np.divide(
            np.asarray(velocity_transform.T @ velocity_vec).reshape(-1),
            transform_norm,
            out=np.zeros_like(transform_norm),
            where=transform_norm > 1.0e-30,
        )
        velocity_vec = np.asarray(
            velocity_transform @ coefficients
        ).reshape(-1)
    weak_divergence = divergence @ velocity_vec
    system = divergence @ mobility @ divergence.T
    if viscosity_pa_s is not None and float(pressure_stabilization_coefficient) > 0.0:
        system = system + tetra_pressure_stabilization_matrix(
            points,
            tets,
            viscosity_pa_s=float(viscosity_pa_s),
            coefficient=float(pressure_stabilization_coefficient),
        )
    diagonal_scale = (
        float(np.mean(np.abs(system.diagonal()))) if system.shape[0] else 0.0
    )
    regularization = max(
        float(relative_regularization) * max(diagonal_scale, 1.0e-30),
        1.0e-30,
    )
    system = system + regularization * sparse.eye(system.shape[0], format="csr")
    rhs = weak_divergence
    solve_system = system
    solve_rhs = rhs
    if pressure_transform is not None:
        solve_system = (
            pressure_transform.T @ system @ pressure_transform
        ).tocsr()
        solve_rhs = np.asarray(
            pressure_transform.T @ rhs
        ).reshape(-1)
    if solve_system.shape[0]:
        if solve_system.shape[0] <= 30000:
            pressure_coefficients = spla.spsolve(
                solve_system.tocsc(), solve_rhs
            )
            info = 0
        else:
            pressure_coefficients, info = spla.cg(
                solve_system,
                solve_rhs,
                M=_krylov_preconditioner(solve_system),
                rtol=float(rtol),
                atol=0.0,
                maxiter=int(maxiter),
            )
        if info != 0 or not np.all(np.isfinite(pressure_coefficients)):
            pressure_coefficients = spla.lsmr(
                solve_system,
                solve_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) != 0 else 0
        pressure = (
            np.asarray(
                pressure_transform @ pressure_coefficients
            ).reshape(-1)
            if pressure_transform is not None
            else np.asarray(pressure_coefficients, dtype=float)
        )
    else:
        pressure = np.zeros(0, dtype=float)
        info = 0
    projected_vec = velocity_vec - mobility @ (divergence.T @ pressure)
    projected_vec[constrained] = 0.0
    if velocity_transform is not None:
        transform_norm = np.asarray(
            velocity_transform.power(2).sum(axis=0)
        ).reshape(-1)
        coefficients = np.divide(
            np.asarray(velocity_transform.T @ projected_vec).reshape(-1),
            transform_norm,
            out=np.zeros_like(transform_norm),
            where=transform_norm > 1.0e-30,
        )
        projected_vec = np.asarray(
            velocity_transform @ coefficients
        ).reshape(-1)
    residual_after = divergence @ projected_vec
    projected = projected_vec.reshape(velocity.shape)
    result = PressureProjectionResult(
        pressure_pa=np.asarray(pressure, dtype=float),
        residual_before_m3_s=float(np.sqrt(np.mean(weak_divergence**2)))
        if weak_divergence.size
        else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(residual_after**2)))
        if residual_after.size
        else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
    )
    return projected, result


def implicit_tetra_viscous_velocity(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    constrained_vertices: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    rtol: float = 1.0e-8,
    maxiter: int = 400,
) -> tuple[np.ndarray, ViscousVelocityResult]:
    """Advance velocity with an implicit PR35 viscous-stress solve."""

    points_arr = np.asarray(points, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    forces = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocities.shape != points_arr.shape or forces.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (points_arr.shape[0],):
        raise ValueError("masses_kg must have one entry per vertex.")
    dt = max(float(dt_s), 1.0e-30)
    mass_diag = np.repeat(np.maximum(masses, 1.0e-300) / dt, 3)
    stiffness = tetra_viscous_stiffness_matrix(
        points_arr,
        tets,
        viscosity_pa_s,
        viscous_form=viscous_form,
    )
    system = stiffness + sparse.diags(mass_diag, format="csr")
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != system.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        system = system + extra
    rhs = mass_diag * velocities.reshape(-1) + forces.reshape(-1)
    fixed = constrained_dof_mask(points_arr.shape[0], constrained_vertices)
    free = ~fixed
    solution = np.zeros_like(rhs)
    info = 0
    if np.any(free):
        reduced = system[free][:, free].tocsr()
        reduced_rhs = rhs[free]
        preconditioner = _krylov_preconditioner(reduced)
        reduced_solution, info = spla.cg(
            reduced,
            reduced_rhs,
            M=preconditioner,
            rtol=float(rtol),
            atol=0.0,
            maxiter=int(maxiter),
        )
        if info != 0 or not np.all(np.isfinite(reduced_solution)):
            reduced_solution = spla.lsmr(
                reduced,
                reduced_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) != 0 else 0
        solution[free] = reduced_solution
    residual = system @ solution - rhs
    velocity = solution.reshape(velocities.shape)
    result = ViscousVelocityResult(
        residual_l2_n=float(np.sqrt(np.mean(residual[free] ** 2))) if np.any(free) else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(velocity, axis=1))) if velocity.size else 0.0,
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(system.diagonal(), dtype=float),
    )
    return velocity, result


def sparse_pressure_projection(
    *,
    velocities_m_s: np.ndarray,
    nonpressure_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    tet_volumes_m3: np.ndarray,
    target_tet_volumes_m3: np.ndarray,
    volume_matrix: sparse.csr_matrix,
    dt_s: float,
    constrained_vertices: np.ndarray | None = None,
    vertex_projectors: np.ndarray | None = None,
    axisymmetric_points_m: np.ndarray | None = None,
    axisymmetric_tangent_vertex_directions: np.ndarray | None = None,
    axisymmetry_tolerance_m: float = 1.0e-11,
    upper_velocity_constraints: sparse.spmatrix | None = None,
    upper_velocity_constraint_rhs_m_s: np.ndarray | None = None,
    upper_velocity_constraint_tolerance_m_s: float = 1.0e-12,
    relative_regularization: float = 1.0e-10,
    solver: str = "cg",
    jacobi_iterations: int = 10,
    jacobi_omega: float = 0.72,
    rtol: float = 1.0e-8,
    maxiter: int = 300,
) -> tuple[np.ndarray, PressureProjectionResult]:
    """Project force-driven vertex velocity onto tetra-volume continuity.

    The solve is the sparse counterpart of the PR33 pressure projection:

    ``B u^{n+1} = -(V^n - V_target) / dt``

    with ``u^{n+1} = u^n + dt M^{-1}(F_np + B^T p)``.  Constrained vertices
    are implemented by zeroing their inverse mass in all xyz components.

    When ``axisymmetric_points_m`` is supplied, the PR33 projection is
    assembled directly in the shared meridional ring-velocity basis.  This is
    a Galerkin reduction of the same ``B``, mass, force, and ``B.T*p``
    operators; it does not average independently solved Cartesian velocities.
    """

    velocities = np.asarray(velocities_m_s, dtype=float)
    forces = np.asarray(nonpressure_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    tet_volumes = np.asarray(tet_volumes_m3, dtype=float)
    target_tet_volumes = np.asarray(target_tet_volumes_m3, dtype=float)
    dt = max(float(dt_s), 1.0e-30)

    if velocities.shape != forces.shape:
        raise ValueError("velocities_m_s and nonpressure_forces_n must have the same shape.")
    if velocities.ndim != 2 or velocities.shape[1] != 3:
        raise ValueError("velocities_m_s must have shape (n_vertices, 3).")
    if masses.shape[0] != velocities.shape[0]:
        raise ValueError("masses_kg must have one entry per vertex.")

    mobility, constrained = _mobility_matrix(
        masses,
        constrained_vertices,
        vertex_projectors,
    )

    upper_constraint = None
    upper_constraint_rhs = None
    if upper_velocity_constraints is not None:
        upper_constraint = sparse.csr_matrix(upper_velocity_constraints)
        if upper_constraint.shape[1] != 3 * len(velocities):
            raise ValueError(
                "upper_velocity_constraints must have 3*n_vertices columns"
            )
        upper_constraint_rhs = np.asarray(
            upper_velocity_constraint_rhs_m_s, dtype=float
        ).reshape(-1)
        if upper_constraint_rhs.shape != (upper_constraint.shape[0],):
            raise ValueError(
                "upper_velocity_constraint_rhs_m_s must match constraint rows"
            )
        if upper_constraint.shape[0] != 1:
            raise ValueError(
                "The sparse PR33 upper-bound active set currently supports "
                "one scalar constraint"
            )
        if not np.all(np.isfinite(upper_constraint_rhs)):
            raise ValueError(
                "upper_velocity_constraint_rhs_m_s must be finite"
            )
        if axisymmetric_points_m is None:
            raise ValueError(
                "The sparse PR33 upper-bound active set requires the exact-"
                "axisymmetric velocity basis"
            )
        if str(solver).lower() not in {
            "lsmr_velocity",
            "velocity_lsmr",
            "minimum_velocity_lsmr",
        }:
            raise ValueError(
                "The sparse PR33 upper-bound active set requires the "
                "lsmr_velocity projection"
            )

    velocity_vec = velocities.reshape(-1)
    force_vec = forces.reshape(-1)
    bmat = volume_matrix.tocsr()
    target_rates = -(tet_volumes - target_tet_volumes) / dt
    if str(solver).lower() in {
        "lsmr_velocity",
        "velocity_lsmr",
        "minimum_velocity_lsmr",
    }:
        # Solve the PR33 projection through its weighted divergence operator
        # C=B M^{-1/2}, not through the squared-condition pressure Schur
        # matrix C C^T.  The two forms are algebraically identical:
        #
        #   C y = target_rate - B u*,
        #   du = M^{-1/2} y,
        #   C^T q = y,  p=q/dt,  F_pressure=B^T p.
        #
        # The second least-squares solve reconstructs the exact named
        # pressure-force array used by the velocity correction.
        axisymmetric_basis = None
        if axisymmetric_points_m is not None:
            axisymmetric_points = np.asarray(
                axisymmetric_points_m, dtype=float
            )
            if axisymmetric_points.shape != velocities.shape:
                raise ValueError(
                    "axisymmetric_points_m must match velocities_m_s"
                )
            axisymmetric_basis, _axisymmetric_ring = (
                _exact_axisymmetric_velocity_transform(
                    axisymmetric_points,
                    constrained,
                    tangent_vertex_directions=(
                        axisymmetric_tangent_vertex_directions
                    ),
                    tolerance_m=float(axisymmetry_tolerance_m),
                )
            )
            if axisymmetric_basis.shape[1] == 0:
                raise ValueError(
                    "axisymmetric PR33 projection has no free meridional "
                    "velocity degrees of freedom"
                )

        if axisymmetric_basis is not None:
            mass_dof = np.repeat(
                np.maximum(masses, 1.0e-300), 3
            )
            reduced_mass = np.asarray(
                axisymmetric_basis.power(2).T @ mass_dof
            ).reshape(-1)
            reduced_mass = np.maximum(reduced_mass, 1.0e-300)
            reduced_old_velocity = np.asarray(
                axisymmetric_basis.T @ (mass_dof * velocity_vec)
            ).reshape(-1) / reduced_mass
            reduced_force = np.asarray(
                axisymmetric_basis.T @ force_vec
            ).reshape(-1)
            reduced_trial = (
                reduced_old_velocity
                + dt * reduced_force / reduced_mass
            )
            trial_vec = np.asarray(
                axisymmetric_basis @ reduced_trial
            ).reshape(-1)
            reduced_divergence = (
                bmat @ axisymmetric_basis
            ).tocsr()
            sqrt_reduced_mobility = sparse.diags(
                1.0 / np.sqrt(reduced_mass), format="csr"
            )
            weighted_divergence = (
                reduced_divergence @ sqrt_reduced_mobility
            ).tocsr()
            velocity_rhs = target_rates - bmat @ trial_vec
            velocity_solution = spla.lsmr(
                weighted_divergence,
                velocity_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )
            weighted_correction = np.asarray(
                velocity_solution[0], dtype=float
            )
            pressure_solution = spla.lsmr(
                weighted_divergence.T,
                weighted_correction,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )
            pressure = (
                np.asarray(pressure_solution[0], dtype=float) / dt
            )
            pressure_force = np.asarray(
                bmat.T @ pressure, dtype=float
            )
            pressure_force_vertices = pressure_force.reshape(
                velocities.shape
            )
            radius = np.hypot(
                axisymmetric_points[:, 0],
                axisymmetric_points[:, 1],
            )
            active_radius = radius > float(axisymmetry_tolerance_m)
            azimuthal = np.zeros_like(axisymmetric_points)
            azimuthal[active_radius, 0] = (
                -axisymmetric_points[active_radius, 1]
                / radius[active_radius]
            )
            azimuthal[active_radius, 1] = (
                axisymmetric_points[active_radius, 0]
                / radius[active_radius]
            )
            angular_pressure_force = np.sum(
                pressure_force_vertices * azimuthal, axis=1
            )
            pressure_force_vertices = (
                pressure_force_vertices
                - angular_pressure_force[:, None] * azimuthal
            )
            pressure_force = pressure_force_vertices.reshape(-1)
            reduced_pressure_force = np.asarray(
                axisymmetric_basis.T @ pressure_force
            ).reshape(-1)
            reduced_projected = (
                reduced_trial
                + dt * reduced_pressure_force / reduced_mass
            )
            unconstrained_reduced_projected = reduced_projected.copy()
            projected_vec = np.asarray(
                axisymmetric_basis @ reduced_projected
            ).reshape(-1)
            projected_vec[constrained] = 0.0
            constraint_force_vertices = np.zeros_like(velocities)
            constraint_multiplier = np.zeros(0, dtype=float)
            unconstrained_constraint_value = np.zeros(0, dtype=float)
            constraint_residual = np.zeros(0, dtype=float)
            upper_constraint_active = False
            if upper_constraint is not None:
                unconstrained_constraint_value = np.asarray(
                    upper_constraint @ projected_vec, dtype=float
                ).reshape(-1)
                tolerance = max(
                    float(upper_velocity_constraint_tolerance_m_s), 0.0
                )
                if (
                    unconstrained_constraint_value[0]
                    > upper_constraint_rhs[0] + tolerance
                ):
                    # Apply a unit generalized force C.T, project its velocity
                    # response through the same PR33 nullspace, then solve the
                    # scalar complementarity equation C*u=U_max.  The final
                    # update is therefore generated by an explicit reaction
                    # force plus a separately retained B.T*p correction.
                    reduced_constraint = sparse.csr_matrix(
                        upper_constraint @ axisymmetric_basis
                    )
                    reduced_unit_force = np.asarray(
                        reduced_constraint.T.toarray(), dtype=float
                    ).reshape(-1)
                    reduced_response_trial = (
                        dt * reduced_unit_force / reduced_mass
                    )
                    response_rhs = -np.asarray(
                        reduced_divergence @ reduced_response_trial,
                        dtype=float,
                    ).reshape(-1)
                    response_solution = spla.lsmr(
                        weighted_divergence,
                        response_rhs,
                        atol=float(rtol),
                        btol=float(rtol),
                        maxiter=int(maxiter),
                    )
                    response_weighted_correction = np.asarray(
                        response_solution[0], dtype=float
                    )
                    response_pressure_solution = spla.lsmr(
                        weighted_divergence.T,
                        response_weighted_correction,
                        atol=float(rtol),
                        btol=float(rtol),
                        maxiter=int(maxiter),
                    )
                    response_pressure = np.asarray(
                        response_pressure_solution[0], dtype=float
                    ) / dt
                    response_pressure_force = np.asarray(
                        bmat.T @ response_pressure, dtype=float
                    ).reshape(velocities.shape)
                    response_angular_force = np.sum(
                        response_pressure_force * azimuthal, axis=1
                    )
                    response_pressure_force = (
                        response_pressure_force
                        - response_angular_force[:, None] * azimuthal
                    )
                    reduced_response_pressure_force = np.asarray(
                        axisymmetric_basis.T
                        @ response_pressure_force.reshape(-1)
                    ).reshape(-1)
                    reduced_response = (
                        reduced_response_trial
                        + dt
                        * reduced_response_pressure_force
                        / reduced_mass
                    )
                    response_vec = np.asarray(
                        axisymmetric_basis @ reduced_response
                    ).reshape(-1)
                    response_vec[constrained] = 0.0
                    sensitivity = float(
                        np.asarray(
                            upper_constraint @ response_vec,
                            dtype=float,
                        ).reshape(-1)[0]
                    )
                    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
                        raise RuntimeError(
                            "The PR33 Cox-speed reaction has no positive "
                            "contact mobility"
                        )
                    multiplier = (
                        float(upper_constraint_rhs[0])
                        - float(unconstrained_constraint_value[0])
                    ) / sensitivity
                    constraint_multiplier = np.asarray(
                        (multiplier,), dtype=float
                    )
                    constraint_force_vec = np.asarray(
                        upper_constraint.T.toarray(), dtype=float
                    ).reshape(-1) * multiplier
                    constraint_force_vertices = constraint_force_vec.reshape(
                        velocities.shape
                    )
                    pressure = pressure + multiplier * response_pressure
                    pressure_force_vertices = (
                        pressure_force_vertices
                        + multiplier * response_pressure_force
                    )
                    pressure_force = pressure_force_vertices.reshape(-1)
                    reduced_pressure_force = np.asarray(
                        axisymmetric_basis.T @ pressure_force
                    ).reshape(-1)
                    # Form the endpoint from the same nullspace response used
                    # to calculate the scalar multiplier.  This avoids losing
                    # the small constrained velocity to cancellation between
                    # the large pressure and contact-reaction forces.
                    reduced_projected = (
                        unconstrained_reduced_projected
                        + multiplier * reduced_response
                    )
                    projected_vec = np.asarray(
                        axisymmetric_basis @ reduced_projected
                    ).reshape(-1)
                    projected_vec[constrained] = 0.0
                    upper_constraint_active = True
                constraint_residual = np.asarray(
                    upper_constraint @ projected_vec, dtype=float
                ).reshape(-1) - upper_constraint_rhs
            residual_before = bmat @ velocity_vec - target_rates
            residual_after = bmat @ projected_vec - target_rates
            velocity_istop = int(velocity_solution[1])
            pressure_istop = int(pressure_solution[1])
            info = (
                0
                if velocity_istop in {1, 2}
                and pressure_istop in {1, 2}
                else -max(velocity_istop, pressure_istop)
            )
            projected = projected_vec.reshape(velocities.shape)
            result = PressureProjectionResult(
                pressure_pa=pressure,
                residual_before_m3_s=float(
                    np.sqrt(np.mean(residual_before * residual_before))
                )
                if residual_before.size
                else 0.0,
                residual_after_m3_s=float(
                    np.sqrt(np.mean(residual_after * residual_after))
                )
                if residual_after.size
                else 0.0,
                pressure_l2_pa=float(
                    np.sqrt(np.mean(pressure * pressure))
                )
                if pressure.size
                else 0.0,
                pressure_linf_pa=float(
                    np.max(np.abs(pressure), initial=0.0)
                ),
                solver_info=info,
                pressure_force_n=pressure_force_vertices,
                constraint_force_n=constraint_force_vertices,
                constraint_multiplier_n=constraint_multiplier,
                upper_velocity_constraint_active=upper_constraint_active,
                unconstrained_upper_velocity_value_m_s=(
                    unconstrained_constraint_value
                ),
                upper_velocity_constraint_residual_m_s=constraint_residual,
            )
            return projected, result

        if vertex_projectors is None:
            sqrt_inv_mass = np.repeat(
                1.0 / np.sqrt(np.maximum(masses, 1.0e-300)), 3
            )
            sqrt_inv_mass[constrained] = 0.0
            sqrt_mobility = sparse.diags(
                sqrt_inv_mass, format="csr"
            )
        else:
            projectors = np.asarray(vertex_projectors, dtype=float)
            projectors = 0.5 * (
                projectors + np.swapaxes(projectors, 1, 2)
            )
            blocks = (
                projectors
                / np.sqrt(np.maximum(masses, 1.0e-300))[:, None, None]
            )
            if constrained_vertices is not None:
                fixed = np.asarray(constrained_vertices, dtype=bool)
                blocks[fixed] = 0.0
            rows = np.repeat(
                np.arange(3 * len(masses), dtype=int).reshape(-1, 3),
                3,
                axis=1,
            ).reshape(-1)
            cols = np.tile(
                np.arange(3 * len(masses), dtype=int).reshape(-1, 3),
                (1, 3),
            ).reshape(-1)
            sqrt_mobility = sparse.coo_matrix(
                (blocks.reshape(-1), (rows, cols)),
                shape=(3 * len(masses), 3 * len(masses)),
            ).tocsr()
            sqrt_mobility.eliminate_zeros()
        trial_vec = velocity_vec + dt * (mobility @ force_vec)
        trial_vec[constrained] = 0.0
        weighted_divergence = (bmat @ sqrt_mobility).tocsr()
        velocity_rhs = target_rates - bmat @ trial_vec
        velocity_solution = spla.lsmr(
            weighted_divergence,
            velocity_rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )
        weighted_correction = np.asarray(
            velocity_solution[0], dtype=float
        )
        projected_vec = (
            trial_vec + sqrt_mobility @ weighted_correction
        )
        projected_vec[constrained] = 0.0
        pressure_solution = spla.lsmr(
            weighted_divergence.T,
            weighted_correction,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )
        pressure = np.asarray(pressure_solution[0], dtype=float) / dt
        pressure_force = np.asarray(
            bmat.T @ pressure, dtype=float
        )
        # Reconstruct from the named B^T p force so the reported array and
        # solver-used update are bitwise the same path.
        projected_vec = (
            trial_vec + dt * (mobility @ pressure_force)
        )
        projected_vec[constrained] = 0.0
        residual_before = bmat @ velocity_vec - target_rates
        residual_after = bmat @ projected_vec - target_rates
        velocity_istop = int(velocity_solution[1])
        pressure_istop = int(pressure_solution[1])
        info = (
            0
            if velocity_istop in {1, 2}
            and pressure_istop in {1, 2}
            else -max(velocity_istop, pressure_istop)
        )
        projected = projected_vec.reshape(velocities.shape)
        result = PressureProjectionResult(
            pressure_pa=pressure,
            residual_before_m3_s=float(
                np.sqrt(np.mean(residual_before * residual_before))
            )
            if residual_before.size
            else 0.0,
            residual_after_m3_s=float(
                np.sqrt(np.mean(residual_after * residual_after))
            )
            if residual_after.size
            else 0.0,
            pressure_l2_pa=float(
                np.sqrt(np.mean(pressure * pressure))
            )
            if pressure.size
            else 0.0,
            pressure_linf_pa=float(
                np.max(np.abs(pressure), initial=0.0)
            ),
            solver_info=info,
            pressure_force_n=pressure_force.reshape(velocities.shape),
        )
        return projected, result

    rhs = (target_rates - bmat @ velocity_vec) / dt - bmat @ (mobility @ force_vec)
    stiffness = bmat @ mobility @ bmat.T
    diag_scale = float(np.mean(np.abs(stiffness.diagonal()))) if stiffness.shape[0] else 0.0
    reg = max(float(relative_regularization) * max(diag_scale, 1.0e-30), 1.0e-30)
    system = stiffness + reg * sparse.eye(stiffness.shape[0], format="csr")

    if system.shape[0] == 0:
        pressure = np.zeros(0, dtype=float)
        info = 0
    elif str(solver).lower() == "jacobi":
        diag = system.diagonal()
        diag = np.where(np.abs(diag) > 1.0e-300, diag, 1.0)
        pressure = np.zeros_like(rhs)
        omega = float(np.clip(jacobi_omega, 0.05, 1.0))
        for _ in range(max(int(jacobi_iterations), 1)):
            pressure += omega * (rhs - system @ pressure) / diag
        info = 0
    elif str(solver).lower() == "lsmr":
        pressure = spla.lsmr(system, rhs, atol=float(rtol), btol=float(rtol), maxiter=int(maxiter))[0]
        info = 0
    else:
        if str(solver).lower() == "cg_jacobi":
            diagonal = system.diagonal()
            diagonal = np.where(
                np.abs(diagonal) > 1.0e-300, diagonal, 1.0
            )
            preconditioner = spla.LinearOperator(
                system.shape, matvec=lambda value: value / diagonal
            )
        else:
            preconditioner = _krylov_preconditioner(system)
        pressure, info = spla.cg(
            system,
            rhs,
            M=preconditioner,
            rtol=float(rtol),
            atol=0.0,
            maxiter=int(maxiter),
        )
        if info != 0 or not np.all(np.isfinite(pressure)):
            pressure = spla.lsmr(system, rhs, atol=float(rtol), btol=float(rtol), maxiter=int(maxiter))[0]
            info = -abs(int(info)) if int(info) != 0 else 0

    total_force_vec = force_vec + bmat.T @ pressure
    projected_vec = velocity_vec + dt * (mobility @ total_force_vec)
    projected_vec[constrained] = 0.0
    projected = projected_vec.reshape(velocities.shape)
    residual_before = bmat @ velocity_vec - target_rates
    residual_after = bmat @ projected_vec - target_rates
    result = PressureProjectionResult(
        pressure_pa=np.asarray(pressure, dtype=float),
        residual_before_m3_s=float(np.sqrt(np.mean(residual_before * residual_before))) if residual_before.size else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(residual_after * residual_after))) if residual_after.size else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure * pressure))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
        pressure_force_n=np.asarray(
            bmat.T @ pressure, dtype=float
        ).reshape(velocities.shape),
    )
    return projected, result


def triangle_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return one oriented area vector per triangular face."""

    pts = np.asarray(points, dtype=float)
    tri = pts[np.asarray(faces, dtype=int)]
    return 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def vertex_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Accumulate one third of each triangle area vector onto its vertices."""

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    area_vec = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0:
        return area_vec
    vectors = triangle_area_vectors(pts, face_arr)
    flip = vectors[:, 2] < 0.0
    vectors[flip] *= -1.0
    share = vectors / 3.0
    np.add.at(area_vec, face_arr[:, 0], share)
    np.add.at(area_vec, face_arr[:, 1], share)
    np.add.at(area_vec, face_arr[:, 2], share)
    return area_vec


def _heron_native_topology(node_count, faces):
    """Build native one-ring input data; never assemble a curvature or force."""
    incident = {}
    edge_opposites = {}
    seen = set()
    for face in faces:
        values = tuple(map(int, face))
        key = tuple(sorted(values))
        if key in seen:
            raise ValueError('Duplicate free-surface triangle')
        seen.add(key)
        for i in values:
            incident.setdefault(i, []).append(values)
        for a, b, opposite in ((values[0], values[1], values[2]),
                               (values[1], values[2], values[0]),
                               (values[2], values[0], values[1])):
            edge_opposites.setdefault(tuple(sorted((a, b))), []).append(opposite)
    if any(len(v) > 2 for v in edge_opposites.values()):
        raise ValueError('Native hndA_i requires at most two surface faces per edge')
    neighbors = {}
    for (a, b), opposite in edge_opposites.items():
        neighbors.setdefault(a, []).append((b, tuple(opposite)))
        neighbors.setdefault(b, []).append((a, tuple(opposite)))
    stars = []
    for i in sorted(incident):
        star_faces = incident[i]
        nodes = tuple(dict.fromkeys(j for face in star_faces for j in face))
        edges = tuple(dict.fromkeys(tuple(sorted((face[j], face[(j+1) % 3])))
                                   for face in star_faces for j in range(3)))
        stars.append((i, nodes, edges, tuple(neighbors[i])))
    return tuple(stars)


def _native_heron_values(points, faces, gamma, *, force_vertices=None):
    """Native nodal FHeron and native dual areas, with signed gamma unchanged.

    Each queried center receives actual HyperCT vertices for its incident
    triangles. Graph construction/validation is input preparation, not an
    alternative force assembly. No cotangent formula, force normalization,
    filtering, caps or fallback is used. The optional subset is used only by
    the numerical Jacobian; omitted surface vertices otherwise all contribute.
    Public ddgclib/HyperCT imports are lazy for standalone pressure/time use.
    """
    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError('Finite (N,3) vertex coordinates required')
    if np.ndim(gamma) != 0 or not np.isfinite(gamma):
        raise ValueError('Finite signed scalar surface coefficient required')
    gamma = float(gamma)
    if face_arr.size == 0:
        face_arr = np.empty((0, 3), dtype=np.int64)
    if (face_arr.ndim != 2 or face_arr.shape[1] != 3
            or not np.issubdtype(face_arr.dtype, np.integer)):
        raise ValueError('Integer (F,3) surface triangles required')
    if face_arr.size and (face_arr.min() < 0 or face_arr.max() >= len(pts)
            or np.any(np.diff(np.sort(face_arr, axis=1), axis=1) == 0)):
        raise ValueError('Surface triangles require distinct in-range vertex indices')
    FHeron = np.zeros_like(pts)
    dual_areas = np.zeros(len(pts))
    if not face_arr.size:
        return FHeron, dual_areas
    triangles = pts[face_arr]
    twice_area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                         triangles[:, 2]-triangles[:, 0]), axis=1)
    if not np.isfinite(twice_area).all() or np.any(twice_area <= 0):
        raise ValueError('Degenerate surface triangle; no face is silently skipped')
    stars = _heron_native_topology(len(pts), face_arr)
    selected = None if force_vertices is None else set(map(int, force_vertices))
    from ddgclib import _curvatures_heron as ddg
    from hyperct._vertex import VertexCube
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        for i, nodes, edges, expected_neighbors in stars:
            if selected is not None and i not in selected:
                continue
            native = {j: VertexCube(tuple(float(x) for x in pts[j]),
                                    index=j, dtype=np.float64) for j in nodes}
            for a, b in edges:
                native[a].connect(native[b])
            surface_vertex_i = native[i]
            for j, opposite in expected_neighbors:
                if surface_vertex_i.nn.intersection(native[j].nn) != {native[k] for k in opposite}:
                    raise ValueError('Native one-ring graph differs from supplied incident surface triangles')
            HNdA_i, Adual_i = ddg.hndA_i(surface_vertex_i)
            FHeron[i] = -gamma * HNdA_i
            if (np.shape(HNdA_i) != (3,) or not np.isfinite(FHeron[i]).all()
                    or np.ndim(Adual_i) != 0 or not np.isfinite(Adual_i)):
                raise FloatingPointError('Native hndA_i returned invalid nodal data')
            dual_areas[i] = Adual_i
    return FHeron, dual_areas


def heron_surface_tension_forces_from_faces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute FHeron only as ``-gamma * ddg.hndA_i(surface_vertex_i)[0]``.

    The second return remains barycentric nodal area for API compatibility,
    not the native Adual_i. Neither area is used to divide/rescale FHeron.
    The third return is the preexisting area-vector pressure diagnostic; it
    does not modify the returned native force.
    """
    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces)
    FHeron, _native_dual_areas = _native_heron_values(pts, face_arr, surface_tension_n_m)
    areas = np.zeros(len(pts))
    if not face_arr.size:
        return FHeron, areas, 0.0
    tri = pts[face_arr]
    triangle_areas = .5*np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    for local in range(3):
        np.add.at(areas, face_arr[:, local], triangle_areas/3.0)
    area_vec = vertex_area_vectors(pts, face_arr)
    denominator = float(np.sum(area_vec*area_vec))
    p_equiv = 0.0 if denominator <= 0 else -float(np.sum(area_vec*FHeron)/denominator)
    return FHeron, areas, p_equiv


def cotangent_surface_tension_forces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Legacy name delegating to the native hndA_i force; no cotangent assembly."""
    return heron_surface_tension_forces_from_faces(points, faces, surface_tension_n_m)


def frozen_cotangent_surface_tension_stiffness(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> sparse.csr_matrix:
    """Frozen-cotangent Hessian used for implicit capillary motion.

    For one geometry, the DDG force is ``F_gamma = -K_gamma x``.  A backward
    Euler position update ``x_new = x + dt*u`` therefore contributes
    ``dt*K_gamma`` to the velocity-system stiffness.  The returned matrix is
    ``K_gamma``; callers apply their own timestep.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int).reshape((-1, 3))
    n_vertices = len(pts)
    if face_arr.size == 0:
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices))
    tri = pts[face_arr]
    area2 = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    valid = area2 > 1.0e-30
    face_arr = face_arr[valid]
    tri = tri[valid]
    area2 = area2[valid]

    def cot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", u, v) / area2

    cot_a = cot(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cot_b = cot(tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 1])
    cot_c = cot(tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 2])
    edge_i = np.concatenate((face_arr[:, 1], face_arr[:, 2], face_arr[:, 0]))
    edge_j = np.concatenate((face_arr[:, 2], face_arr[:, 0], face_arr[:, 1]))
    weight = 0.5 * float(surface_tension_n_m) * np.concatenate(
        (cot_a, cot_b, cot_c)
    )
    rows = np.concatenate((edge_i, edge_j, edge_i, edge_j))
    cols = np.concatenate((edge_i, edge_j, edge_j, edge_i))
    data = np.concatenate((weight, weight, -weight, -weight))
    scalar = sparse.coo_matrix(
        (data, (rows, cols)), shape=(n_vertices, n_vertices)
    ).tocsr()
    return sparse.kron(scalar, sparse.eye(3, format="csr"), format="csr")


def cotangent_surface_tension_stiffness(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> sparse.csr_matrix:
    """Numerical ``-dFHeron/dx`` from native nodal calls (legacy API name).

    This optional matrix is not FHeron and is not called by this module's
    pressure/time wrapper. Every stencil force uses hndA_i and -gamma*HNdA_i.
    The old locally assembled frozen-cotangent matrix has been removed. A
    centered difference uses a step of eps**(1/3) times the local edge scale;
    no symmetrization, force cap or alternative curvature formula is applied.
    """
    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces)
    _native_heron_values(pts, face_arr, surface_tension_n_m)
    if not face_arr.size:
        return sparse.csr_matrix((pts.size, pts.size))
    stars = _heron_native_topology(len(pts), face_arr)
    support = {}
    star_nodes = {}
    for i, nodes, _edges, _expected in stars:
        star_nodes[i] = nodes
        for j in nodes:
            support.setdefault(j, []).append(i)
    rows, columns, values = [], [], []
    for j in sorted(support):
        neighbors = [k for k in star_nodes[j] if k != j]
        scale = float(np.max(np.linalg.norm(pts[neighbors]-pts[j], axis=1)))
        step = float(np.cbrt(np.finfo(float).eps)*scale)
        if not np.isfinite(step) or step <= 0:
            raise FloatingPointError('Positive finite native-force differentiation step required')
        affected = np.asarray(support[j], dtype=int)
        row = (3*affected[:, None]+np.arange(3)).ravel()
        for component in range(3):
            plus, minus = pts.copy(), pts.copy()
            plus[j, component] += step
            minus[j, component] -= step
            width = float(plus[j, component]-minus[j, component])
            if width <= 0:
                raise FloatingPointError('Native-force differentiation step is below coordinate precision')
            fp = _native_heron_values(plus, face_arr, surface_tension_n_m, force_vertices=affected)[0]
            fm = _native_heron_values(minus, face_arr, surface_tension_n_m, force_vertices=affected)[0]
            derivative = -(fp[affected]-fm[affected]).ravel()/width
            rows.extend(row); columns.extend([3*j+component]*len(row)); values.extend(derivative)
    return sparse.coo_matrix((values, (rows, columns)), shape=(pts.size, pts.size)).tocsr()




def pressure_area_forces(points: np.ndarray, faces: np.ndarray, pressure_pa: float | np.ndarray) -> np.ndarray:
    """Map scalar face/constant pressure to vertex forces via area vectors."""

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0:
        return forces
    vectors = triangle_area_vectors(pts, face_arr)
    flip = vectors[:, 2] < 0.0
    vectors[flip] *= -1.0
    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.ndim == 0:
        face_force = float(pressure) * vectors
    elif pressure.shape[0] == face_arr.shape[0]:
        face_force = pressure[:, None] * vectors
    else:
        raise ValueError("pressure_pa must be scalar or one value per face.")
    share = face_force / 3.0
    np.add.at(forces, face_arr[:, 0], share)
    np.add.at(forces, face_arr[:, 1], share)
    np.add.at(forces, face_arr[:, 2], share)
    return forces


def sphere_disjoining_pressure_forces(
    points: np.ndarray,
    faces: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
    hamaker_constant_j: float,
    precursor_thickness_m: float,
    interaction_range_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a Hamaker wetting-pressure force for a sphere above a liquid mesh.

    The force is evaluated on the actual triangular free surface and is mapped
    to vertices with :func:`pressure_area_forces`.  A positive Hamaker constant
    pulls the liquid interface upward toward the lower sphere surface,
    regularising the otherwise singular zero-radius complete-wetting event.
    It is a general material model: ``A`` and the precursor thickness are
    explicit inputs rather than a prescribed bridge radius or profile.

    Returns ``(vertex_forces, face_pressures, minimum_positive_gap)``.  Faces
    outside ``interaction_range_m`` receive zero pressure when a range is
    supplied.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0 or float(hamaker_constant_j) <= 0.0:
        return forces, np.zeros(face_arr.shape[0], dtype=float), float("inf")

    centroid = np.mean(pts[face_arr], axis=1)
    radius = np.hypot(centroid[:, 0], centroid[:, 1])
    sphere_radius = max(float(sphere_radius_m), 1.0e-30)
    clipped_radius = np.minimum(radius, sphere_radius * (1.0 - 1.0e-12))
    sphere_z = float(sphere_tip_z_m) + sphere_radius - np.sqrt(
        np.maximum(sphere_radius * sphere_radius - clipped_radius * clipped_radius, 0.0)
    )
    gap = sphere_z - centroid[:, 2]
    positive_gap = np.maximum(gap, 0.0)
    precursor = max(float(precursor_thickness_m), 1.0e-15)
    pressure = float(hamaker_constant_j) / (
        6.0 * math.pi * (positive_gap + precursor) ** 3
    )
    valid = gap > 0.0
    if interaction_range_m is not None and float(interaction_range_m) > 0.0:
        valid &= gap <= float(interaction_range_m)
    pressure = np.where(valid, pressure, 0.0)
    forces = pressure_area_forces(pts, face_arr, pressure)
    min_gap = float(np.min(gap[gap > 0.0])) if np.any(gap > 0.0) else 0.0
    return forces, pressure, min_gap


def sphere_lower_surface_z(
    radius_m: np.ndarray | float,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray | float:
    """Lower z-coordinate of a sphere whose bottom tip is at ``sphere_tip_z_m``."""

    r = np.asarray(radius_m, dtype=float)
    radius = float(sphere_radius_m)
    clipped = np.minimum(r, radius * (1.0 - 1.0e-12))
    z = float(sphere_tip_z_m) + radius - np.sqrt(np.maximum(radius * radius - clipped * clipped, 0.0))
    if np.isscalar(radius_m):
        return float(z)
    return z


def project_vertices_to_sphere_lower_surface(
    points: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Project selected vertices onto the lower sphere surface at fixed x/y."""

    updated = np.asarray(points, dtype=float).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return updated
    radius = np.hypot(updated[idx, 0], updated[idx, 1])
    updated[idx, 2] = sphere_lower_surface_z(
        radius,
        sphere_radius_m=float(sphere_radius_m),
        sphere_tip_z_m=float(sphere_tip_z_m),
    )
    return updated


def tangent_project_sphere_velocities(
    points: np.ndarray,
    velocities: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Remove normal velocity on vertices constrained to slide on a sphere."""

    pts = np.asarray(points, dtype=float)
    vel = np.asarray(velocities, dtype=float).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return vel
    center = np.asarray([0.0, 0.0, float(sphere_tip_z_m) + float(sphere_radius_m)], dtype=float)
    normal = pts[idx] - center[None, :]
    norm = np.linalg.norm(normal, axis=1)
    valid = norm > 1.0e-30
    normal[valid] /= norm[valid, None]
    normal[~valid] = 0.0
    normal_velocity = np.sum(vel[idx] * normal, axis=1)
    vel[idx] -= normal_velocity[:, None] * normal
    return vel


def boundary_faces_from_tets(tets: np.ndarray) -> np.ndarray:
    """Return triangular boundary faces that belong to exactly one tetrahedron."""

    face_map: dict[tuple[int, int, int], int] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for tet in np.asarray(tets, dtype=int):
        a, b, c, d = [int(v) for v in tet]
        for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            key = tuple(sorted(face))
            face_map[key] = key
            counts[key] = counts.get(key, 0) + 1
    return np.asarray([face for face, count in counts.items() if count == 1], dtype=int)


def connected_components_from_tets(tets: np.ndarray, n_vertices: int | None = None) -> np.ndarray:
    """Label vertex connectivity components induced by tetrahedra."""

    tet_arr = np.asarray(tets, dtype=int)
    if n_vertices is None:
        n_vertices = int(tet_arr.max()) + 1 if tet_arr.size else 0
    parent = np.arange(int(n_vertices), dtype=int)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return int(a)

    def union(a: int, b: int) -> None:
        ra = find(int(a))
        rb = find(int(b))
        if ra != rb:
            parent[rb] = ra

    for tet in tet_arr:
        a = int(tet[0])
        for vertex in tet[1:]:
            union(a, int(vertex))
    roots = np.asarray([find(i) for i in range(int(n_vertices))], dtype=int)
    unique = {root: idx for idx, root in enumerate(np.unique(roots))}
    return np.asarray([unique[root] for root in roots], dtype=int)


def mesh_quality(points: np.ndarray, tets: np.ndarray) -> dict[str, float]:
    """Return basic tetra quality and volume diagnostics."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    volumes = tet_cell_volumes(pts, tet_arr)
    if tet_arr.size == 0:
        return {
            "tet_count": 0.0,
            "volume_m3": 0.0,
            "min_volume_m3": 0.0,
            "negative_volume_count": 0.0,
            "min_edge_m": 0.0,
            "max_edge_m": 0.0,
        }
    tet_pts = pts[tet_arr]
    raw_arr = np.einsum(
        "ij,ij->i",
        tet_pts[:, 1] - tet_pts[:, 0],
        np.cross(tet_pts[:, 2] - tet_pts[:, 0], tet_pts[:, 3] - tet_pts[:, 0]),
    ) / 6.0
    edge_pairs = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), dtype=int)
    edge_vec = tet_pts[:, edge_pairs[:, 1], :] - tet_pts[:, edge_pairs[:, 0], :]
    edge_arr = np.linalg.norm(edge_vec.reshape(-1, 3), axis=1)
    return {
        "tet_count": float(tet_arr.shape[0]),
        "volume_m3": float(np.sum(volumes)),
        "min_volume_m3": float(np.min(volumes)),
        "negative_volume_count": float(np.sum(raw_arr < 0.0)),
        "min_edge_m": float(np.min(edge_arr)) if edge_arr.size else 0.0,
        "max_edge_m": float(np.max(edge_arr)) if edge_arr.size else 0.0,
    }


# Exact native Blend policy
"""Shared dimensionless explicit/implicit force-integration policy.

The weights change time-discrete viscous/capillary terms, never physical mass.
This is a kick-drift IMEX family, not the phase-space theta/midpoint method.
The adapter must supply and disclose its actual rate estimates or bounds.
"""

import math

METHOD_ID = "imex-kick-drift-quartic-stiffness-v1"
GEOMETRY_BLEND_METHOD_ID = "imex-kick-drift-quartic-local-geometry-v1"


def choose_blend(dt_s, capillary_frequency_s_inv, viscous_rate_s_inv,
                 mode="adaptive", fixed_weight=None):
    """Return one frozen-for-the-step blend and its complete scalar ledger.

    s=hypot(h*Omega_gamma,h*Lambda_mu); b=s**4/(1+s**4).
    theta_mu=beta_gamma=b. No geometry/velocity/experimental data enter here.
    Explicit/implicit/fixed modes are numerical controls of the same family.
    """
    h, omega, rate = map(float, (dt_s, capillary_frequency_s_inv, viscous_rate_s_inv))
    if not math.isfinite(h) or h <= 0:
        raise ValueError("dt_s must be finite and strictly positive")
    if any(not math.isfinite(v) or v < 0 for v in (omega, rate)):
        raise ValueError("Both supplied rates must be finite and nonnegative")
    z_gamma, z_mu = h * omega, h * rate
    s = math.hypot(z_gamma, z_mu)
    if s <= 1:
        q = s ** 4
        adaptive = q / (1 + q)
    else:
        q = (1 / s) ** 4
        adaptive = 1 / (1 + q)
    if mode == "adaptive":
        b = adaptive
    elif mode == "explicit":
        b = 0.0
    elif mode == "implicit":
        b = 1.0
    elif mode == "fixed":
        if fixed_weight is None:
            raise ValueError("fixed mode requires fixed_weight")
        b = float(fixed_weight)
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("fixed_weight must be finite and in [0,1]")
    else:
        raise ValueError("mode must be adaptive, explicit, implicit or fixed")
    return dict(
        blend_method_id=METHOD_ID,
        blend_mode=mode,
        blend_dt_s=h,
        blend_capillary_frequency_s_inv=omega,
        blend_viscous_rate_s_inv=rate,
        blend_capillary_ratio=z_gamma,
        blend_viscous_ratio=z_mu,
        blend_stiffness_ratio=s,
        blend_adaptive_weight=adaptive,
        blend_weight=b,
        blend_theta_mu=b,
        blend_beta_gamma=b,
        blend_changes_physical_inertia=False,
        blend_is_midpoint_method=False,
    )


def choose_geometry_blend(
    dt_s, *, characteristic_length_m, density_kg_m3, viscosity_pa_s,
    surface_tension_n_m, mode="adaptive", fixed_weight=None,
):
    """Choose separate viscous and capillary weights from a physical length.

    The caller supplies the size of the capillary-driven region, such as the
    drop radius, the tube radius, or the current bridge contact radius.
    """
    length, density, viscosity, tension = map(
        float, (characteristic_length_m, density_kg_m3, viscosity_pa_s, surface_tension_n_m)
    )
    if not math.isfinite(length) or length <= 0:
        raise ValueError("characteristic_length_m must be finite and strictly positive")
    if not math.isfinite(density) or density <= 0:
        raise ValueError("density_kg_m3 must be finite and strictly positive")
    if any(not math.isfinite(value) or value < 0 for value in (viscosity, tension)):
        raise ValueError("Viscosity and surface tension must be finite and nonnegative")

    viscous_rate = viscosity / (density * length**2)
    capillary_frequency = math.sqrt(tension / (density * length**3))
    viscous = choose_blend(dt_s, 0.0, viscous_rate, mode, fixed_weight)
    capillary = choose_blend(dt_s, capillary_frequency, 0.0, mode, fixed_weight)
    return dict(
        blend_method_id=GEOMETRY_BLEND_METHOD_ID,
        blend_mode=mode,
        blend_dt_s=float(dt_s),
        blend_characteristic_length_m=length,
        blend_viscous_rate_s_inv=viscous_rate,
        blend_capillary_frequency_s_inv=capillary_frequency,
        blend_viscous_ratio=viscous["blend_viscous_ratio"],
        blend_capillary_ratio=capillary["blend_capillary_ratio"],
        blend_theta_mu=viscous["blend_weight"],
        blend_beta_gamma=capillary["blend_weight"],
    )


class ViscousBlendHistory:
    """Delay viscosity-weight decreases until three clean steps have passed.

    Evaluate each trial without mutating the history. The caller commits only
    a step that passed its physical and geometry checks, or records rejection.
    """

    clean_steps_required = 3

    def __init__(self):
        self.last_accepted_weight = None
        self.lower_requests = 0
        self.retrying = False

    def choose(self, geometry_weight, dt_s, viscous_rate_bound_s_inv):
        ratio = dt_s * viscous_rate_bound_s_inv
        # The pure viscous amplification stays nonnegative when
        # 1 - (1 - theta_mu) * dt * lambda >= 0 for every viscous mode.
        floor = 1.0 - 1.0 / ratio if ratio > 1.0 else 0.0
        target = max(geometry_weight, floor)
        previous = self.last_accepted_weight
        hold = (previous is not None and target < previous
                and (self.retrying or self.lower_requests < self.clean_steps_required))
        return dict(
            blend_theta_mu=previous if hold else target,
            blend_viscous_geometry_weight=geometry_weight,
            blend_viscous_weight_floor=floor,
            blend_viscous_weight_target=target,
            blend_viscous_last_accepted_weight=-1.0 if previous is None else previous,
            blend_viscous_clean_steps_required=self.clean_steps_required,
            blend_viscous_lower_requests=self.lower_requests,
            blend_viscous_retrying=self.retrying,
            blend_viscous_weight_held=hold,
        )

    def accept(self, decision):
        weight = decision["blend_theta_mu"]
        if decision["blend_viscous_weight_held"] and not self.retrying:
            self.lower_requests += 1
        else:
            self.lower_requests = 0
        self.last_accepted_weight = weight
        self.retrying = False

    def reject(self):
        self.lower_requests = 0
        self.retrying = True


def oscillator_amplification(dt_s, omega_s_inv, viscous_rate_s_inv, weight):
    """Exact 2x2 amplification for q''+lambda*q'+omega**2*q=0.

    State is (q,u). Frozen capillary linearization and viscous weight both b.
    These scalar checks are not a moving-mesh PDE stability theorem.
    """
    h, omega, rate, b = map(float, (dt_s, omega_s_inv, viscous_rate_s_inv, weight))
    denominator = 1 + b * h * rate + b * (h * omega) ** 2
    uq = -h * omega ** 2 / denominator
    uu = (1 - (1 - b) * h * rate) / denominator
    return ((1 + h * uq, h * uu), (uq, uu))


# Complete native acceleration/pressure time kernel
"""Direct implicit acceleration/pressure formulation of the sealed PR35 solve.

The operator assembly is copied from the preserved mesh_dynamics function;
all primitive operators are imported unchanged from the sealed library.
Substitute q_new=q_old+dt*a in the full constrained mixed system, solve a
and pressure, then use that solved a to form the velocity used in transport.
Cached Cox force updates and sensitivities solve acceleration increments too.
"""
import numpy as np
from scipy import linalg as dense_linalg
from scipy import sparse
from scipy.sparse import linalg as spla


def _consistent_p1_capillary_bound(scalar_mass, extra_stiffness, dt, lumped_bound):
    # A P1 tetrahedron's consistent mass is bounded below by one fifth of
    # its row-sum lumped mass. Use the tighter fixed-grid bound if the scalar
    # Cartesian blocks certify c*M-K as positive definite at that bound.
    bound = 5.0*lumped_bound
    ceiling = np.nextafter(4.0, 0.0)/(dt*dt)
    if bound <= ceiling:
        return bound
    scalar_extra = extra_stiffness[::3, ::3]
    if (scalar_extra - scalar_extra.T).nnz or (
            extra_stiffness - sparse.kron(scalar_extra, sparse.eye(3), format="csr")).nnz:
        return bound
    test = scalar_mass - scalar_extra/(dt*ceiling)
    try:
        dense_linalg.cholesky(test.toarray(), lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return bound
    return ceiling


def project_consistent_mass_history(mass, transform, old_velocity):
    """Return T.T M T and the coefficients of the M-orthogonal projection."""
    weighted_basis = mass @ transform
    reduced_mass = (transform.T @ weighted_basis).tocsc()
    reduced_rhs = np.asarray(weighted_basis.T @ old_velocity).ravel()
    coefficients = spla.splu(reduced_mass).solve(reduced_rhs) if reduced_mass.shape[0] else reduced_rhs
    return reduced_mass, coefficients


def implicit_tetra_stokes_acceleration_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    inertia_weight: float = 1.0,
    continuity_source_m3_s: np.ndarray | None = None,
    continuity_velocity_coupling: sparse.spmatrix | None = None,
    mini_bubble_consistent_momentum: bool = False,
    mini_bubble_body_force_density_n_m3: np.ndarray | None = None,
    mini_bubble_previous_velocity_m_s: np.ndarray | None = None,
    constrained_vertices: np.ndarray | None = None,
    prescribed_vertex_velocities_m_s: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    linear_velocity_constraints: sparse.spmatrix | None = None,
    linear_velocity_constraint_rhs_m_s: np.ndarray | None = None,
    pressure_stabilization_coefficient: float = 1.0 / 12.0,
    pressure_stabilization_method: str = "mini",
    pressure_relative_regularization: float = 1.0e-10,
    rtol: float = 1.0e-8,
    maxiter: int = 500,
    symmetric_equilibration_steps: int = 0,
    linear_system_cache: dict | None = None,
    case_pressure_continuity_model: object | None = None,
    linear_residual_refinement_steps: int = 0,
    blend_mode: str | None = None,
    blend_fixed_weight: float | None = None,
    blend_density_kg_m3: float | None = None,
    blend_characteristic_length_m: float | None = None,
    blend_surface_tension_n_m: float | None = None,
    blend_viscous_history: ViscousBlendHistory | None = None,
    physical_velocity_operator_n_s_m: sparse.spmatrix | None = None,
    mixed_factor_factory=None,
    consistent_p1_mass_kg: sparse.spmatrix | None = None,
    gravity_force_density_n_m3: np.ndarray | None = None,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Solve acceleration and pressure in the original constrained PR35 system.

    Equation names in the active thin-film bridge path:
      u_n: incoming nodal history; u_n_projected_reduced: projected old history;
      M_reduced_diag: diagonal of T.T*M*T; K_mu: Cauchy stiffness;
      theta_mu weights Cauchy viscosity; beta weights the capillary correction;
      additional_stiffness_n_s_m=dt*K_gamma before applying beta;
      a_reduced: solved acceleration coordinates; a: Cartesian acceleration;
      pi_reduced: reduced pressure; p=Q*pi_reduced+pressure_offset;
      u_n1_reduced, u_n1_vec: new velocity. F_external is the assembled
      external RHS, not the full sum including pressure/Cauchy/Fnum.
    Public arguments, cache keys and saved-field names remain compatible.

    With H=M/dt+theta_mu*K_mu+beta*dt*K_gamma,
    substitute u_n1=u_n_projected+dt*a:
      [dt*H, G.T; dt*C, P] [a,p] = [f-H*q_old, s-C*q_old].
    The solved a actually constructs returned velocity. Frozen geometry, raw
    physical forces, MINI, the fitted case film model, and constraints are
    inherited. q_old is projected into the current constrained force space;
    that history projection is recorded separately.  An optional frozen nodal
    physical_velocity_operator_n_s_m contributes -A_phys*u_new.  It is fully
    implicit, is not multiplied by the Blend weight, and is kept separate
    from the numerical capillary matrix and Newtonian Cauchy force.
    Nodal P1 momentum can use the assembled scalar consistent mass expanded
    in each Cartesian component. With a constrained basis, the inertia is
    T.T M T and the old velocity is projected in the M inner product.
    masses_kg holds the row sums and sets the pressure regularization scale.

    When the applied nodal forces include uniform gravity, supply its vector
    force density rho*g in gravity_force_density_n_m3. With the convention
    F_p = -B.T @ p, p_h = -rho*g dot x. Pressure-only stabilization acts on
    p - p_h. The pressure force and pressure pin still use the full p.
    """

    points_arr = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    u_n = np.asarray(velocities_m_s, dtype=float)
    F_external = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if u_n.shape != points_arr.shape or F_external.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (len(points_arr),):
        raise ValueError("masses_kg must have one entry per vertex.")

    dt = max(float(dt_s), 1.0e-30)
    inertia = max(float(inertia_weight), 0.0)
    constrained = constrained_dof_mask(len(points_arr), constrained_vertices)
    M_over_dt_diag = np.repeat(inertia * np.maximum(masses, 0.0) / dt, 3)
    consistent_mass = None
    consistent_mass_full = None
    consistent_mass_over_dt = None
    if consistent_p1_mass_kg is not None:
        if mini_bubble_consistent_momentum or linear_velocity_constraints is not None:
            raise ValueError("Consistent P1 mass requires a nodal constraint basis without multiplier rows")
        consistent_mass = sparse.csr_matrix(consistent_p1_mass_kg)
        if (consistent_mass.shape != (len(points_arr), len(points_arr))
                or np.iscomplexobj(consistent_mass.data) or not np.isfinite(consistent_mass.data).all()
                or (consistent_mass - consistent_mass.T).nnz
                or not np.allclose(np.asarray(consistent_mass.sum(axis=1)).ravel(), masses, rtol=2e-13, atol=0.0)):
            raise ValueError("The consistent P1 mass must be symmetric with the supplied nodal row sums")
        consistent_mass_full = sparse.kron(consistent_mass, sparse.eye(3), format="csr")
        consistent_mass_over_dt = consistent_mass_full * (inertia/dt)
    viscosity_scalar = float(
        np.asarray(viscosity_pa_s, dtype=float).reshape(-1)[0]
    )
    assembly_cache = (
        linear_system_cache.setdefault("operator_assembly", {})
        if linear_system_cache is not None
        else None
    )
    assembly_key = (
        int(points_arr.__array_interface__["data"][0]),
        points_arr.shape,
        int(tet_arr.__array_interface__["data"][0]),
        tet_arr.shape,
        float(viscosity_scalar),
        str(viscous_form),
        float(dt),
        float(inertia),
        str(pressure_stabilization_method).lower(),
        float(pressure_stabilization_coefficient),
        bool(mini_bubble_consistent_momentum),
    )
    reuse_assembly = bool(
        assembly_cache is not None
        and assembly_cache.get("key") == assembly_key
    )
    if reuse_assembly:
        K_mu = assembly_cache["viscous_stiffness"]
    else:
        K_mu = tetra_viscous_stiffness_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s,
            viscous_form=viscous_form,
        )
    stabilization_method = str(pressure_stabilization_method).lower()
    blend_decision = None
    theta_mu = beta = 1.0
    if blend_mode is not None:
        if mini_bubble_consistent_momentum:
            raise ValueError("Blend requires P1 momentum without transient MINI bubble momentum")
        if not enforce_exact_axisymmetry and stabilization_method == "mini":
            raise ValueError("Cartesian Blend requires non-MINI pressure stabilization")
        if np.any(masses <= 0):
            raise ValueError("Blend rate bound requires positive declared nodal masses")
        inverse_sqrt_mass = 1.0 / np.sqrt(np.repeat(masses, 3))
        viscous_bound = float(np.max(inverse_sqrt_mass * (abs(K_mu) @ inverse_sqrt_mass), initial=0.))
        raw_extra = (sparse.csr_matrix(additional_stiffness_n_s_m)
                     if additional_stiffness_n_s_m is not None else sparse.csr_matrix(K_mu.shape))
        omega_squared_bound = float(np.max(inverse_sqrt_mass * (abs(raw_extra) @ inverse_sqrt_mass) / dt, initial=0.))
        if consistent_mass is not None:
            viscous_bound *= 5.0
            if enforce_exact_axisymmetry or np.any(constrained):
                # The full-space row-sum bound remains valid under restriction.
                omega_squared_bound *= 5.0
            else:
                omega_squared_bound = _consistent_p1_capillary_bound(consistent_mass, raw_extra, dt, omega_squared_bound)
        blend_decision = choose_blend(dt, np.sqrt(omega_squared_bound), viscous_bound,
                                     mode=blend_mode, fixed_weight=blend_fixed_weight)
        blend_decision.update(blend_rate_scope="Symmetric full-space absolute-row-sum spectral bounds for actual M^-1/2*K_C*M^-1/2 and M^-1/2*K_gamma*M^-1/2; bounds constrained Rayleigh spaces, not a full nonlinear Cox/film stability theorem",
                              blend_capillary_omega_squared_bound_s_inv2=omega_squared_bound,
                              blend_actual_nodal_mass_min_kg=float(np.min(masses)),
                              omega_T=float(blend_decision["blend_weight"]))
        if consistent_mass is not None:
            blend_decision["blend_rate_scope"] = (
                "Consistent P1 mass bounds using the lumped mass comparison and, for Cartesian "
                "capillary stiffness, a positive-definiteness check at the fixed-grid ceiling")
        if blend_characteristic_length_m is not None:
            if blend_density_kg_m3 is None or blend_surface_tension_n_m is None:
                raise ValueError("Geometry Blend requires density and surface tension")
            if not np.all(np.asarray(viscosity_pa_s) == viscosity_scalar):
                raise ValueError("Geometry Blend requires a single fluid viscosity")
            geometry = choose_geometry_blend(
                dt, characteristic_length_m=blend_characteristic_length_m,
                density_kg_m3=blend_density_kg_m3, viscosity_pa_s=viscosity_scalar,
                surface_tension_n_m=blend_surface_tension_n_m,
                mode=blend_mode, fixed_weight=blend_fixed_weight,
            )
            # Preserve the original omega_T and stiffness rates for Cox.
            # Only the viscosity stage and numerical capillary force change.
            blend_decision.update(
                blend_cox_policy_method_id=blend_decision["blend_method_id"],
                blend_method_id=geometry["blend_method_id"],
                blend_characteristic_length_m=geometry["blend_characteristic_length_m"],
                blend_geometry_viscous_rate_s_inv=geometry["blend_viscous_rate_s_inv"],
                blend_geometry_capillary_frequency_s_inv=geometry["blend_capillary_frequency_s_inv"],
                blend_geometry_viscous_ratio=geometry["blend_viscous_ratio"],
                blend_geometry_capillary_ratio=geometry["blend_capillary_ratio"],
                blend_theta_mu=geometry["blend_theta_mu"],
                blend_beta_gamma=geometry["blend_beta_gamma"],
            )
            if blend_mode == "adaptive":
                # Capillary-only oscillator floor using the assembled frozen
                # stabilization stiffness as a proxy for restoring stiffness.
                # The test gives no credit for viscosity.
                z_gamma_squared = (dt * dt) * omega_squared_bound
                capillary_floor = (0.5 - 2.0 / z_gamma_squared
                                   if z_gamma_squared > 4.0 else 0.0)
                capillary_target = geometry["blend_beta_gamma"]
                blend_decision.update(
                    blend_capillary_geometry_weight=capillary_target,
                    blend_capillary_stability_floor=capillary_floor,
                    blend_capillary_floor_ratio_squared=z_gamma_squared,
                    blend_beta_gamma=max(capillary_target, capillary_floor),
                )
                if blend_viscous_history is not None:
                    blend_decision.update(blend_viscous_history.choose(
                        geometry["blend_theta_mu"], dt, viscous_bound))
        if blend_density_kg_m3 is not None:
            raw_tet_edges = points_arr[tet_arr[:, 1:]] - points_arr[tet_arr[:, :1]]
            raw_tet_volume = abs(np.linalg.det(raw_tet_edges)) / 6.0
            raw_mass = np.bincount(tet_arr.ravel(), weights=np.repeat(
                float(blend_density_kg_m3) * raw_tet_volume / 4.0, 4), minlength=len(points_arr))
            blend_decision.update(blend_raw_physical_nodal_mass_min_kg=float(np.min(raw_mass)),
                blend_preserved_nodal_mass_floor_kg=1e-18,
                blend_nodes_raised_by_mass_floor_count=int(np.count_nonzero((raw_mass < 1e-18) & (masses >= 1e-18))),
                blend_total_mass_added_by_floor_kg=float(np.sum(np.maximum(1e-18-raw_mass, 0.))))
        theta_mu = float(blend_decision["blend_theta_mu"])
        beta = float(blend_decision["blend_beta_gamma"])
        if linear_system_cache is not None:
            linear_system_cache["blend_policy_decision"] = dict(blend_decision)
    # Keep the original arithmetic path at b=1 for endpoint reproduction.
    implicit_viscous = K_mu if theta_mu == 1.0 else theta_mu * K_mu
    inertia_over_dt = (sparse.diags(M_over_dt_diag, format="csr") if consistent_mass_over_dt is None
                       else consistent_mass_over_dt)
    momentum = implicit_viscous + inertia_over_dt
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if beta != 1.0:
            extra = beta * extra
        if extra.shape != momentum.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        momentum = momentum + extra

    physical_velocity_operator = None
    if physical_velocity_operator_n_s_m is not None:
        physical_velocity_operator = sparse.csr_matrix(
            physical_velocity_operator_n_s_m, copy=True
        )
        if physical_velocity_operator.shape != momentum.shape:
            raise ValueError(
                "physical_velocity_operator_n_s_m must have shape "
                "(3*n_vertices, 3*n_vertices)."
            )
        if np.iscomplexobj(physical_velocity_operator.data):
            raise ValueError("physical_velocity_operator_n_s_m must be real")
        physical_velocity_operator = physical_velocity_operator.astype(float, copy=False)
        if not np.all(np.isfinite(physical_velocity_operator.data)):
            raise ValueError("physical_velocity_operator_n_s_m must be finite")
        # This operator is physical velocity-dependent transport/load, not
        # capillary stabilization.  The acceleration substitution below
        # supplies both h*A_phys*a and the matching -A_phys*u_old term.
        momentum = momentum + physical_velocity_operator

    if bool(mini_bubble_consistent_momentum) and stabilization_method != "mini":
        raise ValueError(
            "mini_bubble_consistent_momentum requires MINI stabilization"
        )
    if (
        not bool(mini_bubble_consistent_momentum)
        and (
            mini_bubble_body_force_density_n_m3 is not None
            or mini_bubble_previous_velocity_m_s is not None
        )
    ):
        raise ValueError(
            "MINI bubble body/history data require "
            "mini_bubble_consistent_momentum=True"
        )

    prescribed_velocity = np.zeros_like(points_arr)
    if prescribed_vertex_velocities_m_s is not None:
        prescribed_velocity = np.asarray(
            prescribed_vertex_velocities_m_s, dtype=float
        ).copy()
        if prescribed_velocity.shape != points_arr.shape:
            raise ValueError(
                "prescribed_vertex_velocities_m_s must match points"
            )
        if np.any((prescribed_velocity.ravel() != 0.0) & ~constrained):
            raise ValueError(
                "nonzero prescribed velocity requires a constrained component"
            )
    prescribed_vector = prescribed_velocity.reshape(-1)
    free = ~constrained
    divergence = (
        assembly_cache["divergence"]
        if reuse_assembly
        else tet_vertex_divergence_matrix(points_arr, tet_arr)
    )
    continuity_source = (
        np.zeros(len(points_arr), dtype=float)
        if continuity_source_m3_s is None
        else np.asarray(continuity_source_m3_s, dtype=float)
    )
    if continuity_source.shape != (len(points_arr),):
        raise ValueError(
            "continuity_source_m3_s must have one value per pressure vertex"
        )
    mini_momentum_data = None
    cached_stabilization = (
        assembly_cache.get("stabilization")
        if reuse_assembly
        else None
    )
    cached_density = (
        assembly_cache.get("density")
        if reuse_assembly
        else None
    )
    if cached_stabilization is not None:
        stabilization = cached_stabilization
        density = float(cached_density)
    elif stabilization_method == "mini":
        valid_tet, tet_volume, _tet_gradient = _tet_shape_gradients(
            points_arr, tet_arr
        )
        liquid_volume = float(np.sum(tet_volume[valid_tet]))
        density = float(np.sum(masses)) / max(liquid_volume, 1.0e-300)
        stabilization = tetra_mini_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
    else:
        stabilization = tetra_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            coefficient=float(pressure_stabilization_coefficient),
        )
        density = 0.0
    if assembly_cache is not None and not reuse_assembly:
        assembly_cache.clear()
        assembly_cache.update(
            {
                "key": assembly_key,
                "viscous_stiffness": K_mu,
                "divergence": divergence,
                "stabilization": stabilization,
                "density": float(density),
            }
        )
        linear_system_cache["operator_assembly_builds"] = int(
            linear_system_cache.get("operator_assembly_builds", 0)
        ) + 1
    elif reuse_assembly and linear_system_cache is not None:
        linear_system_cache["operator_assembly_reuses"] = int(
            linear_system_cache.get("operator_assembly_reuses", 0)
        ) + 1
    history_momentum = (M_over_dt_diag * u_n.reshape(-1) if consistent_mass_over_dt is None
                        else consistent_mass_over_dt @ u_n.reshape(-1))
    full_momentum_rhs = history_momentum + F_external.reshape(-1)
    bubble_continuity_rhs = np.zeros(len(points_arr), dtype=float)
    hydrostatic_pressure = None
    if gravity_force_density_n_m3 is not None:
        rho_g = np.asarray(gravity_force_density_n_m3, dtype=float)
        if rho_g.shape != (3,) or not np.isfinite(rho_g).all():
            raise ValueError("gravity_force_density_n_m3 must be a finite 3-vector")
        if np.any(rho_g):
            if mini_bubble_consistent_momentum or case_pressure_continuity_model is not None:
                raise ValueError("Use the body's own load or offset in the full bubble or film model")
            # Bu - (S + eps I)p = -S p_h. Recompute the load on this
            # geometry even when the matrix is cached. The pressure pin
            # is separate from S. Gravity is already in F_external.
            hydrostatic_pressure = -(points_arr @ rho_g)
            bubble_continuity_rhs = -np.asarray(stabilization @ hydrostatic_pressure).ravel()
    if bool(mini_bubble_consistent_momentum):
        mini_momentum_data = _mini_bubble_momentum_data(
            points_arr,
            tet_arr,
            previous_vertex_velocity_m_s=u_n,
            previous_bubble_velocity_m_s=mini_bubble_previous_velocity_m_s,
            body_force_density_n_m3=mini_bubble_body_force_density_n_m3,
            viscosity_pa_s=viscosity_scalar,
            inertia_density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
        (
            momentum,
            divergence,
            full_momentum_rhs,
            bubble_continuity_rhs,
        ) = _apply_exact_mini_bubble_condensation(
            momentum,
            divergence,
            full_momentum_rhs,
            mini_momentum_data,
        )
    pressure_offset = np.zeros(len(points_arr), dtype=float)
    continuity_stabilization = stabilization
    T = None
    Q = None
    if case_pressure_continuity_model is not None:
        if (not bool(enforce_exact_axisymmetry)
                or stabilization_method != "mini"
                or mini_bubble_consistent_momentum):
            raise ValueError("Case thin-film reduction requires axisymmetric P1/MINI without bubble momentum condensation")
        T, Q, _ring = _exact_axisymmetric_transforms(
            points_arr, constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            tolerance_m=float(axisymmetry_tolerance_m),
        )
        Q, pressure_offset, film_gradient, film_stabilization = (
            case_pressure_continuity_model.prepare(
                points=points_arr, tets=tet_arr,
                pressure_transform=Q,
                viscosity_pa_s=viscosity_scalar,
                inertia_density_kg_m3=inertia * density,
                dt_s=dt, viscous_form=viscous_form,
            )
        )
        # Conservative case RHS: replace the film's condensed radial flux,
        # rather than adding a Reynolds flux to the existing FEM flux.
        continuity_stabilization = (stabilization - film_stabilization).tocsr()
        continuity_operator = (divergence + film_gradient).tocsr()
    else:
        continuity_operator = divergence
    if continuity_velocity_coupling is not None:
        velocity_coupling = sparse.csr_matrix(
            continuity_velocity_coupling
        )
        if velocity_coupling.shape != divergence.shape:
            raise ValueError(
                "continuity_velocity_coupling must have shape "
                "(n_pressure_vertices, 3*n_vertices)"
            )
        continuity_operator = (continuity_operator - velocity_coupling).tocsr()
    blend_projected_old_vec = None
    blend_explicit_viscous_force_vec = np.zeros(3 * len(points_arr))
    consistent_reduced_mass = None
    consistent_old_reduced = None
    consistent_projected_old = None
    if consistent_mass_full is not None and (enforce_exact_axisymmetry or np.any(constrained)):
        if enforce_exact_axisymmetry:
            if T is None:
                T, Q, _ring = _exact_axisymmetric_transforms(
                    points_arr, constrained, tangent_vertex_directions=tangent_vertex_directions,
                    tolerance_m=float(axisymmetry_tolerance_m))
            basis = T
        else:
            ids = np.flatnonzero(free)
            basis = sparse.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))),
                                      shape=(points_arr.size, len(ids)))
        consistent_reduced_mass, consistent_old_reduced = project_consistent_mass_history(
            consistent_mass_full, basis, u_n.ravel()-prescribed_vector)
        consistent_projected_old = prescribed_vector + np.asarray(basis @ consistent_old_reduced).ravel()
    if theta_mu != 1.0:
        if consistent_projected_old is not None:
            blend_projected_old_vec = consistent_projected_old
        elif enforce_exact_axisymmetry:
            if T is None:
                T, Q, _ring = _exact_axisymmetric_transforms(
                    points_arr, constrained, tangent_vertex_directions=tangent_vertex_directions,
                    tolerance_m=float(axisymmetry_tolerance_m))
            blend_generalized_mass = np.asarray(T.power(2).T @ np.repeat(masses, 3)).ravel()
            blend_old_reduced = np.asarray(T.T @ (np.repeat(masses, 3) * u_n.ravel())).ravel() / blend_generalized_mass
            blend_projected_old_vec = prescribed_vector + np.asarray(T @ blend_old_reduced).ravel()
        else:
            blend_projected_old_vec = prescribed_vector.copy()
            blend_projected_old_vec[free] = u_n.ravel()[free]
        blend_explicit_viscous_force_vec = -(1.0 - theta_mu) * np.asarray(K_mu @ blend_projected_old_vec).ravel()
        full_momentum_rhs = full_momentum_rhs + blend_explicit_viscous_force_vec
    divergence_free = divergence[:, free].tocsr()
    continuity_free = continuity_operator[:, free].tocsr()
    pressure_scale_diagonal = momentum.diagonal()
    if consistent_mass_over_dt is not None:
        pressure_scale_diagonal += M_over_dt_diag - consistent_mass_over_dt.diagonal()
    schur_scale = continuity_free @ sparse.diags(
        1.0 / np.maximum(np.abs(pressure_scale_diagonal[free]), 1.0e-300),
        format="csr",
    ) @ divergence_free.T
    pressure_scale = (
        float(np.mean(np.abs((schur_scale + stabilization).diagonal())))
        if stabilization.shape[0]
        else 0.0
    )
    pressure_regularization = max(
        float(pressure_relative_regularization) * max(pressure_scale, 1.0e-30),
        1.0e-30,
    )
    pressure_block = -(
        continuity_stabilization
        + pressure_regularization
        * sparse.eye(stabilization.shape[0], format="csr")
    )
    # Eliminate the nonhomogeneous Dirichlet trace u=g from both mixed
    # equations.  Omitting either term makes the pressure solve compensate a
    # boundary motion that is absent from its algebraic continuity equation:
    #
    #   A_ff u_f + B_f.T p = f_f - A_fc g_c
    #   B_f u_f - S p     =       - B_c g_c.
    momentum_rhs = (
        full_momentum_rhs
        - np.asarray(divergence.T @ pressure_offset).ravel()
        - np.asarray(momentum @ prescribed_vector).ravel()
    )[free]
    continuity_rhs = (
        bubble_continuity_rhs
        + continuity_source
        - np.asarray(pressure_block @ pressure_offset).ravel()
        - np.asarray(
            continuity_operator @ prescribed_vector, dtype=float
        ).ravel()
    )
    constraint_free = None
    constraint_rhs = np.empty(0, dtype=float)
    if linear_velocity_constraints is not None:
        constraint = sparse.csr_matrix(linear_velocity_constraints)
        if constraint.shape[1] != 3 * len(points_arr):
            raise ValueError(
                "linear_velocity_constraints must have 3*n_vertices columns"
            )
        supplied_rhs = np.asarray(
            linear_velocity_constraint_rhs_m_s, dtype=float
        ).reshape(-1)
        if supplied_rhs.shape != (constraint.shape[0],):
            raise ValueError(
                "linear_velocity_constraint_rhs_m_s must match constraint rows"
            )
        constraint_rhs = supplied_rhs - np.asarray(
            constraint @ prescribed_vector, dtype=float
        ).ravel()
        constraint_free = constraint[:, free].tocsr()
    if bool(enforce_exact_axisymmetry):
        if T is None:
            T, Q, _ring = (
                _exact_axisymmetric_transforms(
                    points_arr,
                    constrained,
                    tangent_vertex_directions=tangent_vertex_directions,
                    tolerance_m=float(axisymmetry_tolerance_m),
                )
            )
        velocity_transform_free = T[free, :].tocsr()
        reduced_momentum = (
            velocity_transform_free.T
            @ momentum[free][:, free]
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_gradient = (
            Q.T
            @ divergence_free
            @ velocity_transform_free
        ).tocsr()
        reduced_continuity = (
            Q.T
            @ continuity_free
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_block = (
            Q.T @ pressure_block @ Q
        ).tocsr()
        if case_pressure_continuity_model is not None:
            reduced_pressure_block = (reduced_pressure_block
                                      - case_pressure_continuity_model.reynolds_laplacian).tocsr()
        reduced_constraint = (
            constraint_free @ velocity_transform_free
            if constraint_free is not None
            else None
        )
        if reduced_constraint is None:
            assembled_velocity_pressure_matrix = sparse.bmat(
                (
                    (reduced_momentum, reduced_pressure_gradient.T),
                    (reduced_continuity, reduced_pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (reduced_pressure_block.shape[0], reduced_constraint.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (reduced_constraint.shape[0], reduced_constraint.shape[0])
            )
            assembled_velocity_pressure_matrix = sparse.bmat(
                (
                    (
                        reduced_momentum,
                        reduced_pressure_gradient.T,
                        reduced_constraint.T,
                    ),
                    (reduced_continuity, reduced_pressure_block, zero_pc),
                    (reduced_constraint, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        reduced_momentum_rhs = np.asarray(
            velocity_transform_free.T @ momentum_rhs, dtype=float
        ).ravel()
        reduced_continuity_rhs = np.asarray(
            Q.T @ continuity_rhs, dtype=float
        ).ravel()
        assembled_velocity_pressure_rhs = np.concatenate(
            (reduced_momentum_rhs, reduced_continuity_rhs, constraint_rhs)
        )
        acceleration_unknowns = int(T.shape[1])
        pressure_unknowns = int(Q.shape[1])
    else:
        reduced_momentum = momentum[free][:, free].tocsr()
        if constraint_free is None:
            assembled_velocity_pressure_matrix = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T),
                    (continuity_free, pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (pressure_block.shape[0], constraint_free.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (constraint_free.shape[0], constraint_free.shape[0])
            )
            assembled_velocity_pressure_matrix = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T, constraint_free.T),
                    (continuity_free, pressure_block, zero_pc),
                    (constraint_free, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        assembled_velocity_pressure_rhs = np.concatenate((momentum_rhs, continuity_rhs, constraint_rhs))
        acceleration_unknowns = int(np.count_nonzero(free))
        pressure_unknowns = int(pressure_block.shape[0])

    # The primary mixed unknown is acceleration, never velocity.  Projection
    # of history into the current constraint space is explicit and recorded.
    # All PR33/PR35 operators above remain unchanged.
    mass_vector = np.repeat(masses, 3)
    if consistent_reduced_mass is not None:
        M_reduced_diag = consistent_reduced_mass.diagonal()
        u_n_projected_reduced = consistent_old_reduced
    elif bool(enforce_exact_axisymmetry):
        M_reduced_diag = np.asarray(T.power(2).T @ mass_vector).ravel()
        u_n_projected_reduced = np.asarray(T.T @ (mass_vector * u_n.ravel())).ravel() / M_reduced_diag
    else:
        M_reduced_diag = (mass_vector[free] if consistent_mass is None
                          else np.repeat(consistent_mass.diagonal(), 3)[free])
        u_n_projected_reduced = u_n.ravel()[free].copy()
    if linear_system_cache is not None and enforce_exact_axisymmetry:
        # Share the actual constraint basis and inertia with the contact law.
        # The lumped mass is diagonal in this orthogonal ring basis.
        linear_system_cache["contact_inertia"] = (
            T, consistent_reduced_mass if consistent_reduced_mass is not None else M_reduced_diag)
    if np.any(M_reduced_diag <= 0) or not np.all(np.isfinite(u_n_projected_reduced)):
        raise ValueError("Implicit acceleration requires positive generalized mass")
    if inertia != 1.0:
        raise ValueError("This acceleration case requires full physical inertia weight 1")
    old_velocity_background = np.zeros(assembled_velocity_pressure_matrix.shape[0])
    old_velocity_background[:acceleration_unknowns] = u_n_projected_reduced
    velocity_pressure_matrix = assembled_velocity_pressure_matrix
    velocity_pressure_rhs = assembled_velocity_pressure_rhs.copy()
    # Acceleration equation for the active thin-film bridge:
    # (M + theta_mu*dt*K_mu + beta*dt**2*K_gamma) @ a
    #   = F_Heron^n + F_g^n + F_Cox(ubar^n + omega_T*dt*a)
    #     - (K_mu + beta*dt*K_gamma) @ ubar^n - B.T @ p + R.
    # Here R is enforced by the constraint basis; the bridge has A_phys=0.
    # For a caller supplying A_phys, add dt*A_phys to the left matrix
    # and -A_phys @ ubar^n to the right-hand side.
    # Mixed equation: [dt*H, G.T; dt*C, P] @ [a_r; pi]
    #                  = [f-H*ubar_r; s-C*ubar_r],
    # with any supplied constraint-multiplier rows retained as well.
    # H = M/dt + theta_mu*K_mu + beta*dt*K_gamma + A_phys.
    # b_acceleration_pressure = b_velocity_pressure - A_velocity_pressure @ [ubar_r; 0].
    acceleration_pressure_rhs = assembled_velocity_pressure_rhs - np.asarray(velocity_pressure_matrix @ old_velocity_background).ravel()
    # A_acceleration_pressure = A_velocity_pressure @ diag(dt*I_a, I_pressure, I_constraints).
    column_scale = np.ones(assembled_velocity_pressure_matrix.shape[1])
    column_scale[:acceleration_unknowns] = dt
    acceleration_pressure_matrix = (velocity_pressure_matrix @ sparse.diags(column_scale)).tocsr()

    info = 0
    direct_factor = None
    solution_scaling = np.ones(acceleration_pressure_matrix.shape[0], dtype=float)
    factor_system = acceleration_pressure_matrix.tocsc()
    factor_rhs = np.asarray(acceleration_pressure_rhs, dtype=float).copy()
    for _ in range(max(int(symmetric_equilibration_steps), 0)):
        row_maximum = np.asarray(
            np.abs(factor_system).max(axis=1).toarray(),
            dtype=float,
        ).reshape(-1)
        diagonal_scaling = 1.0 / np.sqrt(
            np.maximum(row_maximum, 1.0e-300)
        )
        diagonal_scaling = np.clip(
            diagonal_scaling,
            1.0e-12,
            1.0e12,
        )
        scaling_matrix = sparse.diags(
            diagonal_scaling,
            format="csc",
        )
        factor_system = (
            scaling_matrix @ factor_system @ scaling_matrix
        ).tocsc()
        factor_rhs *= diagonal_scaling
        solution_scaling *= diagonal_scaling
    if acceleration_pressure_matrix.shape[0] <= 100000:
        if linear_system_cache is None:
            a_p_solution = solution_scaling * spla.spsolve(
                factor_system,
                factor_rhs,
            )
        else:
            system_csc = factor_system
            # A nonlinear PR37 solve can alternate between the unconstrained
            # and sphere-active-set matrices while changing only the RHS.
            # Retaining only the most recent LU factorization therefore
            # refactorized both matrices on every Cox iteration.  Keep a small
            # exact matrix cache; equality is still bitwise, so no factor is
            # ever reused for a changed operator.
            factor_caches = linear_system_cache.setdefault(
                "factorizations_cached", []
            )
            matching_factor = None
            for cached in factor_caches:
                cached_system = cached.get("system_csc")
                cached_factor = cached.get("factor")
                if (
                    cached_system is not None
                    and cached_factor is not None
                    and cached_system.shape == system_csc.shape
                    and np.array_equal(
                        cached_system.indptr, system_csc.indptr
                    )
                    and np.array_equal(
                        cached_system.indices, system_csc.indices
                    )
                    and np.array_equal(
                        cached_system.data, system_csc.data
                    )
                ):
                    matching_factor = cached_factor
                    break
            if matching_factor is not None:
                # y = [a_r; pi; constraint multipliers], A_ap @ y = b_ap.
                # With diagonal equilibration D: y = D @ solve(D @ A_ap @ D, D @ b_ap).
                a_p_solution = solution_scaling * matching_factor.solve(
                    factor_rhs
                )
                direct_factor = matching_factor
                linear_system_cache["hits"] = int(
                    linear_system_cache.get("hits", 0)
                ) + 1
            else:
                # Solve A_ap @ [a_r; pi; constraint multipliers] = b_ap.
                # The stored LU is of D @ A_ap @ D; recover y with the outer D.
                # Optional execution backend for the same equilibrated
                # matrix. It must expose solve(rhs), like a SuperLU factor.
                factor = (spla.splu(system_csc) if mixed_factor_factory is None else
                          mixed_factor_factory(system_csc, acceleration_unknowns))
                a_p_solution = solution_scaling * factor.solve(factor_rhs)
                direct_factor = factor
                factor_caches.append(
                    {
                        "system_csc": system_csc,
                        "factor": factor,
                    }
                )
                if len(factor_caches) > 16:
                    del factor_caches[0]
                linear_system_cache["factorizations"] = int(
                    linear_system_cache.get("factorizations", 0)
                ) + 1
    else:
        diagonal = np.maximum(np.abs(acceleration_pressure_matrix.diagonal()), 1.0e-30)
        if physical_velocity_operator is not None:
            # The optional physical operator may be nonsymmetric (raw ALE
            # and an incoming momentum donor are examples).  Keep MINRES
            # unchanged for every existing caller without that operator.
            a_p_solution, info = spla.gmres(
                acceleration_pressure_matrix,
                acceleration_pressure_rhs,
                M=sparse.diags(1.0 / diagonal, format="csr"),
                rtol=float(rtol),
                atol=0.0,
                maxiter=int(maxiter),
            )
        else:
            a_p_solution, info = spla.minres(
                acceleration_pressure_matrix,
                acceleration_pressure_rhs,
                M=sparse.diags(1.0 / diagonal, format="csr"),
                rtol=float(rtol),
                maxiter=int(maxiter),
            )
    if info != 0 or not np.all(np.isfinite(a_p_solution)):
        a_p_solution = spla.lsmr(
            acceleration_pressure_matrix,
            acceleration_pressure_rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )[0]
        info = -abs(int(info)) if int(info) != 0 else 0

    def refine_linear_solution(a_p_values, target_rhs):
        """Numerical residual correction with the same matrix and force RHS.

        Row equilibration balances pressure-continuity and momentum units;
        refinement never changes an operator, source, or prescribed motion.
        Defaults to zero steps for all historical PR33/PR35 callers.
        """
        result = np.asarray(a_p_values, dtype=float)
        if direct_factor is None:
            return result
        residual = np.asarray(target_rhs - acceleration_pressure_matrix @ result).ravel()
        score = float(np.max(np.abs(solution_scaling * residual)))
        for _ in range(max(int(linear_residual_refinement_steps), 0)):
            correction = solution_scaling * direct_factor.solve(solution_scaling * residual)
            candidate = result + correction
            trial_residual = np.asarray(target_rhs - acceleration_pressure_matrix @ candidate).ravel()
            trial_score = float(np.max(np.abs(solution_scaling * trial_residual)))
            if not np.all(np.isfinite(candidate)) or trial_score >= score:
                break
            result, residual, score = candidate, trial_residual, trial_score
        return result

    a_p_solution = refine_linear_solution(a_p_solution, acceleration_pressure_rhs)

    if linear_system_cache is not None and direct_factor is not None:
        constraint_count = int(
            0
            if linear_velocity_constraints is None
            else sparse.csr_matrix(linear_velocity_constraints).shape[0]
        )

        def build_velocity_increment_rhs(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            force_increment = np.zeros(3 * len(points_arr), dtype=float)
            if external_forces_increment_n is not None:
                supplied_force = np.asarray(
                    external_forces_increment_n,
                    dtype=float,
                )
                if supplied_force.shape != points_arr.shape:
                    raise ValueError(
                        "external_forces_increment_n must match points"
                    )
                force_increment = supplied_force.reshape(-1)
            source_increment = np.zeros(len(points_arr), dtype=float)
            if continuity_source_increment_m3_s is not None:
                source_increment = np.asarray(
                    continuity_source_increment_m3_s,
                    dtype=float,
                ).reshape(-1)
                if source_increment.shape != (len(points_arr),):
                    raise ValueError(
                        "continuity_source_increment_m3_s must have one "
                        "value per pressure vertex"
                    )
            constraint_increment = np.zeros(
                constraint_count,
                dtype=float,
            )
            if linear_velocity_constraint_rhs_increment_m_s is not None:
                constraint_increment = np.asarray(
                    linear_velocity_constraint_rhs_increment_m_s,
                    dtype=float,
                ).reshape(-1)
                if constraint_increment.shape != (constraint_count,):
                    raise ValueError(
                        "linear_velocity_constraint_rhs_increment_m_s "
                        "must match the active constraint rows"
                    )

            if bool(enforce_exact_axisymmetry):
                assert T is not None
                assert Q is not None
                increment_momentum_rhs = np.asarray(
                    velocity_transform_free.T
                    @ force_increment[free],
                    dtype=float,
                ).ravel()
                increment_continuity_rhs = np.asarray(
                    Q.T @ source_increment,
                    dtype=float,
                ).ravel()
            else:
                increment_momentum_rhs = force_increment[free]
                increment_continuity_rhs = source_increment
            return np.concatenate(
                (
                    increment_momentum_rhs,
                    increment_continuity_rhs,
                    constraint_increment,
                )
            )

        def velocity_from_increment_solution(
            delta_a_p_solution: np.ndarray,
        ) -> np.ndarray:
            delta_a_p_values = np.asarray(
                delta_a_p_solution,
                dtype=float,
            ).reshape(-1)
            if not np.all(np.isfinite(delta_a_p_values)):
                raise RuntimeError(
                    "cached PR35 RHS-increment solve is not finite"
                )
            delta_a = np.zeros(
                3 * len(points_arr),
                dtype=float,
            )
            if bool(enforce_exact_axisymmetry):
                delta_a = np.asarray(
                    T
                    @ delta_a_p_values[:acceleration_unknowns],
                    dtype=float,
                ).ravel()
            else:
                delta_a[free] = delta_a_p_values[
                    :acceleration_unknowns
                ]
            return (dt * delta_a).reshape(points_arr.shape)

        def solve_velocity_increment(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            """Apply the current exact LU to one physical RHS increment."""

            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=external_forces_increment_n,
                continuity_source_increment_m3_s=(
                    continuity_source_increment_m3_s
                ),
                linear_velocity_constraint_rhs_increment_m_s=(
                    linear_velocity_constraint_rhs_increment_m_s
                ),
            )
            delta_a_p_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            delta_a_p_solution = refine_linear_solution(delta_a_p_solution, increment_rhs)
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + 1
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return velocity_from_increment_solution(delta_a_p_solution)

        def solve_velocity_increments(
            increments: list[dict[str, np.ndarray | None]],
        ) -> np.ndarray:
            """Apply one multi-RHS LU solve to several physical increments."""

            if not increments:
                return np.empty((0,) + points_arr.shape, dtype=float)
            rhs_columns = [
                build_velocity_increment_rhs(
                    external_forces_increment_n=increment.get(
                        "external_forces_increment_n"
                    ),
                    continuity_source_increment_m3_s=increment.get(
                        "continuity_source_increment_m3_s"
                    ),
                    linear_velocity_constraint_rhs_increment_m_s=(
                        increment.get(
                            "linear_velocity_constraint_rhs_increment_m_s"
                        )
                    ),
                )
                for increment in increments
            ]
            solved_columns = np.asarray(
                direct_factor.solve(
                    solution_scaling[:, None]
                    * np.column_stack(rhs_columns)
                ),
                dtype=float,
            )
            solved_columns *= solution_scaling[:, None]
            if solved_columns.ndim == 1:
                solved_columns = solved_columns[:, None]
            for column, column_rhs in enumerate(rhs_columns):
                solved_columns[:, column] = refine_linear_solution(solved_columns[:, column], column_rhs)
            result = np.stack(
                [
                    velocity_from_increment_solution(
                        solved_columns[:, column]
                    )
                    for column in range(solved_columns.shape[1])
                ],
                axis=0,
            )
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + len(increments)
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return result

        linear_system_cache["solve_velocity_increment"] = (
            solve_velocity_increment
        )
        linear_system_cache["solve_velocity_increments"] = (
            solve_velocity_increments
        )

    def record_acceleration_solution(a_p_values, applied, used_velocity, target_rhs):
        if linear_system_cache is None:
            return
        # u_r^{n+1} = ubar_r^n + dt*a_r (record the already-solved acceleration).
        u_n1_reduced = u_n_projected_reduced + dt * a_p_values[:acceleration_unknowns]
        if bool(enforce_exact_axisymmetry):
            projected_old = prescribed_vector + np.asarray(T @ u_n_projected_reduced).ravel()
            # a_xyz = T @ a_r: expand independent components to Cartesian nodal acceleration.
            a = np.asarray(T @ a_p_values[:acceleration_unknowns]).ravel()
        else:
            projected_old = prescribed_vector.copy(); projected_old[free] = u_n_projected_reduced
            a = np.zeros_like(projected_old); a[free] = a_p_values[:acceleration_unknowns]
        integration_error = float(np.max(np.abs(used_velocity - (projected_old + dt*a))))
        if not np.isfinite(integration_error) or integration_error > 1e-10:
            raise RuntimeError("Implicit solved acceleration does not produce returned velocity")
        extra_matrix = (sparse.csr_matrix(additional_stiffness_n_s_m)
                        if additional_stiffness_n_s_m is not None
                        else sparse.csr_matrix(momentum.shape))
        if beta != 1.0:
            extra_matrix = beta * extra_matrix
        residual = np.asarray(acceleration_pressure_matrix @ a_p_values-target_rhs).ravel()
        linear_system_cache["implicit_acceleration_snapshot"] = dict(
            implicit_assembly_nodes_m=points_arr.copy(), implicit_assembly_tets=tet_arr.copy(),
            implicit_dt_s=np.asarray(dt), implicit_nodal_mass_kg=masses.copy(),
            implicit_old_velocity_m_s=u_n.copy(),
            implicit_projected_old_velocity_m_s=projected_old.reshape(points_arr.shape),
            implicit_new_velocity_m_s=used_velocity.reshape(points_arr.shape).copy(),
            implicit_nodal_acceleration_in_constraint_space_m_s2=a.reshape(points_arr.shape),
            implicit_nodal_constraint_history_acceleration_m_s2=((projected_old-u_n.ravel())/dt).reshape(points_arr.shape),
            implicit_generalized_mass_kg=M_reduced_diag.copy(),
            implicit_generalized_old_velocity_m_s=u_n_projected_reduced.copy(),
            implicit_generalized_acceleration_used_m_s2=a_p_values[:acceleration_unknowns].copy(),
            implicit_generalized_new_velocity_m_s=u_n1_reduced,
            implicit_mixed_acceleration_pressure_solution=a_p_values.copy(),
            implicit_mixed_acceleration_system_data=acceleration_pressure_matrix.data.copy(),
            implicit_mixed_acceleration_system_indices=acceleration_pressure_matrix.indices.copy(),
            implicit_mixed_acceleration_system_indptr=acceleration_pressure_matrix.indptr.copy(),
            implicit_mixed_acceleration_system_shape=np.asarray(acceleration_pressure_matrix.shape),
            implicit_mixed_acceleration_rhs=target_rhs.copy(),
            implicit_mixed_velocity_rhs=(target_rhs + np.asarray(velocity_pressure_matrix @ old_velocity_background).ravel()),
            implicit_mixed_momentum_residual_uN=residual[:acceleration_unknowns]*1e6,
            implicit_mixed_continuity_residual_m3_s=residual[acceleration_unknowns:acceleration_unknowns+pressure_unknowns],
            implicit_velocity_unknown_count=np.asarray(acceleration_unknowns),
            implicit_pressure_unknown_count=np.asarray(pressure_unknowns),
            implicit_constrained_dofs=constrained.copy(),
            implicit_tangent_vertex_directions=(np.zeros_like(points_arr) if tangent_vertex_directions is None else np.asarray(tangent_vertex_directions,float).copy()),
            implicit_axisymmetry_tolerance_m=np.asarray(axisymmetry_tolerance_m),
            implicit_viscosity_pa_s=np.asarray(viscosity_pa_s).copy(),
            implicit_viscous_form=np.asarray(viscous_form),
            implicit_external_forces_uN=np.asarray(applied).copy()*1e6,
            implicit_fnum_matrix_data_n_s_m=extra_matrix.data.copy(),
            implicit_fnum_matrix_indices=extra_matrix.indices.copy(),
            implicit_fnum_matrix_indptr=extra_matrix.indptr.copy(),
            implicit_fnum_matrix_shape=np.asarray(extra_matrix.shape),
            implicit_fnum_velocity_evaluation=np.asarray("new"),
            implicit_primary_unknown=np.asarray("acceleration_and_pressure"),
            implicit_velocity_integration_residual_m_s=np.asarray(integration_error),
            implicit_history_projection_residual_m_s=np.asarray(float(np.max(np.abs(projected_old-u_n.ravel())))),
        )
        if hydrostatic_pressure is not None:
            linear_system_cache["implicit_acceleration_snapshot"].update(
                implicit_gravity_force_density_n_m3=rho_g.copy(),
                implicit_hydrostatic_pressure_pa=hydrostatic_pressure.copy(),
                implicit_pressure_regularization=np.asarray(pressure_regularization),
            )
        if consistent_mass is not None:
            linear_system_cache["implicit_acceleration_snapshot"].update(
                implicit_consistent_scalar_mass_data_kg=consistent_mass.data.copy(),
                implicit_consistent_scalar_mass_indices=consistent_mass.indices.copy(),
                implicit_consistent_scalar_mass_indptr=consistent_mass.indptr.copy(),
                implicit_consistent_scalar_mass_shape=np.asarray(consistent_mass.shape),
            )
        if consistent_reduced_mass is not None:
            reduced_mass = consistent_reduced_mass.tocsr()
            linear_system_cache["implicit_acceleration_snapshot"].update(
                implicit_consistent_generalized_mass_data_kg=reduced_mass.data.copy(),
                implicit_consistent_generalized_mass_indices=reduced_mass.indices.copy(),
                implicit_consistent_generalized_mass_indptr=reduced_mass.indptr.copy(),
                implicit_consistent_generalized_mass_shape=np.asarray(reduced_mass.shape),
            )
        linear_system_cache["implicit_acceleration_diagnostics"] = dict(
            implicit_acceleration_primary_unknown=1., implicit_acceleration_used_to_update_velocity=1.,
            implicit_fnum_new_velocity_evaluation=1.,
            implicit_acceleration_velocity_integration_residual_m_s=integration_error,
            implicit_acceleration_history_projection_residual_m_s=float(np.max(np.abs(projected_old-u_n.ravel()))),
            implicit_acceleration_solved_linf_m_s2=float(np.max(np.abs(a_p_values[:acceleration_unknowns]))),
            implicit_acceleration_mixed_momentum_residual_linf_uN=float(np.max(np.abs(residual[:acceleration_unknowns])))*1e6,
            implicit_acceleration_mixed_continuity_residual_linf_m3_s=float(np.max(np.abs(residual[acceleration_unknowns:acceleration_unknowns+pressure_unknowns]))),
        )
        if physical_velocity_operator is not None:
            physical_velocity_force = -np.asarray(
                physical_velocity_operator @ used_velocity, dtype=float
            ).reshape(points_arr.shape)
            linear_system_cache["implicit_acceleration_snapshot"].update(
                implicit_physical_velocity_operator_data_n_s_m=physical_velocity_operator.data.copy(),
                implicit_physical_velocity_operator_indices=physical_velocity_operator.indices.copy(),
                implicit_physical_velocity_operator_indptr=physical_velocity_operator.indptr.copy(),
                implicit_physical_velocity_operator_shape=np.asarray(physical_velocity_operator.shape),
                implicit_physical_velocity_force_uN=physical_velocity_force * 1e6,
                implicit_physical_velocity_operator_velocity_evaluation=np.asarray("new"),
            )
            linear_system_cache["implicit_acceleration_diagnostics"].update(
                implicit_physical_velocity_operator_active=1.,
                implicit_physical_velocity_force_linf_uN=float(np.max(np.abs(physical_velocity_force))) * 1e6,
            )
        if blend_decision is not None:
            stage_velocity = (used_velocity if theta_mu == 1.0
                              else (1.0 - theta_mu) * projected_old + theta_mu * used_velocity)
            linear_system_cache["implicit_acceleration_snapshot"].update(
                **{key: np.asarray(value) for key, value in blend_decision.items()},
                blend_force_evaluation_velocity_m_s=stage_velocity.reshape(points_arr.shape).copy(),
                blend_explicit_viscous_force_uN=blend_explicit_viscous_force_vec.reshape(points_arr.shape) * 1e6,
                blend_physical_time_interval_s=np.asarray(dt),
                blend_primary_inertia_weight=np.asarray(inertia),
                blend_MINI_uses_physical_viscosity_and_full_dt=np.asarray(stabilization_method == "mini"))
            linear_system_cache["implicit_acceleration_diagnostics"].update(
                {key: value for key, value in blend_decision.items() if isinstance(value, (int, float, bool))})

    # Primary unknowns: a_reduced (m/s^2), pi_reduced (Pa), then any
    # constraint multipliers. These are solved before constructing u_n1.
    # a_r = y[0:n_a], pi = y[n_a:n_a+n_p], where A_ap @ y = b_ap.
    a_reduced = a_p_solution[:acceleration_unknowns]
    pi_reduced = a_p_solution[acceleration_unknowns:acceleration_unknowns + pressure_unknowns]
    # u_r^{n+1} = ubar_r^n + dt*a_r.
    u_n1_reduced = u_n_projected_reduced + dt * a_reduced
    if bool(enforce_exact_axisymmetry):
        assert T is not None and Q is not None
        # u_xyz^{n+1} = u_prescribed + T @ u_r^{n+1}.
        u_n1_vec = prescribed_vector + np.asarray(
            T @ u_n1_reduced, dtype=float
        ).ravel()
        # p_nodal = Q @ pi; the physical pressure offset is added below.
        p = np.asarray(
            Q @ pi_reduced,
            dtype=float,
        ).ravel()
    else:
        u_n1_vec = prescribed_vector.copy()
        u_n1_vec[free] = u_n1_reduced
        p = np.asarray(
            a_p_solution[acceleration_unknowns : acceleration_unknowns + pressure_unknowns],
            dtype=float,
        )
    constraint_multipliers = np.asarray(
        a_p_solution[acceleration_unknowns + pressure_unknowns :],
        dtype=float,
    )
    p = p + pressure_offset
    if linear_velocity_constraints is None:
        constraint_force = np.zeros(3 * len(points_arr), dtype=float)
    else:
        constraint_force = -np.asarray(
            sparse.csr_matrix(linear_velocity_constraints).T
            @ constraint_multipliers,
            dtype=float,
        ).reshape(-1)
    record_acceleration_solution(a_p_solution, F_external, u_n1_vec, acceleration_pressure_rhs)
    projected = u_n1_vec.reshape(points_arr.shape)
    continuity = (
        continuity_operator @ u_n1_vec
        - stabilization @ p
        - bubble_continuity_rhs
        - continuity_source
    )
    if case_pressure_continuity_model is not None:
        case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
            np.max(np.abs(divergence @ u_n1_vec - stabilization @ p
                          - bubble_continuity_rhs - continuity_source)))
        continuity = np.asarray(
            reduced_continuity @ (u_n_projected_reduced + dt * a_p_solution[:acceleration_unknowns])
            + reduced_pressure_block @ a_p_solution[acceleration_unknowns:acceleration_unknowns + pressure_unknowns]
            - reduced_continuity_rhs,
        ).ravel()
        case_pressure_continuity_model.record_solution(
            continuity, a_p_solution[acceleration_unknowns:acceleration_unknowns + pressure_unknowns],
            u_n1_vec, p, divergence @ u_n1_vec)
    momentum_residual = (
        momentum @ u_n1_vec
        + divergence.T @ p
        - constraint_force
        - full_momentum_rhs
    )
    mini_bubble_velocity = None
    if stabilization_method == "mini":
        if mini_momentum_data is not None:
            mini_bubble_velocity = _reconstruct_exact_mini_bubble_velocity(
                mini_momentum_data,
                tet_arr,
                projected,
                p,
            )
        else:
            mini_bubble_velocity = tetra_mini_bubble_velocity(
                points_arr,
                tet_arr,
                p if hydrostatic_pressure is None else p - hydrostatic_pressure,
                viscosity_pa_s=viscosity_scalar,
                density_kg_m3=inertia * density,
                dt_s=dt,
                viscous_form=viscous_form,
            )
    pressure_result = PressureProjectionResult(
        pressure_pa=p,
        residual_before_m3_s=float(
            np.sqrt(
                np.mean(
                    (
                        divergence @ u_n.reshape(-1)
                        - continuity_source
                    )
                    ** 2
                )
            )
        ),
        residual_after_m3_s=float(np.sqrt(np.mean(continuity**2))),
        pressure_l2_pa=float(np.sqrt(np.mean(p**2))),
        pressure_linf_pa=float(np.max(np.abs(p))),
        solver_info=int(info),
        mini_bubble_velocity_m_s=mini_bubble_velocity,
        pressure_force_n=np.asarray(
            -divergence.T @ p, dtype=float
        ).reshape(points_arr.shape),
    )
    # This is exactly the Case-12 tetra-Cauchy force.  ``viscous_stiffness`` is
    # the same K_mu already present in the solved momentum block, so this force
    # is part of the solver equation rather than a post-hoc residual split.
    viscous_velocity_vec = (u_n1_vec if theta_mu == 1.0
                            else (1.0 - theta_mu) * blend_projected_old_vec + theta_mu * u_n1_vec)
    cauchy_force = -np.asarray(
        K_mu @ viscous_velocity_vec, dtype=float
    ).reshape(points_arr.shape)
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(np.sqrt(np.mean(momentum_residual[free] ** 2)))
        if np.any(free)
        else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(projected, axis=1))),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(momentum.diagonal(), dtype=float),
        cauchy_force_n=cauchy_force,
        constraint_force_n=constraint_force.reshape(points_arr.shape),
    )
    if linear_system_cache is not None and direct_factor is not None:
        def solve_updated_external_forces(
            updated_external_forces_n: np.ndarray,
        ) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
            """Solve a changed force RHS with the exact current PR35 matrix.

            Only the external nodal force may change.  All geometry,
            constraints, continuity data, and operator coefficients remain
            those of the factorized current step.  Named pressure and Cauchy
            forces are evaluated directly from that accepted solution.
            """

            updated_force = np.asarray(updated_external_forces_n, dtype=float)
            if updated_force.shape != points_arr.shape:
                raise ValueError("updated_external_forces_n must match points")
            force_increment = updated_force - F_external
            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=force_increment,
            )
            # A_ap @ delta_y = delta_b(F_external); the frozen matrix is unchanged.
            delta_a_p_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            # y_updated = y + delta_y, refined against b_updated = b + delta_b.
            updated_a_p_solution = refine_linear_solution(a_p_solution + delta_a_p_solution, acceleration_pressure_rhs + increment_rhs)
            # a_r,updated is the acceleration block of the updated force-balance solution.
            updated_a_reduced = updated_a_p_solution[:acceleration_unknowns]
            # u_r^{n+1} = ubar_r^n + dt*a_r,updated.
            updated_u_n1_reduced = u_n_projected_reduced + dt * updated_a_reduced
            if bool(enforce_exact_axisymmetry):
                # u_xyz^{n+1} = u_prescribed + T @ u_r^{n+1}.
                updated_u_n1_vec = prescribed_vector + np.asarray(
                    T
                    @ updated_u_n1_reduced,
                    dtype=float,
                ).ravel()
                updated_pressure = np.asarray(
                    Q
                    @ updated_a_p_solution[
                        acceleration_unknowns : acceleration_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                ).ravel()
            else:
                updated_u_n1_vec = prescribed_vector.copy()
                updated_u_n1_vec[free] = updated_u_n1_reduced
                updated_pressure = np.asarray(
                    updated_a_p_solution[
                        acceleration_unknowns : acceleration_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                )
            updated_multipliers = np.asarray(
                updated_a_p_solution[
                    acceleration_unknowns + pressure_unknowns :
                ],
                dtype=float,
            )
            updated_pressure = updated_pressure + pressure_offset
            if linear_velocity_constraints is None:
                updated_constraint_force = np.zeros(
                    3 * len(points_arr), dtype=float
                )
            else:
                updated_constraint_force = -np.asarray(
                    sparse.csr_matrix(linear_velocity_constraints).T
                    @ updated_multipliers,
                    dtype=float,
                ).reshape(-1)
            record_acceleration_solution(updated_a_p_solution, updated_force, updated_u_n1_vec, acceleration_pressure_rhs + increment_rhs)
            updated_velocity = updated_u_n1_vec.reshape(points_arr.shape)
            updated_continuity = (
                continuity_operator @ updated_u_n1_vec
                - stabilization @ updated_pressure
                - bubble_continuity_rhs
                - continuity_source
            )
            if case_pressure_continuity_model is not None:
                case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
                    np.max(np.abs(divergence @ updated_u_n1_vec - stabilization @ updated_pressure
                                  - bubble_continuity_rhs - continuity_source)))
                updated_continuity = np.asarray(
                    reduced_continuity @ updated_u_n1_reduced
                    + reduced_pressure_block @ updated_a_p_solution[acceleration_unknowns:acceleration_unknowns + pressure_unknowns]
                    - reduced_continuity_rhs,
                ).ravel()
                case_pressure_continuity_model.record_solution(
                    updated_continuity,
                    updated_a_p_solution[acceleration_unknowns:acceleration_unknowns + pressure_unknowns],
                    updated_u_n1_vec, updated_pressure, divergence @ updated_u_n1_vec)
            updated_momentum_residual = (
                momentum @ updated_u_n1_vec
                + divergence.T @ updated_pressure
                - updated_constraint_force
                - full_momentum_rhs
                - force_increment.reshape(-1)
            )
            updated_bubble_velocity = None
            if stabilization_method == "mini":
                if mini_momentum_data is not None:
                    updated_bubble_velocity = (
                        _reconstruct_exact_mini_bubble_velocity(
                            mini_momentum_data,
                            tet_arr,
                            updated_velocity,
                            updated_pressure,
                        )
                    )
                else:
                    updated_bubble_velocity = tetra_mini_bubble_velocity(
                        points_arr,
                        tet_arr,
                        updated_pressure if hydrostatic_pressure is None else updated_pressure - hydrostatic_pressure,
                        viscosity_pa_s=viscosity_scalar,
                        density_kg_m3=inertia * density,
                        dt_s=dt,
                        viscous_form=viscous_form,
                    )
            updated_pressure_result = PressureProjectionResult(
                pressure_pa=updated_pressure,
                residual_before_m3_s=pressure_result.residual_before_m3_s,
                residual_after_m3_s=float(
                    np.sqrt(np.mean(updated_continuity**2))
                ),
                pressure_l2_pa=float(
                    np.sqrt(np.mean(updated_pressure**2))
                ),
                pressure_linf_pa=float(np.max(np.abs(updated_pressure))),
                solver_info=int(info),
                mini_bubble_velocity_m_s=updated_bubble_velocity,
                pressure_force_n=np.asarray(
                    -divergence.T @ updated_pressure,
                    dtype=float,
                ).reshape(points_arr.shape),
            )
            updated_viscous_velocity_vec = (updated_u_n1_vec if theta_mu == 1.0
                else (1.0 - theta_mu) * blend_projected_old_vec + theta_mu * updated_u_n1_vec)
            updated_cauchy_force = -np.asarray(
                K_mu @ updated_viscous_velocity_vec,
                dtype=float,
            ).reshape(points_arr.shape)
            updated_viscous_result = ViscousVelocityResult(
                residual_l2_n=float(
                    np.sqrt(np.mean(updated_momentum_residual[free] ** 2))
                ) if np.any(free) else 0.0,
                velocity_linf_m_s=float(
                    np.max(np.linalg.norm(updated_velocity, axis=1))
                ),
                solver_info=int(info),
                operator_diagonal_n_s_m=np.asarray(
                    momentum.diagonal(), dtype=float
                ),
                cauchy_force_n=updated_cauchy_force,
                constraint_force_n=updated_constraint_force.reshape(
                    points_arr.shape
                ),
            )
            linear_system_cache["cached_force_rhs_updates"] = int(
                linear_system_cache.get("cached_force_rhs_updates", 0)
            ) + 1
            return (
                updated_velocity,
                updated_pressure_result,
                updated_viscous_result,
            )

        linear_system_cache["solve_updated_external_forces"] = (
            solve_updated_external_forces
        )
    return projected, pressure_result, viscous_result


# Exact native timestep levels
NUMERICAL_TIME_STEP_LEVELS_S = (
    1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4,
    .001, .002, .005, .01, .02, .05, .1, .2, .5, 1., 2., 5., 10.,
)


# Public standalone interface
"""Callable native Case175 Blend acceleration/pressure time integration.

The exact native function and policy are preserved privately. No trajectory,
mesh motion, force law or solver of a calling case is installed or replaced.
"""
from dataclasses import dataclass
import copy
import math



# Exact complete native signature/body, including every cached force-update
# and sensitivity closure. Defaults on this alias are the native defaults.

CASE175_BLEND_DEFAULTS = dict(
    viscous_form='symmetric_gradient',
    pressure_stabilization_method='mini',
    pressure_relative_regularization=1.0e-12,
    enforce_exact_axisymmetry=True,
    axisymmetry_tolerance_m=1.0e-11,
    inertia_weight=1.0,
    rtol=2.0e-5,
    maxiter=500,
    symmetric_equilibration_steps=4,
    linear_residual_refinement_steps=4,
)


def release_acceleration_from_rest(*, points, tets, velocities_m_s, external_forces_n,
                                   masses_kg, consistent_p1_mass_kg, constrained_vertices=None,
                                   tangent_vertex_directions=None, axisymmetry_tolerance_m=1.e-11,
                                   enforce_exact_axisymmetry=True, pressure_stabilization_method='mini',
                                   gravity_force_density_n_m3=None):
    """Constrained acceleration before the first physical step.

    At rest the velocity-dependent bulk loads vanish. Include the contact
    force evaluated at rest in external_forces_n. With no velocity stiffness,
    the momentum operator is M and the continuity row divided by h contains
    the inertial MINI block S(h)/h. In the existing mixed kernel a unit
    coefficient for h thus returns acceleration directly in its velocity
    slot. No clock, mesh, blend history or trial state is advanced.
    """
    if np.any(velocities_m_s):
        raise ValueError('The release acceleration solve requires a liquid at rest')
    options = dict(CASE175_BLEND_DEFAULTS, axisymmetry_tolerance_m=axisymmetry_tolerance_m,
                   enforce_exact_axisymmetry=enforce_exact_axisymmetry,
                   pressure_stabilization_method=pressure_stabilization_method,
                   pressure_stabilization_coefficient=0.)
    acceleration, _, _ = implicit_tetra_stokes_acceleration_pressure(
        points=points, tets=tets, velocities_m_s=velocities_m_s,
        external_forces_n=external_forces_n, masses_kg=masses_kg,
        consistent_p1_mass_kg=consistent_p1_mass_kg,
        gravity_force_density_n_m3=gravity_force_density_n_m3,
        constrained_vertices=constrained_vertices,
        tangent_vertex_directions=tangent_vertex_directions,
        viscosity_pa_s=0., dt_s=1., **options)
    return acceleration


@dataclass(frozen=True)
class BlendTimeResult:
    """One native result, with a stable snapshot and a separate live cache."""
    native_result: tuple
    linear_system_cache: dict
    velocity_m_s: object
    pressure_pa: object
    pressure_force_n: object
    primary_snapshot: dict
    blend_decision: dict
    diagnostics: dict

    @property
    def pressure_result(self):
        return self.native_result[1]

    @property
    def viscous_result(self):
        return self.native_result[2]

    @property
    def acceleration_m_s2(self):
        return self.primary_snapshot['implicit_nodal_acceleration_in_constraint_space_m_s2']


def advance_blend(*, blend_mode='adaptive', blend_fixed_weight=None,
                  linear_system_cache=None, physical_velocity_operator_n_s_m=None,
                  **native_arguments):
    """Call the complete native time kernel with the selected Case175 defaults.

    Required native inputs include points, tets, old velocity, external nodal
    forces, declared nodal masses, viscosity and physical dt_s. Constraints,
    tangents and an existing film-closure object remain caller inputs.

    additional_stiffness_n_s_m must be h*K_gamma, as in the source case. The
    native kernel applies beta itself; Fnum=-beta*h*K_gamma*u_new. No mass
    floor is added here. Native Blend uses P1 momentum with axisymmetric
    pressure MINI or Cartesian non-MINI pressure stabilization.

    With blend_characteristic_length_m, blend_density_kg_m3, and
    blend_surface_tension_n_m, viscosity and Fnum use separate geometry
    weights. The legacy matrix-derived omega_T still controls Cox. An
    optional ViscousBlendHistory guards adaptive viscosity decreases. Its
    caller must record acceptance or rejection after checking each trial.

    physical_velocity_operator_n_s_m optionally supplies a frozen nodal
    matrix A_phys in N*s/m. Its force -A_phys*u_new is implicit and unweighted
    by beta. It does not enter the Blend rate bounds or replace K_C/K_gamma.

    The returned cache contains the actual acceleration snapshot and native
    solve_updated_external_forces/solve_velocity_increment closures needed
    for implicit Cox coupling. The returned snapshot and arrays stay attached
    to this call; reading the live cache after an update describes its latest
    native solve. This function does not transport mesh vertices.
    """
    settings = dict(CASE175_BLEND_DEFAULTS)
    settings.update(native_arguments)
    cache = {} if linear_system_cache is None else linear_system_cache
    settings.update(blend_mode=blend_mode, blend_fixed_weight=blend_fixed_weight,
                    linear_system_cache=cache)
    if physical_velocity_operator_n_s_m is not None:
        settings['physical_velocity_operator_n_s_m'] = physical_velocity_operator_n_s_m
    result = implicit_tetra_stokes_acceleration_pressure(**settings)
    return BlendTimeResult(
        native_result=result, linear_system_cache=cache,
        velocity_m_s=result[0].copy(), pressure_pa=result[1].pressure_pa.copy(),
        pressure_force_n=result[1].pressure_force_n.copy(),
        primary_snapshot=copy.deepcopy(cache['implicit_acceleration_snapshot']),
        blend_decision=copy.deepcopy(cache['blend_policy_decision']),
        diagnostics=copy.deepcopy(cache['implicit_acceleration_diagnostics']))


class NativeTimestepController:
    """The source driver's SI-second retry/growth rules, without a simulation."""
    def __init__(self, initial_dt_s=0.01, maximum_dt_s=1.0):
        if maximum_dt_s is not None and (not math.isfinite(maximum_dt_s) or maximum_dt_s <= 0):
            raise ValueError('Numerical maximum timestep must be positive and finite')
        self.dt_s = float(initial_dt_s)
        self.maximum_dt_s = maximum_dt_s
        self.levels_s = NUMERICAL_TIME_STEP_LEVELS_S
        self.clean_steps = 0

    def propose(self, time_s, next_snapshot_s, final_time_s):
        self.dt_s = min(self.dt_s, float(final_time_s)-time_s,
                        next_snapshot_s-time_s)
        if self.maximum_dt_s is not None:
            self.dt_s = min(self.dt_s, self.maximum_dt_s)
        return self.dt_s

    def reject(self):
        smaller = [value for value in self.levels_s if value < self.dt_s-1.0e-12]
        if not smaller:
            return False
        self.dt_s = max(smaller)
        self.clean_steps = 0
        return True

    def accept(self, strain_increment):
        self.clean_steps += 1
        if self.clean_steps >= 2 and strain_increment < 0.05:
            larger = [value for value in self.levels_s if value > self.dt_s+1.0e-12]
            if larger:
                self.dt_s = min(larger)
            self.clean_steps = 0

    @staticmethod
    def accepted_time(time_s, dt_s):
        return round(time_s+dt_s, 12)

    @staticmethod
    def next_snapshot(next_snapshot_s, snapshot_interval_s):
        return round(next_snapshot_s+float(snapshot_interval_s), 9)


STANDALONE_SOURCE_SHA256 = {'_vendor/pressure/mesh_dynamics.py': '3269a79774cf724875c483f55abef938976a52a9dc0d655851751e8b2a8a22bb', '_vendor/time/blend_policy.py': '22ced45bb547b5ba8d4842c69bd5aae5e2765955ccb7334aa62bce8052a9b07d', '_vendor/time/implicit_acceleration_step.py': '503dd027beb334896429cecae2a13a6c03a72139528b428d598916ff66200e3b', '_vendor/time/onepoint_full_domain.py': '7597b84d34eebc498d03e6d467351af945bbe5917f4edadc66f3e46180c5ff07', 'time_integral.py': '59b48a7cee66aaf45777fbcfcf5e31b440eef5aa9c85d7f26c5e93b293f621a2'}

__all__ = ["advance_blend", "BlendTimeResult", "choose_blend", "NativeTimestepController", "NUMERICAL_TIME_STEP_LEVELS_S", "implicit_tetra_stokes_acceleration_pressure", "release_acceleration_from_rest"]
