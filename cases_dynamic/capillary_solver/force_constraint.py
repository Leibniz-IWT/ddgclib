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

"""Standalone Case175 constraint-force computation. Copy this file alone.

Only NumPy and SciPy are required. All custom helpers are defined here.
There are no private imports, sibling-file reads, source fingerprints,
package-version checks or compiled project libraries.

Exact extracted solver output:
    Fconstrain = -C.T @ lambda
where C is the FULL Cartesian linear-velocity constraint matrix. This is
the sign used by the original acceleration/pressure saddle-point solve.
``compute_fconstrain_from_solution`` takes lambda from the tail of the
actual mixed [acceleration, pressure, lambda] solution.

Separate diagnostic:
``recover_fconstrain`` recovers reactions implicit in the eliminated
wall/sphere/axisymmetric velocity space T. It reports the admissible
momentum defect separately; it never renames that defect a constraint force.
This recovery is not an additional physical force or a fluid/time solver.
``axisymmetric_velocity_transform`` includes the complete native basis code.

All forces are returned in newtons. Geometry is metres, velocity m/s,
acceleration m/s2, mass kg, time s. Supply the actual solver-used mass,
acceleration and complete same-step load, including numerical terms.
No mass floor, fitted coefficient, force filter or speed cap is applied here.

Run ``python force_constraint.py --self-test`` for inline numerical checks.

QUICK START
-----------
    python -m pip install numpy scipy
    python -B force_constraint.py --self-test

    from force_constraint import compute_fconstrain
    Fconstrain_n = compute_fconstrain(C, multipliers)

C has shape (K,3*N), in full node-major Cartesian coordinates, and multipliers
has shape (K,). Output has shape (N,3), in newtons. Use the accepted mixed
solve's final multipliers. For [acceleration, pressure, multipliers] ordering:
    Fconstrain_n = compute_fconstrain_from_solution(
        mixed_solution, velocity_unknowns, pressure_unknowns, C,
        n_vertices=len(assembly_points_m))
Counts are the actual reduced solver counts. With no explicit linear rows,
omit C and supply n_vertices; the native multiplier output is zero even when
wall, sphere and symmetry restrictions act implicitly through the velocity
basis. Do not apply this load a second time after the constrained solve.

To inspect implicit geometric reactions:
    T, rings = axisymmetric_velocity_transform(
        assembly_points_m, constrained_dofs,
        tangent_vertex_directions=tangents,
        tolerance_m=axisymmetry_tolerance_m)
    reaction = recover_fconstrain(
        used_nodal_mass_kg, solved_nodal_acceleration_m_s2,
        total_same_step_force_n, T, multiplier_force_n=Fconstrain_n)
Use the exact force-assembly geometry, full (3*N,) mask and (N,3) tangents,
before physical transport. The reaction diagnostic keeps its admissible
momentum defect visible. It does not certify a net-force/mass reconstruction
of the primary solved acceleration. Optional old/projected history and dt
report M*(projected_old-old)/dt separately. See the function docstrings for
all returned fields, equations and numerical thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def _count(value, name):
    count = int(value)
    if count < 0 or count != value:
        raise ValueError(name+' must be a nonnegative integer')
    return count


def _field(value, n, name):
    if np.iscomplexobj(value):
        raise ValueError(name+' must be real')
    result = np.asarray(value, dtype=float)
    if result.shape != (n, 3) or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite (N,3) array')
    return result


def _masses(value):
    if np.iscomplexobj(value):
        raise ValueError('masses_kg must be real')
    mass = np.asarray(value, dtype=float)
    if mass.ndim != 1 or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('masses_kg must be a finite nonnegative (N,) array')
    return mass


def _real_matrix(value, name):
    data = value.data if sparse.issparse(value) else value
    if np.iscomplexobj(data):
        raise ValueError(name+' must be real')
    result = sparse.csr_matrix(value, dtype=float)
    if not np.isfinite(result.data).all():
        raise ValueError(name+' must be finite')
    return result


def compute_fconstrain(linear_velocity_constraints=None, multipliers=None, *, n_vertices=None):
    """Return the exact native ``-C.T @ lambda`` nodal force, shape (N,3).

    C has shape (K,3*N), with columns in node-major x/y/z order. Multipliers
    are the K values from the accepted mixed solve, including any RHS update.
    Use the full Cartesian C, not the reduced C@T. Dense and SciPy sparse
    matrices are accepted. The supplied sign convention must match Case175's
    +C.T block on the left side of its momentum equation.

    When C is None, give n_vertices and omit multipliers (or use an empty
    vector). The native branch returns zeros. This says nothing about wall,
    sphere or symmetry reactions encoded implicitly in the velocity basis.
    No fluid equation is solved and the force must not be applied a second
    time to a velocity that already came from the constrained solve.
    """
    if linear_velocity_constraints is None:
        if n_vertices is None:
            raise ValueError('n_vertices is required for the unconstrained branch')
        n = _count(n_vertices, 'n_vertices')
        if multipliers is not None and np.asarray(multipliers).size:
            raise ValueError('Nonempty multipliers require a constraint matrix')
        return np.zeros((n, 3), dtype=float)
    C = _real_matrix(linear_velocity_constraints, 'linear_velocity_constraints')
    if C.shape[1] % 3:
        raise ValueError('Constraint matrix must have 3*N Cartesian columns')
    n = C.shape[1]//3
    if n_vertices is not None and _count(n_vertices, 'n_vertices') != n:
        raise ValueError('n_vertices disagrees with the constraint matrix')
    if multipliers is None:
        if C.shape[0]:
            raise ValueError('Supply one solved multiplier per constraint row')
        multipliers = np.empty(0)
    if np.iscomplexobj(multipliers):
        raise ValueError('multipliers must be real')
    values = np.asarray(multipliers, dtype=float)
    if values.ndim != 1 or values.shape != (C.shape[0],) or not np.isfinite(values).all():
        raise ValueError('multipliers must be a finite vector matching the constraint rows')
    # Exact native calculation, shared by primary and cached force-RHS solves.
    force = -np.asarray(C.T @ values, dtype=float).reshape(-1)
    return force.reshape((n, 3))


def compute_fconstrain_from_solution(mixed_solution, velocity_unknowns, pressure_unknowns,
                                    linear_velocity_constraints=None, *, n_vertices=None):
    """Extract lambda from the actual mixed [a, p, lambda] solution and map it.

    The counts refer to the solver's actual reduced unknowns. Pressure offsets
    are not multipliers. The remaining tail must match C's row count.
    """
    nv = _count(velocity_unknowns, 'velocity_unknowns')
    npres = _count(pressure_unknowns, 'pressure_unknowns')
    if np.iscomplexobj(mixed_solution):
        raise ValueError('mixed_solution must be real')
    values = np.asarray(mixed_solution, dtype=float)
    if values.ndim != 1 or len(values) < nv+npres or not np.isfinite(values).all():
        raise ValueError('A finite mixed solution containing the velocity and pressure blocks is required')
    return compute_fconstrain(linear_velocity_constraints, values[nv+npres:], n_vertices=n_vertices)


def compute_history_projection_force(masses_kg, old_velocity_m_s,
                                      projected_old_velocity_m_s, dt_s, *, nodal_mass_matrix_kg=None):
    """Return M*(projected_old-old)/dt, a separate history-projection impulse.

    Supply the actual saved/projected history. This does not project velocity
    or overwrite a state. It is excluded from the primary-acceleration reaction
    and belongs to a balance written using (u_new-u_old)/dt.
    """
    mass = _masses(masses_kg)
    old = _field(old_velocity_m_s, len(mass), 'old_velocity_m_s')
    projected = _field(projected_old_velocity_m_s, len(mass), 'projected_old_velocity_m_s')
    dt = float(dt_s)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt_s must be finite and positive')
    delta = (projected-old)/dt
    if nodal_mass_matrix_kg is not None:
        return _nodal_mass_operator(nodal_mass_matrix_kg, mass) @ delta
    return mass[:, None]*delta


def _nodal_mass_operator(matrix, nodal_rows):
    result = _real_matrix(matrix, 'nodal_mass_matrix_kg')
    if result.shape != (len(nodal_rows), len(nodal_rows)) or not np.allclose(
            np.asarray(result.sum(axis=1)).ravel(), nodal_rows, rtol=2e-13, atol=0.):
        raise ValueError('The nodal mass matrix must have the supplied nodal row sums')
    return result


@dataclass
class ConstraintReactionResult:
    """Diagnostic decomposition; every force array has shape (N,3), in N.

    constraint_force_n = geometric_reaction_n + multiplier_reaction_n.
    admissible_residual_n remains visible and is never folded into that force.
    history_projection_force_n is None unless the actual old/projected history
    and dt are supplied. This result is a diagnostic, not a new solver load.
    """
    constraint_force_n: np.ndarray
    geometric_reaction_n: np.ndarray
    multiplier_reaction_n: np.ndarray
    admissible_residual_n: np.ndarray
    generalized_balance_residual_n: np.ndarray
    geometric_virtual_work_residual_n: np.ndarray
    primary_balance_residual_n: np.ndarray
    history_projection_force_n: np.ndarray | None
    diagnostics: dict


def recover_fconstrain(masses_kg, acceleration_m_s2, total_force_n, velocity_transform, *,
                      multiplier_force_n=None, old_velocity_m_s=None,
                      projected_old_velocity_m_s=None, dt_s=None, nodal_mass_matrix_kg=None):
    """Recover implicit geometric reactions without hiding admissible defects.

    Use the PRIMARY solved nodal acceleration a_c, not a freshly reconstructed
    net-force/mass estimate. T is the exact Cartesian velocity basis used by
    the solve, shape (3*N,R). With any known multiplier force F_lambda:

        r = M*a_c - F_total - F_lambda
        d = T*(T.T*T)^(-1)*T.T*r
        F_geometry = r-d
        Fconstrain = F_lambda+F_geometry

    The result reports d separately as admissible_residual_n. In exact
    arithmetic T.T*F_geometry=0. T must have independent columns; no artificial
    diagonal, fitted factor or regularization is introduced. The source
    Case175 basis has disjoint column support, so its Gram solve is diagonal.
    A general full-rank basis uses SciPy SuperLU on its complete Gram matrix.

    F_total must contain ALL actual same-step terms other than the separately
    supplied multiplier force. In Case175 that includes Heron, Cox, gravity,
    Cauchy, PR33 pressure, the active contact load and numerical Fnum. Use the
    solver's actual floored mass. A supplied scalar consistent mass acts on
    each Cartesian component. This function applies no mass floor.

    Primary balance: M*a_c = F_total+Fconstrain+d (up to reported roundoff).
    If u_new=projected_old+dt*a_c, the balance using (u_new-old)/dt also contains
    the separate M*(projected_old-old)/dt history term. The optional history
    fields report that term; they never modify Fconstrain or the state.

    This is an explicitly reconstructed constraint diagnostic. The exact native
    multiplier output is provided separately by compute_fconstrain.
    """
    mass = _masses(masses_kg)
    n = len(mass)
    acceleration = _field(acceleration_m_s2, n, 'acceleration_m_s2')
    load = _field(total_force_n, n, 'total_force_n')
    explicit = np.zeros((n, 3)) if multiplier_force_n is None else _field(
        multiplier_force_n, n, 'multiplier_force_n')
    T = _real_matrix(velocity_transform, 'velocity_transform')
    if T.shape[0] != 3*n:
        raise ValueError('velocity_transform must have 3*N Cartesian rows')
    mass_operator = (_nodal_mass_operator(nodal_mass_matrix_kg, mass)
                     if nodal_mass_matrix_kg is not None else None)
    inertial = mass[:, None]*acceleration if mass_operator is None else mass_operator@acceleration
    residual = (inertial-load-explicit).ravel()
    generalized = np.asarray(T.T @ residual).ravel()
    if T.shape[1] == 0:
        admissible = np.zeros_like(residual)
        method = 'fully constrained space'
    else:
        gram = (T.T @ T).tocsc()
        gram.sum_duplicates()
        diagonal = gram.diagonal()
        off_diagonal = gram-sparse.diags(diagonal, format='csc')
        off_diagonal.eliminate_zeros()
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise ValueError('velocity_transform contains an empty or invalid direction')
        if off_diagonal.nnz == 0:
            coefficients = generalized/diagonal
            method = 'exact diagonal T.T*T'
        else:
            try:
                coefficients = splu(gram).solve(generalized)
            except RuntimeError as exc:
                raise ValueError('velocity_transform columns must be independent') from exc
            method = 'complete T.T*T SciPy SuperLU'
        admissible = np.asarray(T @ coefficients).ravel()
    geometric = (residual-admissible).reshape((n, 3))
    admissible = admissible.reshape((n, 3))
    combined = explicit+geometric
    closure = inertial-load-combined-admissible
    virtual_work = np.asarray(T.T @ geometric.ravel()).ravel()
    history_arguments = (old_velocity_m_s is not None, projected_old_velocity_m_s is not None, dt_s is not None)
    history = None
    if any(history_arguments):
        if not all(history_arguments):
            raise ValueError('Supply old velocity, projected old velocity and dt_s together')
        history = compute_history_projection_force(mass, old_velocity_m_s, projected_old_velocity_m_s, dt_s,
                                                   nodal_mass_matrix_kg=mass_operator)
    maximum = lambda value: float(np.max(np.abs(value), initial=0.))
    return ConstraintReactionResult(
        constraint_force_n=combined, geometric_reaction_n=geometric,
        multiplier_reaction_n=explicit.copy(), admissible_residual_n=admissible,
        generalized_balance_residual_n=generalized,
        geometric_virtual_work_residual_n=virtual_work,
        primary_balance_residual_n=closure, history_projection_force_n=history,
        diagnostics=dict(diagnostic_reconstruction=True,
            acceleration_source='caller-supplied primary solver acceleration; not independently certified here',
            projection_method=method, generalized_balance_residual_linf_n=maximum(generalized),
            admissible_residual_linf_n=maximum(admissible),
            geometric_virtual_work_linf_n=maximum(virtual_work),
            primary_balance_residual_linf_n=maximum(closure),
            history_projection_reported_separately=history is not None,
            mass_floor_applied_here=False, regularization_added_here=False,
            numerical_residual_reported_as_constraint_force=False))


# Complete native ring/basis helpers are defined below, followed by self-tests.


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


def axisymmetric_velocity_transform(points, constrained_dofs, *, tangent_vertex_directions=None,
                       tolerance_m=1.0e-11):

    """Native Case175 wall/sphere/axisymmetric Cartesian velocity basis.

    constrained_dofs is a flattened Boolean mask of shape (3*N,). A nonzero
    tangent row restricts the corresponding ring to that sliding direction.
    Returns (T, ring_ids), with T.shape=(3*N, number_of_free_directions).
    Ring grouping/axis/tangent thresholds are retained from the source.
    """
    pts = np.asarray(points, dtype=float)
    constrained = np.asarray(constrained_dofs, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_vertices, 3)")
    if constrained.shape != (3 * len(pts),):
        raise ValueError("constrained_dofs must contain three entries per vertex")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius, geometric_ring, _ = _axisymmetric_ring_indices(pts, tolerance_m=tolerance)
    vertex_constrained = constrained.reshape((-1, 3))
    if np.any(vertex_constrained != vertex_constrained[:, :1]):
        raise ValueError("Exact axisymmetric reduction currently requires whole-vertex constraints")
    fixed = vertex_constrained[:, 0]
    tangent_active = np.zeros(len(pts), dtype=bool)
    tangent = None
    if tangent_vertex_directions is not None:
        tangent = np.asarray(tangent_vertex_directions, dtype=float)
        if tangent.shape != pts.shape:
            raise ValueError("tangent_vertex_directions must match points")
        norm = np.linalg.norm(tangent, axis=1)
        tangent_active = norm > 1.0e-14
        tangent = tangent.copy()
        tangent[tangent_active] /= norm[tangent_active, None]
    key = np.column_stack((geometric_ring, fixed.astype(np.int8),
                           tangent_active.astype(np.int8)))
    groups, ring = np.unique(key, axis=0, return_inverse=True)
    group_count = len(groups)
    group_free = ~groups[:, 1].astype(bool)
    group_tangent = groups[:, 2].astype(bool) & group_free
    group_axial = group_free & ~group_tangent
    group_radial = np.zeros(group_count, dtype=bool)
    # Stable grouping retains the ascending vertex order used by the original
    # per-ring mean; it avoids scanning all vertices once per ring.
    order = np.argsort(ring, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(ring, minlength=group_count))]
    for group in np.flatnonzero(group_axial):
        members = order[ends[group]:ends[group + 1]]
        group_radial[group] = float(np.mean(radius[members])) > 2.0 * tolerance
    counts = (group_radial.astype(int) + group_axial.astype(int)
              + group_tangent.astype(int))
    starts = np.cumsum(counts) - counts
    radial_column = np.where(group_radial, starts, -1)
    axial_column = np.where(group_axial, starts + group_radial, -1)
    tangent_column = np.where(group_tangent, starts, -1)
    columns = np.full(pts.shape, -1, dtype=int)
    values = np.zeros(pts.shape, dtype=float)
    radial_vertices = radial_column[ring] >= 0
    inverse_radius = 1.0 / np.maximum(radius[radial_vertices], tolerance)
    columns[radial_vertices, :2] = radial_column[ring[radial_vertices], None]
    values[radial_vertices, :2] = pts[radial_vertices, :2] * inverse_radius[:, None]
    axial_vertices = axial_column[ring] >= 0
    columns[axial_vertices, 2] = axial_column[ring[axial_vertices]]
    values[axial_vertices, 2] = 1.0
    tangent_vertices = tangent_column[ring] >= 0
    if np.any(tangent_vertices):
        assert tangent is not None
        columns[tangent_vertices] = tangent_column[ring[tangent_vertices], None]
        values[tangent_vertices] = tangent[tangent_vertices]
        small = tangent_vertices[:, None] & ~(np.abs(values) > 1.0e-15)
        columns[small] = -1
    present = (columns >= 0).ravel()
    index_dtype = np.int32 if max(3 * len(pts), int(np.sum(counts))) < 2**31 else np.int64
    indptr = np.empty(3 * len(pts) + 1, dtype=index_dtype)
    indptr[0] = 0
    np.cumsum(present, out=indptr[1:])
    transform = sparse.csr_matrix((values.ravel()[present],
                                   columns.ravel()[present].astype(index_dtype), indptr),
                                  shape=(3 * len(pts), int(np.sum(counts))))
    return transform, ring


compute_fconstraint = compute_fconstrain

__all__ = ['compute_fconstrain', 'compute_fconstraint', 'compute_fconstrain_from_solution',
           'compute_history_projection_force', 'recover_fconstrain',
           'ConstraintReactionResult', 'axisymmetric_velocity_transform', 'self_test']


def self_test():
    """Run inline analytic tests; no original solver or data files are needed."""
    tests = []
    C = np.array([[1., 0., 0., -1., 0., 0.], [0., 1., 0., 0., 2., 0.]])
    multipliers = np.array([2., -3.])
    expected = np.array([[-2., 3., 0.], [2., 6., 0.]])
    C_before, multipliers_before = C.copy(), multipliers.copy()
    for label, matrix in [('dense', C), ('CSR', sparse.csr_matrix(C)), ('CSC', sparse.csc_matrix(C))]:
        assert np.array_equal(compute_fconstrain(matrix, multipliers), expected)
        tests.append(label+' native multiplier sign and scatter')
    assert np.array_equal(C, C_before) and np.array_equal(multipliers, multipliers_before)
    mixed = np.r_[np.array([11., 12.]), np.array([21.]), multipliers]
    assert np.array_equal(compute_fconstrain_from_solution(mixed, 2, 1, C), expected)
    tests.append('mixed solution multiplier extraction')
    assert np.array_equal(compute_fconstrain(n_vertices=2), np.zeros((2, 3)))
    assert np.array_equal(compute_fconstrain(sparse.csr_matrix((0, 6))), np.zeros((2, 3)))
    tests.append('native None and empty constraint branches')

    phi = np.arange(4)*np.pi/2
    ring = lambda radius, z: np.column_stack((radius*np.cos(phi), radius*np.sin(phi), np.full(4, z)))
    points = np.vstack((ring(1., 0.), ring(2., 0.), ring(1., 1.), [[0., 0., -1.]], [[1., 0., 0.]]))
    n = len(points)
    fixed = np.zeros(n, dtype=bool)
    fixed[4:8] = True
    fixed[-1] = True  # Coincident fixed/free nodes must remain distinct groups.
    tangents = np.zeros_like(points)
    tangents[8:12] = np.column_stack((.6*np.cos(phi), .6*np.sin(phi), np.full(4, .8)))
    T, groups = axisymmetric_velocity_transform(points, np.repeat(fixed, 3), tangent_vertex_directions=tangents)
    assert T.shape == (3*n, 4)
    assert T[np.repeat(fixed, 3)].nnz == 0
    a = np.asarray(T @ np.array([.1, .2, .3, .4])).reshape((n, 3))
    normal = np.column_stack((-.8*np.cos(phi), -.8*np.sin(phi), np.full(4, .6)))
    assert np.max(abs(np.einsum('ij,ij->i', a[8:12], normal))) < 1e-15
    assert np.array_equal(a[12, :2], [0., 0.])
    tests.append('wall axis tangent and coincident node basis')

    mass = np.linspace(1., 2., n)
    # Independent dense QR constructs an orthogonal support reaction and an
    # intentionally nonzero admissible defect. The latter must remain visible.
    Q, _ = np.linalg.qr(T.toarray(), mode='reduced')
    sample = np.random.default_rng(175).normal(size=3*n)
    support = (sample-Q @ (Q.T @ sample)).reshape((n, 3))
    defect = np.asarray(T @ np.array([.01, -.03, .02, -.04])).reshape((n, 3))
    explicit = np.zeros((n, 3)); explicit[1, 0] = .7
    load = mass[:, None]*a-support-defect-explicit
    load_before = load.copy()
    result = recover_fconstrain(mass, a, load, T, multiplier_force_n=explicit)
    assert np.allclose(result.geometric_reaction_n, support, rtol=1e-13, atol=1e-13)
    assert np.allclose(result.admissible_residual_n, defect, rtol=1e-13, atol=1e-13)
    assert np.allclose(result.constraint_force_n, support+explicit, rtol=1e-13, atol=1e-13)
    assert np.max(abs(result.generalized_balance_residual_n)) > .01
    assert np.max(abs(result.geometric_virtual_work_residual_n)) < 1e-13
    assert np.max(abs(result.primary_balance_residual_n)) < 1e-13
    assert np.array_equal(load, load_before)
    tests.append('geometric reaction with admissible defect kept separate')
    free = recover_fconstrain(mass, a, load, sparse.eye(3*n, format='csr'))
    assert np.array_equal(free.geometric_reaction_n, np.zeros((n, 3)))
    tests.append('fully free space has no geometric reaction')
    locked = recover_fconstrain(mass, np.zeros_like(a), load, sparse.csr_matrix((3*n, 0)))
    assert np.array_equal(locked.constraint_force_n, -load)
    assert np.array_equal(locked.admissible_residual_n, np.zeros_like(a))
    tests.append('fully fixed space reaction')
    general = sparse.csr_matrix([[1., 1.], [0., 1.], [1., 0.], [2., 0.], [0., 1.], [0., 0.]])
    general_result = recover_fconstrain(np.ones(2), np.zeros((2, 3)), expected, general)
    Qg, _ = np.linalg.qr(general.toarray(), mode='reduced')
    reference = (-expected.ravel()-Qg @ (Qg.T @ -expected.ravel())).reshape((2, 3))
    assert np.allclose(general_result.geometric_reaction_n, reference, rtol=1e-13, atol=1e-13)
    tests.append('general nonorthogonal full Gram solve')

    dt = .125
    old = np.random.default_rng(177).normal(size=(n, 3))
    diagonal_mass = np.repeat(mass, 3)
    reduced_mass = np.asarray(T.power(2).T @ diagonal_mass).ravel()
    old_reduced = np.asarray(T.T @ (diagonal_mass*old.ravel())).ravel()/reduced_mass
    projected_old = np.asarray(T @ old_reduced).reshape((n, 3))
    new = projected_old+dt*a
    history = compute_history_projection_force(mass, old, projected_old, dt)
    assert np.allclose(mass[:, None]*((new-old)/dt), mass[:, None]*a+history, rtol=1e-13, atol=1e-13)
    with_history = recover_fconstrain(mass, a, load, T, multiplier_force_n=explicit,
        old_velocity_m_s=old, projected_old_velocity_m_s=projected_old, dt_s=dt)
    assert np.array_equal(with_history.constraint_force_n, result.constraint_force_n)
    assert np.array_equal(with_history.history_projection_force_n, history)
    tests.append('history impulse separate from primary acceleration reaction')

    for label, call in [
        ('incompatible multiplier count', lambda: compute_fconstrain(C, [1.])),
        ('dependent velocity basis', lambda: recover_fconstrain(np.ones(2), np.zeros((2, 3)), expected,
            sparse.csr_matrix(np.ones((6, 2))))),
        ('incomplete history fields', lambda: recover_fconstrain(mass, a, load, T, dt_s=dt)),
    ]:
        try:
            call()
        except ValueError:
            tests.append('input validation: '+label)
        else:
            raise AssertionError(label+' was not rejected')
    return dict(passed=True, test_count=len(tests), tests=tests,
        third_party_dependencies=['numpy', 'scipy'],
        code_or_package_version_locks=False, private_runtime_dependencies=False,
        fluid_trajectory_computed=False)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='run the inline analytic checks')
    parser.parse_args()
    print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == '__main__':
    _main()

