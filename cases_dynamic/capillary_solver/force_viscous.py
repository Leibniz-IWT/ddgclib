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

"""Standalone Case175 Blend viscous (Newtonian Cauchy) force.

Copy this .py file alone. All custom helpers and this usage guide are inline.
Only NumPy and SciPy are required. There are no private project imports,
sibling files, runtime source reads, compiled project libraries, source-hash
acceptance gates or package-version locks.

QUICK START
-----------
    python -m pip install numpy scipy
    python -B force_viscous.py --self-test

    from force_viscous import compute_fviscous
    Fviscous_n = compute_fviscous(
        assembly_points_m, assembly_tets, u_new_m_s, viscosity_pa_s)

For the actual fractional Blend stage:
    Fviscous_n = compute_fviscous(
        assembly_points_m, assembly_tets, u_new_m_s, viscosity_pa_s,
        blend_weight=beta, projected_old_velocity_m_s=projected_old_m_s)

For an existing solver matrix, avoid reassembly:
    from force_viscous import viscous_force_from_matrix
    Fviscous_n = viscous_force_from_matrix(
        K_cauchy, u_new_m_s, blend_weight=beta,
        projected_old_velocity_m_s=projected_old_m_s)

points and velocities have shape (N,3), tets (E,4). Viscosity is a nonnegative
scalar or (E,) vector. Units: metres, m/s, Pa*s; force output is (N,3) in
newtons. Multiply by 1e6 explicitly for a micronewton report. Caller arrays
are not overwritten. Use python -B to avoid local bytecode-cache files.

ACTUAL SOURCE EQUATION
----------------------
    u_theta = (1-beta)*projected_old + beta*u_new
    sigma_T = mu_T*(grad(u_theta)+grad(u_theta).T)
    Fviscous_i = -sum_T |T| * sigma_T @ grad(N_i)
              = -(K_C @ u_theta)[i]

The native primary and cached force-RHS updates both use this matrix action.
beta=1 uses u_new directly, retaining the source's endpoint arithmetic.
beta!=1 requires the actual old velocity already projected into the CURRENT
solver constraint space. Do not substitute raw history or multiply K_C by
beta a second time. This file accepts a supplied beta; it does not choose the
time integrator or project history itself.

assemble_viscous_matrix builds the actual symmetric-gradient Cauchy matrix.
The native low-level tetra_viscous_stiffness_matrix helper is also included
with its original interface; compute_fviscous and assemble_viscous_matrix
always select symmetric_gradient, the active Case175 Blend formulation.

Use the original force-assembly geometry/tetrahedra and final solved velocity,
including any final nonlinear/cached RHS update. A recomputation on a later
transported geometry or different velocity stage is a different evaluation.
No pressure, Heron, Cox, gravity, constraint reaction, Fnum, momentum residual,
mass floor, fitted coefficient, force filter or physical cap is folded into
this force. The viscous array alone is not the complete momentum balance.
This is the primary P1 viscous force; it does not add bubble momentum/history.

The exact native gradient and assembly arithmetic is retained. The kernel
uses absolute tetrahedral volume, handles either orientation, and omits
elements with nonfinite volume or volume <=1e-30 m3. The public input wrapper
requires finite geometry and nonnegative finite viscosity. The volume cutoff
is the original numerical element-validity rule, not a physical force cap.
With no valid elements, the native matrix and force are zero.

No simulation is advanced here. Coordinates, velocities and constraint spaces
are not altered. Pressure stabilization, film closures, ALE, geometry/volume
corrections and their effect on the supplied state remain caller operations.
The inline self-test checks operators on synthetic inputs, not experimental
accuracy or completion of a fluid trajectory.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import sparse


def _real_field(value, name):
    if np.iscomplexobj(value):
        raise ValueError(name+' must be real')
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(name+' must be a finite (N,3) array')
    return array


def _mesh_inputs(points, tets, viscosity_pa_s):
    pts = _real_field(points, 'points')
    cells = np.asarray(tets)
    if (cells.ndim != 2 or cells.shape[1] != 4
            or not np.issubdtype(cells.dtype, np.integer)
            or np.any(cells < 0) or np.any(cells >= len(pts))):
        raise ValueError('tets must be an integer (E,4) array indexing points')
    cells = np.asarray(cells, dtype=int)
    if np.iscomplexobj(viscosity_pa_s):
        raise ValueError('viscosity_pa_s must be real')
    mu = np.asarray(viscosity_pa_s, dtype=float)
    if ((mu.ndim != 0 and mu.shape != (len(cells),))
            or not np.isfinite(mu).all() or np.any(mu < 0)):
        raise ValueError('viscosity_pa_s must be finite nonnegative scalar or (E,) values')
    return pts, cells, mu


def blend_velocity(velocities_m_s, *, blend_weight=1.0, projected_old_velocity_m_s=None):
    """Return the exact native viscous evaluation stage, shape (N,3).

    velocities_m_s is the actual solved NEW velocity. The optional history is
    the actual CURRENT-space projected old velocity, including prescribed trace
    if applicable. beta=1 bypasses arithmetic with old history, as in the source.
    No mass projection, clipping, prescribed motion or state update is applied.
    """
    new = _real_field(velocities_m_s, 'velocities_m_s')
    beta = float(blend_weight)
    if not np.isfinite(beta) or not 0. <= beta <= 1.:
        raise ValueError('blend_weight must be finite in [0,1]')
    old = None
    if projected_old_velocity_m_s is not None:
        old = _real_field(projected_old_velocity_m_s, 'projected_old_velocity_m_s')
        if old.shape != new.shape:
            raise ValueError('Projected old and new velocities must have the same shape')
    if beta == 1.0:
        return new.copy()
    if old is None:
        raise ValueError('beta!=1 requires the actual projected_old_velocity_m_s')
    return (1.0-beta)*old+beta*new


def assemble_viscous_matrix(points, tets, viscosity_pa_s):
    """Return unweighted native K_C, CSR shape (3*N,3*N), units N*s/m.

    The selected form is always the source Case175 symmetric-gradient Cauchy
    operator. No pressure, numerical capillary stiffness, dt, Blend multiplier,
    constraint reduction or artificial diagonal is included. Geometry and
    material coefficients must be those of the force assembly being reported.
    """
    pts, cells, mu = _mesh_inputs(points, tets, viscosity_pa_s)
    return tetra_viscous_stiffness_matrix(pts, cells, mu, viscous_form='symmetric_gradient')


def viscous_force_from_matrix(stiffness_matrix, velocities_m_s, *, blend_weight=1.0,
                              projected_old_velocity_m_s=None):
    """Return ``-K_C @ u_theta`` in N, using the actual full Cartesian matrix.

    Supply an unweighted native symmetric-gradient K_C with node-major x/y/z
    ordering, not a reduced T.T*K_C*T, combined momentum matrix or h*K_gamma.
    This is the direct calculation used by primary and cached source solves;
    its correctness depends on supplying the solver's actual matrix and stage.
    """
    stage = blend_velocity(velocities_m_s, blend_weight=blend_weight,
        projected_old_velocity_m_s=projected_old_velocity_m_s)
    values = stiffness_matrix.data if sparse.issparse(stiffness_matrix) else stiffness_matrix
    if np.iscomplexobj(values):
        raise ValueError('stiffness_matrix must be real')
    matrix = sparse.csr_matrix(stiffness_matrix, dtype=float)
    if matrix.shape != (stage.size, stage.size) or not np.isfinite(matrix.data).all():
        raise ValueError('stiffness_matrix must be finite with shape (3*N,3*N)')
    return -np.asarray(matrix @ stage.reshape(-1), dtype=float).reshape(stage.shape)


def compute_fviscous(points, tets, velocities_m_s, viscosity_pa_s, *, blend_weight=1.0,
                     projected_old_velocity_m_s=None):
    """Assemble K_C on the supplied assembly mesh and return the viscous force.

    Result: (N,3) nodal force in newtons for valid physical inputs.
    velocities_m_s is the solved new velocity. For fractional Blend, provide
    the already projected old velocity and actual scalar blend_weight.
    Scalar and per-tetrahedron viscosity are supported. All custom routines
    needed for this calculation are defined in this single file.
    """
    matrix = assemble_viscous_matrix(points, tets, viscosity_pa_s)
    velocity = _real_field(velocities_m_s, 'velocities_m_s')
    if velocity.shape != np.asarray(points).shape:
        raise ValueError('velocities_m_s must have the same (N,3) shape as points')
    return viscous_force_from_matrix(matrix, velocity, blend_weight=blend_weight,
        projected_old_velocity_m_s=projected_old_velocity_m_s)


__all__ = ['compute_fviscous', 'assemble_viscous_matrix', 'viscous_force_from_matrix',
           'blend_velocity', 'self_test']


# Complete native gradient, form-name and stiffness helpers follow.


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


def self_test():
    """Run inline analytic/element-stress checks without files or a solver."""
    tests = []
    q = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    cells = np.array([[0, 1, 2, 3]])
    zero = np.zeros_like(q)
    assert np.array_equal(compute_fviscous(q, cells, zero, 3.), zero)
    tests.append('zero velocity')
    translation = np.broadcast_to([2., -1., 3.], q.shape).copy()
    assert np.max(abs(compute_fviscous(q, cells, translation, 3.))) < 1e-14
    tests.append('rigid translation')
    rotation = np.cross(np.array([.4, -.2, .8]), q)
    assert np.max(abs(compute_fviscous(q, cells, rotation, 3.))) < 1e-14
    tests.append('rigid rotation has zero symmetric stress')
    shear = zero.copy(); shear[:, 0] = 3.*q[:, 1]
    expected = np.array([[1., 1., 0.], [0., -1., 0.], [-1., 0., 0.], [0., 0., 0.]])
    assert np.allclose(compute_fviscous(q, cells, shear, 2.), expected, rtol=1e-14, atol=1e-14)
    tests.append('analytic shear stress and nodal scatter')
    dilation = np.array([[1., 1., 1.], [-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    assert np.allclose(compute_fviscous(q, cells, q, 3.), dilation, rtol=1e-14, atol=1e-14)
    tests.append('analytic dilatational symmetric stress')

    # Independent polynomial-basis inverse and stress scatter; no native
    # shape-gradient or stiffness helper is used by this reference.
    def direct_stress(points, tets, velocity, viscosity):
        out = np.zeros_like(points)
        for e, nodes in enumerate(tets):
            x = points[nodes]
            volume = abs(np.linalg.det((x[1:]-x[0]).T))/6.
            coefficients = np.linalg.inv(np.column_stack((np.ones(4), x)))
            gradients = coefficients[1:].T
            grad_u = velocity[nodes].T @ gradients
            mu = float(viscosity) if np.ndim(viscosity) == 0 else float(viscosity[e])
            stress = mu*(grad_u+grad_u.T)
            local = -volume*(stress @ gradients.T).T
            np.add.at(out, nodes, local)
        return out

    points = np.vstack((q, [[.2, .25, .15]]))
    mesh = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    velocity = np.random.default_rng(175).normal(size=points.shape)
    previous = np.random.default_rng(176).normal(size=points.shape)
    mu = np.array([.1, .2, .4, .8])
    before = [x.copy() for x in (points, mesh, velocity, previous, mu)]
    actual = compute_fviscous(points, mesh, velocity, mu)
    independent = direct_stress(points, mesh, velocity, mu)
    assert np.allclose(actual, independent, rtol=2e-13, atol=2e-13)
    tests.append('independent element stress with per-cell viscosity')
    constant = compute_fviscous(points, mesh, velocity, .3)
    assert np.array_equal(constant, compute_fviscous(points, mesh, velocity, np.full(4, .3)))
    tests.append('scalar and uniform per-cell viscosity')
    K = assemble_viscous_matrix(points, mesh, mu)
    assert np.array_equal(actual, viscous_force_from_matrix(K, velocity))
    assert np.max(abs((K-K.T).data), initial=0.) < 1e-13
    assert float(velocity.ravel() @ (K @ velocity.ravel())) >= -1e-13
    assert np.max(abs(actual.sum(axis=0))) < 1e-13
    assert np.max(abs(np.cross(points, actual).sum(axis=0))) < 1e-13
    tests.append('matrix action symmetry nonnegative dissipation force and torque')

    for beta in (0., .25, .5, .75, 1.):
        stage = velocity if beta == 1. else (1.-beta)*previous+beta*velocity
        force = compute_fviscous(points, mesh, velocity, mu, blend_weight=beta,
            projected_old_velocity_m_s=previous)
        reference = -np.asarray(K @ stage.ravel()).reshape(points.shape)
        assert np.array_equal(force, reference)
        assert np.allclose(force, direct_stress(points, mesh, stage, mu), rtol=2e-13, atol=2e-13)
    tests.append('explicit fractional and implicit Blend stages')
    reversed_cells = mesh.copy(); reversed_cells[:, [0, 1]] = reversed_cells[:, [1, 0]]
    assert np.allclose(actual, compute_fviscous(points, reversed_cells, velocity, mu), rtol=2e-13, atol=2e-13)
    tests.append('tetrahedral orientation invariance')
    assert np.array_equal(compute_fviscous(q, cells, shear, 0.), zero)
    assert np.array_equal(compute_fviscous(q, np.empty((0, 4), dtype=int), shear, 2.), zero)
    assert np.array_equal(compute_fviscous(q*1e-11, cells, shear, 2.), zero)
    tests.append('zero viscosity empty mesh and original volume cutoff')
    for old, current in zip(before, (points, mesh, velocity, previous, mu)):
        assert np.array_equal(old, current)
    tests.append('caller inputs remain unchanged')
    for label, call in [
        ('negative viscosity', lambda: compute_fviscous(q, cells, shear, -1.)),
        ('out-of-range Blend weight', lambda: blend_velocity(shear, blend_weight=2.)),
        ('fractional stage without projected history', lambda: blend_velocity(shear, blend_weight=.5)),
        ('incorrect matrix shape', lambda: viscous_force_from_matrix(np.eye(3), shear)),
    ]:
        try:
            call()
        except ValueError:
            tests.append('input validation: '+label)
        else:
            raise AssertionError(label+' was not rejected')
    return dict(passed=True, test_count=len(tests), tests=tests,
        third_party_dependencies=['numpy', 'scipy'], private_runtime_dependencies=False,
        version_locks=False, numerical_form='symmetric_gradient',
        new_physical_trajectory_computed=False)


def _main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true', help='run the inline numerical checks (default)')
    parser.parse_args()
    print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == '__main__':
    _main()

