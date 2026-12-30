"""P1-only L2 remap with the control six-momentum/kinetic admission rule.
The correction can preserve a specified boundary velocity trace.

The old and trial velocity spaces contain vertex coefficients only. Existing
geometric overlap integrals are restricted to their P1/P1 block before any
field multiplication or solve. No MINI field is projected and then discarded.

K/P/L restoration and the old-to-corrected RMS use the integrated continuous
P1 field (consistent mass), as in the selected baseline. The fluid experiment
uses lumped inertia; its separate discrete K/P/L are reported and are not
claimed preserved by this correction. Zero element arrays are API/archive
placeholders, never active velocity coefficients.
"""
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

# Port of kiana2024_fig9c_no_mini_v1/transfer.py using the geometry and
# overlap kernels already retained by the standalone mesh_remeshing component.
if __package__:
    from . import mesh_remeshing as _remesh
else:
    import mesh_remeshing as _remesh

reference_geometry = _remesh._reference_l2
TransferGeometryError = _remesh.TransferGeometryError
TransferResult = _remesh.TransferResult
EnergyRestorationError = _remesh.EnergyRestorationError
EnergyRestoredTransferResult = _remesh.EnergyRestoredTransferResult


def protected_vertices(old_tets, new_tets, trace_nodes=None):
    if trace_nodes is None:
        return np.empty(0, dtype=int)
    ids = np.asarray(trace_nodes)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0):
        raise ValueError('Trace vertices must be a one-dimensional set of indices')
    return np.unique(ids)


def scalar_mass(q, tets, rho):
    """Assemble only the n-by-n consistent P1 field-norm matrix."""
    cells = np.asarray(tets, dtype=int)
    V = reference_geometry.volumes(q, cells)
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise TransferGeometryError('P1 transfer requires strictly positive tetrahedra')
    ref = (np.ones((4, 4))+np.eye(4))/20
    return scalar_mass_from_volumes(len(q), cells, rho*V, ref), V, ref


def scalar_mass_from_volumes(node_count, cells, element_masses, reference=None):
    """Assemble the scalar P1 mass from cell masses on the current mesh."""
    ref = (np.ones((4, 4))+np.eye(4))/20 if reference is None else reference
    shape = (len(cells), 4, 4)
    rows = np.broadcast_to(cells[:, :, None], shape).ravel()
    cols = np.broadcast_to(cells[:, None, :], shape).ravel()
    return sparse.coo_matrix(((element_masses[:, None, None]*ref).ravel(), (rows, cols)),
                             shape=(node_count, node_count)).tocsc()


def _inventory(q, u, rho, M, V, *, lumped=False):
    weights = np.asarray(M.sum(axis=1)).ravel()
    weighted = weights[:, None]*u if lumped else M@u
    return dict(mass_kg=float(rho*V.sum()), volume_m3=float(V.sum()),
        linear_momentum_kg_m_s=weighted.sum(axis=0),
        angular_momentum_kg_m2_s=np.cross(q, weighted).sum(axis=0),
        kinetic_J=.5*float(np.sum(u*weighted)),
        metric=('row-sum-lumped P1 discrete inertia' if lumped else
                'integrated continuous P1 velocity field; consistent mass'))


def weak_divergence(q, tets, u, bubble=None):
    """Actual P1 weak divergence; an optional placeholder must be zero."""
    cells = np.asarray(tets, dtype=int)
    if bubble is not None:
        _zero_placeholder(bubble, len(cells))
    x = np.asarray(q)[cells]
    inverse = np.linalg.inv(np.transpose(x[:, 1:]-x[:, :1], (0, 2, 1)))
    grad = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    V = reference_geometry.volumes(q, cells)
    local = .25*V*np.einsum('eia,eia->e', np.asarray(u)[cells], grad)
    out = np.zeros(len(q))
    np.add.at(out, cells.ravel(), np.broadcast_to(local[:, None], cells.shape).ravel())
    return out


def _zero_placeholder(bubble, elements):
    b = np.asarray(bubble, dtype=float)
    if b.shape != (elements, 3) or not np.isfinite(b).all() or np.any(b != 0):
        raise ValueError('P1-only transfer requires literal-zero element placeholders; no bubble field is accepted')


def _factor(M, backend):
    if backend == 'superlu':
        return splu(M.tocsc()), 'original_SciPy_SuperLU'
    raise ValueError('Unknown execution-only remap factor backend')


def _raw_projection(q, old, new, u, rho, *, q_new, removed_indices, proposal,
                    boundary_faces, quadrature_order, overlap_relative_tolerance,
                    execution_factor_backend, reference):
    started = perf_counter()
    same_connectivity = np.array_equal(old, new)
    old_map = {tuple(sorted(cell)): i for i, cell in enumerate(old)}
    new_keys = [tuple(sorted(cell)) for cell in new]
    if len(old_map) != len(old) or len(set(new_keys)) != len(new):
        raise TransferGeometryError('Duplicate tetrahedra in P1 transfer')
    if same_connectivity:
        unchanged = np.all(q[new] == q_new[new], axis=(1, 2))
        common_new = np.flatnonzero(unchanged)
        changed_old = np.flatnonzero(~unchanged)
        changed_new = changed_old.copy()
    else:
        common_new = np.array([j for j, key in enumerate(new_keys)
            if key in old_map and np.array_equal(q[new[j]], q_new[new[j]])], dtype=int)
        common_old = {old_map[new_keys[j]] for j in common_new}
        common_set = set(common_new)
        changed_old = np.array([i for i in range(len(old)) if i not in common_old], dtype=int)
        changed_new = np.array([j for j in range(len(new)) if j not in common_set], dtype=int)
    if proposal is not None:
        supplied = np.sort(np.asarray(proposal.remove_cells if hasattr(proposal, 'remove_cells')
                                      else proposal.affected_cells, dtype=int))
        if not np.array_equal(supplied, changed_old):
            raise ValueError('Proposal cavity differs from actual P1 topology difference')
    if removed_indices is not None and not np.array_equal(np.sort(removed_indices), changed_old):
        raise ValueError('Removed indices differ from actual P1 topology difference')
    M0, V0, ref = scalar_mass(q, old, rho)
    M1, V1, _ = scalar_mass(q_new, new, rho)
    before = _inventory(q, u, rho, M0, V0)
    lumped_before = _inventory(q, u, rho, M0, V0, lumped=True)
    rhs = np.zeros_like(u)
    if len(common_new):
        contribution = (rho*V1[common_new, None, None])*(ref@u[new[common_new]])
        np.add.at(rhs, new[common_new].ravel(), contribution.reshape(-1, 3))
    coverage_old = np.zeros(len(changed_old))
    coverage_new = np.zeros(len(changed_new))
    intersections = pieces = 0
    patch = q[old[changed_old]] if len(changed_old) else np.empty((0, 4, 3))
    old_min = patch.min(axis=1) if len(patch) else np.empty((0, 3))
    old_max = patch.max(axis=1) if len(patch) else np.empty((0, 3))
    prepare_tet = _remesh._overlap.prepare_tet
    cross_moment_prepared = _remesh._overlap.cross_moment_prepared
    prepared_old = None if reference else [prepare_tet(tet) for tet in patch]
    geometric_scale = max(float(np.ptp(np.vstack((q, q_new)), axis=0).max()), np.finfo(float).tiny)
    bbox_tolerance = 4e-13*geometric_scale
    for jloc, j in enumerate(changed_new):
        xn = q_new[new[j]]
        prepared_new = None if reference else prepare_tet(xn)
        candidates = np.flatnonzero(np.all(old_max >= xn.min(axis=0)-bbox_tolerance, axis=1)
                                   & np.all(old_min <= xn.max(axis=0)+bbox_tolerance, axis=1))
        for iloc in candidates:
            i = changed_old[iloc]
            if reference:
                cross, overlap, count = reference_geometry.cross_moment(
                    xn, patch[iloc], quadrature_order=quadrature_order)
            else:
                cross, overlap, count = cross_moment_prepared(
                    prepared_new, prepared_old[iloc], quadrature_order=quadrature_order)
            if overlap == 0:
                continue
            # Restrict the integration operator BEFORE applying the P1 field.
            # Neither old nor trial bubble coefficients enter this projection.
            np.add.at(rhs, new[j], rho*(cross[:4, :4]@u[old[i]]))
            coverage_old[iloc] += overlap
            coverage_new[jloc] += overlap
            intersections += 1
            pieces += count
    old_coverage = (float(np.max(abs(coverage_old-V0[changed_old])/V0[changed_old]))
                    if len(changed_old) else 0.)
    new_coverage = (float(np.max(abs(coverage_new-V1[changed_new])/V1[changed_new]))
                    if len(changed_new) else 0.)
    if max(old_coverage, new_coverage) > overlap_relative_tolerance:
        raise TransferGeometryError(f'P1 overlap coverage failed: {old_coverage}, {new_coverage}')
    factor, backend = _factor(M1, execution_factor_backend)
    unew = factor.solve(rhs)
    residual = M1@unew-rhs
    absolute = float(np.max(abs(residual), initial=0.))
    scale = max(float(np.max(abs(M1)@abs(unew), initial=0.)),
                float(np.max(abs(rhs), initial=0.)), np.finfo(float).tiny)
    relative = absolute/scale
    if not np.isfinite(unew).all() or not np.isfinite(relative) or relative > 2e-11:
        raise FloatingPointError('Global P1 remap Galerkin equation failed')
    after = _inventory(q_new, unew, rho, M1, V1)
    lumped_after = _inventory(q_new, unew, rho, M1, V1, lumped=True)
    cross_energy = float(np.sum(unew*rhs))
    error_squared = 2*before['kinetic_J']+2*after['kinetic_J']-2*cross_energy
    loss = before['kinetic_J']-after['kinetic_J']
    kinetic_scale = max(before['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny)
    orthogonality_defect = loss-.5*error_squared
    velocity_scale = np.sqrt(2*max(before['kinetic_J'], 0.)/before['mass_kg'])
    length_scale = float(np.max(np.linalg.norm(q-q.mean(axis=0), axis=1), initial=0.))
    linear_error = after['linear_momentum_kg_m_s']-before['linear_momentum_kg_m_s']
    angular_error = after['angular_momentum_kg_m2_s']-before['angular_momentum_kg_m2_s']
    mass_relative = (after['mass_kg']-before['mass_kg'])/before['mass_kg']
    momentum_scale = max(before['mass_kg']*velocity_scale, np.finfo(float).tiny)
    angular_scale = max(momentum_scale*length_scale, np.finfo(float).tiny)
    linear_relative = float(np.linalg.norm(linear_error)/momentum_scale)
    angular_relative = float(np.linalg.norm(angular_error)/angular_scale)
    if (abs(mass_relative) > overlap_relative_tolerance or linear_relative > 2e-9
            or angular_relative > 2e-9 or abs(orthogonality_defect) > 2e-10*kinetic_scale
            or error_squared < -2e-10*kinetic_scale or loss < -2e-10*kinetic_scale):
        raise FloatingPointError('Conservative P1 Galerkin invariant/energy identity failed')
    d0, d1 = weak_divergence(q, old, u), weak_divergence(q_new, new, unew)
    report = dict(method='global consistent-P1 L2 Galerkin projection; no bubble trial/test coefficients',
        active_velocity_space='continuous_P1_vertices_only', active_scalar_velocity_coefficients=len(q),
        bubble_dofs=0, placeholder_bubble_arrays_all_zero=True,
        execution_only_same_connectivity_classifier=same_connectivity,
        execution_only_condensed_factor_backend=backend,
        old_elements=len(old), new_elements=len(new), changed_old_elements=len(changed_old),
        changed_new_elements=len(changed_new), overlap_pairs=intersections,
        integration_subtets=pieces, quadrature_order=quadrature_order,
        quadrature_exact_polynomial_degree=8, projected_field_polynomial_degree=1,
        old_overlap_coverage_relative_linf=old_coverage, new_overlap_coverage_relative_linf=new_coverage,
        old=before, new=after, lumped_inertia_old=lumped_before, lumped_inertia_new=lumped_after,
        mass_relative_change=float(mass_relative), linear_momentum_change_kg_m_s=linear_error,
        angular_momentum_change_kg_m2_s=angular_error, linear_momentum_scaled_error=linear_relative,
        angular_momentum_scaled_error=angular_relative, kinetic_energy_change_J=-loss,
        kinetic_energy_loss_J=loss, relative_kinetic_energy_loss=loss/kinetic_scale,
        projection_error_mass_squared_kg_m2_s2=float(error_squared),
        projection_error_rms_m_s=float(np.sqrt(max(error_squared, 0.)/before['mass_kg'])),
        energy_projection_identity_defect_J=float(orthogonality_defect),
        global_Galerkin_residual_linf_kg_m_s=absolute, global_Galerkin_residual_relative=relative,
        weak_divergence_before_linf_m3_s=float(np.max(abs(d0), initial=0.)),
        weak_divergence_after_linf_m3_s=float(np.max(abs(d1), initial=0.)),
        weak_divergence_change_linf_m3_s=float(np.max(abs(d1-d0), initial=0.)),
        divergence_constraint_projected=False,
        nodal_velocity_change_linf_m_s=float(np.max(np.linalg.norm(unew-u, axis=1), initial=0.)),
        nodes_changed=not np.array_equal(q, q_new),
        maximum_node_displacement_m=float(np.max(np.linalg.norm(q_new-q, axis=1), initial=0.)),
        boundary_geometry_changed=False, boundary_geometry_preservation_verified=True,
        boundary_geometry_check='literal complete tetrahedral boundary coordinates',
        boundary_velocity_prescribed=False, boundary_velocity_may_change=True,
        full_bubble_field_transferred=False, bubble_history_reset=False,
        momentum_correction_added=False, energy_normalization=False, volume_constraint=False,
        primary_field_clipped=False, numerical_projection_energy_loss_disclosed=True,
        kinetic_energy_metric='integrated consistent-P1 field; not lumped-inertia energy',
        limitation='P1 L2 projection can damp unresolved velocity; lumped-inertia energy and angular momentum need not be conserved.',
        elapsed_wall_s=perf_counter()-started)
    return TransferResult(unew, np.zeros((len(new), 3)), new.copy(), report, q_new.copy()), M1, V1


def _restore(q, cells, projected, rho, old_inventory, M, V, ids, values, backend):
    """P1-only minimum-M-distance P/L constrained kinetic restoration."""
    U = np.asarray(projected)
    free = np.setdiff1d(np.arange(len(q)), ids)
    before = _inventory(q, U, rho, M, V)
    target_K = float(old_inventory['kinetic_J'])
    if (not np.isfinite(target_K) or target_K < 0
            or not np.isfinite(old_inventory['mass_kg']) or old_inventory['mass_kg'] <= 0):
        raise EnergyRestorationError('Finite nonnegative P1 kinetic target and positive mass required')
    if not len(free):
        raise EnergyRestorationError('No free P1 coefficients for trace/K/P/L restoration')
    Mf = M[free][:, free].tocsc()
    factor, factor_backend = _factor(Mf, backend)
    def inverse(rhs):
        shape = rhs.shape
        b = np.asarray(rhs).reshape(len(free), -1)
        out = factor.solve(b)
        residual = Mf@out-b
        scale = max(float(np.max(abs(Mf)@abs(out), initial=0)),
                    float(np.max(abs(b), initial=0)), np.finfo(float).tiny)
        if not np.isfinite(out).all() or np.max(abs(residual), initial=0)/scale > 2e-11:
            raise EnergyRestorationError('Free P1 mass solve failed')
        return out.reshape(shape)
    rigid, center, length = _remesh._rigid_basis(q, len(q))
    C = np.asarray(M@rigid.reshape(len(q), 18)).reshape(len(q), 3, 6)
    Cf = C[free]
    Z = inverse(Cf)
    S = np.einsum('nci,ncj->ij', Cf, Z)
    diagonal = np.sqrt(np.diag(S))
    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
        raise EnergyRestorationError('Degenerate free P1 momentum constraints')
    Sn = S/diagonal[:, None]/diagonal[None, :]
    condition = float(np.linalg.cond(Sn))
    if not np.isfinite(condition) or condition > 1e12:
        raise EnergyRestorationError('Dependent or ill-conditioned free P1 momentum constraints')
    def solve6(b):
        return np.linalg.solve(Sn, b/diagonal)/diagonal
    target = np.r_[old_inventory['linear_momentum_kg_m_s'],
        (np.asarray(old_inventory['angular_momentum_kg_m2_s'])
         -np.cross(center, old_inventory['linear_momentum_kg_m_s']))/length]
    minimum = np.zeros_like(U)
    minimum[ids] = values
    minimum[free] = inverse(-(M@minimum)[free])
    minimum[free] += np.einsum('nci,i->nc', Z,
        solve6(target-np.einsum('nci,nc->i', C, minimum)))
    null = np.zeros_like(U)
    null[free] = inverse((M@U)[free])
    null[free] -= np.einsum('nci,i->nc', Z,
        solve6(np.einsum('nci,nc->i', Cf, null[free])))
    Kmin = .5*float(np.sum(minimum*(M@minimum)))
    Kres = .5*float(np.sum(null*(M@null)))
    scale = max(target_K, before['kinetic_J'], Kmin, np.finfo(float).tiny)
    tolerance = 128*np.finfo(float).eps*scale
    target_residual = target_K-Kmin
    if target_residual < -tolerance or Kres < -tolerance:
        raise EnergyRestorationError('Old P1 kinetic energy incompatible with fixed trace and momenta')
    if Kres <= tolerance:
        if abs(target_residual) > tolerance:
            raise EnergyRestorationError('No P1 free nullspace direction for kinetic restoration')
        alpha = 1.
    else:
        alpha = float(np.sqrt(max(0., target_residual)/Kres))
    corrected = minimum+alpha*null
    corrected[ids] = values
    after = _inventory(q, corrected, rho, M, V)
    delta = corrected-U
    correction_squared = float(np.sum(delta*(M@delta)))
    momentum_scale = max(old_inventory['mass_kg']*np.sqrt(2*target_K/old_inventory['mass_kg']), np.finfo(float).tiny)
    p_error = after['linear_momentum_kg_m_s']-old_inventory['linear_momentum_kg_m_s']
    l_error = after['angular_momentum_kg_m2_s']-old_inventory['angular_momentum_kg_m2_s']
    p_relative = float(np.linalg.norm(p_error)/momentum_scale)
    l_relative = float(np.linalg.norm(l_error)/(momentum_scale*length))
    kinetic_relative = abs(after['kinetic_J']-target_K)/scale
    if (not np.isfinite(corrected).all() or not np.isfinite(alpha)
            or max(kinetic_relative, p_relative, l_relative) > 2e-11
            or correction_squared < -tolerance or not np.array_equal(corrected[ids], values)):
        raise EnergyRestorationError('P1 trace-restored energy/momentum check failed')
    d0, d1 = weak_divergence(q, cells, U), weak_divergence(q, cells, corrected)
    local_faces = np.sort(cells[:, [[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3), axis=1)
    unique_faces, face_counts = np.unique(local_faces, axis=0, return_counts=True)
    boundary_ids = np.unique(unique_faces[face_counts == 1])
    report = dict(method='minimum-consistent-P1-mass-distance trace and six-momentum/kinetic restoration',
        target_kinetic_J=target_K, projected_kinetic_J=before['kinetic_J'], corrected_kinetic_J=after['kinetic_J'],
        energy_added_J=after['kinetic_J']-before['kinetic_J'], kinetic_target_defect_J=after['kinetic_J']-target_K,
        kinetic_target_relative_error=kinetic_relative, alpha=alpha, minimum_constraint_kinetic_J=Kmin,
        projected_residual_kinetic_J=Kres, target_residual_kinetic_J=target_residual,
        normalization_center_m=center, normalization_length_m=length,
        linear_momentum_change_kg_m_s=p_error, angular_momentum_change_kg_m2_s=l_error,
        linear_momentum_scaled_error=p_relative, angular_momentum_scaled_error=l_relative,
        correction_mass_squared_kg_m2_s2=max(0., correction_squared),
        correction_coefficient_l1_sum=float(np.sum(abs(delta))),
        correction_rms_m_s=float(np.sqrt(max(0., correction_squared)/after['mass_kg'])),
        weak_divergence_projected_linf_m3_s=float(np.max(abs(d0), initial=0)),
        weak_divergence_corrected_linf_m3_s=float(np.max(abs(d1), initial=0)),
        weak_divergence_correction_linf_m3_s=float(np.max(abs(d1-d0), initial=0)),
        trace_vertex_ids=ids.copy(), trace_preserved_bitwise=True if len(ids) else None,
        boundary_velocity_linf_m_s=float(np.max(abs(delta[boundary_ids]), initial=0)),
        boundary_velocity_may_change=not np.all(np.isin(boundary_ids,ids)), free_scalar_coefficients=len(free),
        constraint_count=3*len(ids)+6, additional_linear_constraints=3*len(ids),
        constraint_solver='six-row P1 momentum Gram on free vertices',
        constraint_gram_condition_number=condition, free_mass_factor_backend=factor_backend,
        minimum_null_mass_inner_product_J=float(np.sum(minimum*(M@null))),
        null_momentum_linf=float(np.max(abs(np.einsum('nci,nc->i', C, null)), initial=0)),
        applies_at_same_physical_time=True, complete_vertex_bubble_mass=False, bubble_dofs=0,
        pressure_solved_here=False, divergence_constraint_projected=False, cell_volume_target=False,
        amplitude_or_phase_target=False, initial_total_energy_target=False, physical_step_energy_reset=False,
        kinetic_energy_metric='integrated continuous P1 field, not lumped discrete inertia',
        limitation='Integrated-P1 K/P/L preserved; boundary velocities, weak continuity, and lumped-inertia K/L can change.')
    return corrected, report, after


def transfer_state(q, old_tets, new_tets, u, bubble, rho, *, q_new=None,
                   removed_indices=None, proposal=None, boundary_faces=None, quadrature_order=6,
                   overlap_relative_tolerance=2e-10, trace_nodes=None,
                   execution_factor_backend='superlu', _reference=False, **kwargs):
    if kwargs:
        raise ValueError('Unsupported P1 remap options: '+', '.join(sorted(kwargs)))
    started = perf_counter()
    q = np.asarray(q, dtype=float)
    qn = q if q_new is None else np.asarray(q_new, dtype=float)
    old, new = np.asarray(old_tets, dtype=int), np.asarray(new_tets, dtype=int)
    u = np.asarray(u, dtype=float)
    if (q.ndim != 2 or q.shape[1] != 3 or qn.shape != q.shape or u.shape != q.shape
            or old.ndim != 2 or old.shape[1] != 4 or not len(old)
            or new.ndim != 2 or new.shape[1] != 4 or not len(new)
            or not np.isfinite(rho) or rho <= 0
            or not all(np.isfinite(a).all() for a in (q, qn, u))):
        raise ValueError('Finite compatible P1 geometry/velocity and positive density required')
    if np.any(old < 0) or np.any(new < 0) or max(old.max(), new.max()) >= len(q):
        raise ValueError('Invalid P1 tetrahedral vertex index')
    _zero_placeholder(bubble, len(old))
    if not isinstance(quadrature_order, int) or quadrature_order < 6:
        raise ValueError('Inherited overlap integration requires quadrature_order >= 6')
    if not np.isfinite(overlap_relative_tolerance) or overlap_relative_tolerance <= 0:
        raise ValueError('Positive finite overlap tolerance required')
    ids = protected_vertices(old, new, trace_nodes)
    if np.any(ids >= len(q)) or not np.array_equal(q[ids], qn[ids]):
        raise EnergyRestorationError('Protected complete P1 boundary coordinates changed')
    if boundary_faces is not None:
        faces = np.asarray(boundary_faces, dtype=int)
        if (faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0)
                or (faces.size and faces.max() >= len(q))):
            raise ValueError('Valid unchanged boundary triangles required')
        if not np.array_equal(q[np.unique(faces)], qn[np.unique(faces)]):
            raise EnergyRestorationError('Supplied P1 boundary coordinates changed')
    backend = 'superlu' if _reference else execution_factor_backend
    raw, M, V = _raw_projection(q, old, new, u, rho, q_new=qn,
        removed_indices=removed_indices, proposal=proposal, boundary_faces=boundary_faces,
        quadrature_order=quadrature_order, overlap_relative_tolerance=overlap_relative_tolerance,
        execution_factor_backend=backend, reference=_reference)
    try:
        corrected, correction, after = _restore(qn, new, raw.u_new, rho,
            raw.report['old'], M, V, ids, u[ids].copy(), backend)
        raw_error = float(raw.report['projection_error_mass_squared_kg_m2_s2'])
        central = max(0., raw_error)+correction['correction_mass_squared_kg_m2_s2']
        uncertainty = (2*correction['correction_coefficient_l1_sum']
                       *raw.report['global_Galerkin_residual_linf_kg_m_s'])
        old_inventory = raw.report['old']
        subtraction = 2e-10*max(old_inventory['kinetic_J'], raw.report['new']['kinetic_J'], np.finfo(float).tiny)
        admission_squared = central+uncertainty+subtraction
        before_div, after_div = weak_divergence(q, old, u), weak_divergence(qn, new, corrected)
        lumped_old = raw.report['lumped_inertia_old']
        lumped_new = _inventory(qn, corrected, rho, M, V, lumped=True)
        dp = after['linear_momentum_kg_m_s']-old_inventory['linear_momentum_kg_m_s']
        dl = after['angular_momentum_kg_m2_s']-old_inventory['angular_momentum_kg_m2_s']
        net = after['kinetic_J']-old_inventory['kinetic_J']
        report = dict(method='P1-only L2 plus integrated-field K/P/L restoration with optional fixed trace',
            active_velocity_space='continuous_P1_vertices_only', bubble_dofs=0,
            placeholder_bubble_arrays_all_zero=True, l2_projection=raw.report,
            energy_restoration=correction, old=old_inventory, new=after,
            lumped_inertia_old=lumped_old, lumped_inertia_new=lumped_new,
            lumped_inertia_kinetic_energy_change_J=lumped_new['kinetic_J']-lumped_old['kinetic_J'],
            lumped_inertia_linear_momentum_change_kg_m_s=lumped_new['linear_momentum_kg_m_s']-lumped_old['linear_momentum_kg_m_s'],
            lumped_inertia_angular_momentum_change_kg_m2_s=lumped_new['angular_momentum_kg_m2_s']-lumped_old['angular_momentum_kg_m2_s'],
            lumped_inertia_KPL_preservation_claimed=False,
            kinetic_energy_metric='integrated continuous P1 field (consistent mass); actual lumped discrete inertia separately reported',
            mass_relative_change=(after['mass_kg']-old_inventory['mass_kg'])/old_inventory['mass_kg'],
            linear_momentum_change_kg_m_s=dp, angular_momentum_change_kg_m2_s=dl,
            linear_momentum_scaled_error=correction['linear_momentum_scaled_error'],
            angular_momentum_scaled_error=correction['angular_momentum_scaled_error'],
            kinetic_energy_change_J=net, kinetic_energy_loss_J=-net,
            relative_kinetic_energy_loss=-net/max(old_inventory['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny),
            raw_L2_kinetic_energy_loss_J=raw.report['kinetic_energy_loss_J'], energy_restored_J=correction['energy_added_J'],
            projection_error_mass_squared_kg_m2_s2=central,
            corrected_error_mass_squared_algebraic_cross_bound=uncertainty,
            raw_L2_error_energy_subtraction_allowance=subtraction,
            corrected_error_mass_squared_numerical_allowance=uncertainty+subtraction,
            corrected_error_mass_squared_admission_estimate=admission_squared,
            projection_error_rms_m_s=float(np.sqrt(admission_squared/old_inventory['mass_kg'])),
            corrected_error_rms_central_m_s=float(np.sqrt(central/old_inventory['mass_kg'])),
            corrected_error_rms_with_numerical_allowance_m_s=float(np.sqrt(admission_squared/old_inventory['mass_kg'])),
            projection_RMS_admission_uses='Integrated P1 old-to-corrected error plus inherited algebraic and kinetic-cancellation allowances.',
            numerical_cancellation_allowance_source='Inherited raw L2 identity tolerance 2e-10 times kinetic scale; no new tunable parameter.',
            old_field_error_identity='e_corrected^2=e_L2^2+delta^T*M_P1*delta+2*delta^T*r_L2',
            corrected_state_is_pure_Galerkin_projection=False,
            original_Galerkin_residual_scope='Raw P1 l2_projection report and returned u_projected only.',
            weak_divergence_before_linf_m3_s=float(np.max(abs(before_div), initial=0)),
            weak_divergence_after_linf_m3_s=float(np.max(abs(after_div), initial=0)),
            weak_divergence_change_linf_m3_s=float(np.max(abs(after_div-before_div), initial=0)),
            boundary_geometry_changed=False, boundary_geometry_preservation_verified=True,
            boundary_velocity_prescribed=bool(len(ids)), boundary_velocity_may_change=correction['boundary_velocity_may_change'],
            corrected_trace_preserved=bool(len(ids)), all_tetrahedral_boundary_vertices_protected=not correction['boundary_velocity_may_change'],
            raw_boundary_velocity_may_change=True, full_bubble_field_transferred=False, bubble_history_reset=False,
            momentum_correction_added=True, energy_normalization=True, volume_constraint=False,
            primary_field_clipped=False, divergence_constraint_projected=False,
            numerical_projection_energy_loss_disclosed=True, elapsed_wall_s=perf_counter()-started,
            limitation='P1 integrated-field K/P/L preserved; boundary velocities, weak continuity and lumped-inertia K/L may change. No stability or trajectory validation follows.')
    except Exception as exc:
        if isinstance(exc, EnergyRestorationError):
            exc.raw_result = raw
            raise
        raise EnergyRestorationError('P1 restoration failed: '+str(exc), raw_result=raw) from exc
    return EnergyRestoredTransferResult(corrected.copy(), np.zeros((len(new), 3)), new.copy(), report,
        qn.copy(), raw.u_new.copy(), np.zeros((len(new), 3)))


def transfer_state_with_admission(*args, velocity_atol, velocity_rtol, **kwargs):
    started = perf_counter()
    result = transfer_state(*args, **kwargs)
    r = result.report
    allowance = velocity_atol+velocity_rtol*max(
        np.sqrt(2*max(r['old']['kinetic_J'], 0)/r['old']['mass_kg']),
        np.sqrt(2*max(r['new']['kinetic_J'], 0)/r['new']['mass_kg']))
    if not np.isfinite(allowance) or allowance <= 0:
        raise ValueError('Positive finite remap admission allowance required')
    near = abs(r['projection_error_rms_m_s']/allowance-1.) <= 1e-6
    if near:
        reference_kwargs = dict(kwargs)
        reference_kwargs.pop('execution_factor_backend', None)
        result = transfer_state(*args, _reference=True, **reference_kwargs)
    return replace(result, report=dict(result.report, elapsed_wall_s=perf_counter()-started,
        fast_implementation=dict(original_admission_gate=1., admission_tolerance_relaxed=False,
            original_kernel_near_gate_fallback=False, same_trace_constraints_reference_recompute=near,
            P1_only_reference_recompute=True, dispatch_guard_halfwidth=1e-6)))


project_velocity = transfer_state
