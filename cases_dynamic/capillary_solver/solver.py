"""Closed material-mesh advance and shared benchmark execution.

Case drivers provide geometry, material inputs and observation callbacks. The
coupled acceleration and pressure solve lives in time_integral, and time_step_control
handles timestep proposals and acceptance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import partial
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
sys.dont_write_bytecode = True

import numpy as np
from scipy import sparse

if __package__:
    from . import time_step_control as timesteps
    from . import mode_observer, velocity_remap_and_mass, mesh_remeshing, mesh_curvature_initialisation
    from .benchmark_data import (BenchmarkData, CASE_DRIVER_FILES, OUTPUT_ROOT, SOURCE_ROOT,
        _json_default, digest, freeze_sources, signed_volumes, write_json)
    from .cartesian_factor import CachedCartesianLU, CartesianMixedFactor
    from . import time_integral
    from . import force_heron_native
else:
    import time_step_control as timesteps
    import mode_observer, velocity_remap_and_mass, mesh_remeshing, mesh_curvature_initialisation
    from benchmark_data import (BenchmarkData, CASE_DRIVER_FILES, OUTPUT_ROOT, SOURCE_ROOT,
        _json_default, digest, freeze_sources, signed_volumes, write_json)
    from cartesian_factor import CachedCartesianLU, CartesianMixedFactor
    import time_integral
    import force_heron_native


def _max(a):
    return float(np.max(np.abs(a), initial=0.0))


def _relmax(residual, scale):
    ratios = np.divide(abs(residual), scale, out=np.zeros_like(scale), where=scale > 0)
    ratios[(scale == 0) & (residual != 0)] = np.inf
    return _max(ratios)


def _linear_path_minimum(q_old, q_new, cells):
    """Check endpoints and all real interior extrema of each cubic volume."""
    old = q_old[cells]
    delta = q_new[cells] - old
    a, b, c = (old[:, i]-old[:, 0] for i in (1, 2, 3))
    da, db, dc = (delta[:, i]-delta[:, 0] for i in (1, 2, 3))

    def triple(x, y, z):
        return np.einsum('ij,ij->i', x, np.cross(y, z))

    c0 = triple(a, b, c) / 6
    c1 = (triple(da, b, c) + triple(a, db, c) + triple(a, b, dc)) / 6
    c2 = (triple(da, db, c) + triple(da, b, dc) + triple(a, db, dc)) / 6
    c3 = triple(da, db, dc) / 6
    minimum = np.minimum(c0, c0+c1+c2+c3)
    A, B, C = 3*c3, 2*c2, c1
    discriminant = B*B-4*A*C
    real = (A != 0) & (discriminant >= 0)
    stable = -.5*(B+np.copysign(np.sqrt(np.maximum(discriminant, 0)), B))
    with np.errstate(divide='ignore', invalid='ignore'):
        roots = ((stable/A, real), (C/stable, real), (-C/B, (A == 0) & (B != 0)))
    for root, mask in roots:
        ids = np.flatnonzero(mask & np.isfinite(root) & (root > 0) & (root < 1))
        t = root[ids]
        minimum[ids] = np.minimum(minimum[ids], ((c3[ids]*t+c2[ids])*t+c1[ids])*t+c0[ids])
    return float(minimum.min())


@dataclass
class Trial:
    q_new: np.ndarray
    u_new: np.ndarray
    bubble_new: np.ndarray
    snapshot: dict
    diagnostics: dict


class MaterialMeshSolver:
    """Incompressible flow on a tetrahedral mesh with a closed material boundary."""

    def __init__(self, data, *, direct_lu=False, grade_initial_mesh=False,
                 blend_mode='adaptive', initial_mesh=None, check_capillary_power=False,
                 mass_discretization='consistent', cached_lu=False, observer_factory=None,
                 preserve_boundary_trace=False):
        if blend_mode not in ('adaptive', 'explicit', 'implicit'):
            raise ValueError('Expected adaptive, explicit, or implicit blend mode')
        if mass_discretization not in ('lumped', 'consistent'):
            raise ValueError('Expected lumped or consistent P1 mass')
        if direct_lu and cached_lu:
            raise ValueError('Choose direct or cached LU')
        if grade_initial_mesh and initial_mesh is not None:
            raise ValueError('Choose either a new grading or a retained graded release mesh')
        self.data = data
        self.blend_mode = blend_mode
        self.check_capillary_power = check_capillary_power
        self.mass_discretization = mass_discretization
        cfg, a = data.config, data.arrays
        if cfg['boundary']['contact_line'] is not False:
            raise ValueError('A closed material boundary requires an empty contact line')
        self.radius = cfg['geometry']['equivalent_radius_m']
        self.rho, self.mu, self.sigma = (cfg['material'][key] for key in (
            'density_kg_m3', 'dynamic_viscosity_pa_s', 'surface_tension_n_m'))
        self.gravity = np.asarray(cfg['boundary']['gravity_m_s2'])
        self.speed = math.sqrt(self.sigma / (self.rho*self.radius))
        self.cells = a['tetrahedra']
        self.faces = a['free_surface_triangles']
        points, velocity = a['points_m'], a['velocity_m_s']
        start_time = float(a['time_s'])
        reference_points = a.get('observer_reference_points_dimensionless')
        archived_bubble = a.get('bubble_velocity_m_s')
        if archived_bubble is not None and (
                archived_bubble.shape != (len(self.cells), 3) or np.any(archived_bubble != 0)):
            raise ValueError('The supplied initial state contains nonzero or invalid bubble history')
        mesh = initial_mesh
        if grade_initial_mesh:
            if np.any(velocity != 0):
                raise ValueError('Initial mesh grading requires an at-rest release velocity')
            # Candidate B's geometry controls expressed relative to the case radius.
            policy = mesh_curvature_initialisation.GradingPolicy(
                minimum_size_m=0.05 * self.radius,
                maximum_size_m=0.18 * self.radius,
                chord_error_m=0.00125 * self.radius,
                maximum_normal_turn_rad=0.4,
                growth_rate=0.2,
            )
            mesh = mesh_curvature_initialisation.refine_initial_mesh(
                points, self.cells, self.faces, free_faces=self.faces,
                policy=policy, time_s=start_time)
        self.starting_mesh = mesh
        if mesh is not None:
            points, self.cells, self.faces = mesh.points, mesh.tets, mesh.free_faces
            velocity = np.zeros_like(points)
            if reference_points is not None:
                # The surface and its observation weights follow the mesher's node map.
                new_reference = points / self.radius
                new_reference[mesh.boundary_vertex_ids] = reference_points[mesh.source_boundary_ids]
                reference_points = new_reference
        self.surface = np.unique(self.faces)
        boundary = mesh_remeshing.boundary_faces(self.cells)
        if set(map(tuple, np.sort(boundary, axis=1))) != set(map(tuple, np.sort(self.faces, axis=1))):
            raise ValueError('The material surface must cover the full tetrahedral boundary')
        self.edges = self.mesh_edges()
        self.initial = timesteps.AdaptiveState(
            start_time, points, velocity, np.zeros((len(self.cells), 3)))
        self.initial_volume = signed_volumes(self.initial.q, self.cells).sum()
        self.observe_surface = None if observer_factory is None else observer_factory(self, reference_points)
        self.ti = time_integral
        self.calls = dict(native_Heron=0, Blend_time_integral=0)
        self.factor_factory = CachedCartesianLU() if cached_lu else (None if direct_lu else CartesianMixedFactor)
        self.cached_lu = cached_lu
        self.blend = self.ti.ViscousBlendHistory()
        self.use_fixed_remap_trace = preserve_boundary_trace
        meta = data.provenance['archived_run_metadata']
        common = meta.get('common_policy', {})
        tolerances = meta.get('error_tolerances', {})
        self.velocity_rtol = tolerances.get('velocity_relative', common.get('velocity_rtol', 1e-3))
        self.velocity_atol = tolerances.get('velocity_absolute_m_s',
            common.get('velocity_atol_fraction', 1e-4)*self.speed)
        self.remesh_policy = replace(mesh_remeshing.DEFAULT_POLICY, velocity_rtol=self.velocity_rtol,
                                     velocity_atol_fraction=self.velocity_atol/self.speed)
        self.force_rtol = common.get('force_relative_tolerance', 1e-9)
        self.continuity_rtol = common.get('continuity_relative_tolerance', 5e-9)
        self.mixed_rtol = common.get('backward_tolerance', 5e-12)
        self.strain_limit = common.get('maximum_edge_strain', .15)

    def mesh_edges(self):
        return np.unique(np.sort(np.vstack(
            [self.cells[:, [i, j]] for i in range(4) for j in range(i+1, 4)]), axis=1), axis=0)

    def observe(self, state):
        q = state.q
        volumes = signed_volumes(q, self.cells)
        volume = float(volumes.sum())
        row = dict(time_s=state.time, volume_m3=volume, volume_relative_change=volume/self.initial_volume-1,
                   minimum_cell_volume_m3=float(volumes.min()),
                   minimum_mean_ratio=float(mesh_remeshing.geometry.mean_ratio(q, self.cells).min()))
        if self.observe_surface is not None:
            row.update(self.observe_surface(q, volume))
        return row

    def prepare(self, q):
        volumes = signed_volumes(q, self.cells)
        if not np.isfinite(volumes).all() or np.any(volumes <= 1e-30):
            raise timesteps.TrialStateAdmissionError('Invalid assembly tetrahedron')
        mass = np.bincount(self.cells.ravel(), weights=np.repeat(self.rho*volumes/4, 4), minlength=len(q))
        self.calls['native_Heron'] += 1
        heron = force_heron_native.native_vertex_force(q, self.faces, self.sigma)
        kg = self.ti.frozen_cotangent_surface_tension_stiffness(q, self.faces, self.sigma)
        return mass, heron, kg

    def consistent_mass(self, q):
        if self.mass_discretization != 'consistent':
            return None
        assembled_mass, _, _ = velocity_remap_and_mass.scalar_mass(q, self.cells, self.rho)
        # Remove accumulation roundoff between symmetric sparse entries.
        return (assembled_mass + assembled_mass.T)*0.5

    def release_acceleration(self):
        q = self.initial.q
        mass, heron, _ = self.prepare(q)
        return self.ti.release_acceleration_from_rest(
            points=q, tets=self.cells, velocities_m_s=self.initial.u,
            external_forces_n=heron+mass[:, None]*self.gravity, masses_kg=mass,
            consistent_p1_mass_kg=self.consistent_mass(q),
            enforce_exact_axisymmetry=False, pressure_stabilization_method='p1')

    def step(self, state, h):
        q, old = state.q, state.u
        mass, heron, kg = self.prepare(q)
        mass_matrix = self.consistent_mass(q)
        gravity = mass[:, None]*self.gravity
        cox = np.zeros_like(q)  # Empty contact-line set.
        args = dict(self.ti.CASE175_BLEND_DEFAULTS)
        cache = {}
        args.update(points=q, tets=self.cells, velocities_m_s=old,
            external_forces_n=heron+gravity+cox, masses_kg=mass, viscosity_pa_s=self.mu,
            dt_s=h, additional_stiffness_n_s_m=h*kg,
            enforce_exact_axisymmetry=False,
            pressure_stabilization_method='p1', mini_bubble_consistent_momentum=False,
            pressure_stabilization_coefficient=0.,
            blend_mode=self.blend_mode, blend_density_kg_m3=self.rho,
            blend_characteristic_length_m=self.radius, blend_surface_tension_n_m=self.sigma,
            blend_viscous_history=self.blend if self.blend_mode == 'adaptive' else None,
            linear_system_cache=cache,
            mixed_factor_factory=self.factor_factory)
        if mass_matrix is not None:
            args['consistent_p1_mass_kg'] = mass_matrix
        self.calls['Blend_time_integral'] += 1
        u, pressure, viscous = self.ti.implicit_tetra_stokes_acceleration_pressure(**args)
        snap = cache['implicit_acceleration_snapshot']
        decision = cache['blend_policy_decision']
        new = q+h*u
        strain = timesteps.trial_edge_strain(q, self.edges, u, h)
        path_min = _linear_path_minimum(q, new, self.cells)
        if not np.isfinite(path_min) or path_min <= 1e-30 or strain > self.strain_limit:
            raise timesteps.TrialStateAdmissionError(
                f'Inadmissible material step: path volume {path_min:g} m3, edge strain {strain:g}')
        numerical = -decision['blend_beta_gamma']*h*np.asarray(kg@u.ravel()).reshape(q.shape)
        physical = dict(Heron=heron, gravity=gravity, Cox=cox,
                        Cauchy=viscous.cauchy_force_n, pressure=pressure.pressure_force_n)
        acceleration = snap['implicit_nodal_acceleration_in_constraint_space_m_s2']
        inertia = mass[:, None]*acceleration if mass_matrix is None else mass_matrix@acceleration
        balance = inertia-sum(physical.values())-numerical
        force_relative = _max(balance)/max(_max(inertia), _max(numerical),
                                           *map(_max, physical.values()), np.finfo(float).tiny)
        name = 'implicit_mixed_acceleration_system'
        matrix = sparse.csr_matrix((snap[name+'_data'], snap[name+'_indices'], snap[name+'_indptr']),
                                   shape=tuple(snap[name+'_shape']))
        x, rhs = snap['implicit_mixed_acceleration_pressure_solution'], snap['implicit_mixed_acceleration_rhs']
        mixed_relative = _relmax(matrix@x-rhs, abs(matrix)@abs(x)+abs(rhs))
        B = matrix[q.size:, :q.size]/h
        P = matrix[q.size:, q.size:]
        p = pressure.pressure_pa
        continuity = B@u.ravel()+P@p
        continuity_scale = abs(B)@abs(old.ravel())+h*(abs(B)@abs(x[:q.size]))+abs(P)@abs(p)
        continuity_relative = _relmax(continuity, continuity_scale)
        if (not np.isfinite([mixed_relative, force_relative, continuity_relative]).all()
                or mixed_relative > self.mixed_rtol or force_relative > self.force_rtol
                or continuity_relative > self.continuity_rtol):
            raise timesteps.TrialStateAdmissionError(
                f'Mixed/force/continuity residual gate: {mixed_relative:g}/{force_relative:g}/{continuity_relative:g}')
        snap.update(assembly_time_s=np.asarray(state.time), pressure_pa=p.copy(),
                    solved_endpoint_q=new, solved_endpoint_u=u,
                    pressure_mini=np.asarray(False), exact_axisymmetry=np.asarray(False),
                    force_Fnum_uN=numerical*1e6, force_balance_residual_uN=balance*1e6,
                    physical_force_sum_uN=sum(physical.values())*1e6,
                    **{'force_'+key+'_uN': value*1e6 for key, value in physical.items()})
        diag = dict(physical_h_s=h, material_edge_strain_increment=strain,
            minimum_path_cell_volume_m3=path_min, cox_force_active=False,
            Cox_force_linf_uN=0., pressure_mini=False, exact_axisymmetry=False,
            pressure_regularization_min_m3_s_pa=float(np.min(-P.diagonal())),
            velocity_dofs=q.size, pressure_dofs=len(q), physical_bubble_history_advanced=False,
            force_relative=force_relative, mixed_backward_error=mixed_relative,
            continuity_relative=continuity_relative, force_balance_residual_uN=_max(balance)*1e6,
            Fnum_linf_uN=_max(numerical)*1e6, **decision)
        if self.factor_factory is not None:
            factor = cache['factorizations_cached'][-1]['factor']
            if self.cached_lu:
                diag.update(linear_cached_lu_solves=factor.cached_lu_solves,
                            linear_fresh_lu_factorizations=factor.fresh_factorizations,
                            linear_full_lu_fallback_solves=factor.fallback_solves)
            else:
                diag.update(linear_schur_preconditioned_solves=factor.schur_solves,
                            linear_preconditioned_gmres_solves=factor.gmres_solves,
                            linear_full_lu_fallback_solves=factor.fallback_solves)
        if self.check_capillary_power:
            capillary_power, viscous_power = timesteps.capillary_and_viscous_power(u, numerical, q, self.cells, self.mu)
            diag.update(capillary_correction_power_w=capillary_power, physical_viscous_power_w=viscous_power)
        return Trial(new, u, np.zeros_like(state.bubble), snap, diag)

    def remesh(self, state):
        transfer = partial(velocity_remap_and_mass.transfer_state_with_admission,
                           trace_nodes=self.surface if self.use_fixed_remap_trace else None)
        mesh_state = mesh_remeshing.RemeshState(state.time, state.q, state.u, state.bubble, self.cells, self.faces)
        result, events = mesh_remeshing.remesh(mesh_state, self.rho, self.speed,
            policy=self.remesh_policy, unconstrained_transfer=transfer)
        if not np.array_equal(self.cells, result.tets):
            self.cells = result.tets
            self.edges = self.mesh_edges()
        return timesteps.AdaptiveState(result.time, result.q, result.u, result.bubble), events

    def disclose(self, acceptance, remesh_interval):
        initial_state = dict(self.data.config['initial'])
        if self.starting_mesh is not None:
            initial_state['geometry_source'] = 'curvature_graded_initial_interior'
            initial_state['run_checkpoint'] = 'mesh_states/step_00000000.npz'
        return dict(
            initial_state=initial_state, material=self.data.config['material'], blend_mode=self.blend_mode,
            initial_mesh_grading=self.starting_mesh.report if self.starting_mesh is not None else None,
            archived_baseline_formulation=self.data.config['run']['baseline_formulation'],
            pressure='Unrestricted Cartesian continuous P1/P1. No MINI pressure block, bubble momentum or velocity constraints.',
            pressure_regularization='Only epsilon*I in continuity: max(1e-12*max(mean(abs(diag(B*diag(1/diag(H_ref))*B.T))),1e-30),1e-30); H_ref uses row-sum lumped inertia for this scale in either mass mode; Brezzi-Pitkaranta coefficient zero.',
            physical_terms='ddgclib Heron, coupled -B.T*p, symmetric-gradient Cauchy viscosity, declared gravity; Cox identically zero (no contact line).',
            native_Heron_source=force_heron_native.provenance(),
            inertia=('Consistent P1 mass rho*V*(1+delta_ij)/20 per tetrahedron, reassembled on the old geometry.'
                     if self.mass_discretization == 'consistent' else
                     'Lumped P1 nodal mass rho*sum(V/4), positive raw masses without a floor.'),
            time_integrator='Caprise time_integral Blend acceleration kernel, then u_new=u_old+h*a and x_new=x_old+h*u_new.',
            linear_solve=('Previous sparse LU for refinement of the current matrix, with componentwise residual checks and fresh direct LU fallback.'
                if self.cached_lu else 'Direct sparse LU' if self.factor_factory is None else
                'Solve unchanged full mixed matrix with block Schur preconditioning and componentwise residual checks; full sparse LU fallback.'),
            cauchy='-K_mu*((1-theta_mu)*u_old+theta_mu*u_new)',
            numerical_force='Fnum=-beta_gamma*h*K_gamma*u_new with the separate frozen cotangent stiffness. Enters the solve; excluded from physical_force_sum.',
            blend_weights=('Separate geometry-based weights with discrete stiffness floors and viscous weight history.'
                           if self.blend_mode == 'adaptive' else
                           f'Both weights fixed at {0 if self.blend_mode == "explicit" else 1}.'),
            mesh_transport='Material drift W=u_new, so no relative physical-step ALE force. No reservoir, wall reaction, volume correction or field filter.',
            remesh=dict(policy=asdict(self.remesh_policy), check_interval_s=remesh_interval,
                method='Same-time interior flips/rezoning; P1-only L2 and integrated-field kinetic/linear/angular momentum restoration',
                trace_velocity_preserved=self.use_fixed_remap_trace, pressure_resolved=False,
                note='Remap may change divergence and lumped-inertia kinetic/angular momentum. Geometry of the exterior is preserved.'),
            acceptance=dict(acceptance, mixed_backward=self.mixed_rtol,
                force_relative=self.force_rtol, continuity_relative=self.continuity_rtol,
                min_cell_volume_m3=1e-30, maximum_material_edge_strain=self.strain_limit),
            old_results_reused=False, scientific_schedules_used=False)


def _record(stream, row):
    stream.write(json.dumps(row, default=_json_default, allow_nan=False)+'\n')
    stream.flush()


def _save_npz(path, **arrays):
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)


def run_case(case_id, *, observer_factory, out_dir=None, final_time_s=None, data_dir=None,
             log_every=25, direct_lu=False, grade_initial_mesh=False, preserve_boundary_trace=False,
             blend_mode='adaptive', retained_mesh_loader=None, graded_initial_run=None, fixed_timestep_s=None,
             mass_discretization='consistent', cached_lu=False):
    data = BenchmarkData.load(case_id, data_dir)
    mesh = None
    if graded_initial_run is not None:
        if retained_mesh_loader is None:
            raise ValueError('A retained release requires its benchmark mesh loader')
        mesh = retained_mesh_loader(data, graded_initial_run)
    fixed_grid = fixed_timestep_s is not None
    check_capillary_power = blend_mode == 'adaptive'
    case = MaterialMeshSolver(data, direct_lu=direct_lu, grade_initial_mesh=grade_initial_mesh,
                              blend_mode=blend_mode, initial_mesh=mesh, check_capillary_power=check_capillary_power,
                              mass_discretization=mass_discretization, cached_lu=cached_lu,
                              observer_factory=observer_factory, preserve_boundary_trace=preserve_boundary_trace)
    state = case.initial
    settings = data.config['run']
    final = settings['end_time_s'] if final_time_s is None else final_time_s
    if not math.isfinite(final) or not state.time < final <= settings['end_time_s'] or log_every < 1:
        raise ValueError('Use a positive log cadence and a final time inside the benchmark horizon')
    remesh_interval = settings.get('remesh_check_interval_s', settings['sample_interval_s'])
    if fixed_grid:
        timesteps.validate_fixed_timestep(fixed_timestep_s,
            (final-state.time, settings['sample_interval_s'], settings['checkpoint_interval_s'], remesh_interval),
            minimum_dt_s=settings['minimum_macro_dt_s'], maximum_dt_s=settings['maximum_macro_dt_s'])
    out = (OUTPUT_ROOT/case_id/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
           if out_dir is None else Path(out_dir).expanduser().resolve())
    if out == SOURCE_ROOT or SOURCE_ROOT in out.parents:
        raise ValueError('Keep solver outputs outside the solver source directory')
    out.mkdir(parents=True, exist_ok=False)
    checkpoints = out/'mesh_states'
    checkpoints.mkdir()
    source_files = [Path(__file__), SOURCE_ROOT/'benchmark_data.py', SOURCE_ROOT/'cartesian_factor.py']
    source_files.extend(Path(module.__file__) for module in (
        timesteps, time_integral, mesh_remeshing, velocity_remap_and_mass, mode_observer, force_heron_native, mesh_curvature_initialisation))
    entry_point = SOURCE_ROOT/CASE_DRIVER_FILES[case_id]
    if entry_point.is_file():
        source_files.append(entry_point)
    write_json(out/'source_manifest.json', freeze_sources(out, source_files))
    data.freeze(out)
    bounds = dict(maximum_dt_s=settings['maximum_macro_dt_s'], strain_limit=case.strain_limit,
                  minimum_dt_s=settings['minimum_macro_dt_s'])
    if fixed_grid:
        # Mesh studies compute a common physical grid from all release meshes.
        controller = timesteps.DeformationTimestepController(
            fixed_timestep_s, fixed_timestep_s=fixed_timestep_s, **bounds)
        startup = dict(method='fixed_grid', fixed_timestep_s=fixed_timestep_s)
    else:
        # Moving input fields can supply a velocity-only deformation bound.
        acceleration = None if np.any(state.u) else case.release_acceleration()
        controller = timesteps.DeformationTimestepController.from_release(
            state.q, case.edges, state.u, acceleration, **bounds)
        startup = controller.release
        controller.propose(state.time, state.time+min(settings['sample_interval_s'],
                                                    settings['checkpoint_interval_s']), final)
    proposed = controller.dt_s
    timestep = ('time_step_control.DeformationTimestepController (edge deformation, 1x capillary power)'
                if check_capillary_power else 'time_step_control.DeformationTimestepController (edge deformation)')
    if fixed_grid:
        timestep = ('time_step_control.DeformationTimestepController (fixed grid, 1x capillary power)'
                    if check_capillary_power else 'time_step_control.DeformationTimestepController (fixed grid)')
    acceptance = dict(controller=timestep, initial_dt_s=proposed, timestep_startup=startup,
                      maximum_dt_s=controller.maximum_dt_s, timestep_levels_s=controller.levels_s,
                      growth_strain_target=controller.growth_strain_target,
                      estimator='Maximum relative edge displacement from one trial step')
    if fixed_grid:
        acceptance['fixed_physical_dt_s'] = fixed_timestep_s
    acceptance['capillary_power_ceiling_factor'] = 1.0 if check_capillary_power else None
    if check_capillary_power:
        acceptance['near_explicit_capillary_weight'] = timesteps.NEAR_EXPLICIT_CAPILLARY_WEIGHT
    write_json(out/'active_model_disclosure.json', case.disclose(acceptance, remesh_interval))
    sample_interval = settings['sample_interval_s']
    checkpoint_interval = settings['checkpoint_interval_s']
    next_sample, next_checkpoint = state.time+sample_interval, state.time+checkpoint_interval
    next_remesh = state.time+remesh_interval
    meta = dict(case=case_id, status='running', requested_horizon_s=final,
        full_benchmark_horizon_s=settings['end_time_s'], old_results_reused=False,
        timestep=timestep, initial_dt_s=proposed, timestep_startup=startup,
        blend_mode=blend_mode, mass_discretization=mass_discretization,
        linear_solver='cached_lu' if cached_lu else 'direct_lu' if direct_lu else 'schur',
        scientific_schedules_used=False,
        pressure_mini_and_axisymmetry='disabled_for_closed_material_mesh',
        initial_mesh_grading=case.starting_mesh is not None,
        initial_vertices=len(state.q), initial_tetrahedra=len(case.cells))
    if fixed_grid:
        meta['fixed_physical_dt_s'] = fixed_timestep_s
    meta['capillary_power_ceiling_factor'] = 1.0 if check_capillary_power else None
    observed = [case.observe(state)]
    started = time.monotonic()
    stop = []
    handlers = {sig: signal.signal(sig, lambda signum, _: stop.append(signum))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    last_trial = None
    remesh_commits = 0
    remesh_trials = 0

    def progress():
        meta.update(completed_time_s=state.time, elapsed_wall_s=time.monotonic()-started,
            accepted_intervals=controller.accepted_intervals, accepted_steps=controller.accepted_physical_steps,
            rejected_intervals=controller.rejected_intervals, attempted_intervals=controller.attempted_intervals,
            attempted_solver_calls=controller.attempted_solver_calls, proposed_macro_h_s=proposed,
            remesh_commits=remesh_commits, remesh_trials=remesh_trials,
            direct_component_calls=dict(case.calls),
            last_diagnostics=last_trial.diagnostics if last_trial else {})
        write_json(out/'live_progress.json', meta)

    def checkpoint(path, trial):
        primary = trial.snapshot if trial else {}
        # Use explicit accepted fields when a subsequent remap changed the mesh.
        _save_npz(path, **dict(primary, time_s=np.asarray(state.time), q=state.q, u=state.u,
            bubble=state.bubble, tets=case.cells, faces=case.faces, next_macro_h_s=np.asarray(proposed),
            next_sample_s=np.asarray(next_sample), next_checkpoint_s=np.asarray(next_checkpoint),
            next_remesh_s=np.asarray(next_remesh), viscosity_history=np.asarray(json.dumps(vars(case.blend))),
            accepted_steps=np.asarray(controller.accepted_physical_steps)))

    checkpoint(checkpoints/'step_00000000.npz', None)
    progress()
    write_json(out/'meta.json', meta)
    with ((out/'attempts.jsonl').open('w') as attempts,
          (out/'scalars.jsonl').open('w') as scalars, (out/'remaps.jsonl').open('w') as remaps):
        _record(scalars, dict(step=0, **observed[0]))
        try:
            while state.time < final and not stop:
                target = min(final, next_sample, next_checkpoint)
                if final-target <= 8*np.spacing(final):
                    target = final
                try:
                    next_state, trial, record = controller.attempt_step(
                        state, target, case.step, check_capillary_power=check_capillary_power)
                except timesteps.AdaptationLimitError as exc:
                    _record(attempts, exc.outcome)
                    raise
                proposed = record['next_macro_dt']
                _record(attempts, record)
                if not record['accepted']:
                    if blend_mode == 'adaptive':
                        case.blend.reject()
                    progress()
                    continue
                state, last_trial = next_state, trial
                if blend_mode == 'adaptive':
                    case.blend.accept(trial.diagnostics)
                if state.time >= next_remesh-8*np.spacing(next_remesh):
                    state, events = case.remesh(state)
                    for event in events:
                        _record(remaps, event)
                    remesh_commits += sum(event['accepted'] for event in events)
                    remesh_trials += len(events)
                    next_remesh = state.time+remesh_interval
                sample = state.time >= next_sample-8*np.spacing(next_sample)
                if sample or state.time == final:
                    observed.append(case.observe(state))
                    _record(scalars, dict(step=controller.accepted_physical_steps, **observed[-1]))
                    if sample:
                        next_sample = (round(next_sample/sample_interval)+1)*sample_interval
                save = state.time >= next_checkpoint-8*np.spacing(next_checkpoint)
                if save:
                    next_checkpoint = (round(next_checkpoint/checkpoint_interval)+1)*checkpoint_interval
                if save or controller.accepted_intervals <= 2 or state.time == final:
                    checkpoint(checkpoints/f'step_{controller.accepted_physical_steps:08d}.npz', last_trial)
                if os.environ.get('CAPILLARY_SUITE_OUTPUT') and controller.accepted_physical_steps == 10:
                    from plot_droplet_runs import write_progress_panels
                    write_progress_panels(out)
                progress()
                n = controller.accepted_intervals
                if n <= 4 or n % log_every == 0 or state.time == final:
                    print(f'[progress] {case_id} t={state.time:.12g}/{final:g}s, {n} accepted, '
                          f'{controller.rejected_intervals} rejected, h_next={proposed:.4g}s, '
                          f'wall={meta["elapsed_wall_s"]:.1f}s', flush=True)
            meta['status'] = 'complete' if state.time == final else 'interrupted_after_complete_interval'
        except Exception as exc:
            meta.update(status='failed', error=str(exc), traceback=traceback.format_exc())
            raise
        finally:
            try:
                if observed[-1]['time_s'] < state.time:
                    observed.append(case.observe(state))
                    _record(scalars, dict(step=controller.accepted_physical_steps, **observed[-1]))
                checkpoint(out/'final.npz', last_trial)
                meta['final_observables'] = observed[-1]
                meta['reference_comparison'] = data.compare(out, observed)
            finally:
                progress()
                write_json(out/'meta.json', meta)
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
    return meta


def main(case_id, argv=None, *, observer_factory, retained_mesh_loader=None, preserve_boundary_trace=False):
    parser = argparse.ArgumentParser(description=f'{case_id}: Cartesian material-mesh benchmark')
    parser.add_argument('--data-dir', help='Benchmark input directory (defaults to data/ beside this file)')
    parser.add_argument('--out-dir')
    parser.add_argument('--final-time-s', type=float)
    parser.add_argument('--fixed-timestep-s', type=float,
                        help='Use a common fixed grid with the 1x capillary-power acceptance check')
    parser.add_argument('--mass-discretization', choices=('lumped', 'consistent'), default='consistent',
                        help='P1 inertial mass assembly')
    parser.add_argument('--log-every', type=int, default=25)
    mesh_options = parser.add_mutually_exclusive_group()
    mesh_options.add_argument('--grade-initial-mesh', action='store_true',
                              help='Build a curvature-graded initial interior with the saved surface')
    if retained_mesh_loader is not None:
        mesh_options.add_argument('--graded-initial-run',
                                  help='Use the archived graded release mesh as the initial geometry')
    parser.add_argument('--blend-mode', choices=('adaptive', 'explicit', 'implicit'),
                        default='adaptive', help='Viscous and capillary time-integration weights')
    linear_options = parser.add_mutually_exclusive_group()
    linear_options.add_argument('--direct-lu', action='store_true',
                                help='Use direct LU for the same mixed matrix (comparison/debugging)')
    linear_options.add_argument('--cached-lu', action='store_true',
                                help='Use residual-checked LU reuse for the current mixed matrix')
    result = run_case(case_id, observer_factory=observer_factory, retained_mesh_loader=retained_mesh_loader,
                      preserve_boundary_trace=preserve_boundary_trace, **vars(parser.parse_args(argv)))
    print(json.dumps(result, indent=2, default=_json_default))
    return 0 if result['status'] == 'complete' else 1
