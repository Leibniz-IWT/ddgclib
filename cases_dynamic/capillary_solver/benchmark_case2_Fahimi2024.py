#!/usr/bin/env python3
"""Run Fahimi 2024 Figure 6(a), its --mesh-study, or the legacy --figure 9c case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

if __package__:
    from . import solver
    from .benchmark_data import BenchmarkStudy, frozen_case_driver, publication_droplet_mesh
else:
    import solver
    from benchmark_data import BenchmarkStudy, frozen_case_driver, publication_droplet_mesh

import numpy as np
from scipy import sparse


CASE_IDS = {'6a': 'Fahimi2024_Fig6a', '9c': 'Fahimi2024_Fig9c'}
LEVELS = {'coarse': 4, 'fine': 8}
RUNS = (('fine', 'fine', 'adaptive'), ('fine_implicit', 'fine', 'implicit'),
        ('fine_explicit', 'fine', 'explicit'), ('coarse', 'coarse', 'adaptive'))
SAMPLE_INTERVAL_S = 20e-6


PUBLICATION_STUDY = dict(
    case=CASE_IDS['6a'], reference_label='Fahimi et al. CFD',
    ylabel=r'Projected area $A_{\rm proj}/(\pi R^2)$',
)


def _read_json(path):
    return json.loads(path.read_text())


def _update_config(text, updates):
    """Change the named values while retaining the rest of the frozen case input."""
    for table, fields in updates.items():
        pattern = rf'(?ms)(^\[{table}\]\n)(.*?)(?=^\[|\Z)'
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f'The benchmark input has no [{table}] table')
        body = match[2].rstrip()
        for key, value in fields.items():
            line = f'{key} = {json.dumps(value)}'
            body, count = re.subn(rf'(?m)^{key}\s*=.*$', line, body)
            if count == 0:
                body += '\n'+line
        text = text[:match.start(2)] + body+'\n\n' + text[match.end(2):]
    return text.rstrip()+'\n'


def _mesh_inputs(seed, root, frequency, horizon, release_updates, release_provenance, *, publication=False):
    mesh_tools = solver.mesh_curvature_initialisation
    radius = seed.config['geometry']['equivalent_radius_m']
    aspect = seed.config['initial']['nominal_aspect_ratio']
    if seed.config['initial']['time_s'] != 0. or np.any(seed.arrays['velocity_m_s']):
        raise ValueError('The matched ellipsoid study requires an at-rest release at t=0')
    target_volume = 4*math.pi*radius**3/3
    if publication:
        mesh = publication_droplet_mesh(seed, frequency, aspect)
        points, cells, faces = (mesh[k] for k in ('points_m', 'tetrahedra', 'free_surface_triangles'))
        reference = mesh['observer_reference_points_dimensionless']
        size, mesher = float(mesh['sizing_length_m']), str(mesh['gmsh_version'])
    else:
        mesh, size = mesh_tools.geodesic_volume_mesh(radius, frequency)
        mesher = mesh['report']['gmsh_version']
        sphere, cells, faces = (mesh[name] for name in ('q_reference', 'tets', 'faces'))
        stretch = np.array([aspect**(-1/3), aspect**(-1/3), aspect**(2/3)])
        points = sphere*stretch
        scale = (target_volume/solver.signed_volumes(points, cells).sum())**(1/3)
        points *= scale
        volumes = solver.signed_volumes(points, cells)
        points -= np.average(points[cells].mean(axis=1), weights=volumes, axis=0)
        reference = sphere*scale/radius
    geometry = mesh_tools.assess(points, cells, faces)
    if geometry['status'] != 'GEOMETRY_VALID_STATIC_ELIGIBLE':
        raise ValueError(f'Invalid release mesh for {seed.case_id} at frequency {frequency}')
    geometry.update(geodesic_frequency=frequency, sizing_length_m=size, target_volume_m3=target_volume,
                    prescribed_axial_aspect_ratio=aspect, volume_mesher=mesher, frozen_release_mesh=publication)

    case = seed.case_id
    packet = root/case
    packet.mkdir(parents=True)
    geometry_file = seed.config['initial']['file']
    np.savez_compressed(packet/geometry_file, points_m=points, tetrahedra=cells, free_surface_triangles=faces,
                        velocity_m_s=np.zeros_like(points), time_s=np.asarray(0.),
                        observer_reference_points_dimensionless=reference)
    updates = dict(geometry=dict(vertices=len(points), tetrahedra=len(cells)),
                   initial=dict(geometry_source='geodesic_tetrahedral_prolate_ellipsoid'),
                   run=dict(end_time_s=horizon, sample_interval_s=SAMPLE_INTERVAL_S,
                            checkpoint_interval_s=200e-6, remesh_check_interval_s=40e-6))
    provenance = dict(seed.provenance, mesh_study_release=geometry, parent_input_hashes=seed.manifest)
    updates.update(release_updates or {})
    provenance.update(release_provenance or {})
    config = (seed.root/case/'case.toml').read_text()
    (packet/'case.toml').write_text(_update_config(config, updates))
    provenance_file = seed.config['provenance_file']
    solver.write_json(packet/provenance_file, provenance)
    for relative in seed.manifest:
        target = root/relative
        if not target.is_file():
            shutil.copyfile(seed.root/relative, target)
    solver.write_json(root/'manifest.json', dict(schema_version=1, files_sha256={
        p.relative_to(root).as_posix(): solver.digest(p) for p in sorted(packet.iterdir())}))
    return dict(geometry, nodes=len(points), tetrahedra=len(cells))


def _release_limits(case):
    nodal_mass, _, capillary = case.prepare(case.initial.q)
    q, cells = case.initial.q, case.cells
    if case.mass_discretization == 'consistent':
        assembled, _, _ = solver.velocity_remap_and_mass.scalar_mass(q, cells, case.rho)
        mass = (assembled+assembled.T)*0.5
    else:
        mass = sparse.diags(nodal_mass, format='csr')

    largest = solver.timesteps.largest_generalized_eigenvalue
    omega = math.sqrt(largest(capillary[::3, ::3], mass))
    viscosity = case.ti.tetra_viscous_stiffness_matrix(q, cells, case.mu, viscous_form='symmetric_gradient')
    rate = largest(viscosity, sparse.kron(mass, sparse.eye(3), format='csr'))
    geometry_rate = math.sqrt(case.sigma/(case.rho*case.radius**3))
    capillary_limit = solver.timesteps.near_explicit_ceiling(omega, geometry_rate, zero_stability_floor=True)
    # Sufficient explicit kick-drift release bound: h² omega² + 2 h rate <= 4.
    mixed_limit = solver.timesteps.explicit_kick_drift_ceiling(rate, omega)
    return dict(capillary_frequency_s_inv=omega, viscous_rate_s_inv=rate,
                capillary_ceiling_s=capillary_limit, explicit_mixed_ceiling_s=mixed_limit,
                initial_timestep_ceiling_s=min(capillary_limit, mixed_limit))


def _prepare_case(root, case_id, mass_discretization, release_updates, release_provenance, *, publication=False):
    root.mkdir()
    seed = solver.BenchmarkData.load(case_id)
    settings = seed.config['run']
    # Round up to the exact output clock, retaining every original comparison time.
    horizon = round(math.ceil(settings['end_time_s']/SAMPLE_INTERVAL_S)*SAMPLE_INTERVAL_S, 12)
    meshes = {}
    for level, frequency in LEVELS.items():
        inputs = root/'mesh_inputs'/level
        mesh = _mesh_inputs(seed, inputs, frequency, horizon, release_updates, release_provenance,
                            publication=publication)
        datum = solver.BenchmarkData.load(case_id, inputs)
        mesh.update(_release_limits(solver.MaterialMeshSolver(datum, mass_discretization=mass_discretization)))
        meshes[level] = mesh
        print(f'{case_id} {level}: {mesh["nodes"]:,} vertices, {mesh["tetrahedra"]:,} tetrahedra, '
              f'release ceiling {mesh["initial_timestep_ceiling_s"]*1e6:.3g} us', flush=True)
    timestep = solver.timesteps.initial_fixed_timestep(
        [mesh['initial_timestep_ceiling_s'] for mesh in meshes.values()], SAMPLE_INTERVAL_S,
        minimum_dt_s=settings['minimum_macro_dt_s'], maximum_dt_s=settings['maximum_macro_dt_s'])
    study = dict(case=case_id, status='prepared', meshes=meshes, mass_discretization=mass_discretization,
                 linear_solver='cached_lu', fixed_timestep_s=timestep, horizon_s=horizon,
                 original_horizon_s=settings['end_time_s'], remesh_check_interval_s=40e-6,
                 sample_interval_s=SAMPLE_INTERVAL_S, capillary_power_ceiling_factor=1.0)
    solver.write_json(root/'mesh_study.json', study)
    print(f'{case_id} common timestep {timestep*1e6:g} us through {horizon*1e3:g} ms', flush=True)
    return study


def _solve(root, source, study, name, level, mode):
    case = study['case']
    run = root/name
    if run.is_dir():
        meta = _read_json(run/'meta.json')
        if meta['status'] != 'complete':
            raise ValueError(f'An incomplete run already exists at {run}')
        return meta
    cmd = [sys.executable, '-B', str(frozen_case_driver(source, case)), '--out-dir', str(run),
           '--data-dir', str(root/'mesh_inputs'/level), '--fixed-timestep-s', repr(study['fixed_timestep_s']),
           '--mass-discretization', study['mass_discretization'], '--cached-lu', '--blend-mode', mode, '--log-every', '100']
    log_path = root/f'{name}.log'
    with log_path.open('x') as log:
        print(f'Starting {case} {name}', flush=True)
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{case} {name} failed. See {log_path}')
    print(f'Completed {case} {name}', flush=True)
    return _read_json(run/'meta.json')


def _plot_results(root, study, reference_label, ylabel):
    if __package__:
        from .plot_droplet_runs import NEATPLOT_STYLE, plt, read_log
    else:
        from plot_droplet_runs import NEATPLOT_STYLE, plt, read_log

    case = study['case']
    horizon, h = study['horizon_s'], study['fixed_timestep_s']
    seed = solver.BenchmarkData.load(case, root/'fine/input_freeze')
    ref = seed.config['reference']
    reference = np.array([(t, y) for _, _, t, y in seed.reference if 0 <= t <= horizon
                          and (t > 0 or not ref.get('exclude_prescribed_release'))])
    curves, metrics = {}, {}
    grid = None
    for name, level, mode in RUNS:
        run = root/name
        meta = _read_json(run/'meta.json')
        inputs = _read_json(run/'input_freeze/manifest.json')
        if (meta['status'] != 'complete' or meta['case'] != case or meta['completed_time_s'] != horizon
                or meta['mass_discretization'] != study['mass_discretization'] or meta['linear_solver'] != 'cached_lu'
                or meta['blend_mode'] != mode or meta['fixed_physical_dt_s'] != h or meta['rejected_intervals']
                or meta['capillary_power_ceiling_factor'] != (1.0 if mode == 'adaptive' else None)
                or inputs != _read_json(root/'mesh_inputs'/level/'manifest.json')):
            raise ValueError(f'{case} {name} did not complete with the frozen settings')
        attempts = read_log(run/'attempts.jsonl')
        if len(attempts) != round(horizon/h) or any(not row['accepted'] or row['interval'] != h for row in attempts):
            raise ValueError(f'{case} {name} missed the fixed timestep grid')
        this_grid = [row['requested_endpoint'] for row in attempts]
        if grid is not None and this_grid != grid:
            raise ValueError(f'{case} {name} differs from the common time grid')
        grid = this_grid
        weights = np.array([(row['diagnostics']['blend_beta_gamma'], row['diagnostics']['blend_theta_mu'])
                            for row in attempts])
        if mode != 'adaptive' and not np.all(weights == (1 if mode == 'implicit' else 0)):
            raise ValueError(f'{case} {name} used unexpected blend weights')
        rows = read_log(run/'scalars.jsonl')
        curves[name] = np.array([(row['time_s'], row[ref['value_column']]) for row in rows])
        metrics[name] = dict(accepted_steps=len(attempts), remesh_commits=meta['remesh_commits'],
                             theta_gamma_range=[float(weights[:, 0].min()), float(weights[:, 0].max())],
                             theta_mu_range=[float(weights[:, 1].min()), float(weights[:, 1].max())],
                             max_relative_volume_change=max(abs(row['volume_relative_change']) for row in rows),
                             reference_rmse=meta['reference_comparison']['rmse'])

    styles = {'coarse': ('#ba543d', ':'), 'fine': ('#147d80', '-'),
              'fine_explicit': ('#ba543d', ':'), 'fine_implicit': ('#8060b7', '-.')}
    comparisons = {
        'mesh_comparison': [('coarse', f'Coarse ({study["meshes"]["coarse"]["nodes"]:,} vertices)'),
                            ('fine', f'Fine ({study["meshes"]["fine"]["nodes"]:,} vertices)')],
        'fine_mode_comparison': [('fine', 'Adaptive'), ('fine_explicit', 'Explicit'), ('fine_implicit', 'Implicit')],
    }
    figures = {}
    for name, series in comparisons.items():
        figure = root/f'{case}_{name}_neatplot.png'
        with plt.style.context(NEATPLOT_STYLE):
            fig, ax = plt.subplots()
            for run_name, label in series:
                color, linestyle = styles[run_name]
                t, y = curves[run_name].T
                ax.plot(t*1e3, y, color=color, linestyle=linestyle, lw=1.0, label=label)
            t, y = reference.T
            if ref['kind'] == 'digitized_published_markers':
                ax.plot(t*1e3, y, '.', color='0.2', markersize=2, label=reference_label)
            else:
                ax.plot(t*1e3, y, '--', color='0.2', lw=0.9, label=reference_label)
            ax.set(xlabel=r'Time since release $t$ (ms)', ylabel=ylabel, xlim=(0, horizon*1e3))
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=2)
            fig.savefig(figure)
            plt.close(fig)
        figures[name] = figure.name
        print(figure, flush=True)
    study.update(status='complete', diagnostics=metrics, figures=figures)
    solver.write_json(root/'mesh_study.json', study)
    return tuple(root/figure for figure in figures.values())


def run_mesh_study(out, cpus, *, case, reference_label, ylabel, release_updates=None,
                   release_provenance=None, mass_discretization='consistent', prepare_only=False):
    if not 1 <= cpus <= 4:
        raise ValueError('Use one to four single-threaded workers')
    out.mkdir(parents=True, exist_ok=True)
    source = out/'execution_source'
    if not source.exists():
        source.mkdir()
        for path in Path(__file__).resolve().parent.glob('*.py'):
            shutil.copyfile(path, source/path.name)
    root = out/case
    manifest = root/'mesh_study.json'
    study = (_read_json(manifest) if manifest.is_file()
             else _prepare_case(root, case, mass_discretization, release_updates, release_provenance))
    if study['mass_discretization'] != mass_discretization:
        raise ValueError('Mass discretization must match the existing Fahimi study')
    if prepare_only:
        return
    with ThreadPoolExecutor(max_workers=cpus) as pool:
        tasks = [pool.submit(_solve, root, source, study, name, level, mode) for name, level, mode in RUNS]
        for task in tasks:
            task.result()
    study.update(max_workers=cpus, solver_threads_per_run=1)
    _plot_results(root, study, reference_label, ylabel)


def prepare_fahimi_publication_study(out, source, *, case, reference_label, ylabel,
                                     release_updates=None, release_provenance=None):
    out.mkdir()
    root = out/case
    study = _prepare_case(root, case, 'consistent', release_updates, release_provenance, publication=True)

    def run(name, level, mode):
        return _solve(root, source, study, name, level, mode)

    def plot():
        return _plot_results(root, study, reference_label, ylabel)

    return BenchmarkStudy(case, root, RUNS, run, plot)


def prepare_publication_study(out, source):
    return prepare_fahimi_publication_study(out, source, **PUBLICATION_STUDY)


def mesh_study_main(argv, **study_options):
    parser = argparse.ArgumentParser(description='Matched consistent-mass mesh and time-integration study')
    parser.add_argument('--mesh-study', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cpus', type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument('--mass-discretization', choices=('lumped', 'consistent'), default='consistent')
    parser.add_argument('--prepare-only', action='store_true', help='Freeze inputs and compute the release stability limits')
    args = parser.parse_args(argv)
    run_mesh_study(args.out_dir.expanduser().resolve(), args.cpus,
                   prepare_only=args.prepare_only, mass_discretization=args.mass_discretization, **study_options)
    return 0


def _make_observer(mesh, reference_points):
    area = solver.mode_observer.ProjectedAreaObserver(
        mesh.initial.q, mesh.radius*reference_points, mesh.faces, mesh.surface)
    area_over_sphere = mesh.data.case_id == CASE_IDS['6a']

    def observe(q, _volume):
        _, _, values = area.measure(q)
        if area_over_sphere:
            values['area_over_sphere'] = values['projected_area_m2']/(math.pi*mesh.radius**2)
        return values

    return observe


def run_case(*, figure='6a', **options):
    return solver.run_case(CASE_IDS[figure], observer_factory=_make_observer, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--figure', choices=tuple(CASE_IDS), default='6a')
    args, remainder = parser.parse_known_args(argv)
    case = CASE_IDS[args.figure]
    if '--mesh-study' in remainder:
        if args.figure != '6a':
            parser.error('The matched study uses Figure 6(a)')
        return mesh_study_main(remainder, **PUBLICATION_STUDY)
    return solver.main(case, remainder, observer_factory=_make_observer)


if __name__ == '__main__':
    raise SystemExit(main())
