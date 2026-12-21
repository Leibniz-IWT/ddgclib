#!/usr/bin/env python3
"""Run D1, or use --mesh-study for the mesh and medium-mesh mode comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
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
    from .benchmark_data import BenchmarkStudy, CASE_DRIVER_FILES, frozen_case_driver, publication_droplet_mesh
else:
    import solver
    from benchmark_data import BenchmarkStudy, CASE_DRIVER_FILES, frozen_case_driver, publication_droplet_mesh

import numpy as np


MESH_LEVELS = {'coarse': 4, 'medium': 6, 'fine': 8}
STUDY_RUNS = (('fine', 'fine', 'adaptive'), ('medium', 'medium', 'adaptive'),
              ('medium_implicit', 'medium', 'implicit'), ('medium_explicit', 'medium', 'explicit'),
              ('coarse', 'coarse', 'adaptive'))


def _retained_initial_mesh(data, graded_run):
    """Load only the at-rest release mesh of a completed graded run."""
    run = Path(graded_run).resolve()
    release = run / 'mesh_states' / 'step_00000000.npz'
    meta = json.loads((run / 'meta.json').read_text())
    report = json.loads((run / 'active_model_disclosure.json').read_text())['initial_mesh_grading']
    if (meta['case'] != data.case_id or meta['status'] != 'complete'
            or not report or report['status'] != 'INITIAL_CURVATURE_MESH_READY'):
        raise ValueError(f'Expected a completed graded run for {data.case_id}: {run}')
    with np.load(release, allow_pickle=False) as saved:
        points, cells, faces = (saved[key] for key in ('q', 'tets', 'faces'))
        if (float(saved['time_s']) != 0. or int(saved['accepted_steps']) != 0
                or np.any(saved['u']) or np.any(saved['bubble'])):
            raise ValueError(f'Expected the at-rest release checkpoint: {release}')
    geometry = dict(points=points, tets=cells, boundary_faces=faces)
    if any(solver.mesh_curvature_initialisation._digest(array) != report['output_geometry_sha256'][key]
           for key, array in geometry.items()):
        raise ValueError(f'Release geometry differs from its grading report: {release}')
    original_faces = data.arrays['free_surface_triangles']
    if faces.shape != original_faces.shape:
        raise ValueError(f'Retained surface differs from the seed: {release}')
    original_nodes, first = np.unique(original_faces, return_index=True)
    new_nodes = faces.ravel()[first]
    mapping = np.full(len(data.arrays['points_m']), -1, dtype=np.int64)
    mapping[original_nodes] = new_nodes
    if (len(np.unique(new_nodes)) != len(original_nodes)
            or not np.array_equal(mapping[original_faces], faces)
            or not np.array_equal(data.arrays['points_m'][original_nodes], points[new_nodes])):
        raise ValueError(f'Retained surface geometry or face order differs from the seed: {release}')
    report = dict(report, retained_release_checkpoint=str(release),
                  retained_release_sha256=solver.digest(release))
    return solver.mesh_curvature_initialisation.InitialCurvatureMesh(
        points, cells, faces, faces, None, None, mapping, original_nodes, new_nodes,
        None, report, ())


def _make_observer(mesh, reference_points):
    radius = mesh.radius
    degree = mesh.data.config['geometry']['legendre_degree']
    observer = solver.mode_observer.P1SurfaceObserver(reference_points, mesh.faces)

    def signed_mode(q, volume):
        return float(observer.coefficients(q/radius, volume/radius**3)[degree])

    release_mode = signed_mode(mesh.initial.q, mesh.initial_volume)
    prescribed_mode = mesh.data.config['initial']['initial_observed_mode_amplitude']
    if not np.isclose(release_mode, prescribed_mode, rtol=1e-10, atol=0.0):
        raise ValueError('D1 initial mode differs from the retained reference observer')

    def observe(q, volume):
        mode = signed_mode(q, volume)
        return dict(signed_mode=mode, normalized_mode=mode/release_mode)

    return observe


def _mesh_inputs(seed, root, frequency, *, publication=False):
    """Prepare the prescribed D1 radial release, using a fixed mesh for publication."""
    mesh_tools = solver.mesh_curvature_initialisation
    radius = seed.config['geometry']['equivalent_radius_m']
    target_volume = 4*math.pi*radius**3/3
    amplitude = 0.01
    if publication:
        mesh = publication_droplet_mesh(seed, frequency, amplitude)
        reference, points = mesh['q_reference'], mesh['points_m']
        cells, faces = mesh['tetrahedra'], mesh['free_surface_triangles']
        size, mesher = float(mesh['sizing_length_m']), str(mesh['gmsh_version'])
    else:
        mesh, size = mesh_tools.geodesic_volume_mesh(radius, frequency)
        mesher = mesh['report']['gmsh_version']
        reference, cells, faces = (mesh[name] for name in ('q_reference', 'tets', 'faces'))
        reference *= (target_volume/solver.signed_volumes(reference, cells).sum())**(1/3)
        surface_radius = np.linalg.norm(reference[np.unique(faces)[0]])
        polynomial = (3*reference[:, 2]**2 - np.einsum('ij,ij->i', reference, reference))/(2*surface_radius**2)
        points = reference*(1+amplitude*polynomial[:, None])
        volumes = solver.signed_volumes(points, cells)
        points *= (target_volume/volumes.sum())**(1/3)
        points -= np.average(points[cells].mean(axis=1), weights=volumes, axis=0)
    metrics = mesh_tools.assess(points, cells, faces)
    if metrics['status'] != 'GEOMETRY_VALID_STATIC_ELIGIBLE':
        raise ValueError(f'Invalid D1 release mesh at frequency {frequency}')
    observer = solver.mode_observer.P1SurfaceObserver(reference/radius, faces)
    initial_mode = observer.coefficients(points/radius, metrics['volume_m3']/radius**3)[2]

    pack = root/'D1'
    pack.mkdir(parents=True)
    np.savez_compressed(pack/'initial_state.npz', points_m=points, tetrahedra=cells,
                        free_surface_triangles=faces, velocity_m_s=np.zeros_like(points), time_s=np.asarray(0.))
    mode_reference = root/'droplet_mode_reference.npz'
    np.savez_compressed(mode_reference, q_reference=reference, faces=faces)
    geometry = dict(metrics, geodesic_frequency=frequency, sizing_length_m=size,
                    prescribed_radial_mode_amplitude=amplitude, observed_initial_mode=float(initial_mode),
                    target_volume_m3=target_volume, volume_mesher=mesher, frozen_release_mesh=publication)
    updates = dict(vertices=len(points), tetrahedra=len(cells), initial_observed_mode_amplitude=float(initial_mode),
                   geometry_source='geodesic_surface_and_gmsh_volume_mesh')
    source = seed.root/'D1'
    config = (source/'case.toml').read_text()
    for name, value in updates.items():
        config, count = re.subn(rf'^{name} = .+$', f'{name} = {json.dumps(value)}', config, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f'Expected one D1 configuration field for {name}')
    (pack/'case.toml').write_text(config)
    shutil.copyfile(source/'reference.csv', pack/'reference.csv')
    provenance = dict(seed.provenance, observer_reference_sha256=solver.digest(mode_reference),
                      startup_source='Frozen publication mesh' if publication else 'New discretization of the prescribed D1 release from rest',
                      input_checks=geometry, parent_input_hashes=seed.manifest)
    solver.write_json(pack/'provenance.json', provenance)
    files = [mode_reference, *sorted(pack.iterdir())]
    solver.write_json(root/'manifest.json', dict(schema_version=1,
        files_sha256={path.relative_to(root).as_posix(): solver.digest(path) for path in files}))
    return geometry


def prepare_mesh_study(out, *, mass_discretization='consistent', mesh_source=None, publication=False):
    seed = solver.BenchmarkData.load('D1')
    limits, meshes = [], {}
    source_study = json.loads((mesh_source/'mesh_study.json').read_text()) if mesh_source else None
    for level, frequency in MESH_LEVELS.items():
        mesh_root = out/'mesh_inputs'/level
        if source_study is None:
            meshes[level] = _mesh_inputs(seed, mesh_root, frequency, publication=publication)
        else:
            shutil.copytree(mesh_source/level/'input_freeze', mesh_root)
            meshes[level] = dict(source_study['meshes'][level])
        case = solver.MaterialMeshSolver(solver.BenchmarkData.load('D1', mesh_root),
                                          observer_factory=_make_observer)
        mass, _, stiffness = case.prepare(case.initial.q)
        if mass_discretization == 'consistent':
            assembled_mass, _, _ = solver.velocity_remap_and_mass.scalar_mass(case.initial.q, case.cells, case.rho)
            mass_matrix = (assembled_mass + assembled_mass.T)*0.5
            # The three Cartesian capillary blocks are identical.
            mesh_rate = math.sqrt(solver.timesteps.largest_generalized_eigenvalue(stiffness[::3, ::3], mass_matrix))
        else:
            mesh_rate = solver.timesteps.lumped_capillary_frequency_bound(stiffness, mass)
        geometry_rate = math.sqrt(case.sigma/(case.rho*case.radius**3))
        limit = solver.timesteps.near_explicit_ceiling(mesh_rate, geometry_rate, zero_stability_floor=True)
        meshes[level]['initial_timestep_ceiling_s'] = limit
        limits.append(limit)
        print(f'{level}: {meshes[level]["nodes"]:,} vertices, {meshes[level]["tetrahedra"]:,} tetrahedra, '
              f'initial ceiling {limit*1e6:.2f} us', flush=True)
    settings = seed.config['run']
    timestep = solver.timesteps.initial_fixed_timestep(limits, settings['sample_interval_s'],
        minimum_dt_s=settings['minimum_macro_dt_s'], maximum_dt_s=settings['maximum_macro_dt_s'])
    return dict(meshes=meshes, fixed_timestep_s=timestep, horizon_s=settings['end_time_s'],
                theory_frequency_hz=seed.config['reference']['frequency_hz'], capillary_power_ceiling_factor=1.0,
                mass_discretization=mass_discretization, mesh_source=str(mesh_source) if mesh_source else None)


def _run_mesh(execution_source, run_dir, data_dir, timestep, horizon, *, mode, mass_discretization, linear_solver):
    command = [sys.executable, '-B', str(frozen_case_driver(execution_source, 'D1')),
               '--data-dir', str(data_dir), '--out-dir', str(run_dir), '--blend-mode', mode,
               '--mass-discretization', mass_discretization,
               '--fixed-timestep-s', repr(timestep), '--final-time-s', repr(horizon), '--log-every', '100']
    if linear_solver != 'schur':
        command.append('--'+linear_solver.replace('_', '-'))
    with run_dir.with_suffix('.log').open('x') as log:
        print(f'Starting D1 {run_dir.name}', flush=True)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'Completed D1 {run_dir.name}', flush=True)


def _plot_amplitude(figure, curves, horizon, frequency, *, markers=()):
    from matplotlib.lines import Line2D

    if __package__:
        from .plot_droplet_runs import NEATPLOT_STYLE, plt
    else:
        from plot_droplet_runs import NEATPLOT_STYLE, plt

    times = np.linspace(0, horizon, 2501)
    with plt.style.context(NEATPLOT_STYLE):
        fig, ax = plt.subplots()
        handles = []
        for index, (label, t, signal, color, linestyle) in enumerate(curves):
            line, = ax.plot(t*1e3, signal, color=color, linestyle=linestyle, lw=1.0, label=label)
            if markers:
                stride = max(3, len(t)//11)
                sample = slice(stride//6 + index*(stride//3), None, stride)
                marker_style = dict(color=color, marker=markers[index], markersize=4.,
                                    markerfacecolor='white', markeredgewidth=.9)
                ax.plot(t[sample]*1e3, signal[sample], linestyle='None', zorder=4, **marker_style)
                line = Line2D([], [], linestyle=linestyle, lw=1., label=label, **marker_style)
            handles.append(line)
        theory, = ax.plot(times*1e3, np.cos(2*np.pi*frequency*times), '--',
                          color='0.15', lw=0.9, label='Rayleigh theory')
        handles.append(theory)
        ax.set(xlabel=r'Time $t$ (ms)', ylabel=r'Normalized degree-two amplitude $a_2(t)/a_2(0)$',
               xlim=(0, horizon*1e3))
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=2)
        fig.savefig(figure)
        plt.close(fig)


def plot_mesh_study(out, study):
    frequency = study['theory_frequency_hz']
    curves, metrics = {}, {}
    time_grid = None
    common_weight = None
    for level in study['meshes']:
        meta = json.loads((out/level/'meta.json').read_text())
        if (meta['status'] != 'complete' or meta['completed_time_s'] != study['horizon_s']
                or meta['blend_mode'] != 'adaptive'
                or meta.get('mass_discretization', 'lumped') != study.get('mass_discretization', 'lumped')):
            raise ValueError(f'The {level} mesh did not complete the common horizon')
        rows = [json.loads(line) for line in (out/level/'scalars.jsonl').read_text().splitlines()]
        attempts = [json.loads(line) for line in (out/level/'attempts.jsonl').read_text().splitlines()]
        grid = np.array([a['requested_endpoint'] for a in attempts])
        weights = np.array([a['diagnostics']['blend_beta_gamma'] for a in attempts])
        if (any(not a['accepted'] or a['interval'] != study['fixed_timestep_s']
                or a['diagnostics']['blend_theta_mu'] != 0.0
                or a['diagnostics']['blend_capillary_stability_floor'] != 0.0 for a in attempts)
                or not np.all(weights == weights[0])):
            raise ValueError(f'{level} did not retain the fixed grid and common blending weights')
        if time_grid is not None and (not np.array_equal(grid, time_grid) or weights[0] != common_weight):
            raise ValueError('The D1 mesh runs used different time grids or blend weights')
        time_grid, common_weight = grid, float(weights[0])
        t, signal = (np.array([row[key] for row in rows]) for key in ('time_s', 'normalized_mode'))
        curves[level] = (t, signal)
        peaks = np.flatnonzero((signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:]) & (signal[1:-1] > 0)) + 1
        displacement = (signal[peaks-1]-signal[peaks+1])/(2*(signal[peaks-1]-2*signal[peaks]+signal[peaks+1]))
        peak_times = t[peaks] + displacement*(t[1]-t[0])
        peak_values = signal[peaks] - 0.25*(signal[peaks-1]-signal[peaks+1])*displacement
        metrics[level] = dict(study.get('results', {}).get(level, {}),
                              frequency_hz=float((len(peaks)-1)/(peak_times[-1]-peak_times[0])),
                              last_positive_peak=float(peak_values[-1]), accepted_steps=len(attempts),
                              rayleigh_rmse=float(np.sqrt(np.mean((signal-np.cos(2*np.pi*frequency*t))**2))),
                              max_relative_volume_change=float(max(abs(row['volume_relative_change']) for row in rows)))

    styles = dict(coarse=('#ba543d', ':'), medium=('#147d80', '-.'), fine=('#8060b7', '-'))
    plot_curves = [(f'{level.capitalize()} ({study["meshes"][level]["nodes"]:,} vertices)', t, signal, *styles[level])
                   for level, (t, signal) in curves.items()]
    figure = out/'D1_mesh_convergence_neatplot.png'
    markers = {'coarse': 'o', 'medium': 's', 'fine': '^'}
    _plot_amplitude(figure, plot_curves, study['horizon_s'], frequency,
                    markers=tuple(markers[level] for level in curves))
    study.update(status='complete', theta_mu=0.0, theta_gamma=common_weight, results=metrics, figure=figure.name)
    solver.write_json(out/'mesh_study.json', study)
    return figure


def plot_mode_comparison(out, study):
    base = out/'medium'
    manifest = json.loads((base/'input_freeze/manifest.json').read_text())
    baseline_grid = None
    curves, results = [], {}
    horizon = study['horizon_s']
    frequency = study['theory_frequency_hz']
    timestep = study['fixed_timestep_s']
    modes = (('adaptive', base, '#147d80', '-'),
             ('explicit', out/'medium_explicit', '#ba543d', ':'),
             ('implicit', out/'medium_implicit', '#8060b7', '-.'))
    for mode, directory, color, linestyle in modes:
        meta = json.loads((directory/'meta.json').read_text())
        gate = 1.0 if mode == 'adaptive' else None
        if (meta['status'] != 'complete' or meta['completed_time_s'] != horizon
                or meta['blend_mode'] != mode or meta['fixed_physical_dt_s'] != timestep
                or meta.get('mass_discretization', 'lumped') != study.get('mass_discretization', 'lumped')
                or meta['capillary_power_ceiling_factor'] != gate):
            raise ValueError(f'The {mode} medium run did not complete with the comparison settings')
        if json.loads((directory/'input_freeze/manifest.json').read_text()) != manifest:
            raise ValueError(f'The {mode} medium run used different initial inputs')
        attempts = [json.loads(line) for line in (directory/'attempts.jsonl').read_text().splitlines()]
        if (len(attempts) != round(horizon/timestep)
                or any(not step['accepted'] or step['interval'] != timestep for step in attempts)):
            raise ValueError(f'The {mode} medium run used a different timestep sequence')
        grid = np.array([step['requested_endpoint'] for step in attempts])
        if baseline_grid is not None and not np.array_equal(grid, baseline_grid):
            raise ValueError(f'The {mode} medium run used a different time grid')
        baseline_grid = grid
        weights = {(step['diagnostics']['blend_beta_gamma'], step['diagnostics']['blend_theta_mu'])
                   for step in attempts}
        target = {'adaptive': (study['theta_gamma'], study['theta_mu']),
                  'explicit': (0., 0.), 'implicit': (1., 1.)}[mode]
        if weights != {target}:
            raise ValueError(f'The {mode} medium run used unexpected blend weights')
        rows = [json.loads(line) for line in (directory/'scalars.jsonl').read_text().splitlines()]
        t, signal = (np.array([row[key] for row in rows]) for key in ('time_s', 'normalized_mode'))
        curves.append((mode.capitalize(), t, signal, color, linestyle))
        results[mode] = dict(theta_gamma=target[0], theta_mu=target[1], accepted_steps=len(attempts),
                             end_amplitude=float(signal[-1]), capillary_power_ceiling_factor=gate,
                             rayleigh_rmse=float(np.sqrt(np.mean((signal-np.cos(2*np.pi*frequency*t))**2))),
                             last_5ms_peak_absolute_amplitude=float(np.max(np.abs(signal[t>=horizon-0.005]))))
    figure = out/'D1_medium_mode_comparison_neatplot.png'
    _plot_amplitude(figure, curves, horizon, frequency)
    solver.write_json(out/'D1_medium_mode_comparison.json', dict(
        fixed_timestep_s=timestep, horizon_s=horizon, theory_frequency_hz=frequency,
        mass_discretization=study.get('mass_discretization', 'lumped'),
        vertices=study['meshes']['medium']['nodes'], tetrahedra=study['meshes']['medium']['tetrahedra'],
        results=results, figure=figure.name))
    return figure


def run_mesh_study(out, cpus, *, mass_discretization='consistent', mesh_source=None, linear_solver='schur'):
    study_path = out/'mesh_study.json'
    if study_path.is_file():
        study = json.loads(study_path.read_text())
        previous_solver = study.get('linear_solver', 'direct_lu' if study.get('direct_lu') else 'schur')
        if (study.get('mass_discretization', 'lumped') != mass_discretization
                or previous_solver != linear_solver):
            raise ValueError('Mass discretization and linear solver must match the existing D1 study')
    else:
        out.mkdir(parents=True, exist_ok=False)
        study = prepare_mesh_study(out, mass_discretization=mass_discretization, mesh_source=mesh_source)
        study.update(status='running', cpus=cpus, solver_threads_per_run=1, linear_solver=linear_solver)
        solver.write_json(study_path, study)
    print(f'Common physical timestep {study["fixed_timestep_s"]*1e6:g} us ({mass_discretization} mass)', flush=True)

    execution_source = out/'execution_source'
    if not execution_source.exists():
        execution_source.mkdir()
        for path in Path(__file__).resolve().parent.glob('*.py'):
            shutil.copyfile(path, execution_source/path.name)
    shared_components = {'time_integral.py', 'force_heron_native.py', 'native_heron.py', 'mesh_remeshing.py', 'd1d2_remesh.py',
                         'velocity_remap_and_mass.py', 'p1_transfer.py',
                         'cartesian_factor.py', 'mode_observer.py', CASE_DRIVER_FILES['Caprise'], 'case_caprise.py'}
    missing = []
    for name, level, mode in STUDY_RUNS:
        run = out/name
        if not run.exists():
            missing.append((run, out/'mesh_inputs'/level, mode))
            continue
        meta = json.loads((run/'meta.json').read_text())
        if (meta['status'] != 'complete' or meta.get('mass_discretization', 'lumped') != mass_discretization
                or meta.get('linear_solver', 'schur') != linear_solver
                or meta['blend_mode'] != mode
                or meta['fixed_physical_dt_s'] != study['fixed_timestep_s']):
            raise ValueError(f'Incomplete or incompatible D1 run in {run}')
        with (run/'source_manifest.json').open() as stream:
            for source in json.load(stream):
                path = Path(source['source']).name
                if path in shared_components and solver.digest(execution_source/path) != source['sha256']:
                    raise ValueError(f'{path} differs from the completed D1 run in {run}')
    with ThreadPoolExecutor(max_workers=cpus) as pool:
        jobs = [pool.submit(_run_mesh, execution_source, run, data_dir,
                            study['fixed_timestep_s'], study['horizon_s'], mode=mode,
                            mass_discretization=mass_discretization, linear_solver=linear_solver)
                for run, data_dir, mode in missing]
        for job in jobs:
            job.result()
    return plot_mesh_study(out, study), plot_mode_comparison(out, study)


def prepare_publication_study(out, source):
    out.mkdir()
    study = prepare_mesh_study(out, publication=True)
    study.update(status='prepared', solver_threads_per_run=1, linear_solver='cached_lu')
    solver.write_json(out/'mesh_study.json', study)

    def run(name, level, mode):
        _run_mesh(source, out/name, out/'mesh_inputs'/level, study['fixed_timestep_s'], study['horizon_s'],
                  mode=mode, mass_discretization=study['mass_discretization'], linear_solver=study['linear_solver'])
        return json.loads((out/name/'meta.json').read_text())

    def plot():
        return plot_mesh_study(out, study), plot_mode_comparison(out, study)

    return BenchmarkStudy('D1', out, STUDY_RUNS, run, plot)


def run_case(**options):
    return solver.run_case('D1', observer_factory=_make_observer, preserve_boundary_trace=True,
                           retained_mesh_loader=_retained_initial_mesh, **options)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--mesh-study' not in argv:
        return solver.main('D1', argv, observer_factory=_make_observer, preserve_boundary_trace=True,
                           retained_mesh_loader=_retained_initial_mesh)
    parser = argparse.ArgumentParser(description='Run the D1 mesh and blending-mode studies on a common time grid')
    parser.add_argument('--mesh-study', action='store_true')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cpus', type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument('--mass-discretization', choices=('lumped', 'consistent'), default='consistent')
    parser.add_argument('--mesh-source', type=Path, help='Reuse all three release meshes from a completed D1 study')
    linear_options = parser.add_mutually_exclusive_group()
    linear_options.add_argument('--direct-lu', dest='linear_solver', action='store_const', const='direct_lu',
                                help='Use sparse direct LU for the common mixed system')
    linear_options.add_argument('--cached-lu', dest='linear_solver', action='store_const', const='cached_lu',
                                help='Use residual-checked LU reuse for the common mixed system')
    parser.set_defaults(linear_solver='schur')
    args = parser.parse_args(argv)
    source = args.mesh_source.expanduser().resolve() if args.mesh_source else None
    for figure in run_mesh_study(args.out_dir.expanduser().resolve(), args.cpus,
                                 mass_discretization=args.mass_discretization, mesh_source=source,
                                 linear_solver=args.linear_solver):
        print(figure, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
