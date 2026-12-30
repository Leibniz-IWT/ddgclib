#!/usr/bin/env python3
"""Run 30 fresh simulations across five benchmarks and render NeatPlot PNGs.

The standard 20 include the five adaptive Cox baselines. Only the ten
old/new Cox endpoint runs are added, with adaptive viscosity and capillarity.
Capillary rise and bridge simulations check each block of 500 accepted
steps. Progress below 0.1% of the requested duration stops that run.
The 4-hour wall clock safeguard is checked after individual accepted steps.
Exit codes are 0 for full completion, 2 for plotted partial results and 1
for a failed run or a failed report.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock


SOURCE = Path(__file__).resolve().parent
PLOTTABLE_RUN_STATES = {'complete', 'explicit_stability_stop', 'automatic_stop'}
CONTACT_CASES = ('Caprise', 'ThinFilmBridge')
COX_ENDPOINTS = {'explicit': 0., 'implicit': 1.}


def _cox_comparisons(levels):
    return tuple((f'{level}_cox_{method}',level,weight)
                 for level in levels for method,weight in COX_ENDPOINTS.items())


def _prepare_studies(out, source, cox_time_weight=None):
    if __package__:
        from . import benchmark_case1_d1, benchmark_case2_Fahimi2024, benchmark_case3_Fahimi2023
        from . import benchmark_case4_caprise, benchmark_case5_thinfilmbridge
    else:
        import benchmark_case1_d1
        import benchmark_case2_Fahimi2024
        import benchmark_case3_Fahimi2023
        import benchmark_case4_caprise
        import benchmark_case5_thinfilmbridge

    modules = (benchmark_case1_d1, benchmark_case2_Fahimi2024, benchmark_case3_Fahimi2023,
               benchmark_case4_caprise, benchmark_case5_thinfilmbridge)
    meshes = {benchmark_case4_caprise: benchmark_case4_caprise.STUDY_MESH_LEVELS,
              benchmark_case5_thinfilmbridge: benchmark_case5_thinfilmbridge.PUBLICATION_MESH_LEVELS}
    studies = []
    for number, driver in enumerate(modules, 1):
        options = {}
        if driver in meshes:
            if cox_time_weight in (None, 'adaptive'):
                options['cox_comparisons'] = _cox_comparisons(meshes[driver])
            else:
                options['cox_time_weight'] = cox_time_weight
        studies.append(driver.prepare_publication_study(out/f'case{number}',source,**options))
    return tuple(studies)


def _plan(out, studies, workers, cox_time_weight):
    expanded = cox_time_weight in (None, 'adaptive')
    expected = [5,4,4,8,9] if expanded else [5,4,4,4,3]
    if [len(study.runs) for study in studies] != expected:
        raise RuntimeError('Unexpected runs per benchmark')
    modes, definitions = Counter(), []
    for number, study in enumerate(studies, 1):
        settings = json.loads((study.directory/'mesh_study.json').read_bytes())
        weights = settings.get('cox_by_run', {})
        runs, seen = [], set()
        for name, mesh, mode in study.runs:
            weight = weights[name] if study.name in CONTACT_CASES else None
            signature = mesh,mode,weight
            if signature in seen or any(job['name']==name for job in runs):
                raise RuntimeError(f'Duplicate run in {study.name}: {name}')
            seen.add(signature)
            modes[mode] += 1
            runs.append(dict(name=name, mesh=mesh, mode=mode, cox_time_weight=weight,
                             directory=str((study.directory/name).relative_to(out))))
        if number <= 3:
            step = settings['fixed_timestep_s']
            if not step > 0:
                raise RuntimeError('Invalid computed mesh-study grid')
            init = dict(method='computed_common_release_grid', dt_s=step)
        else:
            if settings.get('timestep_startup')!='edge_deformation':
                raise RuntimeError('Missing automatic release policy')
            init = dict(method='edge_deformation',maximum_dt_s=settings['maximum_timestep_s']
                        if number==4 else settings['maximum_dt_s'])
            if expanded:
                for level in settings.get('meshes',settings.get('mesh_levels')):
                    if {w for m,b,w in seen if m==level and b=='adaptive'} != {'adaptive',0.,1.}:
                        raise RuntimeError(f'Missing Cox stage on {study.name} {level}')
        definitions.append(dict(case=study.name, timestep_startup=init, runs=runs,
                                automatic_stop_policy=settings.get('automatic_stop_policy')))
    if modes != {'adaptive':22 if expanded else 12, 'explicit':4, 'implicit':4}:
        raise RuntimeError(f'Unexpected publication run matrix: {modes}')
    return dict(maximum_workers=workers, threads_per_worker=1, total_runs=sum(modes.values()),
                cox_time_weight_override=cox_time_weight, mass_discretization='consistent',
                adaptive_capillary_power_ceiling_factor=1., studies=definitions)


def _execute(out, studies, workers, write_json):
    """Use one pool for solving, verification and rendering, including Cox endpoints."""
    from PIL import Image
    if __package__:
        from . import plot_droplet_runs as plots
    else:
        import plot_droplet_runs as plots

    plan = json.loads((out/'suite_plan.json').read_bytes())
    gallery = out/'Benchmark_results_NeatPlot'
    gallery.mkdir()
    os.environ['CAPILLARY_SUITE_OUTPUT'] = str(out)
    definitions = {(case['case'],j['name']): j for case in plan['studies'] for j in case['runs']}
    numbers = {study.name:i for i,study in enumerate(studies,1)}
    total_runs = len(definitions)
    completed, figures, failed_plots = [], {}, {}
    plot_lock = Lock()
    running = {}

    def ordering(item):
        study,(name,level,mode) = item
        # The longest explicit trajectories must not hold up the mesh and
        # Cox comparisons on other meshes. Start short mesh jobs first.
        number = numbers[study.name]
        slow = (number==4 and mode=='explicit') or (number==5 and name.endswith('_cox_explicit'))
        if slow:
            return (3,number,{'fine':0,'medium':1,'coarse':2}[level])
        if number<=3:
            return (0 if level=='coarse' else 1,number,level!='medium')
        return (2,number,{'fine':0,'medium':1,'coarse':2}[level])

    pending = deque(sorted(((s,j) for s in studies for j in s.runs),key=ordering))
    # Each figure set becomes eligible as soon as its own dependencies arrive.
    groups = {}
    for study in studies:
        names = {job[0] for job in study.runs}
        groups[study.name,'standard'] = {name for name in names if '_cox_' not in name}
        for name in names:
            if name.endswith('_cox_explicit'):
                level = name.split('_')[0]
                groups[study.name,level] = {level,level+'_cox_explicit',level+'_cox_implicit'}
    group_count = len(groups)

    def verify_image(path):
        with Image.open(path) as figure:
            if figure.format!='PNG':
                raise ValueError(f'Expected a PNG figure at {path}')
            figure.verify()
        return str(path.relative_to(out))

    def render(study, group):
        with plot_lock:
            number = numbers[study.name]
            directory = study.directory
            if group!='standard':
                paths = plots.write_contact_panels(directory,gallery,'cox',group)
            else:
                paths = list(study.plot())
                if number<=3:
                    for raw,suffix in zip(paths[:2],('mesh','modes'),strict=True):
                        dest = gallery/f'{number}_{suffix}.png'
                        shutil.copyfile(raw,dest)
                        paths.append(dest)
                    paths.extend(plots.write_droplet_panels(
                        directory,number,[job[0] for job in study.runs],gallery))
                else:
                    for which in (('mesh','mode','all') if number==4 else ('mesh',)):
                        paths.extend(plots.write_contact_panels(directory,gallery,which))
                    if number==5:
                        for path in paths:
                            if path.name.startswith('5_film_thickness_'):
                                shutil.copyfile(path,gallery/path.name)
            if not paths:
                raise RuntimeError(f'{study.name} produced no figures')
            return [verify_image(path) for path in paths]

    def run_and_render(study, job):
        directory = study.directory/job[0]
        try:
            result = study.run(*job)
        except Exception as error:
            result = dict(status='failed',error=str(error))
            metadata = directory/('case153_full_domain_summary.json'
                                   if study.name=='ThinFilmBridge' else 'meta.json')
            if metadata.exists():
                data = json.loads(metadata.read_bytes())
                result.update(completed_time_s=data.get('completed_time_s',data.get('final_time_s')),
                              accepted_steps=data.get('accepted_steps',data.get('final_step')))
                if data.get('terminal_error'):
                    result['error'] += ' '+data['terminal_error']
        try:
            with plot_lock:
                history,*images = plots.write_time_integration_outputs(
                    directory,partial=result['status']!='complete')
                outputs = [str(history.relative_to(out)),*map(verify_image,images)]
                if result['status'] in PLOTTABLE_RUN_STATES:
                    (directory/'preview.json').unlink(missing_ok=True)
                return result,outputs,None
        except Exception as error:
            return result,[],str(error)

    def status(state):
        write_json(out/'suite_status.json',dict(status=state,launcher_pid=os.getpid(),
            total_runs=total_runs,maximum_workers=workers,
            full_horizon_runs=sum(row['status']=='complete' for row in completed),
            automatic_stops=sum(row['status']=='automatic_stop' for row in completed),
            failed_runs=sum(row['status']=='failed' for row in completed),
            active=[dict(case=s.name,name=j[0]) for s,j in running.values() if isinstance(j,tuple)],
            queued=[dict(case=s.name,name=j[0]) for s,j in pending if isinstance(j,tuple)],
            completed=completed,figures=figures,failed_plots=failed_plots,
            gallery=sorted(p.name for p in gallery.glob('*.png'))))

    def available_slots():
        # A previous solver can share the same cap until its existing process exits.
        pid = os.environ.get('CAPILLARY_EXISTING_WORKER_PID')
        if pid:
            try:
                os.kill(int(pid),0)
            except ProcessLookupError:
                os.environ.pop('CAPILLARY_EXISTING_WORKER_PID',None)
            else:
                return workers-1
        return workers

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or running:
            while pending and len(running)<available_slots():
                study,job = pending.popleft()
                if isinstance(job,str):
                    future = pool.submit(render,study,job)
                else:
                    print(f'{study.name} {job[0]} starting',flush=True)
                    future = pool.submit(run_and_render,study,job)
                running[future] = study,job
            status('running')
            if not running:
                raise RuntimeError('No CPU available alongside the existing worker')
            ready,_ = wait(running,return_when=FIRST_COMPLETED)
            for future in ready:
                study,job = running.pop(future)
                if isinstance(job,str):
                    key = study.name if job=='standard' else study.name+'_cox_'+job
                    try:
                        figures[key] = future.result()
                    except Exception as error:
                        failed_plots[key] = str(error)
                        print(f'{key} plot failure: {error}',file=sys.stderr,flush=True)
                    continue
                name,level,mode = job
                entry = dict(case=study.name,name=name,mesh=level,mode=mode,
                             cox_time_weight=definitions[study.name,name]['cox_time_weight'],
                             run_directory=str((study.directory/name).relative_to(out)))
                try:
                    result,diagnostics,diagnostic_error = future.result()
                    stop = result.get('automatic_stop')
                    entry.update(status=result['status'],completed_time_s=result.get('completed_time_s'),
                                 accepted_steps=result.get('accepted_steps'),automatic_stop=stop,
                                 reason=stop['reason'] if stop else result.get('error'),
                                 time_integration_outputs=diagnostics,diagnostic_error=diagnostic_error)
                except Exception as error:
                    entry.update(status='failed',reason=str(error))
                completed.append(entry)
                print(f"{study.name} {name} {entry['status']} {entry.get('reason') or ''}",flush=True)
                for key,dependencies in list(groups.items()):
                    if key[0]!=study.name or name not in dependencies:
                        continue
                    dependencies.remove(name)
                    if not dependencies:
                        pending.appendleft((study,key[1]))
                        del groups[key]
            status('running')
    reports_ready = (len(completed)==total_runs and len(figures)==group_count and not failed_plots
                     and all(e['status'] in PLOTTABLE_RUN_STATES and not e.get('diagnostic_error')
                             for e in completed))
    complete = reports_ready and all(entry['status']=='complete' for entry in completed)
    state = 'complete' if complete else ('finished_with_partial_runs' if reports_ready else 'finished_with_failures')
    status(state)
    return complete


def _check_installation(out, source, studies, write_json):
    """Run short real trajectories in a separate directory, never as publication results."""
    if __package__:
        from .benchmark_data import frozen_case_driver
        from .plot_droplet_runs import write_time_integration_outputs
    else:
        from benchmark_data import frozen_case_driver
        from plot_droplet_runs import write_time_integration_outputs
    probes = out / 'installation_check'
    probes.mkdir()
    checked = []
    for study in studies:
        settings = json.loads((study.directory / 'mesh_study.json').read_bytes())
        target = probes / study.name
        cmd = [sys.executable, '-B', str(frozen_case_driver(source, study.name)),
               '--out-dir', str(target), '--mass-discretization', 'consistent', '--blend-mode', 'adaptive']
        if study.name == 'Caprise':
            horizon = 2.e-5
            mesh = settings['meshes']['coarse']
            cmd.extend(['--cpus', '1', '--sectors', str(mesh['sectors']),
                        '--axial-layers', str(mesh['axial_layers']), '--meniscus-rings', str(mesh['meniscus_rings'])])
        elif study.name == 'ThinFilmBridge':
            horizon = 1.e-4
            cmd.extend(['--cpus', '1', '--mesh-level', 'coarse'])
        else:
            dt = settings['fixed_timestep_s']
            horizon = 2 * dt
            cmd.extend(['--data-dir', str(study.directory / 'mesh_inputs' / 'coarse'),
                        '--fixed-timestep-s', repr(dt), '--cached-lu'])
        cmd.extend(['--final-time-s', repr(horizon)])
        log = probes / (study.name + '.log')
        print(f'Checking {study.name}', flush=True)
        with log.open('x') as stream:
            proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{study.name} startup check failed. See {log}')
        result_file = 'component_run_result.json' if study.name == 'ThinFilmBridge' else 'meta.json'
        result = json.loads((target / result_file).read_bytes())
        if result['accepted_steps'] < 1 or result.get('final_time_s', result.get('completed_time_s')) != horizon:
            raise ValueError(f'{study.name} did not complete its short check')
        write_time_integration_outputs(target)
        checked.append(dict(case=study.name, duration_s=horizon, accepted_steps=result['accepted_steps']))
    write_json(out / 'suite_status.json', dict(status='installation_check_passed', checks=checked))
    print('All five short runs and plot checks passed. The full benchmark suite was not run.', flush=True)
    return True


def run_benchmarks(out, workers=3, *, cox_time_weight=None, check=False):
    if cox_time_weight not in (None, 'adaptive', 0., 1.):
        raise ValueError('Choose adaptive Cox, 0 (old velocity), or 1 (new velocity)')
    if not 1 <= workers <= 3:
        raise ValueError('Choose between one and three benchmark workers')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS',
                 'OMP_THREAD_LIMIT', 'GMSH_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True

    if __package__:
        from .benchmark_data import digest, write_json
    else:
        from benchmark_data import digest, write_json

    out = Path(out).expanduser().resolve()
    if out == SOURCE or SOURCE in out.parents:
        raise ValueError('Choose a benchmark output directory outside the solver source')
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(out/'matplotlib_config'))
    source = out/'solver_source_freeze'
    source.mkdir()
    manifest = {}
    data_files = (path for path in (SOURCE/'data').rglob('*')
                  if path.is_file() and path.suffix in {'.csv', '.json', '.toml', '.npz'})
    files = [*SOURCE.glob('*.py'), SOURCE/'requirements.txt', SOURCE/'README.md', *data_files]
    for path in sorted(files):
        relative = path.relative_to(SOURCE)
        target = source/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[relative.as_posix()] = digest(target)
    write_json(out/'source_manifest.json', manifest)
    packages = ('numpy', 'scipy', 'matplotlib', 'pillow', 'gmsh', 'hyperct', 'ddgclib', 'triangle', 'pyamg')
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    write_json(out/'environment.json', dict(python=sys.version, platform=sys.platform, packages=versions))
    write_json(out/'suite_status.json', dict(status='preparing'))
    try:
        hashes = json.loads((source/'data'/'manifest.json').read_bytes())['files_sha256']
        for name, expected in hashes.items():
            if manifest.get('data/' + name) != expected:
                raise ValueError(f'Input checksum mismatch for data/{name}')
        studies = _prepare_studies(out, source, cox_time_weight)
        plan = _plan(out, studies, workers, cox_time_weight)
        write_json(out/'suite_plan.json', dict(plan, installation_check=check))
        if check:
            return _check_installation(out, source, studies, write_json)
    except Exception as error:
        state = 'installation_check_failed' if check else 'preparation_failed'
        write_json(out/'suite_status.json', dict(status=state, reason=str(error)))
        raise
    return _execute(out, studies, workers, write_json)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='Prepare the plan and run five short startup and plot checks, then exit')
    parser.add_argument('--cpus', type=int, choices=(1, 2, 3), default=3,
                        help='Maximum concurrent single-threaded workers (default 3)')
    parser.add_argument('--out-dir', type=Path, help='New directory for all runs, logs, and plots')
    cox = parser.add_mutually_exclusive_group()
    cox.add_argument('--explicit-cox', dest='cox_time_weight', action='store_const', const=0.,
                     help='Run only the 20 standard jobs with old-velocity Cox.')
    cox.add_argument('--cox-time-weight', type=lambda v: v if v=='adaptive' else float(v),
                     choices=(0., 1., 'adaptive'),
                     help='Default adaptive includes all 30 runs. A fixed Cox weight selects only the 20 standard jobs.')
    args = parser.parse_args(argv)
    out = args.out_dir or (SOURCE.parent/'capillary_solver_output'/
                           datetime.now().strftime('publication_%Y%m%d_%H%M%S_%f'))
    print(f'Benchmark output directory {out.expanduser().resolve()}', flush=True)
    full = run_benchmarks(out, args.cpus, cox_time_weight=args.cox_time_weight, check=args.check)
    if args.check:
        return 0 if full else 1
    report = json.loads((out.expanduser()/'suite_status.json').read_bytes())
    print(f"{report['full_horizon_runs']}/{report['total_runs']} full runs, "
          f"{report['automatic_stops']} automatic stops, {report['failed_runs']} failed runs. "
          f"Suite status {report['status']}", flush=True)
    if report['status'] == 'finished_with_partial_runs':
        return 2
    return 0 if full else 1


if __name__ == '__main__':
    raise SystemExit(main())
