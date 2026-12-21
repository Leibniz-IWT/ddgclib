"""Plot saved droplet observables and accepted Blend weights using NeatPlot.

Pass a single completed run directory or a directory containing named runs.
Example: python -B plot_droplet_runs.py /path/to/D1 --out /path/to/figures
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.rcsetup import cycler
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
import numpy as np
from PIL import Image


if __package__:
    from .benchmark_data import BenchmarkData
else:
    from benchmark_data import BenchmarkData


# NeatPlot's standard settings are in this Python file so the plotter works
# with a copy of the solver and its benchmark inputs.
NEATPLOT_STYLE = {
    'axes.formatter.limits': [-5, 6],
    'axes.formatter.min_exponent': 0,
    'axes.grid': False,
    'axes.grid.axis': 'both',
    'axes.grid.which': 'both',
    'axes.labelpad': 4.0,
    'axes.labelsize': 8.0,
    'axes.linewidth': 1.0,
    'axes.prop_cycle': cycler('color', ['#ba543d', '#ac9c3d', '#56ac67', '#20d8fd', '#8060b7', '#b84c7d']),
    'axes.spines.bottom': True,
    'axes.spines.left': True,
    'axes.spines.right': True,
    'axes.spines.top': True,
    'axes.titlepad': 6.0,
    'errorbar.capsize': 2.0,
    'figure.constrained_layout.h_pad': 0.005,
    'figure.constrained_layout.hspace': 0.005,
    'figure.constrained_layout.use': True,
    'figure.constrained_layout.w_pad': 0.005,
    'figure.constrained_layout.wspace': 0.005,
    'figure.dpi': 300.0,
    'figure.figsize': [3.5, 2.625],
    'font.family': ['sans-serif'],
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10.0,
    'grid.alpha': 0.3,
    'grid.color': '#b0b0b0',
    'grid.linestyle': '-',
    'grid.linewidth': 0.5,
    'legend.edgecolor': 'white',
    'legend.facecolor': 'white',
    'legend.fontsize': 7.0,
    'legend.framealpha': 1.0,
    'legend.frameon': True,
    'legend.handlelength': 1.0,
    'legend.loc': 'best',
    'legend.markerscale': 0.8,
    'lines.linewidth': 1.0,
    'lines.markersize': 3.5,
    'mathtext.fontset': 'cm',
    'text.usetex': False,
    'xaxis.labellocation': 'center',
    'xtick.bottom': True,
    'xtick.direction': 'in',
    'xtick.labelsize': 8.0,
    'xtick.major.pad': 3.5,
    'xtick.major.size': 3.0,
    'xtick.major.width': 0.75,
    'xtick.minor.pad': 3.5,
    'xtick.minor.size': 1.5,
    'xtick.minor.visible': True,
    'xtick.minor.width': 0.75,
    'xtick.top': True,
    'yaxis.labellocation': 'center',
    'ytick.direction': 'in',
    'ytick.labelsize': 8.0,
    'ytick.left': True,
    'ytick.major.pad': 3.5,
    'ytick.major.size': 3.0,
    'ytick.major.width': 0.75,
    'ytick.minor.pad': 3.5,
    'ytick.minor.size': 1.5,
    'ytick.minor.visible': True,
    'ytick.minor.width': 0.75,
    'ytick.right': True,
}


@dataclass(frozen=True)
class Panel:
    case: str
    title: str
    ylabel: str
    reference_citation: str
    time_scale: float = 1000.
    time_unit: str = 'ms'


PANELS = (
    Panel('D1', 'D1 · Mode 2', r'$a_2(t) / a_2(0)$', 'Rayleigh (1879)'),
    Panel('Fahimi2024_Fig6a', 'Fahimi 2024 · Fig. 6(a)',
          r'Projected area $A/(\pi R_0^2)$', 'Fahimi et al. (2024), CFD'),
    Panel('D2', 'D2 · Mode 3', r'$a_3(t) / a_3(0)$', 'Rayleigh (1879)'),
    Panel('Yang', 'Yang · Fig. 8(a)', r'Diameter-based $a_2^{(2)}$',
          'Yang et al. (2014)', 1e6, r'$\mu$s'),
    Panel('Fahimi2023_Fig13a', 'Fahimi 2023 · Fig. 13(a)',
          r'Aspect ratio $d_{\rm major}/d_{\rm minor}$', 'Fahimi et al. (2023)'),
    Panel('Fahimi2024_Fig9c', 'Fahimi 2024 · Fig. 9(c)',
          r'Area ratio $A_{\rm proj}/A_{\rm release}$', 'Fahimi et al. (2024)'),
)


def read_log(path):
    contents = path.read_bytes()
    # A live writer may append the tail while this snapshot is being read.
    prefix = contents[:contents.rfind(b'\n')+1]
    return [json.loads(row) for row in prefix.splitlines()]


def require(condition, case, message):
    if not condition:
        raise ValueError(f'{case}: {message}')


@dataclass
class Trajectory:
    panel: Panel
    samples: np.ndarray
    reference: np.ndarray
    steps: np.ndarray
    weights: np.ndarray
    status: dict
    provenance: dict


def load_trajectory(run, panel, *, allow_partial):
    case = panel.case
    progress = json.loads((run/'live_progress.json').read_text())
    require(progress['case'] == case, case, f'case mismatch in {run}')
    complete = progress['status'] == 'complete'
    require(complete or allow_partial, case, f'run status {progress["status"]}')
    data = BenchmarkData.load(case, run/'input_freeze')
    ref = data.config['reference']
    end = progress['completed_time_s']
    requested = progress['requested_horizon_s']
    end_tol = 8*np.spacing(max(end, np.finfo(float).tiny))
    if complete:
        meta = json.loads((run/'meta.json').read_text())
        require(meta['status'] == 'complete' and end == requested == meta['completed_time_s'],
                case, 'inconsistent final status or horizon')
        with np.load(run/'final.npz', allow_pickle=False) as state:
            require(float(state['time_s']) == end, case, 'final state time differs from final metadata')

    rows = read_log(run/'scalars.jsonl')
    field = ref['value_column']
    samples = np.array([(row['time_s'], row[field]) for row in rows
                        if row['step'] <= progress['accepted_steps']])
    require(len(samples) > 1 and np.isfinite(samples).all() and np.all(np.diff(samples[:,0]) > 0),
            case, 'invalid or insufficient scalar observations')
    require(abs(samples[0,0]-float(data.arrays['time_s'])) <= end_tol, case, 'missing initial scalar')
    require(samples[-1,0] <= end+end_tol, case, 'scalar observation exceeds accepted time')
    if complete:
        require(samples[-1,0] == end, case, 'missing terminal scalar')

    # Respect the prescribed release exclusion used by BenchmarkData.compare.
    reference = np.array([(t, value) for _, _, t, value in data.reference
                          if samples[0,0]-end_tol <= t <= samples[-1,0]+end_tol
                          and not (ref.get('exclude_prescribed_release', False)
                                   and t <= samples[0,0]+end_tol)])
    require(reference.ndim == 2 and len(reference) > 1, case, 'insufficient overlap with the reference')
    require(np.all(np.diff(reference[:,0]) >= 0), case, 'reference times are out of order')
    if complete:
        require(len(reference) == meta['reference_comparison']['overlapping_rows'],
                case, 'reference count differs from the saved comparison')

    edges = [float(data.arrays['time_s'])]
    weights = []
    for row in read_log(run/'attempts.jsonl'):
        if row['attempt'] > progress['attempted_intervals'] or not row['accepted']:
            continue
        start, target = row['time_start'], row['requested_endpoint']
        if 'diagnostics' in row:
            require(row['accepted_physical_steps'] == 1 and start == edges[-1] and target > start,
                    case, 'gap or overlap in the accepted timeline')
            stage = row['diagnostics']
            weights.append((stage['blend_beta_gamma'], stage['blend_theta_mu']))
            edges.append(target)
            continue
        midpoint = start + row['first_physical_dt']
        require(start == edges[-1] and start < midpoint < target,
                case, 'gap or overlap in the accepted timeline')
        for lo, hi, branch in zip((start, midpoint), (midpoint, target),
                                  row['branch_diagnostics'][1:], strict=True):
            require(hi-lo == branch['physical_h_s'] == branch['blend_dt_s'],
                    case, 'weight time interval disagrees with the actual step')
            weights.append((branch['blend_beta_gamma'], branch['blend_theta_mu']))
        edges.extend((midpoint, target))
    edges, weights = np.array(edges), np.array(weights)
    require(len(weights) == progress['accepted_steps'] > 0 and edges[-1] == end,
            case, 'weight data do not cover every accepted step')
    require(np.isfinite(weights).all() and np.all((0 <= weights) & (weights <= 1)),
            case, 'applied weight outside [0,1]')

    provenance = dict(
        run_directory=str(run), status=progress['status'], requested_horizon_s=requested,
        initial_vertices=progress.get('initial_vertices', len(data.arrays['points_m'])),
        accepted_through_s=end, accepted_physical_steps=len(weights),
        rejected_intervals=progress['rejected_intervals'], observable=ref['observable'],
        scalar_samples=len(samples), last_scalar_time_s=float(samples[-1,0]),
        plotted_reference_samples=len(reference), reference_kind=ref['kind'],
        reference_citation=panel.reference_citation,
        reference_source_url=ref.get('source_url', 'https://www.jstor.org/stable/113738'),
        reference_path=str(data.root/case/ref['file']),
        reference_time_offset_s=ref['simulation_time_offset_s'],
        reference_sha256=data.manifest[f'{case}/{ref["file"]}'],
        theta_gamma_min=weights[:,0].min().item(), theta_gamma_max=weights[:,0].max().item(),
        theta_mu_min=weights[:,1].min().item(), theta_mu_max=weights[:,1].max().item(),
        theta_gamma_exact_zeros=int(np.count_nonzero(weights[:,0] == 0.)),
        theta_mu_exact_zeros=int(np.count_nonzero(weights[:,1] == 0.)),
    )
    if complete:
        provenance['rmse'] = meta['reference_comparison']['rmse']
        provenance['final_input_sha256'] = {
            name: hashlib.sha256((run/name).read_bytes()).hexdigest()
            for name in ('attempts.jsonl', 'scalars.jsonl', 'meta.json', 'reference_comparison.csv')
        }
    return Trajectory(panel, samples, reference, edges, weights, progress, provenance)


def save(fig, out, name):
    expected_size = tuple(plt.rcParams['figure.figsize'])
    expected_dpi = plt.rcParams['figure.dpi']
    require(tuple(fig.get_size_inches()) == expected_size and fig.dpi == expected_dpi,
            name, 'figure is not at the NeatPlot default size and DPI')
    png, svg = out/f'{name}.png', out/f'{name}.svg'
    fig.savefig(png)
    fig.savefig(svg)
    with Image.open(png) as image:
        require(image.size == tuple(int(n*expected_dpi) for n in expected_size),
                name, 'raster size differs from the NeatPlot canvas')
    dimensions = ET.parse(svg).getroot().attrib
    require(tuple(float(dimensions[d].removesuffix('pt')) for d in ('width','height')) ==
            tuple(n*72 for n in expected_size), name, 'vector size differs from the NeatPlot canvas')
    plt.close(fig)
    return {file.suffix[1:]: file.name for file in (png, svg)}


def format_figure(fig, ax, case, last_time, ylabel, *, legend_columns=2):
    panel = case.panel
    ax.set(xlim=(0., last_time*panel.time_scale),
           xlabel=rf'$t$ [{panel.time_unit}]', ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=legend_columns)
    subtitle = ' (partial)' if case.status['status'] != 'complete' else ''
    fig.suptitle(panel.title+subtitle)


def plot_observable(case, out, baseline=None):
    fig, ax = plt.subplots()
    scale = case.panel.time_scale
    label = 'Graded mesh' if baseline is not None and case.status.get('initial_mesh_grading') else 'Simulation'
    ax.plot(case.samples[:,0]*scale, case.samples[:,1], color='C0', label=label)
    samples = case.samples[:,1]
    if baseline is not None:
        nodes = baseline.provenance['initial_vertices']
        ax.plot(baseline.samples[:,0]*scale, baseline.samples[:,1], color='C4',
                linestyle=':', label=f'{nodes:,} nodes')
        samples = np.concatenate((samples, baseline.samples[:,1]))
    if case.provenance['reference_kind'] == 'analytic_rayleigh':
        ax.plot(case.reference[:,0]*scale, case.reference[:,1], color='0.15',
                linestyle='--', label=case.panel.reference_citation)
        ax.set_ylim(min(-1.08, samples.min()-.05), max(1.08, samples.max()+.05))
    else:
        ax.plot(case.reference[:,0]*scale, case.reference[:,1], 'o', color='0.15',
                markerfacecolor='none', markersize=2.5, label=case.panel.reference_citation)
    format_figure(fig, ax, case, case.samples[-1,0], case.panel.ylabel,
                  legend_columns=3 if baseline is not None else 2)
    return save(fig, out, case.panel.case+'_amplitude_vs_time')


def plot_weights(case, out):
    fig, ax = plt.subplots()
    edges = case.steps*case.panel.time_scale
    ax.stairs(case.weights[:,0], edges, baseline=None, color='C0', label=r'$\theta_\gamma$')
    ax.stairs(case.weights[:,1], edges, baseline=None, color='C4', label=r'$\theta_\mu$')
    positive = case.weights[case.weights > 0.]
    if positive.size and np.any(case.weights == 0.):
        threshold = 10.**np.floor(np.log10(positive.min()))
        ax.set_yscale('symlog', linthresh=threshold)
        ax.yaxis.get_major_locator().set_params(numticks=6)
        ax.set_ylim(bottom=-.8*threshold)
        scale = 'symmetric log with a linear region at zero'
    elif positive.size:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        scale = 'log'
    else:
        scale = 'linear'
    if positive.size:
        ax.yaxis.set_minor_locator(NullLocator())
    format_figure(fig, ax, case, case.steps[-1], 'Blend weight')
    case.provenance['weight_axis_scale'] = scale
    return save(fig, out, case.panel.case+'_theta_gamma_mu_vs_time')


def _stream_json(path):
    with path.open('rb') as stream:
        for record in stream:
            if record.endswith(b'\n'):
                yield json.loads(record)


def _read_accepted_integration_history(run):
    attempts = run/'attempts.jsonl'
    if attempts.is_file():
        rows = []
        for attempt in _stream_json(attempts):
            if not attempt['accepted']:
                continue
            if 'diagnostics' in attempt:
                if attempt['accepted_physical_steps'] != 1:
                    raise ValueError(f'Expected one physical step per accepted interval in {run}')
                stage = attempt['diagnostics']
                start, end, dt = (attempt[k] for k in ('time_start', 'requested_endpoint', 'interval'))
            else:
                stage = attempt
                start, end, dt = (attempt[k] for k in ('start_time_s', 'end_time_s', 'physical_h_s'))
            rows.append((start, end, stage['blend_beta_gamma'], stage['blend_theta_mu'], dt))
        history = np.asarray(rows, dtype=float)
    else:
        import csv

        rows = []
        with (run/'case153_real_mesh_evolution_history.csv').open(newline='') as stream:
            accepted = csv.DictReader(stream)
            start = float(next(accepted)['t_s'])
            for row in accepted:
                end = float(row['t_s'])
                rows.append((start, end, float(row['blend_beta_gamma']),
                             float(row['blend_theta_mu']), float(row['integration_dt_s'])))
                start = end
        history = np.asarray(rows, dtype=float)
    if (history.ndim != 2 or not np.isfinite(history).all()
            or np.any(history[:, 1] <= history[:, 0]) or np.any(np.diff(history[:, 1]) <= 0)
            or np.any(history[:, 2:4] < 0) or np.any(history[:, 2:4] > 1)
            or np.any(history[:, 4] <= 0)):
        raise ValueError(f'Invalid accepted timestep history in {run}')
    return history


def write_time_integration_outputs(run, *, partial=False):
    """Save an accepted-step CSV plus separate blend-weight and timestep PNGs."""
    history = _read_accepted_integration_history(run)
    record = run/'integration_history.csv'
    pending = record.with_suffix('.pending')
    np.savetxt(pending, history, fmt='%.17g', delimiter=',', comments='',
               header='time_start_s,time_s,theta_gamma,theta_mu,dt_s')
    pending.replace(record)

    start, end, gamma, viscosity, steps = history.T
    contact = (run/'case153_real_mesh_evolution_history.csv').exists() or (
        run/'rejected_force_trials').is_dir()
    cox = None
    if contact:
        if (run/'scalars.jsonl').is_file():
            cox = np.array([row['Cox_time_weight'] for row in _stream_json(run/'scalars.jsonl')
                            if row['step'] > 0])
        else:
            with (run/'case153_real_mesh_evolution_history.csv').open(newline='') as stream:
                cox = np.array([float(row['cox_time_weight']) for row in csv.DictReader(stream)
                                if int(row['step']) > 0])
        if len(cox) != len(end) or not np.all((cox >= 0.) & (cox <= 1.)):
            raise ValueError(f'Inconsistent Cox history for {run}')

    units = 'ms' if end[-1] - start[0] <= 1. else 's'
    scale = 1e3 if units == 'ms' else 1.
    edges = np.r_[start[0], end]*scale
    if contact:
        edges[0] = end[0]*scale*.8
    time_label = rf'Time $t$ ({units})'
    step = steps*1e6
    if partial:
        time_label += '  (partial)'
    weights = run/'blend_weights_vs_time.png'
    timestep = run/'timestep_vs_time.png'

    with plt.style.context(NEATPLOT_STYLE):
        fig, ax = plt.subplots()
        fig.get_layout_engine().set(h_pad=.035, w_pad=.035)
        ax.stairs(gamma, edges, baseline=None, color='#147d80', label=r'Capillary $\theta_\gamma$')
        ax.stairs(viscosity, edges, baseline=None, color='#8060b7', linestyle='--', label=r'Viscous $\theta_\mu$')
        if contact:
            ax.set_xscale('log')
            ax.stairs(cox, edges, baseline=None, color='#ba543d', linestyle=':', label=r'Cox $\theta_{\mathrm{Cox}}$')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=3 if contact else 2)
        ax.set(xlabel=time_label, ylabel='Blend weight', xlim=(edges[0], edges[-1]))
        weight_scale = max(gamma.max(), viscosity.max(), cox.max() if contact else 0., 1e-12)
        ax.set_ylim(-0.1*weight_scale, 1.17*weight_scale)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-4, 4), useMathText=True)
        _save_png(fig, weights)

        fig, ax = plt.subplots()
        fig.get_layout_engine().set(h_pad=.035, w_pad=.035)
        ax.stairs(step, edges, baseline=None, color='#147d80')
        ax.set(xlabel=time_label, ylabel=r'Time step $\Delta t$ ($\mu$s)', xlim=(edges[0], edges[-1]))
        if contact:
            ax.set_xscale('log')
        if contact or step.max()/step.min() >= 100:
            ax.set(yscale='log', ylim=(.8*step.min(), 1.25*step.max()))
        else:
            ax.set_ylim(0, 1.18*step.max())
        _save_png(fig, timestep)
    return record, weights, timestep



def _save_png(fig, path):
    """Expose a plot only once the full default-size NeatPlot PNG decodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        fig.savefig(part, format='png')
        with Image.open(part) as img:
            if img.format != 'PNG' or img.size != (1050, 787):
                raise ValueError(f'Unexpected NeatPlot output {path}: {img.size}')
            img.verify()
        part.replace(path)
    finally:
        plt.close(fig)
        part.unlink(missing_ok=True)
    return path


def _panel():
    fig, ax = plt.subplots()
    fig.get_layout_engine().set(w_pad=.04, h_pad=.035)
    return fig, ax


def _finish(fig, ax, path, columns=2):
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=columns,
              handlelength=1.6, columnspacing=1.08, handletextpad=.45,
              borderaxespad=.12, frameon=False)
    return _save_png(fig, path)


_COLOURS = ('#147d80', '#ba543d', '#8060b7', '#315f9f', '#333333')
_MARKS = ('s', 'o', '^', 'D', 'v')
_LINES = ('-', ':', '-.', '--', (0, (4, 2, 1, 2)))


def _line(ax, x, y, label, index, offset, count, *, log=False, steps=False):
    """Stagger open markers in physical time so coincident curves remain legible."""
    t = np.log(x) if log else x
    targets = np.linspace(t[0], t[-1], 8*count+2)[offset+1:-1:count]
    indices = np.unique([np.argmin(abs(t-q)) for q in targets]).tolist()
    kw = dict(color=_COLOURS[index], marker=_MARKS[index], ms=3.15, mfc='white', mew=.8)
    ax.plot(x, y, label=label, ls=_LINES[index], lw=1., markevery=indices,
            drawstyle='steps-pre' if steps else 'default', **kw)
    ax.plot(x[indices], y[indices], ls='none', zorder=5, **kw)


def write_droplet_panels(directory, number, names, gallery):
    """Combine the mesh/mode diagnostics, coalescing numerically equal histories."""
    data = {n: np.loadtxt(directory/n/'integration_history.csv', delimiter=',',
                           skiprows=1, ndmin=2) for n in names}
    result = []
    with plt.style.context(NEATPLOT_STYLE):
        for field in ('blend_weights','timestep'):
            fig, ax = _panel()
            traces = []
            for name, a in data.items():
                mode = name.split('_')[-1].title() if '_' in name else 'Adaptive'
                for col, suffix in ([(4,'')] if field=='timestep' else [
                        (2,r'$\theta_\gamma$'),(3,r'$\theta_\mu$')]):
                    y = a[:,col]*(1.e6 if col==4 else 1.)
                    for trace in traces:
                        if ((field=='timestep' or trace[2][0][1]==mode)
                            and np.array_equal(trace[0],a[:,1]) and np.array_equal(trace[1],y)):
                            trace[2].append((name,mode,suffix))
                            break
                    else:
                        traces.append([a[:,1],y,[(name,mode,suffix)]])
            for i,(time, values, members) in enumerate(traces):
                modes = sorted(set(m for n,m,s in members))
                suffixes = list(dict.fromkeys(s for n,m,s in members))
                group = 'All runs' if len(set(n for n,m,s in members))==len(names) else '/'.join(modes)
                if len(members)==1 and group=='Adaptive':
                    group = members[0][0].title()
                label = (group+' '+', '.join(suffixes)).strip()
                idx = {'Adaptive':0,'Explicit':1,'Implicit':2}.get(modes[0],i%5)
                if modes==['Adaptive'] and suffixes==[r'$\theta_\mu$']:
                    idx = 3
                if len(traces)>4:
                    idx = i%5
                _line(ax,time*1.e3,values,label,idx,i,len(traces),steps=True)
            ax.set(xlabel=r'Time $t$ (ms)',xlim=(0.,max(x[0][-1] for x in traces)*1.e3),
                   ylabel='Blend weight' if field=='blend_weights' else r'Time step $\Delta t$ ($\mu$s)')
            if field=='blend_weights':
                ax.set_ylim(-.065,1.065)
            else:
                ax.set_ylim(0,1.18*max(t[1].max() for t in traces))
            result.append(_finish(fig,ax,gallery/f'{number}_{field}.png'))
    return result


def _contact_data(path, tube):
    """Return accepted time, dt, weights and observables, plus rejected trials."""
    if tube:
        rows = [(v['time_s'],v['physical_h_s'],v['blend_beta_gamma'],v['blend_theta_mu'],
                 v['Cox_time_weight'],1.e3*v['bulk_height_m'],v['fitted_angle_deg'])
                for v in _stream_json(path/'scalars.jsonl') if v['step']]
        rejects = [(v['start_time_s'],v['physical_h_s']) for v in _stream_json(path/'attempts.jsonl')
                   if not v['accepted']]
    else:
        with (path/'case153_real_mesh_evolution_history.csv').open(newline='') as stream:
            rows = [(v['t_s'],v['integration_dt_s'],v['blend_beta_gamma'],v['blend_theta_mu'],
                     v.get('cox_time_weight',v['case153_implicit_cox_force_solve_active']),
                     v['case153_true_bridge_volume_ul'],0.)
                    for v in csv.DictReader(stream) if int(v['step'])]
        rejects = []
        if (path/'case153_rejected_trials.csv').exists():
            with (path/'case153_rejected_trials.csv').open(newline='') as stream:
                rejects = [(v['accepted_time_s'],v['attempted_dt_s']) for v in csv.DictReader(stream)]
    d = np.asarray(rows,dtype=float)
    if (not len(d) or not np.isfinite(d).all() or np.any(d[:,:2]<=0)
            or np.any(np.diff(d[:,0])<=0) or np.any((d[:,2:5]<0)|(d[:,2:5]>1))):
        raise ValueError(f'Invalid contact history in {path}')
    return d,np.asarray(rejects,dtype=float).reshape(-1,2)


def _reference(directory,tube,field):
    if tube:
        name = 'reference.csv' if field=='height' else 'reference_contact_angle.csv'
        data = np.loadtxt(directory/'input_freeze'/'Caprise'/name,delimiter=',',skiprows=1)
        data[:,0] *= 1000.
        return data
    with (directory/'validation_inputs'/'siekmann_2025_fig5a_volume.csv').open(newline='') as f:
        return np.asarray([(float(r['t_s']),float(r['Vbr_ul'])) for r in csv.DictReader(f)
                           if float(r['h0_um'])==300. and 0<=float(r['t_s'])<=3500.])


def write_contact_panels(directory, gallery, group, level='fine', *, partial=False):
    """Plot a controlled mesh, integration-mode or Cox comparison from one batch."""
    tube = directory.name=='case4'
    cases = [('coarse','Coarse',1),('fine','Fine',0)] if tube else [
             ('coarse','Coarse',1),('medium','Medium',0),('fine','Fine',2)]
    if group=='cox':
        cases = [(level,'Adaptive Cox',0),(level+'_cox_explicit','Explicit Cox',1),
                 (level+'_cox_implicit','Implicit Cox',2)]
    elif group=='mode':
        cases = [('fine','Adaptive',0),('fine_explicit','Explicit',1),('fine_implicit','Implicit',2)]
    elif group=='all':
        cases = [('fine','Fine adaptive',0),('coarse','Coarse adaptive',3),
                 ('fine_implicit','Fine implicit',2),('fine_explicit','Fine explicit',1)]
    elif group!='mesh':
        raise ValueError(group)
    trace = []
    for name,label,index in cases:
        path = directory/name
        history = path/('scalars.jsonl' if tube else 'case153_real_mesh_evolution_history.csv')
        if not history.is_file():
            if partial:
                return []
            raise FileNotFoundError(history)
        d,rejected = _contact_data(path,tube)
        if group=='cox' and index and np.any(d[:,4] != (index==2)):
            raise ValueError(f'Wrong Cox endpoint in {path}')
        if group=='cox':
            config = json.loads((path/('meta.json' if tube else 'fast_run_identity.json')).read_bytes())
            if config['blend_mode']!='adaptive' or config['mass_discretization']!='consistent':
                raise ValueError(f'Wrong physical integration in {path}')
        if d[-1,0] < (1. if tube else 3500.)*(1-1.e-10):
            label += ' (partial)'
        trace.append((label,index,d,rejected))
    stem = ('4' if tube else '5') + (f'_cox_{level}' if group=='cox' else '')
    time_unit = 1000. if tube else 1.
    dt_unit = 1.e6 if tube else 1.
    xlabel = 'Time since release (ms)' if tube else r'Time $t$ (s)'
    ylabel = r'Time step $\Delta t$ ($\mu$s)' if tube else r'Time step $\Delta t$ (s)'
    result = []
    with plt.style.context(NEATPLOT_STYLE):
        if group!='all':
            fields = [('height',5,'Volume-equivalent rise (mm)'),('angle',6,'Apparent contact angle (°)')] if tube else [
                      ('volume',5,r'Bridge volume $V_{\mathrm{br}}$ ($\mu$L)')]
            for field,col,title in fields:
                fig,ax = _panel()
                end = min(d[-1,0] for _,_,d,_ in trace)
                inset = None
                if not tube and group=='cox' and end<350.:
                    inset = ax.inset_axes([.38,.29,.57,.4])
                    inset.tick_params(labelsize=5.8,length=2,pad=1.)
                    inset.set_xlabel('Time (s)',fontsize=6,labelpad=1.2)
                    inset.set_ylabel(r'$V_{\mathrm{br}}$ ($\mu$L)',fontsize=6,labelpad=1.2)
                for j,(label,idx,d,_) in enumerate(trace):
                    _line(ax,d[:,0]*time_unit,d[:,col],label,idx,j,len(trace),log=tube)
                    if inset is not None:
                        early = d[d[:,0]<=end]
                        if len(early):
                            _line(inset,early[:,0],early[:,col],label,idx,j,len(trace))
                ref = _reference(directory,tube,field)
                ax.plot(*ref.T,ls='none',marker='o',ms=2.7,mew=0,color='#282828',label='Experiment',zorder=6)
                ax.set(xlabel=xlabel,ylabel=title,xscale='log' if tube else 'linear')
                suffix = field if group=='cox' or not tube else group+'_'+field
                result.append(_finish(fig,ax,gallery/f'{stem}_{suffix}.png'))
        if group=='mode' or (group=='mesh' and tube):
            return result
        fig,ax = _panel()
        has_rejections = False
        for j,(label,idx,d,r) in enumerate(trace):
            _line(ax,d[:,0]*time_unit,d[:,1]*dt_unit,label,idx,j,len(trace),log=True,steps=True)
            if len(r):
                # Log time requires positive abscissae. Initial rejected trials
                # at zero are retained in the CSV and linear startup view.
                rejected = r[r[:,0]>0]
                if len(rejected):
                    ax.plot(rejected[:,0]*time_unit,rejected[:,1]*dt_unit,'x',ms=2.6,
                            mew=.6,color=_COLOURS[idx],label=None if has_rejections else 'Rejected trials')
                    has_rejections = True
        ax.set(xscale='log',yscale='log',xlabel=xlabel,ylabel=ylabel)
        result.append(_finish(fig,ax,gallery/f'{stem}_timestep{"_mesh" if group=="mesh" else ""}.png'))
        if group=='cox' and not tube:
            fig,ax = _panel()
            for j,(label,idx,d,r) in enumerate(trace):
                early = d[d[:,0]<=.08]
                if len(early):
                    _line(ax,early[:,0]*1.e3,early[:,1]*1.e6,label,idx,j,3,steps=True)
                if len(r):
                    rr = r[r[:,0]<=.08]
                    ax.plot(rr[:,0]*1.e3,rr[:,1]*1.e6,'x',ms=3,mew=.7,color=_COLOURS[idx])
            ax.set(yscale='log',xlabel=r'Time $t$ (ms)',ylabel=r'Time step $\Delta t$ ($\mu$s)',xlim=(-1.,81.))
            result.append(_finish(fig,ax,gallery/f'{stem}_timestep_startup.png'))
        if group=='cox' or group=='all' or not tube:
            fig,ax = _panel()
            # The bridge mesh panel uses colour index 2 for the fine mesh.
            weight_index = 2 if not tube and group=='mesh' else 0
            weight_name,_,d,_ = next(row for row in trace if row[1]==weight_index)
            for j,label in enumerate((r'$\theta_\gamma$',r'$\theta_\mu$',r'$\theta_{\mathrm{Cox}}$')):
                if group in ('all','mesh'):
                    label = 'Fine '+label
                if '(partial)' in weight_name:
                    label += ' (partial)'
                _line(ax,d[:,0]*time_unit,d[:,j+2],label,(0,2,1)[j],j,3,log=True,steps=True)
            if group=='cox':
                for j,(label,idx,fields,_) in enumerate(trace[1:],1):
                    _line(ax,fields[:,0]*time_unit,fields[:,4],label,idx+2,j,3,log=True,steps=True)
            elif group=='all':
                for j,(label,idx,fields,_) in enumerate(trace[1:],1):
                    if idx==3:
                        for col,sym in ((2,r'$\theta_\gamma$'),(3,r'$\theta_\mu$')):
                            _line(ax,fields[:,0]*time_unit,fields[:,col],'Coarse '+sym,3 if col==2 else 4,j+col,6,log=True,steps=True)
                    else:
                        _line(ax,fields[:,0]*time_unit,fields[:,2],label.replace(' (partial)','*'),idx,j,4,log=True,steps=True)
                if any('(partial)' in label for label,_,_,_ in trace):
                    ax.text(.02,.12,'* Partial run',transform=ax.transAxes,fontsize=6.)
            ax.set(xscale='log',xlabel=xlabel,ylabel='Blend weight',ylim=(-.064,1.065))
            result.append(_finish(fig,ax,gallery/f'{stem}_blend_weights.png',3))
    return result




def write_progress_panels(run):
    """Emit labelled previews synchronously from an accepted-step checkpoint."""
    parent = Path(os.environ['CAPILLARY_SUITE_OUTPUT'])
    run = Path(run)
    gallery = parent/'Benchmark_results_NeatPlot'
    try:
        files = list(write_time_integration_outputs(run,partial=True))
        number = run.parent.name
        if number in ('case4','case5') and '_cox_explicit' in run.name:
            files.extend(write_contact_panels(run.parent,gallery,'cox',run.name.split('_')[0],partial=True))
        elif number=='case4' and run.name=='fine_explicit':
            for key in ('mode','all'):
                files.extend(write_contact_panels(run.parent,gallery,key,partial=True))
        report = dict(status='partial', outputs=[str(p.relative_to(parent)) for p in files])
    except Exception as error:
        # Diagnostics cannot change the acceptance of a physical step.
        report = dict(status='preview_failed',error=repr(error))
        print(f'Preview failed for {run}: {error}',file=sys.stderr,flush=True)
    (run/'preview.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='Allow a plot of a running case')
    parser.add_argument('--amplitude-only', action='store_true', help='Export only the observable comparisons')
    parser.add_argument('--baseline', type=Path, help='Overlay the completed baseline simulation')
    options = parser.parse_args()
    root = options.run_root.resolve()
    out = options.out.resolve()
    if (root/'live_progress.json').is_file():
        run_case = json.loads((root/'live_progress.json').read_text())['case']
        inputs = [(root, panel) for panel in PANELS if panel.case == run_case]
    else:
        inputs = [(root/panel.case, panel) for panel in PANELS
                  if (root/panel.case/'live_progress.json').is_file()]
    if not inputs:
        parser.error(f'No saved droplet runs found in {root}')
    cases = [load_trajectory(run, panel, allow_partial=options.partial) for run, panel in inputs]
    baselines = {}
    if options.baseline is not None:
        baseline_root = options.baseline.resolve()
        for case in cases:
            panel = case.panel
            run = baseline_root if (baseline_root/'live_progress.json').is_file() else baseline_root/panel.case
            baseline = load_trajectory(run, panel, allow_partial=False)
            require(baseline.provenance['reference_sha256'] == case.provenance['reference_sha256'],
                    panel.case, 'baseline reference data differ')
            require(baseline.provenance['requested_horizon_s'] == case.provenance['requested_horizon_s'],
                    panel.case, 'baseline and current horizons differ')
            baselines[panel.case] = baseline
            case.provenance['baseline_simulation'] = {
                'run_directory': str(run),
                'initial_vertices': baseline.provenance['initial_vertices'],
                'scalars_sha256': baseline.provenance['final_input_sha256']['scalars.jsonl'],
            }
    partial = any(case.status['status'] != 'complete' for case in cases)
    plt.rcdefaults()
    plt.style.use(NEATPLOT_STYLE)
    size = tuple(plt.rcParams['figure.figsize'])
    dpi = plt.rcParams['figure.dpi']
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        case.provenance['amplitude_figure'] = plot_observable(case, out, baselines.get(case.panel.case))
        if not options.amplitude_only:
            case.provenance['weight_figure'] = plot_weights(case, out)
    (out/'plot_manifest.json').write_text(json.dumps({
        'contains_incomplete_runs': partial,
        'style': dict(name='NeatPlot standard', size_in=size, dpi=dpi),
        'time_axis': 'elapsed simulation time; reference time minus saved offset',
        'weights': (None if options.amplitude_only else
                    'Applied blend_beta_gamma and blend_theta_mu from both accepted half steps'),
        'cases': {case.panel.case: case.provenance for case in cases},
    }, indent=2, allow_nan=False)+'\n')
    print(out, flush=True)


if __name__ == '__main__':
    main()
