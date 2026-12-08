#!/usr/bin/env python3
"""laneF (2026-12): the pressure force as the gradient of the stored
compression energy (``pressure_force='energy_gradient'``), tables.

MEASUREMENT ONLY, no time loop: the runs are made by
``diagnose_lane_d_arms.py run`` and ``diagnose_lane_p_budget.py run``
(arms ``*_eg``), the static force test by ``diagnose_lane_p_budget.py
gradient``.  This script prints what those do not:

    reference --dim D --arm ARM [--arm ARM ...]
        size of the reference force ``v.F_ref`` of
        ``force_balance='reference_residual'`` that the arm's setup
        records, by vertex class (interface, bulk next to the interface,
        other bulk), in units of the Laplace force per interface vertex
        ``gamma (dim - 1) / R0 * (interface measure) / n_interface``.
    closure --out DIR
        for every ``lanePbudget.json`` under DIR: the work of the
        pressure force, the compression energy stored after the first
        call, and their sum (zero for a force that is the gradient of
        the stored energy, up to the order of the time step).
    ab --out DIR
        one row per ``laneD.json`` under DIR: l2 against both
        references, the signed late error, the excursion and KE max.

    figure --out DIR --png FILE [--cadence p2]
        the trajectory of the scored radius of the centred and the
        energy-gradient arm ``fb_<cadence>[_eg]`` under DIR (2D: the
        apex; 3D: R_max) with the two-fluid reference of the score.

Repo root, ddg env python.  The lane log is
``docs_temp/debug_session/laneF-energy-gradient-pressure.md``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet import (  # noqa: E402
    diagnose_lane_d_arms as arms,
)
from cases_dynamic.oscillating_droplet.diagnose_lane_p_budget import (  # noqa: E402
    PARTS, perturbation_energy,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, gamma,
)


def reference(dim: int, arm: str) -> dict:
    """Sizes of the recorded reference force of *arm* (eps = 0 is the
    state it is recorded in; the perturbed setup records the same)."""
    methods = arms.arm_methods(dim, arm)
    HC, bV, _mps, _bc, _dudt, _r, params = arms._setup(
        methods, dim, **arms.arm_setup(dim, arm))
    verts = [v for v in HC.V if v not in bV]
    iface = [v for v in verts if getattr(v, 'is_interface', False)]
    row = [v for v in verts if not getattr(v, 'is_interface', False)
           and any(getattr(w, 'is_interface', False) for w in v.nn)]
    rest = [v for v in verts if v not in set(iface) and v not in set(row)]
    measure = 2 * np.pi * R0 if dim == 2 else 4 * np.pi * R0 ** 2
    laplace = gamma * (dim - 1) / R0 * measure / len(iface)

    def rms(vs):
        return float(np.sqrt(np.mean(
            [float(np.dot(v.F_ref, v.F_ref)) for v in vs]))) / laplace

    def radial(vs):
        return float(np.mean([float(np.dot(
            v.F_ref, v.x_a[:dim] / np.linalg.norm(v.x_a[:dim])))
            for v in vs])) / laplace
    doc = {'dim': dim, 'arm': arm, 'n_interface': len(iface),
           'laplace_force_per_interface_vertex': laplace,
           'F_ref_max_over_laplace': params['reference_force_max'] / laplace,
           'rms_interface': rms(iface), 'rms_first_bulk_row': rms(row),
           'rms_other_bulk': rms(rest),
           'mean_radial_interface': radial(iface),
           'sum_abs_all_over_sum_laplace': float(sum(
               np.linalg.norm(v.F_ref) for v in verts)) / (laplace * len(iface))}
    print(json.dumps(doc, indent=1))
    return doc


def closure(out: str) -> None:
    print('| run | dt | work of the pressure force | compression energy '
          'stored after the first call | sum | work of the reference '
          'force | viscous work | surface energy released | l2 | '
          'l2 two-fluid | late error |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for path in sorted(glob.glob(os.path.join(out, '*', 'results',
                                              'lanePbudget.json'))):
        with open(path) as f:
            d = json.load(f)
        name = os.path.basename(os.path.dirname(os.path.dirname(path)))
        w = {p: sum(d['work_over_E0'][t][p] for t in d['work_over_E0'])
             for p in PARTS}
        first, last = d['energies_first'], d['energies_last']
        stored = (last[2] - first[2]) / d['E0']
        print(f"| `{name}` | {d['dt']:.4e} | {w['pressure']:+.5f} | "
              f"{stored:+.5f} | {w['pressure'] + stored:+.2e} | "
              f"{w['reference']:+.5f} | {w['viscous']:+.5f} | "
              f"{(first[1] - last[1]) / d['E0']:+.5f} | {d['l2']:.5f} | "
              f"{d['l2_two_fluid']:.5f} | "
              f"{d['quarter_mean_err_two_fluid'][-1]:+.4f} |")


def ab(out: str) -> None:
    print('| run | l2 | l2 two-fluid | late error | R_max, R_min '
          '[, apex] excursion / (eps R0) | KE max / E0 | mass drift |')
    print('|---|---|---|---|---|---|---|')
    for path in sorted(glob.glob(os.path.join(out, '*', 'results',
                                              'laneD.json'))):
        with open(path) as f:
            d = json.load(f)
        name = os.path.basename(os.path.dirname(os.path.dirname(path)))
        exc = ', '.join(f'{x:+.4f}' for x in d['excursion'])
        print(f"| `{name}` | {d['l2']!r} | {d['l2_two_fluid']!r} | "
              f"{d['quarter_mean_err_two_fluid'][-1]:+.4f} | {exc} | "
              f"{d['KE_max'] / perturbation_energy(d['dim']):.4f} | "
              f"{d['mass_drift']:.1e} |")


def figure(out: str, png: str, cadence: str = 'p2') -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from cases_dynamic.oscillating_droplet.src._analytical import (
        radius_perturbation_two_fluid,
    )
    from cases_dynamic.oscillating_droplet.src._params import (
        epsilon, l,
    )

    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    style = {'': ('tab:orange', '-', 'centred flux'),
             '_eg': ('tab:blue', '--', 'energy gradient')}
    scale = epsilon * R0
    for ax, dim in zip(axes, (2, 3)):
        for sfx, (color, ls, label) in style.items():
            res = os.path.join(out, f'{dim}d_fb_{cadence}{sfx}', 'results')
            with open(os.path.join(res, 'diag_series.json')) as f:
                diags = json.load(f)['diags']
            with open(os.path.join(res, 'score.json')) as f:
                tf = json.load(f)['inputs_two_fluid']
            t = np.array([float(d['t']) for d in diags])
            if dim == 2:
                r = np.array([float(d['r_apex']) for d in diags])
                th = np.array([float(d['theta_apex']) for d in diags])
            else:
                r = np.array([float(d['R_max']) for d in diags])
                th = np.zeros_like(t)
            if not sfx:
                ref = np.array([float(radius_perturbation_two_fluid(
                    ti, thi, R0, epsilon, l, tf['omega'], tf['beta']))
                    for ti, thi in zip(t, th)])
                ax.plot(t, (ref - R0) / scale, color='k', ls='-', lw=0.9,
                        label='two-fluid mode')
            ax.plot(t, (r - R0) / scale, color=color, ls=ls, label=label)
        ax.set_xlabel('$t$ [s]')
        ax.set_ylabel(r'$(r - R_0) / (\epsilon R_0)$')
        ax.text(0.97, 0.93, f'{dim}D', transform=ax.transAxes, ha='right',
                va='top', fontweight='bold')
    axes[0].legend(frameon=False, fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print('written', png)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('reference')
    p.add_argument('--dim', type=int, required=True)
    p.add_argument('--arm', action='append', required=True)
    for name in ('closure', 'ab'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True)
    p = sub.add_parser('figure')
    p.add_argument('--out', required=True)
    p.add_argument('--png', required=True)
    p.add_argument('--cadence', default='p2')
    a = ap.parse_args()
    if a.cmd == 'figure':
        figure(a.out, a.png, a.cadence)
    elif a.cmd == 'reference':
        for arm in a.arm:
            reference(a.dim, arm)
    elif a.cmd == 'closure':
        closure(a.out)
    else:
        ab(a.out)
