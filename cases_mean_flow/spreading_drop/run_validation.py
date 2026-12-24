#!/usr/bin/env python3
"""Validate the 3D spreading-drop simulations against the axisymmetric
Young-Laplace solution, over a few Bond numbers and contact angles.

For every ``(Bo, theta_e)`` of the sweep the drop is relaxed from a
spherical-cap initial shape (``cases_mean_flow.spreading_drop.run``) and
compared with the axisymmetric profile of the same Bond number,
contact angle and volume: the meridian profile, the contact radius, the
height, the volume and the contact angle.  A second figure shows the
mesh convergence of one case (the errors against the axisymmetric
solution fall with the edge length).

Usage::

    python cases_mean_flow/spreading_drop/run_validation.py [--quick]

Outputs, in ``figs/``: ``profiles_grid.png``, ``errors.png``,
``convergence.png``, ``summary.csv`` and ``results.pkl``.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..'))

from cases_mean_flow.spreading_drop.axisymmetric import (  # noqa: E402
    profile_arc_length, profile_distance, sessile_profile,
    spherical_cap_radius, spherical_cap_volume,
)
from cases_mean_flow.spreading_drop.mesh import mesh_statistics  # noqa: E402
from cases_mean_flow.spreading_drop.plotting import (  # noqa: E402
    plot_profile, plot_profiles_grid,
)
from cases_mean_flow.spreading_drop.run_spreading_drop import (  # noqa: E402
    build_IC, drop_params, run,
)

HERE = os.path.dirname(os.path.abspath(__file__))
BOS = (0.1, 0.4, 1.0)
THETAS = (np.pi / 4, np.pi / 2, 3 * np.pi / 4)
N_RINGS = 16          # polar rings of the initial cap


def edge_for(Bo, theta_e, RadTop=1.0, n_rings=N_RINGS):
    """Edge length that puts ``n_rings`` polar rings on the initial cap.

    ``cap_mesh`` rounds a ``target_edge`` up to a power-of-two ring
    count, so ``n_rings`` should be a power of two for the edge length
    to be honoured exactly.
    """
    from scipy.optimize import brentq
    params, profile = drop_params(Bo, theta_e, RadTop=RadTop)
    theta0 = brentq(lambda t: spherical_cap_volume(RadTop, t)
                    - params['targetVol'], 1e-3, np.pi - 1e-3)
    return RadTop * theta0 / n_rings


def metrics(result):
    """Error measures of one run against its axisymmetric reference."""
    prof = result['profile']
    stats = result['stats']
    _, rms = profile_distance(result['r'], result['z'], prof)
    height = prof['height']
    return dict(
        Bo=result['Bo'], theta_e=result['theta_e'],
        theta_e_deg=np.degrees(result['theta_e']),
        vertices=stats['n_vertices'],
        contact_radius=stats['RadFoot'],
        contact_radius_ref=prof['RadFoot'],
        contact_radius_err=abs(stats['RadFoot'] - prof['RadFoot'])
        / prof['RadFoot'],
        height=stats['height'], height_ref=height,
        height_err=abs(stats['height'] - height) / height,
        volume=stats['volume'], volume_ref=prof['volume'],
        volume_err=abs(stats['volume'] - prof['volume']) / prof['volume'],
        contact_angle=np.degrees(result['history'][-1]['contactAng']),
        contact_angle_ref=np.degrees(prof['psi'][-1]),
        contact_angle_err=abs(np.degrees(result['history'][-1]['contactAng']
                                        - prof['psi'][-1])),
        profile_rms=rms, profile_rms_rel=rms / height,
        max_force=result['history'][-1]['maxForce'],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--quick', action='store_true',
                   help='one Bond number / contact angle only (smoke test)')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--rings', type=int, default=N_RINGS)
    p.add_argument('--out', default=os.path.join(HERE, 'figs'))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    bos = (0.4,) if a.quick else BOS
    thetas = (np.pi / 4,) if a.quick else THETAS

    results = []
    for Bo in bos:
        for theta_e in thetas:
            edge = edge_for(Bo, theta_e, n_rings=a.rings)
            outdir = os.path.join(a.out, 'run_Bo%g_theta%g'
                                  % (Bo, round(np.degrees(theta_e))))
            res = run(Bo=Bo, theta_e=theta_e, target_edge=edge,
                      nSteps=a.steps, outdir=outdir)
            res['metrics'] = metrics(res)
            results.append(res)
            print('  metrics:', {k: (round(v, 5) if isinstance(v, float) else v)
                                 for k, v in res['metrics'].items()}, flush=True)

    with open(os.path.join(a.out, 'results.pkl'), 'wb') as fh:
        pickle.dump(results, fh)

    # ---- figures -----------------------------------------------------
    plot_profiles_grid(results, os.path.join(a.out, 'profiles_grid.png'),
                       Bos=list(bos), thetas=list(thetas))
    for res in results:
        plot_profile(res, os.path.join(
            a.out, 'run_Bo%g_theta%g'
            % (res['Bo'], round(np.degrees(res['theta_e']))) + '.png'))
    _plot_errors(results, os.path.join(a.out, 'errors.png'))
    _table(results, os.path.join(a.out, 'summary.csv'))

    if not a.quick:
        _convergence(a.out, steps=a.steps)


def _plot_errors(results, fname):
    """Bar chart of the relative errors of the sweep."""
    rows = [r['metrics'] for r in results]
    keys = [('contact_radius_err', 'contact radius'),
            ('height_err', 'height'),
            ('volume_err', 'volume'),
            ('profile_rms_rel', 'profile RMS / height')]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4),
                              sharey=True)
    x = np.arange(len(rows))
    labels = [f'Bo {r["Bo"]}\n{r["contact_angle_ref"]:.0f} deg' for r in rows]
    for ax, (key, label) in zip(axes, keys):
        ax.bar(x, [r[key] * 100 for r in rows], color='0.6')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5, rotation=90)
        ax.set_title(f'{label} error [%]', fontsize=9)
        ax.axhline(0, c='k', lw=0.6)
    fig.suptitle('3D mesh against the axisymmetric Young-Laplace solution')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def _table(results, fname):
    rows = [r['metrics'] for r in results]
    keys = ['Bo', 'theta_e_deg', 'vertices', 'contact_radius',
            'contact_radius_ref', 'contact_radius_err', 'height',
            'height_ref', 'height_err', 'volume', 'volume_ref', 'volume_err',
            'contact_angle', 'contact_angle_ref', 'contact_angle_err',
            'profile_rms_rel', 'max_force']
    with open(fname, 'w') as fh:
        print(','.join(keys), file=fh)
        for r in rows:
            print(','.join(f'{r[k]:.6g}' if isinstance(r[k], float)
                           else str(r[k]) for k in keys), file=fh)
    print(open(fname).read())


def _convergence(outdir, steps=300, Bo=0.4, theta_e=np.pi / 4):
    """Mesh convergence of one case: errors against the edge length."""
    from cases_mean_flow.spreading_drop.run_spreading_drop import drop_params
    params, profile = drop_params(Bo, theta_e)
    points = []
    for rings in (8, 12, 16):     # explicit ring counts (see cap_mesh)
        res = run(Bo=Bo, theta_e=theta_e, nSteps=steps, n_rings=rings,
                  tol=2e-5, verbose=False)
        m = metrics(res)
        points.append((edge, m))
        print(f'  convergence: rings={rings} '
              f'edge={m["edge"]:.4f} maxF={m["max_force"]:.1e} '
              f'Rf err={m["contact_radius_err"]:.2%} '
              f'profile rms={m["profile_rms_rel"]:.2%}', flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    e = [p[0] for p in points]
    for ax, key, label in ((axes[0], 'contact_radius_err', 'contact radius'),
                           (axes[1], 'profile_rms_rel',
                            'profile RMS / height')):
        ax.loglog(e, [p[1][key] for p in points], 'o-', label='3D mesh')
        ax.set_xlabel('mesh edge length')
        ax.set_ylabel(f'{label} error')
        ax.grid(True, which='both', alpha=0.3)
    axes[0].loglog(e, [p[1]['contact_radius_err'] for p in points], 'o-')
    ref = [p[1]['contact_radius_err'] for p in points]
    axes[0].loglog(e, [ref[0] * (e[0] / ei) for ei in e], 'k:', label='O(h)')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Mesh convergence, Bo = {Bo}, contact angle = '
                 f'{np.degrees(theta_e):.0f} deg')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(outdir, 'convergence.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
