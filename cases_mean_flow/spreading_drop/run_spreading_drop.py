#!/usr/bin/env python3
"""Equilibrium shape of a spreading (sessile) drop with a moving
contact line -- the sessile counterpart of
``cases_mean_flow/bubble/run_bubble.py``.

A drop of the target volume sits on a flat substrate; the contact line
is free to slide on it and is held at the equilibrium contact angle
``theta_e`` (e.g. ``pi/4``) by the Young (wetting) force of
:mod:`ddgclib.operators.free_surface`.  The mean-flow relaxation of
``cases_mean_flow.spreading_drop.relax`` then finds the shape: the
discrete Young-Laplace equilibrium of surface tension, the polytropic
volume constraint and gravity (Bond number ``Bo``).

The result is validated against the axisymmetric Young-Laplace profile
of :mod:`cases_mean_flow.spreading_drop.axisymmetric`, which is the
exact solution the 3D mesh has to reproduce.

Usage::

    python cases_mean_flow/spreading_drop/run_spreading_drop.py \\
        [--bo 0.4] [--theta 0.7854] [--radtop 1.0] [--edge 0.06] \\
        [--steps 400] [--theta-init 1.5708] [--out figs/run]

Outputs (in ``--out``): ``profile.png`` (3D shape and the meridian
profile against the axisymmetric solution), ``history.png`` (the
convergence of contact radius, height, volume, contact angle) and
``summary.txt``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..'))

from cases_mean_flow.spreading_drop.axisymmetric import (  # noqa: E402
    sessile_profile, spherical_cap_radius, spherical_cap_volume,
)
from cases_mean_flow.spreading_drop.forces import (  # noqa: E402
    drop_energy, wetted_area,
)
from cases_mean_flow.spreading_drop.mesh import (  # noqa: E402
    cap_mesh, edge_statistics, mesh_statistics, vertex_profile,
)
from cases_mean_flow.spreading_drop.relax import relax  # noqa: E402


def drop_params(Bo, theta_e, RadTop=1.0, gamma=1.0, gravity=1.0,
                polytropic=5.0):
    """Parameter dictionary of a run (the bubble case's ``prm``)."""
    profile = sessile_profile(Bo, theta_e, RadTop=RadTop)
    return dict(contactAng=theta_e, gamma=gamma, gravity=gravity,
                density=Bo * gamma / gravity / RadTop ** 2,
                targetVol=profile['volume'],
                targetPressure=2.0 * gamma / RadTop,
                polytropic=polytropic), profile


def build_IC(params, RadTop, theta_init=None, target_edge=0.06,
             n_rings=None, profile=None):
    """Spherical-cap initial shape.

    By default the cap has the target volume *and* the target apex
    radius of curvature (like the pinned-bubble case, whose initial
    cap also matches the apex curvature), so the relaxation only has to
    move the contact line and flatten the shape under gravity.  With
    ``theta_init`` the drop starts at that contact angle instead and
    spreads / shrinks to ``theta_e``.  With ``theta_init='axisymmetric'``
    the mesh is spun directly from the reference profile (``profile``,
    the dict of :func:`...axisymmetric.sessile_profile`): that starts
    the run at the continuum solution, which isolates the mesh
    discretisation error from the spreading transient - useful for mesh
    convergence studies of slowly relaxing (obtuse) drops.
    """
    if theta_init == 'axisymmetric':
        from cases_mean_flow.spreading_drop.mesh import profile_mesh
        r, z = profile['r'], profile['height'] - profile['z']
        if n_rings is None:
            from cases_mean_flow.spreading_drop.axisymmetric import \
                profile_arc_length
            n_rings = max(4, int(round(profile_arc_length(profile)
                                        / max(target_edge, 1e-12))))
        return profile_mesh(r, z, n_rings=n_rings) + (theta_init,)
    if theta_init is None:
        from scipy.optimize import brentq
        theta_init = brentq(
            lambda t: spherical_cap_volume(RadTop, t) - params['targetVol'],
            1e-3, np.pi - 1e-3)
    else:   # keep the volume, change the angle
        RadSphere = spherical_cap_radius(params['targetVol'], theta_init)
        return cap_mesh(RadSphere, theta_init, target_edge=target_edge,
                        n_rings=n_rings) + (theta_init,)
    return cap_mesh(RadTop, theta_init, target_edge=target_edge,
                   n_rings=n_rings) + (theta_init,)


def run(Bo=0.4, theta_e=np.pi / 4, RadTop=1.0, target_edge=0.06,
        nSteps=400, stepSize=0.1, theta_init=None, outdir=None,
        verbose=True, tol=None, n_rings=None):
    """Run one spreading-drop simulation; returns a result dictionary."""
    params, profile = drop_params(Bo, theta_e, RadTop=RadTop)
    HC, bV, tris, theta0 = build_IC(params, RadTop, theta_init,
                                  target_edge, n_rings=n_rings,
                                  profile=profile)
    if verbose:
        print(f'spreading drop: Bo={Bo} theta_e={theta_e:.4f} '
              f'RadTop={RadTop} edge={target_edge}')
        print(f'  target volume {params["targetVol"]:.4f}, '
              f'contact radius {profile["RadFoot"]:.4f}, '
              f'height {profile["height"]:.4f}')
        if theta0 == 'axisymmetric':
            print('  IC: axisymmetric profile, '
                  f'{mesh_statistics(HC, bV)["n_vertices"]} vertices')
        else:
            print(f'  IC: spherical cap, contact angle {theta0:.4f}, '
                  f'{mesh_statistics(HC, bV)["n_vertices"]} vertices')
    e_min, e_mean, e_max = edge_statistics(HC)
    history = relax(HC, bV, params, nSteps=nSteps, stepSize=stepSize,
                    minEdge=0.5 * e_min, maxEdge=1.6 * e_max,
                    maxMove=0.1 * e_min, logEvery=max(1, nSteps // 10),
                    verbose=verbose, tol=tol)
    stats = mesh_statistics(HC, bV)
    energy = drop_energy(HC, bV, params)
    r, z = vertex_profile(HC)
    from cases_mean_flow.spreading_drop.mesh import surface_triangles
    index = {v.x: i for i, v in enumerate(HC.V)}
    tris = [[index[w.x] for w in T] for T in surface_triangles(HC)]
    result = dict(Bo=Bo, theta_e=theta_e, RadTop=RadTop,
                  target_edge=target_edge, theta_init=theta0,
                  nSteps=nSteps, history=history, stats=stats,
                  energy=energy, r=r, z=z,
                  profile=profile, params={k: v for k, v in params.items()},
                  vertices=np.array([v.x for v in HC.V]), triangles=tris)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        _report(result, outdir)
    return result


def _surface_area(profile):
    """Area of the axisymmetric profile (surface of revolution)."""
    r = profile['r']
    z = profile['height'] - profile['z']
    return float(2 * np.pi * np.sum(0.5 * (r[:-1] + r[1:])
                                    * np.hypot(np.diff(r), np.diff(z))))


def _report(result, outdir):
    """Write the summary, the history and the final vertex positions."""
    stats, prof = result['stats'], result['profile']
    lines = [
        f'spreading drop, Bo={result["Bo"]}, theta_e={result["theta_e"]:.4f}',
        f'  steps {result["nSteps"]}, {stats["n_vertices"]} vertices, '
        f'{stats["n_contact"]} on the contact line',
        '',
        f'  {"quantity":<14}{"3D mesh":>12}{"axisymmetric":>14}'
        f'{"rel. error":>12}',
    ]
    for name, key, mesh in (('volume', 'volume', stats['volume']),
                             ('contact radius', 'RadFoot', stats['RadFoot']),
                             ('height', 'height', stats['height']),
                             ('contact angle', 'psi_end',
                              result['history'][-1]['contactAng'])):
        target = prof[key] if key != 'psi_end' else prof['psi'][-1]
        lines.append(f'  {name:<14}{mesh:>12.4f}{target:>14.4f}'
                     f'{(mesh - target) / target:>12.2%}')
    prof_area = _surface_area(prof)
    lines.append(f'  {"area":<14}{stats["area"]:>12.4f}'
                 f'{prof_area:>14.4f}'
                 f'{(stats["area"] - prof_area) / prof_area:>12.2%}')
    with open(os.path.join(outdir, 'summary.txt'), 'w') as fh:
        print('\n'.join(lines), file=fh)
    with open(os.path.join(outdir, 'history.json'), 'w') as fh:
        json.dump(result['history'], fh, indent=1)
    np.save(os.path.join(outdir, 'vertices.npy'), result['vertices'])
    np.save(os.path.join(outdir, 'profile_rz.npy'),
            np.stack((result['r'], result['z'])))
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--bo', type=float, default=0.4, help='Bond number')
    p.add_argument('--theta', type=float, default=np.pi / 4,
                   help='contact angle [rad]')
    p.add_argument('--radtop', type=float, default=1.0,
                   help='apex radius of curvature [m]')
    p.add_argument('--edge', type=float, default=0.06,
                   help='target edge length of the mesh [m]')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--stepsize', type=float, default=0.1)
    p.add_argument('--theta-init', type=float, default=None,
                   help='contact angle of the initial spherical cap [rad]')
    p.add_argument('--out', default=None, help='output directory')
    a = p.parse_args()
    run(Bo=a.bo, theta_e=a.theta, RadTop=a.radtop, target_edge=a.edge,
        nSteps=a.steps, stepSize=a.stepsize, theta_init=a.theta_init,
        outdir=a.out)


if __name__ == '__main__':
    main()
