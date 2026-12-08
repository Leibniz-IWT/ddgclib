"""Why the x-periodic shear wave of ``benchmarks/dynamic`` converged with
neither viscous flux (diagnosis, 2026-12-07).

Setup of ``benchmarks/dynamic/_harness.py:build_decaying_sinusoid``: the
channel 0 <= y <= h, period L = 2 h in x, walls at rest, u = U0 sin(pi y / h),
frozen mesh, forward Euler, 400 steps of 2e-4 (nu = 0.1).  Arms:

    simplex_gradient      the library cotangent flux (seam-aware since
                          2026-12-07; before, the seam simplices were read
                          with raw coordinates)
    two_point             the library two-point flux
    two_point_min_image   the same with the edge vector d_ij of the flux
                          unwrapped by the minimum-image rule (a diagnostic
                          patch of this script, not a library method)

Measured: the KE decay rate against nu k^2 (an integrated quantity) and the
nodal L2 error E = ||u_h - u_exact|| / ||u_exact|| at the end
(``ddgclib.analytical.interpolant_l2_error``).  Static check on the same
meshes: the viscous force of the quadratic field u = (y^2 / 2, 0) on every
free cell against its exact integral,

    R_i = F_i,x / int_{S_i} mu grad(u_x) . n dS = F_i,x / (mu V_i),

(exact: R_i = 1), split into the cells next to a wall, the cells with a
seam edge and the others.

    python cases_dynamic/shear_verification/diagnose_benchmark_shear_wave.py 2 3 4
    python cases_dynamic/shear_verification/diagnose_benchmark_shear_wave.py quadratic 2 3 4 5
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from functools import partial

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'benchmarks', 'dynamic'))

from _harness import DEFAULTS, build_decaying_sinusoid  # noqa: E402

import ddgclib.operators.stress as stress  # noqa: E402
from ddgclib.analytical import interpolant_l2_error  # noqa: E402
from ddgclib.dynamic_integrators import euler  # noqa: E402

_TWO_POINT = stress._viscous_flux_two_point


def _min_image_two_point(period: float):
    def flux(mu, delta_u, d_ij, A_ij):
        d = np.array(d_ij, dtype=float)
        d[0] -= period * np.round(d[0] / period)
        return _TWO_POINT(mu, delta_u, d, A_ij)
    return flux


def run(arm: str, refinement: int) -> dict:
    p = {**DEFAULTS, 'refinement': refinement}
    HC, bV, _bounds, k = build_decaying_sinusoid(
        refinement, p['L'], p['h'], p['rho0'], p['U0'])
    nu = p['mu'] / p['rho0']
    flux = 'two_point' if arm.startswith('two_point') else arm
    stress._viscous_flux_two_point = (_min_image_two_point(p['L'])
                                      if arm == 'two_point_min_image'
                                      else _TWO_POINT)
    try:
        dudt = partial(stress.dudt_i, dim=2, mu=p['mu'], HC=HC,
                       viscous_flux=flux)
        ke0 = sum(v.m * v.u[0] ** 2 for v in HC.V)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            t = euler(HC, bV, dudt, dt=p['dt'], n_steps=p['n_steps'], dim=2,
                      retopologize_fn=False)
    finally:
        stress._viscous_flux_two_point = _TWO_POINT
    ke = sum(v.m * v.u[0] ** 2 for v in HC.V)
    amp = p['U0'] * np.exp(-nu * k * k * t)
    f = lambda X: amp * np.sin(k * X[:, 1])  # noqa: E731
    err = interpolant_l2_error(HC, f, lambda v: v.u[0])
    norm = interpolant_l2_error(HC, lambda X: np.zeros(len(X)),
                                lambda v: amp * np.sin(k * v.x_a[1]))
    return dict(arm=arm, refinement=refinement, n_vertices=len(list(HC.V)),
                decay_rate_ratio=float(np.log(ke / ke0) / (-2 * nu * k * k * t)),
                l2_rel=err / norm)


def quadratic_ratios(refinement: int) -> dict:
    p = {**DEFAULTS, 'refinement': refinement}
    HC, bV, _bounds, _k = build_decaying_sinusoid(
        refinement, p['L'], p['h'], p['rho0'], p['U0'])
    for v in HC.V:
        v.u = np.array([0.5 * v.x_a[1] ** 2, 0.0])
    out: dict = dict(refinement=refinement)
    for flux in ('simplex_gradient', 'two_point'):
        groups: dict[str, list[float]] = {'wall': [], 'seam': [], 'other': []}
        for v in HC.V:
            if v in bV:
                continue
            F = stress.stress_force(v, dim=2, mu=p['mu'], HC=HC,
                                    viscous_flux=flux)
            r = float(F[0] / (p['mu'] * v.dual_vol))
            if any(w in bV for w in v.nn):
                groups['wall'].append(r)
            elif any(abs(w.x_a[0] - v.x_a[0]) > 0.5 * p['L'] for w in v.nn):
                groups['seam'].append(r)
            else:
                groups['other'].append(r)
        for g, rs in groups.items():
            out[f'{flux}_{g}_mean'] = float(np.mean(rs))
            out[f'{flux}_{g}_vol_mean'] = None
        # the volume-weighted mean over all free cells: sum F / sum mu V
        Fsum = sum(stress.stress_force(v, dim=2, mu=p['mu'], HC=HC,
                                       viscous_flux=flux)[0]
                   for v in HC.V if v not in bV)
        Vsum = sum(p['mu'] * v.dual_vol for v in HC.V if v not in bV)
        out[f'{flux}_total'] = float(Fsum / Vsum)
        out = {k: v for k, v in out.items() if v is not None}
    return out


if __name__ == '__main__':
    if sys.argv[1:2] == ['quadratic']:
        rows = [quadratic_ratios(int(a)) for a in sys.argv[2:]]
        with open(os.path.join(_HERE, 'results',
                               'diagnose_benchmark_quadratic.json'), 'w') as fh:
            json.dump(rows, fh, indent=1)
        for r in rows:
            print({k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in r.items()})
        sys.exit(0)
    refs = [int(a) for a in sys.argv[1:]] or [2, 3, 4]
    rows = [run(arm, r) for r in refs
            for arm in ('simplex_gradient', 'two_point', 'two_point_min_image')]
    out = os.path.join(_HERE, 'results', 'diagnose_benchmark_shear_wave.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(r)
