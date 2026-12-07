#!/usr/bin/env python3
"""laneS (2026-12-06): the viscous restriction of the droplet runners'
time step, and the amplitude dependence of the 2D error.

MEASUREMENT ONLY; the runs are made by ``diagnose_lane_d_arms.py`` (the
shipped runner), this script reads meshes and arm directories.

Sub-commands (repo root, ddg env python)::

    python cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py numbers --dim 2 --refine 2 3 4 5 [--refine-outer 2]
    python cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py numbers --dim 3 --refine 2 3
    python cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py operator --refine 4 [--dt-factor 1.25 1.5]
    python cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py eps --out DIR

``numbers``: per mesh the acoustic, capillary and viscous step of the
runner (``explicit_viscous_dt`` with ``c_visc`` of ``src/_params.py``),
the step before and after laneS and the viscous number
``max nu_k dt / dx^2`` over the edges and phases the viscous flux sees.

``operator`` (2D): the explicit viscous operator of the default preset
on the set-up mesh as a matrix.  The two-point flux of
``multiphase_stress_force`` is ``a_i = (1 / m_i) sum_j w_ij (u_j - u_i)``
with ``w_ij = sum_k mu_k frac_k (d_hat . A_ij) / |d_ij|``; the matrix is
checked against the shipped force (random velocities), its largest
eigenvalue gives the explicit-Euler limit ``dt lambda_max = 2`` of the
viscous term alone, printed beside the edge number for the runner's
step times each ``--dt-factor`` (laneC's stability probes).

``eps``: table of the arm directories under DIR by amplitude
(``--eps``, ``--eps-setup 0`` runs of ``diagnose_lane_d_arms.py``).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o, L_domain,
    c_visc, perturbation_3d,
)
from cases_dynamic.oscillating_droplet.src._setup import (  # noqa: E402
    setup_oscillating_droplet,
)
from ddgclib.methods import PRESETS  # noqa: E402
from ddgclib.operators.multiphase_stress import (  # noqa: E402
    explicit_viscous_dt, _close_fractions, _phase_present_at,
)

# laneQ (2026-12-07): the 3D default carries force_balance and
# projection_every=2 since; the 3D numbers of this script's lane log were
# measured on the preset that is now 'oscillating_droplet_3D_unbalanced'.
PRESET = {2: 'oscillating_droplet_2D',
          3: 'oscillating_droplet_3D_unbalanced'}


def _mesh(dim: int, outer: int, droplet: int, eps: float = epsilon):
    kw = {'perturbation': perturbation_3d} if dim == 3 else {}
    return setup_oscillating_droplet(
        dim=dim, R0=R0, epsilon=eps, l=l, rho_d=rho_d, rho_o=rho_o,
        mu_d=mu_d, mu_o=mu_o, gamma=gamma, K_d=K_d, K_o=K_o,
        L_domain=L_domain, refinement_outer=outer,
        refinement_droplet=droplet, methods=PRESETS[PRESET[dim]], **kw)


def _steps(HC, mps, dim: int) -> dict:
    """The three terms of the runner's step on the set-up mesh."""
    c_s = np.sqrt(K_d / rho_d)
    dx_min = min(
        np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim])
        for v in HC.V for nb in v.nn
        if np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]) > 1e-15)
    dt_ac = 0.25 * dx_min / c_s
    dt_cap = 0.5 * np.sqrt(rho_d * dx_min**3 / gamma)
    dt_visc = explicit_viscous_dt(HC, mps, dim=dim, c_visc=c_visc)
    old = min(dt_ac, dt_cap)
    return {'n_vertices': sum(1 for _ in HC.V), 'dx_min': float(dx_min),
            'dt_acoustic': float(dt_ac), 'dt_capillary': float(dt_cap),
            'dt_viscous': float(dt_visc), 'dt_before': float(old),
            'dt_after': float(min(old, dt_visc)),
            # max nu dt / dx^2 = c_visc * dt / dt_viscous
            'visc_number_before': float(c_visc * old / dt_visc),
            'visc_number_after': float(c_visc * min(old, dt_visc) / dt_visc)}


def numbers(dim: int, refines: list[int], outer: int | None) -> None:
    print('| mesh | vertices | dx_min | acoustic | capillary | viscous '
          f'(c_visc {c_visc}) | step before | step after | nu dt / dx^2 '
          'before | after | bound active |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in refines:
        o = outer or r
        HC, _bV, mps = _mesh(dim, o, r)[:3]
        s = _steps(HC, mps, dim)
        print(f"| {o}/{r} | {s['n_vertices']} | {s['dx_min']:.4e} | "
              f"{s['dt_acoustic']!r} | {s['dt_capillary']:.4e} | "
              f"{s['dt_viscous']!r} | {s['dt_before']!r} | "
              f"{s['dt_after']!r} | {s['visc_number_before']:.4f} | "
              f"{s['visc_number_after']:.4f} | "
              f"{'YES' if s['dt_after'] < s['dt_before'] else 'no'} |",
              flush=True)


def viscous_matrix(HC, mps, dim: int = 2):
    """(verts, L): ``a_visc = L @ u`` per velocity component, the
    two-point viscous flux of ``multiphase_stress_force`` (default
    ``face_closure='renormalise'``, ``area_orientation='primal_edge'``)."""
    from ddgclib.geometry._dual_split_2d import edge_phase_area_fractions
    from ddgclib.operators.stress import dual_area_vector
    verts = list(HC.V)
    idx = {id(v): i for i, v in enumerate(verts)}
    cache = getattr(HC, '_edge_area_cache', None)
    L = np.zeros((len(verts), len(verts)))
    for v in verts:
        i = idx[id(v)]
        for v_j in v.nn:
            if cache is not None and id(v) in cache \
                    and id(v_j) in cache[id(v)]:
                A_ij = cache[id(v)][id(v_j)]
            else:
                A_ij = dual_area_vector(v, v_j, HC, dim)
            d = v_j.x_a[:dim] - v.x_a[:dim]
            dn = float(np.linalg.norm(d))
            if dn < 1e-30:
                continue
            fr = _close_fractions(
                edge_phase_area_fractions(v, v_j, dim=dim, interface=HC),
                lambda k: _phase_present_at(v, k),
                lambda k: _phase_present_at(v_j, k))
            w = 0.0
            for k, frac in fr.items():
                if not (_phase_present_at(v, k)
                        or _phase_present_at(v_j, k)):
                    continue
                w += mps.get_mu(k) * frac * float(np.dot(d / dn, A_ij)) / dn
            L[i, idx[id(v_j)]] += w / v.m
            L[i, i] -= w / v.m
    return verts, L


def operator(refine: int, dt_factors: list[float], outer: int | None) -> None:
    dim = 2
    o = outer or refine
    HC, _bV, mps, _bc, dudt_fn = _mesh(dim, o, refine)[:5]
    s = _steps(HC, mps, dim)
    verts, L = viscous_matrix(HC, mps, dim)
    # check against the shipped force: a(u) - a(0) is the viscous part
    rng = np.random.default_rng(0)
    U = rng.standard_normal((len(verts), dim))
    a0 = np.array([dudt_fn(v)[:dim] for v in verts])
    for v, u in zip(verts, U):
        v.u[:dim] = u
    a1 = np.array([dudt_fn(v)[:dim] for v in verts])
    for v in verts:
        v.u[:dim] = 0.0
    resid = float(np.abs((a1 - a0) - L @ U).max() / np.abs(a1 - a0).max())
    ev = np.linalg.eigvals(L)
    lam = float((-ev.real).max())
    n_pos = int((ev.real > 1e-9 * lam).sum())
    gersh = float((2.0 * np.abs(np.diag(L))).max())
    out = {'mesh': f'{o}/{refine}', 'n_vertices': len(verts),
           'matrix_vs_shipped_force_rel': resid,
           'lambda_max': lam, 'max_abs_imag': float(np.abs(ev.imag).max()),
           'n_growing_eigenvalues': n_pos,
           'max_growth_rate': float(ev.real.max()),
           'gershgorin_bound': gersh,
           'n_negative_weights': int(((L - np.diag(np.diag(L))) < 0).sum()),
           'dt_limit_viscous_only': 2.0 / lam,
           'edge_number_at_limit': c_visc * (2.0 / lam) / s['dt_viscous'],
           **s}
    out['factors'] = [
        {'dt_factor': f, 'dt': f * s['dt_before'],
         'edge_number': f * s['visc_number_before'],
         'dt_lambda_max_over_2': f * s['dt_before'] * lam / 2.0}
        for f in dt_factors]
    print(json.dumps(out, indent=1), flush=True)


def _series(run_dir: str) -> dict:
    """Frames and references of one arm directory (runner's artifacts)."""
    from cases_dynamic.oscillating_droplet.src._analytical import (
        radius_perturbation, radius_perturbation_two_fluid,
    )
    res = os.path.join(run_dir, 'results')
    with open(os.path.join(res, 'laneD.json')) as f:
        d = json.load(f)
    sfx = '' if d.get('eps_setup') is None else f"_eps{d['eps_setup']:g}"
    with open(os.path.join(res, f'score{sfx}.json')) as f:
        score = json.load(f)
    with open(os.path.join(res, f'diag_series{sfx}.json')) as f:
        diags = json.load(f)['diags']
    t = np.array([x['t'] for x in diags])
    th = np.array([x['theta_apex'] for x in diags])
    eps = d.get('eps', epsilon)
    inp, tf = score['inputs'], score['inputs_two_fluid']
    d.update(
        _dir=os.path.basename(run_dir), t=t,
        r_apex=np.array([x['r_apex'] for x in diags]),
        ref=np.array([float(radius_perturbation(
            ti, thi, R0, eps, l, inp['omega'], inp['beta']))
            for ti, thi in zip(t, th)]),
        ref_tf=np.array([float(radius_perturbation_two_fluid(
            ti, thi, R0, eps, l, tf['omega'], tf['beta']))
            for ti, thi in zip(t, th)]))
    return d


def _late(x) -> float:
    return float(np.mean(np.array_split(np.asarray(x), 4)[-1]))


def eps_table(out_root: str) -> None:
    """Signed last-quarter error against the amplitude.

    With ``e`` the error in units of eps R0, the model is::

        e(eps) = a / eps + b + c eps

    ``a``: a motion that does not depend on the amplitude (the
    unperturbed droplet; measured directly by the ``--eps-setup 0`` run
    and removed in the column "eps = 0 run subtracted"), ``b``: the share
    that is linear in the amplitude (discretisation of the linear mode,
    or what the linear references leave out at any amplitude), ``c eps``:
    the share that is nonlinear in the amplitude."""
    rows = [_series(os.path.dirname(os.path.dirname(p))) for p in sorted(
        glob.glob(os.path.join(out_root, '2d_*', 'results', 'laneD.json')))]
    groups: dict = {}
    for d in rows:
        groups.setdefault((d['arm'], tuple(d['refinement']),
                           d.get('k_factor', 1.0)), []).append(d)
    for (arm, ref, kf), g in sorted(groups.items()):
        zero = [d for d in g if d.get('eps_setup') == 0.0]
        runs = sorted((d for d in g if d.get('eps_setup') is None
                       and d.get('dt_override') is None),
                      key=lambda d: -d['eps'])
        print(f'\n### arm `{arm}`, mesh {ref[0]}/{ref[1]}'
              + (f', bulk moduli x {kf:g}' if kf != 1.0 else '') + '\n')
        if zero:
            z = zero[0]
            sc = epsilon * R0
            q = np.array_split((z['r_apex'] - R0) / sc, 4)
            print(f"eps = 0 run `{z['_dir']}` (units of the case's eps R0 "
                  f"= {sc:g} m): R_max - R0 at most "
                  f"{z['excursion'][0]:+.4f}, R_min - R0 at least "
                  f"{z['excursion'][1]:+.4f}, apex r - R0 quarter means "
                  + ' '.join(f'{float(np.mean(x)):+.4f}' for x in q)
                  + f", KE max {z['KE_max']:.4e} J\n")
        print('| eps | l2 | l2 two-fluid | late error | two-fluid | '
              'quarter means | eps = 0 run subtracted: late error | '
              'two-fluid | quarter means | l2 | dt |')
        print('|---|---|---|---|---|---|---|---|---|---|---|')
        late, late_sub, eps_v = [], [], []
        for d in runs:
            sc = d['eps'] * R0
            err = (d['r_apex'] - d['ref']) / sc
            err_tf = (d['r_apex'] - d['ref_tf']) / sc
            row = (f"| {d['eps']:g} | {d['l2']!r} | {d['l2_two_fluid']!r} | "
                   f"{_late(err):+.5f} | {_late(err_tf):+.5f} | "
                   + ' '.join(f'{float(np.mean(x)):+.4f}'
                              for x in np.array_split(err, 4)))
            eps_v.append(d['eps'])
            late.append(_late(err))
            if zero:
                z = zero[0]
                off = (np.interp(d['t'], z['t'], z['r_apex']) - R0) / sc
                late_sub.append(_late(err - off))
                row += (f" | {_late(err - off):+.5f} | "
                        f"{_late(err_tf - off):+.5f} | "
                        + ' '.join(f'{float(np.mean(x)):+.4f}'
                                   for x in np.array_split(err - off, 4))
                        + f" | {float(np.sqrt(np.mean((err - off)**2))):.5f}")
            else:
                row += ' | | | | '
            with open(os.path.join(out_root, d['_dir'], 'results',
                                   'methods.json')) as f:
                row += f" | {json.load(f)['extra']['dt']:.4e} |"
            print(row)
        e = np.array(eps_v)
        if len(e) >= 3:
            # absolute error E = eps e = a + b eps + c eps^2
            c2, b, a = np.polyfit(e, e * np.array(late), 2)
            print(f"\nfit e = a / eps + b + c eps over {len(e)} amplitudes: "
                  f"a / {epsilon:g} = {a / epsilon:+.4f}, b = {b:+.4f}, "
                  f"c * {epsilon:g} = {c2 * epsilon:+.4f}; residuals "
                  + ' '.join(f'{x:+.1e}' for x in
                             (np.polyval([c2, b, a], e) / e - late)))
        if len(e) >= 2 and late_sub:
            c1, b1 = np.polyfit(e, np.array(late_sub), 1)
            print(f"fit of the subtracted late error b + c eps: b = "
                  f"{b1:+.4f}, c * {epsilon:g} = {c1 * epsilon:+.4f}; "
                  "residuals " + ' '.join(
                      f'{x:+.1e}' for x in
                      (np.polyval([c1, b1], e) - late_sub)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('numbers', 'operator', 'eps'))
    ap.add_argument('--dim', type=int, choices=(2, 3), default=2)
    ap.add_argument('--refine', type=int, nargs='+', default=[3])
    ap.add_argument('--refine-outer', type=int, default=None)
    ap.add_argument('--dt-factor', type=float, nargs='+', default=[1.0])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.task == 'numbers':
        numbers(a.dim, a.refine, a.refine_outer)
    elif a.task == 'operator':
        operator(a.refine[0], a.dt_factor, a.refine_outer)
    else:
        if a.out is None:
            ap.error('--out DIR is required')
        eps_table(a.out)
