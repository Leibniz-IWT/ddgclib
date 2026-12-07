#!/usr/bin/env python3
"""laneQ (2026-12): why the UNPERTURBED droplet moves, one factor at a
time, and what brings it to rest.

MEASUREMENT ONLY.  The lane log is
``docs_temp/debug_session/laneQ-droplet-at-rest.md``; the fix it led to
is the method axis ``force_balance`` (``ddgclib/operators/
force_balance.py``), which the arms ``fb*`` of ``diagnose_lane_d_arms.py``
run through the shipped runners.

Sub-commands (repo root, ddg env python)::

    D=cases_dynamic/oscillating_droplet
    python $D/diagnose_lane_q_rest.py residual --dim 3 --refine 2
    python $D/diagnose_lane_q_rest.py factor --dim 3 --refine 2 --variant NAME --out DIR
    python $D/diagnose_lane_q_rest.py rest --out DIR
    python $D/diagnose_lane_q_rest.py figure --out DIR --png FILE [--refine 3]

``residual``: the force of the start state of the eps = 0 droplet (the
default preset of the dimension, ``force_balance=None``), per vertex, as
an integrated quantity: ``F_i = m_i a_i`` in units of ``gamma R0`` (3D)
or ``gamma`` (2D, force per unit depth).  Printed for the state the
setup returns and for the state after the run's own first retopology
(the one the first force evaluation sees), by interface valence, with
its projections on l = 0 (the sum of the radial parts), on the l = 2
mode (``sum F_r P_2(cos theta)`` in 3D, ``sum F_r cos(2 theta)`` in 2D)
and on the first harmonic the mesh symmetry allows (the cubic l = 4
harmonic ``x^4 + y^4 + z^4 - 3/5`` in 3D, ``cos(4 theta)`` in 2D), and
with the scalar pressure jump that would balance it best (least squares
over the interface vertices; the response ``dF_i / dp`` is measured by
shifting the droplet pressure by 1 Pa) and the residual that jump leaves.

``factor``: one eps = 0 run of the default preset over the scored horizon
with one thing changed that is not a ``replace`` keyword:

- ``ref_setup``: ``force_balance='reference_residual'`` with the
  reference force recorded in the state the SETUP returns, i.e. without
  the run's first retopology (what the first projected step does to a
  droplet that is in exact balance before it);
- ``preload_lsq``: the droplet masses rescaled so that the pressure jump
  is the least-squares jump of ``residual`` (candidate 1 of the brief:
  start pressures from the discrete force balance);
- ``k16``: both bulk moduli times 16 (the compressible relaxation).

The other factors are arms: ``diagnose_lane_d_arms.py run --dim D --arm
{base,noredis,fb,fb_noredis} --eps-setup 0 [--refine N] [--horizon 4]``.

``rest``: the table of every eps = 0 run found under DIR (arms and
factors): largest ``R_max - R0``, smallest ``R_min - R0`` (eps R0, the
case's eps), KE max over the surface energy E0 of the case perturbation,
mass drift, against the acceptance 0.05 / 0.05 / 0.01.

``figure``: ``R_max(t)`` and ``KE(t)`` of the 3D arms ``base`` (the
default until laneQ), ``fb`` (the same with the force balance) and
``fb_p2`` (the default since laneQ) with the eps = 0 run of ``base`` and
both references, read from the ``diag_series.json`` of the arm runs
under DIR (``--refine 3``: the ``_r3`` runs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.diagnose_box_shift import (  # noqa: E402
    _cfl_dt,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o, L_domain,
    t_end_2d, t_end_3d,
)
from cases_dynamic.oscillating_droplet.src._plot_helpers import (  # noqa: E402
    compute_diagnostics,
)
from cases_dynamic.oscillating_droplet.src._setup import (  # noqa: E402
    setup_oscillating_droplet,
)
from cases_dynamic.oscillating_droplet.src._two_fluid_3d import (  # noqa: E402
    perturbation_surface_energy_3d,
)
from ddgclib.methods import PRESETS  # noqa: E402
from ddgclib.operators.force_balance import (  # noqa: E402
    record_reference_force,
)

# the presets WITHOUT the force balance (3D: the default until laneQ)
PRESET = {2: 'oscillating_droplet_2D',
          3: 'oscillating_droplet_3D_unbalanced'}
ACCEPT = (0.05, 0.05, 0.01)     # R_max, R_min (eps R0), KE max (E0)


def surface_energy(dim: int) -> float:
    """Free energy of the case perturbation (the scale of the KE gate)."""
    if dim == 3:
        return perturbation_surface_energy_3d(R0, epsilon, l, gamma)
    return gamma * np.pi * R0 * epsilon**2 * (l**2 - 1) / 2.0


def _setup(dim: int, refine: int, methods, k_factor: float = 1.0):
    return setup_oscillating_droplet(
        dim=dim, R0=R0, epsilon=0.0, l=l, rho_d=rho_d, rho_o=rho_o,
        mu_d=mu_d, mu_o=mu_o, gamma=gamma, K_d=k_factor * K_d,
        K_o=k_factor * K_o, L_domain=L_domain, refinement_outer=refine,
        refinement_droplet=refine, methods=methods)


def _zero_step(methods, HC, bV, bc_set, mps, dim: int) -> None:
    """The run's own retopology at the current positions (no motion)."""
    idx = getattr(mps, '_projection_call_idx', None)
    methods.integrate(HC, bV, lambda v: np.zeros(dim), dt=0.0, n_steps=1,
                      bc_set=bc_set, mps=mps, _reference_step=True)
    if idx is not None:
        mps._projection_call_idx = idx
    elif hasattr(mps, '_projection_call_idx'):
        del mps._projection_call_idx


def _forces(HC, bV, dudt_fn, dim: int) -> dict:
    return {v: float(v.m) * np.asarray(dudt_fn(v), dtype=float)[:dim]
            for v in HC.V if v not in bV}


def _shift_droplet_pressure(HC, dp: float) -> None:
    for v in HC.V:
        if v.dual_vol_phase[1] > 1e-30:
            v.p_phase[1] = float(v.p_phase[1]) + dp


def _lsq_jump(HC, bV, dudt_fn, dim: int) -> tuple[float, dict, dict]:
    """(dp*, F, S): the shift of the droplet pressure that minimises
    ``sum_i |F_i + dp S_i|^2`` over the interface vertices, the force
    ``F_i`` of the current state and its response ``S_i = dF_i / dp``."""
    F = _forces(HC, bV, dudt_fn, dim)
    _shift_droplet_pressure(HC, 1.0)
    F1 = _forces(HC, bV, dudt_fn, dim)
    _shift_droplet_pressure(HC, -1.0)
    S = {v: F1[v] - F[v] for v in F}
    iface = [v for v in F if getattr(v, 'is_interface', False)]
    num = sum(float(F[v] @ S[v]) for v in iface)
    den = sum(float(S[v] @ S[v]) for v in iface)
    return -num / den, F, S


def _residual_report(HC, bV, dudt_fn, dim: int, tag: str) -> dict:
    scale = gamma * R0 if dim == 3 else gamma
    dp_star, F, S = _lsq_jump(HC, bV, dudt_fn, dim)
    rows = []
    for v, Fv in F.items():
        if not getattr(v, 'is_interface', False):
            continue
        x = v.x_a[:dim]
        r = float(np.linalg.norm(x))
        er = x / r
        if dim == 3:
            mode2 = 0.5 * (3.0 * er[2]**2 - 1.0)
            mode4 = float(np.sum(er**4)) - 0.6
        else:
            th = float(np.arctan2(x[1], x[0]))
            mode2, mode4 = np.cos(2 * th), np.cos(4 * th)
        Fb = Fv + dp_star * S[v]
        val = sum(1 for nb in v.nn if getattr(nb, 'is_interface', False))
        rows.append((val, Fv @ er, np.linalg.norm(Fv - (Fv @ er) * er),
                     np.linalg.norm(Fv), mode2, mode4, Fb @ er,
                     np.linalg.norm(Fb)))
    a = np.array(rows, dtype=float) / scale
    a[:, 0] *= scale
    a[:, 4:6] *= scale
    bulk = max(float(np.linalg.norm(Fv)) for v, Fv in F.items()
               if not getattr(v, 'is_interface', False)) / scale
    n_if = len(a)
    # restoring force of the case perturbation eps on the l mode, for scale
    if dim == 3:
        f_mode = (l - 1) * (l + 2) * epsilon * 4 * np.pi / n_if
        proj_mode = (l - 1) * (l + 2) * epsilon * 4 * np.pi / (2 * l + 1)
    else:
        f_mode = (l**2 - 1) * epsilon * 2 * np.pi / n_if
        proj_mode = (l**2 - 1) * epsilon * np.pi
    jump = gamma * (dim - 1) / R0
    doc = {
        'state': tag, 'n_interface': n_if,
        'unit': 'gamma R0' if dim == 3 else 'gamma',
        'max_abs_F': float(a[:, 3].max()),
        'rms_F_r': float(np.sqrt(np.mean(a[:, 1]**2))),
        'mean_F_r': float(a[:, 1].mean()),
        'sum_F_r_l0': float(a[:, 1].sum()),
        'max_F_tangential': float(a[:, 2].max()),
        'proj_l2': float(np.sum(a[:, 1] * a[:, 4])),
        'proj_l4_mesh_harmonic': float(np.sum(a[:, 1] * a[:, 5])),
        'max_abs_F_bulk': bulk,
        'perturbation_force_per_vertex': float(f_mode),
        'perturbation_proj_l2': float(proj_mode),
        'jump_analytic_Pa': jump,
        'jump_lsq_Pa': jump + dp_star,
        'rms_F_r_after_lsq_jump': float(np.sqrt(np.mean(a[:, 6]**2))),
        'max_abs_F_after_lsq_jump': float(a[:, 7].max()),
        'by_valence': {
            int(val): {'n': int(np.sum(a[:, 0] == val)),
                       'F_r_mean': float(a[a[:, 0] == val, 1].mean()),
                       'F_r_min': float(a[a[:, 0] == val, 1].min()),
                       'F_r_max': float(a[a[:, 0] == val, 1].max())}
            for val in sorted(set(a[:, 0]))},
    }
    print(json.dumps(doc, indent=1), flush=True)
    return doc


def residual(dim: int, refine: int) -> dict:
    methods = PRESETS[PRESET[dim]]
    HC, bV, mps, bc_set, dudt_fn, _r, _p = _setup(dim, refine, methods)
    print(f'# dim {dim}, refinement {refine}/{refine}, eps = 0, preset '
          f'{PRESET[dim]!r}')
    d0 = _residual_report(HC, bV, dudt_fn, dim, 'setup')
    F0 = _forces(HC, bV, dudt_fn, dim)
    _zero_step(methods, HC, bV, bc_set, mps, dim)
    d1 = _residual_report(HC, bV, dudt_fn, dim, 'after the first retopology')
    F1 = _forces(HC, bV, dudt_fn, dim)
    _zero_step(methods, HC, bV, bc_set, mps, dim)
    F2 = _forces(HC, bV, dudt_fn, dim)
    scale = gamma * R0 if dim == 3 else gamma
    change = {
        'max_force_change_first_retopology': max(
            float(np.linalg.norm(F1[v] - F0[v])) for v in F0) / scale,
        'max_force_change_second_retopology': max(
            float(np.linalg.norm(F2[v] - F1[v])) for v in F1) / scale,
    }
    print(json.dumps(change, indent=1))
    return {'setup': d0, 'run': d1, **change}


def factor(dim: int, refine: int, variant: str, out: str) -> dict:
    methods = PRESETS[PRESET[dim]]
    k_factor = 1.0
    if variant == 'k16':
        k_factor = 16.0
    elif variant not in ('ref_setup', 'preload_lsq'):
        raise SystemExit(f'unknown variant {variant!r}')
    HC, bV, mps, bc_set, dudt_fn, _r, _p = _setup(dim, refine, methods,
                                                 k_factor)
    extra: dict = {}
    if variant == 'ref_setup':
        # the reference force of the state the setup returns: no first
        # retopology before it is recorded
        record_reference_force(HC, bV, dudt_fn, dim)
        methods = methods.replace(force_balance='reference_residual')
        dudt_fn = methods.dudt_fn(
            HC, mps=mps, pressure_model=dudt_fn.keywords['pressure_model'])
    elif variant == 'preload_lsq':
        _zero_step(methods, HC, bV, bc_set, mps, dim)
        dp_star, _F, _S = _lsq_jump(HC, bV, dudt_fn, dim)
        HC, bV, mps, bc_set, dudt_fn, _r, _p = _setup(dim, refine, methods)
        eos_d, eos_o = mps.phases[1].eos, mps.phases[0].eos
        jump = gamma * (dim - 1) / R0 + dp_star
        rho_new = float(eos_d.density(float(eos_o.pressure(rho_o)) + jump))
        rho_old = float(eos_d.density(float(eos_o.pressure(rho_o))
                                      + gamma * (dim - 1) / R0))
        for v in HC.V:
            if v.dual_vol_phase[1] > 1e-30:
                v.m_phase[1] = v.m_phase[1] * rho_new / rho_old
                v.m = float(np.sum(v.m_phase))
        mps.refresh(HC, dim, reset_mass=False,
                    split_method=methods.split_method,
                    simplex_vote=methods.simplex_vote)
        extra['jump_Pa'] = jump
    dt = _cfl_dt(HC, dim, k_factor * K_d, rho_d, gamma)
    t_end = t_end_3d if dim == 3 else t_end_2d
    n_steps = int(t_end / dt) + 1
    every = max(1, n_steps // 100)
    E0 = surface_energy(dim)
    scale = epsilon * R0
    rec: list[tuple] = []
    m0 = sum(float(v.m) for v in HC.V)

    def cb(step, t, HC_cb, bV_cb=None, diagnostics=None):
        if step % every == 0 or step == n_steps - 1:
            d = compute_diagnostics(HC, dim=dim, polar_axis='z')
            rec.append((t, (d['R_max'] - R0) / scale,
                        (d['R_min'] - R0) / scale, d['KE'] / E0))

    methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=n_steps,
                      bc_set=bc_set, callback=cb, mps=mps)
    r = np.array(rec)
    doc = {'dim': dim, 'refine': refine, 'variant': variant, 'dt': dt,
           'n_steps': n_steps, 'methods': methods.to_dict(),
           'R_max_largest': float(r[:, 1].max()),
           'R_min_smallest': float(r[:, 2].min()),
           'R_max_end': float(r[-1, 1]), 'R_min_end': float(r[-1, 2]),
           'KE_max_over_E0': float(r[:, 3].max()),
           't_KE_max': float(r[int(r[:, 3].argmax()), 0]),
           'KE_end_over_E0': float(r[-1, 3]),
           'mass_drift': abs(sum(float(v.m) for v in HC.V) - m0) / m0,
           **extra}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'factor_{dim}d_r{refine}_{variant}.json')
    with open(path, 'w') as f:
        json.dump(doc, f, indent=2)
    print(json.dumps({k: v for k, v in doc.items() if k != 'methods'}))
    return doc


def rest(out: str) -> str:
    rows = []
    for name in sorted(os.listdir(out)):
        p = os.path.join(out, name, 'results', 'laneD.json')
        if '_eps0' in name and os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            E0 = surface_energy(d['dim'])
            rows.append((name, d['excursion'][0], d['excursion'][1],
                         d['KE_max'] / E0, d['t_KE_max'], d['mass_drift']))
        elif name.startswith('factor_') and name.endswith('.json'):
            with open(os.path.join(out, name)) as f:
                d = json.load(f)
            rows.append((name[:-5], d['R_max_largest'], d['R_min_smallest'],
                         d['KE_max_over_E0'], d['t_KE_max'],
                         d['mass_drift']))
    lines = ['| run | largest R_max - R0 (eps R0) | smallest R_min - R0 '
             '(eps R0) | KE max / E0 | at t (s) | mass drift | at rest '
             f'({ACCEPT[0]} / {ACCEPT[1]} / {ACCEPT[2]}) |',
             '|---|---|---|---|---|---|---|']
    for name, rmax, rmin, ke, t_ke, md in rows:
        ok = (abs(rmax) <= ACCEPT[0] and abs(rmin) <= ACCEPT[1]
              and ke <= ACCEPT[2])
        lines.append(f'| `{name}` | {rmax:+.4e} | {rmin:+.4e} | {ke:.4e} | '
                     f'{t_ke:.4f} | {md:.1e} | {"yes" if ok else "NO"} |')
    return '\n'.join(lines)


def figure(out: str, png: str, refine: int | None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from cases_dynamic.oscillating_droplet.src._analytical import (
        max_radius_envelope, radius_perturbation_two_fluid,
    )

    r = f'_r{refine}' if refine else ''
    rs = f'_r{refine}{refine}' if refine else ''

    def series(arm: str, eps0: bool = False):
        e = '_eps0' if eps0 else ''
        res = os.path.join(out, f'3d_{arm}{r}{e}', 'results')
        with open(os.path.join(res, f'diag_series{rs}{e}.json')) as f:
            d = json.load(f)['diags']
        with open(os.path.join(res, f'score{rs}{e}.json')) as f:
            sc = json.load(f)
        t = np.array([x['t'] for x in d])
        return (t, (np.array([x['R_max'] for x in d]) - R0) / (epsilon * R0),
                np.array([x['KE'] for x in d]) / surface_energy(3), sc)

    runs = [('base', False, 'previous default (no force balance)', 'C1', '-'),
            ('base', True, 'previous default, unperturbed droplet', 'C1', ':'),
            ('fb', False, 'force balance, projection every step', 'C0', '--'),
            ('fb_p2', False, 'force balance, projection every 2nd step '
                             '(new default)', 'C0', '-')]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    sc = None
    for arm, eps0, label, color, ls in runs:
        try:
            t, rr, ke, sc_ = series(arm, eps0)
        except FileNotFoundError:
            continue
        sc = sc or sc_
        ax1.plot(t, rr, color=color, ls=ls, label=label)
        ax2.semilogy(t[1:], np.maximum(ke[1:], 1e-6), color=color, ls=ls)
    t = np.linspace(0.0, sc['t_end'], 400)
    inp, tf = sc['inputs'], sc['inputs_two_fluid']
    ax1.plot(t, (np.asarray(radius_perturbation_two_fluid(
        t, 0.0, R0, epsilon, l, tf['omega'], tf['beta'])) - R0)
        / (epsilon * R0), 'k-', lw=2.5, alpha=0.35,
        label='two-fluid normal mode (reference)')
    ax1.plot(t, (np.asarray(max_radius_envelope(
        t, R0, epsilon, inp['omega'], inp['beta'], l=l)) - R0)
        / (epsilon * R0), 'k--', lw=1.0, alpha=0.6,
        label='Rayleigh-Lamb pair (old reference)')
    ax1.axhline(0.0, color='0.7', lw=0.6)
    ax1.set_xlabel('time t (s)')
    ax1.set_ylabel(r'$(R_{\max} - R_0)\,/\,(\epsilon R_0)$')
    ax1.set_title('Largest interface radius, refinement '
                  f'{refine or 2}/{refine or 2}')
    ax1.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax1.set_ylim(-0.05, 1.45)
    ax2.axhline(1.0, color='0.5', lw=0.8, ls='--')
    ax2.text(0.0, 1.15, 'energy bound: KE = $E_0$', fontsize=8, color='0.3')
    ax2.set_xlabel('time t (s)')
    ax2.set_ylabel('kinetic energy / $E_0$')
    ax2.set_title('Kinetic energy ($E_0$: free energy of the '
                  'perturbation)', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    print(f'wrote {png}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('residual', 'factor', 'rest', 'figure'))
    ap.add_argument('--png')
    ap.add_argument('--dim', type=int, choices=(2, 3))
    ap.add_argument('--refine', type=int)
    ap.add_argument('--variant',
                    choices=('ref_setup', 'preload_lsq', 'k16'))
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.task == 'rest':
        if a.out is None:
            ap.error('--out DIR is required')
        print(rest(a.out))
        sys.exit(0)
    if a.task == 'figure':
        if a.out is None or a.png is None:
            ap.error('figure needs --out DIR and --png FILE')
        figure(a.out, a.png, a.refine)
        sys.exit(0)
    if a.dim is None or a.refine is None:
        ap.error('--dim and --refine are required')
    if a.task == 'residual':
        residual(a.dim, a.refine)
    else:
        if a.out is None or a.variant is None:
            ap.error('factor needs --variant and --out DIR')
        factor(a.dim, a.refine, a.variant, a.out)
