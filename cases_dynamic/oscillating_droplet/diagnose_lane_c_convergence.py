#!/usr/bin/env python3
"""laneC (2026-12-05): mesh convergence of the 2D oscillating droplet
default, read off the arms of ``diagnose_lane_d_arms.py``.

MEASUREMENT ONLY.  ``table``, ``order`` and ``flip`` make no run of
their own: the arms are scored by the
shipped runner through ``diagnose_lane_d_arms.py run --dim 2 --arm NAME
--refine N [--refine-outer M] [--dt DT] [--box B] [--horizon 2] --out
DIR`` (one fresh process each; every arm is a ``replace`` on
``PRESETS['oscillating_droplet_2D_projection1']``, so ``p2`` is the
default preset and ``base`` the previous one).  This script reads their
``laneD.json`` / ``score.json`` / ``methods.json`` and prints

``table``   every run found under DIR: l2 against the Rayleigh-Lamb and
            the two-fluid reference, the quarter-horizon mean errors
            against both, the gate channels of laneT.
``order``   one arm on the diagonal meshes N/N (``--fixed-dt``: the runs
            made with ``--dt``): l2 and the signed last-quarter error
            per mesh, their differences between consecutive meshes and
            the ratio of consecutive differences (an observed order
            exists only where the differences shrink with one sign).
``flip``    the flip rule of laneT per mesh, every cadence arm against
            the default ``p2`` (lower l2 against both references, the
            gate on the scored horizon and on 2x where both 2x runs
            exist).

``stability`` (the one task that runs; it reads no DIR): the first
            ``--steps`` steps of the default on the mesh N/N with the
            runner's time step times ``--dt-factor`` and both
            viscosities times ``--mu-factor``; prints the two numbers
            of the explicit step (acoustic ``c dt / dx`` on the
            shortest edge and viscous ``nu_d dt / dx^2`` on the shortest
            edge between two droplet vertices), KE over the
            free energy of the perturbation and the shortest edge every
            ``--every`` steps, and stops at the first KE above that
            energy (the bound of the laneT gate).  It separates the
            viscous from the acoustic limit of the explicit step on the
            5/5 mesh.

Usage (repo root, ddg env python)::

    D=cases_dynamic/oscillating_droplet
    python $D/diagnose_lane_c_convergence.py table --out DIR
    python $D/diagnose_lane_c_convergence.py order --out DIR [--arm p2] [--fixed-dt]
    python $D/diagnose_lane_c_convergence.py flip --out DIR [--fixed-dt]
    python $D/diagnose_lane_c_convergence.py stability --refine 5 \
        [--dt-factor 1] [--mu-factor 1] [--steps 120] [--every 12]

The kept tables are in
``docs_temp/debug_session/laneC-2d-default-mesh-convergence.md``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.src._metrics import (  # noqa: E402
    tail_gate_two_fluid,
)


def load(out: str) -> list[dict]:
    """One record per run directory under *out* (2D arms only)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(out, '2d_*', 'results',
                                           'laneD.json'))):
        res = os.path.dirname(p)
        with open(p) as f:
            d = json.load(f)
        sfx = '' if d['horizon'] == 1 else f"_h{d['horizon']}"
        with open(os.path.join(res, f'score{sfx}.json')) as f:
            d['score'] = json.load(f)
        with open(os.path.join(res, f'methods{sfx}.json')) as f:
            extra = json.load(f)['extra']
        d['dt'], d['n_steps'] = extra['dt'], extra['n_steps']
        d['dir'] = os.path.basename(os.path.dirname(res))
        rows.append(d)
    return rows


def _key(d: dict) -> tuple:
    ro, rd = d['refinement']
    return (d['horizon'], d.get('box', 1), bool(d.get('dt_override')),
            rd, ro, d['arm'])


def _q(x) -> str:
    return ', '.join(f'{v:+.3f}' for v in x)


def table(rows: list[dict]) -> str:
    lines = ['| run | outer/droplet | box | dt | steps | vertices | l2 | '
             'l2 two-fluid | quarter means | quarter means two-fluid | '
             'tail deviation | KE max / E0 | late growth | wall s |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for d in sorted(rows, key=_key):
        s = d['score']
        lines.append(
            f"| `{d['dir']}` | {d['refinement'][0]}/{d['refinement'][1]} | "
            f"{d.get('box', 1)} | {d['dt']:.4e} | {d['n_steps']} | "
            f"{d['n_vertices'][0]} | {d['l2']!r} | {d['l2_two_fluid']!r} | "
            f"{_q(d['quarter_mean_err'])} | "
            f"{_q(d['quarter_mean_err_two_fluid'])} | "
            f"{s['tail_deviation_two_fluid']:+.6f} | "
            f"{s['ke_max_over_surface_energy']:.5f} | "
            f"{s['ke_late_growth']:.6f} | {d['wall_s']:.0f} |")
    return '\n'.join(lines)


def _diagonal(rows, arm: str, fixed_dt: bool, horizon: int = 1) -> dict:
    """refinement N -> the run of *arm* on the mesh N/N in the box of the
    case."""
    # the CFL step of the finest mesh is the fixed dt: that run carries
    # no override and belongs to both series
    fixed = {d['dt_override'] for d in rows if d.get('dt_override')}
    return {d['refinement'][0]: d for d in rows
            if d['arm'] == arm and d['horizon'] == horizon
            and d.get('box', 1) == 1
            and d['refinement'][0] == d['refinement'][1]
            and (bool(d.get('dt_override')) == fixed_dt
                 or (fixed_dt and d['dt'] in fixed))}


def order(rows, arm: str, fixed_dt: bool) -> str:
    runs = _diagonal(rows, arm, fixed_dt)
    chans = (('l2', lambda d: d['l2']),
             ('l2 two-fluid', lambda d: d['l2_two_fluid']),
             ('last-quarter error', lambda d: d['quarter_mean_err'][-1]),
             ('last-quarter error two-fluid',
              lambda d: d['quarter_mean_err_two_fluid'][-1]))
    ns = sorted(runs)
    lines = [f"arm `{arm}`, meshes {', '.join(f'{n}/{n}' for n in ns)}, "
             + ('fixed dt' if fixed_dt else 'CFL dt of each mesh'), '',
             '| channel | ' + ' | '.join(f'{n}/{n}' for n in ns)
             + ' | differences | ratios of consecutive differences |',
             '|---|' + '---|' * (len(ns) + 2)]
    for name, fn in chans:
        v = [fn(runs[n]) for n in ns]
        dv = [b - a for a, b in zip(v, v[1:])]
        rt = [a / b if b else float('inf') for a, b in zip(dv, dv[1:])]
        lines.append(f'| {name} | ' + ' | '.join(f'{x:+.5f}' for x in v)
                     + ' | ' + ', '.join(f'{x:+.5f}' for x in dv)
                     + ' | ' + ', '.join(f'{x:+.2f}' for x in rt) + ' |')
    return '\n'.join(lines)


def flip(rows, fixed_dt: bool, pin: str = 'p2') -> str:
    arms = sorted({d['arm'] for d in rows} - {pin})
    lines = ['| mesh | arm | l2 | l2 pin | l2 two-fluid | pin | gate 1x | '
             'gate 2x | verdict |', '|---|---|---|---|---|---|---|---|---|']
    for n, p1 in sorted(_diagonal(rows, pin, fixed_dt).items()):
        p2x = _diagonal(rows, pin, fixed_dt, 2).get(n)
        for arm in arms:
            s1 = _diagonal(rows, arm, fixed_dt).get(n)
            if s1 is None:
                continue
            s2 = _diagonal(rows, arm, fixed_dt, 2).get(n)
            g1 = tail_gate_two_fluid(s1['score'], p1['score'])['passed']
            g2 = (None if s2 is None or p2x is None else
                  tail_gate_two_fluid(s2['score'], p2x['score'])['passed'])
            better = (s1['l2'] < p1['l2']
                      and s1['l2_two_fluid'] < p1['l2_two_fluid'])
            verdict = ('fails' if not (better and g1) or g2 is False else
                       'PASSES' if g2 else 'passes 1x, no 2x run')
            lines.append(
                f"| {n}/{n} | `{arm}` | {s1['l2']!r} | {p1['l2']!r} | "
                f"{s1['l2_two_fluid']!r} | {p1['l2_two_fluid']!r} | {g1} | "
                f"{g2} | {verdict} |")
    return '\n'.join(lines)


def stability(refine: int, dt_factor: float, mu_factor: float,
              steps: int, every: int) -> None:
    """The first *steps* steps of the default preset on the mesh
    *refine*/*refine* (see the module docstring)."""
    import warnings

    import numpy as np

    from cases_dynamic.oscillating_droplet.src._analytical import (
        perturbation_surface_energy_2d,
    )
    from cases_dynamic.oscillating_droplet.src._params import (
        K_d, K_o, L_domain, R0, epsilon, gamma, l, mu_d, mu_o, rho_d, rho_o,
    )
    from cases_dynamic.oscillating_droplet.src._plot_helpers import (
        compute_diagnostics,
    )
    from cases_dynamic.oscillating_droplet.src._setup import (
        setup_oscillating_droplet,
    )
    from ddgclib.methods import PRESETS

    dim = 2
    methods = PRESETS['oscillating_droplet_2D']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        HC, bV, mps, bc_set, dudt_fn, _r, _params = setup_oscillating_droplet(
            dim=dim, R0=R0, epsilon=epsilon, l=l, rho_d=rho_d, rho_o=rho_o,
            mu_d=mu_factor * mu_d, mu_o=mu_factor * mu_o, gamma=gamma,
            K_d=K_d, K_o=K_o, L_domain=L_domain, refinement_outer=refine,
            refinement_droplet=refine, methods=methods)

    def dx_min(droplet: bool = False) -> float:
        return min(float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
                   for v in HC.V for nb in v.nn
                   if not droplet or (v.phase == 1 and nb.phase == 1))

    dx, c_s = dx_min(), float(np.sqrt(K_d / rho_d))
    dx_d = dx_min(droplet=True)     # the viscous phase (nu_d = 6.25 nu_o)
    # the runner's step as it was until laneS (acoustic and capillary
    # terms, no viscous one), so that --dt-factor can cross the limit
    dt = dt_factor * min(0.25 * dx / c_s,
                         0.5 * float(np.sqrt(rho_d * dx ** 3 / gamma)))
    E0 = perturbation_surface_energy_2d(R0, epsilon, l, gamma)
    head = [f'mesh {refine}/{refine}, {sum(1 for _ in HC.V)} vertices, '
            f'dx_min {dx:.6e} (droplet edges {dx_d:.6e}), dt {dt!r} '
            f'({dt_factor} x the runner\'s), mu x {mu_factor}: '
            f'c dt / dx_min = {c_s * dt / dx:.3f}, nu_d dt / dx_droplet^2 = '
            f'{mu_factor * mu_d / rho_d * dt / dx_d ** 2:.3f}',
            '', '| step | t | KE / E0 | dx_min |', '|---|---|---|---|']
    print('\n'.join(head), flush=True)

    class _Pumped(Exception):
        pass

    def cb(step, t, HC_cb, bV_cb=None, diagnostics=None):
        if step % every and step != steps - 1:
            return
        ke = compute_diagnostics(HC, dim=dim)['KE'] / E0
        print(f'| {step} | {t:.4e} | {ke:.4e} | {dx_min():.4e} |',
              flush=True)
        if not ke < 1.0:
            raise _Pumped

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=steps,
                              bc_set=bc_set, callback=cb, mps=mps)
            verdict = f'stable over {steps} steps (KE below E0)'
        except _Pumped:
            verdict = 'UNSTABLE: KE above the free energy of the perturbation'
    print(verdict)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('table', 'order', 'flip', 'stability'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--refine', type=int, default=5)
    ap.add_argument('--dt-factor', type=float, default=1.0)
    ap.add_argument('--mu-factor', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--every', type=int, default=12)
    ap.add_argument('--arm', default='p2')
    ap.add_argument('--fixed-dt', action='store_true',
                    help='the diagonal runs made with --dt (and the finest '
                         'mesh, whose CFL step that dt is)')
    a = ap.parse_args()
    if a.task == 'stability':
        stability(a.refine, a.dt_factor, a.mu_factor, a.steps, a.every)
        sys.exit(0)
    if a.out is None:
        ap.error('--out DIR is required')
    rows = load(a.out)
    print(table(rows) if a.task == 'table' else
          order(rows, a.arm, a.fixed_dt) if a.task == 'order' else
          flip(rows, a.fixed_dt))
