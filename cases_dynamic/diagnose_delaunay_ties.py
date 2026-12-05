#!/usr/bin/env python3
"""Delaunay ties across the cases (lane K, 2026-12-05).

The material rebuild (``connectivity='delaunay_material'``) keeps the
previous simplices of a tied Delaunay cell, axis ``delaunay_ties``,
``'previous'``: the 3D default since lane H, the 2D default since lane K.
This script holds the measurements of lane K that are not the hydrostatic
column itself (that one is ``Hydrostatic_column/diagnose_column.py ties
--only hydrostatic_2D``).  Every arm is a preset or a ``.replace`` of it.

    python cases_dynamic/diagnose_delaunay_ties.py material_pin
    python cases_dynamic/diagnose_delaunay_ties.py caprise --dim 2 --n-tac 300
    python cases_dynamic/diagnose_delaunay_ties.py caprise --dim 3 --n-tac 20
    python cases_dynamic/diagnose_delaunay_ties.py stale
    python cases_dynamic/diagnose_delaunay_ties.py plain --steps 100
    python cases_dynamic/diagnose_delaunay_ties.py droplet_pin

``material_pin``  the run of ``test_material_delaunay.py::
                  TestColumnThroughTheIntegrator`` (2D column, 6 acoustic
                  times) with the default, ``'qhull'`` and ``'previous'``,
                  against the fixed-connectivity arm and rho g H.
``caprise``       the reconnecting arm of the static capillary rise
                  (``remap_arm(PRESETS['capillary_rise_static_<dim>D'])``)
                  with ``'qhull'`` and ``'previous'`` and the preset,
                  against the Young-Laplace reference (``static_errors``).
``stale``         the unpinned hydrostatic remap-arm numbers of the lane P /
                  T / Q logs and of METHODS.md that were measured before
                  the tie rule, with both values of the axis (3D:
                  envelopes at 40 and 100 acoustic times, the equilibrium
                  start, refinement 1; 2D refinement 3: 100 and 200
                  acoustic times, the equilibrium start).  ``--eq-seeds``
                  runs only the 2D equilibrium start, unshifted and from
                  8 seeds of a 1e-15 shift (a lattice at rest: the
                  near-ties the rule does not cover).
``plain``         the plain rebuild (``connectivity='delaunay'``, no tie
                  rule): exact ties (the far vertex of a facet neighbour
                  on the circumsphere to 1e-10 of the squared radius) of
                  the Delaunay triangulation of the cloud on the builder
                  mesh and after every step of the 2D droplet default and
                  of the 2D dam break, the edges every rebuild changes,
                  and the same run from 8 seeds of a 1e-15 shift (edges
                  that differ from the unshifted run, spread of the end
                  scalars).

``droplet_pin``   what those ties do to the pinned 2D droplet score: the
                  full runner (refinement 3/3, 1839 steps) unshifted and
                  from the 8 seeds, l2 against the Rayleigh-Lamb and the
                  two-fluid reference and the tail.

Results are printed and written as JSON under ``--out`` (required;
nothing is written into the repository).  See
docs_temp/debug_session/laneK-delaunay-ties-2d.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..'))

_TIES = ('qhull', 'previous')


def _save(out: str, name: str, rows) -> None:
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'{name}.json')
    with open(path, 'w') as fh:
        json.dump(rows, fh, indent=2, default=float)
        fh.write('\n')
    print(f"-> {path}")


def _pool(fn, jobs, procs: int, fresh: bool = False):
    # fresh: one process per job (a job that leaves state behind in its
    # worker must not share it with the next one)
    with get_context('fork').Pool(min(procs, len(jobs)),
                                  maxtasksperchild=1 if fresh else None
                                  ) as pool:
        return pool.map(fn, jobs, chunksize=1)


# ----------------------------------------------------------------------
# material_pin
# ----------------------------------------------------------------------
def _material_job(arm: str) -> dict:
    from ddgclib.methods import SolverMethods
    from ddgclib.tests.test_material_delaunay import (
        G, RHO0, TestColumnThroughTheIntegrator)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        material = SolverMethods(dim=2, connectivity='delaunay_material',
                                 remap='conservative', redistribute_mass=True)
        methods = {'default': material,
                   'dual_only': SolverMethods(dim=2, connectivity='dual_only'),
                   }.get(arm) or material.replace(delaunay_ties=arm)
    umax, volume, p_bottom, _ = TestColumnThroughTheIntegrator()._run(methods)
    return dict(arm=arm, umax_peak=float(umax.max()), umax_end=float(umax[-1]),
                volume=float(volume), p_bottom=float(p_bottom),
                p_bottom_over_rho_g_H=float(p_bottom / (RHO0 * G)))


def main_material_pin(a) -> None:
    rows = _pool(_material_job, ['default', *_TIES, 'dual_only'], a.procs)
    _save(a.out, 'material_pin', rows)
    for r in rows:
        print(f"{r['arm']:10s} umax peak {r['umax_peak']!r} end "
              f"{r['umax_end']:.6e} volume {r['volume']!r} p_bottom / "
              f"(rho g H) {r['p_bottom_over_rho_g_H']:.6f}")


# ----------------------------------------------------------------------
# caprise
# ----------------------------------------------------------------------
def _caprise_job(job: dict) -> dict:
    from ddgclib.methods import PRESETS
    from cases_dynamic.capillary_rise.diagnose_static_rise import _one
    from cases_dynamic.capillary_rise.src._static import CASES, remap_arm
    name = f"capillary_rise_static_{job['dim']}D"
    d = CASES[name]
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        methods = PRESETS[name]
        if job['ties'] != 'preset':
            methods = remap_arm(methods).replace(delaunay_ties=job['ties'])
        row = _one(job['dim'], d['n_refine'], methods, 'young_laplace',
                   job['n_tac'], d['alpha_art'], d['r'], d['n_cells'])
    row.pop('start', None)
    return dict(job, blas=os.environ.get('OPENBLAS_CORETYPE', 'default'),
                **row)


def main_caprise(a) -> None:
    jobs = [dict(dim=a.dim, n_tac=a.n_tac, ties=t)
            for t in ('preset', *_TIES)]
    rows = _pool(_caprise_job, jobs, a.procs)
    _save(a.out, f'caprise_{a.dim}d', rows)
    keys = ('h_mean', 'h_ref', 'h_error_rel', 'shape_rms', 'p_l2',
            'p_max_int', 'ke_end', 'umax_end', 'umax_env_last4',
            'injected', 'mass_drift')
    for r in rows:
        print(f"dim {r['dim']} {r['n_tac']:g} t_ac {r['ties']:8s} "
              + ' '.join(f"{k} {r[k]!r}" for k in keys))


# ----------------------------------------------------------------------
# stale
# ----------------------------------------------------------------------
def main_stale(a) -> None:
    from cases_dynamic.Hydrostatic_column.diagnose_column import _ties_job
    c3, c2 = 'hydrostatic_3D', 'hydrostatic_2D'
    jobs = [dict(case=c, n_refine=n, n_tac=t, ic=ic, ties=ties)
            for c, n, t, ic in ((c3, 2, 100.0, 'drop'), (c3, 2, 40.0, 'drop'),
                                (c3, 2, 40.0, 'equilibrium'),
                                (c3, 1, 40.0, 'drop'),
                                (c2, 3, 200.0, 'drop'), (c2, 3, 100.0, 'drop'),
                                (c2, 3, 100.0, 'equilibrium'))
            for ties in _TIES]
    if a.eq_seeds:
        jobs = [dict(case=c2, n_refine=3, n_tac=100.0, ic='equilibrium',
                     ties=ties, seed=seed)
                for ties in _TIES for seed in (None, *range(8))]
    rows = _pool(_ties_job, jobs, a.procs)
    _save(a.out, 'stale_eq_seeds' if a.eq_seeds else 'stale', rows)
    keys = ('umax_peak', 'umax_end', 'umax_env_last4', 'umax_env_last_tenth',
            'ke_end', 'l2', 'l2_interior', 'max_int', 'mass_drift',
            'edges_changed', 'rebuilds_changed', 'n_steps')
    for r in rows:
        print(f"{r['case']} ref {r['n_refine']} {r['n_tac']:g} t_ac "
              f"{r['ic']:11s} seed {r.get('seed')!s:4s} "
              f"{r['ties']:8s} " + ' '.join(f"{k} {r[k]!r}" for k in keys))


# ----------------------------------------------------------------------
# plain
# ----------------------------------------------------------------------
def count_ties(coords: np.ndarray, tol: float = 1e-10) -> tuple[int, int]:
    """Tied interior facets and simplices of the Delaunay triangulation of
    *coords* (the call of ``connect_and_cache_simplices``): a facet is
    tied when the far vertex of one owner is on the circumsphere of the
    other to *tol* of its squared radius (the criterion of
    ``ddgclib.methods._retopo.keep_tied_simplices``).  Returns (tied
    facets, simplices)."""
    from scipy.spatial import Delaunay
    from ddgclib.methods._retopo import _circumspheres, _measure
    tri = Delaunay(coords)
    pts = coords[tri.simplices]
    _, flat = _measure(pts)
    dim = coords.shape[1]
    centre, r2 = _circumspheres(np.where(flat[:, None, None],
                                         np.eye(dim + 1, dim), pts))
    n = 0
    for i, nbrs in enumerate(tri.neighbors):
        for j in nbrs:
            if j <= i or flat[i] or flat[j]:
                continue
            far = next(k for k in tri.simplices[j]
                       if k not in tri.simplices[i])
            d2 = ((coords[far] - centre[i])**2).sum()
            n += abs(d2 - r2[i]) <= tol * r2[i]
    return int(n), len(tri.simplices)


def _plain_job(job: dict) -> dict:
    from cases_dynamic.diagnose_determinism import (_dam_break, _droplet,
                                                    _perturb)
    dim = 2
    st: dict = dict(ties=[], edges=[], key={})

    def edges(HC) -> frozenset:
        key = st['key']
        return frozenset(frozenset((key[id(v)], key[id(nb)]))
                         for v in HC.V for nb in v.nn
                         if id(v) in key and id(nb) in key)

    def record(HC) -> None:
        coords = np.array([v.x_a[:dim] for v in HC.V], dtype=float)
        st['ties'].append(count_ties(coords))
        st['edges'].append(edges(HC))

    def hook(HC, bV) -> None:
        # the builder order of HC.V is the same in every process (lane T);
        # the shift re-inserts the vertex objects, so number them first
        st['key'] = {id(v): k for k, v in enumerate(HC.V)}
        if job.get('seed') is not None:
            st['moved'] = _perturb(HC, bV, 1e-15, job['seed'])
        record(HC)

    def cb(step, t, HC, bV=None, diagnostics=None):
        record(HC)

    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        if job['case'] == 'droplet2d':
            HC, scalars = _droplet(2, 'oscillating_droplet_2D', (3, 3),
                                   job['steps'], hook, cb)
        else:
            HC, scalars = _dam_break(2, job['steps'], hook, cb)
    return dict(job, scalars=scalars, n_vertices=len(st['key']),
                n_shifted=st.get('moved', 0),
                ties=st['ties'], _edges=st['edges'])


def main_plain(a) -> None:
    jobs = [dict(case=c, steps=a.steps, seed=s)
            for c in ('droplet2d', 'dam_break2d')
            for s in (None, *range(8))]
    rows = _pool(_plain_job, jobs, a.procs)
    out = []
    for case in ('droplet2d', 'dam_break2d'):
        base = next(r for r in rows if r['case'] == case and r['seed'] is None)
        e = base['_edges']
        changed = [len(e[k] ^ e[k - 1]) for k in range(1, len(e))]
        print(f"{case}: {base['n_vertices']} vertices, "
              f"{base['ties'][0][1]} Delaunay simplices, "
              f"{len(e[0])} builder edges, {a.steps} steps")
        print("  tied facets of the Delaunay triangulation of the cloud "
              "(builder mesh, then after steps 1.."
              f"{min(10, a.steps)}): {[t[0] for t in base['ties'][:11]]}; "
              f"after step {a.steps}: {base['ties'][-1][0]}")
        print(f"  edges changed by steps 1..{min(10, a.steps)}: "
              f"{changed[:10]}; summed over the run {sum(changed)} in "
              f"{sum(c > 0 for c in changed)} of {len(changed)} steps")
        seeds = [r for r in rows if r['case'] == case and r['seed'] is not None]
        per_step = [[len(x ^ y) for x, y in zip(r['_edges'], e)]
                    for r in seeds]
        diff1 = [d[1] for d in per_step]
        diff_end = [d[-1] for d in per_step]
        first = [next((k for k, n in enumerate(d) if n), None)
                 for d in per_step]
        print(f"  8 seeds of a 1e-15 shift ({seeds[0]['n_shifted']} vertices "
              f"shifted): edges that differ from the unshifted run after "
              f"step 1 {diff1}, after step {a.steps} {diff_end}, at most "
              f"{[max(d) for d in per_step]}; first step with a difference "
              f"{first}, steps with one "
              f"{[sum(n > 0 for n in d) for d in per_step]}")
        spread = {}
        for key in base['scalars']:
            x = [r['scalars'][key] for r in [base, *seeds]]
            spread[key] = (min(x), max(x))
            print(f"  {key}: unshifted {base['scalars'][key]!r}, 9 runs "
                  f"{min(x)!r} .. {max(x)!r} (relative spread "
                  f"{(max(x) - min(x)) / abs(base['scalars'][key]):.3e})")
        out.append(dict(case=case, steps=a.steps, n_vertices=base['n_vertices'],
                        ties=base['ties'], edges_changed=changed,
                        seed_edges_differ_step1=diff1,
                        seed_edges_differ_end=diff_end,
                        seed_edges_differ_per_step=per_step,
                        scalars=base['scalars'], scalar_range=spread,
                        seed_ties_first=[r['ties'][:2] for r in seeds]))
    _save(a.out, 'plain', out)


# ----------------------------------------------------------------------
# droplet_pin
# ----------------------------------------------------------------------
_SCORE_KEYS = ('l2_error_normalized', 'l2_error_normalized_two_fluid',
               'linf_error_normalized', 'tail_growth',
               'tail_deviation_two_fluid', 'mass_drift')


def _droplet_pin_job(job: dict) -> dict:
    import io
    from contextlib import redirect_stdout
    from cases_dynamic.diagnose_determinism import _perturb
    from cases_dynamic.oscillating_droplet import (diagnose_box_shift,
                                                   oscillating_droplet_2D)
    setup = oscillating_droplet_2D.setup_oscillating_droplet

    def setup_and_shift(**kw):
        out = setup(**kw)
        if job['seed'] is not None:
            _perturb(out[0], out[1], 1e-15, job['seed'])
        return out

    out = os.path.join(job['out'], f"seed_{job['seed']}")
    # the runner looks its setup up in the module: wrap it for this job
    # only and put the original back (a reused worker would otherwise
    # wrap the wrapper and shift the mesh twice, with two seeds)
    oscillating_droplet_2D.setup_oscillating_droplet = setup_and_shift
    try:
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            diagnose_box_shift.cmd_fullrun(argparse.Namespace(
                runner='2d', box_shift='move_all', policy=None, horizon=1,
                out=out, no_anim=True))
    finally:
        oscillating_droplet_2D.setup_oscillating_droplet = setup
    with open(os.path.join(out, 'oscillating_droplet_2D_move_all', 'results',
                           'score.json')) as fh:
        score = json.load(fh)
    return dict(seed=job['seed'], **{k: score[k] for k in _SCORE_KEYS})


def main_droplet_pin(a) -> None:
    rows = _pool(_droplet_pin_job,
                 [dict(seed=s, out=a.out) for s in (None, *range(8))], a.procs,
                 fresh=True)
    _save(a.out, 'droplet_pin', rows)
    for r in rows:
        print(f"seed {r['seed']!s:4s} "
              + ' '.join(f"{k} {r[k]!r}" for k in _SCORE_KEYS))
    for k in _SCORE_KEYS[:-1]:
        x = [r[k] for r in rows]
        print(f"{k}: unshifted {x[0]!r}, 9 runs {min(x)!r} .. {max(x)!r} "
              f"(relative spread {(max(x) - min(x)) / abs(x[0]):.3e})")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('mode', choices=('material_pin', 'caprise', 'stale',
                                     'plain', 'droplet_pin'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--dim', type=int, default=2, help='caprise')
    ap.add_argument('--n-tac', type=float, default=20.0, help='caprise')
    ap.add_argument('--steps', type=int, default=100, help='plain')
    ap.add_argument('--eq-seeds', action='store_true', help='stale')
    ap.add_argument('--procs', type=int, default=8)
    args = ap.parse_args()
    globals()[f'main_{args.mode}'](args)
