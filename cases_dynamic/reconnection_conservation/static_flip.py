"""Static flip test: what one Delaunay reconnection does to parcels that
keep their mass (2026-12-08).

A jittered Delaunay mesh of the unit box (2D and 3D, hull frozen) is moved
along a prescribed smooth, divergence-free field that vanishes on the walls,

    2D:  f = (sin^2(pi x) sin(2 pi y), -sin(2 pi x) sin^2(pi y))
    3D:  f = (sin^2(pi x) sin(2 pi y), -sin(2 pi x) sin^2(pi y), 0) sin^2(pi z)

in increments x <- x + tau f(x), tau = s h / U, with no force integration.
At every increment the state is measured twice at the SAME positions:

    pre   old connectivity (``_retopologize(skip_triangulation=True)``),
          masses reset to m_i = rho0 V_i^pre (uniform density, p = 0),
    post  after the library's Delaunay rebuild (``_retopologize``).

The difference is the jump of one reconnection: totals (mass, momentum,
angular momentum, kinetic energy), dual volume V_i, density m_i / V_i,
pressure p_i = rho0 c^2 (rho_i / rho0 - 1), stored energy, the integrated
pressure force F_p,i = -sum_j (p_i + p_j) A_ij / 2 and the integrated
viscous force (cotangent, barycentric two-point, Voronoi two-point) of the
nodal field u_i = U f(x_i).  The library's conservative remap is applied
as a what-if (masses restored afterwards) to measure what it moves.

    python static_flip.py                          # h sweep 2D + 3D, lag sweep
    python static_flip.py --dims 2 --levels 8 16 --n-inc 20      # quick
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src._common import (  # noqa: E402
    NU, RESULTS, RHO0, edge_set, geometric_volumes, jittered_box,
    make_eos, specific_energy, totals, voronoi_volume, write_csv,
)

U = 1.0
C = 10.0
MU = RHO0 * NU
OUT = os.path.join(RESULTS, 'static_flip')


def field(X: np.ndarray, dim: int) -> np.ndarray:
    """Divergence-free field of the module docstring, |f| <= 1."""
    x, y = X[..., 0], X[..., 1]
    sx, sy = np.sin(np.pi * x), np.sin(np.pi * y)
    f = np.zeros_like(X)
    f[..., 0] = sx * sx * np.sin(2 * np.pi * y)
    f[..., 1] = -np.sin(2 * np.pi * x) * sy * sy
    if dim == 3:
        f *= np.sin(np.pi * X[..., 2])[..., None] ** 2
    return f


def _forces(HC: Any, dim: int, verts: list, eos: Any) -> dict:
    """Integrated pressure force (EOS, nodal p) and the three viscous
    forces of the nodal velocity on *verts*."""
    from ddgclib.operators.stress import (
        stress_force, viscous_force_simplex_gradient,
        viscous_force_two_point_voronoi,
    )
    zero = lambda _v: 0.0                                       # noqa: E731
    out = {}
    for v in verts:
        out[v] = dict(
            Fp=stress_force(v, dim=dim, mu=0.0, HC=HC, pressure_model=eos),
            Fv_cot=viscous_force_simplex_gradient(v, HC, dim, MU),
            Fv_2pt=stress_force(v, dim=dim, mu=MU, HC=HC,
                                pressure_model=zero),
            Fv_vor=viscous_force_two_point_voronoi(v, HC, dim, MU),
            p=float(v.p))
    return out


def run(dim: int, n: int, step_frac: float, n_inc: int, seed: int = 0
        ) -> tuple[list[dict], list[dict]]:
    """One mesh; returns (increment rows, parcel rows)."""
    from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
    from ddgclib.operators.mass_redistribution import (
        redistribute_mass_single_phase, snapshot_pressure_fresh,
    )
    warnings.simplefilter('ignore')
    eos = make_eos(C)
    eas = 'p_ij_simplex' if dim == 3 else None
    h = 1.0 / n
    tau = step_frac * h / U
    HC, bV = jittered_box(dim, n, seed)
    hull = frozenset(bV)
    movable = [v for v in HC.V if v not in hull]
    inc_rows: list[dict] = []
    par_rows: list[dict] = []
    for k in range(1, n_inc + 1):
        for v in movable:
            HC.V.move(v, tuple(v.x_a + tau * U * field(v.x_a, dim)))
        for v in HC.V:
            v.u = U * field(v.x_a, dim)
        # ---- pre: old connectivity at the new positions, uniform density
        _retopologize(HC, bV, dim, skip_triangulation=True,
                      edge_area_source=eas)
        vol_pre = geometric_volumes(HC, dim)
        for v in HC.V:
            v.m = RHO0 * vol_pre[v]
        e_pre = edge_set(HC)
        p_snap = snapshot_pressure_fresh(HC, dim, eos)
        T_pre = totals(HC, dim)
        verts = list(HC.V)
        F_pre = _forces(HC, dim, verts, eos)
        interior = [v for v in verts if v not in hull]
        vor_pre = {v: voronoi_volume(v, HC, dim) for v in interior}
        # ---- post: the library rebuild at the same positions
        _retopologize(HC, bV, dim, edge_area_source=eas)
        e_post = edge_set(HC)
        removed, added = e_pre - e_post, e_post - e_pre
        row: dict[str, Any] = dict(dim=dim, n=n, h=h, step_frac=step_frac,
                                   inc=k, removed=len(removed),
                                   added=len(added))
        if not removed and not added:
            inc_rows.append(row)
            continue
        ids = {id(v): v for v in verts}
        aff = {ids[i] for e in removed | added for i in e}
        aff_int = [v for v in aff if v not in hull]
        row['n_affected'] = len(aff)
        row['n_affected_hull'] = len(aff) - len(aff_int)
        row['hull_frozen_set_unchanged'] = int(frozenset(bV) == hull)
        vol_post = geometric_volumes(HC, dim)
        T_post = totals(HC, dim)
        F_post = _forces(HC, dim, verts, eos)
        vor_post = {v: voronoi_volume(v, HC, dim) for v in interior}
        m = np.array([v.m for v in verts])
        Vpre = np.array([vol_pre[v] for v in verts])
        Vpost = np.array([vol_post[v] for v in verts])
        E_post = float(np.sum(m * specific_energy(m / Vpost, C)))
        E_pre = float(np.sum(m * specific_energy(m / Vpre, C)))
        # totals with the masses kept (nothing but edges changed)
        row.update(
            dM=T_post['M'] - T_pre['M'],
            dP=float(np.linalg.norm(T_post['P'] - T_pre['P'])),
            dL=float(np.linalg.norm(np.atleast_1d(T_post['L'] - T_pre['L']))),
            dKE=T_post['KE'] - T_pre['KE'],
            dV_total=float(Vpost.sum() - Vpre.sum()),
            dE_int=E_post - E_pre,
            P_scale=float(np.sum(m * np.abs([np.linalg.norm(v.u)
                                             for v in verts]))))
        for key in ('Fp', 'Fv_cot', 'Fv_2pt', 'Fv_vor'):
            d = np.array([np.linalg.norm(F_post[v][key] - F_pre[v][key])
                          for v in verts])
            row[f'sum_d{key}'] = float(d.sum())
            row[f'max_d{key}'] = float(d.max())
            row[f'max_d{key}_over_m'] = float(np.max(d / m))
            row[f'ref_{key}'] = float(np.mean([np.linalg.norm(F_pre[v][key])
                                               for v in interior]))
        dvor = [abs(vor_post[v] - vor_pre[v]) / vol_pre[v] for v in aff_int]
        row['max_dVvor_rel'] = float(max(dvor)) if dvor else 0.0
        # ---- what-if: the library's conservative remap at this rebuild
        m_keep = {v: v.m for v in verts}
        redistribute_mass_single_phase(HC, dim, eos, bV=bV,
                                       pressure_snapshot=p_snap,
                                       include_frozen=True)
        T_r = totals(HC, dim)
        dm = np.array([v.m - m_keep[v] for v in verts])
        row.update(
            remap_dM=T_r['M'] - T_post['M'],
            remap_dP=float(np.linalg.norm(T_r['P'] - T_post['P'])),
            remap_dL=float(np.linalg.norm(np.atleast_1d(T_r['L']
                                                        - T_post['L']))),
            remap_dKE=T_r['KE'] - T_post['KE'],
            remap_sum_abs_dm=float(np.abs(dm).sum()),
            remap_n_changed=int(np.count_nonzero(np.abs(dm) > 0)))
        for v in verts:
            v.m = m_keep[v]
        inc_rows.append(row)
        for v in aff:
            i = verts.index(v)
            par_rows.append(dict(
                dim=dim, n=n, h=h, step_frac=step_frac, inc=k,
                hull=int(v in hull), m=m[i], V_pre=Vpre[i],
                dV_rel=(Vpost[i] - Vpre[i]) / Vpre[i],
                drho_rel=Vpre[i] / Vpost[i] - 1.0,
                dp_over_K=(F_post[v]['p'] - F_pre[v]['p']) / (RHO0 * C * C),
                dFp=float(np.linalg.norm(F_post[v]['Fp'] - F_pre[v]['Fp'])),
                dFv_cot=float(np.linalg.norm(F_post[v]['Fv_cot']
                                             - F_pre[v]['Fv_cot'])),
                dFv_2pt=float(np.linalg.norm(F_post[v]['Fv_2pt']
                                             - F_pre[v]['Fv_2pt'])),
                dFv_vor=float(np.linalg.norm(F_post[v]['Fv_vor']
                                             - F_pre[v]['Fv_vor'])),
                Fv_cot_pre=float(np.linalg.norm(F_pre[v]['Fv_cot'])),
                dVvor_rel=((vor_post[v] - vor_pre[v]) / Vpre[i]
                           if v in vor_pre else float('nan')),
                dm_remap_rel=dm[i] / m[i]))
    return inc_rows, par_rows


def _job(args: tuple) -> tuple[list[dict], list[dict]]:
    t0 = time.perf_counter()
    out = run(*args)
    print(f'dim {args[0]} n {args[1]} s {args[2]}: '
          f'{sum(r["removed"] + r["added"] > 0 for r in out[0])} '
          f'reconnecting increments, {time.perf_counter() - t0:.0f} s',
          flush=True)
    return out


def summarize(inc: list[dict], par: list[dict]) -> list[dict]:
    """One row per (dim, n, step_frac): reconnections and the median /
    max jumps of the interior parcels of the reconnected quads."""
    keys = sorted({(r['dim'], r['n'], r['step_frac']) for r in inc})
    rows = []
    for dim, n, s in keys:
        rows_i = [r for r in inc
                  if (r['dim'], r['n'], r['step_frac']) == (dim, n, s)]
        Pr = [r for r in par if (r['dim'], r['n'], r['step_frac'])
              == (dim, n, s) and not r['hull']]
        J = [r for r in rows_i if r['removed'] + r['added'] > 0]
        h = 1.0 / n
        row: dict[str, Any] = dict(
            dim=dim, n=n, h=h, step_frac=s, n_inc=len(rows_i),
            n_reconnecting=len(J),
            edges_removed=sum(r['removed'] for r in rows_i),
            edges_added=sum(r['added'] for r in rows_i),
            parcels_interior=len(Pr))
        for key in ('dM', 'dP', 'dL', 'dKE', 'dV_total'):
            row[f'max_abs_{key}'] = max((abs(r[key]) for r in J), default=0.0)
        for key in ('remap_dM', 'remap_dP', 'remap_dL', 'remap_dKE'):
            row[f'max_abs_{key}'] = max((abs(r[key]) for r in J), default=0.0)
        n_ev = max(1, row['edges_removed'] + row['edges_added'])
        row['remap_mass_moved_per_edge_change_over_m'] = (
            sum(r['remap_sum_abs_dm'] for r in J)
            / n_ev / (RHO0 * h ** dim))
        row['dE_int_per_edge_change_over_Kh^d'] = (
            sum(r['dE_int'] for r in J) / n_ev / (RHO0 * C * C * h ** dim))
        for key in ('dV_rel', 'drho_rel', 'dp_over_K', 'dVvor_rel',
                    'dm_remap_rel'):
            a = np.abs([r[key] for r in Pr])
            a = a[np.isfinite(a)]
            row[f'median_abs_{key}'] = float(np.median(a)) if a.size else 0.0
            row[f'max_abs_{key}'] = float(a.max()) if a.size else 0.0
        for key in ('dFp', 'dFv_cot', 'dFv_2pt', 'dFv_vor'):
            a = np.array([r[key] for r in Pr])
            row[f'median_{key}'] = float(np.median(a)) if a.size else 0.0
            row[f'median_{key}_over_m'] = (
                float(np.median(a / np.array([r['m'] for r in Pr])))
                if a.size else 0.0)
        a = np.array([r['dFv_cot'] / r['Fv_cot_pre'] for r in Pr
                      if r['Fv_cot_pre'] > 0])
        row['median_dFv_cot_rel'] = float(np.median(a)) if a.size else 0.0
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dims', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--levels', type=int, nargs='+', default=None,
                    help='grid intervals per axis (default 2D 8 16 32 64, '
                         '3D 4 6 8 10)')
    ap.add_argument('--n-inc', type=int, default=60)
    ap.add_argument('--step-frac', type=float, default=0.01,
                    help='largest displacement per increment, in h')
    ap.add_argument('--lag-sweep', action='store_true',
                    help='also step_frac 0.001 and 0.1 at the middle level')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    from ddgclib.methods import PRESETS, record_methods
    default_levels = {2: [8, 16, 32, 64], 3: [4, 6, 8, 10]}
    jobs = []
    for dim in a.dims:
        levels = a.levels or default_levels[dim]
        jobs += [(dim, n, a.step_frac, a.n_inc) for n in levels]
        if a.lag_sweep:
            mid = levels[len(levels) // 2]
            for s in (0.001, 0.1):
                # the same total displacement as the base run
                jobs.append((dim, mid, s,
                             max(1, int(round(a.n_inc * a.step_frac / s)))))
    jobs.sort(key=lambda j: -(j[1] ** j[0]) * j[3])
    with ProcessPoolExecutor(max(1, min(a.workers, 6, len(jobs)))) as ex:
        res = list(ex.map(_job, jobs))
    inc = [r for i, _ in res for r in i]
    par = [r for _, p in res for r in p]
    out = OUT + a.tag
    write_csv(os.path.join(out, 'increments.csv'), inc)
    write_csv(os.path.join(out, 'parcels.csv'), par)
    summ = summarize(inc, par)
    write_csv(os.path.join(out, 'summary.csv'), summ)
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    for dim in a.dims:
        from ddgclib.dynamic_integrators._integrators_dynamic import (  # noqa
            _retopologize,
        )
        HC, _ = jittered_box(dim, 4 if dim == 3 else 8)
        record_methods(os.path.join(out, f'methods_{dim}D.json'),
                       PRESETS[f'reconnection_static_{dim}D'], HC,
                       extra=dict(U=U, c=C, mu=MU, rho0=RHO0,
                                  step_frac=a.step_frac, n_inc=a.n_inc,
                                  levels=a.levels or default_levels[dim],
                                  eos='linear Tait, P0 = 0, no clip'))
    for r in summ:
        print({k: (f'{v:.3g}' if isinstance(v, float) else v)
               for k, v in r.items() if k in (
                   'dim', 'n', 'step_frac', 'edges_removed', 'edges_added',
                   'max_abs_dM', 'max_abs_dP', 'max_abs_dKE',
                   'median_abs_dV_rel', 'median_abs_dp_over_K',
                   'median_dFp_over_m', 'median_dFv_cot_rel',
                   'median_abs_dVvor_rel', 'max_abs_remap_dP')})


if __name__ == '__main__':
    main()
