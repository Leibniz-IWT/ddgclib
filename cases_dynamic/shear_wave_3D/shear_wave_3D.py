"""Decay of a 3D shear wave on a moving, x-periodic mesh: three viscous fluxes.

    du/dt = nu Lap(u),   u = U (sin(pi y) sin(pi z) e^{-lam t}, 0, 0),
    lam = 2 nu pi^2,

in the box 0 <= x < 1 (periodic), 0 <= y, z <= 1 (no-slip walls at rest).
u . grad(u) = 0 and the pressure is uniform, so this is an exact
Navier-Stokes solution and the viscous force is the only force.  Every
free vertex moves with its velocity (the fluid shears up to 1.6 box
lengths at t_end = 1 / lam for U = 0.5) and the periodic Delaunay mesh is
rebuilt every step (``connectivity='periodic'``); the walls are the frozen
set.  Preset ``PRESETS['shear_wave_3D']``, one arm per viscous flux:

    voronoi    viscous_flux='two_point_voronoi'   (preset)
    cotangent  viscous_flux='simplex_gradient'
    two_point  viscous_flux='two_point' (barycentric faces, exact by
               edge_area_source='p_ij_simplex'), fixed step

Voronoi and cotangent take the step from the current mesh
(``viscous_dt_factor=0.5``) with the cap C_DT h^2 / nu; the two-point
arm has no such bound and runs at the cap.  Meshes: 'regular' (tensor
grid of n cells per unit, h = 1 / n) and 'jittered' (free vertices moved
by up to 25 % of h per coordinate, seed 42).  Motion: 'moving' at U, 'rest'
at U = 1e-9 (the vertices stay put; linear problem, errors / U).

Error, nodal values against the exact field, integrated (as in
cases_dynamic/viscous_decay_3D):

    E(t)       = ( int (u_h - u_x)^2 dV / |Omega| )^(1/2) / U,
    E_nodal(t) = ( int (sum_k e_k phi_k)^2 dV / |Omega| )^(1/2),
    e_k = u_k / U - u_x(x_k, t),

u_h the piecewise-linear interpolant of the nodal x velocity on the
current tetrahedra (``interpolant_l2_error(dim=3)``, seam unwrapped),
sampled on the freshly rebuilt mesh; the score is the largest value over
the samples.  Recorded on every rebuilt mesh (the one the force sees):
tetrahedra with at least one free vertex that are flat (|T| <= 1e-10
l_min^3, left out of the Voronoi weights), thin (<= 1e-3 l_min^3, left out
of the cotangent force), their smallest quality 6 sqrt(2) |T| / l_rms^3,
and the negative Voronoi and cotangent edge weights at the free vertices.
At five times, the critical explicit step dt_crit = 2 / lambda_max(M^-1 K)
of the arm on that mesh (K from unit probes of the solver force).  Wall
time split into force, retopology and the rest.

    python cases_dynamic/shear_wave_3D/shear_wave_3D.py               # full study
    python cases_dynamic/shear_wave_3D/shear_wave_3D.py --levels 4 --t-end 0.5 --tag _quick
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(CASE_DIR, '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ddgclib.analytical import interpolant_l2_error  # noqa: E402
from ddgclib.methods import PRESETS, SolverMethods, record_methods  # noqa: E402

RESULTS = os.path.join(CASE_DIR, 'results')
FIG = os.path.join(CASE_DIR, 'fig')

NU = 0.01               # kinematic viscosity
RHO = 1.0               # density, mu = RHO NU
U_MOVING = 0.5          # velocity scale of the moving arm
U_REST = 1e-9           # velocity scale of the rest arm
LAM = 2.0 * NU * np.pi ** 2
T_END = 1.0 / LAM       # one e-fold
C_DT = 0.02             # largest step, in h^2 / nu
JITTER = 0.25           # free-vertex offset, fraction of h per coordinate
SEED = 42
BOUNDS = [(0.0, 1.0)] * 3
FLUXES = {'voronoi': 'two_point_voronoi', 'cotangent': 'simplex_gradient',
          'two_point': 'two_point'}
N_SAMPLES = 20          # error samples per run
STAB_AT = (0.0, 0.25, 0.5, 0.75, 0.95)   # stability analysis, fractions of t_end


def methods_of(flux: str) -> SolverMethods:
    m = PRESETS['shear_wave_3D']
    if flux == 'two_point':
        return m.replace(viscous_flux='two_point', viscous_dt_factor=None)
    return m.replace(viscous_flux=FLUXES[flux])


def exact(X: np.ndarray, t: float) -> np.ndarray:
    """u_x / U at the points X (N, 3)."""
    return np.sin(np.pi * X[:, 1]) * np.sin(np.pi * X[:, 2]) * np.exp(-LAM * t)


def build_box(n: int, mesh: str, methods: SolverMethods):
    """Tensor grid of the x-periodic unit box (n cells per side), free
    vertices jittered for mesh='jittered', periodic Delaunay rebuild;
    walls (y, z = 0, 1) are bV; m_i = rho V_i."""
    from hyperct import Complex
    from ddgclib.geometry.periodic import retopologize_periodic
    from ddgclib.initial_conditions import DualVolumeMass
    h = 1.0 / n
    g = np.linspace(0.0, 1.0, n + 1)
    X = np.array([(x, y, z) for x in g[:-1] for y in g for z in g])
    wall = np.any((X[:, 1:] < 1e-12) | (X[:, 1:] > 1.0 - 1e-12), axis=1)
    if mesh == 'jittered':
        rng = np.random.default_rng(SEED)
        X[~wall] += rng.uniform(-JITTER * h, JITTER * h, ((~wall).sum(), 3))
        X[:, 0] %= 1.0
    HC = Complex(3, domain=BOUNDS)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(3)
        v.p = 0.0
    walls = frozenset(v for v in HC.V if np.any(np.abs(v.x_a[1:]) < 1e-12)
                      or np.any(np.abs(v.x_a[1:] - 1.0) < 1e-12))
    bV = set(walls)
    retopologize_periodic(HC, bV, 3, [0], BOUNDS, frozen_set='membership',
                          boundary_filter=lambda v: v in walls,
                          edge_area_source=methods.edge_area_source)
    DualVolumeMass(rho=RHO).apply(HC, bV)
    return HC, bV, walls


def mesh_stats(HC, free: list) -> dict[str, float]:
    """Tetrahedra at free vertices and edge weights at the free vertices
    of the current (rebuilt) mesh; module docstring."""
    from ddgclib.operators.stress import (
        _SIMPLEX_FLAT_TOL, _VORONOI_FLAT_TOL, _simplex_fan,
        voronoi_edge_weights,
    )
    free_ids = {id(v) for v in free}
    S = [s for s in HC._simplices if any(id(w) in free_ids for w in s)]
    P = np.array([[w.x_a[:3] for w in s] for s in S])
    d = P[:, 1:] - P[:, :1]
    d[..., 0] -= np.round(d[..., 0])                  # period 1 along x
    vol = np.abs(np.linalg.det(d)) / 6.0
    e = np.concatenate([d, d[:, [1, 2, 2]] - d[:, [0, 0, 1]]], axis=1)
    l2 = np.einsum('tkc,tkc->tk', e, e)
    lmin3 = l2.min(axis=1) ** 1.5
    q = 6.0 * np.sqrt(2.0) * vol / l2.mean(axis=1) ** 1.5
    out = dict(n_tets=len(S), n_flat=int(np.sum(vol <= _VORONOI_FLAT_TOL * lmin3)),
               n_thin=int(np.sum(vol <= _SIMPLEX_FLAT_TOL * lmin3)),
               q_min=float(q.min()))
    neg_v = neg_c = n_w = 0
    rel_v = rel_c = 0.0
    for v in free:
        fan = _simplex_fan(v, HC, 3)
        _, w = voronoi_edge_weights(v, HC, 3, _fan=fan)
        verts, idx, X, vol_t, b = fan
        l2t = np.einsum('tkc,tkc->tk', X, X).min(axis=1)
        for i in range(3):
            for j in range(i + 1, 3):
                ee = X[:, i] - X[:, j]
                l2t = np.minimum(l2t, np.einsum('tc,tc->t', ee, ee))
        keep = vol_t > _SIMPLEX_FLAT_TOL * l2t ** 1.5
        wc = np.bincount(idx.ravel(), minlength=len(verts), weights=(
            np.einsum('tkc,tc->tk', b, b.sum(axis=1))
            * (keep / np.where(keep, vol_t, 1.0))[:, None]).ravel())
        sv, sc = np.abs(w).sum(), np.abs(wc).sum()
        neg_v += int(np.sum(w < -1e-10 * sv))
        neg_c += int(np.sum(wc < -1e-10 * sc))
        rel_v = min(rel_v, float(w.min() / sv))
        rel_c = min(rel_c, float(wc.min() / sc))
        n_w += len(w)
    out.update(n_weights=n_w, neg_voronoi=neg_v, neg_cotangent=neg_c,
               min_rel_voronoi=rel_v, min_rel_cotangent=rel_c)
    return out


def stability(HC, free: list, dudt_fn) -> dict[str, float]:
    """Critical explicit step of the arm on the current mesh: K from unit
    probes of the solver force (x component, free block), M = diag(m)."""
    saved = {id(w): w.u.copy() for w in HC.V}
    for w in HC.V:
        w.u = np.zeros(3)
    index = {id(v): k for k, v in enumerate(free)}
    m = np.array([float(v.m) for v in free])
    K = np.zeros((len(free), len(free)))
    for i, v in enumerate(free):
        for w in [v, *v.nn]:
            j = index.get(id(w))
            if j is None:
                continue
            w.u[0] = 1.0
            K[i, j] = -m[i] * float(dudt_fn(v)[0])
            w.u[0] = 0.0
    for w in HC.V:
        w.u = saved[id(w)]
    Dm = 1.0 / np.sqrt(m)
    lam = np.linalg.eigvalsh(Dm[:, None] * (0.5 * (K + K.T)) * Dm[None, :])
    return dict(lam_max=float(lam[-1]), lam_min=float(lam[0]),
                dt_crit=2.0 / float(lam[-1]),
                K_asymmetry=float(np.abs(K - K.T).max() / np.abs(K).max()))


def _errors(HC, walls, t: float, U: float) -> dict[str, float]:
    f = lambda X: exact(X, t)                                    # noqa: E731

    def ex(v) -> float:
        return float(exact(v.x_a[None, :], t)[0])

    return dict(
        t=t,
        E=interpolant_l2_error(HC, f, lambda v: v.u[0] / U, dim=3),
        E_nodal=interpolant_l2_error(
            HC, lambda X: np.zeros(len(X)),
            lambda v: 0.0 if v in walls else v.u[0] / U - ex(v), dim=3),
        E_interp=interpolant_l2_error(HC, f, ex, dim=3),
        cross=interpolant_l2_error(
            HC, lambda X: np.zeros(len(X)),
            lambda v: float(np.linalg.norm(v.u[1:])) / U, dim=3))


def run(level: int, mesh: str, flux: str, motion: str, out_dir: str,
        t_end: float = T_END, history: bool = False) -> dict[str, Any]:
    """One run; writes ``methods.json`` (and snapshots) to *out_dir*."""
    warnings.simplefilter('ignore')
    methods = methods_of(flux)
    U = U_MOVING if motion == 'moving' else U_REST
    h = 1.0 / level
    mu = RHO * NU
    HC, bV, walls = build_box(level, mesh, methods)
    n0 = len(list(HC.V))
    for v in HC.V:
        if v not in walls:
            v.u = np.array([U * exact(v.x_a[None, :], 0.0)[0], 0.0, 0.0])
    dudt = methods.dudt_fn(HC, mu=mu)
    timer = dict(force=0.0, retopo=0.0, stats=0.0)
    state: dict[str, Any] = dict(t=0.0)
    samples = list(np.linspace(0.0, t_end, N_SAMPLES + 1)[:-1])
    stab_at = [s * t_end for s in STAB_AT]
    rows: list[dict] = []
    stats: list[dict] = []
    stab: list[dict] = []
    hist = None
    if history:
        from ddgclib.data import StateHistory
        hist = StateHistory(fields=['u'], record_every_t=t_end / N_SAMPLES,
                            save_dir=os.path.join(out_dir, 'snapshots'))
        hist.callback(0, 0.0, HC, bV)

    def timed_dudt(v):
        t0 = time.perf_counter()
        a = dudt(v)
        timer['force'] += time.perf_counter() - t0
        return a

    def observe(HC_, bV_) -> None:
        """Statistics of the mesh the next force sees."""
        t = state['t']
        free = [v for v in HC_.V if v not in bV_]
        stats.append(dict(t=t, **mesh_stats(HC_, free)))
        if samples and t >= samples[0] - 1e-12 * t_end:
            while samples and t >= samples[0] - 1e-12 * t_end:
                samples.pop(0)
            rows.append(_errors(HC_, walls, t, U))
        if stab_at and t >= stab_at[0] - 1e-12 * t_end:
            while stab_at and t >= stab_at[0] - 1e-12 * t_end:
                stab_at.pop(0)
            s = stability(HC_, free, dudt)
            s.update(t=t, dt_crit_nu_h2=s['dt_crit'] * NU / h ** 2)
            stab.append(s)

    base = methods.retopologize_fn(domain_bounds=BOUNDS)

    def retopo(HC_, bV_, dim, boundary_filter=None, periodic_axes=None,
               domain_bounds=None, edge_area_source=None, **kw):
        t0 = time.perf_counter()
        base(HC_, bV_, dim, boundary_filter=boundary_filter,
             periodic_axes=periodic_axes, domain_bounds=domain_bounds,
             edge_area_source=edge_area_source, **kw)
        t1 = time.perf_counter()
        timer['retopo'] += t1 - t0
        observe(HC_, bV_)
        timer['stats'] += time.perf_counter() - t1

    steps: list[float] = []

    def cb(step, t, HC_, bV_=None, _diagnostics=None):
        steps.append(t)
        state['t'] = t
        if hist is not None:
            hist.callback(step, t, HC_, bV_)

    dt_cap = C_DT * h * h / NU
    kw: dict[str, Any] = dict(callback=cb, retopologize_fn=retopo,
                              boundary_filter=lambda v: v in walls,
                              domain_bounds=BOUNDS)
    t0 = time.perf_counter()
    if methods.viscous_dt_factor is not None:
        methods.integrate(HC, bV, timed_dudt, dt=dt_cap, t_end=t_end, mu=mu,
                          **kw)
    else:
        n_steps = int(np.ceil(t_end / dt_cap - 1e-9))
        methods.integrate(HC, bV, timed_dudt, dt=t_end / n_steps,
                          n_steps=n_steps, **kw)
    wall_s = time.perf_counter() - t0
    cost = dict(timer)
    # the state at t_end on a rebuilt mesh (outside the timed run)
    samples.append(state['t'])
    retopo(HC, bV, 3, boundary_filter=lambda v: v in walls, periodic_axes=[0],
           domain_bounds=BOUNDS, edge_area_source=methods.edge_area_source)
    # the last step is cut to land on t_end: not part of the minimum
    dts = np.diff([0.0] + steps)
    dts = dts[:-1] if len(dts) > 1 else dts
    n_steps = len(steps)
    st = stats[:-1] if len(stats) > 1 else stats   # the meshes the force saw
    out: dict[str, Any] = dict(
        level=level, h=h, mesh=mesh, flux=flux, motion=motion, U=U,
        n_vertices=n0, n_vertices_end=len(list(HC.V)), t_end=steps[-1],
        n_steps=n_steps, dt_cap=dt_cap,
        dt_min_nu_h2=float(dts.min() * NU / h ** 2),
        dt_mean_nu_h2=float(steps[-1] / n_steps * NU / h ** 2),
        # scores over t > 0 (at t = 0 the nodal values are exact)
        E_max=max(r['E'] for r in rows[1:]), E_end=rows[-1]['E'],
        E_nodal_max=max(r['E_nodal'] for r in rows[1:]),
        E_nodal_end=rows[-1]['E_nodal'],
        E_interp_max=max(r['E_interp'] for r in rows[1:]),
        E_interp_end=rows[-1]['E_interp'],
        cross_max=max(r['cross'] for r in rows),
        dual_volume_dev=abs(sum(v.dual_vol for v in HC.V) - 1.0),
        dt_crit_nu_h2_min=min(s['dt_crit_nu_h2'] for s in stab),
        lam_min_min=min(s['lam_min'] for s in stab),
        n_meshes=len(st),
        meshes_with_flat=sum(s['n_flat'] > 0 for s in st),
        flat_max=max(s['n_flat'] for s in st),
        meshes_with_thin=sum(s['n_thin'] > 0 for s in st),
        thin_max=max(s['n_thin'] for s in st),
        q_min=min(s['q_min'] for s in st),
        meshes_with_neg_voronoi=sum(s['neg_voronoi'] > 0 for s in st),
        neg_voronoi_max=max(s['neg_voronoi'] for s in st),
        min_rel_voronoi=min(s['min_rel_voronoi'] for s in st),
        neg_cotangent_mean=float(np.mean([s['neg_cotangent'] for s in st])),
        n_weights_mean=float(np.mean([s['n_weights'] for s in st])),
        wall_s=wall_s, force_s=cost['force'], retopo_s=cost['retopo'],
        stats_s=cost['stats'], s_per_step=wall_s / n_steps,
        force_s_per_step=cost['force'] / n_steps,
        retopo_s_per_step=cost['retopo'] / n_steps)
    # time step bound, position update, callback
    out['other_s'] = wall_s - cost['force'] - cost['retopo'] - cost['stats']
    record_methods(os.path.join(out_dir, 'methods.json'), methods, HC,
                   extra=dict(level=level, h=h, mesh=mesh, motion=motion,
                              U=U, nu=NU, rho=RHO, jitter=JITTER, seed=SEED,
                              t_end=t_end, n_steps=n_steps, dt_cap=dt_cap,
                              dt_min=float(dts.min()),
                              error_norm='interpolant_l2_error of the nodal '
                                         'u_x, 3D degree-5 rule, seam '
                                         'unwrapped; max over samples'))
    out['series'] = rows
    out['stats'] = stats
    out['stability'] = stab
    return out


def _job(args: tuple) -> dict[str, Any]:
    return run(*args)


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


STYLE = {'two_point': ('tab:orange', 'o', 'two-point, barycentric faces'),
         'cotangent': ('tab:blue', 's', 'cotangent / P1'),
         'voronoi': ('tab:purple', 'D', 'two-point, Voronoi faces')}
MESH_LS = {'regular': '-', 'jittered': '--'}


def figure(runs: list[dict], name: str, motion: str = 'moving') -> None:
    """Field error, nodal error and critical step against h, one line per
    flux and initial mesh (solid regular, dashed jittered)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rr = [r for r in runs if r['motion'] == motion]
    if not rr:
        return
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for flux, (c, mk, _lab) in STYLE.items():
        for mesh, ls in MESH_LS.items():
            s = sorted((r for r in rr if r['flux'] == flux
                        and r['mesh'] == mesh), key=lambda r: float(r['h']))
            if not s:
                continue
            h = [float(r['h']) for r in s]
            axes[0].loglog(h, [float(r['E_max']) for r in s], color=c, ls=ls,
                           marker=mk, ms=4)
            axes[1].loglog(h, [float(r['E_nodal_max']) for r in s], color=c,
                           ls=ls, marker=mk, ms=4)
            axes[2].loglog(h, [float(r['dt_crit_nu_h2_min']) for r in s],
                           color=c, ls=ls, marker=mk, ms=4)
    s = sorted((r for r in rr if r['flux'] == 'voronoi'
                and r['mesh'] == 'regular'), key=lambda r: float(r['h']))
    if s:
        h = np.array([float(r['h']) for r in s])
        axes[0].loglog(h, [float(r['E_interp_max']) for r in s], color='k',
                       ls=':', lw=1.0)
        for ax, key in ((axes[0], 'E_max'), (axes[1], 'E_nodal_max')):
            y0 = float(s[0][key])
            ax.loglog(h, 0.5 * y0 * (h / h[0]) ** 2, color='gray', lw=0.8,
                      ls=(0, (1, 1)))
    axes[0].set_title(r'field error $\max_t E$', fontsize=8)
    axes[1].set_title(r'nodal error $\max_t E_\mathrm{nodal}$', fontsize=8)
    axes[2].set_title(r'critical step, smallest of 5 meshes', fontsize=8)
    axes[2].set_ylabel(r'$\Delta t_\mathrm{crit}\,\nu/h^2$')
    axes[0].set_ylabel(r'$L^2$ error / $U$')
    for ax in axes:
        ax.set_xlabel('mesh spacing $h$')
    handles = [Line2D([], [], color=c, marker=mk, ms=4, label=lab)
               for c, mk, lab in STYLE.values()]
    handles += [Line2D([], [], color='gray', ls=ls, label=f'{mesh} start')
                for mesh, ls in MESH_LS.items()]
    handles += [Line2D([], [], color='k', ls=':', label='exact nodal values'),
                Line2D([], [], color='gray', ls=(0, (1, 1)), label=r'$h^2$')]
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=6.5,
               frameon=False)
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}_{motion}.{ext}'), dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--levels', type=int, nargs='+', default=[4, 6, 8, 12],
                   help='cells per unit length n (h = 1 / n)')
    p.add_argument('--meshes', nargs='+', default=['regular', 'jittered'],
                   choices=['regular', 'jittered'])
    p.add_argument('--fluxes', nargs='+', default=list(FLUXES),
                   choices=list(FLUXES))
    p.add_argument('--motions', nargs='+', default=['moving'],
                   choices=['moving', 'rest'])
    p.add_argument('--t-end', type=float, default=T_END,
                   help=f'end time (default 1 / lam = {T_END:.4g})')
    p.add_argument('--workers', type=int, default=6, help='at most 8')
    p.add_argument('--tag', default='')
    p.add_argument('--history', type=int, default=None, metavar='N',
                   help='snapshots of the moving Voronoi run, regular mesh, '
                        'level N')
    p.add_argument('--plot-only', action='store_true',
                   help='redraw the figure from the stored runs.csv')
    p.add_argument('--no-fig', action='store_true')
    a = p.parse_args(argv)
    name = 'shear_wave_3D' + a.tag
    out = os.path.join(RESULTS, name)
    if a.plot_only:
        with open(os.path.join(out, 'runs.csv')) as fh:
            runs = list(csv.DictReader(fh))
        for motion in a.motions:
            figure(runs, name, motion)
        return runs
    os.makedirs(out, exist_ok=False)          # results are never overwritten
    jobs = [(n, mesh, flux, motion,
             os.path.join(out, f'{motion}_{mesh}_n{n}_{flux}'), a.t_end,
             a.history == n and flux == 'voronoi' and mesh == 'regular'
             and motion == 'moving')
            for n in sorted(a.levels, reverse=True)
            for flux in ('cotangent', 'two_point', 'voronoi')
            if flux in a.fluxes
            for mesh in a.meshes for motion in a.motions]
    with ProcessPoolExecutor(max(1, min(a.workers, 8, len(jobs)))) as ex:
        results = list(ex.map(_job, jobs))
    keys = ('level', 'mesh', 'flux', 'motion')
    series = [dict({k: r[k] for k in keys}, **row)
              for r in results for row in r['series']]
    stats = [dict({k: r[k] for k in keys}, **row)
             for r in results for row in r['stats']]
    stab = [dict({k: r[k] for k in keys}, **row)
            for r in results for row in r['stability']]
    runs = [{k: v for k, v in r.items()
             if k not in ('series', 'stats', 'stability')} for r in results]
    runs.sort(key=lambda r: (r['motion'], r['mesh'], r['flux'], r['level']))
    _write_csv(os.path.join(out, 'runs.csv'), runs)
    _write_csv(os.path.join(out, 'series.csv'), series)
    _write_csv(os.path.join(out, 'mesh_stats.csv'), stats)
    _write_csv(os.path.join(out, 'stability.csv'), stab)
    with open(os.path.join(out, 'command.json'), 'x') as fh:
        json.dump(dict(argv=sys.argv, created=time.strftime('%Y-%m-%d %H:%M'),
                       nu=NU, rho=RHO, U=U_MOVING, jitter=JITTER, seed=SEED,
                       t_end=a.t_end, c_dt=C_DT), fh, indent=1)
    for r in runs:
        print({k: (f'{v:.4g}' if isinstance(v, float) else v)
               for k, v in r.items()})
    if not a.no_fig:
        for motion in a.motions:
            figure(runs, name, motion)
    return runs


if __name__ == '__main__':
    main()
