"""Decay of a 3D shear mode: solution error of three viscous fluxes.

    du/dt = nu Lap(u),   u = U (sin(pi y) sin(pi z) exp(-lam t), 0, 0),
    lam = 2 nu pi^2,     unit box, exact velocity on every hull vertex, p = 0.

The field is divergence-free, so the diffusion form of the viscous force
is the whole Navier-Stokes force.  Three arms of the preset
``PRESETS['viscous_decay_3D']`` on the same mesh:

    voronoi    viscous_flux='two_point_voronoi'   (preset)
    cotangent  viscous_flux='simplex_gradient'
    two_point  viscous_flux='two_point'           (barycentric faces, exact
                                                   by edge_area_source)

Mesh: tensor grid of n^3 cells (h = 1 / n), interior vertices moved by a
uniform random offset of at most 25 % of h per coordinate (seed 42), the
integrators' Delaunay retopology every step.  Velocity scale U = 1e-9:
the vertices move by less than 1e-8 h, the mesh stays a jittered Delaunay
mesh at rest (the 'rest' arm of cases_dynamic/shear_verification).  The
problem is linear, errors are divided by U.

Error, nodal values against the exact field, integrated:

    E(t)       = ( int_Omega (u_h - u_x(t))^2 dV / |Omega| )^(1/2) / U
    E_nodal(t) = ( int_Omega (sum_k e_k phi_k)^2 dV / |Omega| )^(1/2),
    e_k        = u_k / U - u_x(x_k, t)

u_h = sum_k u_k phi_k the piecewise-linear interpolant of the nodal x
velocity on the current tetrahedra; both integrals by
``ddgclib.analytical.interpolant_l2_error`` (3D rule of degree 5).  E
contains the interpolation error of the field (its floor ``E_interp``,
the same norm for exact nodal values, is recorded); E_nodal is the error
of the scheme alone.  Scores at t_end = 1 / lam.

Analysis of each arm on the set-up mesh: K is its stiffness
(F_i = -sum_j K_ij u_j, read from the solver's force with unit probes),
M = diag(m_i).

- Stability: forward Euler in the velocity is stable for
  dt <= dt_crit = 2 / lambda_max(M^-1 K) if lambda_min >= 0.
- Semi-discrete solution: M du_I/dt = -K_II u_I - K_IB u_B(t) with the
  exact hull values u_B, integrated exactly in time (expm_multiply).  Its
  error (``*_semi``) is the spatial error of the arm alone; the solver run
  differs from it by the time error.

Solver runs: symplectic Euler of the solver, each arm at its own step
dt = min(C_DT h^2 / nu, 0.5 dt_crit), skipped when more than --max-steps
steps would be needed.

    python cases_dynamic/viscous_decay_3D/viscous_decay_3D.py
    python cases_dynamic/viscous_decay_3D/viscous_decay_3D.py --levels 4 6 --run-levels 4 --tag _quick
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
U_REST = 1e-9           # velocity scale (vertices stay at rest)
JITTER = 0.25           # interior offset, fraction of h per coordinate
SEED = 42
LAM = 2.0 * NU * np.pi ** 2
T_END = 1.0 / LAM       # one e-fold
C_DT = 0.02             # largest step, in h^2 / nu
ARMS = {'voronoi': 'two_point_voronoi', 'cotangent': 'simplex_gradient',
        'two_point': 'two_point'}


def methods_of(arm: str) -> SolverMethods:
    return PRESETS['viscous_decay_3D'].replace(viscous_flux=ARMS[arm])


def exact(X: np.ndarray, t: float) -> np.ndarray:
    """u_x / U at the points X (N, 3)."""
    return np.sin(np.pi * X[:, 1]) * np.sin(np.pi * X[:, 2]) * np.exp(-LAM * t)


def build_box(n: int, methods: SolverMethods):
    """Jittered n^3 grid of the unit box, connected by the integrators'
    retopology (Delaunay, duals, exact faces); hull = bV; m_i = rho V_i."""
    from hyperct import Complex
    from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
    from ddgclib.initial_conditions import DualVolumeMass
    rng = np.random.default_rng(SEED)
    g = np.linspace(0.0, 1.0, n + 1)
    X = np.array([(x, y, z) for x in g for y in g for z in g])
    inner = np.all((X > 1e-12) & (X < 1.0 - 1e-12), axis=1)
    X[inner] += rng.uniform(-JITTER / n, JITTER / n, size=(inner.sum(), 3))
    HC = Complex(3, domain=[(0.0, 1.0)] * 3)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(3)
        v.p = 0.0
    bV = {v for v in HC.V
          if np.any(np.abs(v.x_a) < 1e-12) or np.any(np.abs(v.x_a - 1) < 1e-12)}
    _retopologize(HC, bV, 3, edge_area_source=methods.edge_area_source)
    DualVolumeMass(rho=RHO).apply(HC, bV)
    return HC, bV


def stiffness(HC, free: list, hull: list, dudt_fn):
    """``(K_II, K_IB, m)`` from unit probes of the force:
    ``K_ij = -m_i a_i(u = e_j)`` (x component), I free, B hull."""
    import scipy.sparse as sp
    for w in HC.V:
        w.u = np.zeros(3)
    index = {id(v): (0, k) for k, v in enumerate(free)}
    index.update({id(v): (1, k) for k, v in enumerate(hull)})
    m = np.array([float(v.m) for v in free])
    data: list[tuple[list, list, list]] = [([], [], []), ([], [], [])]
    for i, v in enumerate(free):
        for w in [v, *v.nn]:
            blk, j = index[id(w)]
            w.u[0] = 1.0
            r, c, val = data[blk]
            r.append(i)
            c.append(j)
            val.append(-m[i] * float(dudt_fn(v)[0]))
            w.u[0] = 0.0
    K_II = sp.csr_matrix((data[0][2], (data[0][0], data[0][1])),
                         shape=(len(free), len(free)))
    K_IB = sp.csr_matrix((data[1][2], (data[1][0], data[1][1])),
                         shape=(len(free), len(hull)))
    return K_II, K_IB, m


def _errors(HC, free, u_free: np.ndarray, t: float) -> dict[str, float]:
    """E, E_nodal, E_interp of the nodal values u_free / U on the free
    vertices and the exact values on the hull."""
    val = {id(v): u for v, u in zip(free, u_free)}

    def ex(v) -> float:
        return float(exact(v.x_a[None, :], t)[0])

    f = lambda X: exact(X, t)                                    # noqa: E731
    return dict(
        E=interpolant_l2_error(HC, f, lambda v: val.get(id(v), ex(v)), dim=3),
        E_nodal=interpolant_l2_error(
            HC, lambda X: np.zeros(len(X)),
            lambda v: val[id(v)] - ex(v) if id(v) in val else 0.0, dim=3),
        E_interp=interpolant_l2_error(HC, f, ex, dim=3))


def analysis(level: int, arm: str) -> dict[str, Any]:
    """Stability, semi-discrete error and cost of one arm on the set-up
    mesh of one level."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh, expm_multiply
    from ddgclib.operators.stress import stress_force
    from ddgclib.operators.time_step import simplex_viscous_dt
    warnings.simplefilter('ignore')
    t0 = time.perf_counter()
    methods = methods_of(arm)
    HC, bV = build_box(level, methods)
    free = [v for v in HC.V if v not in bV]
    hull = [v for v in HC.V if v in bV]
    mu = RHO * NU
    K, K_IB, m = stiffness(HC, free, hull, methods.dudt_fn(HC, mu=mu))
    asym = float(abs(K - K.T).max() / abs(K).max())
    D = sp.diags(1.0 / np.sqrt(m))
    S = D @ (0.5 * (K + K.T)) @ D
    lam_max = float(eigsh(S, k=1, which='LA', return_eigenvectors=False,
                          tol=1e-8)[0])
    lam_min = float(eigsh(S, k=1, which='SA', return_eigenvectors=False,
                          tol=1e-6, maxiter=20000)[0])
    # semi-discrete solution, exact in time: z = (u_I, s), s = exp(-lam t)
    X_I = np.array([v.x_a for v in free])
    X_B = np.array([v.x_a for v in hull])
    Minv = sp.diags(1.0 / m)
    forcing = -(Minv @ (K_IB @ exact(X_B, 0.0)))
    A = sp.bmat([[-(Minv @ K), sp.csr_matrix(forcing[:, None])],
                 [None, sp.csr_matrix(np.array([[-LAM]]))]]).tocsr()
    z = expm_multiply(A * T_END, np.append(exact(X_I, 0.0), 1.0))
    semi = _errors(HC, free, z[:-1], T_END)
    # cost of one force evaluation, every free vertex, random velocity
    rng = np.random.default_rng(0)
    for w in HC.V:
        w.u = rng.normal(size=3)
    t1 = time.perf_counter()
    for v in free:
        stress_force(v, dim=3, mu=mu, HC=HC, viscous_flux=ARMS[arm])
    cost = (time.perf_counter() - t1) / len(free)
    h = 1.0 / level
    Kc = K.tocoo()
    off = Kc.row != Kc.col
    out = dict(level=level, arm=arm, h=h, n_vertices=len(list(HC.V)),
               n_free=len(free), lam_max=lam_max, lam_min=lam_min,
               K_asymmetry=asym, dt_crit=2.0 / lam_max,
               dt_crit_nu_h2=2.0 / lam_max * NU / h ** 2,
               us_per_vertex=1e6 * cost,
               # edges between free vertices with a negative weight
               # (K_ij = -mu w_ij > 0), counted once per direction
               n_negative_weights=int(np.sum(
                   Kc.data[off] > 1e-12 * np.abs(Kc.data).max())),
               n_edges_free=int(off.sum()),
               E_semi=semi['E'], E_nodal_semi=semi['E_nodal'],
               E_interp=semi['E_interp'])
    if arm != 'two_point':
        # the step bound of SolverMethods(viscous_dt_factor=c) with c = 1
        dt_b = simplex_viscous_dt(HC, free, 3, mu, c_visc=1.0,
                                  viscous_flux=ARMS[arm])
        out['dt_bound_c1'] = dt_b
        out['dt_bound_c1_over_dt_crit'] = dt_b / out['dt_crit']
    out['wall_s'] = time.perf_counter() - t0
    return out


def run(level: int, arm: str, dt: float, out_dir: str, n_samples: int = 20,
        history: bool = False) -> dict[str, Any]:
    """One run of the solver; writes ``methods.json`` to *out_dir*."""
    warnings.simplefilter('ignore')
    methods = methods_of(arm)
    HC, bV = build_box(level, methods)
    for v in HC.V:
        v.u = np.array([U_REST * exact(v.x_a[None, :], 0.0)[0], 0.0, 0.0])
    mu = RHO * NU
    n_steps = int(np.ceil(T_END / dt - 1e-9))
    dt = T_END / n_steps
    every = max(1, n_steps // n_samples)
    rows: list[dict[str, float]] = []
    hist = None
    if history:
        from ddgclib.data import StateHistory
        hist = StateHistory(fields=['u'], record_every=every,
                            save_dir=os.path.join(out_dir, 'snapshots'))
        hist.callback(0, 0.0, HC, bV)

    def cb(step, t, HC_, bV_=None, _diagnostics=None):
        for v in HC_.V:
            if v in bV_:                       # Dirichlet: exact hull values
                v.u = np.array([U_REST * exact(v.x_a[None, :], t)[0], 0.0, 0.0])
        if hist is not None:
            hist.callback(step, t, HC_, bV_)
        if (step + 1) % every == 0 or step + 1 == n_steps:
            free = [v for v in HC_.V if v not in bV_]
            row = dict(t=t, **_errors(HC_, free,
                                      [v.u[0] / U_REST for v in free], t))
            row['cross'] = interpolant_l2_error(
                HC_, lambda X: np.zeros(len(X)),
                lambda v: float(np.linalg.norm(v.u[1:])) / U_REST, dim=3)
            rows.append(row)

    t0 = time.perf_counter()
    methods.integrate(HC, bV, methods.dudt_fn(HC, mu=mu), dt=dt,
                      n_steps=n_steps, callback=cb)
    wall = time.perf_counter() - t0
    out = dict(level=level, arm=arm, h=1.0 / level, dt=dt,
               dt_nu_h2=dt * NU * level ** 2, n_steps=n_steps,
               n_vertices=len(list(HC.V)), t_end=rows[-1]['t'],
               E_end=rows[-1]['E'], E_max=max(r['E'] for r in rows),
               E_interp_end=rows[-1]['E_interp'],
               E_nodal_end=rows[-1]['E_nodal'],
               E_nodal_max=max(r['E_nodal'] for r in rows),
               cross_max=max(r['cross'] for r in rows),
               s_per_step=wall / n_steps)
    record_methods(os.path.join(out_dir, 'methods.json'), methods, HC,
                   extra=dict(level=level, h=1.0 / level, nu=NU, rho=RHO,
                              U=U_REST, jitter=JITTER, seed=SEED, dt=dt,
                              n_steps=n_steps, t_end=T_END,
                              error_norm='interpolant_l2_error of the nodal '
                                         'u_x, 3D degree-5 rule'))
    out['series'] = rows
    return out


def _analysis_job(args: tuple) -> dict[str, Any]:
    return analysis(*args)


def _run_job(args: tuple) -> dict[str, Any]:
    return run(*args)


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


STYLE = {'two_point': ('tab:orange', '-', 'o',
                       'two-point, barycentric faces (default)'),
         'cotangent': ('tab:blue', '--', 's', 'cotangent / P1'),
         'voronoi': ('tab:purple', '-.', 'D', 'two-point, Voronoi faces')}


def figure(runs: list[dict], ana: list[dict], name: str) -> None:
    """Nodal error and field error at t_end against h per arm (lines:
    semi-discrete, hollow markers: solver runs), dt_crit nu / h^2."""
    sys.path.insert(0, os.path.join(_ROOT, 'benchmarks', 'fig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plot_styles import apply_style
    apply_style()
    fig, (a1, a3, a2) = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for arm, (c, ls, mk, _lab) in STYLE.items():
        s = sorted((x for x in ana if x['arm'] == arm), key=lambda x: x['h'])
        r = sorted((x for x in runs if x['arm'] == arm), key=lambda x: x['h'])
        if s:
            h = [x['h'] for x in s]
            a1.loglog(h, [x['E_nodal_semi'] for x in s], color=c, ls=ls,
                      marker=mk, ms=4)
            a3.loglog(h, [x['E_semi'] for x in s], color=c, ls=ls, marker=mk,
                      ms=4)
            a2.semilogx(h, [x['dt_crit_nu_h2'] for x in s], color=c, ls=ls,
                        marker=mk, ms=4)
        if r:
            a1.loglog([x['h'] for x in r], [x['E_nodal_end'] for x in r],
                      ls='none', marker=mk, ms=8, markerfacecolor='none',
                      color=c)
            a3.loglog([x['h'] for x in r], [x['E_end'] for x in r],
                      ls='none', marker=mk, ms=8, markerfacecolor='none',
                      color=c)
    s = sorted((x for x in ana if x['arm'] == 'voronoi'), key=lambda x: x['h'])
    if s:
        h = np.array([s[0]['h'], s[-1]['h']])
        a3.loglog([x['h'] for x in s], [x['E_interp'] for x in s],
                  color='black', ls=':', lw=1.0)
        for ax, key in ((a1, 'E_nodal_semi'), (a3, 'E_semi')):
            y = 0.5 * s[-1][key] * (h / h[-1]) ** 2
            ax.loglog(h, y, color='gray', lw=0.8, ls=(0, (1, 1)))
            ax.text(h[0], y[0], r'  $h^2$', fontsize=7, color='gray',
                    va='top', ha='left')
    a1.set_title(r'nodal error $E_\mathrm{nodal}$', fontsize=8)
    a3.set_title(r'field error $E$', fontsize=8)
    a2.set_title('explicit stability', fontsize=8)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    for ax in (a1, a3, a2):
        ax.set_xlabel('mesh spacing $h$')
        ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2]))
        ax.set_xticklabels(['0.05', '0.1', '0.2'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    a1.set_ylabel(r'$L^2$ error / $U$ at $t_\mathrm{end}$')
    a2.set_ylabel(r'$\Delta t_\mathrm{crit}\,\nu / h^2$')
    a2.set_ylim(bottom=0.0)
    handles = [Line2D([], [], color=c, ls=ls, marker=mk, ms=4, label=lab)
               for c, ls, mk, lab in STYLE.values()]
    handles += [Line2D([], [], color='gray', ls='none', marker='o', ms=8,
                       markerfacecolor='none', label='solver run'),
                Line2D([], [], color='black', ls=':', lw=1.0,
                       label='exact nodal values')]
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=6.5,
               frameon=False)
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--levels', type=int, nargs='+', default=[4, 6, 8, 12, 16],
                   help='cells per side n (h = 1 / n) of the analysis')
    p.add_argument('--run-levels', type=int, nargs='+', default=[4, 6, 8, 12],
                   help='levels of the solver runs')
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    p.add_argument('--max-steps', type=int, default=3000,
                   help='skip a solver run that needs more steps')
    p.add_argument('--workers', type=int, default=6, help='at most 8')
    p.add_argument('--tag', default='')
    p.add_argument('--history', type=int, default=None, metavar='N',
                   help='record snapshots of the voronoi arm at level N')
    p.add_argument('--plot-only', action='store_true',
                   help='redraw the figure from the stored CSV files')
    a = p.parse_args(argv)
    out = os.path.join(RESULTS, 'viscous_decay_3D' + a.tag)
    if a.plot_only:
        def read(name: str) -> list[dict]:
            with open(os.path.join(out, name)) as fh:
                return [{k: (v if k == 'arm' or v == '' else float(v))
                         for k, v in r.items()} for r in csv.DictReader(fh)]
        runs = read('runs.csv')
        figure(runs, read('analysis.csv'), 'viscous_decay_3D' + a.tag)
        return runs
    os.makedirs(out, exist_ok=False)          # results are never overwritten
    workers = max(1, min(a.workers, 8))
    with ProcessPoolExecutor(workers) as ex:
        ana = list(ex.map(_analysis_job,
                          [(n, arm) for n in sorted(a.levels, reverse=True)
                           for arm in a.arms]))
        jobs, skipped = [], []
        for n in sorted(a.run_levels, reverse=True):
            for arm in a.arms:
                s = next(x for x in ana if x['level'] == n and x['arm'] == arm)
                dt = min(C_DT / (n * n * NU), 0.5 * s['dt_crit'])
                if T_END / dt > a.max_steps:
                    skipped.append(dict(level=n, arm=arm, dt=dt,
                                        n_steps=int(np.ceil(T_END / dt))))
                    continue
                jobs.append((n, arm, dt, os.path.join(out, f'n{n}_{arm}'), 20,
                             a.history == n and arm == 'voronoi'))
        runs = list(ex.map(_run_job, jobs))
    series = [dict(level=r['level'], arm=r['arm'], **row)
              for r in runs for row in r['series']]
    runs = [{k: v for k, v in r.items() if k != 'series'} for r in runs]
    runs.sort(key=lambda r: (r['arm'], r['level']))
    ana.sort(key=lambda r: (r['arm'], r['level']))
    _write_csv(os.path.join(out, 'runs.csv'), runs)
    _write_csv(os.path.join(out, 'series.csv'), series)
    _write_csv(os.path.join(out, 'analysis.csv'), ana)
    with open(os.path.join(out, 'command.json'), 'x') as fh:
        json.dump(dict(argv=sys.argv, created=time.strftime('%Y-%m-%d %H:%M'),
                       nu=NU, rho=RHO, U=U_REST, jitter=JITTER, seed=SEED,
                       t_end=T_END, c_dt=C_DT, skipped_runs=skipped), fh,
                  indent=1)
    for r in runs + ana:
        print({k: (f'{v:.4g}' if isinstance(v, float) else v)
               for k, v in r.items()})
    print('skipped solver runs (step limit):', skipped)
    figure(runs, ana, 'viscous_decay_3D' + a.tag)
    return runs


if __name__ == '__main__':
    main()
