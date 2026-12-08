"""Shared harness of the three unidirectional shear flows (2026-12-07).

Plane channel 0 <= y <= H between two walls, periodic in x with period L,
velocity u = (u(y, t), 0), kinematic viscosity nu.  Navier-Stokes reduces
exactly to

    du/dt = nu d2u/dy2 ,   p = const,

so the viscous flux is the only force and no equation of state is needed.
The mesh moves with the fluid: every free vertex is advanced with its
velocity and the periodic Delaunay triangulation is rebuilt every step
(``connectivity='periodic'``).  The walls are the frozen set; their
velocity is the boundary condition, set to its exact value at the end of
every step.

Arms: 'moving' runs at the velocity scale U of the case; 'rest' at
U = 1e-9.  The problem is linear in U, so the relative error is the same
and the vertices stay where they are (they move by at most 1e-8 h).

Error (nodal vertex values, exact integrated reference):

    E(t) = ( int_Omega (u_h - u_exact(y, t))^2 dV / |Omega| )^(1/2) / U,
    u_h  = sum_k u_k phi_k ,

u_k the nodal x velocity of vertex k (walls included, they carry the
exact boundary value), phi_k its hat function on the current simplices
and Omega the channel.  The integral is
``ddgclib.analytical.interpolant_l2_error``: a degree-5 rule on the six
barycentric sub-triangles of every simplex, the seam simplices unwrapped.
The score of a run is the largest E over 50 sample times
(t >= t_err_min).  Recorded beside it, ``l2_cell``: the nodal values
against the exact cell averages, ( sum_i V_i (u_i - <u>_i)^2 / sum_i V_i
)^(1/2) / U over the free vertices with <u>_i = (1 / V_i) int_{V_i}
u_exact dV on the barycentric dual cells
(``integrated_l2_norm(..., polygon_method='simplex')``).  It contains the
mismatch grad(u) . (c_i - x_i) between a nodal value and a cell average,
first order in h wherever the cell centroid c_i is off the vertex (0.078 h
on the builder mesh), so it is not the convergence measure.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ddgclib.analytical import (  # noqa: E402
    dual_cell_integrals, integrated_l2_norm, interpolant_l2_error,
)
from ddgclib.geometry.domains import periodic_rectangle  # noqa: E402
from ddgclib.geometry.periodic import retopologize_periodic  # noqa: E402
from ddgclib.initial_conditions import DualVolumeMass  # noqa: E402
from ddgclib.methods import PRESETS, SolverMethods, record_methods  # noqa: E402

CASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS = os.path.join(CASE_DIR, 'results')
FIG = os.path.join(CASE_DIR, 'fig')

NU = 0.01        # kinematic viscosity
RHO = 1.0        # density (mu = RHO * NU)
H = 1.0          # channel height
L = 1.0          # period in x
U_REST = 1e-9    # velocity scale of the 'rest' arm
DT_CAP = 0.1     # largest step, in h^2 / nu (the bound of the preset decides)


@dataclass(frozen=True)
class ShearCase:
    """One shear flow.  *exact(y, t)* and *wall(y, t)* are u_x for U = 1,
    vectorized in y."""
    name: str                      # preset name, results folder
    U: float                       # velocity scale of the 'moving' arm
    t_end: float
    exact: Callable[[np.ndarray, float], np.ndarray]
    wall: Callable[[np.ndarray, float], np.ndarray]
    init_from_exact: bool          # else the fluid starts at rest
    t_err_min: float = 0.0         # the score runs over t >= t_err_min


def build_channel(refinement: int):
    """Builder mesh of the channel, h = H / 2**refinement, rebuilt by the
    periodic Delaunay path; walls (y = 0, H) are bV; masses rho V_i."""
    res = periodic_rectangle(L=L, h=H, refinement=refinement,
                             periodic_axes=[0])
    HC, bV = res.HC, res.bV
    bounds = res.metadata['domain_bounds']
    for v in HC.V:
        v.u = np.zeros(2)
        v.p = 0.0
    retopologize_periodic(HC, bV, 2, [0], bounds)
    walls = {v for v in HC.V
             if abs(v.x_a[1]) < 1e-12 or abs(v.x_a[1] - H) < 1e-12}
    bV.clear()
    bV.update(walls)
    DualVolumeMass(rho=RHO).apply(HC, bV)
    return HC, bV, bounds


def _error(HC, f: Callable[[np.ndarray], np.ndarray], component: int) -> float:
    """Nodal L2 error of a velocity component (module docstring)."""
    return interpolant_l2_error(HC, f, lambda v: float(v.u[component]))


def _error_cell(HC, free, f: Callable[[np.ndarray], np.ndarray]) -> float:
    """Nodal values against exact cell averages (``l2_cell``)."""
    return integrated_l2_norm(HC, free, f, dim=2, polygon_method='simplex',
                              value=lambda v: float(v.u[0]))


def run(case: ShearCase, refinement: int, arm: str, *,
        methods: SolverMethods | None = None, t_end: float | None = None,
        n_samples: int = 50, out_dir: str | None = None,
        history: bool = False) -> dict[str, Any]:
    """One run; writes ``methods.json`` (and snapshots) to *out_dir*."""
    methods = PRESETS[case.name] if methods is None else methods
    U = case.U if arm == 'moving' else U_REST
    t_end = case.t_end if t_end is None else t_end
    HC, bV, bounds = build_channel(refinement)
    walls = frozenset(bV)
    n0 = len(list(HC.V))
    for v in HC.V:
        y = np.array([v.x_a[1]])
        if v in walls:
            v.u = np.array([U * case.wall(y, 0.0)[0], 0.0])
        elif case.init_from_exact:
            v.u = np.array([U * case.exact(y, 0.0)[0], 0.0])
    h = H / 2 ** refinement
    mu = RHO * NU
    t_samples = list(np.linspace(t_end / n_samples, t_end, n_samples))
    rows: list[dict[str, Any]] = []
    steps: list[float] = []
    hist = None
    if history and out_dir is not None:
        from ddgclib.data import StateHistory
        hist = StateHistory(fields=['u'], record_every_t=t_end / n_samples,
                            save_dir=os.path.join(out_dir, 'snapshots'))
        hist.callback(0, 0.0, HC, bV)

    def sample(t: float) -> dict[str, float]:
        free = [v for v in HC.V if v not in walls]
        f = lambda X: U * case.exact(X[:, 1], t)        # noqa: E731
        row = dict(t=t, l2=_error(HC, f, 0) / U,
                   l2_cell=_error_cell(HC, free, f) / U,
                   # the floor of this norm: the exact solution's own
                   # nodal interpolant on the current mesh
                   l2_interp=interpolant_l2_error(
                       HC, f, lambda v: U * case.exact(
                           np.array([v.x_a[1]]), t)[0]) / U,
                   cross=_error(HC, lambda X: np.zeros(len(X)), 1) / U)
        if case.name == 'shear_wave_2D':
            # amplitude of sin(pi y / H): a = sum u_i S_i / sum S_i^2 / V_i,
            # S_i the cell integral of the mode (exact for u_i = a S_i / V_i)
            S = dual_cell_integrals(HC, lambda X: np.sin(np.pi * X[:, 1] / H))
            row['amp'] = (sum(v.u[0] * S[v] for v in free)
                          / sum(S[v] ** 2 / v.dual_vol for v in free) / U)
        row['dual_volume'] = sum(v.dual_vol for v in HC.V)
        return row

    def cb(step, t, HC_, bV_=None, diagnostics=None):
        steps.append(t)
        for v in walls:
            v.u = np.array([U * case.wall(np.array([v.x_a[1]]), t)[0], 0.0])
        if hist is not None:
            hist.callback(step, t, HC_, bV_)
        if t_samples and t >= t_samples[0] * (1.0 - 1e-12):
            while t_samples and t >= t_samples[0] * (1.0 - 1e-12):
                t_samples.pop(0)
            rows.append(sample(t))

    t0 = time.perf_counter()
    dt_cap = DT_CAP * h * h / NU
    methods.integrate(HC, bV, methods.dudt_fn(HC, mu=mu), dt=dt_cap,
                      t_end=t_end, mu=mu, callback=cb,
                      boundary_filter=lambda v: v in walls,
                      domain_bounds=bounds)
    wall_s = time.perf_counter() - t0
    dts = np.diff([0.0] + steps)
    scored = [r['l2'] for r in rows if r['t'] >= case.t_err_min - 1e-12]
    out: dict[str, Any] = dict(
        case=case.name, arm=arm, refinement=refinement, h=h, U=U,
        n_vertices=n0, n_vertices_end=len(list(HC.V)), t_end=steps[-1],
        n_steps=len(steps), dt_min=float(dts[:-1].min() if len(dts) > 1
                                         else dts[0]),
        dt_mean=float(t_end / len(steps)), dt_cap=dt_cap,
        dt_min_nu_h2=float((dts[:-1].min() if len(dts) > 1 else dts[0])
                           * NU / h ** 2),
        l2_max=max(scored), l2_end=rows[-1]['l2'],
        l2_cell_max=max(r['l2_cell'] for r in rows
                        if r['t'] >= case.t_err_min - 1e-12),
        l2_interp_max=max(r['l2_interp'] for r in rows
                          if r['t'] >= case.t_err_min - 1e-12),
        cross_max=max(r['cross'] for r in rows),
        dual_volume_dev=max(abs(r['dual_volume'] - L * H) for r in rows),
        wall_s=round(wall_s, 1))
    if case.name == 'shear_wave_2D':
        t = np.array([r['t'] for r in rows])
        a = np.array([r['amp'] for r in rows])
        out['decay_rate'] = float(-np.polyfit(t, np.log(a), 1)[0])
        out['decay_rate_exact'] = NU * (np.pi / H) ** 2
    if out_dir is not None:
        record_methods(os.path.join(out_dir, 'methods.json'), methods, HC,
                       extra=dict(arm=arm, refinement=refinement, U=U, nu=NU,
                                  rho=RHO, H=H, L=L, t_end=t_end,
                                  n_steps=len(steps), dt_cap=dt_cap,
                                  dt_min=out['dt_min'],
                                  dt_mean=out['dt_mean'],
                                  error_norm='interpolant_l2_error of the '
                                             'nodal u_x, max over samples'))
    if hist is not None:
        try:
            from ddgclib.visualization import dynamic_plot_fluid
            os.makedirs(FIG, exist_ok=True)
            dynamic_plot_fluid(hist, HC, bV, scalar_field='u',
                               save_path=os.path.join(
                                   FIG, f'{case.name}_ref{refinement}.mp4'))
        except Exception as e:  # noqa: BLE001  (animation is optional)
            print(f'animation skipped: {e}')
    out['series'] = rows
    return out


def _job(args: tuple) -> dict[str, Any]:
    case, refinement, arm, t_end, out_dir, history, flux = args
    methods = (None if flux is None
               else PRESETS[case.name].replace(viscous_flux=flux))
    return run(case, refinement, arm, methods=methods, t_end=t_end,
               out_dir=out_dir, history=history)


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(case: ShearCase, argv: list[str] | None = None) -> list[dict]:
    """Mesh-convergence runner of *case*: every refinement x arm, results
    to ``results/<case><tag>/`` and the figure to ``fig/``."""
    p = argparse.ArgumentParser(description=f'{case.name}: mesh convergence '
                                'on a mesh at rest and on a moving mesh')
    p.add_argument('--refinements', type=int, nargs='+', default=[2, 3, 4, 5])
    p.add_argument('--arms', nargs='+', default=['moving', 'rest'],
                   choices=['moving', 'rest'])
    p.add_argument('--t-end', type=float, default=None,
                   help=f'end time (default {case.t_end:g})')
    p.add_argument('--workers', type=int, default=6,
                   help='parallel runs (at most 8)')
    p.add_argument('--tag', default='', help='suffix of the results folder')
    p.add_argument('--history', type=int, default=None, metavar='REF',
                   help='record snapshots and an animation of the moving '
                        'run at this refinement')
    p.add_argument('--no-fig', action='store_true')
    p.add_argument('--viscous-flux', default=None,
                   choices=['simplex_gradient', 'two_point_voronoi'],
                   help='replace the viscous flux of the preset (default: '
                        'the preset, simplex_gradient); the results go to '
                        'results/<case>_<flux><tag>/')
    a = p.parse_args(argv)
    name = case.name + (f'_{a.viscous_flux}' if a.viscous_flux else '') + a.tag
    out = os.path.join(RESULTS, name)
    os.makedirs(out, exist_ok=True)
    jobs = [(case, r, arm, a.t_end,
             os.path.join(out, f'ref{r}_{arm}'),
             a.history == r and arm == 'moving', a.viscous_flux)
            for r in sorted(a.refinements, reverse=True) for arm in a.arms]
    with ProcessPoolExecutor(max(1, min(a.workers, 8, len(jobs)))) as ex:
        results = list(ex.map(_job, jobs))
    series = [dict(arm=r['arm'], refinement=r['refinement'], **row)
              for r in results for row in r['series']]
    runs = [{k: v for k, v in r.items() if k != 'series'} for r in results]
    runs.sort(key=lambda r: (r['arm'], r['refinement']))
    _write_csv(os.path.join(out, 'runs.csv'), runs)
    _write_csv(os.path.join(out, 'series.csv'), series)
    finest = max((r for r in runs if r['arm'] == a.arms[0]),
                 key=lambda r: r['refinement'])
    shutil.copy(os.path.join(out, f"ref{finest['refinement']}_{a.arms[0]}",
                             'methods.json'),
                os.path.join(out, 'methods.json'))
    for r in runs:
        print({k: r[k] for k in ('arm', 'refinement', 'n_vertices', 'n_steps',
                                 'dt_min_nu_h2', 'l2_max', 'l2_interp_max',
                                 'cross_max', 'wall_s')})
    if not a.no_fig:
        from ._plot import convergence_figure
        convergence_figure(name, runs)
    return runs
