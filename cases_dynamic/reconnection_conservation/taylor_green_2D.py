"""Weakly compressible Taylor-Green flow in the doubly periodic unit box,
rebuilt (periodic Delaunay) every step (2026-12-08).

    u = U sin(kx) cos(ky) F,  v = -U cos(kx) sin(ky) F,  F = exp(-2 nu k^2 t),
    p = (rho0 U^2 / 4) (cos 2kx + cos 2ky) F^2,          k = 2 pi,

is an exact incompressible Navier-Stokes solution.  Parcels carry fixed
masses, nodal velocities and the linear Tait pressure p = rho0 c^2
(m / V - rho0) / rho0 (``src/_common.py``); the viscous force is the
cotangent flux, the step is the smaller of an acoustic cap CFL l_min / c
(l_min the shortest initial edge) and the viscous bound of the preset.

Arms (``ARMS``, replace()s of ``PRESETS['reconnection_tg_2D']``):

    kept       masses carried through the rebuild, nothing remapped
    remap      the conservative remap (masses re-targeted to the pressure)
    volume     masses kept, the EOS volume carried through the rebuild
    diffusion  masses kept at the rebuild, density diffusion delta = 0.1

Per step: reconnected edges, totals, kinetic + stored energy, the jump of
every rebuild and the viscous power mu sum_T |T| |grad u_h|^2.  At 40
sample times: velocity error and pressure noise as integrated L2 norms of
the nodal values against the exact fields (``interpolant_l2_error``).

    python taylor_green_2D.py                       # the study (about 1 h)
    python taylor_green_2D.py --only base --arms kept volume --t-end 0.1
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
    NU, RESULTS, RHO0, edge_set, geometric_volumes,
    jittered_periodic_square, make_eos, specific_energy, totals, write_csv,
)

U = 1.0
K_WAVE = 2.0 * np.pi
MU = RHO0 * NU
LAM = 2.0 * NU * K_WAVE ** 2           # velocity decay rate
OUT = os.path.join(RESULTS, 'taylor_green')
DELTA = 0.1                            # density diffusion coefficient

ARMS: dict[str, dict[str, Any]] = {
    'kept': {},
    'remap': dict(remap='conservative', redistribute_mass=True),
    'volume': dict(remap='volume'),
    'diffusion': dict(density_diffusion=DELTA),
}

# name: (n, c, cfl) ; every entry runs every arm
CONFIGS: dict[str, tuple[int, float, float]] = {
    'base': (32, 10.0, 0.25),
    'n16': (16, 10.0, 0.25),
    'n64': (64, 10.0, 0.25),
    'c5': (32, 5.0, 0.25),
    'c20': (32, 20.0, 0.25),
    'cfl0.1': (32, 10.0, 0.1),
    'cfl0.5': (32, 10.0, 0.5),
}


class Abort(RuntimeError):
    """Raised by the callback when the run has blown up."""


def methods_of(arm: str) -> Any:
    from ddgclib.methods import PRESETS
    return PRESETS['reconnection_tg_2D'].replace(**ARMS[arm])


def exact_u(X: np.ndarray, t: float) -> np.ndarray:
    F = np.exp(-LAM * t)
    x, y = K_WAVE * X[:, 0], K_WAVE * X[:, 1]
    return U * F * np.stack([np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)], 1)


def exact_p(X: np.ndarray, t: float) -> np.ndarray:
    F2 = np.exp(-2.0 * LAM * t)
    return (0.25 * RHO0 * U * U * F2
            * (np.cos(2 * K_WAVE * X[:, 0]) + np.cos(2 * K_WAVE * X[:, 1])))


def _min_image(d: np.ndarray) -> np.ndarray:
    return d - np.round(d)            # unit periods


def simplex_arrays(HC: Any) -> tuple[list, np.ndarray, np.ndarray]:
    """Vertices, simplex index array (nT, 3) and the unwrapped edge
    vectors (nT, 2, 2) of the current periodic simplices."""
    verts = list(HC.V)
    idx = {id(v): i for i, v in enumerate(verts)}
    T = np.array([[idx[id(w)] for w in s] for s in HC._simplices])
    X = np.array([v.x_a[:2] for v in verts])
    E = _min_image(X[T[:, 1:]] - X[T[:, :1]])          # (nT, 2, 2)
    return verts, T, E


def viscous_power(HC: Any) -> float:
    """mu sum_T |T| |grad u_h|_F^2, the power the cotangent force
    dissipates on the current simplices."""
    verts, T, E = simplex_arrays(HC)
    u = np.array([v.u[:2] for v in verts])
    det = E[:, 0, 0] * E[:, 1, 1] - E[:, 0, 1] * E[:, 1, 0]
    inv = np.linalg.inv(E)                              # rows: edges
    du = u[T[:, 1:]] - u[T[:, :1]]                      # (nT, 2, 2)
    G = np.einsum('tij,tjk->tik', inv, du)              # grad u (d/dx_i u_k)
    return float(MU * np.sum(0.5 * np.abs(det) * np.sum(G * G, axis=(1, 2))))


def run(name: str, arm: str, n: int, c: float, cfl: float, t_end: float,
        n_samples: int = 40, out_dir: str | None = None,
        seed: int = 0) -> dict[str, Any]:
    from ddgclib.analytical import interpolant_l2_error
    from ddgclib.methods import record_methods
    warnings.simplefilter('ignore')
    methods = methods_of(arm)
    eos = make_eos(c)
    HC, bV, bounds = jittered_periodic_square(n, seed)
    X0 = np.array([v.x_a[:2] for v in HC.V])
    ue = exact_u(X0, 0.0)
    pe = exact_p(X0, 0.0)
    vol0 = geometric_volumes(HC, 2)
    verts0 = list(HC.V)
    for v, uu, pp in zip(verts0, ue, pe):
        v.u = uu.copy()
        # nodal density from the exact nodal pressure (linear Tait inverse)
        v.m = RHO0 * (1.0 + pp / (RHO0 * c * c)) * vol0[v]
    # by position in verts0: a vertex's hash follows its (wrapped) position
    m0 = np.array([float(v.m) for v in verts0])
    l_min = min(float(np.linalg.norm(_min_image(np.asarray(a.x_a[:2])
                                                - np.asarray(b.x_a[:2]))))
                for a in HC.V for b in a.nn)
    dt_cap = cfl * l_min / c
    sample_t = list(np.linspace(t_end / n_samples, t_end, n_samples))
    steps: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    st: dict[str, Any] = {}

    def state_pre() -> tuple[np.ndarray, np.ndarray, float]:
        """EOS volume, density, pressure and stored energy of the current
        connectivity at the current positions (the next rebuild's pre)."""
        vg = {id(v): x for v, x in geometric_volumes(HC, 2).items()}
        V = np.array([vg[id(v)] + getattr(v, 'dual_vol_offset', 0.0)
                      for v in verts0])
        m = np.array([v.m for v in verts0])
        p = RHO0 * c * c * (m / V / RHO0 - 1.0)
        return V, p, float(np.sum(m * specific_energy(m / V, c)))

    def record(step: int, t: float) -> None:
        m = np.array([v.m for v in verts0])
        u = np.array([v.u[:2] for v in verts0])
        E = edge_set(HC)
        T = totals(HC, 2)
        V, p, Eint = state_pre()
        row: dict[str, Any] = dict(step=step, t=t, M=T['M'], Px=T['P'][0],
                                   Py=T['P'][1], KE=T['KE'], E_int=Eint,
                                   D=viscous_power(HC),
                                   umax=float(np.abs(u).max()),
                                   V_total=float(V.sum()))
        if 'E' in st:
            # the rebuild at the start of this step, at the positions of
            # the previous record: edges, and the jump of mass / momentum /
            # energy it caused (post = this step's cached v.dual_vol)
            row['removed'] = len(st['E'] - E)
            row['added'] = len(E - st['E'])
            dm = m - st['m']
            Vpost = np.array([v.dual_vol for v in verts0])
            row['rb_dM'] = float(dm.sum())
            row['rb_dPx'] = float(np.sum(dm * st['u'][:, 0]))
            row['rb_dPy'] = float(np.sum(dm * st['u'][:, 1]))
            row['rb_dKE'] = float(0.5 * np.sum(dm * np.sum(st['u'] ** 2, 1)))
            row['rb_dE_int'] = (float(np.sum(m * specific_energy(m / Vpost, c)))
                                - st['Eint'])
            row['rb_abs_dm'] = float(np.abs(dm).sum())
        st.update(E=E, m=m, u=u, Eint=Eint)
        if (not np.all(np.isfinite(u))) or row['umax'] > c:
            steps.append(row)
            raise Abort(f'max|u| {row["umax"]:.3g} > c at t = {t:.4g}')
        if sample_t and t >= sample_t[0] * (1 - 1e-12):
            while sample_t and t >= sample_t[0] * (1 - 1e-12):
                sample_t.pop(0)
            pv = {id(v): pi for v, pi in zip(verts0, p)}
            eu = [interpolant_l2_error(
                HC, lambda Xq, k=k: exact_u(Xq, t)[:, k],
                lambda v, k=k: float(v.u[k])) for k in (0, 1)]
            ep = interpolant_l2_error(HC, lambda Xq: exact_p(Xq, t),
                                      lambda v: pv[id(v)])
            off = np.array([getattr(v, 'dual_vol_offset', 0.0)
                            for v in verts0])
            samples.append(dict(
                t=t, step=step, err_u=float(np.hypot(*eu)) / U,
                err_u_rel=float(np.hypot(*eu)) / (U * np.exp(-LAM * t)
                                                  / np.sqrt(2.0)),
                p_noise=ep,
                p_noise_rel=ep / (0.25 * RHO0 * U * U * np.exp(-2 * LAM * t)),
                p_noise_over_K=ep / (RHO0 * c * c),
                p_max_dev=float(np.max(np.abs(
                    p - exact_p(np.array([v.x_a[:2] for v in verts0]), t)))),
                mass_change_rms=float(np.sqrt(np.mean(((m - m0) / m0) ** 2))),
                vol_offset_max_rel=float(np.max(np.abs(off) / V)),
                vol_offset_rms_rel=float(np.sqrt(np.mean((off / V) ** 2)))))
        steps.append(row)

    def cb(step: int, t: float, _HC: Any, _bV: Any = None,
           _diagnostics: Any = None) -> None:
        record(step, t)

    t0 = time.perf_counter()
    record(0, 0.0)
    status, t_final = 'completed', t_end
    try:
        methods.integrate(HC, bV, methods.dudt_fn(HC, mu=MU, pressure_model=eos),
                          dt=dt_cap, t_end=t_end, mu=MU, callback=cb,
                          pressure_model=eos, domain_bounds=bounds)
    except Abort as e:
        status, t_final = f'aborted: {e}', steps[-1]['t']
    wall = time.perf_counter() - t0
    # ---- run summary
    flips = np.array([r.get('removed', 0) for r in steps])
    m_end = np.array([v.m for v in verts0])
    dm_rel = (m_end - m0) / m0
    E0 = steps[0]['KE'] + steps[0]['E_int']
    tt = np.array([r['t'] for r in steps])
    D = np.array([r['D'] for r in steps])
    diss = np.concatenate([[0.0], np.cumsum(0.5 * (D[1:] + D[:-1])
                                            * np.diff(tt))])
    Etot = np.array([r['KE'] + r['E_int'] for r in steps])
    jumps = np.cumsum([r.get('rb_dKE', 0.0) + r.get('rb_dE_int', 0.0)
                       for r in steps])
    for r, d_, j_ in zip(steps, diss, jumps):
        # with density diffusion the step's mass exchange (applied after
        # the rebuild, before the force) is part of these jumps
        r['dissipated'] = float(d_)
        r['rebuild_jumps_cum'] = float(j_)
    np.cumsum(flips, out=flips)
    for r, f in zip(steps, flips):
        r['flips_cum'] = int(f)
    KE_ex0 = 0.25 * RHO0 * U * U          # exact KE of the unit box
    out: dict[str, Any] = dict(
        config=name, arm=arm, n=n, h=1.0 / n, c=c, cfl=cfl, Ma=U / c,
        t_end=t_end, t_final=float(t_final), status=status,
        n_steps=len(steps) - 1, dt_cap=dt_cap,
        dt_mean=float(t_final / max(1, len(steps) - 1)),
        n_vertices=len(verts0), flips_total=int(flips[-1]),
        flips_per_vertex=float(flips[-1] / len(verts0)),
        dM_max=float(np.max(np.abs([r['M'] - steps[0]['M'] for r in steps]))),
        dP_max=float(np.max(np.hypot([r['Px'] - steps[0]['Px'] for r in steps],
                                     [r['Py'] - steps[0]['Py'] for r in steps]))),
        dE_nonviscous_end=float((Etot[-1] + diss[-1] - E0) / KE_ex0),
        rebuild_jumps_end=float(jumps[-1] / KE_ex0),
        dE_rest_end=float((Etot[-1] + diss[-1] - E0 - jumps[-1]) / KE_ex0),
        KE_end_over_exact=float(steps[-1]['KE'] / (KE_ex0 * np.exp(
            -2 * LAM * steps[-1]['t']))),
        mass_change_max=float(np.max(np.abs(dm_rel))),
        mass_change_rms=float(np.sqrt(np.mean(dm_rel ** 2))),
        wall_s=round(wall, 1))
    if samples:
        last = samples[-1]
        for k in ('err_u', 'err_u_rel', 'p_noise', 'p_noise_rel',
                  'p_noise_over_K', 'vol_offset_max_rel'):
            out[f'{k}_end'] = last[k]
            out[f'{k}_max'] = max(s[k] for s in samples)
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        write_csv(os.path.join(out_dir, 'steps.csv'), steps)
        write_csv(os.path.join(out_dir, 'samples.csv'), samples)
        np.savetxt(os.path.join(out_dir, 'mass_change_rel.txt'), dm_rel)
        record_methods(os.path.join(out_dir, 'methods.json'), methods, HC,
                       extra=dict(config=name, arm=arm, n=n, c=c, cfl=cfl,
                                  U=U, k=K_WAVE, nu=NU, rho0=RHO0, mu=MU,
                                  t_end=t_end, dt_cap=dt_cap, l_min0=l_min,
                                  seed=seed, status=status,
                                  eos='linear Tait, P0 = 0, no clip'))
    return out


def interpolation_floor(levels: tuple[int, ...] = (16, 32, 64)) -> dict:
    """Floor of both error norms: the exact fields sampled at the vertices
    of the initial mesh, against the exact fields (relative units of the
    samples)."""
    from ddgclib.analytical import interpolant_l2_error
    out = {}
    for n in levels:
        HC, _, _ = jittered_periodic_square(n, 0)
        X = {id(v): np.asarray(v.x_a[:2], dtype=float)[None] for v in HC.V}
        ep = interpolant_l2_error(HC, lambda Xq: exact_p(Xq, 0.0),
                                  lambda v: float(exact_p(X[id(v)], 0.0)[0]))
        eu = [interpolant_l2_error(
            HC, lambda Xq, k=k: exact_u(Xq, 0.0)[:, k],
            lambda v, k=k: float(exact_u(X[id(v)], 0.0)[0, k]))
            for k in (0, 1)]
        out[n] = dict(p_noise_rel=ep / (0.25 * RHO0 * U * U),
                      err_u_rel=float(np.hypot(*eu)) / (U / np.sqrt(2.0)))
    return out


def _job(args: tuple) -> dict[str, Any]:
    name, arm, n, c, cfl, t_end, out_dir = args
    try:
        r = run(name, arm, n, c, cfl, t_end, out_dir=out_dir)
    except Exception as e:  # noqa: BLE001  (one failed arm must not stop the study)
        r = dict(config=name, arm=arm, n=n, c=c, cfl=cfl,
                 status=f'error: {type(e).__name__}: {e}')
    print({k: r.get(k) for k in ('config', 'arm', 'status', 'n_steps',
                                 'flips_total', 'err_u_end', 'p_noise_rel_end',
                                 'wall_s')}, flush=True)
    return r


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--only', nargs='+', default=list(CONFIGS),
                    choices=list(CONFIGS))
    ap.add_argument('--arms', nargs='+', default=list(ARMS),
                    choices=list(ARMS))
    ap.add_argument('--t-end', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=None,
                    help='override the mesh of every config')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--tag', default='')
    ap.add_argument('--floor', action='store_true',
                    help='only write the interpolation floor of the norms')
    a = ap.parse_args(argv)
    out = OUT + a.tag
    if a.floor:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'interp_floor.json'), 'w') as fh:
            json.dump(interpolation_floor(), fh, indent=1)
        return []
    jobs = []
    for name in a.only:
        n, c, cfl = CONFIGS[name]
        n = a.n or n
        for arm in a.arms:
            jobs.append((name, arm, n, c, cfl, a.t_end,
                         os.path.join(out, f'{name}_{arm}')))
    jobs.sort(key=lambda j: -(j[2] ** 2) * j[3] / j[4])
    with ProcessPoolExecutor(max(1, min(a.workers, 6, len(jobs)))) as ex:
        runs = list(ex.map(_job, jobs))
    runs.sort(key=lambda r: (r['config'], r['arm']))
    write_csv(os.path.join(out, 'runs.csv'), runs)
    with open(os.path.join(out, 'runs.json'), 'w') as fh:
        json.dump(runs, fh, indent=1)
    return runs


if __name__ == '__main__':
    main()
