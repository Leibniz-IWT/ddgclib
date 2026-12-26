#!/usr/bin/env python3
"""Cycle runner for the strong-impurity hysteresis study (harvest.py).

Same physics, descent, remeshing and contact-line maintenance as
``imp_hyst_strong.py`` (which it shares the impurity field and the
FastDrop force routine with), but written as one flat loop: the pickle
is rewritten after every volume point, so a run that is interrupted
still leaves its data behind.  The snapshots for the 3D figure are taken
*after* the pickle is written, for the same reason.
"""
import os
import pickle
import sys
import time
import types

import numpy as np

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')
sys.path.insert(0, '/agent/cases_mean_flow/impurity_hysteresis')

import ddgclib
_fsp = os.path.join(os.path.dirname(ddgclib.__file__), 'operators',
                     'free_surface.py')
with open(_fsp) as _f:
    _fc = compile(_f.read(), _fsp, 'exec')
_fm = types.ModuleType('ddgclib.operators.free_surface')
_fm.__file__ = _fsp
exec(_fc, _fm.__dict__)
sys.modules['ddgclib.operators'] = types.ModuleType('ddgclib.operators')
sys.modules['ddgclib.operators.free_surface'] = _fm

from mesh import cap_mesh, mesh_statistics, edge_statistics          # noqa: E402
from ddgclib._bubble import remesh                                    # noqa: E402
from fastdrop import FastDrop                                         # noqa: E402
import imp_hyst_strong as I                                           # noqa: E402
from forces import contact_angle, wetted_area, prism_moment           # noqa: E402
from axisymmetric import contact_angle_from_cap                       # noqa: E402

GAMMA, RHO, G, BO = 1.0, 0.4, 1.0, 0.4
V0 = 0.2431938781605427


def run(tag, dtheta, density, sigma_over=20.0, n_up=5, n_down=4,
        max_steps=1100, max_steps_init=1500, ramp=110, tol=1.5e-3,
        vol_tol=0.005, seed=42, K=24, dt=0.006, clean=False, polytropic=20.0,
        vol_law='bounded', n_cycles=1):
    t00 = time.time()
    sigma = 1.15 / sigma_over
    HC, bV, _ = cap_mesh(1.0, np.pi / 4, n_rings=K)
    e0 = edge_statistics(HC)[1]
    remesh_limits = (0.45 * e0, 2.0 * e0)
    field = (I.CleanField(45.0) if clean else
             I.ImpurityField(1.15, density, dtheta, sigma, theta0_deg=45.0,
                             seed=seed))
    D = FastDrop(HC, bV, field, GAMMA, RHO, G,
                 polytropic=(polytropic if vol_law == 'polytropic' else 0.0))
    n_cl0 = len(bV)
    cl_target = float(np.mean([np.linalg.norm(v.x_a - w.x_a)
                                for v in bV for w in v.nn if w in bV]))
    maxMove_cl = sigma / 10.0 if not clean else 0.004
    maxMove = np.where(D.is_cl, maxMove_cl, 0.006)
    results = []
    args = dict(tag=tag, dtheta=dtheta, density=density, sigma_over=sigma_over,
                n_up=n_up, n_down=n_down, max_steps=max_steps,
                max_steps_init=max_steps_init, ramp=ramp, tol=tol,
                vol_tol=vol_tol, seed=seed, n_rings=K, dt=dt, clean=clean,
                remesh_every=25, max_move_bulk=0.006)
    params = dict(gamma=GAMMA, rho=RHO, g=G, Bo=BO, theta_e=np.pi / 4,
                  RadTop=1.0, V0=V0, polytropic=polytropic, tol=tol, dt=dt,
                  max_move_bulk=0.006, mesh_n_rings=K, mean_edge=e0,
                  cl_target=cl_target, n_contact0=n_cl0)
    out = dict(tag=tag, args=args, params=params, results=results,
               snaps={}, field=dict(
                   n_imp=getattr(field, 'n_imp', 0), sigma=sigma,
                   A=getattr(field, 'A', 0.0), density=density,
                   R_field=1.15, seed=seed, dtheta=dtheta, clean=clean,
                   c0=field.c0))

    def dump():
        with open(f'hyst_{tag}.pkl', 'wb') as f:
            pickle.dump(out, f)

    def relax(V_t, V_prev, limit):
        """Ramp the volume to V_t and descend to a local minimum.

        Volume law.  The library default is a stiff polytropic law
        p = p_t (V_t/V)^k with k = 20.  On the unloading branch the drop
        cannot shrink as fast as the target falls (the contact line has
        to recede), so V stays above V_t and (V_t/V)^20 collapses: a 20 %
        volume lag already gives p = 0.01 p_t, the force that should
        shrink the drop disappears, and the volume error then grows
        without bound.  That is a property of the control law, not of
        the physics.

        The fix used here keeps the same stiff law but bounds the
        pressure, p = clip(p_t (V_t/V)^k, 0.35 p_t, 2.5 p_t): the law is
        untouched while it works (the loading branch), and on unloading
        the inward drive saturates at 0.35 p_t instead of vanishing, so
        the drop keeps shrinking until the contact line depins and the
        volume reaches its target.  ``polytropic = 0`` is passed to
        FastDrop so that the pressure computed here is the apex pressure.
        """
        RadTop_eff = (V_t / V0) ** (1.0 / 3.0)
        RTP = 2.0 * GAMMA / RadTop_eff
        maxF, step = np.inf, 0
        mm = np.where(D.is_cl, maxMove_cl, 0.006)
        p_t, vol_prev = RTP, V_prev
        for step in range(1, limit + 1):
            frac = min(1.0, step / ramp)
            V_s = V_prev + (V_t - V_prev) * frac
            RTP_s = RTP * (V_t / max(V_s, 1e-12))
            if vol_law == 'bounded':
                RTP_s = p_t
            F, maxF, dg = D.forces(V_s, RTP_s)
            if (maxF < tol and frac >= 1.0
                    and abs(dg['volume'] / V_t - 1.0) < vol_tol):
                break
            if vol_law == 'bounded':
                p_t = float(np.clip(
                    RTP * (V_s / max(vol_prev, 1e-12)) ** polytropic,
                    0.35 * RTP, 2.5 * RTP))
                vol_prev = dg['volume']
            d = dt * F
            nd = np.linalg.norm(d, axis=1)
            d *= np.where(nd > mm, mm / np.maximum(nd, 1e-30),
                         1.0)[:, None]
            D.P = D.P + d
            D.P[D.is_cl, 2] = 0.0
            if step % 25 == 0:
                D.push_back()
                remesh(HC, *remesh_limits, bV)
                D.refresh_boundary()
                I.cl_maintenance(HC, bV, cl_target, n_cl0)
                D.sync()
                mm = np.where(D.is_cl, maxMove_cl, 0.006)
        D.push_back()
        remesh(HC, *remesh_limits, bV)
        D.refresh_boundary()
        I.cl_maintenance(HC, bV, cl_target, n_cl0)
        D.sync()
        F, maxF, dg = D.forces(V_t, p_t if vol_law == 'bounded' else RTP)
        return step, maxF, dg

    # N consecutive cycles of the same volume ladder
    V_cycle, phases, cyc = [], [], []
    for c in range(n_cycles):
        V_cycle += [V0 * (1.0 + i / n_up) for i in range(1, n_up + 1)]
        V_cycle += [V0 * (1.0 + i / n_up) for i in range(n_down - 1, -1, -1)]
        phases += ['up'] * n_up + ['down'] * n_down
        cyc += [c] * (n_up + n_down)
    V_prev = D.volume_area()[0]
    print(f'[{tag}] {getattr(field, "n_imp", 0)} impurities, sigma={sigma:.4f}, '
          f'mesh {len(list(HC.V))} vertices, {len(bV)} on the line', flush=True)
    n0, mf0, dg0 = relax(V0, V_prev, max_steps_init)
    V_prev = V0
    print(f'[{tag}] V0 equilibration: {n0} steps, residual {mf0:.2e}',
          flush=True)
    for i, (V_t, ph) in enumerate(zip(V_cycle, phases)):
        t0 = time.time()
        n_st, mf, dg = relax(V_t, V_prev, max_steps)
        V_prev = V_t
        st = mesh_statistics(HC, bV)
        cl = np.array([v.x_a for v in bV])
        r_cl = np.hypot(cl[:, 0], cl[:, 1])
        phi_cl = np.arctan2(cl[:, 1], cl[:, 0])
        o = np.argsort(phi_cl)
        th_v = np.degrees(contact_angle(HC, bV))
        cos_cl = field.cos_at(cl[:, 0], cl[:, 1])
        res = dict(
            phase=ph, V_target=V_t, V_ratio=V_t / V0, volume=st['volume'],
            area=st['area'], RadFoot=st['RadFoot'],
            RadFoot_std=float(np.std(r_cl)), height=st['height'],
            n_vertices=st['n_vertices'], n_contact=st['n_contact'],
            theta=th_v,
            theta_macro=np.degrees(contact_angle_from_cap(st['volume'],
                                                          st['RadFoot'])[0]),
            p_apex=dg['p_apex'], maxForce=mf, n_steps=n_st,
            E_wet=field.wetting_energy(bV, GAMMA) if not clean
                  else -GAMMA * field.c0 * wetted_area(bV),
            E_int=GAMMA * st['area'],
            E_grav=float(RHO * G * prism_moment(HC)[0]),
            mean_edge=edge_statistics(HC)[1],
            r_cl=r_cl[o], phi_cl=phi_cl[o], cos_cl=cos_cl[o],
            cycle=cyc[i], t_cpu=time.time() - t0)
        results.append(res)
        dump()
        print(f'[{tag}] {i + 1:3d}({ph:4s}) V/V0={res["V_ratio"]:.4f} '
              f'V={res["volume"]:.4f} Rf={res["RadFoot"]:.4f}'
              f'+-{res["RadFoot_std"]:.4f} th={th_v:6.2f} '
              f'p={res["p_apex"]:.4f} maxF={mf:.2e} n={n_st:4d} '
              f'ncl={st["n_contact"]} {res["t_cpu"]:.0f}s', flush=True)
    # snapshots last: they are only needed for the 3D figure
    for i in (0, len(results) - 1):
        verts = list(HC.V)
        idx = {id(v): k for k, v in enumerate(verts)}
        P = np.array([v.x_a for v in verts])
        tris = np.array([[idx[id(a)], idx[id(b)], idx[id(c)]]
                         for (a, b, c) in
                         __import__('mesh').surface_triangles(HC)],
                        dtype=int)
        out['snaps'][f'{results[i]["phase"]}_{i:02d}'] = dict(
            P=P, tris=tris,
            contact=np.array([idx[id(v)] for v in bV]))
    out['t_total'] = time.time() - t00
    dump()
    print(f'[{tag}] done in {out["t_total"] / 60:.1f} min', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    kw = {}
    for extra in a[7:]:
        if extra == 'clean':
            kw['clean'] = True
        elif '=' in extra:
            k, v = extra.split('=')
            kw[k] = (v if k == 'vol_law'
                     else int(v) if k in ('n_cycles', 'K') else float(v))
        elif '=' in extra or extra == 'clean':
            if extra == 'clean':
                kw['clean'] = True
            else:
                k, v = extra.split('=') if '=' in extra else (extra, None)
                kw[k] = (v if k == 'vol_law'
                     else int(v) if k in ('n_cycles', 'K') else float(v))
    run(a[0], float(a[1]), float(a[2]),
        n_up=int(a[3]), n_down=int(a[4]), max_steps=int(a[5]),
        max_steps_init=int(a[6]), **kw)
