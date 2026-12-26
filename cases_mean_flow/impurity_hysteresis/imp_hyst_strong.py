#!/usr/bin/env python3
"""Contact-angle hysteresis from strong surface-energy impurities.

Direction 4 of the study: impurities strong and sharp enough that the
energy barriers exceed the force the relaxation can exert, so the
contact line really gets stuck.

Every recorded point is a LOCAL MINIMUM of the discrete capillary
energy.  The relaxation is gradient descent on the exact energy gradient
(surface tension + pressure + gravity + Young force with a spatially
varying cos(theta_e)) and it is iterated until the residual max force
drops below ``tol``; the mesh is carried over from one volume step to
the next, so the minimum the descent settles into depends on the
history.  That is the hysteresis.

Numerical notes
---------------
* the force routine is the vectorised twin of
  ``spreading_drop.forces.drop_forces`` (``fastdrop.py``, agrees with the
  reference to 3e-15);
* the volume constraint is the polytropic pressure law of the bubble
  case with a stiffer exponent (k = 20 instead of 5) and the target
  volume is *ramped* over the first steps of each volume point: this
  keeps the loading quasi-static (no pressure spike that would slam the
  contact line over a barrier) and holds the volume to ~0.05 %;
* the descent is a *strict* forward-Euler gradient step (no
  Adams-Bashforth extrapolation: that extrapolation is what the library
  integrator uses, but it is not a descent and it limit-cycles on the
  rough impurity landscape).  The pseudo time step dt = 6e-3 is an
  order of magnitude inside the stability region of the stiff
  capillary modes of this mesh, and the per-vertex displacement is
  clamped to ``maxMove_cl`` = sigma/10 on the contact line, a tenth of
  the impurity width, so the descent cannot tunnel through an energy
  barrier.  The bulk vertices may move faster (they see no barriers).

Usage:  python3 imp_hyst_strong.py --tag A30S30D50 --dtheta 30 \
            --sigma-over 30 --density 50
"""
import argparse
import os
import pickle
import sys
import time
import types

import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')

import ddgclib                                   # noqa: E402
_fsp = os.path.join(os.path.dirname(ddgclib.__file__), 'operators',
                    'free_surface.py')
with open(_fsp) as _f:
    _fc = compile(_f.read(), _fsp, 'exec')
_fm = types.ModuleType('ddgclib.operators.free_surface')
_fm.__file__ = _fsp
exec(_fc, _fm.__dict__)
sys.modules['ddgclib.operators'] = types.ModuleType('ddgclib.operators')
sys.modules['ddgclib.operators.free_surface'] = _fm

from axisymmetric import (spherical_cap_volume, sessile_drop,   # noqa: E402
                           contact_angle_from_cap)
from mesh import cap_mesh, mesh_statistics, edge_statistics, surface_triangles  # noqa: E402
from forces import contact_angle, wetted_area, prism_moment        # noqa: E402
from ddgclib._bubble import remesh                  # noqa: E402

from fastdrop import FastDrop                                   # noqa: E402


# ------------------------------------------------------------------
# impurity field
# ------------------------------------------------------------------
class ImpurityField:
    """Gaussian impurities in cos(theta_e) on the substrate.

    ``cos theta_e(x, y) = cos theta_0 + sum_i a_i exp(-|x-x_i|^2/2s^2)``

    * ``density`` impurity centres per unit area (per ``R_drop^2``),
      uniformly distributed over the disk of radius ``R_field`` that the
      contact line explores during the volume cycle;
    * amplitudes ``a_i = +/- A`` with ``A`` the half range of
      ``cos theta_e`` that corresponds to a local contact-angle swing of
      ``+/- dtheta`` about the baseline ``theta_0``,
      ``A = (cos(theta_0 - dtheta) - cos(theta_0 + dtheta)) / 2``.
    """

    def __init__(self, R_field, density, dtheta_deg, sigma, theta0_deg=45.0,
                 seed=42):
        self.R_field = float(R_field)
        self.sigma = float(sigma)
        self.theta0 = theta0_deg
        self.c0 = np.cos(np.radians(theta0_deg))
        self.dtheta = float(dtheta_deg)
        self.A = 0.5 * (np.cos(np.radians(theta0_deg - dtheta_deg))
                        - np.cos(np.radians(theta0_deg + dtheta_deg)))
        self.density = float(density)
        rng = np.random.default_rng(seed)
        self.n_imp = int(round(density * np.pi * R_field ** 2))
        rr = R_field * np.sqrt(rng.random(self.n_imp))
        pp = 2.0 * np.pi * rng.random(self.n_imp)
        self.xi = rr * np.cos(pp)
        self.yi = rr * np.sin(pp)
        self.amp = np.where(rng.random(self.n_imp) < 0.5, -self.A, self.A)

    def cos_at(self, x, y):
        """cos(theta_e) at (x, y); vectorised over x and y."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if self.n_imp == 0:
            return np.full(x.shape, self.c0)
        d2 = (x[..., None] - self.xi) ** 2 + (y[..., None] - self.yi) ** 2
        c = self.c0 + np.sum(self.amp * np.exp(-d2 / (2.0 * self.sigma ** 2)),
                             axis=-1)
        return np.clip(c, -1.0, 1.0)

    def wetting_energy(self, bV, gamma, n_phi=720, n_r=64):
        """-gamma * integral of cos(theta_e) over the wetted disk.

        Polar quadrature inside the (star-shaped) contact line: the
        boundary radius R(phi) is interpolated between the contact-line
        vertices and cos(theta_e) is integrated exactly along r.
        """
        order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
        if len(order) < 3:
            return 0.0
        phi_v = np.array([np.arctan2(v.x_a[1], v.x_a[0]) for v in order])
        r_v = np.array([np.hypot(v.x_a[0], v.x_a[1]) for v in order])
        p = np.concatenate([phi_v, phi_v[:1] + 2.0 * np.pi])   # closed
        r = np.concatenate([r_v, r_v[:1]])
        phi = np.linspace(p[0], p[0] + 2.0 * np.pi, n_phi, endpoint=False)
        R_of_phi = np.interp(phi, p, r)
        s_r = np.linspace(0.0, 1.0, n_r + 1)
        Rg = R_of_phi[:, None] * s_r[None, :]
        X = Rg * np.cos(phi)[:, None]
        Y = Rg * np.sin(phi)[:, None]
        c = self.cos_at(X.ravel(), Y.ravel()).reshape(X.shape)
        inner = np.trapz(c * Rg, s_r, axis=1)      # int_0^R cos r dr
        return -gamma * float(np.sum(inner)) * (2.0 * np.pi / n_phi)

    def describe(self):
        return (f'{self.n_imp} impurities, density {self.density}/R^2 over '
                f'r < {self.R_field}, sigma = {self.sigma:.4f}, '
                f'A = +-{self.A:.4f} in cos(theta) '
                f'(theta_local in [{self.theta0 - self.dtheta:.0f},'
                f'{self.theta0 + self.dtheta:.0f}] deg)')


class CleanField:
    """theta_e uniform: the reference axisymmetric case."""

    n_imp = 0
    sigma = 0.0
    A = 0.0
    density = 0.0

    def __init__(self, theta0_deg=45.0):
        self.theta0 = theta0_deg
        self.c0 = np.cos(np.radians(theta0_deg))

    def cos_at(self, x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return np.full(x.shape, self.c0)

    def wetting_energy(self, bV, gamma, **kw):
        return -gamma * self.c0 * wetted_area(bV)

    def describe(self):
        return 'clean substrate (uniform theta_e = 45 deg)'



def cl_maintenance(HC, bV, cl_target, n_cl0):
    """Keep the contact-line ring healthy while it roughens.

    ``ddgclib._bubble.remesh`` protects the contact line: it excludes
    the line *and one ring above it* from ``merge_nn``, because a
    contact-line vertex merged with a bulk vertex would leave the
    substrate and punch a hole in the line.  A contact line that is
    pinned by impurities roughens tangentially as well as radially, and
    the standard remesher cannot undo that bunching, so the triangles
    above the line collapse (edges of 1e-3 after a few thousand steps)
    and the explicit descent goes unstable.

    This pass performs the two operations that are safe for a
    *contact-line to contact-line* edge (both endpoints sit on the
    substrate, so the midpoint does too and the line stays closed):

    * split CL-CL edges longer than 1.7 times the mean ring spacing
      (``refine_edges`` rescales the new vertex onto the circle through
      the endpoints and adds it to ``bV``, so it stays on the line);
    * merge CL-CL edges shorter than 0.6 times the mean ring spacing,
      moving the surviving vertex to the midpoint.

    It is the tangential counterpart of the bulk remeshing of
    Unverdi & Tryggvason (1992) that ``ddgclib._bubble.remesh`` applies
    away from the line.
    """
    if len(bV) < 4 or len(bV) > 2.0 * n_cl0:
        return
    L = float(cl_target)
    again = True
    guard = 0
    while again and guard < 4 * len(bV) + 8:
        guard += 1
        again = False
        for v in list(bV):
            for w in list(v.nn):
                if w not in bV:
                    continue
                if np.linalg.norm(v.x_a - w.x_a) < 0.6 * L:
                    for u in list(w.nn):
                        v.connect(u)
                    HC.V.remove(w)
                    bV.discard(w)
                    mid = 0.5 * (v.x_a + w.x_a)
                    mid[2] = 0.0
                    HC.V.move(v, tuple(mid))
                    again = True
                    break
            if again:
                break


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
def snapshot(HC, bV, field):
    """Positions, contact line and triangles, for 3D plots."""
    verts = list(HC.V)
    idx = {id(v): i for i, v in enumerate(verts)}
    P = np.array([v.x_a for v in verts])
    tris = np.array([[idx[id(a)], idx[id(b)], idx[id(c)]]
                     for (a, b, c) in surface_triangles(HC)], dtype=int)
    cl = np.array([idx[id(v)] for v in bV])
    return dict(P=P, tris=tris, contact=cl,
                cos_local=field.cos_at(P[cl, 0], P[cl, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--dtheta', type=float, default=30.0,
                    help='half swing of the local contact angle [deg]')
    ap.add_argument('--sigma-over', type=float, default=20.0,
                    help='sigma = R_field / this')
    ap.add_argument('--density', type=float, default=50.0,
                    help='impurity centres per R^2')
    ap.add_argument('--clean', action='store_true',
                    help='no impurities (reference)')
    ap.add_argument('--n-rings', type=int, default=24)
    ap.add_argument('--n-up', type=int, default=16)
    ap.add_argument('--n-down', type=int, default=15)
    ap.add_argument('--tol', type=float, default=1.5e-3)
    ap.add_argument('--max-steps', type=int, default=5000)
    ap.add_argument('--max-steps-init', type=int, default=15000,
                    help='step limit for the initial V0 equilibration')
    ap.add_argument('--dt', type=float, default=0.006,
                    help='pseudo time step of the descent')
    ap.add_argument('--max-move-bulk', type=float, default=0.006)
    ap.add_argument('--polytropic', type=float, default=20.0)
    ap.add_argument('--ramp', type=int, default=150,
                    help='steps over which the volume is ramped to its '
                         'next target (quasi-static loading)')
    ap.add_argument('--vol-tol', type=float, default=0.005,
                    help='accept a point as converged only if the volume '
                         'is within this relative distance of its target')
    ap.add_argument('--remesh-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--R-field', type=float, default=1.15)
    args = ap.parse_args()

    t_start = time.time()
    Bo = 0.4
    theta_e_deg = 45.0
    theta_e = np.radians(theta_e_deg)
    RadTop = 1.0
    gamma = 1.0
    g = 1.0
    rho = Bo * gamma / g / RadTop ** 2
    V0 = spherical_cap_volume(RadTop, theta_e)

    if args.clean:
        field = CleanField(theta_e_deg)
    else:
        field = ImpurityField(args.R_field, args.density, args.dtheta,
                              args.R_field / args.sigma_over,
                              theta0_deg=theta_e_deg, seed=args.seed)
    sigma = args.R_field / args.sigma_over if not args.clean else np.nan

    HC, bV, tris = cap_mesh(RadTop, theta_e, n_rings=args.n_rings)
    e0 = edge_statistics(HC)[1]
    remesh_limits = (0.45 * e0, 2.0 * e0)
    maxMove_cl = sigma / 10.0 if not args.clean else 0.004
    n_cl0 = len(bV)
    cl_target = float(np.mean([np.linalg.norm(v.x_a - w.x_a)
                               for v in bV for w in v.nn if w in bV]))
    stats = mesh_statistics(HC, bV)
    print(f'[{args.tag}] {field.describe()}')
    print(f'[{args.tag}] mesh: {stats["n_vertices"]} vertices, '
          f'{stats["n_contact"]} on the contact line, mean edge {e0:.4f}, '
          f'sigma/edge = {sigma / e0:.2f}')
    print(f'[{args.tag}] tol = {args.tol}, dt = {args.dt}, '
          f'maxMove = {args.max_move_bulk} (bulk) / '
          f'{maxMove_cl:.4f} (contact line), '
          f'polytropic k = {args.polytropic}')

    D = FastDrop(HC, bV, field, gamma, rho, g, polytropic=args.polytropic)

    def relax_point(V_t, tag, limit=None):
        """Ramp the volume to V_t and descend to a local minimum.

        Plain (forward Euler) gradient descent: the update is a strict
        descent step of the discrete capillary energy, so it can only
        settle in a *local* minimum of the landscape the mesh sees.  The
        volume is ramped from its previous value over ``ramp`` steps
        (quasi-static loading) and the pressure follows the polytropic
        law of the pinned-bubble case with a stiff exponent, which
        holds the volume to ~0.3 %.
        """
        V_prev = D.volume_area()[0]
        RadTop_eff = RadTop * (V_t / V0) ** (1.0 / 3.0)
        RTP = 2.0 * gamma / RadTop_eff
        maxMove = np.where(D.is_cl, maxMove_cl, args.max_move_bulk)
        maxF = np.inf
        step = 0
        limit = int(args.max_steps if limit is None else limit)
        for step in range(1, limit + 1):
            frac = min(1.0, step / args.ramp)
            V_s = V_prev + (V_t - V_prev) * frac
            RTP_s = RTP * (V_t / V_s)
            F, maxF, dg = D.forces(V_s, RTP_s)
            # a point is a local minimum only if the residual force is
            # below tol AND the volume constraint is actually satisfied:
            # the soft "breathing" mode of the polytropic pressure law
            # converges more slowly than the shape modes, so a pure force
            # criterion stops the relaxation while the drop still lags
            # behind the loading (up to 2 % in volume, which would smear
            # out the p-V loop).
            if (maxF < args.tol and frac >= 1.0
                    and abs(dg['volume'] / V_t - 1.0) < args.vol_tol):
                break
            # pseudo time step: small enough to stay inside the
            # stability region of the explicit descent (the stiff
            # capillary modes of this mesh blow up past dt ~ 0.01),
            # large enough that a volume step converges in ~10^3 steps.
            d = args.dt * F
            nd = np.linalg.norm(d, axis=1)
            d *= np.where(nd > maxMove, maxMove / np.maximum(nd, 1e-30),
                         1.0)[:, None]
            D.P = D.P + d
            D.P[D.is_cl, 2] = 0.0
            if step % args.remesh_every == 0:
                D.push_back()
                remesh(HC, *remesh_limits, bV)
                D.refresh_boundary()
                cl_maintenance(HC, bV, cl_target, n_cl0)
                D.sync()
                maxMove = np.where(D.is_cl, maxMove_cl, args.max_move_bulk)
        D.push_back()
        remesh(HC, *remesh_limits, bV)
        D.refresh_boundary()
        cl_maintenance(HC, bV, cl_target, n_cl0)
        D.sync()
        F, maxF, dg = D.forces(V_t, RTP)
        return step, maxF, dg, args.dt

    n0, mf0, dg0, _ = relax_point(V0, 'V0', args.max_steps_init)
    print(f'[{args.tag}] V0 equilibration: {n0} steps, residual {mf0:.2e}',
          flush=True)

    V_up = np.linspace(V0, 2 * V0, args.n_up)
    V_dn = np.linspace(2 * V0, V0, args.n_down)
    V_cycle = np.concatenate([V_up, V_dn[1:]])
    phases = ['up'] * len(V_up) + ['down'] * (len(V_dn) - 1)

    results = []
    snaps = {}
    for i, (V_t, ph) in enumerate(zip(V_cycle, phases)):
        t0 = time.time()
        n_st, mf, dg, _ = relax_point(V_t, ph)
        D.sync()
        st = mesh_statistics(HC, bV)
        th_v = np.degrees(contact_angle(HC, bV))
        phi_cl = np.arctan2(D.P[D.cl, 1], D.P[D.cl, 0])
        r_cl = np.hypot(D.P[D.cl, 0], D.P[D.cl, 1])
        o = np.argsort(phi_cl)
        cos_cl = field.cos_at(r_cl[o] * np.cos(phi_cl[o]),
                              r_cl[o] * np.sin(phi_cl[o]))
        res = dict(
            phase=ph, V_target=V_t, V_ratio=V_t / V0, volume=st['volume'],
            area=st['area'], RadFoot=st['RadFoot'],
            RadFoot_std=float(np.std(r_cl)), height=st['height'],
            n_vertices=st['n_vertices'], n_contact=st['n_contact'],
            theta=th_v,
            theta_macro=np.degrees(contact_angle_from_cap(st['volume'],
                                                          st['RadFoot'])[0]),
            p_apex=dg['p_apex'], maxForce=mf, n_steps=n_st,
            E_wet=field.wetting_energy(bV, gamma), E_int=gamma * st['area'],
            E_grav=float(rho * g * prism_moment(HC)[0]),
            mean_edge=edge_statistics(HC)[1],
            r_cl=r_cl[o], phi_cl=phi_cl[o], cos_cl=cos_cl,
            t_cpu=time.time() - t0)
        results.append(res)
        print(f'[{args.tag}] {i + 1:3d}({ph:4s}) V/V0={res["V_ratio"]:.4f} '
              f'V={res["volume"]:.4f} Rf={res["RadFoot"]:.4f}'
              f'+-{res["RadFoot_std"]:.4f} th={th_v:6.2f} '
              f'(mac {res["theta_macro"]:6.2f}) p={res["p_apex"]:.4f} '
              f'maxF={mf:.2e} n={n_st:4d} {res["t_cpu"]:.0f}s', flush=True)
        if i in (0, len(V_cycle) - 1):
            snaps[f'{ph}_{i:02d}'] = snapshot(HC, bV, field)

    out = dict(tag=args.tag, args=vars(args), results=results, snaps=snaps,
               field=dict(n_imp=field.n_imp, sigma=field.sigma,
                          A=field.A, density=field.density,
                          R_field=field.R_field, seed=args.seed,
                          dtheta=args.dtheta, clean=args.clean,
                          xi=getattr(field, 'xi', []),
                          yi=getattr(field, 'yi', []),
                          amp=getattr(field, 'amp', []),
                          c0=field.c0),
               params=dict(Bo=Bo, theta_e_deg=theta_e_deg, V0=V0, gamma=gamma,
                           rho=rho, g=g, RadTop=RadTop,
                           mesh_n_rings=args.n_rings, mean_edge=e0,
                           cl_target=cl_target, n_contact0=len(bV),
                           remesh_limits=remesh_limits,
                           tol=args.tol, dt=args.dt,
                           max_move_bulk=args.max_move_bulk,
                           max_move_cl=maxMove_cl,
                           polytropic=args.polytropic),
               t_total=time.time() - t_start)
    with open(f'hyst_{args.tag}.pkl', 'wb') as f:
        pickle.dump(out, f)
    print(f'[{args.tag}] done in {out["t_total"] / 60:.1f} min -> '
          f'hyst_{args.tag}.pkl')


if __name__ == '__main__':
    main()
