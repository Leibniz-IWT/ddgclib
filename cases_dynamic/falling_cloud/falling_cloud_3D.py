"""A spherical cloud of N unresolved particles settling in a closed box.

Stage 1 of the falling cloud of Metzger, Nicolas and Guazzelli (J. Fluid
Mech. 580, 2007): the initial velocity of the cloud.  Fluid parcels and
particles advance in one explicit step from the state at time n, with the
coupler of ``PRESETS['falling_cloud_3D']`` (two-way, exponential drag
update, pressure-gradient force, Wendland C2 transfer kernel of radius
--kernel-radius, regularized-Stokeslet self correction):

    m_i du_i/dt = F_stress_i - sum_p w_pi D_p
    m_p dv_p/dt = m_p g + F_p + D_p + contact forces
    D_p = c' (u_f(x_p) - v_p),  u_f(x_p) = sum_i w_pi u_i,  c' = c / (1 - c M)

Reference (Metzger et al. 2007, p. 285, after Eq. 2.2): in unbounded
Stokes flow a spherical cloud of N point forces F of radius R0 settles,
on top of the velocity U0 of an isolated particle, at

    V0 = N F / (5 pi mu R0)

(the Hadamard-Rybczynski velocity of a drop of the same viscosity).  In
the closed cube the walls slow it down to r(R0 / L) V0, with r the ratio
recorded for a uniformly forced sphere at the box center by the
independent staggered-grid Stokes solver of study 04
(manuscripts/single_phase/04_fluid_particle_system/data/
ref_box_stokes.json, 128^3 cells).  Reported: the cloud velocity
V = <v_p> - U0 against both, the contacts found, the momentum exchange and
the cost per step.

    python cases_dynamic/falling_cloud/falling_cloud_3D.py          # ~8 min
    python cases_dynamic/falling_cloud/falling_cloud_3D.py --transfer idw
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, 'fig')
_RESULTS = os.path.join(_HERE, 'results')

# Physics (SI): glass beads in glycerol, closed 1 cm cube
RHO_F = 1260.0
MU = 1.41
RHO_P = 2500.0
G = 9.81
L = 0.01

# Recorded r(R0 / L) of the closed-cube Stokes reference (study 04, n = 128;
# file and solver named in the module docstring)
_REF_R = (0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
_REF_RATIO = (0.91577, 0.83718, 0.68232, 0.53594, 0.40315, 0.28768, 0.19195)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--transfer', choices=('preset', 'idw'), default='preset',
                   help="'idw': inverse-distance weights, no self correction")
    p.add_argument('--refinement', type=int, default=3,
                   help='box refinement (3: 1241 vertices, lattice L/8)')
    p.add_argument('--n-particles', type=int, default=300)
    p.add_argument('--cloud-radius', type=float, default=0.25,
                   help='R0 / L')
    p.add_argument('--volume-fraction', type=float, default=0.04,
                   help='N (a / R0)^3, sets the particle radius a '
                        '(Metzger set A: 0.04)')
    p.add_argument('--kernel-radius', type=float, default=1.5e-3,
                   help='kernel support radius [m]')
    p.add_argument('--contact-stiffness', type=float, default=0.05,
                   help='linear contact spring k_n [N/m]: soft, so that a '
                        'contact lasts many fluid steps')
    p.add_argument('--t-end', type=float, default=0.3,
                   help='end time in viscous times rho_f L^2 / mu; the '
                        'cloud velocity is the mean over the last third')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--record-every', type=int, default=5)
    p.add_argument('--no-anim', action='store_true')
    return p.parse_args(argv)


def cloud_positions(n: int, R0: float, a: float, center: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """*n* centers uniform in the ball of radius R0 - a, no two closer than
    2.5 a (random sequential addition)."""
    pts: list[np.ndarray] = []
    while len(pts) < n:
        x = rng.uniform(-1.0, 1.0, 3) * (R0 - a)
        if x @ x > (R0 - a)**2:
            continue
        if all(np.linalg.norm(x - y) > 2.5 * a for y in pts):
            pts.append(x)
    return center + np.array(pts)


def main(argv: list[str] | None = None) -> dict:
    a = parse_args(argv)
    from hyperct.ddg import compute_vd

    from ddgclib.data import StateHistory
    from ddgclib.dem import (ContactDetector, LinearSpringDashpot, Particle,
                             ParticleSystem, dem_step)
    from ddgclib.eos import TaitMurnaghan
    from ddgclib.geometry.domains import box
    from ddgclib.initial_conditions import (
        CompositeIC, DualVolumeMass, UniformPressure, ZeroVelocity,
    )
    from ddgclib.methods import PRESETS, record_methods
    from ddgclib.operators.stress import cache_dual_volumes

    methods = PRESETS['falling_cloud_3D']
    if a.transfer == 'idw':
        methods = methods.replace(
            particle_transfer='idw', particle_self_correction=None,
            label=methods.label + ' --transfer idw')
    kernel = methods.particle_transfer == 'kernel'
    tag = (f'falling_cloud_3D_N{a.n_particles}_r{a.refinement}_'
           + (f'k{a.kernel_radius * 1e3:g}mm' if kernel else 'idw'))
    out = os.path.join(_RESULTS, tag)
    os.makedirs(out, exist_ok=True)
    os.makedirs(_FIG, exist_ok=True)

    # --- fluid: closed cube at rest, reduced pressure (settling case) ---
    res = box(Lx=L, Ly=L, Lz=L, refinement=a.refinement, flow_axis=2)
    HC, bV = res.HC, res.bV
    for v in HC.V:
        v.boundary = v in bV
    compute_vd(HC, method='barycentric')
    cache_dual_volumes(HC, 3)
    edges = [float(np.linalg.norm(v.x_a[:3] - nb.x_a[:3]))
             for v in HC.V for nb in v.nn]
    h_mean, h_min = float(np.mean(edges)), float(min(edges))
    c0 = 4.0 * MU / (RHO_F * h_mean)
    eos = TaitMurnaghan(rho0=RHO_F, P0=0.0, K=RHO_F * c0**2, n=1.0)
    ZeroVelocity(dim=3).apply(HC, bV)
    UniformPressure(P0=0.0).apply(HC, bV)
    methods.integrate(HC, bV, lambda v: np.zeros(3), dt=0.0, n_steps=1)
    CompositeIC(DualVolumeMass(rho=RHO_F)).apply(HC, bV)
    dt = min(0.25 * h_min / c0, 0.1 * RHO_F * h_min**2 / MU)
    t_visc = RHO_F * L**2 / MU
    n_steps = int(np.ceil(a.t_end * t_visc / dt))

    # --- particles: a spherical cloud at the box center ---
    R0 = a.cloud_radius * L
    rad = R0 * (a.volume_fraction / a.n_particles)**(1.0 / 3.0)
    rng = np.random.default_rng(a.seed)
    X0 = cloud_positions(a.n_particles, R0, rad, np.full(3, 0.5 * L), rng)
    ps = ParticleSystem(dim=3, gravity=np.array([0.0, 0.0, -G]))
    for x in X0:
        # a copy: Particle.sphere keeps the array it is given as x_a
        ps.add(Particle.sphere(x=x.copy(), radius=rad, rho_s=RHO_P, dim=3))
    R_k = a.kernel_radius if kernel else None
    coupler = methods.particle_coupler(HC, ps, mu=MU, rho_f=RHO_F,
                                       kernel_radius=R_k)
    dudt_fn = methods.dudt_fn(HC, mu=MU, pressure_model=eos, coupler=coupler)
    detector = ContactDetector(ps)
    contact = LinearSpringDashpot(k_n=a.contact_stiffness, c_n=0.0,
                                  k_t=0.0, c_t=0.0, mu_friction=0.0)

    m_p = ps.particles[0].m
    V_p = 4.0 / 3.0 * np.pi * rad**3
    F = (m_p - RHO_F * V_p) * G                 # net weight per particle
    c = 6.0 * np.pi * MU * rad
    U0 = F / c                                   # isolated Stokes velocity
    V0 = a.n_particles * F / (5.0 * np.pi * MU * R0)   # Metzger p. 285
    ratio = float(np.interp(a.cloud_radius, _REF_R, _REF_RATIO))
    t_contact = np.pi * np.sqrt(0.5 * m_p / a.contact_stiffness)
    prm = dict(refinement=a.refinement, n_vertices=sum(1 for _ in HC.V),
               h_mean=h_mean, h_min=h_min, c0=c0, dt=dt, n_steps=n_steps,
               L=L, rho_f=RHO_F, mu=MU, rho_p=RHO_P, g=G,
               n_particles=a.n_particles, R0=R0, particle_radius=rad,
               volume_fraction=a.volume_fraction, kernel_radius=R_k,
               contact_stiffness=a.contact_stiffness,
               contact_time_over_dt=t_contact / dt, seed=a.seed,
               cM=(c * 1536 / 715 / (6 * np.pi * MU * R_k) if kernel
                   else 0.0))
    print(methods.describe())
    print(f"mesh {prm['n_vertices']} vertices, h_mean {h_mean:.3e} m, R0/h "
          f"{R0 / h_mean:.2f}; N {a.n_particles}, a {rad:.3e} m, U0 "
          f"{U0:.3e} m/s, V0 {V0:.3e} m/s = {V0 / U0:.1f} U0, box ratio "
          f"{ratio:.4f}; Re_cloud {RHO_F * V0 * R0 / MU:.2e}; dt {dt:.3e} s, "
          f"{n_steps} steps")

    history = StateHistory(fields=['u', 'p'], record_every=a.record_every,
                           save_dir=os.path.join(out, 'snapshots'))
    rows = []
    n_contact_steps, max_contacts = 0, 0
    timing = {'coupling': 0.0, 'fluid': 0.0, 'particles': 0.0}
    t, t0 = 0.0, time.time()
    for n in range(n_steps):
        s0 = time.perf_counter()
        coupler.fluid_to_particle(dt)
        coupler.particle_to_fluid(dt)
        s1 = time.perf_counter()
        methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=1,
                          pressure_model=eos)
        s2 = time.perf_counter()
        dem_step(ps, detector, contact, dt=dt, dim=3,
                 method='symplectic_euler',
                 external_forces_fn=coupler.get_external_forces_fn())
        n_c = len(detector.detect())
        s3 = time.perf_counter()
        timing['coupling'] += s1 - s0
        timing['fluid'] += s2 - s1
        timing['particles'] += s3 - s2
        n_contact_steps += n_c > 0
        max_contacts = max(max_contacts, n_c)
        t += dt
        if n % a.record_every == 0 or n == n_steps - 1:
            w = np.array([p.u[2] for p in ps.particles])
            exch = (sum(v.dem_feedback_force for v in HC.V)
                    + sum(coupler.drag_forces.values()))
            rows.append(dict(
                t=t, t_visc=t / t_visc, V_over_V0=(-w.mean() - U0) / V0,
                w_std_over_V0=float(w.std()) / V0, contacts=n_c,
                exchange_over_NF=float(np.abs(exch).max())
                / (a.n_particles * F)))
            if len(rows) % 10 == 1:
                print(f"  t {t / t_visc:.3f} t_visc: V/V0 "
                      f"{rows[-1]['V_over_V0']:.4f}, contacts {n_c}",
                      flush=True)
        history.callback(n, t, HC, bV)
    wall = time.time() - t0

    # mean and spread over the last third (the acoustic mode of the box
    # still rings at 0.15 viscous times)
    tail = [r['V_over_V0'] for r in rows[-max(1, len(rows) // 3):]]
    V = float(np.mean(tail))
    X1 = np.array([p.x_a[:3] for p in ps.particles])
    summary = dict(
        preset='falling_cloud_3D', transfer=methods.particle_transfer,
        self_correction=methods.particle_self_correction,
        U0=U0, V0_unbounded=V0, box_ratio_reference=ratio,
        V_over_V0=V, V_over_V0_std_last_third=float(np.std(tail)),
        V_over_box_reference=V / ratio,
        fall_over_R0=float((X0[:, 2] - X1[:, 2]).mean() / R0),
        steps_with_contact=int(n_contact_steps), max_contacts=int(max_contacts),
        exchange_residual_max_over_NF=max(r['exchange_over_NF'] for r in rows),
        wall_time_s=wall, seconds_per_step=wall / n_steps,
        seconds_per_step_split={k: v / n_steps for k, v in timing.items()},
        **{f'param_{k}': v for k, v in prm.items()})
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out, 'timeseries.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez(os.path.join(out, 'particles.npz'), x0=X0, x1=X1,
             u1=np.array([p.u[:3] for p in ps.particles]))
    record_methods(os.path.join(out, 'methods.json'), methods, HC,
                   extra=dict(prm, t_end_viscous=a.t_end,
                              record_every=a.record_every))
    _plot(rows, X1, np.array([p.u[2] for p in ps.particles]), U0, V0, ratio,
          tag)
    if not a.no_anim:
        from ddgclib.visualization import dynamic_plot_fluid
        try:
            dynamic_plot_fluid(history, HC, bV=bV,
                               save_path=os.path.join(_FIG, f'{tag}.mp4'))
        except Exception as e:  # noqa: BLE001 - the animation is optional
            print(f"  animation skipped ({type(e).__name__}: {e})")
    return summary


def _plot(rows: list[dict], X: np.ndarray, w: np.ndarray, U0: float,
          V0: float, ratio: float, tag: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.4))
    sc = a1.scatter(X[:, 0] / L, X[:, 2] / L, c=(-w - U0) / V0, s=6,
                    cmap='viridis')
    a1.set_aspect('equal')
    a1.set_xlabel('x / L')
    a1.set_ylabel('z / L')
    fig.colorbar(sc, ax=a1, label=r'$(v_p - U_0) / V_0$')
    t = [r['t_visc'] for r in rows]
    a2.axhline(1.0, color='k', ls=':', lw=1.0, label='unbounded, Metzger')
    a2.axhline(ratio, color='k', ls='--', lw=1.0, label='closed box, reference')
    a2.plot(t, [r['V_over_V0'] for r in rows], color='tab:orange', lw=1.5,
            marker='o', ms=3, label='cloud, this run')
    a2.set_xlabel(r'$t\,\mu/(\rho_f L^2)$')
    a2.set_ylabel(r'$V / V_0$')
    a2.set_ylim(0.0, 1.1)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, f'{tag}.png'), dpi=150)
    plt.close(fig)
    print(f"  -> fig/{tag}.png")


if __name__ == '__main__':
    main()
