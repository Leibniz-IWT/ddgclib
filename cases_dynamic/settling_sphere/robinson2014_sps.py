"""Single particle sedimentation (SPS) of Robinson et al. (2014), like for like.

Robinson, Ramaioli, Luding, Int. J. Multiphase Flow 59 (2014) 121-134,
Sect. 4 and 5, Table 1 (p. 125, 126): a glass bead (d = 0.1 mm,
rho_p = 2500) is released from rest at 0.8 of the height of a 4 x 4 x 6 mm
column of water (rho 1000, mu 8.9e-4) or water-glycerol (rho 1150,
mu 8.9e-3) and settles under Stokes drag.  Reference, their Eq. (35):

    v(t) = u_t (1 - exp(-t / t_d)),  u_t = (rho_p - rho_f) V g / b,
    b = 3 pi mu d,  t_d = m / b.

They report (p. 127, 128, Figs. 4 and 5): error below 1 % after about t_d
(Fig. 4 spans 10 t_d), and in water a terminal velocity averaged over
0.34 s that is 0.2 % (mean) +- 0.8 % (standard deviation) off Eq. (35) at
h/d = 6, with the two-way coupling raising it by 1 to 2 % from h/d = 6 to 2.
h is their SPH smoothing length; their coupling kernel has the radius 2 h.

Here: the same particle, fluids and column, joint explicit step of the
settling case (``settling_sphere_3D.py`` module docstring), two-way,
exponential drag update, pressure-gradient force.  Differences, all
stated in the README: the side walls are no-slip mesh walls (theirs are
periodic), the top is a no-slip wall (theirs is not described), and the
fluid carries the reduced pressure (theirs the hydrostatic pressure; the
coupler adds the hydrostatic buoyancy -rho_f V_p g exactly).  The kernel
radius is given in particle diameters, --kernel-radius-d 12 is the 2 h of
their h/d = 6.

    python cases_dynamic/settling_sphere/robinson2014_sps.py --fluid water
    python cases_dynamic/settling_sphere/robinson2014_sps.py --fluid glycerol \\
        --t-end 0.5 --self-correction preset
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

# Table 1 of Robinson et al. (2014), p. 125 (SI units)
FLUIDS = {'water': (1000.0, 8.9e-4), 'glycerol': (1150.0, 8.9e-3)}
W, H = 4e-3, 6e-3        # column width (x, y) and height (z)
D = 1e-4                 # particle diameter
RHO_P = 2500.0
G = 9.81
Z0 = 0.8 * H             # release height
XY0 = (2.13e-3, 1.91e-3)  # off the column axis, off every vertex line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--fluid', choices=sorted(FLUIDS), default='water')
    p.add_argument('--preset', choices=('settling_sphere_3D',
                                        'settling_sphere_3D_kernel'),
                   default='settling_sphere_3D_kernel')
    p.add_argument('--kernel-radius-d', type=float, default=12.0,
                   help='kernel support radius in particle diameters')
    p.add_argument('--self-correction', choices=('preset', 'none', 'oseen'),
                   default='none',
                   help="'preset' keeps the regularized-Stokeslet correction "
                        "of the kernel preset (steady Stokes self-mobility); "
                        "'oseen' uses the steady Oseen self-mobility at the "
                        "kernel Reynolds number")
    p.add_argument('--refinement', type=int, default=3,
                   help='3: cells 0.5 x 0.5 x 0.75 mm (1241 vertices)')
    p.add_argument('--t-end', type=float, default=0.4, help='end time [s]')
    p.add_argument('--t-avg', type=float, default=0.34,
                   help='averaging window at the end [s] (theirs: 0.34 s)')
    p.add_argument('--record-every', type=int, default=10)
    p.add_argument('--no-anim', action='store_true')
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    a = parse_args(argv)
    from hyperct.ddg import compute_vd

    from ddgclib.data import StateHistory
    from ddgclib.dem import (ContactDetector, HertzContact, Particle,
                             ParticleSystem, dem_step)
    from ddgclib.eos import TaitMurnaghan
    from ddgclib.geometry.domains import box
    from ddgclib.initial_conditions import (
        CompositeIC, DualVolumeMass, UniformPressure, ZeroVelocity,
    )
    from ddgclib.methods import PRESETS, record_methods
    from ddgclib.operators.stress import cache_dual_volumes

    rho_f, mu = FLUIDS[a.fluid]
    nu = mu / rho_f
    methods = PRESETS[a.preset]
    kernel = methods.particle_transfer == 'kernel'
    if kernel and a.self_correction != 'preset':
        methods = methods.replace(particle_self_correction={
            'none': None, 'oseen': 'regularized_oseenlet'}[a.self_correction])
    methods = methods.replace(label='cases_dynamic/settling_sphere/'
                              'robinson2014_sps.py, preset ' + a.preset)
    tag = f'robinson2014_sps_{a.fluid}_r{a.refinement}_' + (
        f'k{a.kernel_radius_d:g}d' if kernel else 'idw')
    if methods.particle_self_correction is not None:
        tag += {'regularized_stokeslet': '_sc',
                'regularized_oseenlet': '_osc'}[methods.particle_self_correction]
    out = os.path.join(_RESULTS, tag)
    os.makedirs(out, exist_ok=True)
    os.makedirs(_FIG, exist_ok=True)

    res = box(Lx=W, Ly=W, Lz=H, refinement=a.refinement, flow_axis=2)
    HC, bV = res.HC, res.bV
    for v in HC.V:
        v.boundary = v in bV
    compute_vd(HC, method='barycentric')
    cache_dual_volumes(HC, 3)
    edges = [float(np.linalg.norm(v.x_a[:3] - nb.x_a[:3]))
             for v in HC.V for nb in v.nn]
    h_mean, h_min = float(np.mean(edges)), float(min(edges))

    b = 3.0 * np.pi * mu * D
    V_p = np.pi * D**3 / 6.0
    m_p = RHO_P * V_p
    u_t = (RHO_P - rho_f) * V_p * G / b          # Eq. (35)
    t_d = m_p / b
    # numerical sound speed: the viscous rule of the settling case, at least
    # twice the particle speed (the fluid moves much slower than that)
    c0 = max(4.0 * nu / h_mean, 2.0 * u_t)
    eos = TaitMurnaghan(rho0=rho_f, P0=0.0, K=rho_f * c0**2, n=1.0)
    dt = min(0.25 * h_min / c0, 0.1 * h_min**2 / nu, 0.1 * h_min / u_t)
    n_steps = int(np.ceil(a.t_end / dt))

    ZeroVelocity(dim=3).apply(HC, bV)
    UniformPressure(P0=0.0).apply(HC, bV)
    methods.integrate(HC, bV, lambda v: np.zeros(3), dt=0.0, n_steps=1)
    CompositeIC(DualVolumeMass(rho=rho_f)).apply(HC, bV)

    ps = ParticleSystem(dim=3, gravity=np.array([0.0, 0.0, -G]))
    part = ps.add(Particle.sphere(x=np.array([*XY0, Z0]), radius=D / 2,
                                  rho_s=RHO_P, dim=3))
    R_k = a.kernel_radius_d * D if kernel else None
    coupler = methods.particle_coupler(HC, ps, mu=mu, rho_f=rho_f,
                                       kernel_radius=R_k)
    dudt_fn = methods.dudt_fn(HC, mu=mu, pressure_model=eos, coupler=coupler)
    print(methods.describe())
    print(f"{a.fluid}: {sum(1 for _ in HC.V)} vertices, h_mean {h_mean:.3e} "
          f"m, h_mean/d {h_mean / D:.2f}, kernel radius "
          f"{R_k if R_k else 0:.3e} m; u_t {u_t:.4e} m/s, t_d {t_d:.3e} s, "
          f"Re_p {rho_f * u_t * D / mu:.3f}; dt {dt:.3e} s = "
          f"{dt / t_d:.2f} t_d, {n_steps} steps")

    detector, contact = ContactDetector(ps), HertzContact()
    history = StateHistory(fields=['u', 'p'], record_every=a.record_every,
                           save_dir=os.path.join(out, 'snapshots'))
    rows = []
    t, t0 = 0.0, time.time()
    for n in range(n_steps):
        coupler.fluid_to_particle(dt)
        coupler.particle_to_fluid(dt)
        methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=1,
                          pressure_model=eos)
        dem_step(ps, detector, contact, dt=dt, dim=3,
                 method='symplectic_euler',
                 external_forces_fn=coupler.get_external_forces_fn())
        t += dt
        ref = u_t * (1.0 - np.exp(-t / t_d))
        rows.append(dict(t=t, t_over_td=t / t_d, z_p=float(part.x_a[2]),
                         w_p=float(part.u[2]), v_over_ut=-part.u[2] / u_t,
                         error=(-part.u[2] - ref) / ref))
        history.callback(n, t, HC, bV)
        if part.x_a[2] < 0.2 * H:
            print(f"  particle near the bottom at t = {t:.3f} s: stop")
            break
    wall = time.time() - t0

    err = np.array([r['error'] for r in rows])
    tt = np.array([r['t'] for r in rows])
    win = tt >= tt[-1] - a.t_avg
    u_f = coupler.interpolated_fluid_velocity(part)
    summary = dict(
        case='robinson2014_sps', fluid=a.fluid, preset=a.preset,
        transfer=methods.particle_transfer,
        self_correction=methods.particle_self_correction,
        kernel_radius=R_k, kernel_radius_over_d=a.kernel_radius_d if kernel
        else None, refinement=a.refinement,
        n_vertices=sum(1 for _ in HC.V), h_mean=h_mean, h_mean_over_d=h_mean
        / D, u_t=u_t, t_d=t_d, Re_p=rho_f * u_t * D / mu,
        Re_kernel=rho_f * u_t * (R_k or h_mean) / mu, dt=dt, dt_over_td=dt
        / t_d, c0=c0, n_steps=len(rows), t_end=tt[-1], wall_time_s=wall,
        window_s=[float(tt[win][0]), float(tt[-1])],
        terminal_error_mean=float(err[win].mean()),
        terminal_error_std=float(err[win].std()),
        error_at_10_td=float(np.interp(10 * t_d, tt, err)),
        fluid_velocity_at_particle_over_ut=float(-u_f[2] / u_t),
        fall_distance=float(Z0 - rows[-1]['z_p']))
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out, 'timeseries.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    record_methods(os.path.join(out, 'methods.json'), methods, HC,
                   extra=dict(summary, preset=a.preset))
    _plot(rows, tag, summary)
    if not a.no_anim:
        from ddgclib.visualization import dynamic_plot_fluid
        try:
            dynamic_plot_fluid(history, HC, bV=bV,
                               save_path=os.path.join(_FIG, f'{tag}.mp4'))
        except Exception as e:  # noqa: BLE001 - the animation is optional
            print(f"  animation skipped ({type(e).__name__}: {e})")
    return summary


def _plot(rows: list[dict], tag: str, s: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = np.array([r['t'] for r in rows])
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.axhline(0.0, color='k', ls=':', lw=1.0)
    ax.axhspan(-1.0, 1.0, color='0.9', label='Robinson et al.: 1 %')
    ax.plot(t, 100 * np.array([r['error'] for r in rows]),
            color='tab:orange', lw=1.5, label='this run')
    ax.set_xlabel('t [s]')
    ax.set_ylabel('error against Eq. (35) [%]')
    ax.set_title(f"{s['fluid']}, {s['transfer']}"
                 + (', corrected' if s['self_correction'] else ''),
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, f'{tag}_error.png'), dpi=150)
    plt.close(fig)
    print(f"  -> fig/{tag}_error.png")


if __name__ == '__main__':
    main()
