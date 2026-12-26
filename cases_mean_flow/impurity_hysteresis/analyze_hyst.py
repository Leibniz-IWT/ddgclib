#!/usr/bin/env python3
"""Analysis and figures for the strong-impurity hysteresis runs.

Reads the hyst_<tag>.pkl files written by imp_hyst_strong.py and writes

  fig_theta_rf.pdf      the hysteresis loops in the (R_f, theta) plane,
                        one panel per impurity strength, with the
                        clean-surface axisymmetric branch overlaid
  fig_branches.pdf      R_f and theta against V/V0 (the loop in time)
  fig_pv.pdf            the p-V diagram of the cycle and its loop area
  fig_landscape_<t>.pdf the impurity landscape the contact line sees
  fig_3d_<t>.pdf        the drop and its contact line in a local minimum
  fig_scaling.pdf       Delta theta against the Joanny-de Gennes
                        combination A sqrt(rho) sigma
  hyst_summary.json     every analysis number (used by the LaTeX report)

Conventions
-----------
* theta_a (advancing) is the largest apparent contact angle on the
  advancing branch, theta_r (receding) the smallest on the receding
  branch; both are read at the volume where the contact line has
  advanced / receded least, i.e. where the pinning is strongest.
* the dissipated work is the area of the p-V loop, W = oint p dV.
* A_eff = A sqrt(pi rho sigma^2) is the rms fluctuation of cos(theta_e)
  that a point on the substrate sees (the Joanny-de Gennes combination).
"""
import json
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')
sys.path.insert(0, '/agent/cases_mean_flow/impurity_hysteresis')

plt.rcParams.update({
    'text.usetex': True,
    'font.size': 9,
    'axes.linewidth': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.frameon': False,
    'figure.dpi': 140,
})

BLUE = '#1f77b4'
RED = '#d62728'
GREY = '#555555'

V0 = 0.2431938781605427      # spherical_cap_volume(1, pi/4)
BO = 0.4


# ------------------------------------------------------------------
def field_theta_eff(run, n=300):
    """Effective Young angle of an impurity realisation.

    A Poisson field of +-A patches has a non-zero mean over the wetted
    disk, of order A/sqrt(n_wetted); for the weak fields used here that
    is ~0.4 deg, the same size as the pinning signal, so every
    comparison with a clean surface has to be made at
    theta_eff = arccos <cos theta_eq>_wet rather than at theta_0.
    """
    import imp_hyst_strong as ihs
    f = run['field']
    if f['clean']:
        return float(np.degrees(np.arccos(f['c0'])))
    field = ihs.ImpurityField(f['R_field'], f['density'], f['dtheta'],
                              f['sigma'], seed=f['seed'])
    Rf = np.mean([r['RadFoot'] for r in run['results']])
    g = np.linspace(-Rf, Rf, n)
    X, Y = np.meshgrid(g, g)
    C = field.cos_at(X.ravel(), Y.ravel()).reshape(X.shape)
    wet = np.hypot(X, Y) < Rf
    return float(np.degrees(np.arccos(np.clip(C[wet].mean(), -1, 1))))


def load(tag):
    with open(f'hyst_{tag}.pkl', 'rb') as f:
        return pickle.load(f)


def split(run):
    """Advancing / receding branch arrays of a run."""
    res = run['results']
    V = np.array([r['V_ratio'] for r in res])
    ph = np.array([r['phase'] for r in res])
    up = ph == 'up'
    return dict(V=V, up=up, dn=~up,
                Rf=np.array([r['RadFoot'] for r in res]),
                Rfstd=np.array([r['RadFoot_std'] for r in res]),
                th=np.array([r['theta'] for r in res]),
                thmac=np.array([r['theta_macro'] for r in res]),
                p=np.array([r['p_apex'] for r in res]),
                vol=np.array([r['volume'] for r in res]),
                area=np.array([r['area'] for r in res]),
                Ewet=np.array([r['E_wet'] for r in res]),
                Eint=np.array([r['E_int'] for r in res]),
                Egrav=np.array([r['E_grav'] for r in res]),
                maxF=np.array([r['maxForce'] for r in res]),
                nsteps=np.array([r['n_steps'] for r in res]),
                ncl=np.array([r['n_contact'] for r in res]))


def branch_gap(vol, up, dn, y):
    """Branch separation |y_up - y_dn| at equal *actual* volume.

    Comparing at equal target volume would be wrong: on the unloading
    branch the drop lags the target (the soft breathing mode of the
    polytropic pressure law relaxes more slowly than the shape modes),
    so the two branches sit at different actual volumes.  Interpolating
    on the actual volume removes that lag to first order.
    """
    iu = np.argsort(vol[up])
    vu, yu = vol[up][iu], y[up][iu]
    idn = np.argsort(vol[dn])
    vd, yd = vol[dn][idn], y[dn][idn]
    if len(vd) < 2:
        return 0.0
    lo, hi = max(vu[0], vd[0]), min(vu[-1], vd[-1])
    if hi <= lo:
        return 0.0
    g = np.linspace(lo, hi, 400)
    return float(np.max(np.abs(np.interp(g, vu, yu) - np.interp(g, vd, yd))))


def hyst_metrics(run):
    """theta_a, theta_r, Delta theta, loop areas, work, ..."""
    d = split(run)
    # apparent advancing / receding angle, read where the branches
    # separate most at equal actual volume
    th_a = float(np.max(d['th'][d['up']])) if d['up'].any() else np.nan
    th_r = float(np.min(d['th'][d['dn']])) if d['dn'].any() else np.nan
    iu = np.argsort(d['vol'][d['up']])
    vu, yu = d['vol'][d['up']][iu], d['th'][d['up']][iu]
    idn = np.argsort(d['vol'][d['dn']])
    vd, yd = d['vol'][d['dn']][idn], d['th'][d['dn']][idn]
    lo, hi = max(vu[0], vd[0]) if len(vd) else 1, min(vu[-1], vd[-1]) if len(vd) else 0
    if hi > lo and len(vd) > 1:
        g = np.linspace(lo, hi, 400)
        du_ = np.interp(g, vu, yu)
        dd_ = np.interp(g, vd, yd)
        k = int(np.argmax(du_ - dd_))
        th_a, th_r = float(du_[k]), float(dd_[k])
    if not np.isfinite(th_r):
        th_r = np.nan
    # loop area in the (Rf, theta) plane, between the two branches over
    # the R_f range they share
    iu = np.argsort(d['Rf'][d['up']])
    idn = np.argsort(d['Rf'][d['dn']])
    Ru, Tu = d['Rf'][d['up']][iu], d['th'][d['up']][iu]
    Rd, Td = d['Rf'][d['dn']][idn], d['th'][d['dn']][idn]
    if len(Rd) < 2:
        area_rf = 0.0
    else:
        lo, hi = max(Ru[0], Rd[0]), min(Ru[-1], Rd[-1])
        area_rf = 0.0
        if hi > lo:
            g = np.linspace(lo, hi, 400)
            area_rf = float(np.trapz(np.abs(np.interp(g, Rd, Td)
                                            - np.interp(g, Ru, Tu)), g))
    # dissipated work: the p-V loop (p is the apex pressure of the
    # equilibrium state, V the volume of that state)
    vu, pu = d['vol'][d['up']], d['p'][d['up']]
    vd, pd = d['vol'][d['dn']], d['p'][d['dn']]
    if len(vd) < 2:
        w_pv = float('nan')
    else:
        lo, hi = max(vu.min(), vd.min()), min(vu.max(), vd.max())
        g = np.linspace(lo, hi, 400)
        w_pv = float(np.trapz(np.interp(g, vu, pu) - np.interp(g, vd, pd), g))
    # energy bookkeeping: E = gamma A_free - gamma int cos(theta_e) dA_wet
    #                       + rho g int z dV
    E = d['Eint'] + d['Ewet'] + d['Egrav']
    dE_cycle = float(E[-1] - E[0])
    E_big, E_small = float(np.max(E)), float(np.min(E))
    # wetted-area excursion over the cycle (for the scaling argument)
    dA_wet = float(np.max(d['Rf'] ** 2) - np.min(d['Rf'] ** 2)) * np.pi
    teff = field_theta_eff(run)
    return dict(
        theta_eff=teff,
        theta_a=th_a, theta_r=th_r, dtheta=th_a - th_r,
        theta_a_excess=th_a - teff,
        dcos=float(np.cos(np.radians(th_r)) - np.cos(np.radians(th_a))),
        Rf_gap=branch_gap(d['vol'], d['up'], d['dn'], d['Rf']),
        theta_gap=branch_gap(d['vol'], d['up'], d['dn'], d['th']),
        Rf_min=float(d['Rf'].min()), Rf_max=float(d['Rf'].max()),
        area_rf=area_rf, w_pv=w_pv,
        E0=float(E[0]), E_end=dE_cycle, E_big=E_big, E_small=E_small,
        dE_big_small=E_big - E_small, dA_wet=dA_wet,
        w_over_dE=w_pv / max(E_big - E_small, 1e-12),
        max_resid=float(d['maxF'].max()), mean_resid=float(d['maxF'].mean()),
        n_unconverged=int(np.sum(d['maxF'] > run['params']['tol'] * 1.0001)),
        max_steps=int(d['nsteps'].max()), n_contact=int(d['ncl'][0]),
        n_contact_min=int(d['ncl'].min()), n_contact_max=int(d['ncl'].max()),
        Rf_corr_max=float(d['Rfstd'].max()),
        volume_err_max=float(np.max(np.abs(
            np.array([r['volume'] / r['V_target'] - 1
                      for r in run['results']])))),
    )


def clean_reference():
    """Axisymmetric (Rf, theta, p) of the clean sessile drop vs volume."""
    from axisymmetric import sessile_drop
    out = []
    for Vt in np.linspace(1.0, 2.0, 21):
        s = sessile_drop(BO, np.radians(45), volume=Vt * V0)
        out.append((Vt, s['RadFoot'], 45.0, 2.0 / s['RadTop']))
    return np.array(out)


# ------------------------------------------------------------------
def fig_theta_rf(runs, summ, order):
    """One panel per impurity run: the loop + the clean branch."""
    ref = clean_reference()
    n = len(order)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.35 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.set_visible(False)
    for k, t in enumerate(order):
        ax = axes[k // ncol][k % ncol]
        d = split(runs[t])
        ax.plot(ref[:, 1], ref[:, 2], '-', color=GREY, lw=1.1, zorder=1,
                label='clean surface')
        ax.plot(d['Rf'][d['up']], d['th'][d['up']], 'o-', ms=3.2, lw=0.9,
                mfc=BLUE, mec=BLUE, color=BLUE, zorder=3, label='advancing')
        if d['dn'].any():
            ax.plot(d['Rf'][d['dn']], d['th'][d['dn']], '^-', ms=3.2, lw=0.9,
                    mfc=RED, mec=RED, color=RED, zorder=3, label='receding')
        else:
            ax.plot([], [], '^-', ms=3.2, lw=0.9, mfc=RED, mec=RED,
                    color=RED, label='receding (not relaxed)')
        f = runs[t]['field']
        teff = summ[t].get('theta_eff', 45.0)
        ax.axhline(teff, color='k', ls=':', lw=0.8, zorder=2)
        ax.text(0.695, teff + 0.25, rf'$\theta_{{\rm eff}}={teff:.1f}^\circ$',
                fontsize=6.5)
        ax.set_title(rf'$\Delta\theta={f["dtheta"]:.0f}^\circ$, '
                     rf'$\rho={f["density"]:g}/R^2$' + (
                         rf', $N_{{\rm steps}}='
                         f'{int(runs[t]["args"]["max_steps"])}$'), fontsize=8.5)
        ax.set_xlim(0.69, 0.92)
        ax.set_ylim(38, 52)
    for ax in axes[-1][:n]:
        ax.set_xlabel(r'contact radius $R_f/R$')
    for ax in axes[:, 0][:nrow]:
        ax.set_ylabel(r'apparent $\theta$ [deg]')
    axes[0][0].legend(loc='upper left', fontsize=7.5, handlelength=1.4)
    fig.tight_layout()
    fig.savefig('fig_theta_rf.pdf')
    plt.close(fig)


def fig_branches(runs, tag):
    """R_f and theta against V/V0 for one run (+ the clean reference)."""
    ref = clean_reference()
    d = split(runs[tag])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, y, lab in ((axes[0], d['Rf'], r'contact radius $R_f/R$'),
                       (axes[1], d['th'], r'apparent $\theta$ [deg]')):
        ax.plot(ref[:, 0], ref[:, 1] if y is d['Rf'] else ref[:, 2],
                '-', color=GREY, lw=1.1, zorder=1, label='clean surface')
        ax.plot(d['V'][d['up']], y[d['up']], 'o-', ms=3.5, lw=0.9,
                color=BLUE, zorder=3, label='advancing')
        ax.plot(d['V'][d['dn']], y[d['dn']], '^-', ms=3.5, lw=0.9,
                color=RED, zorder=3, label='receding')
        ax.set_ylabel(lab)
        ax.set_xlabel(r'volume $V/V_0$')
    axes[0].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig('fig_branches.pdf')
    plt.close(fig)


def fig_pv(runs, summ, tag):
    """p-V diagram of the cycle, with the loop area (dissipated work)."""
    ref = clean_reference()
    d = split(runs[tag])
    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    ax.plot(ref[:, 0] * V0, ref[:, 3], '-', color=GREY, lw=1.1,
            zorder=1, label='clean surface')
    ax.plot(d['vol'][d['up']], d['p'][d['up']], 'o-', ms=3.8, lw=0.9,
            color=BLUE, zorder=3, label='advancing')
    ax.plot(d['vol'][d['dn']], d['p'][d['dn']], '^-', ms=3.8, lw=0.9,
            color=RED, zorder=3, label='receding')
    # shade the loop between the branches
    lo = max(d['vol'][d['up']].min(), d['vol'][d['dn']].min())
    hi = min(d['vol'][d['up']].max(), d['vol'][d['dn']].max())
    g = np.linspace(lo, hi, 300)
    pu = np.interp(g, d['vol'][d['up']], d['p'][d['up']])
    pd = np.interp(g, d['vol'][d['dn']], d['p'][d['dn']])
    ax.fill_between(g, pd, pu, color='0.85', zorder=0)
    ax.annotate(rf'$W=\oint p\,\mathrm{{d}}V = {summ[tag]["w_pv"]:.4f}\,\gamma R^2$',
                xy=(0.97, 0.05), xycoords='axes fraction', ha='right',
                fontsize=8.5)
    ax.set_xlabel(r'drop volume $V$ [$R^3$]')
    ax.set_ylabel(r'apex pressure $p$ [$\gamma/R$]')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig('fig_pv.pdf')
    plt.close(fig)


def fig_landscape(run, tag):
    """cos(theta_e) along the contact line + the impurity map."""
    import imp_hyst_strong as ihs
    f = run['field']
    field = (ihs.CleanField(45.0) if f['clean'] else
             ihs.ImpurityField(f['R_field'], f['density'], f['dtheta'],
                               f['sigma'], seed=f['seed']))
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])

    ax = fig.add_subplot(gs[0])
    r0 = run['results'][0]
    o = np.argsort(r0['phi_cl'])
    ax.plot(np.degrees(r0['phi_cl'][o]), r0['cos_cl'][o], '-', color='0.25',
            lw=0.9, label=r'$V=V_0$ (start of the cycle)')
    rmax = max(run['results'], key=lambda r: r['V_ratio'])
    o = np.argsort(rmax['phi_cl'])
    ax.plot(np.degrees(rmax['phi_cl'][o]), rmax['cos_cl'][o], '-', color=BLUE,
            lw=1.1, label=r'$V=2V_0$ (advanced line)')
    ax.axhline(np.cos(np.radians(45)), color='k', ls='--', lw=0.8)
    ax.text(5, np.cos(np.radians(45)) + 0.035, r'$\cos\theta_0$ (clean)',
            fontsize=7.5)
    ax.axhline(np.cos(np.radians(45 - f['dtheta'])), color=RED, ls=':', lw=0.8)
    ax.axhline(np.cos(np.radians(45 + f['dtheta'])), color=RED, ls=':', lw=0.8)
    ax.text(5, np.cos(np.radians(45 - f['dtheta'])) + 0.03,
            r'impurity peaks $\theta_0\mp\Delta\theta$', fontsize=7.5,
            color=RED)
    ax.set_xlabel(r'azimuthal angle $\varphi$ [deg]')
    ax.set_ylabel(r'local $\cos\theta_{\rm eq}(\varphi)$')
    ax.set_ylim(-0.3, 1.05)
    ax.legend(loc='lower center', ncol=1, fontsize=7.5)

    ax = fig.add_subplot(gs[1])
    n = 240
    x = np.linspace(-1.1, 1.1, n)
    X, Y = np.meshgrid(x, x)
    C = field.cos_at(X.ravel(), Y.ravel()).reshape(X.shape)
    im = ax.contourf(X, Y, np.degrees(np.arccos(np.clip(C, -1, 1))), 24,
                     cmap='RdYlBu_r', vmin=0, vmax=90)
    for r in run['results'][::4]:
        ph = r['phi_cl']
        rr = r['r_cl']
        o = np.argsort(ph)
        ax.plot(rr[o] * np.cos(ph[o]), rr[o] * np.sin(ph[o]),
                color='k' if r['phase'] == 'up' else 'w', lw=0.7, alpha=0.8)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$x/R$')
    ax.set_ylabel(r'$y/R$')
    cb = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0, 30, 60, 90])
    cb.set_label(r'local $\theta_{\rm eq}$ [deg]')
    fig.tight_layout()
    fig.savefig(f'fig_landscape_{tag}.pdf')
    plt.close(fig)


def fig_3d(run, tag):
    """3D views of the drop and its contact line in a local minimum.

    The free surface is drawn with ``plot_trisurf`` (a real shaded
    triangulated surface, unlike a ``Poly3DCollection``, which matplotlib
    draws without depth sorting against the substrate and which is why
    earlier versions of this figure showed only the contact line and
    the impurity map).
    """
    import imp_hyst_strong as ihs
    f = run['field']
    field = (ihs.CleanField(45.0) if f['clean'] else
             ihs.ImpurityField(f['R_field'], f['density'], f['dtheta'],
                               f['sigma'], seed=f['seed']))
    keys = sorted(run['snaps'])
    fig = plt.figure(figsize=(7.4, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0])
    n = 140
    g = np.linspace(-1.05, 1.05, n)
    X, Y = np.meshgrid(g, g)
    C = np.degrees(np.arccos(np.clip(field.cos_at(X.ravel(), Y.ravel()),
                                     -1, 1))).reshape(X.shape)
    for j, k in enumerate(keys):
        s = run['snaps'][k]
        P, T, cl = s['P'], s['tris'], s['contact']
        ax = fig.add_subplot(gs[j], projection='3d')
        # matplotlib sorts 3D artists by depth itself and gets the
        # substrate/drop order wrong; drawing in artist order fixes it
        ax.computed_zorder = False
        ax.contourf(X, Y, C, 14, cmap='RdYlBu_r', vmin=0, vmax=90,
                    offset=0, zdir='z', alpha=0.95, zorder=1)
        # the droplet itself, shaded by height
        h = P[:, 2]
        hmax = max(h.max(), 1e-3)
        coll = ax.plot_trisurf(P[:, 0], P[:, 1], h, triangles=T, cmap='Blues',
                               vmin=-0.15 * hmax, vmax=1.05 * hmax,
                               alpha=0.92, linewidth=0, shade=True,
                               zorder=5, antialiased=True)
        try:
            coll._facecolors2d = coll._facecolors3d  # mpl quirk
        except AttributeError:
            pass
        o = np.argsort(np.arctan2(P[cl, 1], P[cl, 0]))
        ring = np.vstack([P[cl][o], P[cl][o][:1]])
        ax.plot(ring[:, 0], ring[:, 1], ring[:, 2] + 0.015, 'k-', lw=1.8,
                zorder=20)
        ax.set_box_aspect((1, 1, 0.42))
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(0, 0.62)
        ax.view_init(elev=22, azim=-62)
        ax.set_xlabel(r'$x/R$', labelpad=-7)
        ax.set_ylabel(r'$y/R$', labelpad=-7)
        ax.set_zlabel(r'$z/R$', labelpad=-9)
        st = run['results'][0 if k.endswith('00') else -1]
        ax.set_title(f'{k.replace("_", " ")}:  $V/V_0={st["V_ratio"]:.2f}$, '
                     rf'$R_f={st["RadFoot"]:.3f}$, $\theta={st["theta"]:.1f}^\circ$',
                     fontsize=8.5)
        ax.tick_params(pad=0)
    cbax = fig.add_axes([0.982, 0.18, 0.012, 0.58])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0, vmax=90),
        cmap='RdYlBu_r'), cax=cbax, ticks=[0, 30, 60, 90])
    cb.set_label(r'local $\theta_{\rm eq}$ [deg]', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.02, right=0.955, top=0.88, bottom=0.02,
                        wspace=0.02)
    fig.savefig(f'fig_3d_{tag}.pdf')
    plt.close(fig)


def fig_scaling(summ, runs):
    """Hysteresis against the Joanny-de Gennes combination."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for t, m in sorted(summ.items(), key=lambda kv: kv[1].get('dcos', 0)):
        f = runs[t]['field']
        if f['clean']:
            continue
        x = f['A'] * np.sqrt(f['density']) * f['sigma'] * np.sqrt(np.pi)
        amp = f['dtheta']
        col = BLUE if abs(amp - 15) < 1e-6 else (RED if abs(amp - 5) < 1e-6
               else ('#2ca02c' if abs(amp - 10) < 1e-6
               else ('#9467bd' if abs(amp - 8) < 1e-6 else '#8c564b')))
        axes[0].plot(x, m['dtheta'], 'o', ms=5, color=col,
                     mfc='w' if f['density'] != 50 else col)
        axes[1].plot(x, m['dcos'], 'o', ms=5, color=col,
                     mfc='w' if f['density'] != 50 else col)
    for ax, ylab in ((axes[0], r'$\Delta\theta=\theta_a-\theta_r$ [deg]'),
                     (axes[1], r'$\Delta\cos\theta$')):
        ax.set_xlabel(r'$A_{\rm eff}=A\sqrt{\pi\rho\sigma^2}$'
                      r'  (rms of $\cos\theta_{\rm eq}$)')
        ax.set_ylabel(ylab)
    g = np.linspace(0, 0.30, 20)
    axes[1].plot(g, g, 'k--', lw=0.9)
    axes[1].text(0.16, 0.10, r'$\Delta\cos\theta\sim A_{\rm eff}$', fontsize=8)
    axes[0].plot([], [], 'o', color=BLUE, label=r'$\Delta\theta=15^\circ$')
    axes[0].plot([], [], 'o', color=RED, label=r'$\Delta\theta=5^\circ$')
    axes[0].plot([], [], 'o', mfc='w', color='k', label=r'$\rho\ne50/R^2$')
    axes[0].legend(fontsize=7.5, loc='upper left')
    fig.tight_layout()
    fig.savefig('fig_scaling.pdf')
    plt.close(fig)




# ------------------------------------------------------------------
def write_tex(summ, runs, main_tag):
    """LaTeX macros (hyst_numbers.tex) and the results table."""
    m = summ[main_tag]
    f = runs[main_tag]['field']
    from axisymmetric import sessile_drop
    _te = field_theta_eff(runs[main_tag])
    _drf, _dth = [], []
    for r in runs[main_tag]['results']:
        if r['phase'] != 'up':
            continue
        s = sessile_drop(BO, np.radians(_te), volume=r['volume'])
        _drf.append(r['RadFoot'] - s['RadFoot'])
        _dth.append(r['theta'] - _te)
    adv_pin = (float(np.mean(_drf)) if _drf else 0.0,
               float(np.mean(_dth)) if _dth else 0.0)
    p = runs[main_tag]['params']
    r0 = runs[main_tag]['results'][0]
    d = split(runs[main_tag])
    # barrier and swept-impurity bookkeeping
    Aeff = f['A'] * np.sqrt(f['density'] * np.pi) * f['sigma']
    Rf2 = d['Rf'] ** 2
    dA_wet = np.pi * (Rf2.max() - Rf2.min())
    west = 2.0 * m['dcos'] * dA_wet
    eb = f['A'] * np.pi * f['sigma'] ** 2
    n_swept = f['density'] * dA_wet
    thmin = float(np.degrees(np.arccos(np.clip(r0['cos_cl'].max(), -1, 1))))
    thmax = float(np.degrees(np.arccos(np.clip(r0['cos_cl'].min(), -1, 1))))
    # the failure threshold: strongest A_eff with any unconverged point
    aeff = {t: runs[t]['field']['A'] * np.sqrt(runs[t]['field']['density'] * np.pi)
            * runs[t]['field']['sigma'] for t in summ
            if not runs[t]['field']['clean']}
    fail = [t for t in aeff if summ[t]['n_unconverged'] > 2]
    aeff_fail = min(aeff[t] for t in fail) if fail else float('nan')
    clrms_fail = max(summ[t]['Rf_corr_max'] for t in fail) if fail else float('nan')
    # slope of dcos against A_eff over the converged runs
    ok = [t for t in aeff if summ[t]['n_unconverged'] <= 2]
    xs = np.array([aeff[t] for t in ok])
    ys = np.array([-summ[t]['dcos'] for t in ok])
    slope = float(np.sum(xs * ys) / np.sum(xs * xs)) if len(ok) > 1 else float('nan')
    clean = [t for t in summ if runs[t]['field']['clean']]
    mc = summ[clean[0]] if clean else None

    def pct(x):
        return f'{100 * x:.1f}'

    L = {
        'tol': '1.5\\times10^{-3}',
        'volTolPct': pct(runs[main_tag]['args']['vol_tol']),
        'ncl': f'{m["n_contact"]}',
        'nvert': f'{runs[main_tag]["results"][0]["n_vertices"]}',
        'edgeMean': f'{p["mean_edge"]:.3f}',
        'polyK': f'{p["polytropic"]:.0f}',
        'rampSteps': f'{runs[main_tag]["args"]["ramp"]}',
        'dt': f'{p["dt"]:.3f}',
        'mmb': f'{p["max_move_bulk"]:.3f}',
        'remeshEvery': f'{runs[main_tag]["args"]["remesh_every"]}',
        'npts': f'{len(runs[main_tag]["results"])}',
        'nptsMain': f'{len(runs[main_tag]["results"])}',
        'sigmaVal': f'{f["sigma"]:.4f}',
        'sigmaOverEdge': f'{f["sigma"] / p["mean_edge"]:.2f}',
        'sigmaOverCl': f'{f["sigma"] * m["n_contact"] / (2 * np.pi * d["Rf"].mean()):.2f}',
        'mainTag': main_tag,
        'rhoMain': f'{f["density"]:g}',
        'dthetaMain': f'{m["dtheta"]:.1f}',
        'dthetaZero': f'{f["dtheta"]:.0f}',
        'dthetaOne': f'{f["dtheta"]:.0f}',
        'areaMain': f'{m["area_rf"]:.4f}',
        'wpvMain': f'{m["w_pv"]:.4f}',
        'wdissE': pct(m['w_over_dE']) + r'\%',
        'thetaA': f'{m["theta_a"]:.1f}',
        'thetaR': f'{m["theta_r"]:.1f}',
        'thminMain': f'{thmin:.0f}',
        'thmaxMain': f'{thmax:.0f}',
        'aeffMain': f'{Aeff:.3f}',
        'clrmsMain': f'{m["Rf_corr_max"]:.4f}',
        'clrmsEdges': f'{m["Rf_corr_max"] / p["mean_edge"]:.1f}',
        'dEbigsmall': f'{m["dE_big_small"]:.3f}',
        'westMain': f'{west:.4f}',
        'westerMain': f'{m["w_pv"] / west:.2f}',
        'ebMain': f'{eb:.5f}',
        'nimpSwept': f'{n_swept:.0f}',
        'westPerBar': f'{m["w_pv"] / max(n_swept * eb, 1e-12):.3f}',
        'aeffFail': f'{aeff_fail:.2f}',
        'clrmsFail': f'{clrms_fail:.3f}',
        'slopeCos': f'{slope:.2f}',
        'nconvMain': f'{len(runs[main_tag]["results"]) - m["n_unconverged"]}',
        'maxresMain': f'{m["max_resid"]:.1e}',
        'dthetaClean': f'{mc["dtheta"]:.2f}' if mc else '0.00',
        'maxStepsMain': f'{int(runs[main_tag]["args"]["max_steps"])}',
        'volLagPct': f'{100 * max(abs(r["volume"] / r["V_target"] - 1) for r in runs[main_tag]["results"]):.0f}',
        'dcosMain': f'{-m["dcos"] if m["dcos"] < 0 else m["dcos"]:.3f}',
        'slopeObs': f'{max(m["dcos"], -m["dcos"]) / max(Aeff, 1e-9):.1f}',
        'areaClean': f'{mc["area_rf"]:.4f}' if mc else '0.0000',
        'thetaEffDeg': f'{_te:.1f}',
        'advDrfR': f'{abs(adv_pin[0]):.3f}R',
        'advDtheta': f'{adv_pin[1]:.1f}',
        'westMain': f'{2.0 * max(m["dcos"], -m["dcos"]) * np.pi * (max(d["Rf"]) ** 2 - min(d["Rf"]) ** 2):.3f}',
        'rfExcess': f'{m["Rf_gap"] - (mc["Rf_gap"] if mc else 0.0):+.3f}R',
        'thExcess': (f'{m["theta_r"] - mc["theta_r"]:+.1f}' if mc else '0.0')
                    + r'$^\circ$',
        'wpvClean': f'{mc["w_pv"]:.5f}' if mc else '0.00000',
    }
    with open('hyst_numbers.tex', 'w') as fh:
        for k, v in L.items():
            fh.write('\\newcommand{\\%s}{%s}\n' % (k, v))

    # ---------------- results table -------------------------------
    rows = []
    for t in sorted(summ, key=lambda t: aeff.get(t, -1)):
        s = summ[t]
        g = runs[t]['field']
        if g['clean']:
            name = 'clean'
            lbl = '---'
            ae = 0.0
        else:
            lbl = (f'{g["dtheta"]:.0f}$^\circ$ & {g["density"]:g}')
            ae = aeff[t]
            name = t
        fmt = (lambda v, f: '--' if v != v else f % v)   # nan -> --
        rows.append(
            f'{lbl} & {ae:.3f} & {fmt(s["theta_a"], "%.1f")} & '
            f'{fmt(s["theta_r"], "%.1f")} & '
            f'{s["dtheta"]:.1f} & {s["area_rf"]:.3f} & {s["w_pv"]:.4f} & '
            f'{s["dE_big_small"]:.3f} & {100 * s["w_over_dE"]:.1f}\% & '
            f'{s["max_resid"]:.1e} & {len(runs[t]["results"]) - s["n_unconverged"]}'
            f'/{len(runs[t]["results"])}' + 2 * chr(92))
    hdr = (r'$\Delta\theta$ [$^\circ$] & $\rho$ [$/R^2$] & $A_{\rm eff}$ & '
           r'$\theta_a$ [$^\circ$] & $\theta_r$ [$^\circ$] & '
           r'$\Delta\theta$ [$^\circ$] & loop area & $W$ & $\Delta E$ & '
           r'$W/\Delta E$ & max.\ resid. & conv.' + r'\\')
    foot = ''
    rows_txt = [r.rstrip(chr(92)) + 2 * chr(92) for r in rows]
    body = hdr + '\n' + r'\midrule' + '\n' + '\n'.join(rows_txt) + '\n' + foot + '\n'
    with open('hyst_table.tex', 'w') as fh:
        fh.write(body)
    print('wrote hyst_numbers.tex hyst_table.tex')


# ------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    tags = sys.argv[1:]
    runs = {t: load(t) for t in tags}
    summ = {}
    for t, r in runs.items():
        summ[t] = hyst_metrics(r)
        m = summ[t]
        f = r['field']
        print(f'--- {t}: theta_a={m["theta_a"]:.2f} theta_r={m["theta_r"]:.2f} '
              f'dtheta={m["dtheta"]:.2f} area_rf={m["area_rf"]:.4f} '
              f'W_pv={m["w_pv"]:.5f} dE={m["dE_big_small"]:.4f} '
              f'W/dE={m["w_over_dE"]:.3f} maxRes={m["max_resid"]:.1e} '
              f'unconv={m["n_unconverged"]} maxSteps={m["max_steps"]}'
              + ('' if f['clean'] else
                 f' Aeff={f["A"]*np.sqrt(f["density"]*np.pi)*f["sigma"]:.3f}'))

    with open('hyst_summary.json', 'w') as f:
        json.dump(summ, f, indent=1)

    imp = [t for t in tags if not runs[t]['field']['clean']]
    if imp:
        fig_theta_rf(runs, summ, imp)
        main_tag = max(imp, key=lambda t: summ[t]['area_rf'])
        fig_branches(runs, main_tag)
        fig_pv(runs, summ, main_tag)
        for t in imp:
            fig_landscape(runs[t], t)
            fig_3d(runs[t], t)
        fig_scaling(summ, runs)
        write_tex(summ, runs, main_tag)
    print('figures written; main tag =', locals().get('main_tag'))


if __name__ == '__main__':
    main()
