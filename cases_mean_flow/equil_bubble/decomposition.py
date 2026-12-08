"""
decomposition.py
================

Answers the critical scientific question:

    Is bubble pull-off driven by an electrostatic FORCE, or by the bubble
    geometry set by the two INTERFACIAL quantities -- the liquid-vapour surface
    tension sigma_lv and the three-phase contact angle theta?

Corrected picture (see manuscript/CORRECTIONS.md)
-------------------------------------------------
Detachment volume V_d is governed by the Young-Laplace shape, which depends on
BOTH interfacial quantities:

    * sigma_lv  -- set by COMPOSITION (mixture thermodynamics; e-NRTL Butler).
                   Lever: V_d(sigma) master curve.
    * theta     -- set by the applied POTENTIAL via ELECTROWETTING
                   (Young-Lippmann on the contact angle, NOT on sigma_lv).
                   Lever: V_d(theta) master curve.

A third, genuinely-electrostatic channel (bulk DEP FORCE added to the balance)
is NOT an interfacial coordinate and does not move V_d at all.

So the field enters through theta (electrowetting), composition through sigma;
they are TWO SEPARATE interfacial levers -- not the same curve.  Both are large;
the direct bulk electrostatic force is negligible.  => pull-off is
interfacial-geometry-governed, not bulk-force-governed, which is exactly why the
mixture-thermodynamics model (setting sigma) and the electrowetting model
(setting theta) are both required.

Run:  python decomposition.py                 # KOH (representative tau)
      python decomposition.py --salt KCl      # KCl (Valverde2023 lit tau), _KCL tag
      python decomposition.py --fitted --compact --suffix _r2
                                              # data-fitted tau (manuscript Table of
                                              # fitted parameters), page-width layout
Out:  fig/detachment_decomposition.png
      fig/detachment_decomposition_KCL.png    (--salt KCl)
      fig/detachment_decomposition_r2.{png,pdf} + _r2_data.csv   (--compact)
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

import bubble_enrtl_electrostatic_toy as toy
from pulloff_models import (
    EnvState, Buoyancy, CapillaryPinning, BulkDEP, Electrowetting,
)

_HERE = os.path.dirname(os.path.abspath(__file__))


def _Vd_sigma(sigma, theta=np.deg2rad(30.0)):
    r = toy.detachment_volume(sigma, theta)
    return r['V'] if r['converged'] else np.nan


def _Vd_field(sig0, dE, p, theta0=np.deg2rad(30.0)):
    """Electrowetting (THETA) field lever at fixed sigma0."""
    env = EnvState(C_dl=p['C_dl'], E_pzc=p['E_pzc'], E_cell=p['E_pzc'] - dE)
    r = toy.detachment_volume(sig0, theta0, models=[
        Buoyancy(), CapillaryPinning(), BulkDEP(), Electrowetting()], env=env)
    return (r['V'], r['theta_eff']) if r['converged'] else (np.nan, np.nan)


# salt handle, molality sweep limit (KCl: Hamer & Wu saturation) and plot tag
_SALTS = {'KOH': (toy.KOH, 10.0, ''),
          'KCl': (toy.KCL, 4.8, '_KCL')}


def _write_data_csv(path: str, rows: list[tuple]) -> None:
    """Raw plotted data in long format: panel, series, x, y (+ names/units)."""
    import csv
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['panel', 'series', 'x_name', 'x', 'y_name', 'y'])
        w.writerows(rows)


def main(salt_name: str = 'KOH', fitted: bool = False, compact: bool = False,
         suffix: str = '') -> None:
    """Defaults reproduce the original figure (representative tau, wide layout).

    fitted  -- use the data-fitted e-NRTL tau (enrtl_fit, as in the fitted
               figure chain) instead of the hand-tuned ``toy`` salt.
    compact -- layout drawn at the manuscript text width (6.5 in) so that the
               fonts are not scaled down on inclusion, also writes the plotted
               raw data to ``<figure>_data.csv``.
    suffix  -- appended to the output file name (e.g. ``_r2``).
    """
    salt, m_max, tag = _SALTS[salt_name]
    tag += suffix
    if fitted:
        from make_water_figure_sets import fitted_salts
        salt = fitted_salts((salt_name,))[0][0]
    theta0 = np.deg2rad(30.0)
    p = toy.ELECTROCHEM_PARAMS[salt_name]
    sig0 = toy.butler_surface_tension(1.0, salt)[0]
    Vref = _Vd_sigma(sig0, theta0)

    # --- composition lever: e-NRTL sigma(m) ---
    m_grid = np.linspace(0.01, m_max, 25)
    sig_comp = np.array([toy.butler_surface_tension(m, salt)[0] for m in m_grid])
    Vd_comp = np.array([_Vd_sigma(s, theta0) for s in sig_comp])

    # --- field lever: electrowetting sigma fixed, theta(V) ---
    dE_grid = np.linspace(0.0, 0.40, 25)
    Vd_field, th_field = np.array([_Vd_field(sig0, d, p, theta0) for d in dE_grid]).T

    # --- direct bulk DEP force lever (fixed sigma, theta), swept over j ---
    j_grid = np.logspace(0, 4, 20)
    Vd_dep = []
    for j in j_grid:
        r = toy.detachment_volume(sig0, theta0,
                                  models=[Buoyancy(), CapillaryPinning(), BulkDEP()],
                                  env=EnvState(j=j, kappa_e=p['kappa_e']))
        Vd_dep.append(r['V'] if r['converged'] else np.nan)
    Vd_dep = np.array(Vd_dep)

    # --- theta master curve for panel (b) ---
    th_grid = np.deg2rad(np.linspace(10, 90, 40))
    Vd_th = np.array([_Vd_sigma(sig0, th) for th in th_grid])

    from fig_style import apply_style
    apply_style()
    plt.rcParams.update({'figure.dpi': 110})
    if compact:
        # drawn at final size: 6.5 in = achemso manuscript text width
        plt.rcParams.update({'axes.labelsize': 9, 'axes.titlesize': 9,
                             'xtick.labelsize': 8, 'ytick.labelsize': 8,
                             'lines.linewidth': 1.3, 'lines.markersize': 3.5,
                             'axes.titlepad': 4, 'axes.labelpad': 2})
        figsize, leg_fs, ms_th, ms_x = (6.5, 4.0), 8, 2.0, 4.5
        # legends go below the axes: inside, they would cover the curves at
        # this size.  Panel (b) also lists the operating-point markers.
        leg_a = leg_b = dict(loc='upper center', bbox_to_anchor=(0.5, -0.27),
                             borderaxespad=0.0, handlelength=2.6)
        n_b2 = 2
    else:
        figsize, leg_fs, ms_th, ms_x = (13.5, 5.2), 8, 3, 7
        leg_a, leg_b, n_b2 = dict(loc='lower left'), dict(loc='upper left'), 1
    fig, (axA, axB) = plt.subplots(1, 2, figsize=figsize)

    # -- Panel (a): which driver moves V_d? --
    axA.plot(m_grid, 100 * (Vd_comp - Vref) / Vref, 'o-', color='C2',
             label='Composition: e-NRTL $\\sigma(m)$')
    axA.axhline(0, color='k', lw=1)
    axA.set_xlabel(r'Composition $m$ (mol kg$^{-1}$)', color='C2')
    axA.tick_params(axis='x', labelcolor='C2')
    axA.set_ylabel(r'$\Delta V_d / V_d^{\,ref}$ (%)')
    axT = axA.twiny()
    axT.plot(dE_grid, 100 * (Vd_field - Vref) / Vref, 's-', color='C0',
             label='Field: electrowetting $\\theta(V)$')
    axT.plot(np.linspace(0, 0.40, len(Vd_dep)),
             100 * (Vd_dep - Vref) / Vref, '--', color='C3', lw=2,
             label='Direct DEP force ($j=1..10^4$): $\\equiv$ 0')
    axT.set_xlabel(r'Field drive $|E_{cell}-E_{pzc}|$ (V)', color='C0')
    axT.tick_params(axis='x', labelcolor='C0')
    lines = axA.get_lines()[:1] + axT.get_lines()
    axA.legend(lines, [l.get_label() for l in lines], fontsize=leg_fs, **leg_a)
    comp_pct = 100 * (Vd_comp[-1] - Vref) / Vref
    field_pct = 100 * (Vd_field[-1] - Vref) / Vref
    if compact:
        axA.set_title(f'(a) {salt.name}: two large interfacial levers,\n'
                      f'one negligible force: composition ({comp_pct:+.0f}%),\n'
                      f'field ({field_pct:+.0f}%), DEP ($\\equiv$0)')
    else:
        axA.set_title(f'(a) {salt.name}: two large interfacial levers, one negligible '
                      f'force:\ncomposition ({comp_pct:+.0f}%), field '
                      f'({field_pct:+.0f}%), DEP ($\\equiv$0)')

    # -- Panel (b): detachment is set by the interfacial PAIR (sigma, theta) --
    axB.plot(1e3 * sig_comp, 1e9 * Vd_comp, 'o-', color='C2',
             label='$V_d(\\sigma)$: composition lever')
    axB.set_xlabel(r'Surface tension $\sigma_{lv}$ (mN m$^{-1}$)', color='C2')
    axB.tick_params(axis='x', labelcolor='C2')
    axB.set_ylabel(r'Detachment volume $V_d$ (mm$^3$)')
    axB2 = axB.twiny()
    axB2.plot(np.rad2deg(th_grid), 1e9 * Vd_th, 's-', color='C0', ms=ms_th,
              label='$V_d(\\theta)$: field / electrowetting lever')
    axB2.plot(np.rad2deg(th_field), 1e9 * Vd_field, 'x', color='C0', ms=ms_x,
              label='Electrowetting operating points')
    axB2.set_xlabel(r'Contact angle $\theta_{\mathrm{ls}}$ (deg)', color='C0')
    axB2.tick_params(axis='x', labelcolor='C0')
    lb = axB.get_lines() + axB2.get_lines()[:n_b2]
    axB.legend(lb, [l.get_label() for l in lb], fontsize=leg_fs, **leg_b)
    if compact:
        axB.set_title('(b) $V_d$ is governed by the interfacial\n'
                      'pair $(\\sigma,\\theta)$, the bulk force is not\n'
                      'an interfacial coordinate')
    else:
        axB.set_title('(b) $V_d$ is governed by the interfacial pair $(\\sigma,\\theta)$;\n'
                      'the bulk force is not an interfacial coordinate')

    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    out = os.path.join(_HERE, 'fig', f'detachment_decomposition{tag}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_kw = dict(bbox_inches='tight', pad_inches=0.02) if compact else \
        dict(bbox_inches='tight')
    fig.savefig(out, dpi=300 if compact else 140, facecolor='white', **save_kw)
    fig.savefig(out[:-4] + '.pdf', facecolor='white', **save_kw)
    plt.close(fig)
    if compact:
        dV = lambda V: 100 * (V - Vref) / Vref
        rows = [('meta', 'tau_sw', '', salt.tau_sw, '', ''),
                ('meta', 'tau_ws', '', salt.tau_ws, '', ''),
                ('meta', 'sigma_ref_m1_N_per_m', '', sig0, '', ''),
                ('meta', 'Vd_ref_m1_m3', '', Vref, '', '')]
        rows += [('a', 'composition', 'm_mol_per_kg', x, 'dVd_percent', y)
                 for x, y in zip(m_grid, dV(Vd_comp))]
        rows += [('a', 'field_electrowetting', 'dE_V', x, 'dVd_percent', y)
                 for x, y in zip(dE_grid, dV(Vd_field))]
        rows += [('a', 'direct_DEP', 'j_A_per_m2', x, 'dVd_percent', y)
                 for x, y in zip(j_grid, dV(Vd_dep))]
        rows += [('b', 'Vd_of_sigma', 'sigma_lv_mN_per_m', 1e3 * x, 'Vd_mm3', 1e9 * y)
                 for x, y in zip(sig_comp, Vd_comp)]
        rows += [('b', 'Vd_of_theta', 'theta_ls_deg', np.rad2deg(x), 'Vd_mm3', 1e9 * y)
                 for x, y in zip(th_grid, Vd_th)]
        rows += [('b', 'electrowetting_operating_points', 'theta_ls_deg',
                  np.rad2deg(x), 'Vd_mm3', 1e9 * y)
                 for x, y in zip(th_field, Vd_field)]
        _write_data_csv(out[:-4] + '_data.csv', rows)

    print('%s reference (m=1): V_d = %.3e m^3' % (salt.name, Vref))
    print('composition sigma-lever  m=0.01..%g : dV_d = %+.1f%% .. %+.1f%%'
          % (m_max, 100 * (Vd_comp[0] - Vref) / Vref, 100 * (Vd_comp[-1] - Vref) / Vref))
    print('field theta-lever (electrowetting) dE=0..0.4V : dV_d = %+.1f%% .. %+.1f%%'
          % (100 * (Vd_field[0] - Vref) / Vref, 100 * (Vd_field[-1] - Vref) / Vref))
    print('direct DEP force j=1..1e4 : dV_d span = %.2e%%'
          % (100 * (np.nanmax(Vd_dep) - np.nanmin(Vd_dep)) / Vref))
    print('Wrote %s' % out)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--salt', default='KOH', choices=sorted(_SALTS))
    ap.add_argument('--fitted', action='store_true',
                    help='use the data-fitted e-NRTL tau (enrtl_fit)')
    ap.add_argument('--compact', action='store_true',
                    help='text-width layout, also writes <figure>_data.csv')
    ap.add_argument('--suffix', default='', help='output file name suffix')
    a = ap.parse_args()
    main(salt_name=a.salt, fitted=a.fitted, compact=a.compact, suffix=a.suffix)
