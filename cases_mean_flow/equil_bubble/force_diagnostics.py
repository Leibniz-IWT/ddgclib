"""
force_diagnostics.py
====================

Diagnostic: why does the bulk DEP / Maxwell-stress electrostatic force have
essentially no effect on the H2 bubble detachment volume in
``bubble_enrtl_electrostatic_toy.py``?

This script does NOT re-run the full e-NRTL pipeline.  It isolates the
*force balance* at detachment and plots every term on the same axes so the
orders of magnitude are unambiguous:

    F_buoy   = (rho_l - rho_g) g V          buoyancy           (drives pull-off)
    F_pin    = 2 pi r_cl sigma sin(theta)   capillary pinning  (resists)
    F_DEP    = pi eps_0 eps_r CM R_d^2 E^2   bulk DEP/Maxwell   (toy electro term)
               (liquid permittivity eps_0 eps_r since 2026-12-02; the earlier
               vacuum-permittivity prefactor eps_0 was a mistake)
    dF_lipp  = 2 pi r_cl sin(theta) * dsigma electrocapillary (Lippmann, via sigma)

Two electrostatic *mechanisms* are contrasted:
  (1) bulk DEP using the ohmic field  E_z = j / kappa_e   (tens-thousands V/m)
  (2) Lippmann electrocapillarity using the double-layer  ~ 1/2 C_dl dE^2

Conclusion the figure makes visible:
  * F_DEP with the bulk ohmic field is ~7 orders of magnitude below buoyancy
    at j = 1000 A/m^2 and ~5 orders below it at j = 1e4 A/m^2 (KOH).
  * It would take E ~ 1e5 V/m for F_DEP ~ F_buoy; the ohmic bulk field only
    reaches ~0.05-470 V/m.  (The ~1e9 V/m double-layer field lives in a few nm
    at the contact line -- captured by Lippmann, NOT by a bulk DEP term.)
  * The Lippmann electrocapillary term reaches F_buoy-scale at ~0.5 V, i.e.
    it is the first-order electrostatic effect for detachment.

Run:  python force_diagnostics.py                 # KOH
      python force_diagnostics.py --salt KCl      # KCl, _KCL tag
      python force_diagnostics.py --fitted --compact --suffix _r2
                                                  # data-fitted tau, page-width layout
Out:  fig/force_diagnostics.png
      fig/force_diagnostics_KCL.png               (--salt KCl)
      fig/force_diagnostics_r2.{png,pdf} + _r2_data.csv   (--compact)
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

import bubble_enrtl_electrostatic_toy as toy
from electrocapillarity_lippmann import lippmann_sigma_elec, LippmannParams

_HERE = os.path.dirname(os.path.abspath(__file__))


# salt handle and plot tag per system
_SALTS = {'KOH': (toy.KOH, ''),
          'KCl': (toy.KCL, '_KCL')}


def main(salt_name: str = 'KOH', fitted: bool = False, compact: bool = False,
         suffix: str = '') -> None:
    """Defaults reproduce the original figure (representative tau, wide layout).

    fitted  -- use the data-fitted e-NRTL tau (enrtl_fit) instead of the
               hand-tuned ``toy`` salt.
    compact -- layout drawn at the manuscript text width (6.5 in), legends
               below the axes, also writes ``<figure>_data.csv``.
    suffix  -- appended to the output file name (e.g. ``_r2``).
    """
    theta = np.deg2rad(30.0)
    salt, tag = _SALTS[salt_name]
    tag += suffix
    if fitted:
        from make_water_figure_sets import fitted_salts
        salt = fitted_salts((salt_name,))[0][0]
    m = 1.0
    sigma, _ = toy.butler_surface_tension(m, salt)
    kappa_e = toy.ELECTROCHEM_PARAMS[salt_name]['kappa_e']   # S/m, ~1 M

    # --- baseline detachment geometry (j = 0) ---
    res = toy.detachment_volume(sigma, theta, j=0.0, kappa_e=kappa_e)
    V = res['V']
    r_cl = res['r_cl']
    R_d = (3.0 * V / (4.0 * np.pi)) ** (1.0 / 3.0)
    F_buoy = res['F_buoy']
    F_pin = res['F_pin']
    eps_r = 78.4
    CM = toy.clausius_mossotti(eps_r)
    eps = toy.EPS_0 * eps_r        # permittivity of the liquid

    # field that would make F_DEP == F_buoy
    E_parity = np.sqrt(F_buoy / (np.pi * eps * CM * R_d ** 2))

    # --- sweep current density (bulk ohmic field) ---
    j = np.logspace(0, 4, 200)                 # 1 .. 1e4 A/m^2
    E_ohmic = j / kappa_e
    F_DEP = toy.dep_force(R_d, 0.0) * 0.0 + \
        np.pi * eps * CM * R_d ** 2 * E_ohmic ** 2

    # --- Lippmann electrocapillary term vs applied cell voltage ---
    p = LippmannParams()
    E_cell = np.linspace(0.0, -1.0, 200) + p.E_pzc   # so dE spans 0..~1 V
    dsigma = np.array([sigma - lippmann_sigma_elec(sigma, ec, p) for ec in E_cell])
    dF_lipp = 2.0 * np.pi * r_cl * np.sin(theta) * dsigma
    dE = np.abs(E_cell - p.E_pzc)

    # ------------------------------------------------------------------ plot
    from fig_style import apply_style
    apply_style()
    plt.rcParams.update({'figure.dpi': 110})
    if compact:
        # drawn at final size: 6.5 in = achemso manuscript text width
        plt.rcParams.update({'axes.labelsize': 9, 'axes.titlesize': 8.5,
                             'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                             'lines.linewidth': 1.3, 'axes.titlepad': 4,
                             'axes.labelpad': 2})
        figsize, leg_fs = (6.5, 4.1), 7.5
        # legends below the axes: inside, they would cover the curves
        leg_a = leg_b = leg_c = dict(
            loc='upper center', bbox_to_anchor=(0.5, -0.3), borderaxespad=0.0,
            handlelength=1.6, handletextpad=0.5, borderpad=0.35, labelspacing=0.35)
        nl = '\n'
    else:
        figsize, leg_fs = (16.5, 4.6), 8
        leg_a, leg_b, leg_c = (dict(loc='lower right'), dict(loc='upper left'),
                               dict(loc='lower right'))
        nl = ' '
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=figsize)

    # --- Panel A: all forces vs current density (bulk DEP mechanism) ---
    axA.loglog(j, 1e9 * np.full_like(j, F_buoy), 'k-', label=f'$F_{{buoy}}$ = {1e9*F_buoy:.0f} nN')
    axA.loglog(j, 1e9 * np.full_like(j, F_pin), color='0.5', ls='-',
               label=f'$F_{{pin}}$ = {1e9*F_pin:.0f} nN')
    axA.loglog(j, 1e9 * F_DEP, 'C3-', label=r'$F_{DEP}=\pi\varepsilon_0\varepsilon_r\,CM\,R_d^2 E^2$')
    axA.axvline(1.0, color='green', ls=':', alpha=0.6, label='Raman $j$ (1-5)')
    axA.axvline(5.0, color='green', ls=':', alpha=0.6)
    axA.axvline(1000.0, color='orange', ls='--', alpha=0.6, label='Industrial $j=1000$')
    axA.set_xlabel(r'Current density $j$ (A m$^{-2}$)')
    axA.set_ylabel('Force (nN)')
    axA.set_title(f'(a) Bulk-DEP mechanism:{nl}$E=j/\\kappa${nl if compact else chr(10)}'
                  f'$F_{{DEP}}/F_{{buoy}}\\sim 10^{{{np.log10(F_DEP[-1]/F_buoy):.0f}}}$ even at $j=10^4$')
    axA.legend(fontsize=leg_fs, **leg_a)

    # --- Panel B: F_DEP vs field, showing the parity field and the two field regimes ---
    # compact (r2): field axis starts low enough to show the real ohmic range
    E = np.logspace(-2, 9, 300) if compact else np.logspace(1, 9, 300)
    F_DEP_E = np.pi * eps * CM * R_d ** 2 * E ** 2
    axB.loglog(E, 1e9 * F_DEP_E, 'C3-', label='$F_{DEP}(E)$')
    axB.axhline(1e9 * F_buoy, color='k', ls='-', label=f'$F_{{buoy}}$')
    axB.axvline(E_parity, color='C3', ls='--', alpha=0.7,
                label=f'Parity $E\\approx${E_parity:.1e} V m$^{{-1}}$')
    if compact:        # band = the actual E = j/kappa range of panel (a)
        axB.axvspan(E_ohmic.min(), E_ohmic.max(), color='orange', alpha=0.15,
                    label=f'Bulk ohmic $E=j/\\kappa$ ({E_ohmic.min():.2f} to {E_ohmic.max():.0f})')
    else:
        axB.axvspan(1e1, 1e4, color='orange', alpha=0.15, label='Bulk ohmic $E=j/\\kappa$ ($10^1$-$10^4$)')
    axB.axvspan(1e8, 1e9, color='blue', alpha=0.12, label='Double-layer $E$ ($10^8$-$10^9$)')
    axB.set_xlabel(r'Electric field $E$ (V m$^{-1}$)')
    if not compact:        # compact: one shared y label on panel (a)
        axB.set_ylabel('Force (nN)')
    gap = int(np.floor(np.log10(E_parity / E_ohmic.max())))   # whole decades
    axB.set_title(f'(b) Field needed for parity{nl}is $\\sim 10^{{{np.log10(E_parity):.0f}}}$ V m$^{{-1}}$\n'
                  + (f'bulk ohmic field stays{nl}more than {gap} decades below' if compact
                     else f'bulk ohmic field falls{nl}4-5 decades short'))
    axB.legend(fontsize=leg_fs, **leg_b)

    # --- Panel C: Lippmann electrocapillary force vs voltage (the real first-order term) ---
    axC.semilogy(dE, 1e9 * dF_lipp, 'C0-', label=r'$\Delta F_{Lippmann}=2\pi r_{cl}\sin\theta\,\Delta\sigma$')
    axC.axhline(1e9 * F_buoy, color='k', ls='-', label='$F_{buoy}$')
    # mark where Lippmann reaches buoyancy
    axC.axhline(1e9 * F_DEP[np.argmin(np.abs(j - 1000.0))], color='C3', ls='--',
                label='$F_{DEP}$ at $j=1000$ (for scale)')
    axC.set_xlabel(r'$|E_{cell}-E_{pzc}|$ (V)')
    if not compact:
        axC.set_ylabel('Force (nN)')
    axC.set_title(f'(c) Lippmann electrocapillarity{nl}is first-order:\n'
                  '$F_{buoy}$-scale by $\\sim$0.5 V')
    axC.legend(fontsize=leg_fs, **leg_c)

    if compact:
        from matplotlib.ticker import LogLocator, NullLocator
        axA.yaxis.set_major_locator(LogLocator(numticks=6))
        axB.xaxis.set_major_locator(LogLocator(numticks=5))
        axB.yaxis.set_major_locator(LogLocator(numticks=6))
        axC.yaxis.set_major_locator(LogLocator(numticks=6))
        for ax in (axA, axB, axC):
            ax.yaxis.set_minor_locator(NullLocator())
        axB.xaxis.set_minor_locator(NullLocator())
        fig.tight_layout(pad=0.3, w_pad=0.6)
    else:
        fig.tight_layout()
    out = os.path.join(_HERE, 'fig', f'force_diagnostics{tag}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if compact:
        fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02)
        fig.savefig(out[:-4] + '.pdf', bbox_inches='tight', pad_inches=0.02)
    else:
        fig.savefig(out, dpi=140, bbox_inches='tight')
        fig.savefig(out[:-4] + '.pdf', bbox_inches='tight')
    plt.close(fig)
    if compact:
        import csv
        rows = [('meta', k, '', v, '', '') for k, v in [
            ('tau_sw', salt.tau_sw), ('tau_ws', salt.tau_ws),
            ('sigma_m1_N_per_m', sigma), ('kappa_e_S_per_m', kappa_e),
            ('Vd_m3', V), ('R_d_m', R_d), ('r_cl_m', r_cl),
            ('F_buoy_N', F_buoy), ('F_pin_N', F_pin),
            ('Clausius_Mossotti', CM), ('eps_r', eps_r),
            ('E_parity_V_per_m', E_parity)]]
        rows += [('a', 'F_DEP', 'j_A_per_m2', x, 'force_nN', 1e9 * y)
                 for x, y in zip(j, F_DEP)]
        rows += [('a', 'E_ohmic', 'j_A_per_m2', x, 'E_V_per_m', y)
                 for x, y in zip(j, E_ohmic)]
        rows += [('b', 'F_DEP_of_E', 'E_V_per_m', x, 'force_nN', 1e9 * y)
                 for x, y in zip(E, F_DEP_E)]
        rows += [('c', 'dF_Lippmann', 'dE_V', x, 'force_nN', 1e9 * y)
                 for x, y in zip(dE, dF_lipp)]
        with open(out[:-4] + '_data.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['panel', 'series', 'x_name', 'x', 'y_name', 'y'])
            w.writerows(rows)

    # ------------------------------------------------------------------ console
    print(f'=== Detachment force budget ({salt.name}, m=1, theta=30 deg) ===')
    print(f'  V_d        = {V:.3e} m^3   (R_d = {R_d*1e3:.3f} mm)')
    print(f'  F_buoy     = {F_buoy:.3e} N')
    print(f'  F_pin      = {F_pin:.3e} N')
    print(f'  F_DEP(j=1000)   = {F_DEP[np.argmin(np.abs(j-1000))]:.3e} N'
          f'  -> F_DEP/F_buoy = {F_DEP[np.argmin(np.abs(j-1000))]/F_buoy:.2e}')
    print(f'  F_DEP(j=1e4)    = {F_DEP[-1]:.3e} N'
          f'  -> F_DEP/F_buoy = {F_DEP[-1]/F_buoy:.2e}')
    print(f'  E for parity    = {E_parity:.3e} V/m'
          f'  (bulk ohmic only reaches ~{1e4/kappa_e:.0f} V/m at j=1e4)')
    print(f'  dF_Lippmann(0.5V) = {dF_lipp[np.argmin(np.abs(dE-0.5))]:.3e} N'
          f'  -> {dF_lipp[np.argmin(np.abs(dE-0.5))]/F_buoy:.2f} x F_buoy')
    print(f'Wrote {out}')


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
