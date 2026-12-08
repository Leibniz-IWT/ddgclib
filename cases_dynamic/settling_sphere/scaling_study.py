"""Collect the settling-sphere runs into the mesh and kernel scaling study.

Reads every ``results/settling_sphere_3D*/summary.json`` (written by
``settling_sphere_3D.py``), writes ``results/scaling_study.csv`` (one row per
run) and ``results/scaling_study.json`` (the fits below), and plots
``fig/scaling_idw.png`` and ``fig/scaling_kernel.png``.  It runs nothing.

Inverse-distance weights (task: confirm the diagnosis).  At steady state

    v_p / v_St - 1 = A d / h + B d / L,

h the mean mesh edge, fitted per particle position in the stencil
(--offset in lattice units, the same place in the stencil on every mesh)
over refinements 2, 3, 4.  The continuum wall term of a point force at the
center of the cube is B = -K_WALL = -1.962 (settling_sphere_3D.py).

Kernel transfer: the residual against the wall-corrected Stokes value
v_ref = v_St (1 - K_WALL d / L), with and without the self correction
(both from one run: at steady state the fluid is driven by D = -F_o through
the same weights either way), against R / h and R / L.

    python cases_dynamic/settling_sphere/scaling_study.py
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, 'results')
_FIG = os.path.join(_HERE, 'fig')
K_WALL = 1.962
L = 0.01


def load() -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(_RESULTS, 'settling_sphere_3D*',
                                           'summary.json'))):
        s = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        if s.get('arm', 'two_way') != 'two_way':
            continue
        d, h, r = s['param_d'], s['param_h_mean'], s['param_refinement']
        x = np.asarray(s['param_x_p0']) / L
        offset = ((x - 0.5) * 2**r).round(4).tolist()
        kernel = s.get('transfer', 'idw') == 'kernel'
        corrected = s.get('self_correction') is not None
        R = s.get('param_kernel_radius') if kernel else None
        v = s['v_terminal_over_stokes']
        ref = 1.0 - K_WALL * d / L
        unc = s.get('v_steady_uncorrected_over_stokes', v)
        cor = s.get('v_steady_corrected_over_stokes', v)
        rows.append(dict(
            tag=tag, refinement=r, transfer='kernel' if kernel else 'idw',
            self_correction_in_run=corrected, kernel_radius=R,
            R_over_h=R / h if kernel else None, R_over_L=R / L if kernel
            else None, offset=' '.join(f'{o:g}' for o in offset),
            default_position='_o' not in tag, d_over_h=d / h, d_over_L=d / L,
            t_end_visc=s['t_end_s'] / s['t_visc_s'],
            v_over_stokes=v, v_ref_over_stokes=ref,
            u_f_over_stokes=s['self_velocity_over_stokes'],
            kernel_self_velocity_over_stokes=s.get(
                'kernel_self_velocity_over_stokes', 0.0),
            residual_uncorrected=unc / ref - 1.0,
            residual_corrected=cor / ref - 1.0 if kernel else None,
            residual_measured=v / ref - 1.0,
            budget_closure_over_W=s['budget_closure_max_over_W'],
            wall_time_s=s['wall_time_s']))
    return rows


def fit_idw(rows: list[dict]) -> dict:
    """Least-squares A, B of v/v_St - 1 = A d/h + B d/L per position."""
    out = {}
    idw = [r for r in rows if r['transfer'] == 'idw' and not
           r['default_position']]
    for off in sorted({r['offset'] for r in idw}):
        pts = sorted((r for r in idw if r['offset'] == off),
                     key=lambda r: r['refinement'])
        if len(pts) < 2:
            continue
        M = np.array([[r['d_over_h'], r['d_over_L']] for r in pts])
        y = np.array([r['v_over_stokes'] - 1.0 for r in pts])
        (A, B), *_ = np.linalg.lstsq(M, y, rcond=None)
        A_fixed = [(r['v_over_stokes'] - 1.0 + K_WALL * r['d_over_L'])
                   / r['d_over_h'] for r in pts]
        out[off] = dict(refinements=[r['refinement'] for r in pts],
                        d_over_h=[r['d_over_h'] for r in pts],
                        excess=y.tolist(), A=float(A), B=float(B),
                        fit_residual_max=float(np.abs(M @ [A, B] - y).max()),
                        A_with_B_continuum=A_fixed)
    return out


def plot(rows: list[dict], fits: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for (off, f), mk in zip(fits.items(), 'osd^v'):
        ax.plot(f['d_over_h'], 100 * np.array(f['excess']), marker=mk,
                ls='none', label=f'offset ({off})')
        x = np.linspace(0, 1.1 * max(f['d_over_h']), 20)
        ax.plot(x, 100 * (f['A'] * x + f['B'] * 0.005), color='0.6', lw=0.8)
    ax.axhline(-100 * K_WALL * 0.005, color='k', ls=':', lw=1.0,
               label='wall-corrected Stokes')
    ax.set_xlabel('d / h  (h mean mesh edge)')
    ax.set_ylabel(r'$v_p / v_\mathrm{St} - 1$  [%]')
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, 'scaling_idw.png'), dpi=150)
    plt.close(fig)

    kr = [r for r in rows if r['transfer'] == 'kernel'
          and r['self_correction_in_run'] and r['default_position']]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    radii = sorted({r['kernel_radius'] for r in kr})
    for R, col in zip(radii, ('tab:blue', 'tab:orange', 'tab:green')):
        pts = sorted((r for r in kr if r['kernel_radius'] == R),
                     key=lambda r: r['R_over_h'])
        x = [r['R_over_h'] for r in pts]
        a1.plot(x, [100 * r['residual_corrected'] for r in pts], marker='o',
                color=col, label=f'R = {R * 1e3:g} mm, corrected')
        a1.plot(x, [100 * r['residual_uncorrected'] for r in pts],
                marker='o', mfc='none', ls='--', color=col,
                label=f'R = {R * 1e3:g} mm, uncorrected')
    for ref in (a1, a2):
        ref.axhline(0.0, color='k', ls=':', lw=1.0)
        ref.axhspan(-1.0, 1.0, color='0.92', zorder=0)
    a1.set_xlabel('R / h')
    a1.set_ylabel(r'$v_p / v_\mathrm{ref} - 1$  [%]')
    a1.legend(frameon=False, fontsize=6)
    for ref_r, mk in zip(sorted({r['refinement'] for r in kr}), 'sod'):
        pts = sorted((r for r in kr if r['refinement'] == ref_r),
                     key=lambda r: r['R_over_L'])
        a2.plot([r['R_over_L'] for r in pts],
                [100 * r['residual_corrected'] for r in pts], marker=mk,
                label=f'refinement {ref_r}, corrected')
    a2.set_xlabel('R / L')
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, 'scaling_kernel.png'), dpi=150)
    plt.close(fig)
    print('  -> fig/scaling_idw.png, fig/scaling_kernel.png')


def main() -> None:
    rows = load()
    fits = fit_idw(rows)
    with open(os.path.join(_RESULTS, 'scaling_study.csv'), 'w',
              newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(_RESULTS, 'scaling_study.json'), 'w') as fh:
        json.dump(dict(K_WALL=K_WALL, idw_fits=fits), fh, indent=2)
    for off, f in fits.items():
        print(f"offset ({off}): A {f['A']:.3f}, B {f['B']:.3f} "
              f"(continuum {-K_WALL}), max fit residual "
              f"{f['fit_residual_max']:.1e}, A with B fixed "
              f"{np.round(f['A_with_B_continuum'], 3).tolist()}")
    for r in rows:
        if r['transfer'] == 'kernel':
            print(f"{r['tag']:48s} R/h {r['R_over_h']:.2f} corrected "
                  f"{100 * (r['residual_corrected'] or 0):+.2f} % "
                  f"uncorrected {100 * r['residual_uncorrected']:+.2f} % "
                  f"measured {100 * r['residual_measured']:+.2f} %")
    plot(rows, fits)


if __name__ == '__main__':
    main()
