"""Plots of the spreading-drop results and of the validation against
the axisymmetric Young-Laplace solution."""
from __future__ import annotations

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401,E402

__all__ = ['plot_profile', 'plot_history', 'plot_profiles_grid']


def _axes3d(fig, rect):
    try:
        return fig.add_subplot(rect, projection='3d')
    except ValueError:                        # old matplotlib
        return fig.add_subplot(rect, projection='3d', proj_type='persp')


def plot_profile(result, fname, title=None):
    """3D shape + meridian profile of one run against the reference."""
    prof = result['profile']
    stats = result['stats']
    theta_e, Bo = result['theta_e'], result['Bo']
    fig = plt.figure(figsize=(10.5, 4.4))

    ax = _axes3d(fig, 131)
    # triangulate the final mesh for the surface render
    r, z = result['r'], result['z']
    tris = _triangles(result)
    if tris:
        ax.plot_trisurf(result['vertices'][:, 0], result['vertices'][:, 1],
                        result['vertices'][:, 2],
                        triangles=tris, cmap='viridis',
                        edgecolor='0.4', linewidth=0.25, alpha=0.95)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title(f'3D mesh ({stats["n_vertices"]} vertices)', fontsize=9)

    ax = fig.add_subplot(132)
    ax.scatter(r, z, s=6, c='k', label='3D mesh vertices', zorder=3)
    ax.plot(prof['r'], prof['height'] - prof['z'], 'r-', lw=1.6,
            label='axisymmetric Young-Laplace')
    ax.plot([0, prof['RadFoot']], [0, 0], 'k-', lw=2, alpha=0.4)
    ax.plot([prof['RadFoot']], [0], 'ks', ms=5, mfc='w')
    ax.set_xlabel('r')
    ax.set_ylabel('z')
    ax.set_title('meridian profile', fontsize=9)
    ax.legend(fontsize=8)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)

    ax = fig.add_subplot(133)
    hist = result['history']
    steps = [row['step'] for row in hist]
    ax.plot(steps, [row['RadFoot'] for row in hist], label='contact radius')
    ax.plot(steps, [row['height'] for row in hist], label='height')
    ax.plot(steps, [row['contactAng'] for row in hist], label='contact angle')
    ax.plot(steps, [row['volume'] / result['params']['targetVol']
                    for row in hist], label='volume / target')
    for key, val, style in (('RadFoot', prof['RadFoot'], ':'),
                            ('height', prof['height'], ':'),
                            ('contactAng', prof['psi'][-1], ':')):
        ax.axhline(val, ls=style, c='0.5', lw=0.8)
    ax.set_xlabel('relaxation step')
    ax.set_title('convergence', fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle(title or f'Spreading drop: Bo = {Bo}, '
                  f'contact angle = {theta_e:.3f} rad '
                  f'({np.degrees(theta_e):.0f} deg)')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return fname


def plot_history(result, fname):
    """Convergence history of one run (contact radius, height, volume,
    contact angle, energy)."""
    hist = result['history']
    prof = result['profile']
    prm = result['params']
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    steps = [row['step'] for row in hist]
    series = [('RadFoot', 'contact radius', prof['RadFoot']),
              ('height', 'height', prof['height']),
              ('volume', 'volume', prm['targetVol']),
              ('contactAng', 'contact angle', prof['psi'][-1]),
              ('area', 'free-surface area', None),
              ('energy', 'energy', None)]
    for ax, (key, label, target) in zip(axes.ravel(), series):
        ax.plot(steps, [row[key] for row in hist], lw=1.4)
        if target is not None:
            ax.axhline(target, c='r', ls=':', lw=1.2, label='axisymmetric')
            ax.legend(fontsize=8)
        ax.set_xlabel('step')
        ax.set_title(label, fontsize=9)
    fig.suptitle(f'Bo = {result["Bo"]}, contact angle = '
                 f'{np.degrees(result["theta_e"]):.0f} deg')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return fname


def plot_profiles_grid(results, fname, Bos=None, thetas=None):
    """Mesh profile vs axisymmetric solution over Bond numbers and
    contact angles."""
    if Bos is None:
        Bos = sorted({res['Bo'] for res in results})
    if thetas is None:
        thetas = sorted({round(res['theta_e'], 6) for res in results})
    fig, axes = plt.subplots(len(Bos), len(thetas),
                             figsize=(3.1 * len(thetas), 2.7 * len(Bos)),
                             squeeze=False)
    for i, Bo in enumerate(Bos):
        for j, th in enumerate(thetas):
            ax = axes[i][j]
            res = next(r for r in results
                       if r['Bo'] == Bo and abs(r['theta_e'] - th) < 1e-9)
            prof = res['profile']
            ax.scatter(res['r'], res['z'], s=4, c='k', zorder=3)
            ax.plot(prof['r'], prof['height'] - prof['z'], 'r-', lw=1.6)
            ax.plot([0, prof['RadFoot']], [0, 0], 'k-', lw=1.5, alpha=0.5)
            ax.set_xlim(0, None)
            ax.set_ylim(0, None)
            ax.set_title(f'Bo = {Bo}, $\\theta_e$ = {np.degrees(th):.0f}$^\\circ$',
                         fontsize=9)
            err = abs(res['stats']['RadFoot'] - prof['RadFoot']) \
                / prof['RadFoot']
            ax.text(0.03, 0.95,
                    f'$R_f$ err {err:.1%}\n'
                    f'$V$ err {abs(res["stats"]["volume"] - prof["volume"]) / prof["volume"]:.1%}',
                    transform=ax.transAxes, va='top', fontsize=7.5)
            if i == len(Bos) - 1:
                ax.set_xlabel('r')
            if j == 0:
                ax.set_ylabel('z')
    fig.suptitle('Spreading drop: 3D mesh (dots) vs axisymmetric '
                 'Young-Laplace profile (line)')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return fname


def _triangles(result):
    """Triangles of the final mesh as index triples."""
    return [list(t) for t in result.get('triangles', ())]
