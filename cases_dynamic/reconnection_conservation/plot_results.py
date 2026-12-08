"""Figures of the reconnection conservation study from the stored results
(``results/static_flip/*.csv``, ``results/taylor_green/*``); plots only.

    python plot_results.py            # writes fig/*.pdf and fig/*.png
"""
from __future__ import annotations

import json
import os
import sys

from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src._common import FIG, RESULTS, read_csv  # noqa: E402
from static_flip import C  # noqa: E402

ARM_STYLE = {   # arm: (color, linestyle, marker, label)
    'kept': ('tab:orange', '-', 'o', 'mass kept, no remap'),
    'volume': ('tab:blue', '--', 's', 'mass kept, volume carried'),
    'remap': ('tab:green', '-.', '^', 'conservative remap'),
    'diffusion': ('tab:purple', ':', 'D', 'mass kept + density diffusion'),
}


def _style() -> Any:
    import matplotlib
    matplotlib.use('Agg')
    from src.plot_styles import apply_style
    apply_style()
    import matplotlib.pyplot as plt
    return plt


def _save(fig: Any, name: str) -> None:
    os.makedirs(FIG, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=200)


def _median(rows: list[dict], key: str, norm: str | None = None) -> float:
    a = np.array([abs(r[key]) / (abs(r[norm]) if norm else 1.0) for r in rows
                  if np.isfinite(r[key]) and (norm is None or r[norm] > 0)])
    return float(np.median(a)) if a.size else np.nan


def _h_axis(a: Any, hs: list[float]) -> None:
    a.set_xscale('log', base=2)
    major = [h for h in hs if abs(np.log2(h) - round(np.log2(h))) < 1e-9]
    a.set_xticks(major)
    a.set_xticklabels([f'1/{round(1 / h)}' for h in major])
    a.set_xticks([h for h in hs if h not in major], minor=True)
    a.set_xticklabels([], minor=True)
    a.set_xlabel(r'grid spacing $h$')


def fig_static(tag: str = '') -> None:
    """(a) dual volume, (b) pressure acceleration, (c) viscous force: the
    jump of one rebuild against h; (d) against the displacement per
    increment.  Solid / circles 2D, dashed / squares 3D."""
    plt = _style()
    par = [r for r in read_csv(os.path.join(RESULTS, 'static_flip' + tag,
                                            'parcels.csv')) if not r['hull']]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
    ax = axs.ravel()
    s0 = 0.01
    h_all: list[float] = []
    for dim, mk in ((2, 'o'), (3, 's')):
        ls = '-' if dim == 2 else '--'
        R = [r for r in par if r['dim'] == dim and r['step_frac'] == s0]
        hs = np.array(sorted({r['h'] for r in R}, reverse=True))
        h_all += list(hs)
        by = {h: [r for r in R if r['h'] == h] for h in hs}
        ax[0].plot(hs, [_median(by[h], 'dV_rel') for h in hs], color='tab:orange',
                   ls=ls, marker=mk, label=f'barycentric, {dim}D')
        ax[0].plot(hs, [_median(by[h], 'dVvor_rel') for h in hs], color='tab:blue',
                   ls=ls, marker=mk, label=f'Voronoi, {dim}D')
        acc = [float(np.median([r['dFp'] / r['m'] for r in by[h]])) for h in hs]
        ax[1].plot(hs, np.array(acc) / C ** 2, color='tab:orange', ls=ls,
                   marker=mk, label=f'{dim}D')
        for key, col, lab, mfc in (('dFv_2pt', 'tab:orange', 'two-point, bary.', None),
                                   ('dFv_cot', 'tab:green', 'cotangent', 'none'),
                                   ('dFv_vor', 'tab:blue', 'two-point, Voronoi', None)):
            ax[2].plot(hs, [_median(by[h], key, 'Fv_cot_pre') for h in hs],
                       color=col, ls=ls, marker=mk, mfc=mfc,
                       ms=7 if mfc else 4, label=f'{lab}, {dim}D')
    h_ref = np.array([1 / 64, 1 / 4])
    ax[1].plot(h_ref, 0.08 / h_ref, color='k', lw=0.8, ls=':',
               label=r'$\propto h^{-1}$')
    ax[0].set_ylabel(r'median $|\Delta V_i| / V_i$')
    ax[1].set_ylabel(r'median $|\Delta \mathbf{F}_{p,i}| / (m_i c^2)$ [1/m]')
    ax[2].set_ylabel(r'median $|\Delta \mathbf{F}_{v,i}| / |\mathbf{F}_{v,i}|$')
    for a in ax[:3]:
        _h_axis(a, sorted(set(h_all)))
        a.set_yscale('log')
    ax[0].legend(fontsize=7, loc='center left')
    ax[1].legend(fontsize=7)
    ax[2].legend(fontsize=6, loc='upper center', ncol=2)
    ax[2].set_ylim(1e-7, 1e5)
    # lag sweep: the level of each dimension that has three displacements
    for dim, mk in ((2, 'o'), (3, 's')):
        ls = '-' if dim == 2 else '--'
        R = [r for r in par if r['dim'] == dim]
        hmid = sorted({r['h'] for r in R if r['step_frac'] != s0})
        if not hmid:
            continue
        R = [r for r in R if r['h'] == hmid[0]]
        ss = sorted({r['step_frac'] for r in R})
        sub = {s: [r for r in R if r['step_frac'] == s] for s in ss}
        ax[3].plot(ss, [_median(sub[s], 'dV_rel') for s in ss], color='tab:orange',
                   ls=ls, marker=mk, label=f'bary. volume, {dim}D')
        ax[3].plot(ss, [_median(sub[s], 'dVvor_rel') for s in ss], color='tab:blue',
                   ls=ls, marker=mk, label=f'Voronoi volume, {dim}D')
        ax[3].plot(ss, [_median(sub[s], 'dFv_vor', 'Fv_cot_pre') for s in ss],
                   color='tab:cyan', ls=ls, marker=mk,
                   label=f'Voronoi viscous force, {dim}D')
    s_ref = np.array([1e-3, 1e-1])
    ax[3].plot(s_ref, 2e-2 * s_ref, color='k', lw=0.8, ls=':', label=r'$\propto s$')
    ax[3].plot(s_ref, 1e-3 * s_ref ** 2, color='0.5', lw=0.8, ls='-.',
               label=r'$\propto s^2$')
    ax[3].set_xscale('log')
    ax[3].set_yscale('log')
    ax[3].set_xlabel(r'largest displacement per increment $s$ [$h$]')
    ax[3].set_ylabel('median relative jump')
    ax[3].legend(fontsize=6, loc='upper center', ncol=2)
    ax[3].set_ylim(1e-13, 1e6)
    for a, lab in zip(ax, 'abcd'):
        a.text(-0.16, 1.04, f'({lab})', transform=a.transAxes, va='bottom',
               fontweight='bold')
    fig.tight_layout()
    _save(fig, 'static_flip_jumps' + tag)
    plt.close(fig)


def _runs(tag: str = '') -> list[dict]:
    with open(os.path.join(RESULTS, 'taylor_green' + tag, 'runs.json')) as fh:
        return json.load(fh)


def fig_dynamic_time(tag: str = '', config: str = 'base') -> None:
    """One configuration, every arm: (a) kinetic energy against the exact
    decay, (b) the summed energy jump of the rebuilds against the number
    of flips, (c) pressure noise, (d) velocity error, against time."""
    plt = _style()
    base = os.path.join(RESULTS, 'taylor_green' + tag)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8))
    ax = axs.ravel()
    lam = 2 * 0.01 * (2 * np.pi) ** 2
    for arm, (col, ls, mk, lab) in ARM_STYLE.items():
        d = os.path.join(base, f'{config}_{arm}')
        if not os.path.exists(os.path.join(d, 'steps.csv')):
            continue
        st = read_csv(os.path.join(d, 'steps.csv'))
        sa = read_csv(os.path.join(d, 'samples.csv'))
        t = np.array([r['t'] for r in st])
        ke = np.array([r['KE'] for r in st]) / (0.25 * np.exp(-2 * lam * t))
        ax[0].plot(t, ke, color=col, ls=ls, label=lab)
        fl = np.array([r['flips_cum'] for r in st])
        jumps = np.abs([r['rebuild_jumps_cum'] for r in st]) / 0.25
        m = fl > 0
        ax[1].plot(fl[m], np.maximum(jumps[m], 1e-17), color=col, ls=ls)
        ts = np.array([r['t'] for r in sa])
        ax[2].plot(ts, [r['p_noise_rel'] for r in sa], color=col, ls=ls)
        ax[3].plot(ts, [r['err_u_rel'] for r in sa], color=col, ls=ls)
    ax[0].axhline(1.0, color='k', lw=0.8, ls=':')
    ax[0].set_ylabel(r'$E_{kin} / E_{kin}^{exact}$')
    ax[1].set_xscale('log')
    ax[1].set_xlabel('edge flips since the start')
    ax[1].set_ylabel('summed rebuild energy jump\n' + r'$|\Delta(E_{kin} + E_{int})| / E_{kin}(0)$')
    ax[2].set_ylabel(r'$\|p_h - p\|_{L^2} / \|p\|_{L^2}$')
    ax[3].set_ylabel(r'$\|\mathbf{u}_h - \mathbf{u}\|_{L^2} / \|\mathbf{u}\|_{L^2}$')
    for a in ax:
        a.set_yscale('log')
    for a in (ax[0], ax[2], ax[3]):
        a.set_xlabel(r'time $t$')
    ax[0].legend(fontsize=7, loc='upper left')
    for a, lab in zip(ax, 'abcd'):
        a.text(-0.14, 1.03, f'({lab})', transform=a.transAxes, va='bottom',
               fontweight='bold')
    fig.tight_layout()
    _save(fig, f'taylor_green_{config}_time' + tag)
    plt.close(fig)


def _sample_at(run_dir: str, t: float) -> dict | None:
    f = os.path.join(run_dir, 'samples.csv')
    if not os.path.exists(f):
        return None
    sa = read_csv(f)
    return min(sa, key=lambda r: abs(r['t'] - t)) if sa else None


def fig_dynamic_scaling(tag: str = '', t_early: float = 0.025) -> None:
    """Top: pressure noise at the early time t_early (every arm alive).
    Middle: pressure noise and bottom: velocity error at the end of the
    run (t = 0.5); a run that blew up is drawn hollow at its last sample.
    Columns: mesh spacing, sound speed, acoustic Courant number."""
    plt = _style()
    runs = _runs(tag)
    base = os.path.join(RESULTS, 'taylor_green' + tag)
    sweeps = (('h', ('n16', 'base', 'n64'), r'grid spacing $h$'),
              ('c', ('c5', 'base', 'c20'), r'sound speed $c$ ($U = 1$)'),
              ('cfl', ('cfl0.1', 'base', 'cfl0.5'),
               r'$c\,\Delta t / l_{min}$'))
    fig, ax = plt.subplots(3, 3, figsize=(7.0, 6.4), sharey='row')
    for j, (key, cfgs, xl) in enumerate(sweeps):
        for arm, (col, ls, mk, lab) in ARM_STYLE.items():
            R = [r for c in cfgs for r in runs
                 if r['config'] == c and r['arm'] == arm and 'n_steps' in r]
            if not R:
                continue
            R.sort(key=lambda r: r[key])
            x = np.array([r[key] for r in R])
            early = [_sample_at(os.path.join(base, f"{r['config']}_{arm}"),
                                t_early) for r in R]
            y0 = np.array([e['p_noise_rel'] if e else np.nan for e in early])
            ax[0, j].plot(x, y0, color=col, ls=ls, marker=mk,
                          label=lab if j == 0 else None)
            ok = np.array([r['status'] == 'completed' for r in R])
            for i, q in ((1, 'p_noise_rel_end'), (2, 'err_u_rel_end')):
                y = np.array([r.get(q, np.nan) for r in R])
                ax[i, j].plot(x, y, color=col, ls=ls, lw=1.0)
                ax[i, j].plot(x[ok], y[ok], color=col, ls='none', marker=mk)
                ax[i, j].plot(x[~ok], y[~ok], color=col, ls='none',
                              marker=mk, mfc='none')
        for i in range(3):
            ax[i, j].set_xscale('log')
            ax[i, j].set_yscale('log')
        ax[2, j].set_xlabel(xl)
    hs = [1 / 64, 1 / 32, 1 / 16]
    for i in range(3):
        ax[i, 0].set_xticks(hs)
        ax[i, 0].set_xticklabels(['1/64', '1/32', '1/16'])
        ax[i, 0].minorticks_off()
    c_ref = np.array([5.0, 20.0])
    ax[0, 1].plot(c_ref, 2.0 * c_ref ** 2, color='k', lw=0.8, ls=':',
                  label=r'$\propto c^2$')
    ax[0, 1].legend(fontsize=6, loc='lower right')
    ax[0, 0].set_ylabel(f'pressure noise / signal\nat $t$ = {t_early}')
    ax[1, 0].set_ylabel('pressure noise / signal\nat the end')
    ax[2, 0].set_ylabel('velocity error (rel.)\nat the end')
    ax[0, 0].legend(fontsize=6, loc='center left')
    for a, lab in zip(ax.ravel(), 'abcdefghi'):
        a.text(-0.12, 1.03, f'({lab})', transform=a.transAxes, va='bottom',
               fontweight='bold')
    fig.tight_layout()
    _save(fig, 'taylor_green_scaling' + tag)
    plt.close(fig)


def fig_mass_histogram(tag: str = '', config: str = 'base') -> None:
    """Per-parcel mass change at the end of the base runs."""
    plt = _style()
    base = os.path.join(RESULTS, 'taylor_green' + tag)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    bins = np.linspace(-1.0, 1.0, 81)
    for arm, (col, ls, mk, lab) in ARM_STYLE.items():
        f = os.path.join(base, f'{config}_{arm}', 'mass_change_rel.txt')
        if not os.path.exists(f):
            continue
        dm = np.atleast_1d(np.loadtxt(f))
        if np.all(dm == 0.0):
            lab += r' (all exactly 0)'
            ax.axvline(0.0, color=col, ls=ls, lw=1.2, label=lab)
            continue
        ax.hist(np.clip(dm, bins[0], bins[-1]), bins=bins, histtype='step',
                color=col, ls=ls, lw=1.2, label=lab)
    ax.set_yscale('log')
    ax.set_xlabel(r'$(m_i(t_{end}) - m_i(0)) / m_i(0)$')
    ax.set_ylabel('parcels')
    ax.legend(fontsize=5)
    fig.tight_layout()
    _save(fig, f'taylor_green_{config}_mass_change' + tag)
    plt.close(fig)


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else ''
    if os.path.exists(os.path.join(RESULTS, 'static_flip' + tag, 'parcels.csv')):
        fig_static(tag)
    if os.path.exists(os.path.join(RESULTS, 'taylor_green' + tag, 'runs.json')):
        fig_dynamic_time(tag)
        fig_dynamic_scaling(tag)
        fig_mass_histogram(tag)
