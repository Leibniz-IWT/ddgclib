"""Convergence figure of one shear flow from its ``runs.csv`` rows."""
from __future__ import annotations

import csv
import os
from typing import Any

import numpy as np

from ._channel import FIG, RESULTS


def convergence_figure(name: str, runs: list[dict[str, Any]] | None = None
                       ) -> str:
    """Largest error over the run against h, mesh at rest and moving
    mesh, with the interpolation floor of the norm and a slope-2 line.
    Writes ``fig/<name>_convergence.{pdf,png}``; returns the png path."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if runs is None:
        with open(os.path.join(RESULTS, name, 'runs.csv')) as fh:
            runs = list(csv.DictReader(fh))
    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    style = {'moving': ('tab:orange', '-', 'o', 'moving mesh'),
             'rest': ('tab:blue', '--', 's', 'mesh at rest')}
    for arm, (color, ls, mk, label) in style.items():
        rr = sorted((r for r in runs if r['arm'] == arm),
                    key=lambda r: float(r['h']))
        if not rr:
            continue
        h = np.array([float(r['h']) for r in rr])
        ax.plot(h, [float(r['l2_max']) for r in rr], color=color, ls=ls,
                marker=mk, label=label)
        if arm == 'moving':
            ax.plot(h, [float(r['l2_interp_max']) for r in rr], color='0.5',
                    ls=':', marker='.', label='interpolation of exact')
    h_all = np.array(sorted({float(r['h']) for r in runs}))
    e_ref = max(float(r['l2_max']) for r in runs
                if float(r['h']) == h_all[0])
    ax.plot(h_all, 0.5 * e_ref * (h_all / h_all[0]) ** 2, color='k', lw=0.8,
            label=r'$\propto h^2$')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel(r'$h/H$')
    ax.set_ylabel(r'$\max_t E(t)/U$')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    stem = os.path.join(FIG, f'{name}_convergence')
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=200)
    plt.close(fig)
    return stem + '.png'
