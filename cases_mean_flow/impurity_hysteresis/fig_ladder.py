#!/usr/bin/env python3
"""Fine volume ladder, five consecutive cycles and mesh resolution.

Reads the hyst_Q*.pkl runs and writes fig_ladder.pdf:

  (a) 80-point volume ladder (2.5 % steps): R_f and theta against the
      target volume, looking for the plateaus in R_f (stick) and jumps
      (slip) that would make the loop a parallelogram;
  (b) five consecutive cycles of a 12-point ladder: does the loop close?
  (c) the same substrate on a twice finer contact line (256 vertices).
"""
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
plt.rcParams.update({'text.usetex': True, 'font.size': 9,
                     'axes.linewidth': 0.6, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'legend.frameon': False,
                     'figure.dpi': 140})
BLUE, RED, GREY = '#1f77b4', '#d62728', '#555555'


def load(t):
    with open(f'hyst_{t}.pkl', 'rb') as f:
        return pickle.load(f)


def cols(r):
    return (np.array([x['V_ratio'] for x in r]),
            np.array([x['volume'] for x in r]),
            np.array([x['RadFoot'] for x in r]),
            np.array([x['theta'] for x in r]),
            np.array([x['maxForce'] for x in r]),
            np.array([x['phase'] for x in r]),
            np.array([x['cycle'] for x in r]))


fig = plt.figure(figsize=(7.4, 6.4))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.62,
                      wspace=0.28)

# (a) fine ladder ------------------------------------------------------
V, vol, rf, th, mf, ph, cy = cols(load('Q100')['results'])
ax = fig.add_subplot(gs[0, :])
ax.plot(V, rf, 'o-', ms=2.6, lw=0.8, color=BLUE, label=r'contact radius $R_f$')
ax.set_xlabel(r'target volume $V_t/V_0$')
ax.set_ylabel(r'$R_f/R$', color=BLUE)
ax.tick_params(axis='y', colors=BLUE)
ax2 = ax.twinx()
ax2.plot(V, th, 's-', ms=2.6, lw=0.8, color=RED, label=r'apparent $\theta$')
ax2.set_ylabel(r'apparent $\theta$ [deg]', color=RED)
ax2.tick_params(axis='y', colors=RED)
ax.set_title(r'(a) 80-point ladder ($\Delta V=2.5\,\%$, $\rho=30/R^2$, '
             r'$\Delta\theta=20^\circ$): $R_f$ advances smoothly, no plateaus',
             fontsize=8.5)

# (b) five cycles ------------------------------------------------------
V, vol, rf, th, mf, ph, cy = cols(load('Q5C')['results'])
ax = fig.add_subplot(gs[1, 0])
for c in np.unique(cy):
    m = cy == c
    ax.plot(rf[m], th[m], 'o-', ms=3, lw=0.9,
            color=plt.cm.viridis(c / max(cy.max(), 1)),
            label=f'cycle {c + 1}')
ax.set_xlabel(r'contact radius $R_f/R$')
ax.set_ylabel(r'apparent $\theta$ [deg]')
ax.set_title(r'(b) five cycles, 12-point ladder', fontsize=8.5)
ax.legend(fontsize=6.5, loc='best', handlelength=1.2)

# (c) resolution ------------------------------------------------------
ax = fig.add_subplot(gs[1, 1])
for tag, lab, col in (('QRES', r'256 line vertices ($\sigma/a_{\rm cl}=3.3$)', RED),
                      ('Q100', r'128 line vertices ($\sigma/a_{\rm cl}=1.7$)', BLUE)):
    V, vol, rf, th, mf, ph, cy = cols(load(tag)['results'])
    ax.plot(rf[ph == 'up'], th[ph == 'up'], 'o-', ms=3, lw=0.9, color=col,
            label=lab)
ax.set_xlabel(r'contact radius $R_f/R$')
ax.set_ylabel(r'apparent $\theta$ [deg]')
ax.set_title(r'(c) advancing branch vs contact-line resolution', fontsize=8.5)
ax.legend(fontsize=6.5, loc='best', handlelength=1.2)

# residuals / volume errors of all three -------------------------------
ax = fig.add_subplot(gs[2, :])
for tag, lab, col in (('Q100', '80-point ladder', BLUE),
                      ('Q5C', 'five cycles', '#2ca02c'),
                      ('QRES', '256 line vertices', RED)):
    V, vol, rf, th, mf, ph, cy = cols(load(tag)['results'])
    ax.plot(V, 100 * (vol / np.array([x['V_target'] for x in load(tag)['results']]) - 1),
            'o-', ms=2.6, lw=0.8, color=col, label=lab)
ax.axhline(0, color='k', lw=0.6)
ax.set_xlabel(r'target volume $V_t/V_0$')
ax.set_ylabel(r'volume error $V/V_t-1$ [\%]')
ax.set_title(r'(d) volume error of every recorded point (the pinned line '
             r'blocks the loading, the bounded law keeps the unloading finite)',
             fontsize=8.5)
ax.legend(fontsize=7, ncol=3)
fig.savefig('fig_ladder.pdf')
print('fig_ladder.pdf written')
