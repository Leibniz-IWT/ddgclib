"""Activity figure of the manuscript (ionic and water activities), 400 points per curve.

Draws only the first figure of ``bubble_enrtl_electrostatic_toy.demo`` for the
data-fitted KOH, H2SO4 and KCl (the fit is repeated from the data in
``enrtl_fit/data``). Run in this folder:

    python make_activities_figure.py

Output: fig/water_real_KCL_compact_exact_gamma/fig1_activities.{pdf,png}
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

import bubble_enrtl_electrostatic_toy as toy
from fig_style import SALT_COLORS, SALT_LINESTYLES
from make_water_figure_sets import fitted_salts


class Done(Exception):
    """Stops toy.demo after its first figure."""


save_original = toy._save_fig


def save_first(fig, fig_dir, filename, *args, **kwargs):
    save_original(fig, fig_dir, filename, *args, **kwargs)
    if filename.startswith("fig1"):
        raise Done


toy._save_fig = save_first
salts, info = fitted_salts(("KOH", "H2SO4", "KCl"))
grids = {name: np.linspace(0.01, mmax, 400) for name, (_p, mmax) in info.items()}
try:
    toy.demo(salts=salts, m_grids=grids, colors=SALT_COLORS, linestyles=SALT_LINESTYLES,
             fig_dir_name="fig/water_real_KCL_compact_exact_gamma",
             out_dir_name="out/water_real_KCL_compact_exact_gamma",
             citation_banner="", compact=True)
except Done:
    pass
for s in salts:
    m = np.linspace(0.01, info[s.name][1], 2000)
    g = toy.mean_ionic_activity_coeff(m, s)
    k = int(np.argmin(g))
    print(f"{s.name}: minimum {g[k]:.4f} at {m[k]:.3f} mol/kg, end {g[-1]:.4f}")
