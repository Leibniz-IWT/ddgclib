"""
make_fritz_sweep.py
===================

Figure for Appendix A (Fritz reproduction).  Sweep the contact angle theta
(the liquid-side angle theta_ls of the manuscript) and compare, at the manuscript base state
(KOH, m = 1 mol/kg, T = 298 K, Earth gravity):

  * the classical Fritz-Ende correlation
        D_F = 0.0208 * theta[deg] * sqrt(sigma / (g * drho))
  * this model's numerical detachment diameter D_d, the maximum-closable-volume
    Young-Laplace shape (solve_detachment, criterion='max_volume') -- exactly
    the routine used throughout the manuscript.

Both curves use the SAME sigma, g and density contrast, so the only variable is
theta.  Output (preview only, not wired into the manuscript yet):
    fig/fritz_validation/fritz_sweep.{pdf,png}

Run:
    python make_fritz_sweep.py                 # KOH base state
    python make_fritz_sweep.py --salt KCl      # KCl base state, _KCL tag
    python make_fritz_sweep.py --fitted --suffix _r2
                                               # data-fitted e-NRTL tau (manuscript
                                               # Table of fitted parameters), writes
                                               # fritz_sweep_r2.{pdf,png} + _r2_data.csv
    python make_fritz_sweep.py --fitted --suffix _r2 --compact
                                               # final-size layout (6.5 in wide),
                                               # writes fritz_sweep_r2_compact.*
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bubble_enrtl_electrostatic_toy as toy
from pulloff_models import solve_detachment, EnvState, Buoyancy, CapillaryPinning
from systems import KOH_WATER, KCL_WATER
from fig_style import (apply_style, apply_compact_style, COMPACT_WIDTH_IN,
                       COMPACT_SAVE_KW, COMPACT_DPI)

apply_style()

FRITZ_C = 0.0208   # Fritz-Ende constant, theta in degrees

# system and plot tag per salt
_SALTS = {"KOH": (KOH_WATER, ""),
          "KCl": (KCL_WATER, "_KCL")}


def numerical_D(sigma: float, theta_deg: float, env: EnvState) -> float:
    """Max-closable-volume detachment diameter (m); NaN if no closable shape."""
    r = solve_detachment(sigma, np.deg2rad(theta_deg),
                         models=[Buoyancy(), CapillaryPinning()], env=env,
                         shape_fn=toy.young_laplace_shape, criterion="max_volume")
    return r["D"] if r.get("converged") else np.nan


def main(salt_name: str = "KOH", fitted: bool = False, suffix: str = "",
         compact: bool = False) -> None:
    """Fritz sweep at the base state.

    fitted  -- use the data-fitted e-NRTL tau (enrtl_fit, as in the fitted
               figure sets) instead of the hand-tuned representative ones.
    suffix  -- appended to the output file name (e.g. ``_r2``).
    compact -- final-size layout (6.5 in wide, legend below the axes), the
               output file name gets the extra suffix ``_compact``.
    """
    system, tag = _SALTS[salt_name]
    tag_salt = tag                        # legend title only for the salt variants
    tag += suffix + ("_compact" if compact else "")
    env = EnvState()                      # Earth g, water + H2 densities
    if fitted:
        from make_water_figure_sets import fitted_salts
        salt = fitted_salts((salt_name,))[0][0]
        sigma = toy.butler_surface_tension(1.0, salt)[0]
    else:
        sigma = system.sigma_lv(1.0)      # base state, m = 1 mol/kg
    drho = env.rho_l - env.rho_g
    lc = np.sqrt(sigma / (drho * env.g))
    print(f"sigma({salt_name}, m=1) = {sigma*1e3:.3f} mN/m ; l_c = {lc*1e3:.4f} mm ; "
          f"g = {env.g:.4f} ; drho = {drho:.2f}")

    theta = np.arange(10.0, 150.1, 2.5)
    D_fritz = FRITZ_C * theta * lc                       # m
    D_num = np.array([numerical_D(sigma, th, env) for th in theta])
    rel = 100.0 * (D_num - D_fritz) / D_fritz            # percent

    # console summary at reference angles
    print("\n theta   D_F(mm)  D_d(mm)   dev(%)")
    for th in (10, 20, 30, 45, 60, 75, 90, 120, 150):
        df = FRITZ_C * th * lc
        dd = numerical_D(sigma, float(th), env)
        print(f" {th:5.0f}  {df*1e3:7.3f}  {dd*1e3:7.3f}  {100*(dd-df)/df:+7.2f}")

    # ---- figure -------------------------------------------------------------
    if compact:
        apply_compact_style()
    # line widths (Fritz, model, deviation) and model marker size
    lw_f, lw_m, lw_r, ms = (1.3, 1.3, 1.3, 2.5) if compact else (1.6, 1.8, 1.6, 3.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(COMPACT_WIDTH_IN, 3.1) if compact else (9.2, 3.8))
    ax1.set_title("(a)", loc="left", fontweight="bold")
    ax2.set_title("(b)", loc="left", fontweight="bold")

    ax1.plot(theta, D_fritz * 1e3, "--", color="0.35", lw=lw_f,
             label=r"Fritz correlation $D_{\mathrm{F}}$")
    ax1.plot(theta, D_num * 1e3, "-", color="tab:blue", lw=lw_m, marker="o",
             ms=ms, markevery=2,
             label=r"This model $D_d$ (max-closable volume)")
    ax1.axvline(30.0, color="0.75", lw=0.8, ls=":")
    ax1.set_xlabel(r"Contact angle $\theta$ (deg)")
    ax1.set_ylabel(r"Detachment diameter (mm)")
    # The manuscript figure (KOH, no tag) carries no legend title: the state is
    # given in the caption.  Only the tagged comparison variants name the salt.
    # compact: legend below the axes, inside it would cover the Fritz line
    leg_kw = (dict(loc="upper center", bbox_to_anchor=(0.5, -0.27),
                   borderaxespad=0.0) if compact else dict(loc="upper left"))
    ax1.legend(frameon=False, fontsize=8, **leg_kw,
               title=(f"{salt_name}, $m$=1: $\\sigma$={sigma*1e3:.1f} mN/m"
                      if tag_salt else None),
               title_fontsize=8)

    ax2.axhspan(-2.0, 2.0, color="0.88", zorder=0)
    ax2.plot(theta, rel, "-", color="tab:red", lw=lw_r)
    ax2.axhline(0.0, color="0.6", lw=0.8)
    ax2.axvline(60.0, color="0.5", lw=0.9, ls="--")
    ax2.set_xlabel(r"Contact angle $\theta$ (deg)")
    ax2.set_ylabel(r"$(D_d - D_{\mathrm{F}})\,/\,D_{\mathrm{F}}$  (%)")

    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "fig", "fritz_validation")
    os.makedirs(outdir, exist_ok=True)
    save_kw = (dict(dpi=COMPACT_DPI, **COMPACT_SAVE_KW) if compact
               else dict(dpi=200, bbox_inches="tight"))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"fritz_sweep{tag}.{ext}"), **save_kw)
    print("\nwrote", os.path.join(outdir, f"fritz_sweep{tag}.{{pdf,png}}"))

    # raw data of both panels
    csv_path = os.path.join(outdir, f"fritz_sweep{tag}_data.csv")
    np.savetxt(csv_path, np.column_stack([theta, D_fritz * 1e3, D_num * 1e3, rel]),
               delimiter=",", comments="",
               header=(f"# salt={salt_name} fitted={fitted} sigma_mN_per_m={sigma*1e3:.6f} "
                       f"l_c_mm={lc*1e3:.6f} g={env.g} drho={drho}\n"
                       "theta_deg,D_F_mm,D_d_mm,rel_dev_percent"))
    print("wrote", csv_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", default="KOH", choices=sorted(_SALTS))
    ap.add_argument("--fitted", action="store_true",
                    help="use the data-fitted e-NRTL tau (enrtl_fit)")
    ap.add_argument("--suffix", default="", help="output file name suffix")
    ap.add_argument("--compact", action="store_true",
                    help="final-size layout, file name gets the suffix _compact")
    a = ap.parse_args()
    main(salt_name=a.salt, fitted=a.fitted, suffix=a.suffix, compact=a.compact)
