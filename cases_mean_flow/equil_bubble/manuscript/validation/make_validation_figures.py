"""Regenerate the manuscript VALIDATION figures as vector PDF.

Three figures, each written to ``fig/validation/`` (relative to the
``equil_bubble`` case root) as both a vector ``.pdf`` and a raster ``.png``:

  * ``mars_scaling``                      -- D vs g (Earth vs Mars) and D vs
                                             molality, computed live from the
                                             detachment model.
  * ``nucleation_german2018_amplification`` -- sigma^3 CNT barrier / rate
                                             amplification, from the numbers in
                                             ``nucleation_german2018.md``.
  * ``uncertainty_tornado``               -- one-at-a-time D_d sensitivity
                                             (two panels), from the numbers in
                                             ``uncertainty_tornado.md``.

Run:
    cd cases_mean_flow/equil_bubble
    /home/endres/anaconda3/envs/ddg/bin/python \
        manuscript/validation/make_validation_figures.py

The three source markdown notes carry the provenance for every literature
number reproduced here.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The model lives in the equil_bubble case root; make it importable regardless
# of the invocation directory.
_CASE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _CASE_ROOT not in sys.path:
    sys.path.insert(0, _CASE_ROOT)

import bubble_enrtl_electrostatic_toy as toy  # noqa: E402
from make_water_figure_sets import fitted_salts  # noqa: E402
from fig_style import (apply_style, apply_compact_style, COMPACT_WIDTH_IN,  # noqa: E402
                       COMPACT_SAVE_KW, COMPACT_DPI)

# Compact layout (--compact): legend below the axes, as in decomposition.py.
_LEG_BELOW = dict(loc="upper center", bbox_to_anchor=(0.5, -0.27),
                  borderaxespad=0.0)

_FIG = os.path.join(_CASE_ROOT, "fig", "validation")

# Physical constants (mirror dilute_and_mars.md).
G_EARTH = 9.80665      # m/s^2
G_MARS = 3.72          # m/s^2
THETA_GAS = np.deg2rad(30.0)


# Display names for plot labels: a bare "H2SO4" prints without
# subscripts, so map it to mathtext.  KOH and KCl need no change.
_DISP = {"H2SO4": r"H$_2$SO$_4$"}


def disp(name: str) -> str:
    """Salt name typeset for plot labels."""
    return _DISP.get(name, name)


def _save(fig, name: str, compact: bool = False) -> None:
    os.makedirs(_FIG, exist_ok=True)
    png = os.path.join(_FIG, name + ".png")
    kw = COMPACT_SAVE_KW if compact else {"bbox_inches": "tight"}
    fig.savefig(png, dpi=COMPACT_DPI if compact else 140, facecolor="white", **kw)
    fig.savefig(os.path.join(_FIG, name + ".pdf"), facecolor="white", **kw)
    plt.close(fig)
    print(f"Wrote {os.path.join(_FIG, name)}.{{pdf,png}}")


def _write_csv(name: str, header: list, rows: list) -> None:
    """Raw data behind a figure, next to it in ``fig/validation/``."""
    import csv
    os.makedirs(_FIG, exist_ok=True)
    with open(os.path.join(_FIG, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {os.path.join(_FIG, name)}")


# ---------------------------------------------------------------------------
# Figure 1 -- Mars detachment scaling (computed live from the model)
# ---------------------------------------------------------------------------
def make_mars_scaling(salts, compact: bool = False) -> None:
    sfx = "_compact" if compact else ""
    # line width, model marker, Earth/Mars marker, panel (b) line width
    lw, ms, ms_pt, lw_b = (1.3, 2.5, 4.5, 1.3) if compact else (2.0, 4, 7, 1.8)
    koh = next(s for s in salts if s.name == "KOH")
    h2so4 = next(s for s in salts if s.name == "H2SO4")

    def D_of(sigma: float, g: float) -> float:
        return toy.detachment_volume(sigma, THETA_GAS, g=g,
                                     criterion="max_volume")["D"]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(COMPACT_WIDTH_IN, 3.6) if compact else (11.0, 4.4))

    # Panel (a): D vs g at fixed composition (KOH m = 6), model vs analytic
    # capillary-length scaling D ~ (sigma / (g * Delta_rho))^{1/2}.
    sigma_koh6, _ = toy.butler_surface_tension(6.0, koh)
    g_grid = np.linspace(2.0, 12.0, 40)
    D_model = np.array([D_of(sigma_koh6, g) for g in g_grid])
    D_ref = D_of(sigma_koh6, G_EARTH)
    D_analytic = D_ref * np.sqrt(G_EARTH / g_grid)

    axa.plot(g_grid, D_analytic * 1e3, "-", color="0.4", lw=lw,
             label=r"$D = D_\mathrm{Earth}\sqrt{g_\oplus/g}$")
    axa.plot(g_grid, D_model * 1e3, "o", ms=ms, color="tab:blue",
             label="Model (max-volume closure)")
    for g_pt, lab, col in ((G_EARTH, "Earth", "tab:green"),
                           (G_MARS, "Mars", "tab:red")):
        Dp = D_of(sigma_koh6, g_pt) * 1e3
        axa.axvline(g_pt, color=col, ls=":", lw=1.2)
        axa.plot([g_pt], [Dp], "s", color=col, ms=ms_pt)
        axa.annotate(f"{lab}\n{Dp:.2f} mm", (g_pt, Dp),
                     textcoords="offset points", xytext=(8, 4),
                     fontsize=8, color=col)
    axa.set_xlabel(r"Gravity $g$ (m s$^{-2}$)")
    axa.set_ylabel(r"Detachment diameter $D$ (mm)")
    axa.set_title("(a) $D$ vs gravity (KOH, $m=6$)")
    axa.legend(fontsize=8, **(_LEG_BELOW if compact else {"loc": "upper right"}))
    axa.grid(alpha=0.3)

    rel_dev = np.max(np.abs(D_model - D_analytic) / D_analytic)
    axa.text(0.03, 0.05,
             f"Max rel. dev. from $g^{{-1/2}}$: {rel_dev:.1e}",
             transform=axa.transAxes, fontsize=7.5, color="0.3")

    # Panel (b): D vs molality for KOH and H2SO4, Earth vs Mars.
    m_koh = np.linspace(0.1, 10.0, 30)
    m_h2so4 = np.linspace(0.1, 6.0, 30)
    mars_rows: list = []
    for salt, m_grid, col in ((koh, m_koh, "tab:blue"),
                              (h2so4, m_h2so4, "tab:orange")):
        sig = np.array([toy.butler_surface_tension(m, salt)[0] for m in m_grid])
        D_e = np.array([D_of(s, G_EARTH) for s in sig]) * 1e3
        D_m = np.array([D_of(s, G_MARS) for s in sig]) * 1e3
        for g_pt, D_arr in ((G_EARTH, D_e), (G_MARS, D_m)):
            mars_rows += [["b", salt.name, m, g_pt, 1e3 * sg, d] for m, sg, d in zip(m_grid, sig, D_arr)]
        axb.plot(m_grid, D_e, "-", color=col, lw=lw_b,
                 label=f"{disp(salt.name)}  Earth")
        axb.plot(m_grid, D_m, "--", color=col, lw=lw_b,
                 label=f"{disp(salt.name)}  Mars")
    axb.set_xlabel(r"Bulk molality $m$ (mol kg$^{-1}$)")
    axb.set_ylabel(r"Detachment diameter $D$ (mm)")
    axb.set_title("(b) $D$ vs composition (Earth vs Mars)")
    # fixed position (where "best" put it before 2026-12-04), clear of the note above
    axb.legend(fontsize=8, ncol=2,
               **(_LEG_BELOW if compact else {"loc": "center right"}))
    axb.grid(alpha=0.3)
    # compact: note in the empty band between the Earth and Mars curves
    axb.text(0.03, 0.47 if compact else 0.92,
             r"$D_\mathrm{Mars}/D_\mathrm{Earth}=\sqrt{g_\oplus/g_M}=1.624$"
             " (+62.4%)",
             transform=axb.transAxes, fontsize=8, color="0.3")

    rows = [["a_model", "KOH", 6.0, g, 1e3 * sigma_koh6, 1e3 * d] for g, d in zip(g_grid, D_model)]
    rows += [["a_analytic", "KOH", 6.0, g, 1e3 * sigma_koh6, 1e3 * d] for g, d in zip(g_grid, D_analytic)]
    rows += [["a_marker", "KOH", 6.0, g, 1e3 * sigma_koh6, 1e3 * D_of(sigma_koh6, g)] for g in (G_EARTH, G_MARS)]
    rows += mars_rows
    _write_csv(f"mars_scaling{sfx}_data.csv",
               ["panel", "salt", "m_mol_per_kg", "g_m_per_s2", "sigma_lv_mN_per_m", "D_mm"], rows)

    fig.suptitle("Mars detachment scaling: capillary length "
                 r"$a=\sqrt{\sigma/(g\,\Delta\rho)}\sim g^{-1/2}$",
                 fontsize=9 if compact else 11)
    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0, rect=[0, 0, 1, 0.97])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "mars_scaling" + sfx, compact)


# ---------------------------------------------------------------------------
# Figure 2 -- German 2018 CNT sigma^3 amplification
# (numbers transcribed from nucleation_german2018.md)
# ---------------------------------------------------------------------------
def make_nucleation(salts, compact: bool = False) -> None:
    sfx = "_compact" if compact else ""
    # line width, panel (a) marker, panel (b) marker
    lw, ms_a, ms_b = (1.3, 5, 4.5) if compact else (2.0, 8, 7)
    sigma_theirs = 72.000    # mN/m (German assumed pure water)
    # Our Butler value for 0.5 mol/L H2SO4, computed from the model (was a
    # transcribed constant, 72.699 mN/m, until 2026-12-04).  Molarity to
    # molality as in nucleation_german2018.md, Sec. 2 (density 1.030 g/mL).
    h2so4 = next(s for s in salts if s.name == "H2SO4")
    m_05 = 0.5 / ((1000 * 1.030 - 0.5 * 98.079) / 1000)
    sigma_ours = 1e3 * toy.butler_surface_tension(m_05, h2so4)[0]
    ratio_headline = sigma_ours / sigma_theirs
    Ea_kT = np.array([14.0, 20.0, 26.0])              # German barrier range
    print(f"nucleation: m = {m_05:.4f} mol/kg, sigma_ours = {sigma_ours:.3f} mN/m, "
          f"sigma +{100 * (ratio_headline - 1):.2f} %, barrier +{100 * (ratio_headline**3 - 1):.2f} %, "
          f"slowdown {np.exp(14 * (ratio_headline**3 - 1)):.2f} to {np.exp(26 * (ratio_headline**3 - 1)):.2f}")
    _write_csv(f"nucleation_german2018_amplification{sfx}_data.csv",
               ["quantity", "value"],
               [["m_H2SO4_mol_per_kg", m_05], ["sigma_ref_mN_per_m", sigma_theirs],
                ["sigma_ours_mN_per_m", sigma_ours], ["sigma_ratio", ratio_headline],
                ["barrier_ratio", ratio_headline**3]]
               + [[f"rate_slowdown_Ea_{Ea:.0f}kT", float(np.exp(Ea * (ratio_headline**3 - 1)))] for Ea in Ea_kT])

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(COMPACT_WIDTH_IN, 3.1) if compact else (11.0, 4.4))

    # Panel (a): barrier factor = (sigma_ours/sigma_theirs)^3 across a sigma band.
    r = np.linspace(1.00, 1.15, 100)
    axa.plot((r - 1) * 100, (r ** 3 - 1) * 100, "-", color="tab:purple",
             lw=lw, label=r"Barrier $\propto\sigma^3$")
    axa.plot([(ratio_headline - 1) * 100], [(ratio_headline ** 3 - 1) * 100],
             "o", ms=ms_a, color="tab:red",
             label=f"0.5 M H$_2$SO$_4$: +{(ratio_headline-1)*100:.2f}% "
                   rf"$\sigma$ $\to$ +{(ratio_headline**3-1)*100:.2f}% barrier")
    axa.set_xlabel(r"Surface-tension increment $\sigma_\mathrm{ours}/"
                   r"\sigma_\mathrm{ref}-1$ (%)")
    axa.set_ylabel("CNT barrier increment" + ("\n" if compact else " ")
                   + r"$\Delta G^*/\Delta G^*_\mathrm{ref}-1$ (%)")
    axa.set_title(r"(a) $\sigma^3$ barrier amplification")
    axa.legend(fontsize=8, **(_LEG_BELOW if compact else {"loc": "upper left"}))
    axa.grid(alpha=0.3)

    # Panel (b): rate slowdown J_theirs/J_ours vs E_a for the headline sigma.
    delta_barrier = ratio_headline ** 3 - 1.0        # fractional
    Ea_line = np.linspace(5, 30, 100)
    slowdown = np.exp(Ea_line * delta_barrier)       # J_theirs / J_ours
    axb.plot(Ea_line, slowdown, "-", color="tab:blue", lw=lw)
    for Ea in Ea_kT:
        s = np.exp(Ea * delta_barrier)
        axb.plot([Ea], [s], "o", ms=ms_b, color="tab:red")
        # compact: label up and to the left, the panel is too narrow on the right
        axb.annotate(rf"$E_a$={Ea:.0f} kT: ${s:.2f}\times$",
                     (Ea, s), textcoords="offset points",
                     xytext=(-5, 2) if compact else (6, -2),
                     ha="right" if compact else "left",
                     fontsize=8, color="tab:red")
    axb.axhline(1.0, color="0.6", ls=":", lw=1.0)
    axb.set_xlabel(r"Activation energy $E_a$ ($k_BT$)")
    axb.set_ylabel(r"Rate slowdown $J_\mathrm{ref}/J_\mathrm{ours}$")
    axb.set_title(r"(b) Rate amplification (exp of barrier)")
    axb.grid(alpha=0.3)
    # compact: note wrapped over three lines, below the curve at the right
    axb.text(*((0.97, 0.10) if compact else (0.03, 0.90)),
             f"+{(ratio_headline-1)*100:.2f}% $\\sigma$ "
             f"$\\to$ +{delta_barrier*100:.2f}% barrier\n"
             rf"$\to$ $\times${np.exp(Ea_kT[0] * delta_barrier):.1f} to "
             rf"{np.exp(Ea_kT[-1] * delta_barrier):.1f} slower" + ("\n" if compact else " ")
             + r"(German $E_a$=14 to 26 kT)",
             ha="right" if compact else "left",
             transform=axb.transAxes, fontsize=8, color="0.3")

    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    _save(fig, "nucleation_german2018_amplification" + sfx, compact)


# ---------------------------------------------------------------------------
# Figure 3 -- Detachment-diameter uncertainty tornado
# (numbers transcribed from uncertainty_tornado.md)
# ---------------------------------------------------------------------------
def make_tornado(compact: bool = False) -> None:
    sfx = "_compact" if compact else ""
    # Numbers from manuscript/validation/uncertainty_tornado_raw.json, written
    # by manuscript/validation/tornado.py (were transcribed constants until
    # 2026-12-04).  Rows are sorted by span, the most influential first.
    import json
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "uncertainty_tornado_raw.json")) as fh:
        raw = json.load(fh)
    labels = {"theta_0_deg": r"$\theta_0$  (30$\pm$5$^\circ$)",
              "sigma_scale": r"$\sigma$ level (in-window)",
              "delta": r"$\delta$ Nernst ($\pm$40%)",
              "C_dl": r"$C_{dl}$ ($\pm$25%)",
              "E_pzc": r"$E_{pzc}$ ($\pm$0.05 V)"}

    def rows_of(key):
        rws = sorted(raw[key], key=lambda r: -r["span"])
        return [(labels[r["key"]], r["Dlo"], r["Dhi"], r["span"], r["rel_span_pct"]) for r in rws]

    panel_a = {"base": raw["D0_novoltage_mm"], "rows": rows_of("tornado_novoltage")}
    panel_b = {"base": raw["base"]["D0_mm"], "rows": rows_of("tornado_bias")}
    _write_csv(f"uncertainty_tornado{sfx}_data.csv",
               ["panel", "input", "D_low_mm", "D_high_mm", "abs_swing_mm", "percent_of_base", "base_D_mm"],
               [[tag, r["key"], r["Dlo"], r["Dhi"], r["span"], r["rel_span_pct"], base]
                for tag, key, base in (("a_no_bias", "tornado_novoltage", panel_a["base"]),
                                       ("b_bias_0p30V", "tornado_bias", panel_b["base"]))
                for r in sorted(raw[key], key=lambda r: -r["span"])])

    fig, axes = plt.subplots(
        1, 2, figsize=(COMPACT_WIDTH_IN, 2.9) if compact else (11.5, 4.6))
    nl = "\n" if compact else " "
    titles = (f"(a) No applied voltage{nl}($D_d={panel_a['base']:.3f}$ mm)",
              rf"(b) Electrowetting active,{nl}$|E_{{cell}}-E_{{pzc}}|=0.30$ V"
              f"{nl}($D_d={panel_b['base']:.3f}$ mm)")

    for ax, panel, title in zip(axes, (panel_a, panel_b), titles):
        base = panel["base"]
        rows = panel["rows"]
        y = np.arange(len(rows))[::-1]      # most influential on top
        # Data extent across every bar and the base marker, used to set explicit
        # x-limits with margins so no bar or value label is clipped at the axes.
        xs = [base]
        for lab, lo, hi, dD, pct in rows:
            xs += [lo, hi]
        xmin, xmax = min(xs), max(xs)
        span = xmax - xmin
        for yi, (lab, lo, hi, dD, pct) in zip(y, rows):
            left = min(lo, hi)
            width = abs(hi - lo)
            ax.barh(yi, width, left=left, height=0.6,
                    color="tab:blue", alpha=0.75, edgecolor="0.3")
            if width > 5e-4:
                ax.text(max(lo, hi) + 0.015 * span, yi, f"{pct:.1f}%",
                        va="center", fontsize=8, color="0.25")
            else:
                ax.text(base + 0.015 * span, yi, "inactive",
                        va="center", fontsize=7.5, color="0.55")
        ax.axvline(base, color="tab:red", ls="--", lw=1.3 if compact else 1.4,
                   label=f"Base $D_d$ = {base:.3f} mm")
        # left margin for the bars, generous right margin for the value labels
        ax.set_xlim(xmin - 0.08 * span, xmax + 0.30 * span)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8 if compact else 9)
        ax.set_xlabel(r"Detachment diameter $D_d$ (mm)")
        ax.set_title(title, fontsize=9 if compact else 9.5)
        ax.legend(fontsize=8, **(_LEG_BELOW if compact else {"loc": "lower right"}))
        ax.grid(axis="x", alpha=0.3)

    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    _save(fig, "uncertainty_tornado" + sfx, compact)


def main(compact: bool = False) -> None:
    """compact -- final-size layout (6.5 in wide), written with the extra
    file name suffix ``_compact``, the standard files are left untouched."""
    (apply_compact_style if compact else apply_style)()
    salts, _ = fitted_salts()
    make_mars_scaling(salts, compact)
    make_nucleation(salts, compact)
    make_tornado(compact)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", action="store_true",
                    help="final-size layout, files get the suffix _compact")
    main(compact=ap.parse_args().compact)
