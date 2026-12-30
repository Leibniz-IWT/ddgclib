"""
make_enrtl_fit_figure.py
========================

Appendix B figure: demonstrate the lumped two-parameter electrolyte-NRTL fit
against its source activity/osmotic data.

  * KOH and KCl:  mean-ionic activity coefficient gamma_pm AND osmotic
                  coefficient phi (Hamer & Wu 1972).
  * H2SO4:        osmotic coefficient phi only (Que et al. 2011, digitised).

Each panel shows the data (points), the fitted e-NRTL curve (solid inside the
fit window, dashed as extrapolation beyond it), the shaded fit window, and the
in-window fit RMS.  Uses exactly the fit performed elsewhere in the pipeline
(enrtl_fit.enrtl_binary least-squares on tau_cw, tau_wc).

Run:
    /home/endres/anaconda3/envs/ddg/bin/python make_enrtl_fit_figure.py
Out:
    fig/enrtl_fit/enrtl_fit_manuscript.{pdf,png}
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import enrtl_fit.enrtl_binary as eb
from enrtl_fit.datasets import load_csv, available_datasets
from fig_style import apply_style

apply_style()

TEMPLATES = {"KCl": eb.KCL_TEMPLATE, "KOH": eb.KOH_TEMPLATE,
             "H2SO4": eb.H2SO4_TEMPLATE}
FIT_RANGE = {"H2SO4": 6.0, "KOH": 10.0}          # KCl: full range
DISP = {"KOH": "KOH", "KCl": "KCl", "H2SO4": r"H$_2$SO$_4$"}
YLAB = {"gamma_pm": r"Mean ionic activity coeff. $\gamma_\pm$",
        "phi": r"Osmotic coefficient $\phi$"}


def fit_salt(system, data, m_max=None):
    """Least-squares fit of (tau_cw, tau_wc); return (params, fit-window data)."""
    p0 = TEMPLATES.get(system, eb.ENRTLParams())
    d = data
    if m_max is not None:
        keep = data["m"] <= m_max
        d = {k: (v[keep] if isinstance(v, np.ndarray) else v)
             for k, v in data.items()}
    use = tuple(o for o in ("gamma_pm", "phi")
                if o in d and np.any(np.isfinite(d[o])))
    p = eb.fit_tau(d, p0, use=use)   # SHGO global fit
    return p, d


def draw_panel(ax, salt, obs, data, p, first=False):
    mmax = FIT_RANGE.get(salt)
    m, d = data["m"], data[obs]
    mask = np.isfinite(d)
    m_line = np.linspace(max(1e-3, m[mask].min() * 0.5),
                         m[mask].max() * 1.02, 300)
    # gamma_pm from the closed expression: the quadrature in eb.predict depends
    # on the grid (24 % low for KOH on this uniform one).
    pred = (eb.mean_ionic_activity_coeff_exact(m_line, p) if obs == "gamma_pm"
            else eb.predict(m_line, p)[obs])

    if mmax is not None:
        ax.axvspan(0.0, mmax, color="0.90", zorder=0, label="fit window")
    ax.plot(m[mask], d[mask], "o", color="k", ms=4.0, zorder=5, label="data")
    if mmax is not None:
        inw = m_line <= mmax
        ax.plot(m_line[inw], pred[inw], "-", color="tab:blue", lw=1.9,
                label="fitted e-NRTL")
        ax.plot(m_line[~inw], pred[~inw], "--", color="tab:blue", lw=1.4,
                label="extrapolation")
    else:
        ax.plot(m_line, pred, "-", color="tab:blue", lw=1.9,
                label="fitted e-NRTL")

    if obs == "gamma_pm":
        ax.set_yscale("log")
    ax.set_xlabel(r"Molality $m$ (mol/kg)")
    ax.set_ylabel(YLAB[obs])
    if first:
        ax.legend(fontsize=8, loc="best")


def main():
    ds = available_datasets()
    fits = {}
    for s in ("KOH", "KCl", "H2SO4"):
        data = load_csv(ds[s], system=s)
        p, _ = fit_salt(s, data, FIT_RANGE.get(s))
        fits[s] = (data, p)
        print(f"  {s}: tau_cw={p.tau_cw:.3f} tau_wc={p.tau_wc:.3f}")

    fig, axd = plt.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "e"]],
                                  figsize=(7.9, 9.3))
    panels = [("a", "KOH", "gamma_pm"), ("b", "KOH", "phi"),
              ("c", "KCl", "gamma_pm"), ("d", "KCl", "phi"),
              ("e", "H2SO4", "phi")]
    for lab, salt, obs in panels:
        ax = axd[lab]
        data, p = fits[salt]
        draw_panel(ax, salt, obs, data, p, first=(lab == "a"))
        ax.set_title(f"({lab}) {DISP[salt]}", loc="left", fontweight="bold")

    fig.tight_layout()
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "fig", "enrtl_fit")
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"enrtl_fit_manuscript.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("wrote", os.path.join(outdir, "enrtl_fit_manuscript.{pdf,png}"))


if __name__ == "__main__":
    main()
