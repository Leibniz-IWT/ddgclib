"""
detachment_fitted.py
====================

Produce the generalised non-ideality / detachment figures using the REAL
FITTED e-NRTL parameters (from enrtl_fit/) instead of the hand-tuned
"representative" ones, for every electrolyte system that has a dataset on disk.

This closes the loop: enrtl_fit fits tau to data -> to_toy_salt -> a fitted
ElectrochemicalSystem -> the same detachment pipeline / figures as
detachment_rates_case.py, but data-backed.

Run:  python detachment_fitted.py            # KOH + H2SO4 (manuscript figure)
      python detachment_fitted.py --kcl      # + KCl (Hamer & Wu 1972), _KCL tag
      python detachment_fitted.py --r2       # KOH + H2SO4 + KCl, _r2 tag + _r2_data.csv
      python detachment_fitted.py --r2 --compact   # final-size layout, _r2_compact tag
Out:  fig/detachment_rates/fitted_nonideality.png
      fig/detachment_rates/fitted_nonideality_KCL.png   (--kcl)
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

import bubble_enrtl_electrostatic_toy as toy
import enrtl_fit.enrtl_binary as eb
from enrtl_fit.datasets import load_csv, available_datasets
from pulloff_models import ConstantSigma
from systems import KOH_WATER, H2SO4_WATER, KCL_WATER

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig", "detachment_rates")

# base system + fit template + max fit molality per salt (electrolysis regime;
# KCl: full Hamer & Wu range up to saturation at 4.803 mol/kg)
BASE = {"KOH": (KOH_WATER, eb.KOH_TEMPLATE, 10.0),
        "H2SO4": (H2SO4_WATER, eb.H2SO4_TEMPLATE, 6.0),
        "KCl": (KCL_WATER, eb.KCL_TEMPLATE, 4.803)}
# extra toy.Salt fields needed by to_toy_salt (mirror the toy's Salt defs)
SALT_EXTRA = {"KOH": dict(sigma0=toy.SIGMA0_KOH_PURE, A_s=toy.A_KOH, V_app=27e-6, k_sech=0.134),
              "H2SO4": dict(sigma0=toy.SIGMA0_H2SO4_PURE, A_s=toy.A_H2SO4, V_app=53e-6, k_sech=0.099),
              "KCl": dict(sigma0=toy.SIGMA0_KCL_PURE, A_s=toy.A_KCL, V_app=26.85e-6, k_sech=0.102)}
from fig_style import SALT_COLORS as COLORS, SALT_LINESTYLES as LINESTYLES


def fit_salt(system_name, csv_path):
    """Fit tau to the dataset and return (fitted toy.Salt, p_fit, m_max)."""
    base, template, m_max = BASE[system_name]
    data = load_csv(csv_path, system=system_name)
    if m_max is not None:
        keep = data["m"] <= m_max
        data = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    use = tuple(o for o in ("gamma_pm", "phi")
                if o in data and np.any(np.isfinite(data[o])))
    p_fit = eb.fit_tau(data, template, use=use)   # SHGO global fit
    salt = eb.to_toy_salt(p_fit, system_name + "_fit", **SALT_EXTRA[system_name])
    return salt, p_fit, m_max


def fitted_system(system_name, csv_path):
    """A copy of the base ElectrochemicalSystem with the FITTED salt."""
    base = BASE[system_name][0]
    salt, p_fit, m_max = fit_salt(system_name, csv_path)
    return replace(base, salt=salt, name=f"{system_name} (fitted e-NRTL)"), p_fit, m_max


def sigma_rel_uncertainty(system_name, csv_path, floor=0.05):
    """Concentration-dependent relative uncertainty on ``sigma_lv(m)``.

    Anchored to how well the fitted e-NRTL reproduces its source osmotic data at
    each molality. The osmotic coefficient phi is the observable most directly
    tied to the water activity, and hence to the Butler sigma_lv, so its relative
    model-data deviation is used as the sigma_lv uncertainty proxy (falling back
    to gamma_pm only if phi is absent). The deviation is floored at ``floor``
    (the baseline in-window sigma_lv uncertainty) and taken as a monotone,
    non-decreasing envelope in m: fit confidence does not recover as the model is
    pushed further beyond its fit window. Returns a callable ``rel(m)``.

    This replaces a flat, molality-independent sigma uncertainty in the
    uncertainty quantification so that the propagated spread reflects the fit's
    own loss of confidence at high concentration.
    """
    _, p_fit, _ = fit_salt(system_name, csv_path)     # windowed fit
    data = load_csv(csv_path, system=system_name)      # full-range source data
    m = np.asarray(data["m"], float)
    obs = ("phi" if ("phi" in data and np.any(np.isfinite(data["phi"])))
           else "gamma_pm")
    d = np.asarray(data[obs], float)
    mask = np.isfinite(d)
    order = np.argsort(m[mask])
    m_o = m[mask][order]
    d_o = d[mask][order]
    dev = np.abs(eb.predict(m_o, p_fit)[obs] - d_o) / np.abs(d_o)
    dev = np.maximum.accumulate(np.maximum(dev, floor))   # monotone, floored

    def rel(mq):
        return float(np.interp(mq, m_o, dev, left=dev[0], right=dev[-1]))
    return rel


def _Dd(system, m):
    sig = system.sigma_lv(m)
    r = toy.detachment_volume(sig, system.theta_0)
    return r["D"] if r["converged"] else np.nan


# Display names for plot labels: a bare "H2SO4" prints without
# subscripts, so map it to mathtext.  KOH and KCl need no change.
_DISP = {"H2SO4": r"H$_2$SO$_4$"}


def disp(name: str) -> str:
    """Salt name typeset for plot labels."""
    return _DISP.get(name, name)


def main(include=("KOH", "H2SO4"), tag="", data_csv=False, compact=False):
    """Fitted non-ideality figure for the systems in ``include``.

    ``tag`` is appended to the output filename (e.g. ``"_KCL"`` for the KCl
    comparison chain -> ``fitted_nonideality_KCL.png``); the default call is
    unchanged (KOH + H2SO4 -> ``fitted_nonideality.png``).  ``data_csv``
    also writes every plotted line to ``fitted_nonideality{tag}_data.csv``.
    ``compact`` draws the figure at its final size (6.5 in, lettering of
    Figures 12 and 13, legends below the axes) and appends ``_compact`` to
    the filename.
    """
    ds = {s: p for s, p in available_datasets().items()
          if s in BASE and s in include}
    if not ds:
        print("No electrolysis-system datasets found; nothing to plot.")
        return
    print(f"Building fitted systems for: {list(ds)}")

    from fig_style import (apply_style, apply_compact_style, COMPACT_WIDTH_IN,
                           COMPACT_SAVE_KW, COMPACT_DPI)
    (apply_compact_style if compact else apply_style)()
    plt.rcParams.update({"figure.dpi": 110})
    if compact:
        tag += "_compact"
        figsize, nl = (COMPACT_WIDTH_IN, 3.7), "\n"
        leg = dict(loc="upper center", bbox_to_anchor=(0.5, -0.27),
                   borderaxespad=0.0, handlelength=2.6)
        save_kw, dpi = COMPACT_SAVE_KW, COMPACT_DPI
    else:
        figsize, nl, leg = (12.8, 4.9), " ", {}
        save_kw, dpi = dict(bbox_inches="tight"), 140
    fig, (axS, axB) = plt.subplots(1, 2, figsize=figsize)

    for system_name, path in ds.items():
        sysf, p_fit, m_max = fitted_system(system_name, path)
        c = COLORS.get(system_name, "C2")
        ls = LINESTYLES.get(system_name, "-")
        m = np.linspace(0.05, m_max, 40)
        sig = np.array([sysf.sigma_lv(mi) for mi in m])
        sig0 = sysf.sigma_lv(0.05)                      # dilute-limit (literature const-sigma)
        Dd = np.array([_Dd(sysf, mi) for mi in m])
        Dd_const = np.array([toy.detachment_volume(sig0, sysf.theta_0)["D"]] * len(m))

        axS.plot(m, 1e3 * sig, color=c, ls=ls,
                 label=f"{disp(system_name)}: fitted e-NRTL "
                       f"($\\tau_{{cw}}$={p_fit.tau_cw:.2f},$\\tau_{{wc}}$={p_fit.tau_wc:.2f})")
        axS.axhline(1e3 * sig0, color="k", ls=":")
        # Bias OF the constant-sigma model, referenced to the composition-aware
        # one: (D_const - D_full)/D_full.  Negative, because sigma_lv(m) > sig0
        # and D_d ~ sqrt(sigma), so neglecting sigma_lv(m) UNDER-predicts D_d.
        # (The reverse reference, (D_full - D_const)/D_const, is the same fact
        # with the opposite sign and a slightly larger magnitude: +11% vs -10%
        # for KOH at m=10.)
        axB.plot(m, 100 * (Dd_const - Dd) / Dd, color=c, ls=ls,
                 label=disp(system_name))

    axS.set_xlabel(r"Bulk molality $m$ (mol kg$^{-1}$)")
    axS.set_ylabel(r"Surface tension $\sigma_{lv}$ (mN m$^{-1}$)")
    axS.set_title(f"(a) Fitted e-NRTL $\\sigma_{{lv}}(m)${nl}vs fixed-$\\sigma$ (dotted)")
    axS.legend(fontsize=8, **leg)
    axB.set_ylim(top=0)                    # top axis is the zero baseline
    axB.set_xlabel(r"Bulk molality $m$ (mol kg$^{-1}$)")
    axB.set_ylabel(r"Detachment-diameter bias $\Delta D_d/D_d$ (%)")
    axB.set_title(f"(b) Model-form bias from neglecting{nl}$\\sigma(m)$ (data-fitted)")
    axB.legend(fontsize=8, **leg)
    if compact:
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    os.makedirs(_FIG, exist_ok=True)
    out = os.path.join(_FIG, f"fitted_nonideality{tag}.png")
    fig.savefig(out, dpi=dpi, facecolor="white", **save_kw)
    fig.savefig(out[:-4] + ".pdf", facecolor="white", **save_kw)
    if data_csv:
        import csv
        with open(out[:-4] + "_data.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["panel", "label", "color", "linestyle", "linewidth", "alpha", "x", "y"])
            for panel, ax in (("a_sigma_lv_mN_per_m", axS), ("b_bias_percent", axB)):
                for ln in ax.get_lines():
                    for x, y in zip(*ln.get_data()):
                        w.writerow([panel, ln.get_label(), ln.get_color(), ln.get_linestyle(),
                                    ln.get_linewidth(), ln.get_alpha() or "", x, y])
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    import sys
    if "--r2" in sys.argv[1:]:        # manuscript Figure 8 (three salts) with raw data
        main(include=("KOH", "H2SO4", "KCl"), tag="_r2", data_csv=True,
             compact="--compact" in sys.argv[1:])
    elif "--kcl" in sys.argv[1:]:
        main(include=("KOH", "H2SO4", "KCl"), tag="_KCL")
    else:
        main()
