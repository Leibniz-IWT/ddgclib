"""
reproduce_manuscript_fit.py
===========================

Re-run the manuscript's e-NRTL fit (Sec. 3.2, Table 2) from the source data
and follow the fitted parameters through the Butler equation (Eq. 3) to the
surface tensions and detachment sizes quoted in the paper.  Every number is
compared against the value printed in the manuscript (tex_langmuir_v2).

What is checked, in order:
  1. FIT        tau_cw, tau_wc for KOH, H2SO4, KCl and the in-window fit
                quality, exactly as detachment_fitted.fit_salt /
                make_enrtl_fit_figure.fit_salt do it (same data files, same
                windows, same objective, same SHGO call).
  2. EQUATION   Eq. (2) as typeset in sections/model.tex, implemented here
                from the TeX, against the code's g_ex_over_RT (enrtl_fit and
                the toy used downstream), and Eq. (1) reduced to the pair
                {water, salt} against the second term of Eq. (2).
  3. SIGMA      Butler sigma_lv(m) from the fitted salts at the molalities
                quoted in Sec. 4.1 / 4.2, the 0.05-1 M increments compared
                with Weissenborn and Pugh, and the KOH detachment bias at
                m = 10 (Sec. 4.2, Fig. 10).

Run from cases_mean_flow/equil_bubble:
    python enrtl_fit/reproduce_manuscript_fit.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CASE = os.path.dirname(_HERE)
for p in (_CASE, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import bubble_enrtl_electrostatic_toy as toy          # noqa: E402
import enrtl_binary as eb                              # noqa: E402
from datasets import available_datasets, load_csv     # noqa: E402
from detachment_fitted import BASE, SALT_EXTRA         # noqa: E402

# Manuscript values (tex_langmuir_v2), with the precision they are printed at.
TABLE2 = {   # methods.tex, Table 2: tau_cw, tau_wc, {obs: RMS-rel %}
    "KOH":   (-4.65, +7.02, {"gamma_pm": 6.6, "phi": 3.6}),
    "H2SO4": (-4.37, +7.09, {"phi": 4.6}),
    "KCl":   (-3.09, +4.20, {"gamma_pm": 0.8, "phi": 0.3}),
}
# Section 3 values: surface model with the per-system BETA_SURFACE, the fitted
# A_H2SO4 and the measured sigma0 of H2SO4 (2026-12-04, manuscript/
# tex_langmuir_rebuttal/studies/beta_per_system/NUMBERS.md).  Universal beta
# 0.7915: 94.0, 74.1, 78.5, 77.5, 73.3, 75.9, +1.43, +1.49, 3.97, -12.5.
# Values of the submitted manuscript (beta = 1, sigma0 = 155 mN/m): 88.9, 86.6,
# 78.4, 77.1, 73.4, 75.9, slopes +1.40 and +1.52, ratio 0.71, V_d 3.64 mm^3,
# bias -10 %.
SIGMA_QUOTED = {   # (salt, m): sigma_lv in mN/m, results_sigma.tex 4.1 and 4.2
    ("KOH", 10.0): 95.0, ("H2SO4", 6.0): 74.5, ("KCl", 4.803): 78.4,
    ("KOH", 3.0): 77.5, ("H2SO4", 1.0): 73.4, ("KCl", 3.0): 75.9,   # I_m = 3
}
SLOPE_QUOTED = {"KOH": +1.43, "H2SO4": +1.50}   # mN/m per M, 0.05-1 M window
WP_STATIC = {"KOH": 1.98, "H2SO4": 0.44}         # Weissenborn and Pugh 1996
VD_QUOTED = (2.66, 4.02)                          # mm^3, KOH m=10, const / full
BIAS_QUOTED = -12.9                               # % (D_const - D_full)/D_full

M_W = eb.M_W
ok_all = True


def check(label: str, value: float, ref: float, tol: float, unit: str = "") -> None:
    global ok_all
    good = abs(value - ref) <= tol
    ok_all &= good
    print(f"  {'OK ' if good else 'XX '} {label:46s} {value:+10.4f} {unit:8s}"
          f" manuscript {ref:+8.3f}  (tol {tol:g})")


# --------------------------------------------------------------------------- #
# 1. the fit, exactly as the pipeline performs it
# --------------------------------------------------------------------------- #
def fit_salt(name: str, csv_path: str):
    _, template, m_max = BASE[name]
    data = load_csv(csv_path, system=name)
    keep = data["m"] <= m_max                      # fit window of Table 2
    data = {k: (v[keep] if isinstance(v, np.ndarray) else v)
            for k, v in data.items()}
    use = tuple(o for o in ("gamma_pm", "phi")
                if o in data and np.any(np.isfinite(data[o])))
    p_fit = eb.fit_tau(data, template, use=use)   # SHGO, n=256, iters=3, sobol
    return p_fit, data, use, m_max


print("=" * 78)
print("1. FIT: lumped e-NRTL (tau_cw, tau_wc) to gamma_pm and phi, Table 2")
print("=" * 78)
ds = available_datasets()
fits = {}
for name in ("KOH", "H2SO4", "KCl"):
    p, data, use, m_max = fit_salt(name, ds[name])
    fits[name] = p
    t_cw, t_wc, qual = TABLE2[name]
    print(f"{name}: {os.path.basename(ds[name])}, window m <= {m_max:g}, "
          f"{len(data['m'])} points, observables {use}")
    check("tau_cw", p.tau_cw, t_cw, 0.005)
    check("tau_wc", p.tau_wc, t_wc, 0.005)
    pred = eb.predict(data["m"], p)
    for obs in use:
        d = data[obs]
        mask = np.isfinite(d)
        rel = 100.0 * np.sqrt(np.mean(((pred[obs][mask] - d[mask]) / d[mask]) ** 2))
        check(f"RMS-rel {obs} in window", rel, qual[obs], 0.05, "%")

# --------------------------------------------------------------------------- #
# 2. Eq. (2) as typeset (model.tex) against the code
# --------------------------------------------------------------------------- #
print("=" * 78)
print("2. EQUATION: Eq. (2) from the TeX vs the code; Eq. (1) pair form")
print("=" * 78)


def g_ex_molar_eq2(x_w, x_c, x_a, p: eb.ENRTLParams) -> float:
    """g^ex/RT, Eq. (2) of model.tex, written from the typeset formula."""
    x_s = x_c + x_a
    I_x = 0.5 * (p.z_c ** 2 * x_c + p.z_a ** 2 * x_a)
    pdh = -(1.0 / M_W) ** 0.5 * (4.0 * p.A_phi * I_x / p.rho) \
        * np.log(1.0 + p.rho * I_x ** 0.5)
    G_cw, G_wc = np.exp(-p.alpha * p.tau_cw), np.exp(-p.alpha * p.tau_wc)
    nrtl = x_w * x_s * (p.tau_cw * G_cw / (x_w + x_s * G_cw)
                        + p.tau_wc * G_wc / (x_s + x_w * G_wc))
    return pdh + nrtl


def g_ex_molar_eq1_pair(x_w, x_s, p: eb.ENRTLParams) -> float:
    """Eq. (1), general NRTL, for the two components {w, s}:
    sum_i x_i (sum_j x_j G_ji tau_ji) / (sum_k x_k G_ki), tau_ii = 0,
    with tau_sw = tau_cw, tau_ws = tau_wc, one alpha."""
    tau = {("s", "w"): p.tau_cw, ("w", "s"): p.tau_wc,
           ("w", "w"): 0.0, ("s", "s"): 0.0}
    x = {"w": x_w, "s": x_s}
    G = {k: np.exp(-p.alpha * v) for k, v in tau.items()}
    return sum(x[i] * sum(x[j] * G[(j, i)] * tau[(j, i)] for j in x)
               / sum(x[k] * G[(k, i)] for k in x) for i in x)


worst_eq2 = worst_eq1 = worst_toy = 0.0
for name, p in fits.items():
    salt = eb.to_toy_salt(p, name, **SALT_EXTRA[name])
    for m in (0.1, 1.0, 3.0, 6.0, 10.0):
        n_w, n_s = 1.0 / M_W, m
        x_w, x_c, x_a, n_t = eb._mole_fractions(n_w, n_s, p)
        g_code = eb.g_ex_over_RT(n_w, n_s, p) / n_t
        g_toy = toy.g_ex_over_RT(n_w, n_s, salt) / n_t
        g_eq2 = g_ex_molar_eq2(x_w, x_c, x_a, p)
        nrtl_eq1 = g_ex_molar_eq1_pair(x_w, x_c + x_a, p)
        nrtl_eq2 = g_eq2 - g_ex_molar_eq2(x_w, x_c, x_a,
                                          eb.replace(p, tau_cw=0.0, tau_wc=0.0))
        worst_eq2 = max(worst_eq2, abs(g_eq2 - g_code))
        worst_toy = max(worst_toy, abs(g_toy - g_code))
        worst_eq1 = max(worst_eq1, abs(nrtl_eq1 - nrtl_eq2))
print(f"  max |Eq.(2) as typeset - enrtl_binary.g_ex_over_RT|  = {worst_eq2:.1e}")
print(f"  max |toy.g_ex_over_RT (downstream) - enrtl_binary|    = {worst_toy:.1e}")
print(f"  max |Eq.(1) pair {{w,s}} - short-range term of Eq.(2)| = {worst_eq1:.1e}")
ok_all &= max(worst_eq2, worst_toy, worst_eq1) < 1e-12

# --------------------------------------------------------------------------- #
# 3. Butler sigma_lv(m) (Eq. 3) and the detachment numbers quoted
# --------------------------------------------------------------------------- #
print("=" * 78)
print("3. SIGMA: fitted tau -> to_toy_salt -> Butler (Eq. 3) -> quoted values")
print("=" * 78)
salts = {name: eb.to_toy_salt(p, name, **SALT_EXTRA[name])
         for name, p in fits.items()}


def sigma_mN(name: str, m: float) -> float:
    return 1e3 * toy.butler_surface_tension(m, salts[name])[0]


check("sigma_lv(m -> 0), all salts", sigma_mN("KOH", 1e-6), 71.97, 0.005, "mN/m")
for (name, m), ref in SIGMA_QUOTED.items():
    check(f"sigma_lv {name} m = {m:g}", sigma_mN(name, m), ref, 0.05, "mN/m")


def m_to_c(m: float, V_app: float) -> float:
    """molality -> molarity with the apparent molar volume (sigma_finalize.py)."""
    return m / (1000.0 * (1.0 / toy.RHO_W + m * V_app))


for name in ("KOH", "H2SO4"):
    m_grid = np.linspace(0.0, BASE[name][2], 201)
    c = np.array([m_to_c(m, salts[name].V_app) for m in m_grid])
    s = np.array([sigma_mN(name, max(m, 1e-9)) for m in m_grid])
    mask = (c >= 0.05) & (c <= 1.0)
    slope = np.polyfit(c[mask], s[mask], 1)[0]
    check(f"d(sigma)/dc {name}, 0.05-1 M", slope, SLOPE_QUOTED[name], 0.005,
          "mN/m/M")
ratio = SLOPE_QUOTED["KOH"] / WP_STATIC["KOH"]
check("KOH predicted/measured increment", ratio, 0.72, 0.005)

theta = np.deg2rad(30.0)                          # base state, Sec. 3.1
r_full = toy.detachment_volume(1e-3 * sigma_mN("KOH", 10.0), theta)
r_const = toy.detachment_volume(1e-3 * sigma_mN("KOH", 0.05), theta)
check("V_d KOH m=10, constant sigma", 1e9 * r_const["V"], VD_QUOTED[0], 0.005, "mm^3")
check("V_d KOH m=10, fitted sigma(m)", 1e9 * r_full["V"], VD_QUOTED[1], 0.005, "mm^3")
check("D_d bias (D_const - D_full)/D_full", 100.0 * (r_const["D"] - r_full["D"]) / r_full["D"],
      BIAS_QUOTED, 0.5, "%")

print("=" * 78)
print("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED (see XX lines)")
print("=" * 78)
