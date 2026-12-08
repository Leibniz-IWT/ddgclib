#!/usr/bin/env python3
"""Test the contact-line friction relations against the numbers tabulated in
the retrieved papers (``lit/``, see ``lit/README.md``).

Every number below is copied from a table or the text of the paper named;
no curve was digitised.  The relations tested are those of ZETA_SCALING.md:

    (C)  zeta = C mu                                   (zeta/mu constant)
    (B)  zeta = mu (v_m/lam^3) exp(lam^2 W_a / k_B T)   (Blake-De Coninck, one lam)
    (A)  zeta = mu  C          exp(lam^2 W_a / k_B T)   (same exponential, free prefactor)

1. Blake & Batts 2019 (DBP on PET, 15-55 C, plunging tape; Table 1 fluid
   properties, Table 2 MKT fits): the linear-regime friction at each
   temperature is zeta = k_B T / (kappa0_w lam^3).  Tests the TEMPERATURE
   dependence of (B): a fixed lam^2 W_a barrier predicts an Arrhenius drop of
   zeta/mu with T; the data decide.
2. Blake & Shikhmurzaev 2002 (water-glycerol on PET, 1.5-672 mPa s; Table 1
   and the MKT fit quoted in the text: l = 0.6 nm, K from 3.3e8 to 0.74e6 1/s
   inversely proportional to mu): tests the VISCOSITY / molecular-volume
   prefactor of (B) at nearly constant W_a.
3. O'Loughlin et al. 2013 (glycerol-water capillary rise in glass, Tables 1
   and 2): upper bounds on zeta from the absence of radius-dependent
   deviations from Washburn; compared with our glycerol fits.
4. Fernandez-Toledano, Blake, De Coninck 2019 (MD, Table 1): zeta versus
   theta_0 at fixed liquid: tests the exp(lam^2 W_a/k_B T) dependence on the
   solid-liquid interaction with lam = the lattice spacing.
5. Keller, Broje, Setty 2007 (Wilhelmy plate on glass, Tables 2-4): zeta/mu
   from the 20-80 um/s slope of cos(theta) for silicone oils and hydrocarbons
   at 15 and 25 C (coarse; plateau artefact above 150 um/s).
6. Our three glass fluids (results/zeta_scaling.json): refit of (A), (B), (C)
   with leave-one-fluid-out prediction, and the Level A cost of the
   O'Loughlin bound on the glycerol datasets.

Writes ``results/lit_comparison.json`` and prints the tables used in
ZETA_SCALING.md Section 4.2.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._data import _FLUID_RADII  # noqa: E402
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import LinearFriction  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    MOLAR_MASS, l2_norm, params_from_drive, rise_ode_model,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, "results")
K_B, N_A, H_PLANCK = 1.380649e-23, 6.02214076e23, 6.62607015e-34
LAM_GLASS = 0.317e-9          # ZETA_SCALING.md Section 3 (our three fluids on glass)


def ln_B(mu, v_m, lam, W_a, T):
    return math.log(mu) + math.log(v_m) - 3.0 * math.log(lam) + lam ** 2 * W_a / (K_B * T)


# ---------------------------------------------------------------------------
# 1. Blake & Batts 2019, Tables 1 and 2 (low-speed branch; high-speed too)
# ---------------------------------------------------------------------------
BLAKE2019 = {
    "T_C": [15, 25, 35, 45, 55],
    "mu_mPas": [26.4, 16.7, 11.2, 8.1, 6.6],
    "gamma_mNm": [35.0, 33.9, 32.9, 31.9, 30.9],
    "rho": [1049, 1041, 1034, 1026, 1018],
    "low": {"kappa0w_MHz": [0.645, 0.992, 1.45, 1.95, 2.35],
            "kappa0s_GHz": [11.3, 11.1, 10.9, 10.8, 10.6],
            "lam_nm_table": [0.931, 0.947, 0.963, 0.979, 1.060],
            # 1.060 at 55 C breaks the +0.016 nm / 10 C progression of the column and
            # is inconsistent with the paper's own zeta = 1.96 Pa s (298 mu) at 55 C
            # and with kappa0s = 10.6 GHz for dg_s = 29.7 mJ/m^2; 0.995 nm satisfies all
            # three, so it is used here (flagged as a correction of a likely misprint)
            "lam_nm": [0.931, 0.947, 0.963, 0.979, 0.995],
            "dgs_mJm2": [28.8, 29.0, 29.2, 29.5, 29.7]},
    "high": {"kappa0w_MHz": [3.87, 5.94, 8.67, 11.7, 14.1],
             "kappa0s_GHz": [67.7, 66.6, 65.5, 64.4, 63.4],
             "lam_nm": [0.752, 0.765, 0.778, 0.790, 0.802],
             "dgs_mJm2": [31.6, 31.9, 32.3, 32.6, 32.9]},
    "M_kg_per_mol": 0.27834,   # di-n-butyl phthalate
    "theta0_deg": 12.0,        # low-speed intercept quoted in Section 4.3 (static < 5 deg + hysteresis)
}


def blake2019() -> dict:
    d = BLAKE2019
    T = np.array(d["T_C"]) + 273.15
    mu = np.array(d["mu_mPas"]) * 1e-3
    gam = np.array(d["gamma_mNm"]) * 1e-3
    rho = np.array(d["rho"], float)
    v_L = d["M_kg_per_mol"] / (rho * N_A)
    W_a = gam * (1.0 + math.cos(math.radians(d["theta0_deg"])))
    out = {"T_C": d["T_C"], "mu": mu.tolist(), "W_a": W_a.tolist(), "branches": {}}
    print("1. Blake & Batts 2019: DBP on PET, linear-regime friction zeta = kT/(kappa0_w lam^3) per temperature")
    for br in ("low", "high"):
        b = d[br]
        k0w = np.array(b["kappa0w_MHz"]) * 1e6
        lam = np.array(b["lam_nm"]) * 1e-9
        zeta = K_B * T / (k0w * lam ** 3)
        # paper's own decomposition: zeta = mu v_L/lam^3 exp(lam^2 dg_s / kT)
        dgs = np.array(b["dgs_mJm2"]) * 1e-3
        zeta_decomp = mu * v_L / lam ** 3 * np.exp(lam ** 2 * dgs / (K_B * T))
        # our relation (B) with ONE fixed lam over the five temperatures, Arrhenius exponent
        def obj(lam_nm):
            l = lam_nm * 1e-9
            r = [ln_B(mu[i], v_L[i], l, W_a[i], T[i]) - math.log(zeta[i]) for i in range(5)]
            return float(np.mean(np.square(r)))
        res = minimize_scalar(obj, bounds=(0.1, 2.0), method="bounded")
        lam_fit = res.x * 1e-9
        pred_arr = np.array([math.exp(ln_B(mu[i], v_L[i], lam_fit, W_a[i], T[i])) for i in range(5)])
        # same relation with the solid-liquid factor frozen at the 25 C state
        # (T_ref = 298.15 K, W_a_ref = W_a(25 C)): only mu(T) and v_L(T) vary
        def obj2(lam_nm):
            l = lam_nm * 1e-9
            r = [ln_B(mu[i], v_L[i], l, W_a[1], 298.15) - math.log(zeta[i]) for i in range(5)]
            return float(np.mean(np.square(r)))
        res2 = minimize_scalar(obj2, bounds=(0.1, 2.0), method="bounded")
        lam_fit2 = res2.x * 1e-9
        pred_ref = np.array([math.exp(ln_B(mu[i], v_L[i], lam_fit2, W_a[1], 298.15)) for i in range(5)])
        zom = zeta / mu
        entry = {"zeta_Pas": zeta.tolist(), "zeta_over_mu": zom.tolist(),
                 "zeta_paper_decomposition": zeta_decomp.tolist(),
                 "dgs_over_Wa": (dgs / W_a).tolist(),
                 "zeta_over_mu_ratio_15_to_55": float(zom[0] / zom[-1]),
                 "fit_B_arrhenius": {"lam_nm": lam_fit * 1e9, "rms_log": math.sqrt(res.fun),
                                     "pred_zeta_over_mu": (pred_arr / mu).tolist(),
                                     "pred_ratio_15_to_55": float((pred_arr[0] / mu[0]) / (pred_arr[-1] / mu[-1]))},
                 "fit_B_frozen_factor": {"lam_nm": lam_fit2 * 1e9, "rms_log": math.sqrt(res2.fun),
                                         "pred_zeta_over_mu": (pred_ref / mu).tolist(),
                                         "pred_ratio_15_to_55": float((pred_ref[0] / mu[0]) / (pred_ref[-1] / mu[-1]))},
                 "lam_nm_used": b["lam_nm"]}
        out["branches"][br] = entry
        print(f"  {br}-speed branch (lam = {b['lam_nm']} nm):")
        print("    T[C]   mu[mPa s]  zeta[Pa s]  zeta/mu  dg_s/W_a   (B) Arrhenius lam=%.3f nm  (B) frozen factor lam=%.3f nm"
              % (lam_fit * 1e9, lam_fit2 * 1e9))
        for i in range(5):
            print(f"    {d['T_C'][i]:3d}    {mu[i]*1e3:6.1f}    {zeta[i]:7.3f}    {zom[i]:6.0f}   {dgs[i]/W_a[i]:.2f}"
                  f"        {pred_arr[i]/mu[i]:6.0f}                       {pred_ref[i]/mu[i]:6.0f}")
        print(f"    measured zeta/mu ratio 15 C / 55 C = {zom[0]/zom[-1]:.2f}; (B) Arrhenius predicts "
              f"{entry['fit_B_arrhenius']['pred_ratio_15_to_55']:.2f}; frozen solid-liquid factor predicts "
              f"{entry['fit_B_frozen_factor']['pred_ratio_15_to_55']:.2f}; zeta = C mu predicts 1.00")
    return out


# ---------------------------------------------------------------------------
# 2. Blake & Shikhmurzaev 2002, Table 1 + MKT fit quoted in the text
# ---------------------------------------------------------------------------
BLAKE2002 = {
    "wt_glycerol": [16, 43, 59, 68, 70, 80, 86, 95],
    "mu_mPas": [1.5, 4.2, 10, 19, 23, 58, 104, 672],
    "sigma_mNm": [69.7, 64.9, 65.3, 64.8, 63.5, 64.5, 65.8, 64.5],
    "theta_s_deg": [72.5, 67.0, 64.5, 65.5, 67.0, 65.2, 65.0, 62.0],
    "rho": [1036, 1104, 1150, 1175, 1181, 1208, 1224, 1248],
    "T_C": [22.0, 22.0, 21.1, 22.0, 24.0, 23.1, 22.3, 21.5],
    "l_nm": 0.6, "K_at_mu_1p5": 3.3e8, "K_at_mu_672": 0.74e6,   # K ~ 1/mu (text)
}


def blake2002() -> dict:
    d = BLAKE2002
    n = len(d["wt_glycerol"])
    mu = np.array(d["mu_mPas"]) * 1e-3
    T = np.array(d["T_C"]) + 273.15
    gam = np.array(d["sigma_mNm"]) * 1e-3
    th = np.radians(d["theta_s_deg"])
    rho = np.array(d["rho"], float)
    W_a = gam * (1.0 + np.cos(th))
    l = d["l_nm"] * 1e-9
    K = d["K_at_mu_1p5"] * 1.5e-3 / mu          # inverse proportionality stated in the paper
    zeta = K_B * T / (K * l ** 3)
    # mixture molecular volume from the mole-fraction-weighted molar mass
    w = np.array(d["wt_glycerol"]) / 100.0
    x_g = (w / 0.09209) / (w / 0.09209 + (1 - w) / 0.018015)
    M = x_g * 0.09209 + (1 - x_g) * 0.018015
    v_m = M / (rho * N_A)
    pred_B = np.array([math.exp(ln_B(mu[i], v_m[i], LAM_GLASS, W_a[i], T[i])) for i in range(n)])
    print("\n2. Blake & Shikhmurzaev 2002: water-glycerol on PET; zeta = kT/(K l^3), l = 0.6 nm, K ~ 1/mu")
    print("   wt%  mu[mPa s]  W_a[mN/m]  v_m[A^3]  zeta[Pa s]  zeta/mu   (B) glass lam 0.317 nm: zeta/mu")
    for i in range(n):
        print(f"   {d['wt_glycerol'][i]:3d}   {mu[i]*1e3:6.1f}     {W_a[i]*1e3:5.1f}     {v_m[i]*1e30:5.1f}    {zeta[i]:7.3f}    {zeta[i]/mu[i]:5.1f}        {pred_B[i]/mu[i]:5.1f}")
    print(f"   endpoint check: K(672 mPa s) = {K[-1]:.3g} 1/s (paper: {d['K_at_mu_672']:.3g})")
    return {"wt": d["wt_glycerol"], "mu": mu.tolist(), "W_a": W_a.tolist(), "v_m": v_m.tolist(),
            "zeta": zeta.tolist(), "zeta_over_mu": (zeta / mu).tolist(),
            "pred_B_glass_lam_zeta_over_mu": (pred_B / mu).tolist()}


# ---------------------------------------------------------------------------
# 3. O'Loughlin et al. 2013, Tables 1 and 2
# ---------------------------------------------------------------------------
OLOUGHLIN2013 = {"wt": [99.5, 85.0, 70.0], "sigma_mNm": [63.8, 64.5, 65.3], "rho": [1255, 1221, 1181],
                 "eta_Pas": [1.11, 0.11, 0.02], "zeta_max_Pas": [21.3, 2.45, 0.47],
                 "r_mm": [0.215, 0.465], "T_C": 22.0}


def oloughlin(rows: list[dict]) -> dict:
    d = OLOUGHLIN2013
    print("\n3. O'Loughlin et al. 2013: upper bounds on zeta (glass capillaries, r = 0.215-0.465 mm)")
    out = {"wt": d["wt"], "eta": d["eta_Pas"], "zeta_max": d["zeta_max_Pas"],
           "zeta_max_over_eta": [z / e for z, e in zip(d["zeta_max_Pas"], d["eta_Pas"])]}
    for i in range(3):
        print(f"   {d['wt'][i]:5.1f} wt% glycerol  eta = {d['eta_Pas'][i]:.2f} Pa s  zeta <= {d['zeta_max_Pas'][i]:5.2f} Pa s  "
              f"zeta/eta <= {out['zeta_max_over_eta'][i]:.1f}")
    gly = [r for r in rows if r["fluid"] == "glycerol"]
    print("   our glycerol fits (Heshmati-Piri / Lunowa, R = 0.25, 0.5, 1 mm): zeta = "
          + ", ".join(f"{r['zeta']:.1f}" for r in gly) + f" Pa s, mu = {gly[0]['mu']:.2f}, zeta/mu = "
          + ", ".join(f"{r['zeta_over_mu']:.0f}" for r in gly))
    # cost of the bound on our glycerol datasets (Level A)
    cost = {}
    for r in gly:
        dr = ExperimentalDrive("glycerol", r["R_mm"])
        prm = params_from_drive(dr)
        t0 = start_time(dr)
        h0, hd0 = float(dr.h_exp(t0)), float(dr.hdot_exp(t0))
        res = {}
        for name, z in (("fitted", r["zeta"]), ("oloughlin_bound", d["zeta_max_Pas"][0]), ("static", 0.0)):
            m = (LinearFriction(dr.theta_s_deg, prm.gamma, prm.mu, zeta=z) if z > 0
                 else LinearFriction(dr.theta_s_deg, prm.gamma, prm.mu, zeta=1e-9))
            A = rise_ode_model(prm, m, t0, dr.t_max, h0, hd0, dim=3)
            res[name] = l2_norm(A["h"], dr.h_exp(A["t"]))
        A_param = d["zeta_max_Pas"][0] * prm.rho * 9.81 * (r["R_mm"] * 1e-3) ** 2 / (8 * prm.gamma * prm.mu)
        res["A_at_bound"] = A_param
        res["A_at_fit"] = r["zeta"] * prm.rho * 9.81 * (r["R_mm"] * 1e-3) ** 2 / (8 * prm.gamma * prm.mu)
        cost[f"R{r['R_mm']:g}mm"] = res
        print(f"   R = {r['R_mm']:<4g} mm: L2(h) fitted {res['fitted']:.4f}, with zeta = 21.3 Pa s {res['oloughlin_bound']:.4f}, "
              f"static {res['static']:.4f}; O'Loughlin's A = zeta rho g R^2/(8 sigma eta): {res['A_at_bound']:.2f} at the bound, "
              f"{res['A_at_fit']:.2f} at our fit")
    out["level_A_cost_on_our_glycerol"] = cost
    return out


# ---------------------------------------------------------------------------
# 4. Fernandez-Toledano, Blake, De Coninck 2019, Table 1 (MD)
# ---------------------------------------------------------------------------
FT2019 = {"C_SL": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "theta0_deg": [137, 122, 110, 92, 79, 58],
          "zeta_MKT_mPas": [0.15, 0.20, 0.32, 0.41, 0.50, 0.68],
          "zeta1_mPas": [0.15, 0.21, 0.31, 0.43, 0.53, 0.74],
          "gamma_mNm": 2.84, "eta_mPas": 0.264, "T_K": 33.0, "lam_nm": 0.393}


def ft2019() -> dict:
    d = FT2019
    th = np.radians(d["theta0_deg"])
    W_a = d["gamma_mNm"] * 1e-3 * (1.0 + np.cos(th))
    z = np.array(d["zeta_MKT_mPas"]) * 1e-3
    eta = d["eta_mPas"] * 1e-3
    # Abscissa in 1/nm^2: with W_a/kT in 1/m^2 (~2e18) the intercept column of
    # the design matrix is below lstsq's rcond and was silently dropped, which
    # turned this into a zero-intercept fit (slope 0.073 nm^2, dg_s/W_a = 0.48).
    x = W_a / (K_B * d["T_K"]) * 1e-18               # W_a / kT  [1/nm^2]
    y = np.log(z / eta)
    A = np.column_stack([np.ones(len(x)), x])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    icpt, lam2_eff = c[0], c[1]                      # slope = lam^2 * (dg_s/W_a)  [nm^2]
    lam_lattice = d["lam_nm"]
    ratio = lam2_eff / lam_lattice ** 2              # = dg_s / W_a if lam = lattice spacing
    ratio_jump = lam2_eff / 0.43 ** 2                # ... or the 0.43 nm jump distance they report
    resid = y - A @ c
    slope0 = float(np.dot(x, y) / np.dot(x, x))      # the old zero-intercept fit, for the record
    resid0 = y - slope0 * x
    print("\n4. Fernandez-Toledano et al. 2019 (MD, LJ liquid, T = 33 K): ln(zeta/eta) vs W_a/kT")
    print(f"   theta0 137 -> 58 deg: zeta/eta {z[0]/eta:.2f} -> {z[-1]/eta:.2f}; two-parameter fit: intercept "
          f"{icpt:.3f} (prefactor {math.exp(icpt):.2f}), slope = lam_eff^2 = {lam2_eff:.3f} nm^2 -> lam_eff = "
          f"{math.sqrt(lam2_eff):.3f} nm: dg_s/W_a = {ratio:.2f} (lattice 0.393 nm), {ratio_jump:.2f} (jump 0.43 nm); "
          f"rms log resid {np.sqrt(np.mean(resid**2)):.3f}")
    print(f"   (zero-intercept fit, formerly reported: slope {slope0:.3f} nm^2, dg_s/W_a = {slope0/lam_lattice**2:.2f}, "
          f"rms log resid {np.sqrt(np.mean(resid0**2)):.3f})")
    return {"theta0_deg": d["theta0_deg"], "W_a": W_a.tolist(), "zeta_over_eta": (z / eta).tolist(),
            "intercept": float(icpt), "prefactor": math.exp(icpt), "lam_eff_nm": math.sqrt(lam2_eff),
            "dgs_over_Wa_if_lam_lattice": ratio, "dgs_over_Wa_if_lam_jump": ratio_jump,
            "rms_log_resid": float(np.sqrt(np.mean(resid ** 2))),
            "zero_intercept_fit": {"lam_eff_nm": math.sqrt(slope0), "dgs_over_Wa_if_lam_lattice": slope0 / lam_lattice ** 2,
                                   "rms_log_resid": float(np.sqrt(np.mean(resid0 ** 2)))}}


# ---------------------------------------------------------------------------
# 5. Keller, Broje, Setty 2007, Tables 2-4 (Wilhelmy, glass slides)
# ---------------------------------------------------------------------------
KELLER2007 = {
    "U_um_s": [20, 80, 175, 264],
    "liquids": {
        "silicone oil 50, 25 C": {"mu": 0.050, "gamma": 19.7e-3, "cos": [1.0000, 1.0004, 0.9812, 0.9682]},
        "silicone oil 975, 25 C": {"mu": 0.975, "gamma": 20.9e-3, "cos": [0.8983, 0.7206, 0.5368, 0.4723]},
        "HydroCal 300, 15 C": {"mu": 0.342, "gamma": 32.5e-3, "cos": [0.8394, 0.7506, 0.6479, 0.6206]},
        "HydroCal 300, 25 C": {"mu": 0.162, "gamma": 31.8e-3, "cos": [0.829, 0.8059, 0.8055, 0.8065]},
        "Pt McIntyre crude, 15 C": {"mu": 0.024, "gamma": 28.3e-3, "cos": [0.9884, 0.9543, 0.9288, 0.9231]},
        "Pt McIntyre crude, 25 C": {"mu": 0.014, "gamma": 27.3e-3, "cos": [0.979, 0.9557, 0.9299, 0.9276]},
        "IFO-120, 15 C": {"mu": 1.540, "gamma": 32.4e-3, "cos": [0.8969, 0.6183, 0.4154, 0.3896]},
        "IFO-120, 25 C": {"mu": 0.487, "gamma": 31.8e-3, "cos": [0.916, 0.7481, 0.6141, 0.5878]},
    },
}


def keller2007() -> dict:
    d = KELLER2007
    U = np.array(d["U_um_s"]) * 1e-6
    print("\n5. Keller et al. 2007 (Wilhelmy plate, glass): linear friction from the 20 -> 80 um/s slope of cos(theta)")
    out = {}
    for name, q in d["liquids"].items():
        c = np.array(q["cos"])
        zeta = q["gamma"] * (c[0] - c[1]) / (U[1] - U[0])
        out[name] = {"zeta_Pas": zeta, "zeta_over_mu": zeta / q["mu"]}
        print(f"   {name:26s} mu = {q['mu']*1e3:7.1f} mPa s  zeta = {zeta:7.2f} Pa s  zeta/mu = {zeta/q['mu']:7.1f}")
    print("   (coarse: four speeds, cos(theta) +/- 0.01, plateau above 150-200 um/s not described by any friction law)")
    return out


# ---------------------------------------------------------------------------
# 6. our three glass fluids: relation variants with LOFO
# ---------------------------------------------------------------------------
def our_fluids(rows: list[dict]) -> dict:
    fl = sorted(set(r["fluid"] for r in rows), key=lambda f: list(_FLUID_RADII).index(f))
    per = {}
    for f in fl:
        rr = [r for r in rows if r["fluid"] == f]
        per[f] = {"mu": rr[0]["mu"], "W_a": rr[0]["W_a"], "v_m": rr[0]["v_m"],
                  "ln_zom": float(np.mean([math.log(r["zeta_over_mu"]) for r in rr]))}
    T = 293.15
    x = np.array([per[f]["W_a"] / (K_B * T) for f in fl])
    y = np.array([per[f]["ln_zom"] for f in fl])
    lv = np.array([math.log(per[f]["v_m"]) for f in fl])

    def fit_A(mask):
        A = np.column_stack([np.ones(mask.sum()), x[mask]])
        return np.linalg.lstsq(A, y[mask], rcond=None)[0]

    def fit_B(mask):
        # ln(zeta/mu) = ln v_m - 3 ln lam + lam^2 x : one parameter
        def obj(lam_nm):
            l = lam_nm * 1e-9
            return float(np.mean(np.square(y[mask] - (lv[mask] - 3 * math.log(l) + l * l * x[mask]))))
        return minimize_scalar(obj, bounds=(0.1, 1.5), method="bounded").x * 1e-9

    out = {}
    cA = fit_A(np.ones(3, bool))
    lamB = fit_B(np.ones(3, bool))
    predA = cA[0] + cA[1] * x
    predB = lv - 3 * math.log(lamB) + lamB ** 2 * x
    predC = np.full(3, y.mean())
    lofo = {"A": [], "B": [], "C": []}
    for i in range(3):
        m = np.ones(3, bool); m[i] = False
        c = fit_A(m); lofo["A"].append(float(y[i] - (c[0] + c[1] * x[i])))
        l = fit_B(m); lofo["B"].append(float(y[i] - (lv[i] - 3 * math.log(l) + l * l * x[i])))
        lofo["C"].append(float(y[i] - y[m].mean()))
    out["fluids"] = fl
    out["A"] = {"C": math.exp(cA[0]), "lam_nm": math.sqrt(max(cA[1], 0)) * 1e9,
                "rms_log": float(np.sqrt(np.mean((y - predA) ** 2))),
                "lofo_max_factor": float(math.exp(np.abs(lofo["A"]).max()))}
    out["B"] = {"lam_nm": lamB * 1e9, "rms_log": float(np.sqrt(np.mean((y - predB) ** 2))),
                "lofo_max_factor": float(math.exp(np.abs(lofo["B"]).max()))}
    out["C"] = {"C": math.exp(y.mean()), "rms_log": float(np.sqrt(np.mean((y - predC) ** 2))),
                "lofo_max_factor": float(math.exp(np.abs(lofo["C"]).max()))}
    print("\n6. our three fluids on glass: ln(zeta/mu) = ln C + lam^2 W_a/kT (A, 2 params) | "
          "ln(v_m/lam^3) + lam^2 W_a/kT (B, 1 param) | const (C)")
    for k, v in out.items():
        if k != "fluids":
            print(f"   ({k}) " + ", ".join(f"{a}={b:.4g}" for a, b in v.items()))
    return out


def main() -> dict:
    with open(os.path.join(_RESULTS, "zeta_scaling.json")) as f:
        rows = json.load(f)["rows"]
    out = {"blake2019": blake2019(), "blake2002": blake2002(), "oloughlin2013": oloughlin(rows),
           "fernandez_toledano2019": ft2019(), "keller2007": keller2007(), "our_glass_fluids": our_fluids(rows)}
    with open(os.path.join(_RESULTS, "lit_comparison.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n  -> results/lit_comparison.json")
    return out


if __name__ == "__main__":
    main()
