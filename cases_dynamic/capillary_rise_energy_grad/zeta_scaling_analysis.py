#!/usr/bin/env python3
"""Is there a single expression relating the contact-line friction ``zeta``
of the linear-friction (GNBC / MKT) law to the fluid properties?

Data: the nine Heshmati-Piri / Lunowa capillary-rise datasets (water,
soltrol, glycerol; three radii each) with ``zeta`` fitted per dataset on
the reduced model (``results/reduced_comparison.json``).

Steps
-----
1. Pooled per-fluid fit: one ``zeta`` per fluid across its three radii,
   and the L2 penalty relative to the per-radius fits (is ``zeta`` a fluid
   property or does it depend on R?).
2. Dimensionless groups: ``zeta/mu``, Ohnesorge ``Oh = mu / sqrt(rho gamma R)``,
   Bond, reference capillary number, molecular volume ``v_m = M/(rho N_A)``.
3. Candidate one- and two-parameter relations fitted in log space with
   leave-one-fluid-out (LOFO) prediction errors:
   (a) zeta = C mu;  (b) zeta = C mu^a;  (c) zeta/mu = C Oh^b;
   (d) zeta = C mu^a gamma^b (two parameters: exact on three fluids, so
   only reported);  (e) the free-energy / molecular-kinetic form of Blake &
   De Coninck, zeta = mu (v_m/lambda^3) exp(lambda^2 W_a / k_B T) with
   W_a = gamma (1 + cos theta_e): a single global lambda (one parameter)
   and the per-fluid lambda that reproduces the fit exactly.
4. Consistency with the Cox-Voinov fits: the trajectory-averaged effective
   friction of the fitted Cox-Voinov law versus the fitted linear zeta.

Outputs ``results/zeta_scaling.json``, ``fig/zeta_scaling.png`` and prints
the tables used in ``ZETA_SCALING.md``.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._data import _FLUID_RADII  # noqa: E402
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    CoxVoinov, LinearFriction,
)
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    MOLAR_MASS, l2_norm, params_from_drive, rise_ode_model,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")

K_B, N_A, T = 1.380649e-23, 6.02214076e23, 293.15


def load_fits() -> dict:
    with open(os.path.join(_RESULTS, "reduced_comparison.json")) as f:
        return json.load(f)


def pooled_fit(fluid: str, radii: list[float]) -> dict:
    """One zeta per fluid (sum of squared normalised L2 over the radii)."""
    drives = {R: ExperimentalDrive(fluid, R) for R in radii}
    setups = {}
    for R, d in drives.items():
        t0 = start_time(d)
        setups[R] = (d, params_from_drive(d), t0, d.t_max, float(d.h_exp(t0)), float(d.hdot_exp(t0)))

    def obj(q):
        z = math.exp(q)
        tot = 0.0
        for R, (d, prm, t0, t_end, h0, hd0) in setups.items():
            m = LinearFriction(d.theta_s_deg, prm.gamma, prm.mu, zeta=z)
            A = rise_ode_model(prm, m, t0, t_end, h0, hd0, dim=3)
            tot += l2_norm(A["h"], d.h_exp(A["t"])) ** 2
        return tot

    res = minimize_scalar(obj, bounds=(math.log(1e-4), math.log(1e5)), method="bounded",
                          options={"xatol": 1e-4})
    z = math.exp(res.x)
    per_R = {}
    for R, (d, prm, t0, t_end, h0, hd0) in setups.items():
        m = LinearFriction(d.theta_s_deg, prm.gamma, prm.mu, zeta=z)
        A = rise_ode_model(prm, m, t0, t_end, h0, hd0, dim=3)
        per_R[R] = l2_norm(A["h"], d.h_exp(A["t"]))
    return {"zeta": z, "l2_per_R": per_R}


def cox_voinov_effective_zeta(fluid: str, R: float, ln_ratio: float) -> float:
    """Trajectory-averaged gamma (cos theta_e - cos theta_d) / U of the fitted
    Cox-Voinov law (time-weighted over the Level-A trajectory)."""
    d = ExperimentalDrive(fluid, R)
    prm = params_from_drive(d)
    t0 = start_time(d)
    m = CoxVoinov(d.theta_s_deg, prm.gamma, prm.mu, ln_L_over_lambda=ln_ratio)
    A = rise_ode_model(prm, m, t0, d.t_max, float(d.h_exp(t0)), float(d.hdot_exp(t0)), dim=3)
    U = np.maximum(A["hdot"], 1e-9)
    z_t = prm.gamma * (math.cos(m.theta_e) - np.cos(A["theta_d"])) / U
    # weight by the contact-line displacement (where the friction acts)
    w = U * np.gradient(A["t"])
    return float(np.sum(z_t * w) / np.sum(w))


def lofo_log_fit(x: np.ndarray, y: np.ndarray, fluids: np.ndarray, form: str) -> dict:
    """Fit ln y = ln C + a ln x (or ln y = ln C for form 'const') with
    leave-one-fluid-out prediction; returns coefficients and errors."""
    lx, ly = np.log(x), np.log(y)

    def fit(mask):
        if form == "const":
            return np.array([ly[mask].mean(), 0.0])
        Amat = np.column_stack([np.ones(mask.sum()), lx[mask]])
        return np.linalg.lstsq(Amat, ly[mask], rcond=None)[0]

    c = fit(np.ones(len(x), bool))
    resid = ly - (c[0] + c[1] * lx)
    lofo = np.zeros(len(x))
    for f in np.unique(fluids):
        mask = fluids != f
        cf = fit(mask)
        lofo[~mask] = ly[~mask] - (cf[0] + cf[1] * lx[~mask])
    return {"lnC": float(c[0]), "C": float(math.exp(c[0])), "exponent": float(c[1]),
            "rms_log_resid": float(np.sqrt(np.mean(resid ** 2))),
            "max_factor_resid": float(math.exp(np.abs(resid).max())),
            "lofo_rms_log": float(np.sqrt(np.mean(lofo ** 2))),
            "lofo_max_factor": float(math.exp(np.abs(lofo).max()))}


def log_blake_deconinck_zeta(mu: float, v_m: float, lam: float, W_a: float) -> float:
    """ln zeta of the Blake - De Coninck form (log form avoids overflow)."""
    return math.log(mu) + math.log(v_m) - 3.0 * math.log(lam) + lam ** 2 * W_a / (K_B * T)


def blake_deconinck_zeta(mu: float, v_m: float, lam: float, W_a: float) -> float:
    return math.exp(min(log_blake_deconinck_zeta(mu, v_m, lam, W_a), 700.0))


def main() -> dict:
    fits = load_fits()
    rows = []
    for fluid, radii in _FLUID_RADII.items():
        for R_mm in radii:
            key = f"{fluid}_R{R_mm:g}mm"
            d = ExperimentalDrive(fluid, R_mm)
            prm = params_from_drive(d)
            z = fits[key]["fit"]["zeta"]
            lnr = fits[key]["fit"]["ln_L_over_lambda"]
            R = R_mm * 1e-3
            tq = np.linspace(d.t_min, d.t_max, 500)
            U_ref = float(np.max(np.abs(d.hdot_exp(tq))))
            v_m = MOLAR_MASS[fluid] / (prm.rho * N_A)
            rows.append({
                "fluid": fluid, "R_mm": R_mm, "zeta": z, "ln_L_over_lambda": lnr,
                "l2_lin": fits[key]["models"]["linear-friction"]["A"]["l2_h"],
                "mu": prm.mu, "rho": prm.rho, "gamma": prm.gamma, "theta_e_deg": prm.theta_e_deg,
                "zeta_over_mu": z / prm.mu,
                "Oh": prm.mu / math.sqrt(prm.rho * prm.gamma * R),
                "Bo": prm.rho * 9.81 * R * R / prm.gamma,
                "Ca_ref": prm.mu * U_ref / prm.gamma, "U_ref": U_ref,
                "v_m": v_m, "lam_m": v_m ** (1.0 / 3.0),
                "W_a": prm.gamma * (1.0 + math.cos(math.radians(prm.theta_e_deg))),
                "zeta_cox_eff": cox_voinov_effective_zeta(fluid, R_mm, lnr),
            })
    # 1. pooled per-fluid fits
    pooled = {f: pooled_fit(f, radii) for f, radii in _FLUID_RADII.items()}
    for r in rows:
        r["zeta_pooled"] = pooled[r["fluid"]]["zeta"]
        r["l2_pooled"] = pooled[r["fluid"]]["l2_per_R"][r["R_mm"]]

    print("dataset            zeta[Pa s]  zeta_pooled  L2(lin)  L2(pooled)  zeta/mu   Oh       Bo     Ca_ref   ln(L/lam)  zeta_cox_eff/mu")
    for r in rows:
        print(f"{r['fluid']:8s} R={r['R_mm']:<5g} {r['zeta']:9.4g}  {r['zeta_pooled']:9.4g}   {r['l2_lin']:.4f}   {r['l2_pooled']:.4f}"
              f"    {r['zeta_over_mu']:6.1f}  {r['Oh']:8.3g}  {r['Bo']:6.3f}  {r['Ca_ref']:8.3g}   {r['ln_L_over_lambda']:5.1f}     {r['zeta_cox_eff']/r['mu']:6.1f}")

    fl = np.array([r["fluid"] for r in rows])
    z = np.array([r["zeta"] for r in rows]); mu = np.array([r["mu"] for r in rows])
    Oh = np.array([r["Oh"] for r in rows]); gam = np.array([r["gamma"] for r in rows])
    Ca = np.array([r["Ca_ref"] for r in rows])
    zom = z / mu

    fits_out = {
        "zeta = C mu": lofo_log_fit(mu, zom, fl, "const"),
        "zeta = C mu^a": lofo_log_fit(mu, z, fl, "power"),
        "zeta/mu = C Oh^b": lofo_log_fit(Oh, zom, fl, "power"),
        "zeta/mu = C Ca_ref^b": lofo_log_fit(Ca, zom, fl, "power"),
        "zeta/mu = C gamma^b": lofo_log_fit(gam, zom, fl, "power"),
    }
    # exponent scan: spread of zeta / mu^a across fluids
    scan = {}
    for a in (0.5, 0.75, 1.0, 1.14, 1.25, 1.5, 2.0):
        q = np.log(z / mu ** a)
        scan[a] = float(math.exp(q.max() - q.min()))
    # two-parameter (exact on three fluids): zeta = C mu^a gamma^b
    Amat = np.column_stack([np.ones(len(z)), np.log(mu), np.log(gam)])
    c2 = np.linalg.lstsq(Amat, np.log(z), rcond=None)[0]
    fits_out["zeta = C mu^a gamma^b (2 params, exact on 3 fluids)"] = {
        "C": float(math.exp(c2[0])), "a": float(c2[1]), "b": float(c2[2]),
        "rms_log_resid": float(np.sqrt(np.mean((np.log(z) - Amat @ c2) ** 2)))}

    # (e) Blake - De Coninck: per-fluid effective lambda and a global lambda
    per_fluid_lambda = {}
    for f in _FLUID_RADII:
        rr = [r for r in rows if r["fluid"] == f]
        zt = np.exp(np.mean([math.log(r["zeta"]) for r in rr]))
        r0 = rr[0]
        g = lambda lam: log_blake_deconinck_zeta(r0["mu"], r0["v_m"], lam, r0["W_a"]) - math.log(zt)  # noqa: E731
        # zeta(lambda) ~ lambda^-3 exp(lambda^2 W_a/kT) has a minimum at
        # lambda_min = sqrt(3 kT / (2 W_a)); the physical root is the one
        # above it (molecular size), the one below is sub-atomic
        lam_min = math.sqrt(1.5 * K_B * T / r0["W_a"])
        zeta_min_over_mu = blake_deconinck_zeta(r0["mu"], r0["v_m"], lam_min, r0["W_a"]) / r0["mu"]
        entry = {"lambda_molecular_nm": r0["lam_m"] * 1e9,
                 "lambda_min_nm": lam_min * 1e9, "zeta_min_over_mu": zeta_min_over_mu,
                 "ln_zeta_over_mu": float(math.log(zt / r0["mu"])),
                 "dG_s_over_kT_if_prefactor_1": float(math.log(zt / r0["mu"]))}
        if g(lam_min) < 0.0:
            entry["lambda_nm"] = brentq(g, lam_min, 5e-9) * 1e9
            entry["lambda_small_root_nm"] = brentq(g, 0.02e-9, lam_min) * 1e9
        else:
            entry["lambda_nm"] = float("nan")   # fitted zeta below the model minimum
        per_fluid_lambda[f] = entry

    def global_lambda_fit(mask):
        def obj(lam_nm):
            lam = lam_nm * 1e-9
            res = [log_blake_deconinck_zeta(r["mu"], r["v_m"], lam, r["W_a"]) - math.log(r["zeta"])
                   for r, m in zip(rows, mask) if m]
            return float(np.mean(np.square(res)))
        res = minimize_scalar(obj, bounds=(0.1, 1.5), method="bounded")
        return res.x * 1e-9, obj(res.x)

    lam_g, mse_g = global_lambda_fit(np.ones(len(rows), bool))
    lofo = []
    for f in _FLUID_RADII:
        mask = fl != f
        lam_f, _ = global_lambda_fit(mask)
        for r in rows:
            if r["fluid"] == f:
                lofo.append(log_blake_deconinck_zeta(r["mu"], r["v_m"], lam_f, r["W_a"]) - math.log(r["zeta"]))
    fits_out["Blake-De Coninck, global lambda"] = {
        "lambda_nm": lam_g * 1e9, "rms_log_resid": float(math.sqrt(mse_g)),
        "max_factor_resid": float(math.exp(math.sqrt(mse_g) * 1.0)),
        "lofo_rms_log": float(np.sqrt(np.mean(np.square(lofo)))),
        "lofo_max_factor": float(math.exp(np.abs(lofo).max())),
        "pred_over_fit": {f: float(math.exp(np.mean([log_blake_deconinck_zeta(r["mu"], r["v_m"], lam_g, r["W_a"]) - math.log(r["zeta"])
                                                     for r in rows if r["fluid"] == f]))) for f in _FLUID_RADII}}

    print("\ncandidate relations (log-space fits; LOFO = leave-one-fluid-out prediction error):")
    for name, fo in fits_out.items():
        print(f"  {name:52s} " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in fo.items()))
    print("\nspread of zeta / mu^a across all nine datasets (max/min):")
    for a, s in scan.items():
        print(f"  a = {a:<5} spread x{s:.2f}")
    print("\nBlake - De Coninck per-fluid effective lambda (zeta = mu (v_m/lam^3) exp(lam^2 W_a/kT)):")
    for f, v in per_fluid_lambda.items():
        print(f"  {f:9s} lambda_eff = {v['lambda_nm']:.3f} nm  (v_m^(1/3) = {v['lambda_molecular_nm']:.3f} nm, "
              f"model minimum zeta/mu = {v['zeta_min_over_mu']:.1f} at {v['lambda_min_nm']:.2f} nm), "
              f"ln(zeta/mu) = {v['ln_zeta_over_mu']:.2f}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = {"water": "C0", "soltrol": "C1", "glycerol": "C2"}
    mu_line = np.logspace(-3.2, 0.3, 50)
    fa, fb = fits_out["zeta = C mu"], fits_out["zeta = C mu^a"]
    axes[0].loglog(mu_line, fa["C"] * mu_line, "k--", lw=1, label=f"zeta = {fa['C']:.0f} mu")
    axes[0].loglog(mu_line, fb["C"] * mu_line ** fb["exponent"], "k:", lw=1,
                   label=f"zeta = {fb['C']:.0f} mu^{fb['exponent']:.2f}")
    for r in rows:
        axes[0].loglog(r["mu"], r["zeta"], "o", color=cols[r["fluid"]], ms=7,
                       label=r["fluid"] if r["R_mm"] == _FLUID_RADII[r["fluid"]][0] else None)
        axes[0].loglog(r["mu"], r["zeta_cox_eff"], "x", color=cols[r["fluid"]], ms=7,
                       label="Cox-Voinov effective" if r["fluid"] == "water" and r["R_mm"] == 0.375 else None)
    axes[0].set_xlabel("mu [Pa s]"); axes[0].set_ylabel("zeta [Pa s]")
    axes[0].set_title("fitted contact-line friction vs viscosity"); axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    for r in rows:
        axes[1].semilogx(r["Oh"], r["zeta_over_mu"], "o", color=cols[r["fluid"]], ms=7)
    fc = fits_out["zeta/mu = C Oh^b"]
    Oh_line = np.logspace(-2.5, 1, 50)
    axes[1].semilogx(Oh_line, fc["C"] * Oh_line ** fc["exponent"], "k:", lw=1,
                     label=f"zeta/mu = {fc['C']:.0f} Oh^{fc['exponent']:.2f}")
    axes[1].axhline(fa["C"], color="k", ls="--", lw=1, label=f"zeta/mu = {fa['C']:.0f}")
    axes[1].set_xlabel("Oh = mu / sqrt(rho gamma R)"); axes[1].set_ylabel("zeta / mu")
    axes[1].set_title("dimensionless friction"); axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "zeta_scaling.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, "zeta_scaling.pdf"))
    plt.close(fig)
    out = {"rows": rows, "pooled": {f: {"zeta": v["zeta"], "l2_per_R": {str(k): x for k, x in v["l2_per_R"].items()}}
                                    for f, v in pooled.items()},
           "fits": fits_out, "exponent_scan": {str(k): v for k, v in scan.items()},
           "blake_deconinck_per_fluid": per_fluid_lambda,
           "constants": {"T": T, "molar_mass": MOLAR_MASS}}
    with open(os.path.join(_RESULTS, "zeta_scaling.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("  -> results/zeta_scaling.json, fig/zeta_scaling.png")
    return out


if __name__ == "__main__":
    main()
