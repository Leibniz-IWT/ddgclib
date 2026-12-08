#!/usr/bin/env python3
"""Zero-fit capillary rise from the three surface energies.

The angle-free molecular-kinetic model (``MolecularKineticEnergy``,
registry key ``mkt-energy``) takes gamma_LV, gamma_SV - gamma_SL, mu, rho,
M, the site spacing lambda and T, and returns the contact-line speed from
the unbalanced Young force per unit length,

    U = 2 K0 lambda sinh( f lambda^2 / (2 k_B T) ),
    K0 = k_B T / (mu v_m) exp(-lambda^2 W_a / k_B T),   W_a = gamma_LV + gamma_SV - gamma_SL.

With the single lambda = 0.317 nm of ZETA_SCALING.md (pinned on the fitted
linear frictions, not on these curves) nothing is fitted per dataset.  This
script runs the Level A column model with that closure for all nine
Heshmati-Piri / Lunowa datasets and compares with

* the per-dataset fitted linear friction (``results/reduced_comparison.json``),
* the linear small-force limit of the same closure
  (``LinearFriction.from_molecular_kinetic``), which isolates the sinh
  non-linearity,
* the static-angle Washburn model (no contact-line dissipation).

It also reports how non-linear the force law is along each trajectory
(``f lambda^2 / (2 k_B T)``: the sinh argument) and, for the water tube,
the Level C discrete meniscus run with ``--mobility force``.

Outputs ``results/mkt_energy_prediction.json`` and ``fig/mkt_energy_prediction.png``.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._data import _FLUID_RADII  # noqa: E402
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    LinearFriction, MolecularKineticEnergy, StaticAngle,
)
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    MOLAR_MASS, l2_norm, params_from_drive, rise_ode_model,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
K_B = 1.380649e-23


def run_dataset(fluid: str, R_mm: float, lam: float, T: float, fits: dict) -> dict:
    d = ExperimentalDrive(fluid, R_mm)
    prm = params_from_drive(d)
    t0, t_end = start_time(d), d.t_max
    h0, hd0 = float(d.h_exp(t0)), float(d.hdot_exp(t0))
    cos_e = math.cos(math.radians(d.theta_s_deg))
    mkt = MolecularKineticEnergy(prm.gamma, prm.gamma * cos_e, prm.mu, prm.rho,
                                 MOLAR_MASS[fluid], lam=lam, T=T)
    lin = LinearFriction.from_molecular_kinetic(d.theta_s_deg, prm.gamma, prm.mu, prm.rho,
                                                MOLAR_MASS[fluid], lam=lam, T=T)
    key = f"{fluid}_R{R_mm:g}mm"
    zeta_fit = fits.get(key, {}).get("fit", {}).get("zeta")
    models = {"mkt-energy (zero fit)": mkt, "linear limit (zero fit)": lin,
              "static angle": StaticAngle(d.theta_s_deg, prm.gamma, prm.mu)}
    if zeta_fit is not None:
        models["linear-friction (fitted zeta)"] = LinearFriction(d.theta_s_deg, prm.gamma, prm.mu,
                                                                 zeta=zeta_fit)
    out = {"fluid": fluid, "R_mm": R_mm, "t0": t0, "t_end": t_end,
           "theta_e_deg": d.theta_s_deg, "W_a": mkt.W_a, "delta_gamma": mkt.delta_gamma,
           "K0": mkt.K0, "zeta_linear": mkt.zeta_linear, "zeta_fit": zeta_fit, "models": {}}
    for name, m in models.items():
        A = rise_ode_model(prm, m, t0, t_end, h0, hd0, dim=3)
        h_exp = np.asarray(d.h_exp(A["t"]))
        entry = {"l2_h": l2_norm(A["h"], h_exp),
                 "err_h_final_rel": float((A["h"][-1] - h_exp[-1]) / h_exp[-1]),
                 "t": A["t"].tolist(), "h": A["h"].tolist(),
                 "theta_d_deg": np.degrees(A["theta_d"]).tolist()}
        if name.startswith("mkt-energy"):
            f = np.array([mkt.force_of_speed(float(u)) for u in A["hdot"]])
            entry["sinh_arg_max"] = float(np.max(np.abs(f)) * lam ** 2 / (2.0 * K_B * T))
            entry["f_max_N_per_m"] = float(np.max(np.abs(f)))
        out["models"][name] = entry
    out["h_exp"] = {"t": out["models"]["static angle"]["t"],
                    "h": np.asarray(d.h_exp(np.array(out["models"]["static angle"]["t"]))).tolist()}
    return out


def main(lam_nm: float = 0.317, T: float = 293.15) -> dict:
    with open(os.path.join(_RESULTS, "reduced_comparison.json")) as f:
        fits = json.load(f)
    lam = lam_nm * 1e-9
    rows = []
    print(f"zero-fit three-energy MKT (lambda = {lam_nm} nm, T = {T} K); L2(h) vs experiment")
    print("dataset             W_a[mN/m]  K0[1/s]   zeta_lin  zeta_fit   L2 mkt   L2 lin-limit  L2 fitted  L2 static  sinh-arg")
    for fluid, radii in _FLUID_RADII.items():
        for R_mm in radii:
            r = run_dataset(fluid, R_mm, lam, T, fits)
            rows.append(r)
            m = r["models"]
            print(f"{fluid:8s} R={R_mm:<5g}  {r['W_a']*1e3:7.2f}   {r['K0']:8.3g}  {r['zeta_linear']:8.3g}  "
                  f"{(r['zeta_fit'] or float('nan')):8.3g}   {m['mkt-energy (zero fit)']['l2_h']:.4f}   "
                  f"{m['linear limit (zero fit)']['l2_h']:.4f}        "
                  f"{m.get('linear-friction (fitted zeta)', {}).get('l2_h', float('nan')):.4f}     "
                  f"{m['static angle']['l2_h']:.4f}    {m['mkt-energy (zero fit)']['sinh_arg_max']:.3f}")
    summary = {}
    for name in ("mkt-energy (zero fit)", "linear limit (zero fit)",
                 "linear-friction (fitted zeta)", "static angle"):
        v = [r["models"][name]["l2_h"] for r in rows if name in r["models"]]
        summary[name] = {"l2_mean": float(np.mean(v)), "l2_max": float(np.max(v)),
                         "l2_per_fluid": {f: float(np.mean([r["models"][name]["l2_h"] for r in rows
                                                            if r["fluid"] == f and name in r["models"]]))
                                          for f in _FLUID_RADII}}
    print("\nmean L2 over the nine datasets:")
    for name, s in summary.items():
        print(f"  {name:32s} mean {s['l2_mean']:.4f}  max {s['l2_max']:.4f}  "
              + "  ".join(f"{f} {x:.4f}" for f, x in s["l2_per_fluid"].items()))

    # figure: h(t) per fluid, one panel per fluid with the three radii
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    styles = {"mkt-energy (zero fit)": ("C3", "-"), "linear-friction (fitted zeta)": ("C0", "--"),
              "static angle": ("0.5", ":")}
    for ax, fluid in zip(axes, _FLUID_RADII):
        for r in [x for x in rows if x["fluid"] == fluid]:
            t = np.array(r["h_exp"]["t"])
            ax.plot(t, 100 * np.array(r["h_exp"]["h"]), "k.", ms=2,
                    label="experiment" if r["R_mm"] == _FLUID_RADII[fluid][0] else None)
            for name, (c, ls) in styles.items():
                if name in r["models"]:
                    ax.plot(t, 100 * np.array(r["models"][name]["h"]), color=c, ls=ls, lw=1.2,
                            label=name if r["R_mm"] == _FLUID_RADII[fluid][0] else None)
        ax.set_title(f"{fluid} (R = {', '.join(f'{R:g}' for R in _FLUID_RADII[fluid])} mm)")
        ax.set_xlabel("t [s]"); ax.set_ylabel("h [cm]"); ax.grid(alpha=0.3)
        if fluid == "glycerol":
            ax.set_xscale("log")
        ax.legend(fontsize=7)
    fig.suptitle(f"Level A with the angle-free three-energy MKT closure, lambda = {lam_nm} nm, nothing fitted")
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "mkt_energy_prediction.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, "mkt_energy_prediction.pdf"))
    plt.close(fig)
    out = {"lambda_nm": lam_nm, "T": T, "summary": summary,
           "datasets": [{k: v for k, v in r.items() if k not in ("h_exp",)} for r in rows]}
    # drop the dense curves from the json except the time base of one model
    for r in out["datasets"]:
        for name, m in r["models"].items():
            for k in ("t", "h", "theta_d_deg"):
                m.pop(k, None)
    with open(os.path.join(_RESULTS, "mkt_energy_prediction.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("  -> results/mkt_energy_prediction.json, fig/mkt_energy_prediction.png")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-nm", type=float, default=0.317)
    ap.add_argument("--T", type=float, default=293.15)
    a = ap.parse_args()
    main(a.lam_nm, a.T)
