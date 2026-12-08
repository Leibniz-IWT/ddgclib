#!/usr/bin/env python3
"""Compare dynamic contact-angle models on the reduced capillary-rise
models against the nine Heshmati-Piri / Lunowa datasets.

For every fluid / radius pair:

* Level A (Washburn + ``theta_d(hdot)``): static angle, measured CA(t),
  Kistler (no free parameter), Cox-Voinov (``ln(L/lambda)`` fitted),
  linear friction / GNBC (``zeta`` fitted).
* Level B (lumped meniscus, angle as a state, contact-line mobility law)
  for the velocity-dependent models with the Level-A fitted parameter.

Outputs ``results/reduced_comparison.json`` and the figures
``fig/reduced_h_<fluid>.png`` / ``fig/reduced_theta_<fluid>.png``.

Usage:  python cases_dynamic/capillary_rise_energy_grad/run_reduced_comparison.py [--fluid water]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from cases_dynamic.capillary_rise.src._data import _FLUID_RADII  # noqa: E402
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    CoxVoinov, ExperimentalAngle, Kistler, LinearFriction, StaticAngle,
)
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    fit_scalar_parameter, l2_norm, lumped_meniscus_solve, params_from_drive, rise_ode_model,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
os.makedirs(_FIG, exist_ok=True)
os.makedirs(_RESULTS, exist_ok=True)

_STYLE = {
    "static": dict(color="r", ls=":", lw=1.3),
    "experimental": dict(color="g", ls="-", lw=1.4),
    "kistler": dict(color="m", ls="-.", lw=1.3),
    "cox-voinov": dict(color="c", ls="--", lw=1.4),
    "linear-friction": dict(color="b", ls="-", lw=1.8),
}


def start_time(drive: ExperimentalDrive) -> float:
    """Start slightly inside the data (h = 5 % of the final rise; h = 0 is
    singular) - same convention as ``backcompute_contact_force.py``."""
    t0 = drive.t_data[np.searchsorted(drive.h_data, 0.05 * drive.h_data[-1])]
    return float(max(t0, drive.t_min + 1e-6))


def run_dataset(fluid: str, R_mm: float, dim: int = 3) -> dict:
    drive = ExperimentalDrive(fluid, R_mm)
    prm = params_from_drive(drive)
    t0, t_end = start_time(drive), drive.t_max
    h0, hd0 = float(drive.h_exp(t0)), float(drive.hdot_exp(t0))
    kw = dict(theta_e_deg=drive.theta_s_deg, gamma=prm.gamma, mu=prm.mu)

    def solveA(model):
        return rise_ode_model(prm, model, t0, t_end, h0, hd0, dim=dim)

    def solveB(model):
        return lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=dim)

    out = {"t0": t0, "t_end": t_end, "h0": h0, "hdot0": hd0, "models": {}}
    tw = time.time()
    # zeta spans ~0.1 Pa s (water) to ~1e3 Pa s (glycerol): fit in log space
    zeta, l2z = fit_scalar_parameter(lambda z: LinearFriction(zeta=z, **kw), solveA,
                                     drive.h_exp, bounds=(1e-4, 1e5))
    lnr, l2c = fit_scalar_parameter(lambda l: CoxVoinov(ln_L_over_lambda=l, **kw), solveA,
                                    drive.h_exp, bounds=(0.5, 60.0))
    models = {
        "static": StaticAngle(**kw),
        "experimental": ExperimentalAngle(theta_deg_of_t=drive.theta_exp_deg, **kw),
        "kistler": Kistler(**kw),
        "cox-voinov": CoxVoinov(ln_L_over_lambda=lnr, **kw),
        "linear-friction": LinearFriction(zeta=zeta, **kw),
    }
    for name, model in models.items():
        A = solveA(model)
        entry = {
            "params": model.params(),
            "A": {"t": A["t"].tolist(), "h": A["h"].tolist(), "theta_deg": np.degrees(A["theta_d"]).tolist(),
                  "l2_h": l2_norm(A["h"], drive.h_exp(A["t"])),
                  "l2_theta": l2_norm(np.degrees(A["theta_d"]), drive.theta_exp_deg(A["t"]))},
        }
        if model.velocity_dependent:
            B = solveB(model)
            entry["B"] = {"t": B["t"].tolist(), "h": B["h"].tolist(),
                          "theta_deg": np.degrees(B["theta"]).tolist(),
                          "U_cl": B["U_cl"].tolist(),
                          "l2_h": l2_norm(B["h"], drive.h_exp(B["t"])),
                          "l2_theta": l2_norm(np.degrees(B["theta"]), drive.theta_exp_deg(B["t"])),
                          "l2_h_A_vs_B": l2_norm(B["h"], np.interp(B["t"], A["t"], A["h"]))}
        out["models"][name] = entry
    out["fit"] = {"zeta": zeta, "l2_zeta_fit": l2z, "ln_L_over_lambda": lnr, "l2_ln_fit": l2c}
    out["wall_s"] = time.time() - tw
    return out


def plot_fluid(fluid: str, radii: list[float], res: dict) -> None:
    fig_h, axes_h = plt.subplots(1, len(radii), figsize=(4.4 * len(radii), 3.8))
    fig_t, axes_t = plt.subplots(1, len(radii), figsize=(4.4 * len(radii), 3.8))
    for k, R_mm in enumerate(radii):
        drive = ExperimentalDrive(fluid, R_mm)
        r = res[f"{fluid}_R{R_mm:g}mm"]
        ax = axes_h[k]
        ax.plot(drive.t_data, drive.h_data * 100, "ko", ms=3, mfc="none", label="experiment")
        for name, e in r["models"].items():
            st = _STYLE[name]
            lab = name + (f" ($\\zeta$={r['fit']['zeta']:.3g})" if name == "linear-friction"
                          else f" (ln={r['fit']['ln_L_over_lambda']:.3g})" if name == "cox-voinov" else "")
            ax.plot(e["A"]["t"], np.array(e["A"]["h"]) * 100, label=f"A {lab} L2={e['A']['l2_h']:.3f}", **st)
            if "B" in e:
                ax.plot(e["B"]["t"], np.array(e["B"]["h"]) * 100, color=st["color"], ls="none",
                        marker=".", ms=2, alpha=0.6, label=f"B {name} L2={e['B']['l2_h']:.3f}")
        ax.set_xscale("log"); ax.set_xlabel("t [s]"); ax.set_ylabel("h [cm]")
        ax.set_title(f"{fluid}, R = {R_mm} mm"); ax.grid(True, alpha=0.3); ax.legend(fontsize=6)
        ax = axes_t[k]
        ax.plot(drive._t_ca, drive._ca, "ko", ms=3, mfc="none", label="measured CA(t)")
        for name, e in r["models"].items():
            if name == "experimental":
                continue
            st = _STYLE[name]
            ax.plot(e["A"]["t"], e["A"]["theta_deg"], label=f"A {name}", **st)
            if "B" in e:
                ax.plot(e["B"]["t"], e["B"]["theta_deg"], color=st["color"], ls="none",
                        marker=".", ms=2, alpha=0.6, label=f"B {name}")
        ax.set_xscale("log"); ax.set_xlabel("t [s]"); ax.set_ylabel("contact angle [deg]")
        ax.set_title(f"{fluid}, R = {R_mm} mm"); ax.grid(True, alpha=0.3); ax.legend(fontsize=6)
    for fig, bn in ((fig_h, f"reduced_h_{fluid}"), (fig_t, f"reduced_theta_{fluid}")):
        fig.tight_layout()
        fig.savefig(os.path.join(_FIG, f"{bn}.png"), dpi=150)
        fig.savefig(os.path.join(_FIG, f"{bn}.pdf"))
        plt.close(fig)
        print(f"  -> fig/{bn}.png")


def main(fluids: list[str] | None = None, dim: int = 3) -> dict:
    fluids = fluids or list(_FLUID_RADII)
    res = {}
    for fluid in fluids:
        for R_mm in _FLUID_RADII[fluid]:
            key = f"{fluid}_R{R_mm:g}mm"
            print(f"== {key}")
            res[key] = run_dataset(fluid, R_mm, dim=dim)
            r = res[key]
            print(f"   fitted zeta = {r['fit']['zeta']:.4g} Pa s, ln(L/lambda) = "
                  f"{r['fit']['ln_L_over_lambda']:.3g}  ({r['wall_s']:.1f} s)")
        plot_fluid(fluid, _FLUID_RADII[fluid], res)
    path = os.path.join(_RESULTS, "reduced_comparison.json")
    with open(path, "w") as f:
        json.dump(res, f)
    print(f"  -> {path}")
    names = ["static", "experimental", "kistler", "cox-voinov", "linear-friction"]
    print("\nnormalised L2 of h(t)  [Level A | Level B]")
    print("%-20s" % "case" + "".join("%-22s" % n for n in names))
    for key, r in res.items():
        cells = []
        for n in names:
            e = r["models"][n]
            cells.append("%.4f | %s" % (e["A"]["l2_h"], ("%.4f" % e["B"]["l2_h"]) if "B" in e else "  -   "))
        print("%-20s" % key + "".join("%-22s" % c for c in cells))
    print("\nnormalised L2 of theta(t) vs measured CA  [Level A | Level B]")
    print("%-20s" % "case" + "".join("%-22s" % n for n in names))
    for key, r in res.items():
        cells = []
        for n in names:
            e = r["models"][n]
            cells.append("%.4f | %s" % (e["A"]["l2_theta"], ("%.4f" % e["B"]["l2_theta"]) if "B" in e else "  -   "))
        print("%-20s" % key + "".join("%-22s" % c for c in cells))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fluid", action="append", help="restrict to fluid(s)")
    ap.add_argument("--dim", type=int, default=3)
    args = ap.parse_args()
    main(args.fluid, dim=args.dim)
