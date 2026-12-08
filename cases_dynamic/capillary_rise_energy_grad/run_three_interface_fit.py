#!/usr/bin/env python3
"""Refit of the nine capillary-rise datasets with the three-interface
dissipation model (``InterfaceRateDissipation``, registry key
``three-interface``).

The model keeps the three equilibrium energies and gives each interface its
own dissipation at the line::

    f = ( zeta_s + zeta_lv w(c) ) U ,     c = (delta_gamma - f)/gamma_lv ,

``zeta_s`` (solid side: making solid-liquid / removing solid-vapour area) and
``zeta_lv`` (liquid-vapour side) with ``w = c^2`` (area-rate law) or
``w = c/sqrt(1-c^2)`` (viscous wedge, ``zeta_lv = 3 mu ln(L/lambda)``).

Questions answered per dataset (Level A column model):

1. Does the extra channel improve the fit over one linear friction?
2. How is the dissipation split, and is the split identifiable?  Profile of
   the best L2 over the liquid-vapour share ``s`` of the low-angle friction
   ``Z = zeta_s + zeta_lv w(c_e)``.
3. Can the solid-side friction be held at a literature level
   (``zeta_s = 19 mu``, the O'Loughlin et al. 2013 bound for glycerol-water
   on clean glass; ``38 mu``, Blake & Shikhmurzaev 2002 on PET) with the
   liquid-vapour channel taking the rest, and at what cost in L2?
4. Viscous wedge with a physically bounded ``ln(L/lambda)`` (fixed at 10):
   which solid-side friction remains?

Writes ``results/three_interface_fit.json`` and ``fig/three_interface_fit.png``.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._data import _FLUID_RADII  # noqa: E402
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    InterfaceRateDissipation,
)
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    l2_norm, params_from_drive, rise_ode_model,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


class Dataset:
    def __init__(self, fluid: str, R_mm: float) -> None:
        self.fluid, self.R_mm = fluid, R_mm
        self.d = ExperimentalDrive(fluid, R_mm)
        self.prm = params_from_drive(self.d)
        self.t0 = start_time(self.d)
        self.h0, self.hd0 = float(self.d.h_exp(self.t0)), float(self.d.hdot_exp(self.t0))
        self.cos_e = math.cos(math.radians(self.d.theta_s_deg))

    def l2(self, zeta_s: float, zeta_lv: float, law: str) -> float:
        if zeta_s + zeta_lv <= 0.0:
            return 1.0
        m = InterfaceRateDissipation(self.prm.gamma, self.prm.gamma * self.cos_e, self.prm.mu,
                                     zeta_s=zeta_s, zeta_lv=zeta_lv, lv_law=law)
        try:
            A = rise_ode_model(self.prm, m, self.t0, self.d.t_max, self.h0, self.hd0, dim=3)
        except Exception:
            return 1.0
        if len(A["t"]) < 10 or not np.isfinite(A["h"]).all():
            return 1.0
        return l2_norm(A["h"], self.d.h_exp(A["t"]))

    def w_e(self, law: str) -> float:
        c = self.cos_e
        return c * c if law == "area-rate" else c / math.sqrt(1.0 - c * c)

    def split(self, Z: float, s: float, law: str) -> tuple[float, float]:
        """Low-angle friction Z and liquid-vapour share s -> (zeta_s, zeta_lv)."""
        return (1.0 - s) * Z, s * Z / self.w_e(law)

    def fit_Z(self, s: float, law: str, Z0: float) -> tuple[float, float]:
        obj = lambda q: self.l2(*self.split(math.exp(q), s, law), law)  # noqa: E731
        res = minimize_scalar(obj, bounds=(math.log(Z0) - 6.0, math.log(Z0) + 6.0), method="bounded",
                              options={"xatol": 1e-4})
        return math.exp(res.x), float(res.fun)

    def fit_lv(self, zeta_s: float, law: str, Z0: float) -> tuple[float, float]:
        """Solid-side friction held fixed, liquid-vapour coefficient fitted."""
        obj = lambda q: self.l2(zeta_s, math.exp(q), law)  # noqa: E731
        res = minimize_scalar(obj, bounds=(math.log(Z0) - 9.0, math.log(Z0) + 6.0), method="bounded",
                              options={"xatol": 1e-4})
        return math.exp(res.x), float(res.fun)

    def fit_free(self, law: str, Z0: float) -> dict:
        obj = lambda p: self.l2(*self.split(math.exp(p[0]), min(max(p[1], 0.0), 1.0), law), law)  # noqa: E731
        best = None
        for s0 in (0.1, 0.5, 0.9):
            res = minimize(obj, [math.log(Z0), s0], method="Powell",
                           bounds=[(math.log(Z0) - 6, math.log(Z0) + 6), (0.0, 1.0)],
                           options={"xtol": 1e-4, "ftol": 1e-9})
            if best is None or res.fun < best.fun:
                best = res
        Z, s = math.exp(best.x[0]), float(min(max(best.x[1], 0.0), 1.0))
        zs, zl = self.split(Z, s, law)
        return {"Z": Z, "lv_share": s, "zeta_s": zs, "zeta_lv": zl, "l2": float(best.fun)}


def fit_dataset(job: tuple[str, float, float]) -> tuple[str, dict]:
    fluid, R_mm, z_lin = job
    ds = Dataset(fluid, R_mm)
    mu = ds.prm.mu
    l2_lin = ds.l2(z_lin, 0.0, "area-rate")
    e = {"fluid": fluid, "R_mm": R_mm, "zeta_linear": z_lin, "zeta_linear_over_mu": z_lin / mu,
         "l2_linear": l2_lin, "mu": mu, "cos_e": ds.cos_e}
    for law in ("area-rate", "wedge"):
        free = ds.fit_free(law, z_lin)
        prof = {}
        for s in SHARES:
            Z, l2 = ds.fit_Z(s, law, z_lin)
            zs, zl = ds.split(Z, s, law)
            prof[f"{s:g}"] = {"Z": Z, "zeta_s": zs, "zeta_lv": zl, "l2": l2}
        lit = {}
        for ratio in (19.0, 38.0):
            if ratio * mu < z_lin:
                zl, l2 = ds.fit_lv(ratio * mu, law, z_lin)
                lit[f"{ratio:g}"] = {"zeta_s": ratio * mu, "zeta_lv": zl, "l2": l2}
            else:
                lit[f"{ratio:g}"] = None    # literature level already above the fitted total
        e[law] = {"free": free, "profile": prof, "zeta_s_fixed_over_mu": lit}
    # viscous wedge with ln(L/lambda) = 10 fixed: fit the solid-side friction
    zl10 = 3.0 * mu * 10.0
    res = minimize_scalar(lambda q: ds.l2(math.exp(q), zl10, "wedge"),
                          bounds=(math.log(z_lin) - 9.0, math.log(z_lin) + 3.0), method="bounded",
                          options={"xatol": 1e-4})
    e["wedge_ln10"] = {"zeta_s": math.exp(res.x), "zeta_s_over_mu": math.exp(res.x) / mu,
                       "l2": float(res.fun), "l2_zeta_s_zero": ds.l2(1e-12 * z_lin, zl10, "wedge")}
    return f"{fluid}_R{R_mm:g}mm", e


def main() -> dict:
    import multiprocessing as mp
    with open(os.path.join(_RESULTS, "reduced_comparison.json")) as f:
        fits = json.load(f)
    jobs = [(fluid, R_mm, fits[f"{fluid}_R{R_mm:g}mm"]["fit"]["zeta"])
            for fluid, radii in _FLUID_RADII.items() for R_mm in radii]
    with mp.Pool(min(len(jobs), mp.cpu_count())) as pool:
        out = dict(pool.map(fit_dataset, jobs))
    print("three-interface refit (Level A); zeta in units of mu")
    print("dataset            linear      area-rate free            profile L2 over LV share s = 0, .25, .5, .75, 1 (area-rate)   "
          "zeta_s=19mu: L2 (zeta_lv/mu)   wedge ln=10: zeta_s/mu, L2")
    for key, e in out.items():
        fluid, R_mm, mu, z_lin, l2_lin = e["fluid"], e["R_mm"], e["mu"], e["zeta_linear"], e["l2_linear"]
        if True:
            ar = e["area-rate"]
            l19 = ar["zeta_s_fixed_over_mu"]["19"]
            print(f"{fluid:8s} R={R_mm:<5g} {z_lin/mu:6.1f} {l2_lin:.4f}   "
                  f"zs={ar['free']['zeta_s']/mu:6.1f} zlv={ar['free']['zeta_lv']/mu:6.1f} s={ar['free']['lv_share']:.2f} L2={ar['free']['l2']:.4f}   "
                  + " ".join(f"{ar['profile'][f'{s:g}']['l2']:.4f}" for s in SHARES) + "   "
                  + (f"{l19['l2']:.4f} ({l19['zeta_lv']/mu:6.1f})" if l19 else "   n/a (19 mu > total)") + "     "
                  + f"{e['wedge_ln10']['zeta_s_over_mu']:7.2f}, {e['wedge_ln10']['l2']:.4f}")
    # figure: profile of L2 over the LV share
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cols = {"water": "C0", "soltrol": "C1", "glycerol": "C2"}
    for ax, law in zip(axes, ("area-rate", "wedge")):
        for key, e in out.items():
            fl = key.split("_")[0]
            ax.semilogy(SHARES, [e[law]["profile"][f"{s:g}"]["l2"] for s in SHARES], "o-", color=cols[fl],
                        lw=1, ms=4, label=fl if key.endswith(f"R{_FLUID_RADII[fl][0]:g}mm") else None)
        ax.set_xlabel("liquid-vapour share of the low-angle friction")
        ax.set_title(f"LV law: {law}"); ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("best L2(h) at that share (total friction refitted)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Three-interface dissipation: how well do the rise curves determine the split?")
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "three_interface_fit.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, "three_interface_fit.pdf"))
    plt.close(fig)
    with open(os.path.join(_RESULTS, "three_interface_fit.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("  -> results/three_interface_fit.json, fig/three_interface_fit.png")
    return out


if __name__ == "__main__":
    main()
