#!/usr/bin/env python3
"""Mesh-independence (self-comparison) study of the Level C contact-line
solver.

The same physical problem (one fluid, one tube, one contact-line model, one
meniscus relaxation time) is solved on a sequence of meshes.  The quantities
compared are those a user would read off a simulation: the column height
``h(t)``, the contact-line height and the force-equivalent angle.  Reported

* self-convergence: difference to the finest mesh of the same variant and the
  observed order between successive refinements (no reference solution
  involved);
* distance to the mesh-free Level B model (lumped cap with the same
  contact-line law), as an external check.

Two definitions of the force on a contact vertex are compared
(``MeniscusRise(contact_force=...)``):

``energy``       gradient of the surface energy U_h alone;
``constrained``  gradient of the volume-constrained energy U_h - dp V_h
                 (adds the pressure jump on the contact vertex's share of the
                 meniscus).

Usage
-----
    python run_mesh_independence.py [--dim 2] [--n 4 6 8 12 16 24 32 48]
        [--fluid water] [--R-mm 0.5] [--window 0.012] [--tau-relax 5e-5]
        [--model linear-friction|three-interface] [--tag TAG]

Writes ``results/mesh_independence_<dim>d_<fluid>_<model><tag>.json`` and
``fig/mesh_independence_<dim>d_<fluid>_<model><tag>.png``.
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

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    InterfaceRateDissipation, LinearFriction,
)
from cases_dynamic.capillary_rise_energy_grad.src._meniscus_solver import MeniscusRise  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    l2_norm, lumped_meniscus_solve, params_from_drive,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")


def build_model(name: str, drive, prm, zeta: float, lv_share: float):
    cos_e = math.cos(math.radians(drive.theta_s_deg))
    if name == "linear-friction":
        return LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=zeta)
    # three-interface: split the same low-angle friction between the solid
    # side and the liquid-vapour (area-rate) channel
    return InterfaceRateDissipation(prm.gamma, prm.gamma * cos_e, prm.mu,
                                    zeta_s=(1.0 - lv_share) * zeta,
                                    zeta_lv=lv_share * zeta / cos_e ** 2)


def observed_orders(ns: list[int], vals: list[float]) -> list[float]:
    """Order p from three successive meshes with spacings h ~ 1/n:
    (v1 - v2)/(v2 - v3) = (h1^p - h2^p)/(h2^p - h3^p), solved for p."""
    from scipy.optimize import brentq
    out = []
    for k in range(len(ns) - 2):
        h1, h2, h3 = 1.0 / ns[k], 1.0 / ns[k + 1], 1.0 / ns[k + 2]
        d12, d23 = vals[k] - vals[k + 1], vals[k + 1] - vals[k + 2]
        if d12 * d23 <= 0.0 or abs(d23) < 1e-15:
            out.append(float("nan"))
            continue
        r = d12 / d23
        g = lambda p: (h1 ** p - h2 ** p) / (h2 ** p - h3 ** p) - r  # noqa: E731
        try:
            out.append(float(brentq(g, 0.05, 8.0)))
        except ValueError:
            out.append(float("nan"))
    return out


def main(dim=2, ns=(4, 6, 8, 12, 16, 24, 32, 48), fluid="water", R_mm=0.5, window=0.012,
         tau_relax=5e-5, model_name="linear-friction", lv_share=0.5, tag="",
         variants=("energy", "constrained")) -> dict:
    drive = ExperimentalDrive(fluid, R_mm)
    prm = params_from_drive(drive)
    t0 = start_time(drive)
    t_end = t0 + window
    h0, hd0 = float(drive.h_exp(t0)), float(drive.hdot_exp(t0))
    with open(os.path.join(_RESULTS, "reduced_comparison.json")) as f:
        zeta = json.load(f)[f"{fluid}_R{R_mm:g}mm"]["fit"]["zeta"]
    model = build_model(model_name, drive, prm, zeta, lv_share)
    B = lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=dim)
    n_rec = 24
    t_rec = np.linspace(t0, t_end, n_rec + 1)[1:]
    hB = np.interp(t_rec, B["t"], B["h"])
    thB = np.degrees(np.interp(t_rec, B["t"], B["theta"]))
    print("=" * 78)
    print(f"mesh independence {dim}D  {fluid} R={R_mm} mm  {model!r}")
    print(f"window [{t0:.4g}, {t_end:.4g}] s, tau_relax = {tau_relax:g} s; Level B: h_end = {hB[-1]*100:.5f} cm, "
          f"theta_end = {thB[-1]:.3f} deg")
    print("=" * 78)
    out = {"dim": dim, "fluid": fluid, "R_mm": R_mm, "model": model.params(), "window": window,
           "tau_relax": tau_relax, "ns": list(ns), "t": t_rec.tolist(), "level_B": {"h": hB.tolist(), "theta_deg": thB.tolist()},
           "variants": {}}
    for var in variants:
        rows = []
        for n in ns:
            tw = time.time()
            sim = MeniscusRise(prm, model, dim=dim, n=n, t0=t0, h0=h0, hdot0=hd0, t_end=t_end,
                               tau_relax=tau_relax, contact_force=var)
            H = sim.run(t_end, n_record=n_rec, verbose=False)
            t = np.array(H.t)
            h = np.interp(t_rec, t, np.array(H.h))
            hcl = np.interp(t_rec, t, np.array(H.h_cl))
            thf = np.degrees(np.interp(t_rec, t, np.array(H.theta_force)))
            thg = np.degrees(np.interp(t_rec, t, np.array(H.theta_geom)))
            rows.append({"n": n, "n_vertices": int(len(sim.P)), "h_mesh": sim.h_mesh, "steps": sim.n_steps,
                         "wall_s": time.time() - tw, "h": h.tolist(), "h_cl": hcl.tolist(),
                         "theta_force_deg": thf.tolist(), "theta_geom_deg": thg.tolist(),
                         "l2_h_vs_B": l2_norm(h, hB), "err_h_end_vs_B": float(h[-1] / hB[-1] - 1.0),
                         "err_theta_end_vs_B_deg": float(thf[-1] - thB[-1]),
                         "yl_residual_median": float(np.median(H.yl_residual))})
            print(f"  {var:11s} n={n:3d}  h_end = {h[-1]*100:.5f} cm ({rows[-1]['err_h_end_vs_B']*100:+.3f} % vs B)  "
                  f"theta_force = {thf[-1]:.3f}  theta_chord = {thg[-1]:.3f} deg  L2 vs B {rows[-1]['l2_h_vs_B']:.5f}  "
                  f"[{sim.n_steps} steps, {rows[-1]['wall_s']:.0f} s]")
        # self-comparison against the finest mesh of this variant
        fine = rows[-1]
        for r in rows:
            r["self_err_h_end"] = float(r["h"][-1] / fine["h"][-1] - 1.0)
            r["self_l2_h"] = l2_norm(np.array(r["h"]), np.array(fine["h"]))
            r["self_err_theta_deg"] = float(r["theta_force_deg"][-1] - fine["theta_force_deg"][-1])
        orders = observed_orders([r["n"] for r in rows], [r["h"][-1] for r in rows])
        out["variants"][var] = {"runs": rows, "observed_order_h_end": orders}
        print(f"  {var:11s} self-comparison (vs n={fine['n']}): "
              + "  ".join(f"n={r['n']}: {r['self_err_h_end']*100:+.3f}%" for r in rows[:-1]))
        print(f"  {var:11s} observed order of h_end between successive meshes: "
              + " ".join(f"{p:.2f}" for p in orders))

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    cols = {"energy": "C1", "constrained": "C0"}
    for var, v in out["variants"].items():
        rr = v["runs"]
        hm = np.array([r["h_mesh"] for r in rr]) / (prm.R if dim == 3 else prm.a_slit)
        axes[0].loglog(hm, np.abs([r["err_h_end_vs_B"] for r in rr]), "o-", color=cols[var],
                       label=f"{var}: vs Level B")
        axes[0].loglog(hm[:-1], np.abs([r["self_err_h_end"] for r in rr[:-1]]), "s--", color=cols[var],
                       mfc="none", label=f"{var}: vs finest mesh")
        axes[1].semilogx(hm, [r["theta_force_deg"][-1] for r in rr], "o-", color=cols[var], label=f"{var}: force-equivalent")
        axes[1].semilogx(hm, [r["theta_geom_deg"][-1] for r in rr], "x:", color=cols[var], label=f"{var}: chord")
        for r in (rr[0], rr[-1]):
            axes[2].plot(np.array(out["t"]) * 1e3, np.array(r["h"]) * 100, color=cols[var],
                         ls="-" if r is rr[-1] else "--", lw=1.2, label=f"{var} n={r['n']}")
    hm_ref = np.array([0.02, 0.3])
    axes[0].loglog(hm_ref, 0.3 * hm_ref, "k:", lw=0.8, label="slope 1")
    axes[0].loglog(hm_ref, 0.3 * hm_ref ** 2, "k-.", lw=0.8, label="slope 2")
    axes[0].set_xlabel("mesh size / R"); axes[0].set_ylabel("|relative error of h(t_end)|")
    axes[0].set_title("height at the end of the window"); axes[0].grid(True, which="both", alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].axhline(thB[-1], color="k", lw=0.8, label="Level B")
    axes[1].set_xlabel("mesh size / R"); axes[1].set_ylabel("angle at t_end [deg] (diagnostic)")
    axes[1].set_title("angle read off the mesh"); axes[1].grid(True, which="both", alpha=0.3); axes[1].legend(fontsize=7)
    axes[2].plot(np.array(out["t"]) * 1e3, hB * 100, "k-", lw=0.8, label="Level B")
    axes[2].set_xlabel("t [ms]"); axes[2].set_ylabel("h [cm]"); axes[2].set_title("coarsest and finest mesh")
    axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7)
    fig.suptitle(f"Level C {dim}D, {fluid} R = {R_mm} mm, {model.name}: mesh self-comparison")
    fig.tight_layout()
    bn = f"mesh_independence_{dim}d_{fluid}_{model_name}{tag}"
    fig.savefig(os.path.join(_FIG, bn + ".png"), dpi=150)
    fig.savefig(os.path.join(_FIG, bn + ".pdf"))
    plt.close(fig)
    with open(os.path.join(_RESULTS, bn + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"  -> results/{bn}.json, fig/{bn}.png")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ap.add_argument("--n", type=int, nargs="+", default=None)
    ap.add_argument("--fluid", default="water")
    ap.add_argument("--R-mm", type=float, default=0.5)
    ap.add_argument("--window", type=float, default=0.012)
    ap.add_argument("--tau-relax", type=float, default=5e-5)
    ap.add_argument("--model", default="linear-friction", choices=["linear-friction", "three-interface"])
    ap.add_argument("--lv-share", type=float, default=0.5,
                    help="share of the low-angle friction carried by the liquid-vapour channel (three-interface)")
    ap.add_argument("--variants", nargs="+", default=["energy", "constrained"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ns = a.n or ([4, 6, 8, 12, 16, 24, 32, 48] if a.dim == 2 else [3, 4, 5, 6, 8])
    main(dim=a.dim, ns=tuple(ns), fluid=a.fluid, R_mm=a.R_mm, window=a.window, tau_relax=a.tau_relax,
         model_name=a.model, lv_share=a.lv_share, tag=a.tag, variants=tuple(a.variants))
