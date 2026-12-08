#!/usr/bin/env python3
"""Level C: discrete meniscus (2D chain / 3D triangulated) with the
energy-gradient contact line, driven by a dynamic contact-angle model.

Runs one configuration and writes ``results/meniscus_<dim>d_<label>.json``
plus figures ``fig/meniscus_<dim>d_<label>_{height,angle,diag,profiles}.png``.
References: Level A (Washburn + model) and Level B (lumped cap with the
angle as a state) from ``_reduced_models``, and the experiment.

Usage
-----
    python cases_dynamic/capillary_rise_energy_grad/run_meniscus.py \\
        [--fluid water] [--R-mm 0.5] [--dim 2|3] [--n 24] \\
        [--model linear-friction|cox-voinov|kistler|static|experimental|mkt-energy] \\
        [--zeta Z | --ln-ratio L | --lam-nm 0.317] [--t0 T0] [--t-end T] [--short] \\
        [--n-relax 400] [--operator ddgclib|local|ddgclib-vertex] [--tag TAG] \\
        [--mobility force|angle]

Model parameters default to the Level-A fits in
``results/reduced_comparison.json`` when that file exists.  ``mkt-energy``
is the angle-free three-energy molecular-kinetic model with nothing
fitted (site spacing ``--lam-nm``, default 0.317 nm from ZETA_SCALING.md).
``--mobility force`` (default) drives the contact line with the unbalanced
Young force per unit length from the discrete energy gradient; ``angle``
passes the geometric angle instead (identical by the Young identity).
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
    CoxVoinov, ExperimentalAngle, Kistler, LinearFriction, MolecularKineticEnergy, StaticAngle,
)
from cases_dynamic.capillary_rise_energy_grad.src._meniscus_solver import MeniscusRise  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    MOLAR_MASS, l2_norm, lumped_meniscus_solve, params_from_drive, rise_ode_model,
)
from cases_dynamic.capillary_rise_energy_grad.run_reduced_comparison import start_time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
os.makedirs(_FIG, exist_ok=True)
os.makedirs(_RESULTS, exist_ok=True)


def _savefig(fig, bn):
    fig.savefig(os.path.join(_FIG, f"{bn}.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, f"{bn}.pdf"))
    plt.close(fig)
    print(f"  -> fig/{bn}.png")


def build_model(name: str, drive: ExperimentalDrive, zeta=None, ln_ratio=None,
                zeta_numerical=None, lam_nm: float = 0.317):
    kw = dict(theta_e_deg=drive.theta_s_deg, gamma=drive.gamma, mu=drive.mu)
    fits = {}
    path = os.path.join(_RESULTS, "reduced_comparison.json")
    key = f"{drive.fluid}_R{drive.R_mm:g}mm"
    if os.path.exists(path):
        with open(path) as f:
            fits = json.load(f).get(key, {}).get("fit", {})
    if name == "linear-friction":
        z = zeta if zeta is not None else fits.get("zeta", 0.1)
        return LinearFriction(zeta=z, **kw)
    if name == "mkt-energy":
        # three energies, nothing fitted: gamma_SV - gamma_SL from the static
        # angle of the dataset (Young), K0 from Eyring + lam^2 W_a
        return MolecularKineticEnergy(
            gamma_lv=drive.gamma, delta_gamma=drive.gamma * math.cos(math.radians(drive.theta_s_deg)),
            mu=drive.mu, rho=drive.rho, molar_mass=MOLAR_MASS[drive.fluid], lam=lam_nm * 1e-9)
    if name == "cox-voinov":
        l = ln_ratio if ln_ratio is not None else fits.get("ln_L_over_lambda", 9.2)
        return CoxVoinov(ln_L_over_lambda=l, **kw)
    if name == "kistler":
        return Kistler(**kw)
    # prescribed-angle models: penalty mobility with a numerical friction
    zn = zeta_numerical if zeta_numerical is not None else 0.1 * fits.get("zeta", 0.1)
    if name == "static":
        return StaticAngle(zeta_numerical=zn, **kw)
    if name == "experimental":
        return ExperimentalAngle(theta_deg_of_t=drive.theta_exp_deg, zeta_numerical=zn, **kw)
    raise ValueError(name)


def main(fluid="water", R_mm=0.5, dim=2, n=24, model_name="linear-friction",
         zeta=None, ln_ratio=None, t0=None, t_end=None, short=False,
         n_relax=400.0, operator="ddgclib", pattern="hex", tag="",
         n_record=200, n_snapshots=6, verbose=True, mobility="force",
         lam_nm=0.317, contact_force=None) -> dict:
    drive = ExperimentalDrive(fluid, R_mm)
    prm = params_from_drive(drive)
    if t0 is None:
        t0 = start_time(drive)
    if t_end is None:
        t_end = drive.t_max
    if short:
        t_end = t0 + 0.1 * (drive.t_max - t0)
    h0, hd0 = float(drive.h_exp(t0)), float(drive.hdot_exp(t0))
    model = build_model(model_name, drive, zeta, ln_ratio, lam_nm=lam_nm)
    label = f"{fluid}_R{R_mm:g}mm_{model_name}_n{n}{'_short' if short else ''}{tag}"
    print("=" * 70)
    print(f"Level C meniscus {dim}D - {label}")
    print("=" * 70)
    print(f"  model: {model!r}")
    print(f"  window t in [{t0:.4g}, {t_end:.4g}] s, h0 = {h0*100:.4f} cm, hdot0 = {hd0:.4f} m/s")

    # references
    A = rise_ode_model(prm, model, t0, t_end, h0, hd0, dim=dim)
    B = lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=dim) \
        if model.velocity_dependent else None

    sim = MeniscusRise(prm, model, dim=dim, n=n, t0=t0, h0=h0, hdot0=hd0,
                       t_end=t_end, n_relax=n_relax, operator=operator, pattern=pattern,
                       mobility=mobility, contact_force=contact_force)
    print(f"  mesh: {len(sim.P)} vertices ({len(sim.contact)} on the contact line), "
          f"h_mesh = {sim.h_mesh*1e6:.1f} um, tau_relax = {sim.tau_relax:.3g} s, "
          f"theta0 = {math.degrees(sim.theta0):.2f} deg, operator = {operator}, "
          f"mobility = {mobility}, contact_force = {sim.contact_force}")
    tw = time.time()
    H = sim.run(t_end, n_record=n_record, n_snapshots=n_snapshots, verbose=verbose)
    wall = time.time() - tw
    t = np.array(H.t)
    h = np.array(H.h)
    th = np.degrees(np.array(H.theta_force))
    h_exp = np.asarray(drive.h_exp(t))
    ca_exp = np.asarray(drive.theta_exp_deg(t))
    hA = np.interp(t, A["t"], A["h"])
    thA = np.degrees(np.interp(t, A["t"], A["theta_d"]))
    out = {
        "case": "capillary_rise_energy_grad/meniscus", "dim": dim, "fluid": fluid, "R_mm": R_mm,
        "model": model.params(), "n": n, "n_vertices": int(len(sim.P)),
        "n_contact": int(len(sim.contact)), "h_mesh": sim.h_mesh, "tau_relax": sim.tau_relax,
        "n_relax": n_relax, "operator": operator, "pattern": pattern, "mobility": mobility,
        "contact_force": sim.contact_force,
        "t0": t0, "t_end": t_end, "h0": h0, "hdot0": hd0, "theta0_deg": math.degrees(sim.theta0),
        "steps": sim.n_steps, "wall_s": wall, "dt_relax": sim._dt_relax,
        "l2_h_vs_exp": l2_norm(h, h_exp), "l2_h_vs_A": l2_norm(h, hA),
        "l2_theta_vs_exp": l2_norm(th, ca_exp), "l2_theta_vs_A": l2_norm(th, thA),
        "err_h_final_rel": float((h[-1] - h_exp[-1]) / h_exp[-1]),
        "theta_final_deg": float(th[-1]), "theta_exp_final_deg": float(ca_exp[-1]),
        "yl_residual_max": float(np.max(H.yl_residual)),
        "yl_residual_median": float(np.median(H.yl_residual)),
        "energy_closure_median": float(np.median(H.energy_closure)),
        "energy_closure_max": float(np.max(H.energy_closure)),
        "operator_consistency": sim.check_operator_consistency(),
        "history": H.as_dict(),
        "A": {"t": A["t"].tolist(), "h": A["h"].tolist(), "theta_deg": np.degrees(A["theta_d"]).tolist()},
    }
    if B is not None:
        hB = np.interp(t, B["t"], B["h"])
        thB = np.degrees(np.interp(t, B["t"], B["theta"]))
        out["l2_h_vs_B"] = l2_norm(h, hB)
        out["l2_theta_vs_B"] = l2_norm(th, thB)
        out["B"] = {"t": B["t"].tolist(), "h": B["h"].tolist(), "theta_deg": np.degrees(B["theta"]).tolist(),
                    "U_cl": B["U_cl"].tolist()}
    if isinstance(model, LinearFriction):
        out["linear_friction_identity"] = sim.check_linear_friction_identity()

    print(f"\n  done: {sim.n_steps} steps in {wall:.1f} s (dt_relax = {sim._dt_relax:.2e} s)")
    print(f"  h_final sim/exp = {h[-1]*100:.4f} / {h_exp[-1]*100:.4f} cm "
          f"({100*out['err_h_final_rel']:+.2f} %)")
    print(f"  L2 h: vs exp {out['l2_h_vs_exp']:.4f}, vs A {out['l2_h_vs_A']:.4f}"
          + (f", vs B {out['l2_h_vs_B']:.4f}" if B is not None else ""))
    print(f"  L2 theta: vs exp {out['l2_theta_vs_exp']:.4f}, vs A {out['l2_theta_vs_A']:.4f}"
          + (f", vs B {out['l2_theta_vs_B']:.4f}" if B is not None else ""))
    print(f"  theta_final sim/exp = {th[-1]:.2f} / {ca_exp[-1]:.2f} deg")
    print(f"  Young-Laplace residual: median {out['yl_residual_median']:.2e}, max {out['yl_residual_max']:.2e}")
    print(f"  energy-gradient closure: median {out['energy_closure_median']:.2e}, max {out['energy_closure_max']:.2e}")
    print(f"  operator consistency (ddgclib vs reference): {out['operator_consistency']:.2e}")
    if "linear_friction_identity" in out:
        print(f"  zeta l U_cl = F_young . m identity: {out['linear_friction_identity']:.2e}")

    res_path = os.path.join(_RESULTS, f"meniscus_{dim}d_{label}.json")
    with open(res_path, "w") as f:
        json.dump(out, f)
    np.savez_compressed(os.path.join(_RESULTS, f"meniscus_{dim}d_{label}_snapshots.npz"),
                        t=np.array([s[0] for s in H.snapshots]),
                        P=np.array([s[1] for s in H.snapshots]),
                        faces=sim.faces if dim == 3 else np.array([]),
                        chain=np.array(sim.chain) if dim == 2 else np.array([]),
                        contact=sim.contact)
    print(f"  results -> {res_path}")

    # ---- figures ------------------------------------------------------
    bn = f"meniscus_{dim}d_{label}"
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(drive.t_data, drive.h_data * 100, "ko", ms=4, mfc="none", label="experiment")
    ax.plot(t, h * 100, "b-", lw=2, label=f"C: discrete meniscus {dim}D (L2={out['l2_h_vs_exp']:.4f})")
    ax.plot(A["t"], A["h"] * 100, "g--", lw=1.3, label=f"A: Washburn + model")
    if B is not None:
        ax.plot(B["t"], B["h"] * 100, "r:", lw=1.6, label="B: lumped cap + mobility")
    ax.set_xlim(t0 * 0.9, t_end * 1.05); ax.set_xscale("log")
    ax.set_xlabel("t [s]"); ax.set_ylabel("h [cm]")
    ax.set_title(f"{fluid}, R = {R_mm} mm, {model.name} - column height")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, bn + "_height")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(drive._t_ca, drive._ca, "ko", ms=4, mfc="none", label="measured CA(t)")
    ax.plot(t, th, "b-", lw=2, label=r"C: $\bar\theta_{geom}$ (discrete energy gradient)")
    ax.fill_between(t, np.degrees(H.theta_geom_min), np.degrees(H.theta_geom_max),
                    color="b", alpha=0.15, label="C: min/max over contact line")
    ax.plot(t, thA, "g--", lw=1.3, label=r"A: $\theta_d(\dot h)$")
    if B is not None:
        ax.plot(t, thB, "r:", lw=1.6, label=r"B: $\theta$ state")
    ax.axhline(drive.theta_s_deg, color="k", ls=":", lw=1, label=r"$\theta_e$")
    ax.set_xlim(t0 * 0.9, t_end * 1.05); ax.set_xscale("log")
    ax.set_xlabel("t [s]"); ax.set_ylabel("contact angle [deg]")
    ax.set_title(f"{fluid}, R = {R_mm} mm, {model.name} - contact angle")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, bn + "_angle")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    p_cap = np.array(H.p_cap)
    p_cap_th = np.array([prm.p_cap(math.cos(x), dim) for x in H.theta_force])
    axes[0].plot(t, p_cap, "b-", lw=1.5, label=r"$-\Delta p$ (multiplier)")
    axes[0].plot(t, p_cap_th, "r--", lw=1.2, label=r"$2\gamma\cos\bar\theta_{geom}/R$")
    axes[0].set_xscale("log"); axes[0].set_xlabel("t [s]"); axes[0].set_ylabel("P_cap [Pa]")
    axes[0].set_title("driving pressure"); axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
    axes[1].semilogy(t, np.maximum(H.yl_residual, 1e-18), "b-", lw=1, label="Young-Laplace residual")
    axes[1].semilogy(t, np.maximum(H.energy_closure, 1e-18), "g-", lw=1, label="energy-gradient closure")
    axes[1].set_xscale("log"); axes[1].set_xlabel("t [s]"); axes[1].set_title("consistency diagnostics")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
    axes[2].plot(t, np.array(H.U_cl), "b-", lw=1.5, label=r"$U_{cl}$ (mobility law)")
    axes[2].plot(t, np.array(H.U), "g--", lw=1.2, label=r"$U = \dot h$")
    axes[2].set_xscale("log"); axes[2].set_xlabel("t [s]"); axes[2].set_ylabel("[m/s]")
    axes[2].set_title("contact line vs column speed"); axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, bn + "_diag")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    cmap = plt.get_cmap("viridis")
    snaps = H.snapshots
    for k, (ts, P) in enumerate(snaps):
        c = cmap(k / max(len(snaps) - 1, 1))
        if dim == 2:
            ax.plot(P[sim.chain, 0] * 1e3, P[sim.chain, 1] * 1e3, "-o", color=c, ms=2.5,
                    lw=1, label=f"t = {ts:.4g} s")
        else:
            r = np.hypot(P[:, 0], P[:, 1]) * 1e3
            ax.plot(r, P[:, 2] * 1e3, ".", color=c, ms=3, label=f"t = {ts:.4g} s")
    ax.set_xlabel("x [mm]" if dim == 2 else "r [mm]"); ax.set_ylabel("z [mm]")
    ax.set_title("meniscus profiles" + (" (meridional section)" if dim == 3 else ""))
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); _savefig(fig, bn + "_profiles")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fluid", default="water")
    ap.add_argument("--R-mm", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ap.add_argument("--n", type=int, default=24, help="chain segments (2D) / hex rings (3D)")
    ap.add_argument("--model", default="linear-friction",
                    choices=["linear-friction", "cox-voinov", "kistler", "static", "experimental",
                             "mkt-energy"])
    ap.add_argument("--zeta", type=float, default=None)
    ap.add_argument("--ln-ratio", type=float, default=None)
    ap.add_argument("--lam-nm", type=float, default=0.317,
                    help="site spacing of the mkt-energy model [nm]")
    ap.add_argument("--mobility", default="force", choices=["force", "angle"],
                    help="contact-line mobility input: unbalanced Young force (angle-free) or angle")
    ap.add_argument("--contact-force", default=None, choices=["energy", "constrained"],
                    help="force on the contact vertex: surface energy only (first order) or "
                         "volume-constrained energy (mesh independent; default with --mobility force)")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--short", action="store_true", help="first 10 %% of the window")
    ap.add_argument("--n-relax", type=float, default=400.0)
    ap.add_argument("--operator", default="ddgclib", choices=["ddgclib", "local", "ddgclib-vertex"])
    ap.add_argument("--pattern", default="hex", choices=["hex", "polar", "hex-delaunay"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-snapshots", type=int, default=6,
                    help="mesh snapshots kept for the profile figure / animation")
    args = ap.parse_args()
    main(fluid=args.fluid, R_mm=args.R_mm, dim=args.dim, n=args.n, model_name=args.model,
         zeta=args.zeta, ln_ratio=args.ln_ratio, t0=args.t0, t_end=args.t_end,
         short=args.short, n_relax=args.n_relax, operator=args.operator,
         pattern=args.pattern, tag=args.tag, n_snapshots=args.n_snapshots,
         mobility=args.mobility, lam_nm=args.lam_nm, contact_force=args.contact_force)
