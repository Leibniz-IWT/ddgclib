#!/usr/bin/env python3
"""Data-free self-comparison of the contact-line method across mesh sizes.

No experiment and no reference model enter the comparison: one physical
problem (a liquid column in a slit or a tube, water-like properties, one
contact-line law) is solved on meshes from the sparsest possible one (2D: two
segments, one interior vertex; 3D: one ring, seven vertices) to fine ones,
and the runs are compared with each other.

Two parts
---------
static   The equilibrium of the discrete model on each mesh, found by a
         Newton solve of its own stationarity conditions (interior vertices:
         discrete Young-Laplace; contact vertices: zero wall-parallel force of
         the volume-constrained energy; column: hydrostatic balance).  The
         exact global balance of THEORY.md Section 2.4 says the mean column
         height ``h = V_h / A_cs`` is ``(gamma_SV - gamma_SL) P_h / (rho g A_cs)``
         on every mesh; in the slit ``P_h / A_cs`` does not depend on the mesh,
         in the tube it does not with ``perimeter_consistent`` boundary
         placement.  The static part is independent of the contact-line law.
rise     The column rising from rest (``h0 = 0.2 h_Jurin``) with a
         quasi-static meniscus, ``h(t)`` on each mesh against the finest one.
         Snapshots of every run are saved to
         ``results/self_comparison_<dim>d_<model>_rise_n<n>.npz`` for videos.

Usage
-----
    python run_self_comparison.py --dim 2 --static 2 3 4 8 16 32 64 128 256
    python run_self_comparison.py --dim 3 --static 1 2 3 4 6 8 12 [--pattern polar|hex] [--no-perimeter-consistent]
    python run_self_comparison.py --dim 2 --rise 2 3 4 8 16 32 [--t-end 0.3] [--tau-relax 2e-4]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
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
from cases_dynamic.capillary_rise_energy_grad.src._contact_line_force import contact_line_force  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._meniscus_solver import MeniscusRise  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import params_from_drive  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
ZETA = 0.0309          # Pa s, contact-line friction (water value of this case; any value serves)


def setup(model_name: str):
    drive = ExperimentalDrive("water", 0.5)          # fluid properties and tube radius only
    prm = params_from_drive(drive)
    cos_e = math.cos(math.radians(drive.theta_s_deg))
    if model_name == "linear-friction":
        model = LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=ZETA)
    else:
        model = InterfaceRateDissipation(prm.gamma, prm.gamma * cos_e, prm.mu,
                                         zeta_s=0.5 * ZETA, zeta_lv=0.5 * ZETA / cos_e ** 2)
    return prm, model


def jurin(prm, model, dim: int) -> float:
    """Exact equilibrium of the continuous problem (volume-mean height)."""
    cos_e = math.cos(model.theta_e)
    return (2.0 * prm.gamma * cos_e / (prm.rho * prm.g * prm.R) if dim == 3
            else prm.gamma * cos_e / (prm.rho * prm.g * prm.a_slit))


# ---------------------------------------------------------------------------
# static part: Newton solve of the discrete equilibrium
# ---------------------------------------------------------------------------
def static_one(job: dict) -> dict:
    dim, n = job["dim"], job["n"]
    prm, model = setup("linear-friction")            # the law does not enter the equilibrium
    h_J = jurin(prm, model, dim)
    tw = time.time()
    sim = MeniscusRise(prm, model, dim=dim, n=n, t0=0.0, h0=h_J, hdot0=0.0, theta0=model.theta_e,
                       tau_relax=1.0, pattern=job["pattern"],
                       perimeter_consistent=job["perimeter_consistent"],
                       contact_dof=job["contact_dof"])
    gamma, cos_e = prm.gamma, sim.cos_e
    it, ct = sim.interior, sim.contact
    d = dim
    up_axis = int(np.argmax(np.abs(sim.up)))
    Lc = prm.R if dim == 3 else prm.a_slit           # length scale
    pc = gamma / Lc                                  # pressure scale
    fs = gamma * (Lc if dim == 3 else 1.0)           # force scale (3D: N, 2D: N/m)
    P0 = sim.P.copy()
    topo = sim.faces if dim == 3 else sim.chain
    ni, nc = len(it), len(ct)
    # Degrees of freedom of the interior vertices: all components ('full',
    # the fixed point of the solver's gradient flow) or the component along
    # the tube axis only ('vertical': the meniscus as a graph over a fixed
    # plan mesh, free of the tangential sliding modes of a triangulated
    # surface).  The global balance needs only the axial stationarity, so it
    # holds for both.
    comps = list(range(d)) if job["dofs"] == "full" else [up_axis]
    nd = len(comps)
    rows = np.ix_(it, comps)

    def unpack(x):
        P = P0.copy()
        P[rows] = x[:ni * nd].reshape(ni, nd) * Lc
        P[ct, up_axis] = x[ni * nd:ni * nd + nc] * Lc
        return P, x[-1] * pc

    def resid(x):
        P, dp = unpack(x)
        gA, gV = sim._area_gradient(P), sim._volume_gradient(P)
        res = contact_line_force(P, topo, ct, sim.wall, gamma, cos_e, dim=dim, grad_A_LG=gA)
        r_int = (-gamma * gA[rows] + dp * gV[rows]).ravel() / fs
        d_c = np.tile(sim.up, (nc, 1)) if sim.contact_dof == "axial" else res.m
        r_c = np.einsum("ij,ij->i", res.F_par + dp * gV[ct], d_c) / fs
        r_h = (dp + prm.rho * prm.g * sim._volume(P) / sim.A_cs) / pc
        return np.concatenate([r_int, r_c, [r_h]])

    x = np.concatenate([(P0[rows] / Lc).ravel(), P0[ct, up_axis] / Lc, [-prm.rho * prm.g * h_J / pc]])
    r = resid(x)
    hist = [float(np.abs(r).max())]
    eps = 1e-7
    for _ in range(40):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[k] += eps
            xm[k] -= eps
            J[:, k] = (resid(xp) - resid(xm)) / (2.0 * eps)
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        lam = 1.0
        while lam > 1e-4:                             # backtracking on the residual
            r_new = resid(x + lam * dx)
            if np.abs(r_new).max() < hist[-1] or hist[-1] < 1e-13:
                break
            lam *= 0.5
        x = x + lam * dx
        r = r_new
        hist.append(float(np.abs(r).max()))
        if hist[-1] < 5e-15 or (len(hist) > 3 and hist[-1] >= 0.5 * hist[-3] and hist[-1] < 1e-11):
            break
    P, dp = unpack(x)
    gA = sim._area_gradient(P)
    res = contact_line_force(P, topo, ct, sim.wall, gamma, cos_e, dim=dim, grad_A_LG=gA)
    P_h = float((res.grad_A_SL @ sim.up).sum()) if sim.contact_dof == "axial" else float(res.ell.sum())
    h_eq = sim._volume(P) / sim.A_cs
    return {"dim": dim, "n": n, "dofs": job["dofs"], "n_vertices": int(len(P)), "n_contact": nc,
            "unknowns": int(len(x)),
            "newton_iterations": len(hist) - 1, "residual_history": hist, "residual_max": hist[-1],
            "h_eq": h_eq, "h_J_exact": h_J, "dp": dp, "P_h": P_h, "A_cs": sim.A_cs,
            "P_over_A": P_h / sim.A_cs,
            "h_balance": gamma * cos_e * P_h / (prm.rho * prm.g * sim.A_cs),
            "h_cl": float(np.mean(P[ct, up_axis])),
            "theta_chord_deg": float(np.degrees(res.theta_geom.mean())),
            "m_dot_up_min": float(np.min(res.m @ sim.up)),
            "wall_s": time.time() - tw}


def run_static(dim, ns, pattern, perimeter_consistent, tag, procs, dofs="full",
               contact_dof="axial") -> dict:
    jobs = [dict(dim=dim, n=n, pattern=pattern, perimeter_consistent=perimeter_consistent, dofs=dofs,
                 contact_dof=contact_dof) for n in ns]
    print("=" * 78)
    print(f"static self-comparison {dim}D, interior dofs {dofs}, meshes n = {ns}"
          + (f", pattern {pattern}, perimeter_consistent {perimeter_consistent}" if dim == 3 else ""))
    print("=" * 78)
    with mp.Pool(min(len(jobs), procs or mp.cpu_count())) as pool:
        runs = pool.map(static_one, jobs)
    fine = runs[-1]
    for r in runs:
        r["self_err_h_eq"] = r["h_eq"] / fine["h_eq"] - 1.0
        r["err_vs_exact"] = r["h_eq"] / r["h_J_exact"] - 1.0
        r["err_vs_balance"] = r["h_eq"] / r["h_balance"] - 1.0
        print(f"  n={r['n']:3d} ({r['n_vertices']:4d} vertices, {r['n_contact']:3d} on the line)  "
              f"h_eq = {r['h_eq']*100:.14f} cm   vs finest {r['self_err_h_eq']:+.1e}   "
              f"vs exact Jurin {r['err_vs_exact']:+.1e}   vs own P_h/A_cs {r['err_vs_balance']:+.1e}   "
              f"chord angle {r['theta_chord_deg']:6.2f} deg   h_cl {r['h_cl']*100:.6f} cm   "
              f"residual {r['residual_max']:.0e} ({r['newton_iterations']} it, {r['wall_s']:.0f} s)")
    hs = np.array([r["h_eq"] for r in runs])
    out = {"dim": dim, "ns": list(ns), "dofs": dofs, "contact_dof": contact_dof,
           "pattern": pattern if dim == 3 else None,
           "perimeter_consistent": perimeter_consistent if dim == 3 else None,
           "h_J_exact": fine["h_J_exact"],
           "h_eq_spread_rel": float((hs.max() - hs.min()) / hs.mean()),
           "h_eq_max_err_vs_exact": float(np.abs(hs / fine["h_J_exact"] - 1.0).max()),
           "max_err_vs_balance": float(max(abs(r["err_vs_balance"]) for r in runs)),
           "runs": runs}
    print(f"  equilibrium height over all meshes: (max-min)/mean = {out['h_eq_spread_rel']:.1e}; "
          f"largest deviation from the exact Jurin height {out['h_eq_max_err_vs_exact']:.1e}; "
          f"from the global-balance value {out['max_err_vs_balance']:.1e}")
    sfx = "" if dim == 2 else f"_{pattern}" + ("" if perimeter_consistent else "_inscribed")
    sfx += ("" if dofs == "full" else "_vertical") + ("" if contact_dof == "axial" or dim == 2 else "_normal")
    bn = f"self_comparison_{dim}d_static{sfx}{tag}"
    with open(os.path.join(_RESULTS, bn + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"  -> results/{bn}.json")
    return out


# ---------------------------------------------------------------------------
# rise part: transient with a quasi-static meniscus, snapshots for videos
# ---------------------------------------------------------------------------
def rise_one(job: dict) -> dict:
    dim, n, model_name = job["dim"], job["n"], job["model"]
    prm, model = setup(model_name)
    h_J = jurin(prm, model, dim)
    tw = time.time()
    sim = MeniscusRise(prm, model, dim=dim, n=n, t0=0.0, h0=job["h0_frac"] * h_J, hdot0=0.0,
                       theta0=model.theta_e, tau_relax=job["tau_relax"], pattern=job["pattern"],
                       perimeter_consistent=job["perimeter_consistent"],
                       contact_dof=job["contact_dof"])
    H = sim.run(job["t_end"], n_record=job["n_record"], n_snapshots=job["n_snapshots"], verbose=False)
    out = {"dim": dim, "n": n, "n_vertices": int(len(sim.P)), "n_contact": int(len(sim.contact)),
           "h_mesh": sim.h_mesh, "steps": sim.n_steps, "wall_s": time.time() - tw, "h_J_exact": h_J,
           "h_end": sim._volume(sim.P) / sim.A_cs, "balance_residual": sim.global_balance_residual(),
           "t": list(H.t), "h": list(H.h), "h_cl": list(H.h_cl), "U": list(H.U),
           "theta_force_deg": np.degrees(H.theta_force).tolist(),
           "theta_chord_deg": np.degrees(H.theta_geom).tolist()}
    np.savez_compressed(
        os.path.join(_RESULTS, f"self_comparison_{dim}d_{model_name}{job['tag']}_rise_n{n}.npz"),
        t=np.array([s[0] for s in H.snapshots]), P=np.array([s[1] for s in H.snapshots]),
        faces=np.array(sim.faces if sim.faces is not None else []),
        chain=np.array(sim.chain if sim.chain is not None else []),
        contact=np.array(sim.contact), R_wall=float(getattr(sim.wall, "R", prm.a_slit)),
        R_tube=prm.R, a_slit=prm.a_slit, t_h=np.array(H.t), h=np.array(H.h), h_J=h_J)
    return out


def run_rise(dim, ns, model_name, tau_relax, t_end, h0_frac, n_snapshots, pattern,
             perimeter_consistent, tag, procs, contact_dof="axial") -> dict:
    jobs = [dict(dim=dim, n=n, model=model_name, tau_relax=tau_relax, t_end=t_end, h0_frac=h0_frac,
                 n_record=400, n_snapshots=n_snapshots, pattern=pattern,
                 perimeter_consistent=perimeter_consistent, tag=tag, contact_dof=contact_dof) for n in ns]
    print("=" * 78)
    print(f"rise self-comparison {dim}D, model {model_name}, tau_relax {tau_relax} s, t_end {t_end} s, "
          f"meshes n = {ns}" + (f", pattern {pattern}, perimeter_consistent {perimeter_consistent}" if dim == 3 else ""))
    print("=" * 78)
    with mp.Pool(min(len(jobs), procs or mp.cpu_count())) as pool:
        runs = pool.map(rise_one, jobs)
    fine = runs[-1]
    t_ref, h_ref = np.array(fine["t"]), np.array(fine["h"])
    for r in runs:
        hi = np.interp(t_ref, r["t"], r["h"])
        r["self_err_h_max"] = float(np.abs(hi - h_ref).max() / fine["h_J_exact"])
        r["self_err_h_end"] = float(hi[-1] / h_ref[-1] - 1.0)
        print(f"  n={r['n']:3d} ({r['n_vertices']:4d} vertices)  h(t_end) = {r['h_end']*100:.9f} cm   "
              f"vs finest: end {r['self_err_h_end']:+.2e}, max over the rise {r['self_err_h_max']:.2e} of h_Jurin   "
              f"balance {r['balance_residual']:.1e}  [{r['steps']} steps, {r['wall_s']:.0f} s]")
    out = {"dim": dim, "model": model_name, "tau_relax": tau_relax, "t_end": t_end, "h0_frac": h0_frac,
           "pattern": pattern if dim == 3 else None, "contact_dof": contact_dof,
           "perimeter_consistent": perimeter_consistent if dim == 3 else None,
           "h_J_exact": fine["h_J_exact"], "ns": list(ns), "runs": runs}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = plt.get_cmap("viridis")
    for k, r in enumerate(runs):
        c = cm(k / max(len(runs) - 1, 1))
        t, h = np.array(r["t"]), np.array(r["h"])
        axes[0].plot(t * 1e3, h * 100, color=c, lw=1.2, label=f"n = {r['n']} ({r['n_vertices']} vertices)")
        if r is not fine:
            axes[1].semilogy(t_ref * 1e3, np.abs(np.interp(t_ref, t, h) - h_ref) / fine["h_J_exact"] + 1e-17,
                             color=c, lw=1.0, label=f"n = {r['n']}")
    axes[0].axhline(fine["h_J_exact"] * 100, color="k", lw=0.6, ls=":")
    axes[0].set_xlabel("t [ms]"); axes[0].set_ylabel("h [cm]"); axes[0].set_title("rise from rest, all meshes")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("t [ms]"); axes[1].set_ylabel("|h_n - h_finest| / h_Jurin")
    axes[1].set_title("difference to the finest mesh"); axes[1].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"Self-comparison {dim}D ({model_name}): no data, no reference model")
    fig.tight_layout()
    bn = f"self_comparison_{dim}d_{model_name}{tag}_rise"
    fig.savefig(os.path.join(_FIG, bn + ".png"), dpi=150)
    fig.savefig(os.path.join(_FIG, bn + ".pdf"))
    plt.close(fig)
    with open(os.path.join(_RESULTS, bn + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"  -> results/{bn}.json, results/{bn}_n*.npz, fig/{bn}.png")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ap.add_argument("--static", type=int, nargs="*", default=None, help="mesh sizes for the static part")
    ap.add_argument("--rise", type=int, nargs="*", default=None, help="mesh sizes for the rise part")
    ap.add_argument("--model", default="three-interface", choices=["three-interface", "linear-friction"])
    ap.add_argument("--tau-relax", type=float, default=2e-4)
    ap.add_argument("--t-end", type=float, default=0.3)
    ap.add_argument("--h0-frac", type=float, default=0.2)
    ap.add_argument("--n-snapshots", type=int, default=240)
    ap.add_argument("--pattern", default="polar", choices=["polar", "hex"])
    ap.add_argument("--no-perimeter-consistent", action="store_true")
    ap.add_argument("--dofs", default="full", choices=["full", "vertical"],
                    help="static part: interior degrees of freedom")
    ap.add_argument("--contact-dof", default="axial", choices=["axial", "normal"],
                    help="degree of freedom of the contact vertices (3D; identical in 2D)")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pc = not a.no_perimeter_consistent
    if a.static:
        run_static(a.dim, a.static, a.pattern, pc, a.tag, a.procs, a.dofs, a.contact_dof)
    if a.rise:
        run_rise(a.dim, a.rise, a.model, a.tau_relax, a.t_end, a.h0_frac, a.n_snapshots, a.pattern,
                 pc, a.tag, a.procs, a.contact_dof)
