#!/usr/bin/env python3
"""Static verification of the discrete energy-gradient contact-line force.

Checks (all on fixed meshes, no dynamics):

1. Library operator cross-check: vectorised ddgclib Heron kernel vs the
   per-vertex ``hndA_i`` on a hyperct ``Complex`` vs an independent
   per-triangle area gradient; 2D interior ``integrated_curvature_normal_2d``
   vs the chain length gradient.
2. Energy-gradient consistency ``F_i = -dU_h/dx_i`` (central finite
   differences + Richardson) on rough 2D chains and 3D caps in a tube.
3. Exactness on planar interfaces: geometric angle and Young force to
   round-off for 2D lines and 3D planes on a flat wall.
4. Mesh convergence of the geometric angle on circular arcs (2D) and
   spherical caps (3D, hex and polar meshes).

Outputs ``results/static_verification.json`` and
``fig/static_angle_convergence.png``.

Usage:  python cases_dynamic/capillary_rise_energy_grad/run_static_verification.py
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

from ddgclib._curvatures_heron import hndA_i  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_line_force import (  # noqa: E402
    CylinderWall, PlaneWall, SlitWalls2D, contact_line_force, curve_length_gradient,
    curve_length_gradient_ddgclib, discrete_wetting_energy, surface_area_gradient,
    surface_area_gradient_reference,
)
from cases_dynamic.capillary_rise_energy_grad.src._meshes import (  # noqa: E402
    chain_mesh_2d, disk_mesh_3d, hyperct_surface_complex,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
os.makedirs(_FIG, exist_ok=True)
os.makedirs(_RESULTS, exist_ok=True)
GAMMA = 0.0728


def _fd(fun, x0, h):
    g = np.zeros_like(x0)
    for k in range(len(x0)):
        e = np.zeros_like(x0)
        e[k] = h
        g[k] = (fun(x0 + e) - fun(x0 - e)) / (2.0 * h)
    return g


def _richardson(fun, x0, h):
    return (4.0 * _fd(fun, x0, h / 2.0) - _fd(fun, x0, h)) / 3.0


def section_operators() -> dict:
    out = {}
    P, F, contact = disk_mesh_3d(1.0, 4, math.radians(35.0))
    rng = np.random.default_rng(0)
    P = P + 0.03 * rng.standard_normal(P.shape)
    G_vec = surface_area_gradient(P, F)
    G_ref = surface_area_gradient_reference(P, F)
    HC, verts = hyperct_surface_complex(P, F)
    G_lib = np.array([hndA_i(v, HC=HC)[0] for v in verts])
    from ddgclib._curvatures_heron import heron_mean_curvature_vectors
    H_raw = heron_mean_curvature_vectors(P, F)
    out["3d_vectorised_vs_reference"] = float(np.abs(G_vec - G_ref).max())
    out["3d_hndA_i_vs_reference"] = float(np.abs(G_lib - G_ref).max())
    out["3d_raw_kernel_sign"] = float(np.abs(H_raw + G_ref).max())   # kernel = -grad A
    out["3d_boundary_grad_min_norm"] = float(np.linalg.norm(G_ref[contact], axis=1).min())
    out["3d_translation_invariance"] = float(np.abs(G_ref.sum(axis=0)).max())
    P2, chain, c2 = chain_mesh_2d(1.0, 12, math.radians(30.0))
    P2[:, :2] += 0.05 * rng.standard_normal((len(P2), 2))
    out["2d_ddgclib_vs_local"] = float(np.abs(curve_length_gradient(P2, chain)
                                              - curve_length_gradient_ddgclib(P2, chain)).max())
    print("[1] operator cross-checks (max abs differences):")
    for k, v in out.items():
        print(f"    {k:35s} {v:.3e}")
    return out


def section_energy_gradient() -> dict:
    out = {}
    # 3D cylinder, rough cap, with line tension
    R, theta = 1.0, math.radians(40.0)
    P, F, contact = disk_mesh_3d(R, 3, theta)
    rng = np.random.default_rng(2)
    P[:, 2] += 0.05 * rng.standard_normal(len(P))
    wall = CylinderWall(R)
    cos_t, tau = math.cos(math.radians(20.0)), 1e-3
    res = contact_line_force(P, F, contact, wall, GAMMA, cos_t, tau=tau, dim=3)
    worst = 0.0
    for j in range(len(contact)):
        i = contact[j]
        e_s, e_z = wall.tangent_basis(P[i])
        phi0 = math.atan2(P[i, 1], P[i, 0])

        def energy(q):
            Q = P.copy()
            phi = phi0 + q[0] / R
            Q[i] = [R * math.cos(phi), R * math.sin(phi), P[i, 2] + q[1]]
            return discrete_wetting_energy(Q, F, contact, wall, GAMMA, cos_t, tau=tau, dim=3)

        g = _richardson(energy, np.zeros(2), 1e-4)
        worst = max(worst, float(np.abs(np.array([res.F[j] @ e_s, res.F[j] @ e_z]) + g).max()))
    out["3d_cylinder_max_abs_err"] = worst
    out["3d_cylinder_max_rel_err"] = worst / float(np.abs(res.F).max())
    # 2D
    a = 0.5
    P2, chain, c2 = chain_mesh_2d(a, 10, math.radians(50.0))
    P2[1:-1, 1] += 0.05 * rng.standard_normal(len(P2) - 2)
    wall2 = SlitWalls2D(a)
    cos_t = math.cos(math.radians(10.0))
    res2 = contact_line_force(P2, chain, c2, wall2, GAMMA, cos_t, dim=2)
    worst = 0.0
    for j, i in enumerate(c2):
        def energy(q):
            Q = P2.copy()
            Q[i, 1] += q[0]
            return discrete_wetting_energy(Q, chain, c2, wall2, GAMMA, cos_t, dim=2)
        g = _richardson(energy, np.zeros(1), 1e-4)
        worst = max(worst, abs(res2.F[j][1] + g[0]))
    out["2d_max_abs_err"] = worst
    out["2d_max_rel_err"] = worst / float(np.abs(res2.F).max())
    print("[2] F = -dU_h/dx (FD + Richardson, all contact vertices):")
    for k, v in out.items():
        print(f"    {k:35s} {v:.3e}")
    return out


def section_planar_exactness() -> dict:
    out = {"theta_deg": [], "2d_cos_err": [], "2d_force_err": [], "3d_cos_err": [],
           "3d_force_err": [], "3d_normal_leak": []}
    cos_e = math.cos(math.radians(30.0))
    for theta_deg in (5.0, 10.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0):
        th = math.radians(theta_deg)
        # 2D
        a = 0.5
        P = np.array([[-a, 0.0, 0.0], [-a + 0.3 * math.sin(th), -0.3 * math.cos(th), 0.0],
                      [-a + 0.6 * math.sin(th), -0.6 * math.cos(th), 0.0]])
        r2 = contact_line_force(P, [0, 1, 2], [0], SlitWalls2D(a), GAMMA, cos_e, dim=2)
        # 3D plane on a flat wall
        n = 6
        s = np.linspace(0.0, 2.0, n)
        d = np.linspace(0.0, 1.0, 4)
        P3 = np.array([[dd * math.sin(th), ss, -dd * math.cos(th)] for dd in d for ss in s])
        faces = []
        for aa in range(3):
            for b in range(n - 1):
                i0, i1, i2, i3 = aa * n + b, aa * n + b + 1, (aa + 1) * n + b + 1, (aa + 1) * n + b
                faces += [[i0, i1, i2], [i0, i2, i3]]
        r3 = contact_line_force(P3, np.array(faces), list(range(n)),
                                PlaneWall((0, 0, 0), (1, 0, 0), (0, 0, 1)), GAMMA, cos_e,
                                dim=3, closed=False)
        out["theta_deg"].append(theta_deg)
        out["2d_cos_err"].append(abs(r2.cos_theta_geom[0] - math.cos(th)))
        out["2d_force_err"].append(abs(r2.F_drive[0] - GAMMA * (cos_e - math.cos(th))))
        out["3d_cos_err"].append(float(np.abs(r3.cos_theta_geom - math.cos(th)).max()))
        out["3d_force_err"].append(float(np.abs(r3.F_drive - GAMMA * r3.ell * (cos_e - math.cos(th))).max()))
        out["3d_normal_leak"].append(float(np.abs(np.einsum("ij,ij->i", r3.F_par, r3.n_w)).max()))
    print("[3] planar interfaces (round-off exactness):")
    print("    theta   |cos err| 2D  |F err| 2D   |cos err| 3D  |F err| 3D   normal leak")
    for k in range(len(out["theta_deg"])):
        print(f"    {out['theta_deg'][k]:5.0f}   {out['2d_cos_err'][k]:.1e}      {out['2d_force_err'][k]:.1e}"
              f"      {out['3d_cos_err'][k]:.1e}      {out['3d_force_err'][k]:.1e}     {out['3d_normal_leak'][k]:.1e}")
    return out


def section_convergence() -> dict:
    out = {}
    thetas = (10.0, 30.0, 60.0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, theta_deg in zip(axes, thetas):
        th = math.radians(theta_deg)
        rows = {}
        ns2 = [4, 8, 16, 32, 64, 128]
        e2 = []
        for n in ns2:
            P, chain, c = chain_mesh_2d(1.0, n, th)
            r = contact_line_force(P, chain, c, SlitWalls2D(1.0), GAMMA, math.cos(th), dim=2)
            e2.append(abs(r.theta_geom.mean() - th))
        rows["2d_arc"] = {"n": ns2, "err_rad": e2,
                          "rate": math.log(e2[0] / e2[-1]) / math.log(ns2[-1] / ns2[0])}
        for pattern in ("hex", "polar"):
            ns3 = [2, 4, 8, 16]
            e3, spread = [], []
            for n in ns3:
                P, F, c = disk_mesh_3d(1.0, n, th, pattern=pattern)
                r = contact_line_force(P, F, c, CylinderWall(1.0), GAMMA, math.cos(th), dim=3)
                e3.append(abs(r.theta_geom.mean() - th))
                spread.append(float(np.ptp(r.theta_geom)))
            rows[f"3d_cap_{pattern}"] = {"n": ns3, "err_rad": e3, "spread_rad": spread,
                                         "rate": math.log(e3[0] / e3[-1]) / math.log(ns3[-1] / ns3[0])}
        out[f"theta_{theta_deg:g}"] = rows
        ax.loglog(1.0 / np.array(ns2), np.array(e2), "o-", label=f"2D arc (rate {rows['2d_arc']['rate']:.2f})")
        for pattern, mk in (("hex", "s-"), ("polar", "^-")):
            rr = rows[f"3d_cap_{pattern}"]
            ax.loglog(1.0 / np.array(rr["n"]), np.array(rr["err_rad"]), mk,
                      label=f"3D cap {pattern} (rate {rr['rate']:.2f})")
        hh = np.array([1e-2, 0.5])
        ax.loglog(hh, e2[0] * (hh / (1.0 / ns2[0])) ** 2, "k:", lw=1, label=r"$h^2$")
        ax.set_xlabel("h / R"); ax.set_ylabel(r"$|\bar\theta_{geom} - \theta|$ [rad]")
        ax.set_title(fr"$\theta = {theta_deg:g}^\circ$"); ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Geometric contact angle from the discrete energy gradient: mesh convergence")
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "static_angle_convergence.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, "static_angle_convergence.pdf"))
    plt.close(fig)
    print("[4] convergence of the geometric angle (rate = -d log err / d log n):")
    for key, rows in out.items():
        for name, rr in rows.items():
            print(f"    {key:9s} {name:12s} rate {rr['rate']:.2f}  err {['%.2e' % e for e in rr['err_rad']]}")
    print("  -> fig/static_angle_convergence.png")
    return out


def main() -> dict:
    results = {
        "operators": section_operators(),
        "energy_gradient": section_energy_gradient(),
        "planar_exactness": section_planar_exactness(),
        "convergence": section_convergence(),
    }
    path = os.path.join(_RESULTS, "static_verification.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  -> {path}")
    return results


if __name__ == "__main__":
    main()
