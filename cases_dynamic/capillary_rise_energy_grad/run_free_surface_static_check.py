#!/usr/bin/env python3
"""Static force-balance check of the full Lagrangian free surface.

Question: on a static circular-arc meniscus with the EOS pressure set to
the exact Young-Laplace value (no gravity), do the production operators
of ``capillary_rise_2D_dynCA.py`` (``stress_force`` with the TaitMurnaghan
EOS on the strip mesh + ``surface_tension_forces`` on the chain) give a
vanishing net force on every vertex?  If not, where and how large is the
residual, and is it a discretisation error (second order in the polygon
angle) or a structural one (missing dual faces)?

For every vertex we report:

* ``F_p``        pressure force from ``stress_force`` (u = 0, so no viscous part)
* ``F_st_proj``  the driver's projected polyline tension
* ``F_st_full``  the exact length gradient ``gamma (t_next - t_prev)``
* ``A_open``     the exact free-surface vector area of the half cell
                 (``dV/dx_i`` of the enclosed liquid volume)
* ``closure``    ``sum_j A_ij (operator faces) + A_open``: zero iff the
                 operator's dual faces close the truncated cell

Usage:  python cases_dynamic/capillary_rise_energy_grad/run_free_surface_static_check.py [--nx 8] [--theta 30]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from cases_dynamic.capillary_rise.src._setup_dynca import (  # noqa: E402
    build_strip_2d, extract_surface_chain, make_eos, surface_tension_forces,
)
from cases_dynamic.capillary_rise_energy_grad.src._meshes import arc_sag  # noqa: E402
from ddgclib.operators.stress import (  # noqa: E402
    cache_dual_volumes, dual_area_vector, stress_force,
)
from ddgclib.dynamic_integrators._integrators_dynamic import _recompute_duals  # noqa: E402
from hyperct.ddg import boundary_from_simplices  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, "results")
os.makedirs(_RESULTS, exist_ok=True)


def build_arc_strip(a: float, nx: int, theta: float, h0: float, H_res: float):
    """Structured strip whose top row is bent into a circular arc of
    contact angle ``theta``; interior rows are blended linearly so that
    no triangle inverts."""
    width = 2.0 * a
    HC, meta = build_strip_2d(width, -H_res, h0, nx)
    y_bot, y_top = -H_res, h0
    for v in HC.V:
        x, y = v.x_a[0], v.x_a[1]
        sag = float(arc_sag(np.array([x - a]), a, theta)[0])    # >= 0 at the wall
        frac = max(0.0, (y - y_bot) / (y_top - y_bot))
        HC.V.move(v, (x, y - frac * sag))
    return HC, meta


def main(nx: int = 8, theta_deg: float = 30.0, gamma: float = 0.0728,
         rho0: float = 997.0, R: float = 5e-4, c0: float = 4.0,
         tagging: str = "topological") -> dict:
    """``tagging='topological'``: ``v.boundary`` from the simplex cache
    (every vertex on the hull).  ``tagging='positional'``: the production
    driver's ``tag_groups_2d`` (walls / floor by position, free surface =
    vertices within 0.6 row spacings of the highest vertex)."""
    a = 0.5 * R                                   # matched slit half-width
    theta = math.radians(theta_deg)
    Rc = a / math.cos(theta)
    p_yl = -gamma / Rc                            # exact Young-Laplace pressure
    h0, H_res = 8.0 * a, 2.0 * a
    HC, meta = build_arc_strip(a, nx, theta, h0, H_res)
    dx = meta["dx"]
    bset = set(boundary_from_simplices(HC, 2))
    if tagging == "topological":
        for v in HC.V:
            v.boundary = v in bset
    else:
        from cases_dynamic.capillary_rise.src._setup_dynca import tag_groups_2d
        tag_groups_2d(HC, 2.0 * a, -H_res, 0.05 * dx)
    n_hull, n_tagged = len(bset), sum(1 for v in HC.V if v.boundary)
    n_hull_untagged = sum(1 for v in bset if not v.boundary)
    _recompute_duals(HC)
    cache_dual_volumes(HC, dim=2)

    eos = make_eos(rho0, c0)
    rho_t = float(eos.density(p_yl))
    for v in HC.V:
        v.m = rho_t * v.dual_vol
        v.u = np.zeros(2)
        v.p = p_yl
    # consistency of the EOS round trip
    p_back = max(abs(float(eos.pressure(v.m / v.dual_vol)) - p_yl) for v in HC.V)

    chain = extract_surface_chain(HC, 2.0 * a, -H_res, 0.05 * dx)
    assert chain is not None, "surface chain not found"
    n = len(chain)
    F_st_proj = surface_tension_forces(chain, gamma, math.cos(theta))
    F_st_full = {}
    A_open = {}
    for k, v in enumerate(chain):
        f = np.zeros(2)
        for j in (k - 1, k + 1):
            if 0 <= j < n:
                d = chain[j].x_a[:2] - v.x_a[:2]
                f += gamma * d / np.linalg.norm(d)
        F_st_full[id(v)] = f
        # exact free-surface vector area of the half cell (outward = +y side)
        xl = chain[max(k - 1, 0)].x_a[:2]
        xr = chain[min(k + 1, n - 1)].x_a[:2]
        c = 0.5 * (xr - xl) if 0 < k < n - 1 else (xr - xl)   # one-sided at ends
        A_open[id(v)] = np.array([-c[1], c[0]])              # rotate +90 deg
        if A_open[id(v)][1] < 0:
            A_open[id(v)] *= -1.0

    rows = []
    scale = gamma / Rc * dx                          # gamma kappa dx
    walls = {v for v in HC.V if v.x_a[0] < 0.05 * dx or v.x_a[0] > 2 * a - 0.05 * dx}
    floor = {v for v in HC.V if v.x_a[1] < -H_res + 0.05 * dx}
    chain_set = set(chain)
    interior_res = []
    for v in HC.V:
        F_p = stress_force(v, dim=2, mu=0.0, HC=HC, pressure_model=eos)
        sumA = sum((dual_area_vector(v, vj, HC, 2) for vj in v.nn), np.zeros(2))
        n_zero_faces = sum(1 for vj in v.nn if np.linalg.norm(dual_area_vector(v, vj, HC, 2)) == 0.0)
        if v in chain_set:
            k = chain.index(v)
            kind = "contact" if k in (0, n - 1) else "surface"
            fst_p, fst_f, Ao = F_st_proj[id(v)], F_st_full[id(v)], A_open[id(v)]
            rows.append({
                "kind": kind, "x": float(v.x_a[0]), "y": float(v.x_a[1]),
                "F_p": F_p.tolist(), "F_st_proj": fst_p.tolist(), "F_st_full": fst_f.tolist(),
                "A_open": Ao.tolist(), "p_A_open": (p_yl * Ao).tolist(),
                "sumA_op": sumA.tolist(), "closure": (sumA + Ao).tolist(),
                "n_zero_faces": n_zero_faces,
                "res_proj": float(np.linalg.norm(F_p + fst_p) / scale),
                "res_full": float(np.linalg.norm(F_p + fst_f) / scale),
                "res_exact_cell": float(np.linalg.norm(p_yl * Ao + fst_f) / scale),
                "res_closure": float(np.linalg.norm(sumA + Ao) / dx),
            })
        elif v not in walls and v not in floor:
            interior_res.append(float(np.linalg.norm(F_p) / scale))

    surf = [r for r in rows if r["kind"] == "surface"]
    cont = [r for r in rows if r["kind"] == "contact"]
    out = {
        "nx": nx, "theta_deg": theta_deg, "dx": dx, "Rc": Rc, "p_yl": p_yl,
        "tagging": tagging, "n_hull": n_hull, "n_tagged_boundary": n_tagged,
        "n_hull_untagged": n_hull_untagged,
        "eos_roundtrip_max_abs_p_err": p_back,
        "interior_max_res": max(interior_res), "interior_median_res": float(np.median(interior_res)),
        "surface_res_proj_max": max(r["res_proj"] for r in surf),
        "surface_res_full_max": max(r["res_full"] for r in surf),
        "surface_res_exact_cell_max": max(r["res_exact_cell"] for r in surf),
        "surface_closure_max": max(r["res_closure"] for r in surf),
        "surface_zero_faces": [r["n_zero_faces"] for r in surf],
        "contact_res_full": [r["res_full"] for r in cont],
        "contact_closure": [r["res_closure"] for r in cont],
        "polygon_second_order_estimate": (1.0 / math.cos(0.5 * (math.pi / 2 - theta) / nx * 2) - 1.0),
        "rows": rows,
    }
    print(f"static free-surface check: nx={nx}, theta={theta_deg} deg, dx={dx*1e6:.1f} um, "
          f"p_YL={p_yl:.2f} Pa, scale gamma*kappa*dx={scale:.3e} N/m, tagging={tagging}")
    print(f"  hull vertices {n_hull}, tagged boundary {n_tagged}, hull vertices NOT tagged: {n_hull_untagged}")
    print(f"  EOS round trip |p - p_YL|      : {p_back:.2e} Pa")
    print(f"  interior |F_p| / scale        : max {out['interior_max_res']:.2e}, median {out['interior_median_res']:.2e}")
    print(f"  surface cells (n={len(surf)}):")
    print(f"    zero dual faces per vertex  : {sorted(set(out['surface_zero_faces']))}")
    print(f"    closure |sum A_ij + A_open|/dx: max {out['surface_closure_max']:.2e}")
    print(f"    |F_p + F_st_proj| / scale   : max {out['surface_res_proj_max']:.2e}")
    print(f"    |F_p + F_st_full| / scale   : max {out['surface_res_full_max']:.2e}")
    print(f"    |p A_open + F_st_full|/scale: max {out['surface_res_exact_cell_max']:.2e}  "
          f"(second-order polygon estimate {out['polygon_second_order_estimate']:.2e})")
    print(f"  contact cells: |F_p + F_st_full|/scale = {['%.2e' % r for r in out['contact_res_full']]}, "
          f"closure = {['%.2e' % r for r in out['contact_closure']]}")
    print("  per surface vertex (x [um], F_p, F_st_full, p*A_open, closure):")
    for r in surf:
        print(f"    x={r['x']*1e6:7.1f}  F_p=({r['F_p'][0]:+.3e},{r['F_p'][1]:+.3e})  "
              f"F_st=({r['F_st_full'][0]:+.3e},{r['F_st_full'][1]:+.3e})  "
              f"pA=({r['p_A_open'][0]:+.3e},{r['p_A_open'][1]:+.3e})  "
              f"closure=({r['closure'][0]:+.2e},{r['closure'][1]:+.2e})")
    path = os.path.join(_RESULTS, f"free_surface_static_check_nx{nx}_{tagging}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"  -> {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--theta", type=float, default=30.0)
    ap.add_argument("--tagging", default="topological", choices=["topological", "positional"])
    args = ap.parse_args()
    main(nx=args.nx, theta_deg=args.theta, tagging=args.tagging)
