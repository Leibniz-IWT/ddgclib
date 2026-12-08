#!/usr/bin/env python3
"""Inspect a saved final state of ``capillary_rise_2D_dynCA.py``.

Prints the fastest vertices (position, velocity, EOS pressure, mass,
valence, wall proximity) and plots the velocity / pressure field of the
column above the datum.

Usage:  python inspect_dynca_state.py <state_final.json> [--tag name]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ddgclib.data import load_state  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")


def main(path: str, tag: str | None = None, width: float = 5e-4, n_top: int = 14) -> None:
    res = load_state(path)
    HC = res[0]
    bV = res[1] if len(res) > 1 else set()
    verts = list(HC.V)
    X = np.array([v.x_a[:2] for v in verts])
    U = np.array([np.asarray(getattr(v, "u", np.zeros(2)))[:2] for v in verts])
    P = np.array([float(np.ravel(getattr(v, "p", 0.0))[0]) for v in verts])
    M = np.array([float(getattr(v, "m", 0.0)) for v in verts])
    NN = np.array([len(v.nn) for v in verts])
    speed = np.linalg.norm(U, axis=1)
    dwall = np.minimum(X[:, 0], width - X[:, 0])
    frozen = np.array([v in bV for v in verts])
    print(f"{os.path.basename(path)}: {len(verts)} vertices, {int(frozen.sum())} in bV")
    print(f"  speed: max {speed.max():.3f} m/s, median (unfrozen) {np.median(speed[~frozen]):.3f}")
    order = np.argsort(-speed)[:n_top]
    print("  fastest vertices:")
    print("    x[um]   y[mm]    |u|     u_x     u_y      p[Pa]   m[ug]  nn  d_wall/dx  frozen")
    dx = width / 4.0
    for i in order:
        print(f"   {X[i,0]*1e6:6.0f} {X[i,1]*1e3:7.2f} {speed[i]:6.3f} {U[i,0]:+7.3f} {U[i,1]:+7.3f} "
              f"{P[i]:9.1f} {M[i]*1e9:6.2f} {NN[i]:3d} {dwall[i]/dx:8.2f}  {frozen[i]}")
    # speed statistics by wall distance band (column above datum, unfrozen)
    col = (X[:, 1] > 0.0) & ~frozen
    for lo, hi in ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5)):
        sel = col & (dwall / dx >= lo) & (dwall / dx < hi)
        if sel.any():
            print(f"  column band d_wall/dx in [{lo},{hi}): n={sel.sum():3d} "
                  f"|u| mean {speed[sel].mean():.3f} max {speed[sel].max():.3f}  "
                  f"p mean {P[sel].mean():8.1f} min {P[sel].min():8.1f} max {P[sel].max():8.1f}")

    tag = tag or os.path.basename(path).replace("dynca_2d_water_R0.5mm_", "").replace("_final.json", "")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    sel = X[:, 1] > -0.5e-3
    for ax, c, ttl, cmap in ((axes[0], speed, "|u| [m/s]", "viridis"),
                             (axes[1], P, "EOS pressure [Pa]", "coolwarm")):
        vmax = np.percentile(np.abs(c[sel]), 98)
        sc = ax.scatter(X[sel, 0] * 1e6, X[sel, 1] * 1e3, c=c[sel], s=14, cmap=cmap,
                        vmin=(-vmax if cmap == "coolwarm" else 0.0), vmax=vmax)
        ax.quiver(X[sel, 0] * 1e6, X[sel, 1] * 1e3, U[sel, 0], U[sel, 1], scale=15,
                  width=0.003, color="k", alpha=0.5)
        ax.axvline(0.0, color="k", lw=1); ax.axvline(width * 1e6, color="k", lw=1)
        ax.set_xlabel("x [um]"); ax.set_ylabel("y [mm]"); ax.set_title(f"{tag}: {ttl}")
        plt.colorbar(sc, ax=ax)
    fig.tight_layout()
    out = os.path.join(_FIG, f"dynca_state_{tag}.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    main(args.path, args.tag)
