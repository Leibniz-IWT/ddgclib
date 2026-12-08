#!/usr/bin/env python3
"""Animate Level C meniscus runs (``run_meniscus.py`` outputs).

For every ``results/meniscus_<dim>d_<label>_snapshots.npz`` produced with
``--n-snapshots N`` (N >= 30) this writes ``fig/meniscus_<dim>d_<label>.mp4``
(ffmpeg; gif fallback) with three panels:

* left   - the meniscus: 2D chain with the liquid column shaded, or the
           3D meridional section (all vertices, r vs z) with the contact
           ring marked;
* middle - 3D only: the triangulated surface (trisurf), coloured by height;
* right  - column height h(t) against the experiment, with the time cursor.

Usage:  python cases_dynamic/capillary_rise_energy_grad/make_meniscus_videos.py [--pattern _video] [--fps 20]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")


def animate(npz_path: str, fps: int = 20, dpi: int = 110) -> str | None:
    base = os.path.basename(npz_path).replace("_snapshots.npz", "")
    json_path = os.path.join(_RESULTS, base + ".json")
    if not os.path.exists(json_path):
        print(f"  skip {base}: no result json")
        return None
    with open(json_path) as f:
        r = json.load(f)
    z = np.load(npz_path, allow_pickle=True)
    T, P = z["t"], z["P"]                       # (S,), (S, n, 3)
    if len(T) < 30:
        print(f"  skip {base}: only {len(T)} snapshots (rerun with --n-snapshots 180)")
        return None
    dim = int(r["dim"])
    faces = z["faces"] if dim == 3 else None
    chain = z["chain"] if dim == 2 else None
    contact = z["contact"]
    drive = ExperimentalDrive(r["fluid"], r["R_mm"])
    R = drive.R
    Ht, Hh = np.array(r["history"]["t"]), np.array(r["history"]["h"])
    theta = np.degrees(np.array(r["history"].get("theta_force") or r["history"]["theta_geom"]))
    scale = 1e3                                  # metres -> mm

    fig = plt.figure(figsize=(13 if dim == 3 else 10, 4.8))
    if dim == 3:
        ax_m = fig.add_subplot(1, 3, 1)
        ax_s = fig.add_subplot(1, 3, 2, projection="3d")
        ax_h = fig.add_subplot(1, 3, 3)
    else:
        ax_m = fig.add_subplot(1, 2, 1)
        ax_s = None
        ax_h = fig.add_subplot(1, 2, 2)

    # height panel (static parts)
    ax_h.plot(drive.t_data, drive.h_data * 100, "ko", ms=3, mfc="none", label="experiment")
    ax_h.plot(Ht, Hh * 100, "b-", lw=1.2, alpha=0.4, label=f"Level C {dim}D")
    (h_line,) = ax_h.plot([], [], "b-", lw=2)
    (h_dot,) = ax_h.plot([], [], "bo", ms=6)
    ax_h.set_xscale("log")
    ax_h.set_xlim(Ht[0] * 0.9, Ht[-1] * 1.1)
    ax_h.set_xlabel("t [s]"); ax_h.set_ylabel("h [cm]")
    ax_h.set_title(f"{r['fluid']}, R = {r['R_mm']} mm, {r['model']['name']}")
    ax_h.grid(True, alpha=0.3); ax_h.legend(fontsize=8, loc="lower right")

    # meniscus panel limits: follow the column
    if dim == 2:
        xr = (-R / 2 * scale * 1.15, R / 2 * scale * 1.15)
    else:
        xr = (-R * scale * 1.05, R * scale * 1.05)
    txt = ax_m.text(0.02, 0.97, "", transform=ax_m.transAxes, va="top", fontsize=9,
                    bbox=dict(facecolor="w", alpha=0.7, edgecolor="none"))

    def draw(k):
        ax_m.cla()
        Pk = P[k]
        t = T[k]
        if dim == 2:
            x, y = Pk[chain, 0] * scale, Pk[chain, 1] * scale
            ymin = y.min() - 1.5 * R * scale
            ax_m.fill_between(x, ymin, y, color="#cfe3f7", zorder=1)
            ax_m.plot(x, y, "-o", color="#1f5fbf", ms=3, lw=1.5, zorder=3)
            ax_m.axvline(x[0], color="k", lw=2); ax_m.axvline(x[-1], color="k", lw=2)
            ax_m.set_ylim(ymin, y.max() + 0.6 * R * scale)
            ax_m.set_xlabel("x [mm]"); ax_m.set_ylabel("z [mm]")
        else:
            rr = np.hypot(Pk[:, 0], Pk[:, 1]) * scale
            zz = Pk[:, 2] * scale
            ax_m.plot(rr, zz, ".", color="#1f5fbf", ms=4)
            ax_m.plot(rr[contact], zz[contact], "o", color="r", ms=4, label="contact ring")
            ax_m.plot(-rr, zz, ".", color="#1f5fbf", ms=4)
            ax_m.plot(-rr[contact], zz[contact], "o", color="r", ms=4)
            zmin = zz.min() - 1.5 * R * scale
            ax_m.fill_between([-R * scale, R * scale], zmin, zz.min(), color="#cfe3f7", zorder=0)
            ax_m.axvline(-R * scale, color="k", lw=2); ax_m.axvline(R * scale, color="k", lw=2)
            ax_m.set_ylim(zmin, zz.max() + 0.6 * R * scale)
            ax_m.set_xlabel("r [mm] (meridional section)"); ax_m.set_ylabel("z [mm]")
            ax_s.cla()
            ax_s.plot_trisurf(Pk[:, 0] * scale, Pk[:, 1] * scale, Pk[:, 2] * scale,
                              triangles=faces, cmap="viridis", linewidth=0.2,
                              edgecolor="k", alpha=0.9)
            ax_s.set_xlim(-R * scale, R * scale); ax_s.set_ylim(-R * scale, R * scale)
            zc = zz.mean()
            ax_s.set_zlim(zc - R * scale, zc + R * scale)
            ax_s.set_title("meniscus surface (Heron operator)", fontsize=9)
            ax_s.set_xlabel("x [mm]"); ax_s.set_ylabel("y [mm]"); ax_s.set_zlabel("z [mm]")
        ax_m.set_xlim(*xr)
        ax_m.set_aspect("equal", adjustable="datalim")
        ax_m.set_title("energy-gradient contact line" + (" (2D slit)" if dim == 2 else " (3D tube)"))
        kh = int(np.searchsorted(Ht, t))
        kh = min(max(kh, 1), len(Ht))
        h_line.set_data(Ht[:kh], Hh[:kh] * 100)
        h_dot.set_data([Ht[kh - 1]], [Hh[kh - 1] * 100])
        th = theta[min(kh - 1, len(theta) - 1)]
        ax_m.text(0.02, 0.97, f"t = {t*1e3:.2f} ms\nh = {Hh[kh-1]*100:.3f} cm\n"
                  f"theta_geom = {th:.1f} deg\nCA_exp = {float(drive.theta_exp_deg(t)):.1f} deg",
                  transform=ax_m.transAxes, va="top", fontsize=9,
                  bbox=dict(facecolor="w", alpha=0.7, edgecolor="none"))
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(T), interval=1000 / fps, blit=False)
    fmt, writer = ("mp4", "ffmpeg") if shutil.which("ffmpeg") else ("gif", "pillow")
    out = os.path.join(_FIG, f"{base}.{fmt}")
    fig.tight_layout()
    anim.save(out, writer=writer, fps=fps, dpi=dpi)
    plt.close(fig)
    print(f"  -> fig/{base}.{fmt}  ({len(T)} frames)")
    return out


def main(pattern: str = "_video", fps: int = 20) -> list[str]:
    outs = []
    for p in sorted(glob.glob(os.path.join(_RESULTS, f"meniscus_*{pattern}*_snapshots.npz"))):
        o = animate(p, fps=fps)
        if o:
            outs.append(o)
    return outs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="_video")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    main(args.pattern, args.fps)
