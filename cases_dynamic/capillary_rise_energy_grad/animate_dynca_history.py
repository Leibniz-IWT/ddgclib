#!/usr/bin/env python3
"""Re-render the animation of a ``capillary_rise_2D_dynCA.py`` run from its
persisted history (``results/dynca_2d_<label>_history.pkl``, written when
the driver runs with ``--gif``) without rerunning the simulation.

Usage:  python animate_dynca_history.py <history.pkl> [--fps 12] [--out file.mp4]
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ddgclib.visualization import dynamic_plot_fluid  # noqa: E402


class _History:
    """Minimal stand-in for ``StateHistory`` (what ``dynamic_plot_fluid`` reads)."""

    def __init__(self, snapshots, fields):
        self._snapshots = snapshots
        self.fields = fields

    @property
    def n_snapshots(self):
        return len(self._snapshots)


class _HC:
    def __init__(self, dim):
        self.dim = dim


def main(path: str, fps: int = 12, out: str | None = None, style: str = "library") -> str:
    with open(path, "rb") as f:
        d = pickle.load(f)
    hist = _History(d["snapshots"], d["fields"])
    width, H_res = d["width"], d["H_res"]
    y_top = max(k[1] for _, snap, _ in hist._snapshots for k in snap)
    fmt, writer = ("mp4", "ffmpeg") if shutil.which("ffmpeg") else ("gif", "pillow")
    if out is None:
        suffix = "" if style == "library" else "_column"
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "fig",
                           f"dynca_2d_{d['label']}{suffix}.{fmt}")
    if style == "library":
        dynamic_plot_fluid(hist, _HC(d["dim"]), None, scalar_field="p", vector_field="u",
                           save_path=out, fps=fps, writer=writer,
                           xlim=(-0.15 * width, 1.15 * width), ylim=(-H_res, y_top + 0.5 * width))
    else:
        _column_animation(d, hist, out, fps, writer)
    print(f"  -> {out}")
    return out


def _column_animation(d, hist, out, fps, writer):
    """Custom three-panel view: pressure and velocity magnitude on the
    column (x stretched), and h(t) against the experiment."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive

    width, H_res = d["width"], d["H_res"]
    drive = ExperimentalDrive(d["fluid"], d["R_mm"])
    snaps = hist._snapshots
    T = np.array([s[0] for s in snaps])
    rho = drive.rho

    def arrays(k):
        _, snap, _ = snaps[k]
        X = np.array(list(snap.keys()))[:, :2]
        P = np.array([float(np.ravel(v.get("p", 0.0))[0]) for v in snap.values()])
        U = np.array([np.asarray(v.get("u", np.zeros(2)))[:2] for v in snap.values()])
        return X, P, U

    # global scales: pressure clipped at the 2-98 percentile of the run;
    # column height = the driver's mass-based h(t) from the results json
    # (the top vertices can be runaway wall-film vertices)
    all_p = np.concatenate([arrays(k)[1] for k in range(0, len(snaps), max(1, len(snaps) // 20))])
    pmax = float(np.percentile(np.abs(all_p), 98))
    import json
    res_path = os.path.join(os.path.dirname(os.path.abspath(out)), "..", "results",
                            f"dynca_2d_{d['label']}.json")
    if os.path.exists(res_path):
        with open(res_path) as f:
            r = json.load(f)
        h_t = np.interp(T, np.array(r["t"]), np.array(r["h_sim"]))
    else:
        h_t = np.array([np.mean(np.sort(arrays(k)[0][:, 1])[-3:]) for k in range(len(snaps))])
    y_max = float(max(arrays(k)[0][:, 1].max() for k in range(len(snaps)))) + width

    fig = plt.figure(figsize=(12, 5.2))
    ax_p = fig.add_subplot(1, 3, 1)
    ax_u = fig.add_subplot(1, 3, 2)
    ax_h = fig.add_subplot(1, 3, 3)
    ax_h.plot(drive.t_data, drive.h_data * 100, "ko", ms=3, mfc="none", label="experiment")
    ax_h.plot(T, h_t * 100, "b-", lw=1, alpha=0.4, label="h (sim, mass above datum)")
    (h_line,) = ax_h.plot([], [], "b-", lw=2)
    (h_dot,) = ax_h.plot([], [], "bo", ms=6)
    ax_h.set_xlim(T[0] * 0.95, T[-1] * 1.02)
    ax_h.set_ylim(0.0, 1.15 * max(h_t.max(), float(drive.h_exp(T[-1]))) * 100)
    ax_h.set_xlabel("t [s]"); ax_h.set_ylabel("h [cm]"); ax_h.grid(True, alpha=0.3)
    ax_h.legend(fontsize=8, loc="lower right"); ax_h.set_title(d["label"], fontsize=9)
    sc_p = sc_u = None
    sm_p = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(-pmax, pmax))
    sm_u = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0.0, 1.0))
    fig.colorbar(sm_p, ax=ax_p, label="EOS pressure [Pa] (clipped)")
    cb_u = fig.colorbar(sm_u, ax=ax_u, label="|u| [m/s]")
    xs = 1e6  # x in um, y in mm: aspect handled by axis limits

    def draw(k):
        X, P, U = arrays(k)
        for ax in (ax_p, ax_u):
            ax.cla()
            ax.axvline(0.0, color="k", lw=1.5); ax.axvline(width * xs, color="k", lw=1.5)
            ax.axhline(0.0, color="gray", lw=0.8, ls=":")
            ax.set_xlim(-0.2 * width * xs, 1.2 * width * xs)
            ax.set_ylim(-H_res * 1e3, y_max * 1e3)
            ax.set_xlabel("x [um]"); ax.set_ylabel("y [mm]")
        ax_p.scatter(X[:, 0] * xs, X[:, 1] * 1e3, c=np.clip(P, -pmax, pmax), cmap="coolwarm",
                     vmin=-pmax, vmax=pmax, s=16)
        ax_p.set_title(f"t = {T[k]*1e3:.2f} ms   pressure", fontsize=10)
        speed = np.linalg.norm(U, axis=1)
        vmax = max(float(np.percentile(speed, 98)), 1e-6)
        sm_u.set_clim(0.0, vmax); cb_u.update_normal(sm_u)
        ax_u.scatter(X[:, 0] * xs, X[:, 1] * 1e3, c=speed, cmap="viridis", vmin=0, vmax=vmax, s=16)
        ax_u.quiver(X[:, 0] * xs, X[:, 1] * 1e3, U[:, 0], U[:, 1], color="k", alpha=0.5,
                    scale=vmax * 12, width=0.004)
        ax_u.set_title("velocity", fontsize=10)
        h_line.set_data(T[:k + 1], h_t[:k + 1] * 100)
        h_dot.set_data([T[k]], [h_t[k] * 100])
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(snaps), interval=1000 / fps, blit=False)
    fig.tight_layout()
    anim.save(out, writer=writer, fps=fps, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--style", default="library", choices=["library", "column"])
    a = ap.parse_args()
    main(a.path, a.fps, a.out, a.style)
