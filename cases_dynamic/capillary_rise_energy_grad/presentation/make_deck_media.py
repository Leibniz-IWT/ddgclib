#!/usr/bin/env python3
"""Equations, figures and videos for the three-phase contact-line slide deck.

Post-processes saved results only (``results/*.json``, ``*_snapshots.npz``
and the Heshmati & Piri / Lunowa et al. rise data); nothing is re-simulated.
Notation follows ``Three_phase_angles.pdf``: Theta_C, Theta_Local, gamma_LG,
vertex positions f_i, the integrated mean normal curvature HNdA_i and
F_b = -grad U.

Outputs go to ``presentation/media/`` together with ``manifest.json``
(image sizes in inches at their native font size, read by ``build_deck.js``).

Usage:  python cases_dynamic/capillary_rise_energy_grad/presentation/make_deck_media.py [--no-video]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CASE = _HERE.parent
_RESULTS = _CASE / "results"
_MEDIA = _HERE / "media"
sys.path.insert(0, str(_CASE.parent.parent))
from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402

# Leibniz-IWT theme colours (title orange, accent1 dark red, grey); the grey series
# is the neutral one, every series also carries its own line style / marker
INK, MUTED, GRID = "#1a1a1a", "#6e6e6e", "#dcdcdc"
ORANGE, DARKRED, GREY, LIGHTGREY = "#eb811b", "#b0282c", "#6b6b6b", "#b0b0b0"
DARKORANGE, LIQUID, WALL = "#b35f0c", "#fce6d0", "#d4d4d4"
IWT_CMAP = LinearSegmentedColormap.from_list("iwt", ["#b0282c", "#ef7f69", "#fcc356"])

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}",
    "font.family": "serif",
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

_MANIFEST: dict[str, dict[str, float]] = {}
_TL = r"\Theta_{\mathrm{Local}}"
_HNDA = r"\widehat{H\mathbf{N}dA}"


def _register(name: str, path: Path, dpi: float) -> None:
    w, h = Image.open(path).size
    _MANIFEST[name] = {"w": w / dpi, "h": h / dpi, "file": path.name}


def _save(fig: plt.Figure, name: str, dpi: int = 250, transparent: bool = False) -> None:
    path = _MEDIA / f"{name}.png"
    fig.savefig(path, dpi=dpi, transparent=transparent)
    plt.close(fig)
    _register(name, path, dpi)
    print(f"  -> media/{path.name}")


def _load(stem: str) -> dict:
    with open(_RESULTS / f"{stem}.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# equations
# ---------------------------------------------------------------------------
EQUATIONS: dict[str, tuple[str, float]] = {
    "note1": (r"$\mathbf{F}_b=\displaystyle\int_{e_{ij}}\gamma_{\mathrm{net}}(s)\,ds"
              r"=\int_{e_{ij}}\gamma_{LG}(s)\,\big(\cos\Theta_{\mathrm{Local}}(s)-\cos\Theta_C(s)\big)\,ds$", 19),
    "curv": (r"$\widehat{H}_i=\dfrac{" + _HNDA + r"_i}{\text{dual area}},\qquad"
             r"\hat\kappa_{1,2}=\tfrac12\widehat{H}_i\mp\sqrt{\big(\tfrac12\widehat{H}_i\big)^2-\hat\kappa_1\hat\kappa_2}$", 17),
    "note5": (r"$\mathbf{F}_b=-\nabla U$", 26),
    "note5_dark": (r"$\mathbf{F}_b=-\nabla U$", 30),
    "U": (r"$U=\gamma_{LG}A_{LG}+(\gamma_{SL}-\gamma_{SV})\,A_{SL}+\tau L_C+U_{\mathrm{bulk}}$", 18),
    "young0": (r"$\gamma_{SV}-\gamma_{SL}=\gamma_{LG}\cos\Theta_C$", 18),
    "dU": (r"$\delta U=-\displaystyle\oint_C\gamma_{LG}\big(\cos\Theta_C-\cos" + _TL
           + r"\big)\,\mathbf{m}\cdot\delta\mathbf{f}\,ds$", 18),
    "Fb": (r"$\mathbf{F}_b=\gamma_{LG}\big(\cos\Theta_C-\cos" + _TL + r"\big)\,\mathbf{m}"
           r"\quad[\mathrm{N/m}]$", 20),
    "Uh": (r"$U_h(\mathbf{f})=\gamma_{LG}\big[A_{LG}(\mathbf{f})-\cos\Theta_C\,A_{SL}(\mathbf{f})\big]"
           r"+\tau L_C(\mathbf{f})$", 20),
    "Fi": (r"$\mathbf{F}_{b,i}=-\dfrac{\partial U_h}{\partial\mathbf{f}_i}=-\gamma_{LG}\," + _HNDA
           + r"_i+\gamma_{LG}\cos\Theta_C\,\ell_i\,\mathbf{m}_i-\tau\dfrac{\partial L_C}{\partial\mathbf{f}_i},"
           r"\qquad\mathbf{F}^{\parallel}_{b,i}=\big(\mathbf{I}-\mathbf{n}_w\mathbf{n}_w^{\top}\big)\,\mathbf{F}_{b,i}$", 20),
    "hnda": (r"$\displaystyle " + _HNDA + r"_i=\dfrac{\partial A_{LG}}{\partial\mathbf{f}_i}"
             r"=\frac12\sum_{j\in\mathrm{st}(\mathbf{f}_i)\setminus\partial\mathcal{M}}"
             r"(\cot\alpha_{ij}+\cot\beta_{ij})(\mathbf{f}_i-\mathbf{f}_j)"
             r"+\frac12\sum_{k\in\mathrm{st}(\mathbf{f}_i)\cap\partial\mathcal{M}}"
             r"\cot\alpha_{ik}\,(\mathbf{f}_i-\mathbf{f}_k)$", 15),
    "asl": (r"$\dfrac{\partial A_{SL}}{\partial\mathbf{f}_i}=\ell_i\,\mathbf{m}_i"
            r"\;\overset{\text{flat wall}}{=}\;\tfrac12\,\mathbf{n}_w\times(\mathbf{f}_{i+1}-\mathbf{f}_{i-1})$", 15),
    "young": (r"$\cos\Theta_{\mathrm{Local},i}:=\dfrac{" + _HNDA + r"_i\cdot\mathbf{m}_i}{\ell_i}"
              r"\;\;\Longrightarrow\;\;\mathbf{F}^{\parallel}_{b,i}\cdot\mathbf{m}_i"
              r"=\gamma_{LG}\,\ell_i\big(\cos\Theta_C-\cos\Theta_{\mathrm{Local},i}\big)$", 15),
    "gnbc": (r"$\rho_iV_i\,\dot{\mathbf{u}}_i=\mathbf{F}^{\mathrm{stress}}_i+\mathbf{F}_{b,i}"
             r"-\zeta\,\ell_i\,\mathbf{u}^{\parallel}_i,\qquad\zeta=\beta\,\varepsilon$", 18),
    "mob": (r"$\zeta\,u_{cl}=\gamma_{LG}\big(\cos\Theta_C-\cos\Theta_d\big)$", 20),
    "column": (r"$\rho\,\big(h\ddot h+\dot h^2\big)=P_{cap}-\rho gh-\dfrac{8\mu h\dot h}{R^2}$", 19),
    "levA": (r"$P_{cap}=\dfrac{2\gamma_{LG}\cos\Theta_d(\dot h)}{R}$", 16),
    "levB": (r"$\dot\Theta=\dfrac{u_{cl}(\Theta)-\dot h}{R\,f'(\Theta)},\quad P_{cap}=\dfrac{2\gamma_{LG}\cos\Theta}{R}$", 16),
    "levC1": (r"$-\gamma_{LG}\," + _HNDA + r"_i+\Delta p\,\dfrac{\partial V}{\partial\mathbf{f}_i}\;\to\;\mathbf{0}$", 16),
    "levC2": (r"$\dot{\mathbf{f}}_c=u_{cl}\big(\Theta_{\mathrm{Local},c}\big)\,\mathbf{m}_c,\quad P_{cap}=-\Delta p$", 16),
    "models": (
        r"\renewcommand{\arraystretch}{2.0}"
        r"\begin{tabular}{l l l l}"
        r"\textbf{model} & \textbf{forward} $\Theta_d(u)$ & \textbf{inverse} $u_{cl}(\Theta)$ & \textbf{parameter}\\ \hline "
        r"static & $\Theta_C$ & penalty $\gamma_{LG}(\cos\Theta_C-\cos\Theta)/\zeta_{\mathrm{num}}$ & (numerical)\\"
        r"linear friction & $\arccos\!\big(\cos\Theta_C-\zeta u/\gamma_{LG}\big)$"
        r" & $\gamma_{LG}(\cos\Theta_C-\cos\Theta)/\zeta$ & $\zeta=\beta\varepsilon$ [Pa\,s]\\"
        r"Cox-Voinov & $\big(\Theta_C^3+9\,\mathrm{Ca}\,\ln(L/\lambda)\big)^{1/3}$"
        r" & $\dfrac{\gamma_{LG}}{\mu}\dfrac{\Theta^3-\Theta_C^3}{9\ln(L/\lambda)}$ & $\ln(L/\lambda)$\\"
        r"Kistler & $f_H\big(\mathrm{Ca}+f_H^{-1}(\Theta_C)\big)$"
        r" & $\dfrac{\gamma_{LG}}{\mu}\big(f_H^{-1}(\Theta)-f_H^{-1}(\Theta_C)\big)$ & none\\"
        r"Blake MKT & $\arccos\!\Big(\cos\Theta_C-\dfrac{2k_BT}{\gamma_{LG}\lambda^2}\operatorname{asinh}\dfrac{u}{2K_0\lambda}\Big)$"
        r" & $2K_0\lambda\sinh\dfrac{\gamma_{LG}\lambda^2(\cos\Theta_C-\cos\Theta)}{2k_BT}$ & $K_0,\lambda,T$"
        r"\end{tabular}", 13.5),
}


def render_equations() -> None:
    for name, (tex, fs) in EQUATIONS.items():
        color = "#ffffff" if name.endswith("_dark") else INK
        fig = plt.figure(figsize=(0.2, 0.2))
        fig.text(0, 0, tex, fontsize=fs, color=color)
        path = _MEDIA / f"eq_{name}.png"
        fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        _register(f"eq_{name}", path, 300)
    print(f"  -> {len(EQUATIONS)} equations")


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_schematic() -> None:
    """Contact vertex f_0 on the wall: surface pull, its split, wetting term."""
    th_l, th_c, seg = np.radians(52.0), np.radians(25.0), 0.95
    ang = np.radians([52.0, 67.0, 79.0, 86.0, 89.5])
    f = [np.zeros(2)]
    for a in ang:
        f.append(f[-1] + seg * np.array([np.sin(a), -np.cos(a)]))
    f = np.array(f)
    fig, ax = plt.subplots(figsize=(5.8, 5.3))
    ax.grid(False); ax.set_axis_off()
    y_bot, y_top, x_wall = -3.0, 1.9, -0.55
    ax.fill_between([x_wall, 0], y_bot, y_top, color=WALL, lw=0)
    xs = np.append(f[:, 0], 4.6)
    ys = np.append(f[:, 1], f[-1, 1])
    ax.fill_between(xs, y_bot, ys, color=LIQUID, lw=0)
    ax.plot([0, 0], [0, y_top], color=MUTED, lw=2.0)
    ax.plot([0, 0], [y_bot, 0], color=DARKRED, lw=4.0, solid_capstyle="butt")
    ax.plot(f[:, 0], f[:, 1], "-", color=INK, lw=1.8)
    ax.plot(f[1:, 0], f[1:, 1], "o", color=INK, ms=6)
    ax.plot(0, 0, "o", color=ORANGE, ms=11, mec=INK, mew=1.2, zorder=6)
    ax.text(0.2, 0.1, r"$\mathbf{f}_0\in\partial\mathcal{M}$", ha="left", va="bottom", fontsize=15)
    for k in (1, 2):
        ax.text(f[k, 0] + 0.06, f[k, 1] + 0.12, rf"$\mathbf{{f}}_{k}$", fontsize=14)
    ax.text(-0.28, -2.55, r"$A_{SL}$", rotation=90, ha="center", va="center", fontsize=15, color=DARKRED)
    ax.text(-0.28, 1.2, "solid", rotation=90, ha="center", va="center", fontsize=13, color=MUTED)
    ax.text(3.5, -2.5, "liquid", fontsize=14, color=INK, ha="center")
    ax.text(3.5, 1.45, "gas", fontsize=14, color=INK, ha="center")
    ax.text(2.4, f[3, 1] + 0.18, r"$A_{LG}$", fontsize=15)

    def arrow(p, d, color, lw=2.2, ls="-"):
        ax.annotate("", xy=p + d, xytext=p,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=16))

    S = 1.55
    t = np.array([np.sin(th_l), -np.cos(th_l)])
    arrow(np.zeros(2), S * t, INK, lw=2.6)
    ax.text(1.05, -1.38, r"$-\gamma_{LG}\," + _HNDA + r"_0$", fontsize=15, va="top")
    arrow(np.zeros(2), np.array([S * t[0], 0.0]), MUTED, lw=1.4, ls="--")
    ax.text(S * t[0] + 0.06, 0.06, r"$\gamma_{LG}\sin" + _TL + r"\,\mathbf{n}_w$", fontsize=13,
            color=MUTED, va="bottom")
    ax.text(S * t[0] + 0.06, -0.26, "(wall reaction)", fontsize=11, color=MUTED, va="bottom")
    arrow(np.array([0.07, 0.0]), np.array([0.0, S * t[1]]), MUTED, lw=1.4, ls="--")
    ax.text(-0.27, -0.95, r"$-\gamma_{LG}\cos" + _TL + r"\,\mathbf{m}$", rotation=90, ha="center",
            va="center", fontsize=12.5, color=INK)
    arrow(np.array([0.07, 0.0]), np.array([0.0, S * np.cos(th_c)]), ORANGE, lw=2.8)
    ax.text(0.16, S * np.cos(th_c) - 0.05, r"$\gamma_{LG}\cos\Theta_C\,\mathbf{m}$", fontsize=15,
            color=DARKORANGE, va="top")
    # angles (through the liquid, from the wall direction -m)
    tc = np.array([np.sin(th_c), -np.cos(th_c)])
    ax.plot([0, 2.3 * tc[0]], [0, 2.3 * tc[1]], ls=(0, (4, 3)), color=ORANGE, lw=1.4)
    for r, a1, lab, col in ((0.62, np.degrees(th_l), _TL, INK), (1.05, np.degrees(th_c), r"\Theta_C", DARKORANGE)):
        phi = np.radians(np.linspace(-90.0, -90.0 + a1, 40))
        ax.plot(r * np.cos(phi), r * np.sin(phi), color=col, lw=1.3)
        pm = np.radians(-90.0 + 0.55 * a1)
        ax.text((r + 0.1) * np.cos(pm) + 0.02, (r + 0.1) * np.sin(pm), rf"${lab}$", fontsize=14,
                color=col, ha="left", va="top")
    # unit-vector triad
    o = np.array([2.9, 0.55])
    arrow(o, np.array([0, 0.55]), INK, lw=1.4)
    arrow(o, np.array([0.55, 0]), INK, lw=1.4)
    ax.text(o[0] - 0.07, o[1] + 0.3, r"$\mathbf{m}$", ha="right", fontsize=14)
    ax.text(o[0] + 0.6, o[1] - 0.05, r"$\mathbf{n}_w$", va="center", fontsize=14)
    ax.set_xlim(x_wall, 4.6); ax.set_ylim(y_bot, y_top); ax.set_aspect("equal")
    fig.subplots_adjust(0, 0, 1, 1)
    _save(fig, "fig_schematic", transparent=True)


def fig_static_convergence() -> None:
    conv = json.load(open(_RESULTS / "static_verification.json"))["convergence"]
    ramp = {"theta_10": "#1a1a1a", "theta_30": "#6b6b6b", "theta_60": "#ababab"}
    fig, ax = plt.subplots(figsize=(5.9, 4.5))
    for key, col in ramp.items():
        deg = key.split("_")[1]
        a = conv[key]["2d_arc"]; c = conv[key]["3d_cap_hex"]
        ax.loglog(1 / np.array(a["n"]), a["err_rad"], "-o", color=col, lw=2, ms=7,
                  label=rf"$\Theta={deg}^\circ$, 2D arc")
        ax.loglog(1 / np.array(c["n"]), c["err_rad"], "--s", color=col, lw=2, ms=7, mfc="white",
                  label=rf"$\Theta={deg}^\circ$, 3D cap")
    x = np.array([6e-3, 0.5])
    ax.loglog(x, 1.6 * x, ":", color=LIGHTGREY, lw=1.5)
    ax.text(0.0095, 0.03, "slope 1", color=MUTED, fontsize=12, rotation=33)
    ax.set_xlabel(r"mesh size $\Delta x/R=1/n$")
    ax.set_ylabel(r"$|" + _TL + r"-\Theta|$ [rad]")
    ax.legend(loc="lower right", fontsize=10.5, ncol=1)
    fig.tight_layout()
    _save(fig, "fig_static_convergence")


def _exp_markers(ax, x, y, **kw):
    ax.plot(x, y, "o", color=INK, mfc="white", ms=6, mew=1.2, **kw)


def fig_reduced_water() -> None:
    red = json.load(open(_RESULTS / "reduced_comparison.json"))["water_R0.5mm"]
    drive = ExperimentalDrive("water", 0.5)
    style = {
        "static": dict(color=LIGHTGREY, ls=(0, (5, 3)), lw=2.2, label=r"static $\Theta_C$"),
        "kistler": dict(color=GREY, ls="-.", lw=2.2, label="Kistler (no parameter)"),
        "cox-voinov": dict(color=DARKRED, ls="--", lw=2.4,
                           label=rf"Cox-Voinov, $\ln(L/\lambda)={red['fit']['ln_L_over_lambda']:.1f}$"),
        "linear-friction": dict(color=ORANGE, ls="-", lw=3.2,
                                label=rf"linear friction, $\zeta={red['fit']['zeta']:.3f}$ Pa\,s"),
    }
    fig, (ah, at) = plt.subplots(1, 2, figsize=(12.0, 4.05))
    _exp_markers(ah, drive.t_data, drive.h_data * 100, label="experiment", zorder=5)
    _exp_markers(at, drive._t_ca, drive._ca, label=r"measured $\Theta(t)$", zorder=5)
    for name, st in style.items():
        A = red["models"][name]["A"]
        ah.plot(A["t"], np.array(A["h"]) * 100, **st)
        if name != "static":
            at.plot(A["t"], A["theta_deg"], **{k: v for k, v in st.items() if k != "label"})
    at.axhline(drive.theta_s_deg, **{k: v for k, v in style["static"].items() if k != "label"})
    for ax in (ah, at):
        ax.set_xscale("log"); ax.set_xlabel(r"$t$ [s]")
        ax.set_xlim(2.8e-3, 0.33)
    ah.set_ylabel(r"$h$ [cm]"); at.set_ylabel(r"$\Theta_d$ [$^\circ$]")
    ah.set_title(r"column height $h(t)$ (fit target)", loc="left")
    at.set_title(r"dynamic angle $\Theta_d(t)$ (prediction)", loc="left")
    ah.legend(loc="upper left", fontsize=11.5)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_reduced_water")


def fig_levelC() -> None:
    c2 = _load("meniscus_2d_water_R0.5mm_linear-friction_n24")
    c3 = _load("meniscus_3d_water_R0.5mm_linear-friction_n8")
    drive = ExperimentalDrive("water", 0.5)
    fig, (ah, at) = plt.subplots(2, 1, figsize=(7.4, 5.5), sharex=True)
    _exp_markers(ah, drive.t_data, drive.h_data * 100, label="experiment", zorder=5)
    _exp_markers(at, drive._t_ca, drive._ca, zorder=5)
    B = c2["B"]
    ah.plot(B["t"], np.array(B["h"]) * 100, ":", color=INK, lw=2.2, label="spherical-cap model (converged limit)")
    at.plot(B["t"], B["theta_deg"], ":", color=INK, lw=2.2)
    for r, ls, lab in ((c2, "-", r"DDG thin film, 2D slit, $n=24$"), (c3, "-.", r"DDG thin film, 3D tube, 8 rings")):
        H = r["history"]
        ah.plot(H["t"], np.array(H["h"]) * 100, ls, color=ORANGE, lw=2.6, label=lab)
        at.plot(H["t"], np.degrees(H["theta_geom"]), ls, color=ORANGE, lw=2.6)
    ah.set_ylabel(r"$h$ [cm]")
    at.set_ylabel(r"$" + _TL + r"$ [$^\circ$]")
    at.set_xscale("log"); at.set_xlabel(r"$t$ [s]"); at.set_xlim(2.8e-3, 0.33)
    ah.legend(loc="upper left", fontsize=11.5)
    fig.tight_layout(h_pad=0.8)
    _save(fig, "fig_levelC")


def fig_levelC_convergence() -> None:
    s = json.load(open(_RESULTS / "meniscus_summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.3))
    for ax, key, ylab in ((axes[0], "l2_h_vs_B", r"$\|h_{\mathrm{DDG}}-h_{\mathrm{cap}}\|_2$"),
                          (axes[1], "l2_theta_vs_B", r"$\|" + _TL + r"-\Theta_{\mathrm{cap}}\|_2$")):
        for cv, ls, mk, lab in (("convergence_2d", "-", "o", "2D slit"), ("convergence_3d", "-.", "s", "3D tube")):
            d = s[cv]
            x = np.array(d["h_mesh"]) * 1e6
            y = np.array(d[key])
            ax.loglog(x, y, ls, marker=mk, color=ORANGE, lw=2.4, ms=7, mfc="white" if mk == "s" else ORANGE,
                      label=lab)
        xr = np.array([6.0, 170.0])
        ax.loglog(xr, y[-1] * xr / x[-1] * 0.8, ":", color=LIGHTGREY, lw=1.5)
        ax.set_xlabel(r"mesh size $\Delta x$ [$\mu$m]")
        ax.set_title(ylab, loc="left")
        ax.set_xlim(5, 450)
    axes[0].set_ylim(1e-3, 1e-1)                  # three labelled decades
    axes[0].text(55, 0.0062, "slope 1", color=MUTED, fontsize=12, rotation=35)
    axes[0].legend(loc="lower right", fontsize=12)
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_levelC_convergence")


def _cap_surface(ax, P, faces, R, contact=None, alpha=0.95):
    z = P[:, 2]
    zc = z[faces].mean(axis=1)
    norm = (zc - z.min()) / max(np.ptp(z), 1e-30)
    ax.plot_trisurf(P[:, 0] * 1e3, P[:, 1] * 1e3, P[:, 2] * 1e3, triangles=faces,
                    color=ORANGE, linewidth=0.35, edgecolor="#ffffff", alpha=alpha, shade=True)
    coll = ax.collections[-1]
    coll.set_facecolors(IWT_CMAP(norm))
    if contact is not None:
        ax.plot(P[contact, 0] * 1e3, P[contact, 1] * 1e3, P[contact, 2] * 1e3, "o", color=INK, ms=3.0)


def fig_hero() -> None:
    z = np.load(_RESULTS / "meniscus_3d_water_R0.5mm_linear-friction_n6_video_snapshots.npz")
    P, faces, contact = z["P"][25], z["faces"], z["contact"]
    R = 0.5
    fig = plt.figure(figsize=(5.6, 5.6))
    ax = fig.add_subplot(projection="3d")
    ax.set_axis_off()
    zc = P[:, 2].mean() * 1e3
    phi = np.linspace(0, 2 * np.pi, 120)
    for zz in np.linspace(zc - 0.7, zc + 0.3, 5):
        ax.plot(R * np.cos(phi), R * np.sin(phi), zz, color="#9a9a9a", lw=0.7, alpha=0.7)
    for p in np.linspace(0, 2 * np.pi, 13)[:-1]:
        ax.plot([R * np.cos(p)] * 2, [R * np.sin(p)] * 2, [zc - 0.7, zc + 0.3], color="#9a9a9a", lw=0.5, alpha=0.5)
    _cap_surface(ax, P, faces, R, contact)
    ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55); ax.set_zlim(zc - 0.75, zc + 0.35)
    ax.set_box_aspect((1, 1, 1.0))
    ax.view_init(elev=24, azim=-58)
    fig.subplots_adjust(-0.12, -0.12, 1.12, 1.12)
    _save(fig, "fig_hero", dpi=220, transparent=True)


# ---------------------------------------------------------------------------
# videos (DDG thin-film model), 1152 x 648 px, H.264 / yuv420p
# ---------------------------------------------------------------------------
_VID_FIGSIZE, _VID_DPI, _FPS = (7.2, 4.05), 160, 20


def _height_panel(ax, drive, Ht, Hh, title):
    _exp_markers(ax, drive.t_data, drive.h_data * 100, label="experiment", zorder=5)
    ax.plot(Ht, Hh * 100, "-", color=ORANGE, lw=1.5, alpha=0.3)
    (line,) = ax.plot([], [], "-", color=ORANGE, lw=2.6, label="DDG thin film")
    (dot,) = ax.plot([], [], "o", color=DARKRED, ms=9, mec=INK, zorder=6)
    ax.set_xscale("log"); ax.set_xlim(Ht[0] * 0.9, Ht[-1] * 1.1)
    ax.set_xlabel(r"$t$ [s]"); ax.set_ylabel(r"$h$ [cm]")
    ax.set_title(title, loc="left", fontsize=13)
    ax.legend(loc="lower right", fontsize=11)
    return line, dot


def _readout(t, th, th_exp):
    return (rf"$t={t * 1e3:.1f}$ ms" "\n" rf"${_TL}={th:.1f}^\circ$" "\n"
            rf"$\Theta_{{\exp}}={th_exp:.1f}^\circ$")


def _write(anim, fig, stem):
    path = _MEDIA / f"{stem}.mp4"
    writer = animation.FFMpegWriter(fps=_FPS, codec="h264",
                                    extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    anim.save(path, writer=writer, dpi=_VID_DPI)
    print(f"  -> media/{path.name}")


def video(dim: int) -> None:
    stem = f"meniscus_{dim}d_water_R0.5mm_linear-friction_n{24 if dim == 2 else 6}_video"
    r = _load(stem)
    z = np.load(_RESULTS / f"{stem}_snapshots.npz")
    T, P, contact = z["t"], z["P"], z["contact"]
    drive = ExperimentalDrive("water", 0.5)
    R = drive.R * 1e3
    H = r["history"]
    Ht, Hh, Th = np.array(H["t"]), np.array(H["h"]), np.degrees(H["theta_geom"])
    fig = plt.figure(figsize=_VID_FIGSIZE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.28,
                          left=0.1, right=0.98, bottom=0.14, top=0.9)
    ax_h = fig.add_subplot(gs[1])
    line, dot = _height_panel(ax_h, drive, Ht, Hh, r"water, $R=0.5$ mm, linear friction")
    txt = ax_h.text(0.03, 0.97, "", transform=ax_h.transAxes, va="top", fontsize=12.5)
    if dim == 2:
        ax_m = fig.add_subplot(gs[0])
        chain = z["chain"]
    else:
        ax_m = fig.add_subplot(gs[0], projection="3d")
        faces = z["faces"]

    def draw(k):
        Pk, t = P[k], T[k]
        ax_m.cla()
        if dim == 2:
            x, y = Pk[chain, 0] * 1e3, Pk[chain, 1] * 1e3
            ymin = y.min() - 0.9 * R
            ax_m.fill_between(x, ymin, y, color=LIQUID, lw=0)
            ax_m.plot(x, y, "-o", color=INK, lw=1.4, ms=3.2)
            ax_m.plot(x[[0, -1]], y[[0, -1]], "o", color=ORANGE, ms=8, mec=INK, zorder=6)
            for xw in (x[0], x[-1]):
                ax_m.axvline(xw, color=GREY, lw=3)
            ax_m.set_xlim(-0.36 * R * 2, 0.36 * R * 2)
            ax_m.set_ylim(ymin, ymin + 1.45 * R)
            ax_m.set_aspect("equal", adjustable="box")
            ax_m.set_xlabel(r"$x$ [mm]"); ax_m.set_ylabel(r"$z$ [mm]")
            ax_m.grid(False)
            ax_m.set_title(r"2D slit, chain $\mathcal{M}$", loc="left", fontsize=13)
        else:
            ax_m.set_axis_off()
            _cap_surface(ax_m, Pk, faces, R / 1e3, contact)
            zc = Pk[:, 2].mean() * 1e3
            phi = np.linspace(0, 2 * np.pi, 90)
            ax_m.plot(R * np.cos(phi), R * np.sin(phi), zc + 0.35, color=MUTED, lw=0.8)
            ax_m.set_xlim(-0.52, 0.52); ax_m.set_ylim(-0.52, 0.52); ax_m.set_zlim(zc - 0.45, zc + 0.35)
            ax_m.set_box_aspect((1, 1, 0.8), zoom=1.45)
            ax_m.view_init(elev=22, azim=-60)
            ax_m.set_title(r"3D tube, triangulated $\mathcal{M}$", loc="left", fontsize=13, y=1.0)
        kh = min(max(int(np.searchsorted(Ht, t)), 1), len(Ht))
        line.set_data(Ht[:kh], Hh[:kh] * 100)
        dot.set_data([Ht[kh - 1]], [Hh[kh - 1] * 100])
        txt.set_text(_readout(t, Th[kh - 1], float(drive.theta_exp_deg(t))))
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(T), interval=1000 / _FPS, blit=False)
    _write(anim, fig, f"video_levelC_{dim}d")
    draw(int(0.35 * len(T)))
    _save(fig, f"poster_levelC_{dim}d", dpi=_VID_DPI)


def main(videos: bool = True) -> None:
    _MEDIA.mkdir(exist_ok=True)
    render_equations()
    fig_schematic()
    fig_static_convergence()
    fig_reduced_water()
    fig_levelC()
    fig_levelC_convergence()
    fig_hero()
    if videos:
        video(2)
        video(3)
    man = _MEDIA / "manifest.json"
    old = json.load(open(man)) if man.exists() else {}
    old.update(_MANIFEST)
    with open(man, "w") as f:
        json.dump(old, f, indent=1)
    print(f"  -> media/manifest.json ({len(old)} entries)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    main(videos=not ap.parse_args().no_video)
