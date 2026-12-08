#!/usr/bin/env python3
"""Equations and figures for the second deck: the mesh-independent contact line.

Sequel to ``make_deck_media.py`` (deck 1), whose house style (matplotlib
rcParams, IWT palette, LaTeX equation rendering) is imported unchanged.
Post-processes saved results only (``results/mesh_independence_*.json``,
``self_comparison_*.json`` and their ``*_rise_n*.npz`` snapshots,
``three_interface_fit.json``, ``lit_comparison.json`` and the four
full-driver runs in ``../capillary_rise/results``); nothing is re-simulated.

Notation follows deck 1: Theta_C, Theta_Local, gamma_LG, vertex positions
f_i, HNdA_i.  The wall-parallel contact-line force per unit length (``f`` in
THEORY.md) is written F_i here because f_i is a vertex position in deck 1;
the contact-line speed is u_cl (``U`` in THEORY.md).

Outputs go to ``presentation/media2/`` together with ``manifest.json``
(image sizes in inches at their native font size, read by ``build_deck2.py``).

Usage:  python cases_dynamic/capillary_rise_energy_grad/presentation/make_deck2_media.py [--no-video]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
from PIL import Image  # noqa: E402

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import make_deck_media as m1  # noqa: E402  (deck-1 house style; no side effects at import)

_CASE = _HERE.parent
_RESULTS = _CASE / "results"
_DRIVER = _CASE.parent / "capillary_rise" / "results"
_MEDIA = _HERE / "media2"

INK, MUTED, GRID = m1.INK, m1.MUTED, m1.GRID
ORANGE, DARKRED, GREY, LIGHTGREY = m1.ORANGE, m1.DARKRED, m1.GREY, m1.LIGHTGREY
DARKORANGE, LIQUID, WALL = m1.DARKORANGE, m1.LIQUID, m1.WALL
_TL, _HNDA = m1._TL, m1._HNDA

# the two definitions of the force on a contact vertex, same encoding in every figure
OLD = dict(color=GREY, ls="--", lw=2.2, ms=7, mfc="white")
NEW = dict(color=ORANGE, ls="-", lw=2.6, ms=7)
LAB_OLD = r"$U_h$ force (deck 1)"
LAB_NEW = r"constrained force, $U_h-\Delta p\,V_h$"

_MANIFEST: dict[str, dict[str, float]] = {}


def _register(name: str, path: Path, dpi: float) -> None:
    w, h = Image.open(path).size
    _MANIFEST[name] = {"w": w / dpi, "h": h / dpi, "file": path.name}


def _save(fig: plt.Figure, name: str, dpi: int = 250, transparent: bool = False) -> None:
    path = _MEDIA / f"{name}.png"
    fig.savefig(path, dpi=dpi, transparent=transparent)
    plt.close(fig)
    _register(name, path, dpi)
    print(f"  -> media2/{path.name}")


def _load(stem: str) -> dict:
    with open(_RESULTS / f"{stem}.json") as f:
        return json.load(f)


def _guide(ax, x0: float, x1: float, y0: float, slope: float, label: str, below: bool = True) -> None:
    """Dotted slope guide through (x0, y0), labelled parallel to it.  Call after the axis
    limits and the figure layout are final (the label angle is measured on screen)."""
    x = np.array([x0, x1])
    y = y0 * (x / x0) ** slope
    ax.plot(x, y, ":", color=LIGHTGREY, lw=1.5)          # axes are already log-log
    p = ax.transData.transform(np.column_stack([x, y]))
    rot = np.degrees(np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
    ax.annotate(label, xy=(np.sqrt(x0 * x1), np.sqrt(y[0] * y[1])), xytext=(0, -5 if below else 5),
                textcoords="offset points", color=MUTED, fontsize=11.5, ha="center",
                va="top" if below else "bottom", rotation=rot, rotation_mode="anchor")


def _plain_log_x(ax, ticks: list[float]) -> None:
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------------------
# equations
# ---------------------------------------------------------------------------
_FY = r"F_i^{\mathrm{Young}}"
EQUATIONS: dict[str, tuple[str, float]] = {
    "title": (r"$F_i=" + _FY + r"+\dfrac{\Delta p}{\ell_i}\,\dfrac{\partial V_h}{\partial\mathbf{f}_i}"
              r"\cdot\mathbf{m}_i$", 21),
    "old": (r"$" + _FY + r"=-\dfrac{1}{\ell_i}\dfrac{\partial U_h}{\partial\mathbf{f}_i}\cdot\mathbf{m}_i"
            r"=\gamma_{LG}\big(\cos\Theta_C-\cos" + _TL + r"{}_{,i}\big)$", 17),
    "Lh": (r"$L_h(\mathbf{f})=U_h(\mathbf{f})-\Delta p\,V_h(\mathbf{f})$", 20),
    "interior": (r"$-\gamma_{LG}\," + _HNDA + r"_i+\Delta p\,\dfrac{\partial V_h}{\partial\mathbf{f}_i}=\mathbf{0}$", 17),
    "contact": (r"$F_i=\dfrac{1}{\ell_i}\Big(-\dfrac{\partial U_h}{\partial\mathbf{f}_i}"
                r"+\Delta p\,\dfrac{\partial V_h}{\partial\mathbf{f}_i}\Big)\cdot\mathbf{m}_i"
                r"=" + _FY + r"+\dfrac{\Delta p}{\ell_i}\,\dfrac{\partial V_h}{\partial\mathbf{f}_i}\cdot\mathbf{m}_i$", 19),
    "half": (r"$\dfrac{\partial V_h}{\partial\mathbf{f}_i}\cdot\mathbf{m}_i=\dfrac{\Delta x}{2}$", 17),
    "global": (r"$\displaystyle\sum_{c}F_c\,\ell_c=\Delta p\,A_{cs}+(\gamma_{SV}-\gamma_{SL})\,P_h,"
               r"\qquad P_h=\sum_c\ell_c$", 21),
    "global_s": (r"$\displaystyle\sum_{c}F_c\,\ell_c=\Delta p\,A_{cs}+(\gamma_{SV}-\gamma_{SL})\,P_h$", 15),
    "transl": (r"$\displaystyle\sum_i" + _HNDA + r"_i=\mathbf{0}$", 17),
    "volsum": (r"$\displaystyle\sum_i\dfrac{\partial V_h}{\partial\mathbf{f}_i}\cdot\mathbf{e}_{up}=A_{cs}$", 17),
    "Rw": (r"$R_w=\dfrac{2\pi R}{\sum_k\sin\Delta\varphi_k}\;\;\Longrightarrow\;\;\dfrac{P_h}{A_{cs}}=\dfrac{2}{R}$", 16),
    "heq": (r"$h_{eq}=\dfrac{V_h}{A_{cs}}=\dfrac{(\gamma_{SV}-\gamma_{SL})\,P_h}{\rho g\,A_{cs}}$", 18),
    "jurin": (r"$-\Delta p=(\gamma_{SV}-\gamma_{SL})\,\dfrac{P_h}{A_{cs}}$", 19),
    "moving": (r"$-\Delta p=\dfrac{(\gamma_{SV}-\gamma_{SL})\,P_h-\sum_cF_c(u_{cl,c})\,\ell_c}{A_{cs}}$", 17),
    "thetaF": (r"$\Theta_F:=\arccos\!\big(\cos\Theta_C-F_i/\gamma_{LG}\big)$", 17),
    "rates": (r"$\dfrac{\dot A_{SL}}{\ell}=+u_{cl},\qquad\dfrac{\dot A_{SV}}{\ell}=-u_{cl},\qquad"
              r"\dfrac{\dot A_{LG}}{\ell}=c\,u_{cl}$", 18),
    "gdyn": (r"$\gamma_k^{\mathrm{dyn}}=\gamma_k+\zeta_k\,\dfrac{\dot A_k}{\ell},\qquad k\in\{SL,\,SV,\,LG\}$", 18),
    "law": (r"$F=\big(\zeta_{SL}+\zeta_{SV}+\zeta_{LG}\,c^2\big)\,u_{cl},\qquad "
            r"c=\dfrac{(\gamma_{SV}-\gamma_{SL})-F}{\gamma_{LG}}$", 20),
    "rayleigh": (r"$\Phi_R=\dfrac{\ell}{2}\displaystyle\sum_k\zeta_k\Big(\dfrac{\dot A_k}{\ell}\Big)^{2},\qquad"
                 r"\dfrac{\partial\Phi_R}{\partial u_{cl}}=F\,\ell$", 16),
    "wedge": (r"$\zeta_{LG}=3\mu\ln(L/\lambda),\qquad c^2\;\to\;\dfrac{c}{\sqrt{1-c^2}}$", 16),
}


def render_equations() -> None:
    for name, (tex, fs) in EQUATIONS.items():
        fig = plt.figure(figsize=(0.2, 0.2))
        fig.text(0, 0, tex, fontsize=fs, color=INK)
        path = _MEDIA / f"eq_{name}.png"
        fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        _register(f"eq_{name}", path, 300)
    print(f"  -> {len(EQUATIONS)} equations")


# ---------------------------------------------------------------------------
# schematics
# ---------------------------------------------------------------------------
def _arrow(ax, p, d, color, lw=2.2, ls="-", ms=16):
    p, d = np.asarray(p, float), np.asarray(d, float)
    ax.annotate("", xy=p + d, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=ms))


def _arc_chain(theta_deg: float, a: float = 2.0, n_half: int = 2):
    """Vertices of a chain inscribed in the circular meniscus of a slit of half width ``a``
    whose tangent meets the wall (x = 0) at ``theta_deg``; contact vertex at the origin."""
    th = np.radians(theta_deg)
    r = a / np.cos(th)
    yc = r * np.sin(th)
    x = np.linspace(0.0, a, n_half + 1)
    arc = lambda xx: yc - np.sqrt(r * r - (a - xx) ** 2)  # noqa: E731
    return np.column_stack([x, arc(x)]), arc


def fig_chord(load: bool) -> None:
    """End segment of a 4-segment chain: chord against the tangent at the wall; with
    ``load`` the pressure jump on the contact vertex's half segment is added.  The angles
    are those of the 4-segment run at the end of the window (chord 49.8, tangent 34.1 deg):
    the vertices of that run lie on the arc of the force-equivalent angle."""
    d = _load("mesh_independence_2d_water_linear-friction")["variants"]["constrained"]["runs"][0]
    th_t, th_c = d["theta_force_deg"][-1], d["theta_geom_deg"][-1]
    f, arc = _arc_chain(th_t)
    fig, ax = plt.subplots(figsize=(5.9, 5.3))
    ax.grid(False); ax.set_axis_off()
    y_bot, y_top, x_wall, x_max = -2.75, 1.75, -0.5, 3.05
    xs = np.linspace(0, x_max, 200)
    chain_x, chain_y = np.append(f[:, 0], x_max), np.append(f[:, 1], arc(x_max))
    ax.fill_between([x_wall, 0], y_bot, y_top, color=WALL, lw=0)
    ax.fill_between(chain_x, y_bot, chain_y, color=LIQUID, lw=0)
    ax.plot([0, 0], [y_bot, y_top], color=MUTED, lw=2.0)
    ax.plot(xs, arc(xs), ls=(0, (1, 2)), color=MUTED, lw=1.6)            # the curved meniscus
    ax.plot(chain_x, chain_y, "-", color=INK, lw=1.9)
    ax.plot(f[1:, 0], f[1:, 1], "o", color=INK, ms=6)
    t_tan = np.array([np.sin(np.radians(th_t)), -np.cos(np.radians(th_t))])
    t_ch = (f[1] - f[0]) / np.linalg.norm(f[1] - f[0])
    mid = 0.5 * (f[0] + f[1])
    # wedge between tangent and chord, the tangent, the two angle arcs
    phi = np.radians(np.linspace(-90 + th_t, -90 + th_c, 30))
    rw = 1.25
    ax.fill(np.append(0, rw * np.cos(phi)), np.append(0, rw * np.sin(phi)), color=ORANGE, alpha=0.28, lw=0)
    Lt = 2.3
    ax.plot([0, Lt * t_tan[0]], [0, Lt * t_tan[1]], ls=(0, (4, 3)), color=ORANGE, lw=1.8)
    for r_, a1, col in ((0.62, th_t, DARKORANGE), (0.95, th_c, INK)):
        ph = np.radians(np.linspace(-90.0, -90.0 + a1, 40))
        ax.plot(r_ * np.cos(ph), r_ * np.sin(ph), color=col, lw=1.3)
    ax.plot(0, 0, "o", color=ORANGE, ms=11, mec=INK, mew=1.2, zorder=6)
    ax.text(-0.1, 0.12, r"$\mathbf{f}_0$", ha="right", va="bottom", fontsize=15)
    ax.text(f[1, 0] + 0.04, f[1, 1] + 0.16, r"$\mathbf{f}_1$", fontsize=14)
    ax.text(f[2, 0] - 0.05, f[2, 1] + 0.16, r"$\mathbf{f}_2$", fontsize=14)
    ax.text(-0.25, 1.15, "solid", rotation=90, ha="center", va="center", fontsize=13, color=MUTED)
    ax.text(0.5, -2.45, "liquid", fontsize=14, ha="center")
    ax.text(2.45, 1.3, "gas", fontsize=14, ha="center")
    if not load:
        ax.text(Lt * t_tan[0] + 0.1, Lt * t_tan[1] - 0.02, rf"tangent at the wall, ${th_t:.1f}^\circ$",
                color=DARKORANGE, fontsize=12.5, ha="left", va="center")
        ax.annotate(rf"chord (end segment), ${_TL}={th_c:.1f}^\circ$", xy=mid + 0.02, xytext=(0.55, 0.5),
                    fontsize=12.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9), ha="left")
        pm = np.radians(-90 + 0.5 * (th_t + th_c))
        ax.annotate("half the turning angle\nof the end segment", xy=(1.1 * np.cos(pm), 1.1 * np.sin(pm)),
                    xytext=(1.45, -1.3), fontsize=12.5, color=DARKORANGE, ha="left", va="top",
                    arrowprops=dict(arrowstyle="-", color=DARKORANGE, lw=0.9), linespacing=1.15)
        ax.text(2.55, arc(2.55) + 0.2, "meniscus", color=MUTED, fontsize=12, rotation=11, ha="center")
    else:
        nrm = np.array([-t_ch[1], t_ch[0]])                       # towards the gas
        ax.plot([0, mid[0]], [0, mid[1]], "-", color=ORANGE, lw=6.5, solid_capstyle="butt", zorder=4)
        ax.plot(*mid, "|", color=INK, ms=13, mew=1.4, zorder=5)
        ax.plot(*(0.5 * (f[1] + f[2])), "|", color=INK, ms=13, mew=1.4, zorder=5)
        for s in (0.14, 0.38, 0.62, 0.86):
            _arrow(ax, s * mid + 0.56 * nrm, -0.44 * nrm, DARKRED, lw=1.7, ms=12)
        ax.text(*(0.86 * mid + 0.6 * nrm + np.array([0.06, 0.0])), r"$\Delta p$", color=DARKRED, fontsize=15,
                ha="left", va="bottom")
        yd = 0.78
        for x_ in (0.0, mid[0]):
            ax.plot([x_, x_], [yd - 0.1, yd + 0.1], color=INK, lw=1.0)
        ax.annotate("", xy=(mid[0], yd), xytext=(0, yd),
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=10))
        ax.text(0.5 * mid[0], yd + 0.14, r"$\Delta x/2$", ha="center", va="bottom", fontsize=13.5)
        _arrow(ax, (-0.02, 0.0), (0.0, -0.85), DARKRED, lw=2.6)
        ax.text(-0.26, -0.5, r"$\Delta p\,\Delta x/2$", rotation=90, ha="center", va="center", fontsize=13,
                color=DARKRED)
        ax.annotate("share of the contact vertex", xy=0.8 * mid + 0.03 * nrm, xytext=(1.2, -0.3), fontsize=12.5,
                    color=DARKORANGE, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=DARKORANGE, lw=0.9))
        ax.text(Lt * t_tan[0] + 0.1, Lt * t_tan[1] - 0.02, "tangent at the wall", color=DARKORANGE, fontsize=12.5,
                ha="left", va="center")
        o = np.array([2.45, 0.2])
        _arrow(ax, o, (0, 0.5), INK, lw=1.4)
        ax.text(o[0] + 0.1, o[1] + 0.3, r"$\mathbf{m}$", ha="left", fontsize=14)
    ax.set_xlim(x_wall, x_max); ax.set_ylim(y_bot, y_top); ax.set_aspect("equal")
    fig.subplots_adjust(0, 0, 1, 1)
    _save(fig, "fig_load" if load else "fig_chord", transparent=True)


def fig_perimeter() -> None:
    """The column sees the mesh only through P_h / A_cs: 2D slit and 3D tube, top view.  In the
    tube the boundary vertices sit on R_w = 2 pi R / sum_k sin(dphi_k), not on the tube radius."""
    fig, (a2, a3) = plt.subplots(1, 2, figsize=(5.6, 3.0))
    for ax in (a2, a3):
        ax.grid(False); ax.set_axis_off(); ax.set_aspect("equal")
    a2.fill_between([-1, 1], -0.9, 0.9, color=LIQUID, lw=0)
    for x in (-1, 1):
        a2.fill_between([x - 0.14 * (x < 0), x + 0.14 * (x > 0)], -0.9, 0.9, color=WALL, lw=0)
        a2.plot([x, x], [-0.9, 0.9], color=ORANGE, lw=3.2)
    a2.text(0, 0, r"$A_{cs}$", ha="center", va="center", fontsize=15)
    a2.text(0.9, 0.55, r"$P_h$", ha="right", va="center", fontsize=15, color=DARKORANGE)
    a2.set_xlim(-1.3, 1.3); a2.set_ylim(-1.55, 1.25)
    a2.text(0, -1.05, "2D slit: exact", ha="center", va="top", fontsize=13)
    n = 8
    ph = np.linspace(0, 2 * np.pi, 200)
    pv = np.linspace(0, 2 * np.pi, n + 1) + 0.3
    r_w = 2 * np.pi / (n * np.sin(2 * np.pi / n))                  # perimeter-consistent radius, R = 1
    a3.fill(r_w * np.cos(pv), r_w * np.sin(pv), color=LIQUID, lw=0)
    a3.plot(np.cos(ph), np.sin(ph), color=MUTED, lw=1.3)                                  # tube radius R
    a3.plot(np.cos(pv), np.sin(pv), ls=(0, (3, 2)), color=GREY, lw=1.3)                   # inscribed polygon
    a3.plot(r_w * np.cos(pv), r_w * np.sin(pv), "-o", color=ORANGE, lw=2.6, ms=4.5, mfc=INK, mec=INK)
    a3.text(0, 0, r"$A_{cs}$", ha="center", va="center", fontsize=15)
    a3.text(0.42, 0.45, r"$P_h$", ha="center", va="center", fontsize=15, color=DARKORANGE)
    a3.set_xlim(-1.3, 1.3); a3.set_ylim(-1.75, 1.25)
    a3.text(0, -1.22, r"3D tube: exact with vertices on $R_w$", ha="center", va="top", fontsize=13)
    a3.text(0, -1.5, r"(dashed: on $R$, second order)", ha="center", va="top", fontsize=10.5, color=MUTED)
    fig.subplots_adjust(0.0, 0.0, 1.0, 1.0, wspace=0.02)
    _save(fig, "fig_perimeter", transparent=True)


def fig_three_schematic() -> None:
    """Contact vertex moving along the wall: the three interfaces and their area rates."""
    th = np.radians(48.0)
    seg = 1.25
    ang = np.radians([48.0, 66.0, 80.0, 88.0])
    f = [np.zeros(2)]
    for a in ang:
        f.append(f[-1] + seg * np.array([np.sin(a), -np.cos(a)]))
    f = np.array(f)
    du = 0.62                                                       # displayed displacement u_cl dt
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    ax.grid(False); ax.set_axis_off()
    y_bot, y_top, x_wall, x_max = -2.9, 2.2, -0.55, 5.0
    ax.fill_between([x_wall, 0], y_bot, y_top, color=WALL, lw=0)
    ax.fill_between(np.append(f[:, 0], x_max), y_bot, np.append(f[:, 1], f[-1, 1]), color=LIQUID, lw=0)
    ax.plot([0, 0], [0, y_top], color=GREY, lw=4.5, solid_capstyle="butt")            # solid-vapour
    ax.plot([0, 0], [y_bot, 0], color=DARKRED, lw=4.5, solid_capstyle="butt")         # solid-liquid
    ax.plot(np.append(f[:, 0], x_max), np.append(f[:, 1], f[-1, 1]), "-", color=ORANGE, lw=3.0)  # liquid-gas
    ax.plot(f[1:, 0], f[1:, 1], "o", color=INK, ms=5.5, zorder=5)
    # displaced end segment
    ax.plot([0, f[1, 0]], [du, f[1, 1]], ls=(0, (4, 3)), color=ORANGE, lw=1.8)
    ax.plot([0.0, 0.0], [0, du], color=DARKRED, lw=4.5, solid_capstyle="butt")
    ax.plot(0, du, "o", color="white", ms=10, mec=INK, mew=1.1, zorder=6)
    ax.plot(0, 0, "o", color=ORANGE, ms=11, mec=INK, mew=1.2, zorder=7)
    _arrow(ax, (-0.3, 0.0), (0.0, du), INK, lw=2.0, ms=14)
    ax.text(-0.38, du + 0.12, r"$u_{cl}\,\mathbf{m}$", ha="center", va="bottom", fontsize=14)
    # unit liquid-gas tension and its wall-parallel component c
    t = np.array([np.sin(th), -np.cos(th)])
    L = 1.9
    _arrow(ax, (0, 0), L * t, INK, lw=2.2)
    ax.plot([L * t[0], 0.0], [L * t[1], L * t[1]], ls=(0, (2, 2)), color=MUTED, lw=1.0)
    ax.annotate("", xy=(0.12, L * t[1]), xytext=(0.12, 0),
                arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(0.2, 0.5 * L * t[1], r"$c$", ha="left", va="center", fontsize=15)
    ax.text(0.3, L * t[1] - 0.12, "unit liquid-gas tension", fontsize=11.5, color=MUTED, ha="left", va="top")
    # labels of the three interfaces
    ax.text(0.22, 1.72, r"$\mathbf{SV}$:\quad$\dot A_{SV}/\ell=-u_{cl}$,\quad$\zeta_{SV}$", color=GREY, fontsize=14,
            ha="left", va="center")
    ax.text(0.22, -2.55, r"$\mathbf{SL}$:\quad$\dot A_{SL}/\ell=+u_{cl}$,\quad$\zeta_{SL}$", color=DARKRED,
            fontsize=14, ha="left", va="center")
    ax.text(2.3, f[2, 1] + 0.42, r"$\mathbf{LG}$:\quad$\dot A_{LG}/\ell=c\,u_{cl}$,\quad$\zeta_{LG}$",
            color=DARKORANGE, fontsize=14, ha="left", va="center")
    ax.text(-0.3, -1.9, "solid", rotation=90, ha="center", va="center", fontsize=13, color=MUTED)
    ax.text(4.0, -2.0, "liquid", fontsize=14, ha="center")
    ax.text(4.0, 0.75, "gas", fontsize=14, ha="center")
    ax.set_xlim(x_wall - 0.25, x_max); ax.set_ylim(y_bot, y_top); ax.set_aspect("equal")
    fig.subplots_adjust(0, 0, 1, 1)
    _save(fig, "fig_three_schematic", transparent=True)


# ---------------------------------------------------------------------------
# mesh independence
# ---------------------------------------------------------------------------
def _runs(d: dict, var: str):
    r = d["variants"][var]["runs"]
    return np.array([x["h_mesh"] for x in r]) * 1e6, r


def fig_mesh_2d() -> None:
    w = _load("mesh_independence_2d_water_linear-friction")
    g = _load("mesh_independence_2d_glycerol_linear-friction")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.9, 4.3))
    for d, mk in ((w, "o"), (g, "^")):
        for var, st in (("energy", OLD), ("constrained", NEW)):
            x, r = _runs(d, var)
            a1.loglog(x, [abs(q["err_h_end_vs_B"]) for q in r], marker=mk, **st)
            a2.loglog(x[:-1], [abs(q["self_err_h_end"]) for q in r[:-1]], marker=mk, **st)
    a1.set_ylim(3e-5, 3e-1)
    a2.set_ylim(5e-9, 3e-1)
    a1.set_title(r"against the spherical-cap model", loc="left")
    a2.set_title(r"against the finest mesh", loc="left")
    a1.set_ylabel(r"$|h_{\mathrm{end}}/h_{\mathrm{ref}}-1|$")
    for ax in (a1, a2):
        ax.set_xlabel(r"mesh size $\Delta x$ [$\mu$m]")
        ax.set_xlim(9, 200)
        _plain_log_x(ax, [10, 20, 50, 100, 200])
    handles = [Line2D([], [], marker="o", **OLD, label="water, " + LAB_OLD),
               Line2D([], [], marker="^", **OLD, label="glycerol, " + LAB_OLD),
               Line2D([], [], marker="o", **NEW, label="water, constrained force"),
               Line2D([], [], marker="^", **NEW, label="glycerol, constrained force")]
    a2.legend(handles=handles, loc="lower right", fontsize=10, handlelength=2.6, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.5)
    _guide(a1, 14, 110, 2.6e-3, 1.0, "slope 1")
    _guide(a2, 14, 110, 6.0e-4, 1.0, "slope 1")
    _guide(a2, 30, 140, 7.5e-6, 2.0, "slope 2")
    _save(fig, "fig_mesh_2d")


FIRST = dict(color=DARKRED, ls="-.", lw=2.0, ms=6.5, mfc="white")     # constrained force, first version
LAB_FIRST = "constrained force, first version"


def fig_mesh_3d() -> None:
    """3D tube: U_h force, the first version of the constrained force (boundary on the tube
    radius, contact vertices moved along the normal of the discrete contact line) and the
    constrained force with the two further choices (current defaults)."""
    d = _load("mesh_independence_3d_water_linear-friction")
    d0 = _load("mesh_independence_3d_water_linear-friction_inscribed_normal")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.9, 4.3))
    for dd, var, st, mk, lab in ((d, "energy", OLD, "o", LAB_OLD),
                                 (d0, "constrained", FIRST, "D", LAB_FIRST),
                                 (d, "constrained", NEW, "o", "constrained force, axial, $R_w$")):
        x, r = _runs(dd, var)
        a1.loglog(x, [abs(q["err_h_end_vs_B"]) for q in r], marker=mk, label=lab, **st)
        a2.loglog(x[:-1], [abs(q["self_err_h_end"]) for q in r[:-1]], marker=mk, **st)
    for ax in (a1, a2):
        ax.set_xlim(55, 190)
        _plain_log_x(ax, [60, 80, 100, 130, 170])
        ax.set_xlabel(r"mesh size $\Delta x$ [$\mu$m]")
    a1.set_ylim(3e-5, 3e-1); a2.set_ylim(3e-6, 3e-1)
    a1.set_ylabel(r"$|h_{\mathrm{end}}/h_{\mathrm{ref}}-1|$")
    a1.set_title("against the spherical-cap model", loc="left")
    a2.set_title("against the finest mesh (8 rings)", loc="left")
    a1.legend(loc="upper left", fontsize=10, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.5)
    _guide(a1, 62.5, 167, 0.72e-2, 1.0, "slope 1")
    _guide(a1, 62.5, 167, 6.5e-4, 2.0, "slope 2", below=False)
    _guide(a2, 80, 167, 2.0e-4, 2.0, "slope 2")
    _save(fig, "fig_mesh_3d")


def fig_angle() -> None:
    d = _load("mesh_independence_2d_water_linear-friction")
    x, rc = _runs(d, "constrained")
    _, re = _runs(d, "energy")
    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    chord = [q["theta_geom_deg"][-1] for q in rc]
    force = [q["theta_force_deg"][-1] for q in rc]
    ax.axhline(d["level_B"]["theta_deg"][-1], ls=":", color=INK, lw=2.0, label="spherical-cap model")
    ax.semilogx(x, [q["theta_geom_deg"][-1] for q in re], marker="s", label=r"$" + _TL + r"$, $U_h$ force (deck 1)", **OLD)
    ax.semilogx(x, chord, "-", marker="D", color=DARKRED, lw=2.4, ms=7,
                label=r"$" + _TL + r"$ (chord of the end segment), constrained force")
    ax.semilogx(x, force, marker="o", label=r"force-equivalent angle $\Theta_F$, constrained force", **NEW)
    for k, dx, dy in ((0, -6, 0.5), (len(x) - 1, 0.6, 0.9)):
        ax.text(x[k] + dx, chord[k] + dy, rf"${chord[k]:.1f}^\circ$", color=DARKRED, fontsize=12.5,
                ha="right" if k == 0 else "left", va="bottom")
    ax.text(x[0], force[0] - 1.0, rf"${force[0]:.2f}^\circ$ on every mesh", color=DARKORANGE, fontsize=12.5,
            ha="right", va="top")
    ax.set_xlim(9, 200); ax.set_ylim(31, 53)
    _plain_log_x(ax, [10, 20, 50, 100, 200])
    ax.set_xlabel(r"mesh size $\Delta x$ [$\mu$m]")
    ax.set_ylabel(r"angle at the end of the window [$^\circ$]")
    ax.legend(loc="upper left", fontsize=10.5)
    fig.tight_layout()
    _save(fig, "fig_angle")


def fig_three_mesh() -> None:
    d = _load("mesh_independence_2d_water_three-interface")
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    for var, st, lab in (("energy", OLD, LAB_OLD), ("constrained", NEW, "constrained force")):
        x, r = _runs(d, var)
        ax.loglog(x, [abs(q["err_h_end_vs_B"]) for q in r], marker="o", label=lab, **st)
    ax.set_xlim(14, 200); ax.set_ylim(5e-6, 3e-1)
    _plain_log_x(ax, [20, 50, 100, 200])
    ax.set_xlabel(r"mesh size $\Delta x$ [$\mu$m]")
    ax.set_ylabel(r"$|h_{\mathrm{end}}/h_{\mathrm{cap}}-1|$")
    ax.set_title("three-interface law, 2D slit, 4 to 32 segments", loc="left", fontsize=13.5)
    ax.legend(loc="center right", fontsize=10.5, bbox_to_anchor=(1.0, 0.52))
    fig.tight_layout()
    _guide(ax, 18, 145, 3.4e-3, 1.0, "slope 1")
    _save(fig, "fig_three_mesh")


# ---------------------------------------------------------------------------
# negative results
# ---------------------------------------------------------------------------
_FLUID_COL = {"water": GREY, "soltrol": DARKRED, "glycerol": ORANGE}


def fig_profile() -> None:
    """Best L2 of h(t) at a prescribed liquid-gas share of the friction, nine datasets."""
    fit = _load("three_interface_fit")
    shares = ["0", "0.25", "0.5", "0.75", "1"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), sharey=True)
    for ax, law, title in ((axes[0], "area-rate", r"area-rate law, weight $c^2$"),
                           (axes[1], "wedge", r"viscous-wedge law, weight $c/\sqrt{1-c^2}$")):
        rank: dict[str, int] = {}
        for v in fit.values():
            k = rank.get(v["fluid"], 0)
            rank[v["fluid"]] = k + 1
            ax.semilogy([float(s) for s in shares], [v[law]["profile"][s]["l2"] for s in shares],
                        color=_FLUID_COL[v["fluid"]], ls=("-", "--", ":")[k], marker=("o", "s", "^")[k],
                        lw=2.0, ms=6, mfc="white" if k else _FLUID_COL[v["fluid"]],
                        label=rf"{v['fluid']}, $R={v['R_mm']:g}$ mm")
        ax.set_title(title, loc="left", fontsize=13.5)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("share of the friction in the liquid-gas channel")
        ax.text(0.03, 0.95, "share 0: one friction", transform=ax.transAxes, fontsize=11.5, color=MUTED, va="top")
    axes[0].set_ylabel(r"best $L_2$ of $h(t)$, total refitted")
    axes[0].set_ylim(6e-5, 8e-2)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 0.81, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(0.81, 0.55), fontsize=11, handlelength=2.8, labelspacing=0.45)
    _save(fig, "fig_profile")


def fig_lit() -> None:
    """Three checks against published tables (results/lit_comparison.json)."""
    lit = _load("lit_comparison")
    fit = _load("three_interface_fit")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.4, 3.9))
    # (a) temperature series
    bb = lit["blake2019"]
    low = bb["branches"]["low"]
    a.plot(bb["T_C"], low["fit_B_arrhenius"]["pred_zeta_over_mu"], marker="s", label="Arrhenius reading, one $\\lambda$",
           **OLD)
    a.plot(bb["T_C"], low["fit_B_frozen_factor"]["pred_zeta_over_mu"], marker="", label=r"factor frozen at 25 $^\circ$C",
           **NEW)
    a.plot(bb["T_C"], low["zeta_over_mu"], "o", color=INK, mfc="white", ms=7, mew=1.3, label="measured", zorder=5)
    a.set_xlabel(r"$T$ [$^\circ$C]"); a.set_ylabel(r"$\zeta/\mu$")
    a.set_ylim(0, 560)
    a.set_title("Blake \\& Batts 2019, DBP on PET", loc="left", fontsize=13)
    a.legend(loc="lower left", fontsize=10.5)
    # (b) viscosity series
    bs = lit["blake2002"]
    mu = np.array(bs["mu"]) * 1e3
    b.semilogx(mu, bs["pred_B_glass_lam_zeta_over_mu"], marker="s", label=r"relation with the $v_m/\lambda^3$ prefactor", **OLD)
    b.semilogx(mu, bs["zeta_over_mu"], "o", color=INK, mfc="white", ms=7, mew=1.3, label="measured", zorder=5)
    b.set_xlabel(r"$\mu$ [mPa\,s], water-glycerol"); b.set_ylabel(r"$\zeta/\mu$")
    b.set_ylim(0, 58)
    b.set_title("Blake \\& Shikhmurzaev 2002, PET", loc="left", fontsize=13)
    b.legend(loc="upper left", fontsize=10.5)
    # (c) glycerol in glass capillaries
    ol = lit["oloughlin2013"]
    xb = np.arange(3)
    c.bar(xb, ol["zeta_max_over_eta"], width=0.62, color=LIGHTGREY, edgecolor=GREY, lw=1.0)
    for x_, v in zip(xb, ol["zeta_max_over_eta"]):
        c.annotate("", xy=(x_, v - 9), xytext=(x_, v), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
        c.text(x_, v + 2, rf"$\le{np.floor(v + 0.5 + 1e-9):.0f}$", ha="center", va="bottom", fontsize=12)
    ours = [fit[k]["zeta_linear_over_mu"] for k in ("glycerol_R0.25mm", "glycerol_R0.5mm", "glycerol_R1mm")]
    xo = np.arange(3) + 3.6
    c.bar(xo, ours, width=0.62, color=ORANGE)
    for x_, v in zip(xo, ours):
        c.text(x_, v + 2, rf"${v:.0f}$", ha="center", va="bottom", fontsize=12)
    c.set_xticks(list(xb) + list(xo))
    c.set_xticklabels(["99.5", "85", "70", "0.25", "0.5", "1"])
    c.set_ylim(0, 112); c.set_ylabel(r"$\zeta/\eta$")
    c.grid(axis="x", visible=False)
    c.text(1.0, -0.13, "O'Loughlin 2013: bound,\nwt\\,\\% glycerol", transform=c.get_xaxis_transform(), ha="center",
           va="top", fontsize=11, color=MUTED, linespacing=1.1)
    c.text(4.6, -0.13, "our fit, glycerol,\n$R$ [mm]", transform=c.get_xaxis_transform(), ha="center", va="top",
           fontsize=11, color=DARKORANGE, linespacing=1.1)
    c.set_title("glycerol in glass capillaries", loc="left", fontsize=13)
    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig_lit")


_DRIVER_RUNS = (
    ("mi_ca-linear-friction_yl_mob_arc_dd0.05_smoke", OLD, "-", r"$U_h$ force, $n_x=4$"),
    ("mi_nx6_ca-linear-friction_yl_mob_arc_dd0.05", OLD, (0, (2, 1.5)), r"$U_h$ force, $n_x=6$"),
    ("mi_ca-linear-friction_yl_mob_cfc_arc_dd0.05_smoke", NEW, "-", r"constrained force, $n_x=4$"),
    ("mi_nx6_ca-linear-friction_yl_mob_cfc_arc_dd0.05", NEW, (0, (2, 1.5)), r"constrained force, $n_x=6$"),
)


def driver_run(stem: str) -> dict:
    with open(_DRIVER / f"dynca_2d_water_R0.5mm_{stem}.json") as f:
        return json.load(f)


def fig_driver() -> None:
    """Full weakly compressible Lagrangian driver: column height against the experiment."""
    fig, (ah, ar) = plt.subplots(1, 2, figsize=(12.0, 4.25))
    drive = m1.ExperimentalDrive("water", 0.5)
    first = driver_run(_DRIVER_RUNS[0][0])
    ah.plot(np.array(first["t"]) * 1e3, np.array(first["h_exp"]) * 1e3, "-", color=INK, lw=1.3)
    sel = (drive.t_data >= 0.0099) & (drive.t_data <= 0.0301)
    m1._exp_markers(ah, drive.t_data[sel] * 1e3, drive.h_data[sel] * 1e3, label="experiment", zorder=6)
    ar.axhspan(-4, 4, color="#ececec", lw=0)
    ar.text(10.4, -15.5, "grey band: run-to-run\nscatter, about 4\\,\\%", fontsize=11, color=MUTED, va="center",
            linespacing=1.15)
    ar.axhline(0, color=INK, lw=1.3)
    for stem, st, ls, lab in _DRIVER_RUNS:
        d = driver_run(stem)
        t, hs, he = np.array(d["t"]) * 1e3, np.array(d["h_sim"]), np.array(d["h_exp"])
        kw = dict(color=st["color"], lw=2.4, ls=ls)
        ah.plot(t, hs * 1e3, label=lab, **kw)
        ar.plot(t, 100 * (hs - he) / he, **kw)
    ah.set_xlabel(r"$t$ [ms]"); ah.set_ylabel(r"$h$ [mm]")
    ar.set_xlabel(r"$t$ [ms]"); ar.set_ylabel(r"$(h-h_{\exp})/h_{\exp}$ [\%]")
    ah.set_title(r"column height, water, $R=0.5$ mm", loc="left")
    ar.set_title("relative to the experiment", loc="left")
    for ax in (ah, ar):
        ax.set_xlim(10, 30)
        ax.set_xticks([10, 15, 20, 25, 30])
    ar.set_ylim(-21, 21)
    ah.legend(loc="lower right", fontsize=11)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_driver")


def fig_hero() -> None:
    """Title picture: the same meniscus on a coarse and on a fine mesh (illustration only;
    snapshots of the 4-ring and 8-ring short runs)."""
    fig = plt.figure(figsize=(5.6, 5.6))
    ax = fig.add_subplot(projection="3d")
    ax.set_axis_off()
    R = 0.5
    phi = np.linspace(0, 2 * np.pi, 120)
    z_lo, z_hi = -1.02, 0.42
    for zz in np.linspace(z_lo, z_hi, 7):
        ax.plot(R * np.cos(phi), R * np.sin(phi), zz, color="#9a9a9a", lw=0.7, alpha=0.7)
    for p in np.linspace(0, 2 * np.pi, 13)[:-1]:
        ax.plot([R * np.cos(p)] * 2, [R * np.sin(p)] * 2, [z_lo, z_hi], color="#9a9a9a", lw=0.5, alpha=0.5)
    for n, z0 in ((8, -0.62), (4, 0.1)):
        z = np.load(_RESULTS / f"meniscus_3d_water_R0.5mm_linear-friction_n{n}_short_snapshots.npz")
        P = z["P"][-1].copy()
        P[:, 2] += z0 * 1e-3 - P[:, 2].mean()
        m1._cap_surface(ax, P, z["faces"], R, z["contact"])
    ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55); ax.set_zlim(z_lo - 0.05, z_hi + 0.05)
    ax.set_box_aspect((1, 1, 1.35))
    ax.view_init(elev=22, azim=-58)
    fig.subplots_adjust(-0.14, -0.14, 1.14, 1.14)
    _save(fig, "fig_hero", dpi=220, transparent=True)


# ---------------------------------------------------------------------------
# self-comparison without data (run_self_comparison.py)
# ---------------------------------------------------------------------------
_RING_STYLE = {2: (LIGHTGREY, ":"), 3: ("#9a9a9a", (0, (5, 2))), 4: (GREY, "--"), 8: (DARKRED, "-."),
               16: ("#ef7f69", (0, (6, 1.5))), 32: (ORANGE, "-")}


def _static(tag: str) -> dict:
    return _load(f"self_comparison_{tag}")


def fig_selfcmp_static() -> None:
    """Equilibrium column height of the discrete model against the exact Jurin height, by
    number of vertices; exact meshes and the two controls that are not exact."""
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(7.7, 4.75))
    ax.axhspan(3e-18, 2.22e-16, color="#f1f1f1", lw=0)
    ax.axhline(2.22e-16, ls=(0, (5, 3)), color=MUTED, lw=1.2)
    ax.text(2400, 1.6e-15, r"double-precision round-off, $2.2\times10^{-16}$", color=MUTED, fontsize=11,
            ha="right", va="bottom")

    def series(tag, label, nonzero_line=False, **kw):
        r = _static(tag)["runs"]
        x = np.array([q["n_vertices"] for q in r])
        e = np.array([abs(q["err_vs_exact"]) for q in r])
        if nonzero_line:                                  # no line through the points that are exact
            big = e > 1e-12
            ax.loglog(x[big], e[big], label=label, **kw)
            ax.loglog(x[~big], np.maximum(e[~big], floor), **{**kw, "ls": "none"})
        else:
            ax.loglog(x, np.maximum(e, floor), label=label, **kw)

    series("3d_static_hex_inscribed_vertical", r"control: boundary on the tube radius $R$", color=GREY, ls="--",
           marker="s", mfc="white", lw=2.0, ms=6.5)
    series("3d_static_hex_vertical_normal", "control: contact vertices moved along the\nnormal of the discrete "
           "contact line", nonzero_line=True, color="#9a9a9a", ls=":", marker="v", mfc="white", lw=2.0, ms=6.5)
    series("2d_static", "2D slit, 2 to 256 segments", color=ORANGE, ls="-", marker="o", lw=2.4, ms=7)
    series("3d_static_hex_vertical", "3D tube, hexagonal rings, 1 to 16", color=DARKRED, ls="-", marker="s",
           lw=2.0, ms=6.5)
    series("3d_static_polar_vertical", "3D tube, polar mesh, 1 to 16 rings", color=INK, ls="-", marker="^",
           mfc="white", lw=1.6, ms=7)
    series("3d_static_hex", "3D, all vertex components free, 1 to 4 rings", color=DARKORANGE, ls="none", marker="D",
           mfc="none", mew=1.6, ms=9)
    series("3d_static_polar", None, color=DARKORANGE, ls="none", marker="D", mfc="none", mew=1.6, ms=9)
    ax.set_xlim(2.3, 2600); ax.set_ylim(3e-18, 5)
    ax.set_yticks([1e-16, 1e-13, 1e-10, 1e-7, 1e-4, 1e-1])
    _plain_log_x(ax, [3, 10, 30, 100, 300, 1000])
    ax.set_xlabel("number of vertices of the meniscus mesh")
    ax.set_ylabel(r"$|h_{eq}/h_{\mathrm{Jurin}}-1|$")
    ax.text(2400, 4.5e-18, r"exact zeros are drawn at $10^{-17}$", color=MUTED, fontsize=10, ha="right", va="bottom")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.47), fontsize=10, handlelength=2.6, labelspacing=0.4)
    fig.tight_layout()
    _save(fig, "fig_selfcmp_static")


def fig_selfcmp_local() -> None:
    """What stays mesh dependent at equilibrium: the angle of the end segment and the height of
    the contact line, by number of segments across the slit or the tube diameter."""
    sets = (("2d_static", 1, "2D slit", dict(color=ORANGE, ls="-", marker="o", lw=2.4, ms=6.5)),
            ("3d_static_hex_vertical", 2, "3D, hexagonal rings", dict(color=DARKRED, ls="-", marker="s", lw=2.0, ms=6)),
            ("3d_static_polar_vertical", 2, "3D, polar mesh", dict(color=INK, ls="-", marker="^", mfc="white", lw=1.5,
                                                                    ms=6.5)))
    fig, (at, ah) = plt.subplots(2, 1, figsize=(5.0, 5.7), sharex=True)
    for tag, mult, lab, st in sets:
        d = _static(tag)
        r = d["runs"]
        x = np.array([q["n"] for q in r]) * mult
        at.semilogx(x, [q["theta_chord_deg"] for q in r], label=lab, **st)
        hcl = np.array([q["h_cl"] for q in r])
        ah.loglog(x[:-1], np.abs(hcl[:-1] - hcl[-1]) / d["h_J_exact"], **st)
    at.axhline(9.99, ls=":", color=INK, lw=1.8)
    at.text(2.1, 12.5, r"$\Theta_C=9.99^\circ$", fontsize=11.5, va="bottom")
    at.set_ylabel(r"$" + _TL + r"$ [$^\circ$]")
    at.set_title("angle of the end segment at equilibrium", loc="left", fontsize=13)
    ah.set_title("height of the contact line at equilibrium", loc="left", fontsize=13)
    at.set_ylim(0, 78)
    at.legend(loc="upper right", fontsize=10.5)
    ah.set_ylabel(r"$|h_{cl}-h_{cl}^{\mathrm{finest}}|/h_{\mathrm{Jurin}}$")
    ah.set_xlabel("segments across the slit or the tube diameter")
    ah.set_xlim(1.7, 300); ah.set_ylim(1e-7, 1e-2)
    _plain_log_x(ah, [2, 4, 8, 16, 32, 64, 128, 256])
    fig.tight_layout(h_pad=0.6)
    _guide(ah, 4, 64, 2.0e-4, -2.0, "slope $-2$")
    _save(fig, "fig_selfcmp_local")


# ---- meshes with their edges ------------------------------------------------
def _snap(dim: int, n: int):
    stem = "2d_three-interface_rise" if dim == 2 else "3d_three-interface_hex_rise"
    path = _RESULTS / f"self_comparison_{stem}_n{n}.npz"
    return np.load(path) if path.exists() else None


def _h_at(z, k: int) -> float:
    """Recorded mean column height V_h / A_cs at snapshot ``k``."""
    return float(np.interp(z["t"][k], z["t_h"], z["h"]))


def _draw_slit(ax, z, k: int, hc: float, ms: float = 5.0) -> None:
    """One slit mesh at snapshot ``k`` in a window centred on the height ``hc`` [m]: walls,
    shaded liquid, segments, vertices (contact vertices highlighted), mean height."""
    a = float(z["a_slit"]) * 1e3
    P = z["P"][k][z["chain"]]
    x, y = P[:, 0] * 1e3, (P[:, 1] - hc) * 1e3
    lo, hi = -0.24, 0.3
    for sgn in (-1, 1):
        ax.fill_betweenx([lo, hi], sgn * a, sgn * (a + 0.07), color=WALL, lw=0)
    ax.fill_between(x, lo, y, color=LIQUID, lw=0)
    hm = (_h_at(z, k) - hc) * 1e3
    ax.plot([-a, a], [hm, hm], ls=(0, (4, 2.5)), color=DARKRED, lw=1.5, zorder=3)
    ax.plot(x, y, "-", color=INK, lw=2.0, zorder=4)
    ax.plot(x[1:-1], y[1:-1], "o", color=INK, ms=ms, zorder=5)
    ax.plot(x[[0, -1]], y[[0, -1]], "o", color=ORANGE, ms=ms + 3.5, mec=INK, mew=1.1, zorder=6)
    ax.set_xlim(-a - 0.07, a + 0.07); ax.set_ylim(lo, hi)
    ax.set_aspect("equal"); ax.set_axis_off()


def _draw_cap(ax, z, k: int, hc: float, lw: float = 0.9, ms: float = 4.0, zoom: float = 1.45) -> None:
    """One tube mesh at snapshot ``k``: triangles with their edges, contact vertices highlighted,
    the mean height as a level ring around the cap."""
    P = z["P"][k] * 1e3
    faces, ct = z["faces"], z["contact"]
    zz = P[:, 2] - hc * 1e3
    ax.computed_zorder = False
    ax.set_axis_off()
    azim = -62.0
    rr = 1.06 * float(z["R_wall"]) * 1e3
    hm = (_h_at(z, k) - hc) * 1e3
    for half, zo in ((180.0, 0), (0.0, 2)):                 # level ring: far half behind the cap, near half in front
        ph = np.radians(azim + half + np.linspace(-90, 90, 60))
        ax.plot(rr * np.cos(ph), rr * np.sin(ph), hm + 0 * ph, ls=(0, (4, 2.5)), color=DARKRED, lw=1.3, zorder=zo)
    ax.plot_trisurf(P[:, 0], P[:, 1], zz, triangles=faces, color="#fbd9b8", edgecolor=INK, linewidth=lw,
                    shade=False, alpha=1.0, zorder=1)
    ax.plot(P[ct, 0], P[ct, 1], zz[ct], "o", color=ORANGE, ms=ms, mec=INK, mew=0.8, zorder=3)
    ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.66, 0.66); ax.set_zlim(-0.35, 0.35)
    ax.set_box_aspect((1, 1, 0.53), zoom=zoom)
    ax.view_init(elev=27, azim=azim)


def rings_available() -> list[int]:
    return [n for n in (1, 2, 4, 8) if _snap(3, n) is not None]


def fig_selfcmp_meshes() -> None:
    """Row of meshes from the sparsest to the finest with their edges, last snapshot of the rise
    runs (the equilibrium vertex positions of the Newton solves are not stored)."""
    ns2 = [2, 3, 4, 8, 16, 32]
    rings = rings_available()
    fig = plt.figure(figsize=(9.6, 5.4))
    gs2 = fig.add_gridspec(1, len(ns2), left=0.01, right=0.99, top=0.94, bottom=0.62, wspace=0.06)
    zf = _snap(2, ns2[-1])
    hc = _h_at(zf, -1)
    for j, n in enumerate(ns2):
        ax = fig.add_subplot(gs2[j])
        z = _snap(2, n)
        _draw_slit(ax, z, -1, hc, ms=4.0 if n < 32 else 2.4)
        ax.set_title(rf"{n} segments", fontsize=12.5, pad=3)
        ax.text(0.5, -0.06, rf"$h={_h_at(z, -1) * 1e3:.4f}$ mm", transform=ax.transAxes, ha="center", va="top",
                fontsize=11.5)
    if rings:
        gs3 = fig.add_gridspec(1, len(rings), left=0.01, right=0.99, top=0.5, bottom=0.06, wspace=0.0)
        zf = _snap(3, rings[-1])
        hc = _h_at(zf, -1)
        for j, n in enumerate(rings):
            ax = fig.add_subplot(gs3[j], projection="3d")
            z = _snap(3, n)
            _draw_cap(ax, z, -1, hc, lw=0.9 if n < 8 else 0.6, ms=5.0 if n < 8 else 3.2)
            ax.set_title(rf"{n} ring{'s' if n > 1 else ''}, {z['P'].shape[1]} vertices", fontsize=12.5, y=0.93)
            ax.text2D(0.5, 0.06, rf"$h={_h_at(z, -1) * 1e3:.4f}$ mm", transform=ax.transAxes, ha="center",
                      va="top", fontsize=11.5)
    _save(fig, "fig_selfcmp_meshes")


# ---- transient ---------------------------------------------------------------
def rise_json(dim: int) -> dict | None:
    stem = "2d_three-interface_rise" if dim == 2 else "3d_three-interface_hex_rise"
    path = _RESULTS / f"self_comparison_{stem}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _rise_diff(d: dict, r: dict) -> tuple[np.ndarray, np.ndarray]:
    """|h_n - h_finest| / h_Jurin on the time axis of the finest run (as in run_self_comparison.py)."""
    fine = d["runs"][-1]
    t = np.array(fine["t"])
    return t, np.abs(np.interp(t, r["t"], r["h"]) - np.array(fine["h"])) / d["h_J_exact"]


def fig_selfcmp_rise(dim: int) -> bool:
    d = rise_json(dim)
    if d is None:
        print(f"  (no {dim}D rise result yet: fig_selfcmp_rise_{dim}d skipped)")
        return False
    unit = "segments" if dim == 2 else "rings"
    fig, (ah, ae) = plt.subplots(1, 2, figsize=(8.9, 4.1))
    nf = d["runs"][-1]["n"]
    for r in d["runs"]:
        col, ls = _RING_STYLE.get(r["n"] if dim == 2 else 2 * r["n"], (ORANGE, "-"))
        if r["n"] == nf:
            col, ls = ORANGE, "-"
        ah.plot(np.array(r["t"]) * 1e3, np.array(r["h"]) / d["h_J_exact"], color=col, ls=ls, lw=2.2,
                label=rf"{r['n']} {unit if r['n'] > 1 else unit[:-1]}")
        if r["n"] != nf:
            t, e = _rise_diff(d, r)
            ae.semilogy(t[1:] * 1e3, np.maximum(e[1:], 1e-9), color=col, ls=ls, lw=2.0)
    ah.axhline(1.0, ls=":", color=INK, lw=1.3)
    ah.set_xlabel(r"$t$ [ms]"); ah.set_ylabel(r"$h/h_{\mathrm{Jurin}}$")
    ah.set_ylim(0, 1.08)
    ah.set_title(("2D slit" if dim == 2 else "3D tube") + ": all meshes on top of each other", loc="left",
                 fontsize=13.5)
    ah.legend(loc="lower right", fontsize=10.5, ncol=2)
    ae.set_xlabel(r"$t$ [ms]"); ae.set_ylabel(rf"$|h_n-h_{{{nf}}}|/h_{{\mathrm{{Jurin}}}}$")
    ae.set_ylim(1e-7, 1e-2)
    ae.set_title(f"difference to the finest mesh ({nf} {unit})", loc="left", fontsize=13.5)
    fig.tight_layout(w_pad=1.6)
    _save(fig, f"fig_selfcmp_rise_{dim}d")
    return True


# ---- videos: meshes side by side with their edges, 1280 x 720 px, H.264 / yuv420p
_VID_FIGSIZE, _VID_DPI, _FPS = (8.0, 4.5), 160, 20
# the video frames do not call LaTeX (one new string per frame): Computer Modern through mathtext / cmr10
_VID_RC = {"text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
           "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "axes.grid": True}


def _mt(s: str) -> str:
    return s


def video_selfcmp(dim: int) -> bool:
    """Rise on four meshes side by side at the same instants: edges and vertices drawn, contact
    vertices highlighted, mean height marked and printed, with h(t) and the difference to the
    finest mesh below."""
    ns = [2, 4, 8, 32] if dim == 2 else [1, 2, 4, 8]
    Z = {n: _snap(dim, n) for n in ns}
    if any(z is None for z in Z.values()):
        print(f"  (snapshots of the {dim}D rise are incomplete: video_selfcmp_{dim}d skipped)")
        return False
    unit = "segments" if dim == 2 else "rings"
    nf = ns[-1]
    zf = Z[nf]
    T = zf["t"]
    h_J = float(zf["h_J"])
    cols = [GREY, DARKRED, DARKORANGE, ORANGE]
    lss = [":", "--", "-.", "-"]
    with plt.rc_context(_VID_RC):
        fig = plt.figure(figsize=_VID_FIGSIZE)
        grid = dict(height_ratios=[1.5, 1.0], left=0.075, right=0.985, top=0.9, bottom=0.115, hspace=0.45)
        gs = fig.add_gridspec(2, 4, wspace=0.1 if dim == 2 else 0.0, **grid)
        gb = fig.add_gridspec(2, 2, wspace=0.24, **grid)
        axm = [fig.add_subplot(gs[0, j], **({} if dim == 2 else {"projection": "3d"})) for j in range(4)]
        ah, ae = fig.add_subplot(gb[1, 0]), fig.add_subplot(gb[1, 1])
        tf = zf["t_h"]
        for n, c, ls in zip(ns, cols, lss):
            z = Z[n]
            ah.plot(z["t_h"] * 1e3, z["h"] * 1e3, color=c, ls=ls, lw=1.8,
                    label=_mt(f"{n} {unit if n > 1 else unit[:-1]}"))
            if n != nf:
                e = np.abs(np.interp(tf, z["t_h"], z["h"]) - zf["h"]) / h_J
                ae.semilogy(tf[1:] * 1e3, np.maximum(e[1:], 1e-9), color=c, ls=ls, lw=1.8)
        ah.axhline(h_J * 1e3, ls=":", color=INK, lw=1.0)
        ah.text(0.01 * T[-1] * 1e3, h_J * 1e3 * 1.03, _mt("exact equilibrium height"), ha="left", va="bottom",
                fontsize=8.5, color=MUTED)
        ah.set_xlabel(r"$t$  [ms]", fontsize=10); ah.set_ylabel(r"$h$  [mm]", fontsize=10)
        ah.set_ylim(0, h_J * 1e3 * 1.22)
        ah.legend(loc="lower right", fontsize=8, ncol=2, frameon=False)
        ae.set_xlabel(r"$t$  [ms]", fontsize=10)
        ae.set_ylabel(rf"$|h_n-h_{{{nf}}}|\,/\,h_{{\mathrm{{Jurin}}}}$", fontsize=10)
        ae.set_ylim(1e-7, 1e-2)
        for ax in (ah, ae):
            ax.tick_params(labelsize=8.5)
            ax.set_xlim(0, T[-1] * 1e3)
        (dot,) = ah.plot([], [], "o", color=DARKRED, ms=7, mec=INK, zorder=6)
        vline = ae.axvline(0.0, color=INK, lw=1.0)
        stamp = fig.text(0.985, 0.96, "", ha="right", va="center", fontsize=11.5)
        fig.text(0.075, 0.96, _mt(("2D slit" if dim == 2 else "3D tube, hexagonal rings")
                                   + ": the same rise on four meshes, three-interface law"),
                 ha="left", va="center", fontsize=11.5)
        reads = [fig.text(0, 0, "", ha="center", va="top", fontsize=9.5) for _ in ns]

        def draw(k: int):
            hc = _h_at(zf, k)
            for j, (n, ax) in enumerate(zip(ns, axm)):
                z = Z[n]
                ax.cla()
                if dim == 2:
                    _draw_slit(ax, z, k, hc, ms=4.2 if n < 32 else 2.2)
                else:
                    _draw_cap(ax, z, k, hc, lw=0.9 if n < 8 else 0.55, ms=4.4 if n < 8 else 2.8, zoom=1.52)
                nv = z["P"].shape[1]
                ax.set_title(_mt(f"{n} {unit if n > 1 else unit[:-1]}, {nv} vertices"), fontsize=10,
                             color=cols[j], **({"pad": 3} if dim == 2 else {"y": 0.93}))
                h = _h_at(z, k)
                box = ax.get_position()
                reads[j].set_position((0.5 * (box.x0 + box.x1), box.y0 - (0.004 if dim == 2 else -0.045)))
                reads[j].set_text(rf"$h={h * 1e3:.4f}\ \mathrm{{mm}}$" + "\n"
                                  + (rf"$h-h_{{{nf}}}={(h - hc) * 1e6:+.2f}\ \mu\mathrm{{m}}$" if n != nf
                                     else _mt("reference")))
            dot.set_data([T[k] * 1e3], [hc * 1e3])
            vline.set_xdata([T[k] * 1e3, T[k] * 1e3])
            stamp.set_text(rf"$t={T[k] * 1e3:6.1f}\ \mathrm{{ms}}$")
            return []

        path = _MEDIA / f"video_selfcmp_{dim}d.mp4"
        anim = animation.FuncAnimation(fig, draw, frames=len(T), interval=1000 / _FPS, blit=False)
        writer = animation.FFMpegWriter(fps=_FPS, codec="h264",
                                        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "24"])
        anim.save(path, writer=writer, dpi=_VID_DPI)
        print(f"  -> media2/{path.name} ({path.stat().st_size / 1e6:.2f} MB)")
        draw(int(0.12 * len(T)))
        _save(fig, f"poster_selfcmp_{dim}d", dpi=_VID_DPI)
    _MANIFEST[f"video_selfcmp_{dim}d"] = {"w": _VID_FIGSIZE[0], "h": _VID_FIGSIZE[1], "file": path.name}
    return True


def main(videos: bool = True) -> None:
    _MEDIA.mkdir(exist_ok=True)
    render_equations()
    fig_chord(load=False)
    fig_chord(load=True)
    fig_perimeter()
    fig_mesh_2d()
    fig_mesh_3d()
    fig_angle()
    fig_selfcmp_static()
    fig_selfcmp_local()
    fig_selfcmp_meshes()
    fig_selfcmp_rise(2)
    fig_selfcmp_rise(3)
    fig_three_schematic()
    fig_three_mesh()
    fig_profile()
    fig_lit()
    fig_driver()
    fig_hero()
    man = _MEDIA / "manifest.json"
    if videos:
        video_selfcmp(2)
        video_selfcmp(3)
    elif man.exists():                               # keep the entries of videos rendered earlier
        old = json.loads(man.read_text())
        _MANIFEST.update({k: v for k, v in old.items() if "selfcmp" in k and k.split("_")[0] in ("video", "poster")
                          and (_MEDIA / v["file"]).exists()})
    with open(man, "w") as f:
        json.dump(_MANIFEST, f, indent=1)
    print(f"  -> media2/manifest.json ({len(_MANIFEST)} entries)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true", help="skip the two self-comparison videos")
    main(videos=not ap.parse_args().no_video)
