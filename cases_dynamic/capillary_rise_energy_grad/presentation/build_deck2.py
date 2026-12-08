#!/usr/bin/env python
"""Leibniz-IWT house-style build of the second contact-line talk (sequel to ``build_deck.py``).

Subject: the mesh-independent contact vertex of the volume-constrained discrete problem,
the data-free self-comparison (equilibrium height to round-off on every mesh, second-order
transient, two videos with the mesh edges drawn), the three-interface dissipation model,
and the negative results (no gain from the extra dissipation channel, literature checks,
the full Lagrangian driver).

Same construction as deck 1: the slides are laid onto the ``Inhalt`` (content) and
``1_Ende`` (title) layouts of the departmental master carried by
``cases_mean_flow/equil_bubble/manuscript/slides/bubble_detachment_mars_iwt.pptx``; Arial,
title orange EB811B, accent1 B0282C, accent6 484747.  The layout helpers are copied from
``build_deck.py`` (which builds its deck at import time and therefore cannot be imported).

Media (equations, figures) come from ``make_deck2_media.py`` (``media2/``).  Every number on
the slides is read from the result files at build time.  Notation follows deck 1; the
wall-parallel contact-line force per unit length (``f`` in THEORY.md) is F_i, the
contact-line speed u_cl, and the liquid-vapour interface of THEORY.md is LG.
Text markup: ``**bold**``, ``_{sub}``, ``^{sup}``.

    python cases_dynamic/capillary_rise_energy_grad/presentation/build_deck2.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media2"
RESULTS = HERE.parent / "results"
DRIVER = HERE.parents[1] / "capillary_rise" / "results"
REPO = HERE.parents[2]
TEMPLATE = REPO / "cases_mean_flow/equil_bubble/manuscript/slides/bubble_detachment_mars_iwt.pptx"
OUT = HERE / "mesh_independent_contact_line.pptx"
MAN = json.loads((MEDIA / "manifest.json").read_text())


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


W2 = _json(RESULTS / "mesh_independence_2d_water_linear-friction.json")
W3 = _json(RESULTS / "mesh_independence_3d_water_linear-friction.json")
W3_FIRST = _json(RESULTS / "mesh_independence_3d_water_linear-friction_inscribed_normal.json")
SC = {k: _json(RESULTS / f"self_comparison_{k}.json") for k in (
    "2d_static", "3d_static_hex_vertical", "3d_static_polar_vertical", "3d_static_hex", "3d_static_polar",
    "3d_static_hex_inscribed_vertical", "3d_static_hex_vertical_normal")}
RISE2 = _json(RESULTS / "self_comparison_2d_three-interface_rise.json")
_RISE3 = RESULTS / "self_comparison_3d_three-interface_hex_rise.json"
RISE3 = _json(_RISE3) if _RISE3.exists() else None          # the 3D rise may still be computing
G2 = _json(RESULTS / "mesh_independence_2d_glycerol_linear-friction.json")
T2 = _json(RESULTS / "mesh_independence_2d_water_three-interface.json")
FIT = _json(RESULTS / "three_interface_fit.json")
LIT = _json(RESULTS / "lit_comparison.json")
DRV = {k: _json(DRIVER / f"dynca_2d_water_R0.5mm_{stem}.json") for k, stem in (
    ("e4", "mi_ca-linear-friction_yl_mob_arc_dd0.05_smoke"),
    ("e6", "mi_nx6_ca-linear-friction_yl_mob_arc_dd0.05"),
    ("c4", "mi_ca-linear-friction_yl_mob_cfc_arc_dd0.05_smoke"),
    ("c6", "mi_nx6_ca-linear-friction_yl_mob_cfc_arc_dd0.05"))}

# ---------------------------------------------------------------- IWT palette
ORANGE, DARKRED, GREY = "EB811B", "B0282C", "484747"
INK, MUTED, WHITE = "1A1A1A", "6E6E6E", "FFFFFF"
CARD, CARDLINE = "F2F2F2", "C8C8C8"
FONT, MATHFONT = "Arial", "Cambria Math"
MATH_GLYPHS = "ℳ∇"                                   # not in Arial

M, RIGHT, Y0 = 0.29, 13.02, 1.25                    # content frame of the Inhalt layout
CW = RIGHT - M
NB = " "


def rgb(s: str) -> RGBColor:
    return RGBColor.from_string(s)


# ---------------------------------------------------------------- numbers from the result files
def runs(d: dict, var: str) -> list[dict]:
    return d["variants"][var]["runs"]


def pct(x: float, nd: int = 2, sign: bool = True) -> str:
    """Fraction -> percent string with a typographic minus."""
    return (f"{100 * x:+.{nd}f}" if sign else f"{100 * x:.{nd}f}").replace("-", "−") + NB + "%"


def sci(x: float, nd: int = 0) -> str:
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m}·10^{{{'−' if int(e) < 0 else ''}{abs(int(e))}}}"


def r0(x: float) -> int:
    """Round half up (23.5 -> 24, as in the source documents)."""
    return int(np.floor(x + 0.5 + 1e-9))


def driver_rel(d: dict, t_ms: float) -> float:
    t, hs, he = np.array(d["t"]), np.array(d["h_sim"]), np.array(d["h_exp"])
    i = int(np.argmin(np.abs(t - t_ms * 1e-3)))
    return float((hs[i] - he[i]) / he[i])


E2 = [r["err_h_end_vs_B"] for r in runs(W2, "energy")]
C2 = [r["err_h_end_vs_B"] for r in runs(W2, "constrained")]
SELF2 = max(abs(r["self_err_h_end"]) for r in runs(W2, "constrained"))
CHORD2 = [r["theta_geom_deg"][-1] for r in runs(W2, "constrained")]
FORCE2 = [r["theta_force_deg"][-1] for r in runs(W2, "constrained")]
E3 = [r["err_h_end_vs_B"] for r in runs(W3, "energy")]
C3 = [r["err_h_end_vs_B"] for r in runs(W3, "constrained")]
EG = [r["err_h_end_vs_B"] for r in runs(G2, "energy")]
CG = [r["err_h_end_vs_B"] for r in runs(G2, "constrained")]
SELF_T = max(abs(r["self_err_h_end"]) for r in runs(T2, "constrained"))
ORD2 = W2["variants"]["energy"]["observed_order_h_end"]
C3F = [r["err_h_end_vs_B"] for r in runs(W3_FIRST, "constrained")]      # first version of the constrained force
ORD3F = W3_FIRST["variants"]["constrained"]["observed_order_h_end"]
SELF3 = max(abs(r["self_err_h_end"]) for r in runs(W3, "constrained"))


# ---------------------------------------------------------------- rich text (as in build_deck.py)
def parse(s: str) -> list[tuple[str, bool, str | None]]:
    """``**b**``, ``_{sub}``, ``^{sup}`` -> (text, bold, baseline) pieces."""
    out = []
    for k, seg in enumerate(s.split("**")):
        last = 0
        for m in re.finditer(r"([_^])\{([^}]*)\}", seg):
            if m.start() > last:
                out.append((seg[last:m.start()], k % 2 == 1, None))
            out.append((m.group(2), k % 2 == 1, "sub" if m.group(1) == "_" else "sup"))
            last = m.end()
        if last < len(seg):
            out.append((seg[last:], k % 2 == 1, None))
    return out


def add_runs(p, s: str, *, size=14.0, color=INK, bold=False, italic=False) -> None:
    for text_, b, base in parse(s):
        for piece in re.split(f"([{MATH_GLYPHS}])", text_):
            if not piece:
                continue
            r = p.add_run()
            r.text = piece
            r.font.name = MATHFONT if piece in MATH_GLYPHS else FONT
            r.font.size = Pt(size)
            r.font.bold = bold or b
            r.font.italic = italic
            r.font.color.rgb = rgb(color)
            if base:
                r.font._rPr.set("baseline", "30000" if base == "sup" else "-25000")


def _frame(tf, anchor=MSO_ANCHOR.TOP) -> None:
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor


def text(slide, s, x, y, w, h, *, size=14.0, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=0.0):
    """Text box; ``s`` may be a list of paragraphs.  Fixed line pitch 1.2 x size."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _frame(box.text_frame, anchor)
    for i, chunk in enumerate([s] if isinstance(s, str) else s):
        p = box.text_frame.paragraphs[0] if i == 0 else box.text_frame.add_paragraph()
        p.alignment = align
        p.line_spacing = Pt(round(size * 1.2 * 2) / 2)
        p.space_after = Pt(gap)
        add_runs(p, chunk, size=size, color=color, bold=bold, italic=italic)
    return box


def bullets(slide, items, x, y, w, h, *, size=14.0, color=INK, gap=7.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _frame(box.text_frame)
    for i, item in enumerate(items):
        p = box.text_frame.paragraphs[0] if i == 0 else box.text_frame.add_paragraph()
        p.line_spacing = Pt(round(size * 1.2 * 2) / 2)
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        marL = str(int(0.19 * 914400))
        pPr.set("marL", marL)
        pPr.set("indent", "-" + marL)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        add_runs(p, item, size=size, color=color)
    return box


# ---------------------------------------------------------------- shapes, media
def rect(slide, x, y, w, h, fill, *, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(0.75)
    return sh


def card(slide, x, y, w, h, bar=ORANGE, side="left", fill=CARD):
    """IWT box: grey card, hairline border, saturated bar on the leading edge."""
    rect(slide, x, y, w, h, fill, line=CARDLINE)
    if side == "left":
        rect(slide, x, y, 0.075, h, bar)
    else:
        rect(slide, x, y, w, 0.075, bar)


def img(slide, key, x, y, *, w=None, h=None, max_w=None, alt=None):
    m = MAN[key]
    s = 1.0
    if w:
        s = w / m["w"]
    if h:
        s = h / m["h"]
    if max_w and m["w"] * s > max_w:
        s = max_w / m["w"]
    pic = slide.shapes.add_picture(str(MEDIA / m["file"]), Inches(x), Inches(y),
                                   Inches(m["w"] * s), Inches(m["h"] * s))
    pic._element.nvPicPr.cNvPr.set("descr", alt or key)
    return m["w"] * s, m["h"] * s


def stat(slide, x, y, w, h, value, desc, col=ORANGE, *, vsize=20.0, dsize=12.0):
    """Card with a headline number over one or two lines of explanation."""
    card(slide, x, y, w, h, col)
    text(slide, value, x + 0.27, y + 0.1, w - 0.4, 0.4, size=vsize, bold=True)
    top = 0.17 + vsize * 1.35 / 72
    text(slide, desc, x + 0.27, y + top, w - 0.42, h - top - 0.05, size=dsize)


def headed(slide, x, y, w, h, head, body, col=ORANGE, *, side="top", hsize=15.0, bsize=13.0, gap=5.0):
    """Card with a bold heading and a body (string or list of paragraphs)."""
    card(slide, x, y, w, h, col, side=side)
    pad = 0.25 if side == "top" else 0.28
    top = 0.22 if side == "top" else 0.14
    text(slide, head, x + pad, y + top, w - 2 * pad + 0.05, 0.32, size=hsize, bold=True)
    text(slide, body, x + pad, y + top + 0.42, w - 2 * pad + 0.05, h - top - 0.47, size=bsize, gap=gap)


def table(slide, rows, x, y, col_w, *, row_h=0.3, size=11.0, bold_rows=()):
    """Borderless banded table with an orange header row (deck-1 table style)."""
    gf = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                Inches(row_h * len(rows)))
    tbl = gf.table
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # No Style, No Grid
    for j, cw_ in enumerate(col_w):
        tbl.columns[j].width = Inches(cw_)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, t in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(ORANGE if i == 0 else (CARD if i % 2 else WHITE))
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tcPr = c._tc.get_or_add_tcPr()
            for pos, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):   # borders precede the fill
                ln = tcPr.makeelement(qn(tag), {"w": "12700"})
                fill = ln.makeelement(qn("a:solidFill"), {})
                fill.append(fill.makeelement(qn("a:srgbClr"), {"val": WHITE}))
                ln.append(fill)
                tcPr.insert(pos, ln)
            tf = c.text_frame
            tf.paragraphs[0].text = ""
            if j:
                tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
            add_runs(tf.paragraphs[0], t, size=size, color=WHITE if i == 0 else INK,
                     bold=i == 0 or i in bold_rows)
    return gf


# ---------------------------------------------------------------- presentation
prs = Presentation(str(TEMPLATE))
_layouts = prs.slide_masters[0].slide_layouts
_use = Counter(s.slide_layout.part.partname for s in prs.slides)
# the template has three identical "Inhalt" layouts; take the one its slides use
INHALT = max((lay for lay in _layouts if lay.name == "Inhalt"), key=lambda lay: _use[lay.part.partname])
ENDE = next(lay for lay in _layouts if lay.name == "1_Ende")
for sid_ in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid_.rId)
    prs.slides._sldIdLst.remove(sid_)


def bare(slide):
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    return slide


def content(title: str, kicker: str):
    """Departmental content slide: orange 20 pt title, grey sub-line, layout number."""
    s = bare(prs.slides.add_slide(INHALT))
    text(s, title, 0.387, 0.315, 11.43, 0.36, size=20, bold=True, color=ORANGE)
    text(s, kicker, 0.387, 0.705, 11.43, 0.24, size=13, color=GREY)
    return s


def notes(slide, s: str) -> None:
    slide.notes_slide.notes_text_frame.text = s


w3 = (CW - 2 * 0.26) / 3
SRC_MI = "results/mesh_independence_2d_water_linear-friction.json"

# =====================================================================
#  1  TITLE                                          (departmental 1_Ende layout)
# =====================================================================
s = bare(prs.slides.add_slide(ENDE))
text(s, "A mesh-independent contact line", 4.43, 1.3, 4.3, 1.0, size=28, bold=True, color=ORANGE)
text(s, "The contact vertex of the volume-constrained discrete problem, a three-interface "
        "dissipation model, and what did not improve", 4.43, 2.45, 4.2, 1.2, size=14, bold=True)
rect(s, 4.43, 3.75, 1.3, 0.045, ORANGE)
img(s, "eq_title", 4.43, 3.98, alt="Contact-vertex force: Young force plus the pressure jump on its share of the meniscus")
text(s, ["Stefan C. Endres", "October 2026"], 4.43, 4.95, 4.3, 0.6, size=12.5)
text(s, "Part 2, sequel to: Contact-line forces from the discrete wetting energy (September 2026)",
     4.43, 5.75, 4.2, 0.5, size=11, color=MUTED)
img(s, "fig_hero", 8.75, 1.35, w=4.3, alt="The same meniscus on a coarse and on a fine triangulation")
text(s, "Leibniz Institute for Materials Engineering (IWT), University of Bremen, Faculty "
        "of Production Engineering, Badgasteiner Straße 1, 28359 Bremen, Germany",
     4.43, 6.85, 7.6, 0.45, size=10.5, color=INK)
notes(s, "Sequel to the September deck (three_phase_contact_line.pptx), not a replacement. Three parts: "
         "(1) why the DDG thin-film model was first order and how the contact vertex of the volume-"
         "constrained problem removes that, (2) the three-interface contact-line model and the decision to "
         "develop it, (3) the negative results; and, new in this version, the data-free self-comparison "
         "(equilibrium height to round-off on every mesh, second-order transient, videos). Sources: cases_dynamic/capillary_rise_energy_grad THEORY.md "
         "Sections 2.4, 3b, 3c, 7; README.md Results 6; ZETA_SCALING.md Sections 4.2, 4.3. The title picture "
         "is an illustration (4-ring and 8-ring meshes of the 3D tube).")

# =====================================================================
#  2  THE PROBLEM LEFT BY DECK 1
# =====================================================================
s = content("Where deck 1 stopped: the contact line saw the chord", "The problem left by deck 1")
img(s, "fig_chord", M, Y0, h=5.6, alt="End segment of a 4-segment chain: chord against the tangent at the wall")
X, W = 6.85, RIGHT - 6.85
text(s, "Deck 1: the force on a contact vertex was the gradient of the surface energy U_{h} alone.",
     X, Y0 + 0.05, W, 0.55, size=14)
img(s, "eq_old", X, Y0 + 0.68, max_w=W, alt="Young force per unit length from the gradient of U_h")
bullets(s, [
    "This force regulates the **chord** of the end segment (Θ_{Local}), not the tangent of the meniscus "
    "at the wall.",
    "Chord and tangent differ by half the turning angle of the segment: an error of order Δx.",
    "So the DDG thin-film model converged to the spherical-cap model only at first order "
    "(deck 1: observed rates 0.94 in 2D, 0.81 in 3D).",
], X, Y0 + 1.5, W, 2.2, size=14)
headed(s, X, Y0 + 3.75, W, 1.15, "Remedy proposed in deck 1",
       "A circular-arc reconstruction of the boundary edges. It turned out not to be needed.",
       DARKRED, side="left", hsize=14, bsize=13)
text(s, f"Schematic with the angles of the 4-segment slit mesh at the end of the window: chord "
        f"{CHORD2[0]:.1f}°, tangent {FORCE2[0]:.1f}° (water, R = 0.5 mm).", X, Y0 + 5.15, W, 0.45, size=11, color=MUTED)
notes(s, "Deck 1, slide 12: error of the DDG thin-film model against the spherical-cap model, rates 0.94 (2D) "
         "and 0.81 (3D), results/meniscus_summary.json. Cause (THEORY.md Section 2.4): the force on a contact "
         "vertex was -dU_h/df_i alone; with a mobility law this regulates the chord of the end segment. The "
         "chord of a circular arc differs from the tangent at its end point by half the turning angle of the "
         f"segment. Figure: angles of the 4-segment run at the end of the window, chord {CHORD2[0]:.2f} deg, "
         f"force-equivalent (tangent) angle {FORCE2[0]:.2f} deg, from {SRC_MI}.")

# =====================================================================
#  3  THE FIX
# =====================================================================
s = content("The contact vertex belongs to the volume-constrained problem", "The fix")
img(s, "fig_load", M, Y0, h=5.6, alt="Pressure jump on the half segment that belongs to the contact vertex")
X, W = 6.85, RIGHT - 6.85
_, eh = img(s, "eq_Lh", X, Y0 + 0.02, alt="Volume-constrained discrete energy")
text(s, "for all vertices of ℳ", X + 3.75, Y0 + 0.07, W - 3.75, 0.3, size=13, color=MUTED)
text(s, "Interior vertices:", X, Y0 + 0.68, 1.8, 0.3, size=14)
img(s, "eq_interior", X + 1.85, Y0 + 0.52, alt="Discrete Young-Laplace law of the interior vertices")
text(s, "(deck 1)", X + 5.25, Y0 + 0.68, 0.9, 0.3, size=13, color=MUTED)
card(s, X, Y0 + 1.25, W, 1.2, ORANGE)
text(s, "Contact vertices, wall-parallel force per unit length:", X + 0.25, Y0 + 1.33, W - 0.4, 0.3,
     size=13, bold=True)
img(s, "eq_contact", X + 0.25, Y0 + 1.68, max_w=W - 0.45, alt="Contact-vertex force of the constrained problem")
text(s, "In 2D:", X, Y0 + 2.78, 0.8, 0.3, size=14)
img(s, "eq_half", X + 0.8, Y0 + 2.6, alt="Half the wall-normal extent of the end segment")
text(s, "the pressure jump on the contact vertex's share of the meniscus, Δp Δx/2.",
     X + 2.95, Y0 + 2.68, W - 2.95, 0.55, size=13)
bullets(s, [
    "Of order Δx: it vanishes in the continuum, where Young's law is local.",
    "No angle and no curvature reconstruction: the natural boundary condition of the discrete "
    "variational problem.",
    "A finite-element weak form contains it automatically; a mobility law for a massless contact vertex "
    "has to add it.",
], X, Y0 + 3.4, W, 1.8, size=13.5, gap=5)
text(s, "Δp = p_{liq} − p_{gas}: multiplier of the volume constraint, negative during rise, so the term "
        "lowers the driving force. ℓ_{i}: dual contact-line segment; **m**_{i}: in-wall conormal.",
     X, Y0 + 5.15, W, 0.45, size=11, color=MUTED)
notes(s, "THEORY.md Section 2.4. Interior vertices solve the stationarity condition of L_h = U_h - dp V_h "
         "(discrete Young-Laplace). The contact vertices belong to the same problem: their wall-parallel "
         "generalized force per unit length is the Young force plus dp/l_i dV_h/df_i . m_i, the pressure jump "
         "acting on the contact vertex's share of the meniscus (2D: dp dx/2, half the wall-normal extent of "
         "the end segment). O(h), vanishes in the continuum. Code: MeniscusRise(contact_force='constrained'), "
         "the default from now on; 'energy' is the deck-1 force. Notation: F_i here is f_i in THEORY.md "
         "(f_i is a vertex position in the decks).")

# =====================================================================
#  4  EXACT GLOBAL BALANCE
# =====================================================================
s = content("An exact global balance on every mesh, for every contact-line law", "Why it is mesh independent")
card(s, M, Y0, CW, 1.15, ORANGE)
img(s, "eq_global", M + 0.3, Y0 + 0.14, h=0.88, alt="Global balance of the constrained discrete problem")
text(s, "exact on any mesh, for any contact-line law", 9.9, Y0 + 0.33, 2.9, 0.5, size=13, bold=True, color=DARKRED)
XL, WL = M, 7.55
text(s, "It follows from two exact identities of the discrete geometry, summed over all vertices along "
        "the tube axis:", XL, Y0 + 1.37, WL, 0.55, size=14)
img(s, "eq_transl", XL + 0.2, Y0 + 2.0, alt="Translation invariance of the discrete area")
text(s, "translation invariance of the discrete area", XL + 0.2, Y0 + 2.78, 3.3, 0.5, size=12, color=MUTED)
img(s, "eq_volsum", XL + 3.85, Y0 + 2.0, alt="Volume gradients sum to the cross-section")
text(s, "a rigid shift of the meniscus sweeps A_{cs}", XL + 3.85, Y0 + 2.78, 3.6, 0.5, size=12, color=MUTED)
card(s, XL, Y0 + 3.35, WL, 1.0, GREY)
text(s, "At rest (F_{c} = 0):", XL + 0.28, Y0 + 3.35, 1.9, 1.0, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
img(s, "eq_jurin", XL + 2.2, Y0 + 3.52, alt="Jurin's law of the discrete meniscus")
text(s, "Jurin's law, exactly, on any mesh", XL + 5.2, Y0 + 3.35, WL - 5.35, 1.0, size=13, anchor=MSO_ANCHOR.MIDDLE)
text(s, "Moving:", XL + 0.28, Y0 + 4.6, 1.0, 0.6, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
img(s, "eq_moving", XL + 1.25, Y0 + 4.55, alt="Capillary pressure with a friction law per unit line length")
text(s, "the relation the Washburn and spherical-cap models use", XL + 5.5, Y0 + 4.55, WL - 5.5, 0.7, size=12,
     anchor=MSO_ANCHOR.MIDDLE)
XR, WR = 8.3, RIGHT - 8.3
_, fh = img(s, "fig_perimeter", XR, Y0 + 1.3, w=WR, alt="Wetted perimeter and cross-section of the slit and of the tube")
text(s, "The column sees the mesh only through P_{h}/A_{cs}. Two further choices make the tube exact "
        "as well:", XR, Y0 + 1.35 + fh, WR, 0.5, size=13, bold=True)
yy = Y0 + 1.95 + fh
text(s, "01", XR, yy + 0.1, 0.5, 0.35, size=15, bold=True, color=ORANGE)
img(s, "eq_Rw", XR + 0.5, yy, h=0.56, alt="Radius of the boundary vertices that gives the perimeter-to-area ratio of the tube")
text(s, "02", XR, yy + 0.68, 0.5, 0.35, size=15, bold=True, color=DARKRED)
text(s, "Contact vertices slide along the tube axis, and the force is taken along that same direction.",
     XR + 0.5, yy + 0.68, WR - 0.5, 0.5, size=12.5)
notes(s, "THEORY.md Section 2.4, 'Exact global balance' and 'Two choices that make the tube exact as well'. "
         "The discrete surface energy is translation invariant (sum_i dA_LG/df_i = 0; verified to 7e-16 in "
         "deck 1, results/static_verification.json) and sum_i dV_h/df_i . e_up = A_cs exactly. Summing the "
         "stationarity conditions of all vertices gives the balance for every mesh and any contact-line law; "
         "MeniscusRise.global_balance_residual() monitors it (tested). At rest the capillary pressure is exactly "
         "(gamma_SV - gamma_SL) P_h / A_cs. The column sees the mesh only through P_h/A_cs: exact in the 2D slit. "
         "In the tube it is exact when (1) the N boundary vertices sit on R_w = 2 pi R / sum_k sin(dphi_k), so "
         "that P_h/A_cs = 2/R (perimeter_consistent=True; on the tube radius itself the ratio is off at second "
         "order), and (2) the contact vertices slide along the tube axis with the force taken along the same "
         "direction (contact_dof='axial'; moving them along the normal of the discrete contact line breaks the "
         "axial balance on hexagonal rings, where that line is not level). Both are defaults of MeniscusRise now.")

# =====================================================================
#  5  RESULT, 2D SLIT
# =====================================================================
KICK = "Results: DDG thin-film model with linear friction"
s = content("2D slit: the same answer on 4 and on 48 segments", KICK)
fw, fh = img(s, "fig_mesh_2d", M, Y0 - 0.08, w=7.75,
             alt="Error of the column height against mesh size for both definitions of the contact-vertex force")
X, W = 8.3, RIGHT - 8.3
stat(s, X, Y0, W, 1.12, f"{pct(E2[0], 1)} → {pct(E2[-1], 1)}",
     f"U_{{h}} force (deck 1), water, 4 to 48 segments: first order (observed order "
     f"{ORD2[0]:.1f} falling to {ORD2[-1]:.2f}).", GREY)
stat(s, X, Y0 + 1.25, W, 1.12, pct(C2[-1], 3),
     "Constrained force: the same on every mesh. The offset is the finite relaxation time of the "
     "meniscus, not the mesh.", ORANGE)
stat(s, X, Y0 + 2.5, W, 1.12, sci(SELF2),
     "Largest deviation of any mesh from the finest one (self-comparison, water).", ORANGE)
ns = [r["n"] for r in runs(W2, "energy")]
gi = {r["n"]: k for k, r in enumerate(runs(G2, "energy"))}
rows = [["segments"] + [str(n) for n in ns],
        ["water, U_{h} force (deck 1)"] + [pct(e) for e in E2],
        ["water, constrained force"] + [pct(e, 3) for e in C2],
        ["glycerol, U_{h} force (deck 1)"] + [pct(EG[gi[n]]) if n in gi else "" for n in ns],
        ["glycerol, constrained force"] + [pct(CG[gi[n]]) if n in gi else "" for n in ns]]
table(s, rows, M, Y0 + 3.78, [2.85] + [(CW - 2.85) / 8] * 8, row_h=0.3, bold_rows=(2, 4))
text(s, "Column height at the end of the window relative to the spherical-cap model, R = 0.5 mm. Water: "
        "12 ms window; glycerol: 20 s window.", M, Y0 + 5.42, CW, 0.3, size=11, color=MUTED)
notes(s, f"{SRC_MI} and results/mesh_independence_2d_glycerol_linear-friction.json (README.md Results 6). "
         "Water, R = 0.5 mm, linear friction, 12 ms window, 4/6/8/12/16/24/32/48 segments. U_h force: "
         + ", ".join(f"{100 * e:+.2f}" for e in E2) + " %. Constrained force: "
         + ", ".join(f"{100 * e:+.3f}" for e in C2) + f" %. Self-comparison: largest deviation from the "
         f"48-segment run {SELF2:.1e}. The remaining {100 * C2[-1]:+.3f} % against the spherical-cap model is "
         "the finite meniscus relaxation time (tau_relax = 5e-5 s), identical on all meshes. Glycerol, 20 s "
         "window, 4/8/16/32 segments: U_h force " + ", ".join(f"{100 * e:+.2f}" for e in EG)
         + " %; constrained " + ", ".join(f"{100 * e:+.2f}" for e in CG) + " % (spread 3e-4, shrinking at "
         "second order).")

# =====================================================================
#  6  RESULT, 3D TUBE
# =====================================================================
s = content("3D tube: mesh independent from 3 rings on", KICK)
img(s, "fig_mesh_3d", M, Y0 - 0.08, w=7.75,
    alt="3D tube: error against mesh size for the U_h force and the two versions of the constrained force")
stat(s, X, Y0, W, 1.05, f"{pct(E3[0], 1)} → {pct(E3[-1], 1)}",
     "U_{h} force (deck 1), 3 to 8 rings: first order.", GREY)
stat(s, X, Y0 + 1.17, W, 1.38, f"{pct(C3F[0])} → {pct(C3F[-1])}",
     "Constrained force, first version (boundary on the tube radius, contact vertices moved along the normal "
     "of the discrete contact line): second order.", DARKRED)
stat(s, X, Y0 + 2.67, W, 1.38, sci(SELF3),
     f"Constrained force with the two further choices: the five meshes agree within this. Offset against "
     f"the spherical-cap model {pct(C3[0], 3)} to {pct(C3[-1], 3)}.", ORANGE)
rings = [r["n"] for r in runs(W3, "energy")]
rows = [["rings"] + [str(n) for n in rings],
        ["U_{h} force (deck 1)"] + [pct(e) for e in E3],
        ["constrained, first version"] + [pct(e, 3) for e in C3F],
        ["constrained, axial, R_{w}"] + [pct(e, 3) for e in C3]]
table(s, rows, M, Y0 + 3.9, [2.85] + [(7.75 - 2.85) / 5] * 5, row_h=0.3, bold_rows=(3,))
text(s, "Water, R = 0.5 mm, linear friction, 6 ms window. Column height at the end of the window relative "
        "to the spherical-cap model. The equilibrium of the same model is exact (next slides).",
     M, Y0 + 5.2, 7.75, 0.5, size=11, color=MUTED)
notes(s, "results/mesh_independence_3d_water_linear-friction.json, recomputed with the current defaults "
         "(contact_force='constrained', contact_dof='axial', perimeter_consistent=True), and "
         "..._inscribed_normal.json (first version of the constrained force); README.md Results 6. 3/4/5/6/8 "
         "rings, 6 ms window. U_h force: " + ", ".join(f"{100 * e:+.2f}" for e in E3) + " % (first order). "
         "Constrained force, first version: " + ", ".join(f"{100 * e:+.3f}" for e in C3F) + " % (second order, "
         "observed " + ", ".join(f"{o:.2f}" for o in ORD3F) + "). Constrained force with the two further choices: "
         + ", ".join(f"{100 * e:+.3f}" for e in C3) + f" %; the five meshes agree within {SELF3:.1e}. The "
         "transient in 3D is mesh independent to about 1e-4 from 3 rings on; it is not machine precision. The "
         "oscillation of the contact-line angle on 8 rings with the U_h force, shown in the first version of "
         "this deck, belongs to the inscribed / normal-motion runs (..._inscribed_normal.json) and does not "
         "occur in the recomputed ones.")

# =====================================================================
#  7  ANGLE IS A DIAGNOSTIC
# =====================================================================
s = content("The angle of a mesh is a diagnostic; the force is not mesh dependent", KICK)
fw, fh = img(s, "fig_angle", M, Y0 - 0.05, h=5.3,
             alt="Chord angle of the end segment and force-equivalent angle against mesh size")
X7, W7 = M + fw + 0.35, RIGHT - (M + fw + 0.35)
text(s, "Force-equivalent angle (reported, never used):", X7, Y0 + 0.05, W7, 0.3, size=14)
img(s, "eq_thetaF", X7, Y0 + 0.48, max_w=W7, alt="Definition of the force-equivalent angle")
stat(s, X7, Y0 + 1.2, W7, 1.15, f"{CHORD2[0]:.1f}° → {CHORD2[-1]:.1f}°",
     "Θ_{Local}, the chord of the end segment, on 4 to 48 segments: mesh dependent.", DARKRED)
stat(s, X7, Y0 + 2.5, W7, 1.0, f"{FORCE2[0]:.2f}°",
     f"Θ_{{F}} on every mesh (spherical-cap model: {W2['level_B']['theta_deg'][-1]:.2f}°).", ORANGE)
bullets(s, [
    "Θ_{Local} stays first order. It is read off, never fed back.",
    "With the U_{h} force of deck 1 the two angles coincide: the contact-line law was applied to the chord.",
    f"The same at equilibrium: {SC['2d_static']['runs'][0]['theta_chord_deg']:.1f}° on 2 segments, "
    f"{SC['2d_static']['runs'][-1]['theta_chord_deg']:.1f}° on 256, for Θ_{{C}} = 9.99°, while the column "
    "height is exact (next slides).",
], X7, Y0 + 3.7, W7, 1.9, size=13, gap=5)
notes(s, f"{SRC_MI}, constrained force, end of the 12 ms window. Chord angle of the end segment "
         "(theta_geom_deg): " + ", ".join(f"{v:.1f}" for v in CHORD2) + " deg on 4/6/8/12/16/24/32/48 "
         "segments. Force-equivalent angle (theta_force_deg): " + ", ".join(f"{v:.2f}" for v in FORCE2)
         + f" deg. Spherical-cap model: {W2['level_B']['theta_deg'][-1]:.2f} deg. The angle read off a mesh "
         "is mesh dependent, the force is not. Theta_F = arccos(cos Theta_C - F_i / gamma_LG) is a diagnostic "
         "defined from the force; it is not an input of the model. Equilibrium angles of the end segment: "
         "results/self_comparison_2d_static.json (theta_chord_deg).")

# =====================================================================
#  8  SELF-COMPARISON: EQUILIBRIUM
# =====================================================================
KICK_SC = "Self-comparison without data: no experiment, no reference model, the method against itself"
_fam = [("2D slit, 2 to 256 segments", "2d_static"), ("3D tube, hexagonal, 1 to 16 rings", "3d_static_hex_vertical"),
        ("3D tube, polar, 1 to 16 rings", "3d_static_polar_vertical"),
        ("3D, all components free (1 to 4)", "3d_static_hex")]
ctrl_r = [abs(r["err_vs_exact"]) for r in SC["3d_static_hex_inscribed_vertical"]["runs"]]
ctrl_bal = SC["3d_static_hex_inscribed_vertical"]["max_err_vs_balance"]
ctrl_n = [abs(r["err_vs_exact"]) for r in SC["3d_static_hex_vertical_normal"]["runs"] if abs(r["err_vs_exact"]) > 1e-12]
s = content("The equilibrium height is the same on every mesh, to round-off", KICK_SC)
fw, fh = img(s, "fig_selfcmp_static", M, Y0 - 0.08, w=7.35,
             alt="Equilibrium column height against the exact Jurin height, by number of vertices")
text(s, "Mean column height h_{eq} = V_{h}/A_{cs} of the discrete equilibrium (Newton solve) against the exact "
        "Jurin height. Water-like properties, R = 0.5 mm, Θ_{C} = 9.99°; the contact-line law does not enter.",
     M + 0.1, Y0 + fh - 0.05, 7.2, 0.5, size=11, color=MUTED)
X, W = 7.95, RIGHT - 7.95
def _fam_row(lab: str, k: str) -> list[str]:
    ks = [k, "3d_static_polar"] if k == "3d_static_hex" else [k]      # 'all free': hexagonal and polar together
    return [lab, f"{min(SC[q]['runs'][0]['n_vertices'] for q in ks)} to {max(SC[q]['runs'][-1]['n_vertices'] for q in ks)}",
            sci(max(SC[q]["h_eq_spread_rel"] for q in ks), 1), sci(max(SC[q]["h_eq_max_err_vs_exact"] for q in ks), 1)]


rows = [["meshes", "vertices", "spread", "vs Jurin"]] + [_fam_row(lab, k) for lab, k in _fam]
table(s, rows, X, Y0, [2.42, 0.85, 0.9, 0.9], row_h=0.3, size=10.5)
text(s, "Three ingredients, each a deviation before it was fixed", X, Y0 + 1.72, W, 0.3, size=14, bold=True)
ing = [("The contact-vertex force of the volume-constrained energy.", 0.3),
       (f"Contact vertices slide along the tube axis, force along the same direction. Along the normal of the "
        f"discrete contact line instead: off by {sci(max(ctrl_n))} to {sci(min(ctrl_n))} on hexagonal rings.", 0.78),
       (f"A boundary polygon with the perimeter-to-area ratio of the tube. On the tube radius instead: off by "
        f"{100 * ctrl_r[0]:.0f}" + NB + f"% on 1 ring and {100 * ctrl_r[-1]:.2f}" + NB + "% on 16, yet equal to "
        f"its own P_{{h}}/A_{{cs}} value to round-off.", 0.78)]
y = Y0 + 2.15
for k, (b, hh) in enumerate(ing):
    text(s, f"0{k + 1}", X, y, 0.5, 0.35, size=15, bold=True, color=ORANGE if k % 2 == 0 else DARKRED)
    text(s, b, X + 0.5, y + 0.02, W - 0.5, hh, size=12.5)
    y += hh + 0.1
headed(s, X, Y0 + 4.42, W, 1.2, "Caveat",
       "For large 3D meshes the Newton solve uses the axial vertex components only (tangential sliding modes "
       "make the full system ill-conditioned). The full solve agrees for 1 to 4 rings.", GREY, side="left",
       hsize=13, bsize=11.5)
notes(s, "results/self_comparison_2d_static.json, ..._3d_static_hex_vertical.json, ..._3d_static_polar_vertical.json, "
         "..._3d_static_hex.json (run_self_comparison.py --static; README.md Results 7, THEORY.md Section 2.4). "
         "Spread of the equilibrium height, (max - min)/mean, and largest deviation from the exact Jurin height: "
         + "; ".join(f"{lab}: {SC[k]['h_eq_spread_rel']:.1e}, {SC[k]['h_eq_max_err_vs_exact']:.1e}" for lab, k in _fam)
         + f"; polar with all components free: {SC['3d_static_polar']['h_eq_spread_rel']:.1e}. Controls: boundary "
         "on the tube radius (..._hex_inscribed_vertical.json): off by "
         + ", ".join(f"{100 * e:.2f}" for e in ctrl_r) + f" % on 1, 2, 3, 4, 6, 8, 12, 16 rings (second order), "
         f"while equal to its own (gamma_SV - gamma_SL) P_h / (rho g A_cs) to {ctrl_bal:.0e}; contact vertices "
         "moved along the normal of the discrete contact line (..._hex_vertical_normal.json): exact on 1 and 2 "
         "rings, then off by " + ", ".join(f"{e:.1e}" for e in ctrl_n) + " on 3 to 16 rings. Exact zeros are "
         "drawn at 1e-17 in the figure. The equilibrium is independent of the contact-line law.")

# =====================================================================
#  9  SELF-COMPARISON: MESHES AND LOCAL QUANTITIES
# =====================================================================
RINGS = [n for n in (1, 2, 4, 8)
         if (RESULTS / f"self_comparison_3d_three-interface_hex_rise_n{n}.npz").exists()]
_zs = SC["2d_static"]["runs"]
s = content("Three vertices or a thousand: same mean height, different local geometry", KICK_SC)
fw, fh = img(s, "fig_selfcmp_meshes", M, Y0 - 0.1, w=7.95,
             alt="Meshes from the sparsest to the finest with their edges, slit and tube")
text(s, f"Exact at equilibrium: the mean column height. Mesh dependent: the angle of the end segment "
        f"({_zs[0]['theta_chord_deg']:.1f}° on 2 segments, {_zs[-1]['theta_chord_deg']:.1f}° on 256, for "
        f"Θ_{{C}} = 9.99°) and the height of the contact line (second order).",
     M, Y0 + fh - 0.05, 7.9, 0.75, size=13, bold=True)
_stub8 = "" if 8 in RINGS else " [stub: 8-ring mesh, its rise run was still computing at build time]"
_end3 = ("" if RISE3 is None else f"; 3D: t = {RISE3['t_end']:g} s, "
         f"{100 * RISE3['runs'][-1]['h'][-1] / RISE3['h_J_exact']:.1f}" + NB + "%")
text(s, f"Meshes as computed, at the end of the rise runs (2D: t = {RISE2['t_end']:g} s, "
        f"{100 * RISE2['runs'][-1]['h'][-1] / RISE2['h_J_exact']:.1f}" + NB + "% of the equilibrium height"
        + _end3 + "); "
        "contact vertices orange, dashed: mean column height. [stub: the vertex positions of the Newton "
        "equilibria are not stored in results/self_comparison_*_static.json]" + _stub8,
     M, Y0 + fh + 0.75, 7.9, 0.6, size=10.5, color=MUTED)
img(s, "fig_selfcmp_local", 8.45, Y0 - 0.08, h=5.25,
    alt="Angle of the end segment and height of the contact line at equilibrium against mesh resolution")
notes(s, "Upper row: results/self_comparison_2d_three-interface_rise_n{2,3,4,8,16,32}.npz, last snapshot; lower "
         "row: results/self_comparison_3d_three-interface_hex_rise_n*.npz (rings " + ", ".join(map(str, RINGS))
         + "), last snapshot. These are the meshes of the rise runs, not of the Newton equilibria, whose vertex "
         "positions are not stored; the mean heights printed under the meshes therefore differ at the 1e-4 level "
         "(transient, next slide). Right: results/self_comparison_*_static.json. Angle of the end segment at "
         "equilibrium in 2D: " + ", ".join(f"{r['theta_chord_deg']:.1f}" for r in _zs) + " deg on "
         + "/".join(str(r["n"]) for r in _zs) + " segments (Theta_C = 9.99 deg). Height of the contact line: "
         "difference to the finest mesh, second order. 3D tube: boundary vertices on R_w, which is "
         "larger than the tube radius on coarse meshes (1 ring: 0.605 mm for R = 0.5 mm).")

# =====================================================================
# 10  SELF-COMPARISON: TRANSIENT
# =====================================================================
s = content("The transient is second order, not machine precision",
            "Self-comparison: rise from rest (h_{0} = 0.2 h_{Jurin}), three-interface law, quasi-static meniscus")
wf = (CW - 0.3) / 2
_, fh = img(s, "fig_selfcmp_rise_2d", M, Y0 - 0.08, w=wf, alt="2D slit: rise on six meshes and difference to the finest")
r2 = RISE2["runs"]
table(s, [["2D segments"] + [str(r["n"]) for r in r2[:-1]],
          [f"largest difference to {r2[-1]['n']} segments"] + [sci(r["self_err_h_max"], 1) for r in r2[:-1]]],
      M, Y0 + fh, [2.6] + [(wf - 2.6) / (len(r2) - 1)] * (len(r2) - 1), row_h=0.3, size=10.5)
xr = M + wf + 0.3
if RISE3 is not None and "fig_selfcmp_rise_3d" in MAN:
    img(s, "fig_selfcmp_rise_3d", xr, Y0 - 0.08, w=wf, alt="3D tube: rise on four meshes and difference to the finest")
    r3 = RISE3["runs"]
    table(s, [["3D rings"] + [str(r["n"]) for r in r3[:-1]],
              [f"largest difference to {r3[-1]['n']} rings"] + [sci(r["self_err_h_max"], 1) for r in r3[:-1]]],
          xr, Y0 + fh, [2.6] + [(wf - 2.6) / (len(r3) - 1)] * (len(r3) - 1), row_h=0.3, size=10.5)
    _n3 = ("3D, 1/2/4 rings against 8 (results/self_comparison_3d_three-interface_hex_rise.json): "
           + ", ".join(f"{r['self_err_h_max']:.1e}" for r in r3[:-1]) + ".")
else:
    card(s, xr, Y0, wf, fh + 0.52, GREY)
    text(s, "[stub: 3D tube, rise on 1, 2, 4 and 8 hexagonal rings. The 8-ring run was still computing when "
            "this deck was built; results/self_comparison_3d_three-interface_hex_rise.json does not exist yet. "
            "Rebuild with make_deck2_media.py and build_deck2.py once it does.]",
         xr + 0.4, Y0, wf - 0.8, fh + 0.52, size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    _n3 = "3D: [stub: results/self_comparison_3d_three-interface_hex_rise.json was not available at build time]."
text(s, "Differences over the whole rise in units of the equilibrium height h_{Jurin}. The cause is kinematic: "
        "the link between the contact-line speed and the column speed goes through the shape of the polyhedral "
        "cap.", M, Y0 + fh + 0.75, CW, 0.55, size=13)
rect(s, 0, Y0 + 4.72, 13.333, 0.88, DARKRED)
text(s, "Plainly: the equilibrium is machine precision. The transient is second order, not machine precision. "
        "The full Lagrangian driver is still not mesh independent (negative result 3).",
     M, Y0 + 4.72, CW - 0.3, 0.88, size=14, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "results/self_comparison_2d_three-interface_rise.json (run_self_comparison.py --rise; README.md Results 7). "
         f"Rise from rest at h0 = {RISE2['h0_frac']:g} h_Jurin to t = {RISE2['t_end']:g} s, tau_relax = "
         f"{RISE2['tau_relax']:g} s, three-interface law with half of the low-angle friction in the liquid-gas "
         "channel. Largest difference to the 32-segment run over the whole rise, normalised by the exact "
         "equilibrium height h_Jurin (self_err_h_max; each run interpolated onto the times of the finest): "
         + ", ".join(f"{r['self_err_h_max']:.1e}" for r in r2[:-1]) + " on " + "/".join(str(r["n"]) for r in r2[:-1])
         + " segments; at the end of the run: " + ", ".join(f"{r['self_err_h_end']:.1e}" for r in r2[:-1])
         + ". Second order down to the level of the time integration. " + _n3)

# =====================================================================
# 11, 12  SELF-COMPARISON: VIDEOS (click-to-play H.264, as in deck 1)
# =====================================================================
vw = 9.25
vh = vw * 9 / 16
XV = M + vw + 0.3
_d2 = {r["n"]: r["self_err_h_max"] for r in r2}
s = content("The same rise on 2, 4, 8 and 32 segments", "Self-comparison in motion: 2D slit, mesh edges as computed")
if "video_selfcmp_2d" in MAN:
    s.shapes.add_movie(str(MEDIA / MAN["video_selfcmp_2d"]["file"]), Inches(M), Inches(Y0), Inches(vw), Inches(vh),
                       poster_frame_image=str(MEDIA / MAN["poster_selfcmp_2d"]["file"]), mime_type="video/mp4")
else:
    card(s, M, Y0, vw, vh, GREY)
    text(s, "[stub: 2D video missing; run make_deck2_media.py without --no-video]", M + 0.5, Y0, vw - 1, vh,
         size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, [
    "Segments and vertices as computed; contact vertices orange; liquid shaded.",
    "Dashed line and readout: the mean column height of each mesh. The window moves with the 32-segment run.",
    f"Largest difference over the rise: {sci(_d2[2], 1)} of h_{{Jurin}} on 2 segments "
    f"({_d2[2] * RISE2['h_J_exact'] * 1e6:.0f}" + NB + f"μm), {sci(_d2[8], 1)} on 8.",
    "The curves below are the four runs on top of each other and their difference to the finest.",
], XV, Y0 + 0.05, RIGHT - XV, 4.4, size=12.5, gap=8)
text(s, "Click the video to play: 12 s for t = 0 to 300 ms, 240 snapshots.", XV, Y0 + 4.55, RIGHT - XV, 0.6,
     size=11, color=MUTED)
notes(s, "Video rendered by make_deck2_media.py from results/self_comparison_2d_three-interface_rise_n{2,4,8,32}.npz "
         "(H.264 MP4 embedded in the file, click to play). Each panel shows one mesh at the same instant in a "
         "window centred on the mean height of the 32-segment run; the readout is the recorded mean column "
         "height V_h/A_cs and its difference to the 32-segment run in micrometres. Largest differences "
         "(self_err_h_max, units of h_Jurin): " + ", ".join(f"{n} segments {_d2[n]:.1e}" for n in (2, 4, 8)) + ".")

s = content("The same rise on 1, 2, 4 and 8 hexagonal rings", "Self-comparison in motion: 3D tube, triangle edges as computed")
if "video_selfcmp_3d" in MAN:
    s.shapes.add_movie(str(MEDIA / MAN["video_selfcmp_3d"]["file"]), Inches(M), Inches(Y0), Inches(vw), Inches(vh),
                       poster_frame_image=str(MEDIA / MAN["poster_selfcmp_3d"]["file"]), mime_type="video/mp4")
    _b3 = ("Largest difference over the rise: " + ", ".join(
        f"{sci(r['self_err_h_max'], 1)} on {r['n']} ring{'s' if r['n'] > 1 else ''}" for r in RISE3["runs"][:-1])
        + " (units of h_{Jurin}).") if RISE3 is not None else (
        "[stub: differences to the 8-ring run, results/self_comparison_3d_three-interface_hex_rise.json not "
        "available at build time]")
    bullets(s, [
        "Triangle edges as computed: 7, 19, 61 and 217 vertices; contact vertices orange.",
        "Dashed ring and readout: the mean column height of each mesh. The window moves with the 8-ring run.",
        "Boundary vertices sit on R_{w}, outside the tube radius on coarse meshes, so that P_{h}/A_{cs} = 2/R.",
        _b3,
    ], XV, Y0 + 0.05, RIGHT - XV, 4.4, size=12.5, gap=8)
    text(s, "Click the video to play: 12 s for t = 0 to 250 ms, 240 snapshots.", XV, Y0 + 4.55, RIGHT - XV, 0.6,
         size=11, color=MUTED)
    notes(s, "Video rendered by make_deck2_media.py from results/self_comparison_3d_three-interface_hex_rise_n{1,2,4,8}"
             ".npz (H.264 MP4 embedded, click to play). Window centred on the mean height of the 8-ring run; "
             "readout: recorded mean column height and its difference to the 8-ring run. " + _n3)
else:
    card(s, M, Y0, vw, vh, GREY)
    text(s, "[stub: 3D video, rise on 1, 2, 4 and 8 hexagonal rings side by side with the triangle edges drawn. "
            "The 8-ring run was still computing when this deck was built "
            "(results/self_comparison_3d_three-interface_hex_rise_n8.npz missing). Rebuild with "
            "make_deck2_media.py and build_deck2.py once it exists; the script renders the video automatically.]",
         M + 0.6, Y0, vw - 1.2, vh, size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "The meshes on 1, 2 and 4 rings at the end of their rise are on the slide before the previous one.",
         XV, Y0 + 0.05, RIGHT - XV, 1.2, size=12.5)
    notes(s, "Stub: the 3D self-comparison video needs results/self_comparison_3d_three-interface_hex_rise_n8.npz, "
             "which did not exist at build time (rings available: " + ", ".join(map(str, RINGS)) + ").")

# =====================================================================
# 13  THREE-INTERFACE MODEL
# =====================================================================
s = content("Three interfaces, each with its own energy and its own dissipation",
            "The new contact-line model: three-interface")
img(s, "fig_three_schematic", M, Y0 + 0.1, w=6.2, alt="Contact vertex with the three interfaces and their area rates")
X, W = 6.85, RIGHT - 6.85
text(s, "The contact vertex is where three interfaces are made or destroyed. Area rates per unit line "
        "length:", X, Y0, W, 0.55, size=14)
img(s, "eq_rates", X, Y0 + 0.62, max_w=W, alt="Area rates of the three interfaces")
text(s, "Each interface gets a rate-dependent energy:", X, Y0 + 1.33, W, 0.3, size=14)
img(s, "eq_gdyn", X, Y0 + 1.7, max_w=W, alt="Rate-dependent interfacial energies")
card(s, X, Y0 + 2.4, W, 0.95, ORANGE)
img(s, "eq_law", X + 0.25, Y0 + 2.54, max_w=W - 0.45, alt="Force law of the three-interface model")
bullets(s, [
    "c: wall-parallel component of the unit liquid-gas tension, obtained from the energies and the force, "
    "not from an angle.",
    "ζ_{LG} = 0 is the linear friction of deck 1. ζ_{SL} and ζ_{SV} act as a sum for a rigid wall and one "
    "direction of motion.",
    "Optional viscous-wedge law for the liquid-gas channel: ζ_{LG} = 3μ ln(L/λ) with the weight "
    "c/√(1 − c^{2}) in place of c^{2}.",
], X, Y0 + 3.5, W, 1.6, size=12.5, gap=4)
text(s, "Equivalent: Onsager's principle with", X, Y0 + 5.1, 2.2, 0.5, size=12, color=MUTED,
     anchor=MSO_ANCHOR.MIDDLE)
img(s, "eq_rayleigh", X + 2.25, Y0 + 5.07, h=0.56, alt="Rayleigh dissipation function")
notes(s, "THEORY.md Section 3c; registry key 'three-interface', InterfaceRateDissipation(gamma_lv, delta_gamma, "
         "mu, zeta_s, zeta_lv, lv_law). When the contact vertex moves at u_cl along m the three areas change "
         "at +u_cl (solid-liquid), -u_cl (solid-vapour) and c u_cl (liquid-gas) per unit line length, with "
         "c = -(g . m)/l the wall-parallel component of the unit liquid-gas tension, computed as "
         "c = ((gamma_SV - gamma_SL) - F)/gamma_LG. Each interface gets gamma_k_dyn = gamma_k + zeta_k A_k_dot/l. "
         "Force law F = (zeta_SL + zeta_SV + zeta_LG c^2) u_cl; the same law follows from Onsager's principle "
         "with the Rayleigh function. zeta_LG = 0 gives linear friction. Wedge option: zeta_LG = 3 mu ln(L/lambda), "
         "weight c/sqrt(1 - c^2) (de Gennes 1985). Notation: LG here is LV in THEORY.md, u_cl is U, F is f.")

# =====================================================================
# 14  THREE-INTERFACE: MESH INDEPENDENCE AND DECISION
# =====================================================================
s = content("Equally mesh independent, and the model to develop further", "Three-interface model: result and decision")
fw, fh = img(s, "fig_three_mesh", M, Y0 - 0.05, w=5.3, alt="Mesh independence of the three-interface law in the 2D slit")
text(s, f"Water, R = 0.5 mm, half of the low-angle friction in the liquid-gas channel. Constrained force: "
        f"largest deviation from the finest mesh {sci(SELF_T)}.", M + 0.1, Y0 + fh + 0.05, 5.1, 0.7, size=11,
     color=MUTED)
X, W = 5.95, RIGHT - 5.95
rect(s, X, Y0, W, 0.72, ORANGE)
text(s, "Decision (S. Endres, 1 October 2026): the three-interface model is the one to develop further.",
     X + 0.25, Y0, W - 0.45, 0.72, size=14.5, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
reasons = ["Same results as the single friction when ζ_{LG} = 0.",
           "Same mesh independence: the global balance holds for any contact-line law.",
           "One energy and one dissipation coefficient per interface: the form that links to molecular "
           "dynamics and to thermodynamics."]
y = Y0 + 0.87
for k, b in enumerate(reasons):
    text(s, f"0{k + 1}", X, y, 0.6, 0.35, size=16, bold=True, color=ORANGE if k % 2 == 0 else DARKRED)
    hh = 0.55 if k == 2 else 0.33
    text(s, b, X + 0.65, y + 0.03, W - 0.7, hh, size=13.5)
    y += hh + 0.08
wc = (W - 0.2) / 2
headed(s, X, Y0 + 2.36, wc, 1.98, "Molecular dynamics",
       "Contact-line friction from equilibrium contact-line fluctuations (Fernández-Toledano, Blake & "
       "De Coninck 2019). Friction grows exponentially with the solid-liquid energy in three independent "
       "sources; the barrier is 0.3 to 0.5 of the work of adhesion in the two experiments and about 1 in "
       "the MD.", ORANGE, hsize=13.5, bsize=11.5)
headed(s, X + wc + 0.2, Y0 + 2.36, wc, 1.98, "Thermodynamics",
       "Interfacial energies from the mixture / EOS model; free-energy closure of the solid-side "
       "friction ζ_{s} = ζ_{SL} + ζ_{SV}.", ORANGE, hsize=13.5, bsize=11.5)
headed(s, X, Y0 + 4.47, W, 1.2, "Not to be overstated",
       "The molecular-kinetic free-energy closure is Blake & De Coninck's, and its reading as an Arrhenius "
       "law in temperature is refuted by Blake & Batts' data (ζ/μ constant within 3" + NB + "% from 15 to "
       "55" + NB + "°C).", GREY, side="left", hsize=13.5, bsize=11.5)
notes(s, "results/mesh_independence_2d_water_three-interface.json: 2D slit, 4/6/8/12/16/24/32 segments, "
         "three-interface law with zeta_s = zeta/2 and the liquid-gas channel carrying half of the low-angle "
         "friction (lv_share 0.5, area-rate law). Constrained force: largest self-comparison deviation "
         f"{SELF_T:.1e} (README: spread 6e-5); U_h force " + ", ".join(f"{100 * r['err_h_end_vs_B']:+.2f}"
                                                                       for r in runs(T2, "energy"))
         + " %. Decision recorded in README.md, Limitations and next steps (2026-10-01). Links: Fernandez-"
         "Toledano, Blake & De Coninck 2019 (J. Colloid Interface Sci. 540, 322), friction from equilibrium "
         "contact-line fluctuations; barrier / work of adhesion: Blake & Batts 0.42 to 0.54, Long et al. 2026 "
         "0.30 to 0.36, Fernandez-Toledano MD 1.0 to 1.2 (two-parameter fit, slope 0.190 nm^2; the earlier "
         "0.48 was a zero-intercept fit from an unscaled lstsq, corrected 2026-10-05; ZETA_SCALING.md Section "
         "4.2 b, results/lit_comparison.json). "
         "Caveat: Blake & Batts 2019, zeta/mu = 290 to 297 between 15 and 55 C.")

# =====================================================================
# 15  NEGATIVE RESULT 1: NO IMPROVEMENT FROM THE EXTRA CHANNEL
# =====================================================================
keys = list(FIT)
l2_lin = [FIT[k]["l2_linear"] for k in keys]
free_share = max(FIT[k][law]["free"]["lv_share"] for k in keys for law in ("area-rate", "wedge"))
fix = {k: FIT[k]["area-rate"]["zeta_s_fixed_over_mu"]["19"] for k in keys}
l2_w = [fix[k]["l2"] for k in keys if k.startswith("water")]
l2_o = [fix[k]["l2"] for k in keys if not k.startswith("water")]
zlg_g = [fix[k]["zeta_lv"] / FIT[k]["mu"] for k in keys if k.startswith("glycerol")]
s = content("Negative result 1: the extra channel does not improve the fit",
            "Refit of all nine Heshmati & Piri / Lunowa rise datasets (Washburn model)")
fw, fh = img(s, "fig_profile", M, Y0 - 0.05, w=8.75,
             alt="Best L2 of the rise curve against the liquid-gas share of the friction, nine datasets")
X, W = 9.3, RIGHT - 9.3
stat(s, X, Y0, W, 1.45, "9 of 9",
     f"The free two-channel fit puts no weight on the liquid-gas channel (largest fitted share "
     f"{100 * free_share:.1f}" + NB + "%).", DARKRED)
stat(s, X, Y0 + 1.6, W, 1.45, f"L2 ≈ 10^{{−4}}",
     f"One friction already fits every curve: {l2_lin and min(l2_lin) * 1e4:.1f}·10^{{−4}} to "
     f"{max(l2_lin) * 1e4:.1f}·10^{{−4}}. There is nothing left to improve.", GREY)
yc = Y0 + 3.5
headed(s, M, yc, w3, 2.05, "Water: split not identifiable",
       f"Holding the solid-side friction at the literature level 19" + NB + f"μ costs only L2 ≈ 0.001 "
       f"({min(l2_w):.4f} to {max(l2_w):.4f}), far below any experimental scatter.", GREY, bsize=13)
headed(s, M + w3 + 0.26, yc, w3, 2.05, "Soltrol, glycerol: it costs",
       f"The same constraint costs L2 = {min(l2_o):.3f} to {max(l2_o):.2f}, and the ζ_{{LG}} it then needs "
       f"changes with the tube radius (glycerol: " + ", ".join(f"{z:.0f}" for z in zlg_g) + NB + "μ). "
       "The single friction is a fluid property; the redistributed one is not.", DARKRED, bsize=13)
headed(s, M + 2 * (w3 + 0.26), yc, w3, 2.05, "Caveat: surrogate data",
       "The fitted curves are model-generated surrogates of the experiment from the Lunowa et" + NB + "al. "
       "repository and appear to contain a linear law by construction. They cannot discriminate between "
       "forms of the law: raw data are needed.", ORANGE, bsize=13)
notes(s, "results/three_interface_fit.json, run_three_interface_fit.py, ZETA_SCALING.md Section 4.3. Washburn "
         "model, nine datasets; 'share' is the fraction of the low-angle friction carried by the liquid-gas "
         "channel, the total is refitted at each share. One friction: L2 = "
         + ", ".join(f"{v:.1e}" for v in l2_lin) + f". Free two-channel fit: liquid-gas share at most "
         f"{free_share:.1e} (both laws). Solid-side friction held at 19 mu (area-rate law): L2 = "
         + ", ".join(f"{fix[k]['l2']:.4f}" for k in keys) + "; zeta_LG / mu = "
         + ", ".join(f"{fix[k]['zeta_lv'] / FIT[k]['mu']:.0f}" for k in keys) + " (water x3, soltrol x3, "
         "glycerol x3). Caveat: the Lunowa CSVs are model-generated surrogates of the Heshmati & Piri "
         "experiment and their model is the linear law cos(theta_d) = cos(theta_s) - eta Ca, so the datasets "
         "contain the linear law by construction.")

# =====================================================================
# 16  NEGATIVE RESULT 2: LITERATURE CHECKS
# =====================================================================
bb = LIT["blake2019"]["branches"]["low"]
bs = LIT["blake2002"]
ol = LIT["oloughlin2013"]
zg = [FIT[k]["zeta_linear_over_mu"] for k in keys if k.startswith("glycerol")]
s = content("Negative result 2: what the published tables do not confirm",
            "Checks against the retrieved literature (tabulated numbers only, no figure digitised)")
fw, fh = img(s, "fig_lit", 0.45, Y0 - 0.08, w=12.4, alt="Three checks of the friction relation against published tables")
yc = Y0 + fh
headed(s, M, yc, w3, 1.75, "Not an Arrhenius law",
       f"ζ/μ = {min(bb['zeta_over_mu']):.0f} to {max(bb['zeta_over_mu']):.0f} from 15 to 55" + NB + "°C "
       f"(within 3" + NB + f"%), where a fixed barrier predicts a drop by a factor "
       f"{bb['fit_B_arrhenius']['pred_ratio_15_to_55']:.1f}. Temperature enters through μ(T).", GREY,
       hsize=14, bsize=12)
headed(s, M + w3 + 0.26, yc, w3, 1.75, "No molecular-volume prefactor",
       f"ζ/μ = {np.mean(bs['zeta_over_mu']):.0f} for all eight solutions (1.5 to 672 mPa" + NB + "s); the "
       f"relation with the prefactor predicts {bs['pred_B_glass_lam_zeta_over_mu'][0]:.1f} rising to "
       f"{bs['pred_B_glass_lam_zeta_over_mu'][-1]:.0f}.", DARKRED, hsize=14, bsize=12)
headed(s, M + 2 * (w3 + 0.26), yc, w3, 1.75, "Glycerol: a conflict, not definitive",
       f"Bound ζ/η ≤ {r0(min(ol['zeta_max_over_eta']))} to {r0(max(ol['zeta_max_over_eta']))} against our "
       f"fitted {r0(min(zg))} to {r0(max(zg))}. Different glass and surface state, and our data are "
       "surrogates. Moving friction between channels cannot reconcile it: the bound is on the total effect.",
       ORANGE, hsize=14, bsize=12)
notes(s, "results/lit_comparison.json (lit_comparison.py), ZETA_SCALING.md Section 4.2, lit/README.md. "
         "(a) Blake & Batts 2019, di-n-butyl phthalate on PET, low-speed branch: zeta/mu = "
         + ", ".join(f"{v:.0f}" for v in bb["zeta_over_mu"]) + " at 15/25/35/45/55 C; Arrhenius reading with "
         "one lambda predicts " + ", ".join(f"{v:.0f}" for v in bb["fit_B_arrhenius"]["pred_zeta_over_mu"])
         + ". (b) Blake & Shikhmurzaev 2002, eight water-glycerol solutions on PET: zeta/mu = 38 throughout; "
         "the relation with the v_m/lambda^3 prefactor and the glass lambda predicts "
         + ", ".join(f"{v:.1f}" for v in bs["pred_B_glass_lam_zeta_over_mu"]) + ". (c) O'Loughlin et al. 2013, "
         "glycerol-water in clean borosilicate capillaries: zeta/eta <= "
         + ", ".join(f"{v:.1f}" for v in ol["zeta_max_over_eta"]) + " for 99.5/85/70 wt %; our fits to the "
         "glycerol datasets give " + ", ".join(f"{v:.1f}" for v in zg) + " (R = 0.25, 0.5, 1 mm). Not "
         "definitive: different glass and surface state, and our glycerol curves are surrogates. With "
         "zeta = 21.3 Pa s the Washburn model misses our glycerol datasets by L2 = "
         + ", ".join(f"{ol['level_A_cost_on_our_glycerol'][k]['oloughlin_bound']:.3f}"
                     for k in ("R0.25mm", "R0.5mm", "R1mm")) + ".")

# =====================================================================
# 17  NEGATIVE RESULT 3: FULL DRIVER
# =====================================================================
TQ = [12, 14, 16, 18, 20, 22, 25, 30]
lab = {"e4": "U_{h} force, n_{x} = 4", "e6": "U_{h} force, n_{x} = 6",
       "c4": "constrained force, n_{x} = 4", "c6": "constrained force, n_{x} = 6"}
guard = [DRV[k]["n_cl_guard_events"] for k in DRV]
s = content("Negative result 3: the full Lagrangian driver is not mesh independent",
            "Weakly compressible multiphase driver (capillary_rise_2D_dynCA), water, R = 0.5 mm, 10 to 30 ms")
fw, fh = img(s, "fig_driver", M, Y0 - 0.08, w=8.45, alt="Column height of the four driver runs against the experiment")
X, W = 8.95, RIGHT - 8.95
headed(s, X, Y0, W, 1.4, "Early over-rise removed",
       "With the constrained force the over-rise of the first 8 ms (+7 to +18" + NB + "% with the U_{h} "
       "force) is gone at both resolutions.", ORANGE, side="left", hsize=14, bsize=12.5)
headed(s, X, Y0 + 1.52, W, 1.4, "Then the line is pinned",
       f"In all four runs the contact-line attachment guard pins the line ({min(guard)} to {max(guard)} "
       "events) and the column stalls 10 to 17" + NB + "% low.", DARKRED, side="left", hsize=14, bsize=12.5)
rows = [["t [ms]"] + [str(t) for t in TQ]] + [
    [lab[k]] + [pct(driver_rel(DRV[k], t), 1) for t in TQ] for k in ("e4", "e6", "c4", "c6")]
table(s, rows, M, Y0 + 3.1, [3.0] + [(CW - 3.0) / 8] * 8, row_h=0.285, bold_rows=(3, 4))
rect(s, 0, Y0 + 4.72, 13.333, 0.72, DARKRED)
text(s, "The mesh independence shown is that of the contact-line model in the small case-local solver, "
        "not yet of the multiphase driver. Next: remesh-side attachment of the contact vertex.",
     M, Y0 + 4.72, CW - 0.3, 0.72, size=13.5, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, "Column height relative to the experiment. One run each; the driver is not deterministic, about "
        "4" + NB + "% run-to-run scatter.", M, Y0 + 5.5, CW - 1.2, 0.3, size=11, color=MUTED)
notes(s, "README.md Results 6, 'Full Lagrangian driver'. cases_dynamic/capillary_rise/results/"
         "dynca_2d_water_R0.5mm_mi_*.json (nx = 4: *_smoke.json; nx = 6: *_mi_nx6_*.json; constrained force: "
         "*_cfc_*), configuration --surface-bc yl --contact-mode mobility --init-arc --delta-diff 0.05, "
         "--contact-force energy / constrained. (h_sim - h_exp)/h_exp at t = 12, 14, 16, 18, 20, 22, 25, 30 ms: "
         + "; ".join(lab[k].replace("_{", "").replace("}", "") + ": "
                     + ", ".join(f"{100 * driver_rel(DRV[k], t):+.1f}" for t in TQ) for k in ("e4", "e6", "c4", "c6"))
         + " %. L2 over the window: " + ", ".join(f"{DRV[k]['l2_h_norm']:.3f}" for k in ("e4", "e6", "c4", "c6"))
         + ". Guard events: " + ", ".join(str(DRV[k]["n_cl_guard_events"]) for k in ("e4", "e6", "c4", "c6"))
         + ". The U_h run at nx = 4 ends at the right height only because its over-rise compensates the "
         "stall. One run each, about 4 % run-to-run scatter.")

# =====================================================================
# 18  PRIOR ART
# =====================================================================
s = content("Prior art: who formulated the contact line this way first", "Provenance (THEORY.md Section 7)")
hc = 4.4
card(s, M, Y0, w3, hc, DARKRED, side="top")
text(s, "Buscaglia & Ausas 2011", M + 0.25, Y0 + 0.22, w3 - 0.45, 0.32, size=15.5, bold=True)
text(s, "Comput. Methods Appl. Mech. Engrg. 200, 3011", M + 0.25, Y0 + 0.6, w3 - 0.45, 0.3, size=11.5, color=MUTED)
text(s, ["**First to formulate the contact line this way, and to be cited as such:** interface energy with "
         "three densities, contact-line force as its shape derivative, static angle as a consequence, line "
         "dissipation, no angle in the weak form.",
         "They report reduced, not removed, mesh dependence (level-set finite elements).",
         "**Gerbeau & Lelièvre 2009:** the GNBC in a finite-element weak form."],
     M + 0.25, Y0 + 1.0, w3 - 0.45, hc - 1.1, size=13.5, gap=8)
x2 = M + w3 + 0.26
card(s, x2, Y0, w3, hc, ORANGE, side="top")
text(s, "What is ours", x2 + 0.25, Y0 + 0.22, w3 - 0.45, 0.32, size=15.5, bold=True)
text(s, "the discretisation, not the continuum model", x2 + 0.25, Y0 + 0.6, w3 - 0.45, 0.3, size=11.5, color=MUTED)
bullets(s, ["The exact gradient of a discrete energy on a moving simplicial complex (DDG).",
            "The contact vertex of the constrained problem, with the exact global balance: the equilibrium "
            "height to round-off on any mesh.",
            "The two further choices: axial contact degree of freedom, boundary polygon with the "
            "perimeter-to-area ratio of the tube.",
            "The demonstrated mesh independence (transient: second order).",
            "The three-interface dissipation law."],
        x2 + 0.25, Y0 + 1.0, w3 - 0.45, hc - 1.1, size=12.5, gap=6)
x3 = M + 2 * (w3 + 0.26)
card(s, x3, Y0, w3, hc, GREY, side="top")
text(s, "Planned", x3 + 0.25, Y0 + 0.22, w3 - 0.45, 0.32, size=15.5, bold=True)
text(s, "once the dynamic solver works", x3 + 0.25, Y0 + 0.6, w3 - 0.45, 0.3, size=11.5, color=MUTED)
text(s, ["Reproduce their spreading-droplet and total-wetting tests: they find reduced mesh dependence, "
         "the claim to test is that ours has none.",
         "**Candidates to borrow:**"], x3 + 0.25, Y0 + 1.0, w3 - 0.45, 1.6, size=13.5, gap=8)
bullets(s, ["variable γ, which gives the Marangoni force from the same gradient",
            "semi-implicit surface tension",
            "total wetting"], x3 + 0.25, Y0 + 2.42, w3 - 0.45, 1.8, size=13.5, gap=5)
text(s, "The three-interface law still has to be delimited against Shikhmurzaev's interface-formation model, "
        "the combined molecular-hydrodynamic models and Onsager formulations of the moving contact line.",
     M, Y0 + hc + 0.2, CW, 0.5, size=12, color=MUTED)
notes(s, "THEORY.md Section 7 and lit/README.md. Buscaglia & Ausas (2011), Comput. Methods Appl. Mech. Engrg. "
         "200, 3011-3025 (lit/Buscaglia2011.pdf, read in full): three-density interface energy (their Eq. 75), "
         "shape derivative as the contact-line force (Eqs. 78-81), static angle derived (Eqs. 87-90), line "
         "dissipation F = zeta V (Eqs. 92-98), discrete form (103) without an angle; Figs. 12-14 show reduced "
         "mesh dependence with zeta. Gerbeau & Lelievre (2009), Comput. Methods Appl. Mech. Engrg. 198, "
         "644-656 (lit/Gerbeau2009.pdf): GNBC in an ALE finite-element weak form, dynamic angle never computed, "
         "Navier slip on the wall, no line friction. Neither paper states the global balance or shows mesh "
         "independence. Ours in addition: equilibrium height equal to the Jurin height to round-off on every "
         "mesh (results/self_comparison_*_static.json), with the axial contact degree of freedom and the "
         "perimeter-consistent boundary polygon. Their tests to reproduce: spreading 2D droplet from 90 to 45 deg with line friction "
         "(their Section 4.4, Figs. 12-14), total wetting (Figs. 17-18), thermocapillary droplet migration "
         "(Section 3.5). The delimitation against Shikhmurzaev, Petrov & Petrov / Brochard-Wyart & de Gennes "
         "and Qian, Wang & Sheng 2006 is open (cited only, not re-read).")

# =====================================================================
# 19  SUMMARY
# =====================================================================
s = content("What is exact, what is second order, what is open", "Summary")
cols3 = [("Exact (round-off)", ORANGE,
          f"The global balance, for any law. Equilibrium column height equal to the Jurin height on every mesh: "
          f"2D, 2 to 256 segments ({sci(SC['2d_static']['h_eq_spread_rel'], 1)}); 3D, 1 to 16 rings "
          f"({sci(SC['3d_static_hex_vertical']['h_eq_spread_rel'], 1)})."),
         ("Second order", DARKRED,
          f"The transient: 2D rise, {sci(RISE2['runs'][0]['self_err_h_max'], 1)} on 2 segments to "
          f"{sci(RISE2['runs'][-2]['self_err_h_max'], 1)} on 16 against 32"
          + ("" if RISE3 is None else f"; 3D rise, {sci(RISE3['runs'][0]['self_err_h_max'], 1)} on 1 ring to "
             f"{sci(RISE3['runs'][-2]['self_err_h_max'], 1)} on 4 against 8")
          + ". The contact-line height. Θ_{Local} stays first order: a diagnostic only."),
         ("Open", GREY,
          "The full Lagrangian driver: still not mesh independent. The split of the dissipation between the "
          "channels (surrogate data cannot decide). The glycerol friction against O'Loughlin's bound.")]
for k, (h_, col, b) in enumerate(cols3):
    x = M + k * (w3 + 0.26)
    card(s, x, Y0, w3, 2.2, col, side="top")
    text(s, h_, x + 0.25, Y0 + 0.25, w3 - 0.5, 0.32, size=15.5, bold=True)
    if k == 0:
        _, eh = img(s, "eq_global_s", x + 0.25, Y0 + 0.68, max_w=w3 - 0.5, alt="Global balance")
        text(s, b, x + 0.25, Y0 + 0.76 + eh, w3 - 0.45, 1.0, size=12)
    else:
        text(s, b, x + 0.25, Y0 + 0.7, w3 - 0.45, 1.45, size=12.5 if k == 2 else 12)
text(s, "Next", M, Y0 + 2.33, 3, 0.32, size=15.5, bold=True)
nxt = [("Remesh-side attachment of the contact vertex in the multiphase driver (split the end segment "
        "instead of a guard), then repeat the mesh-independence test there.", 0.55),
       ("Raw rise data (Heshmati & Piri, O'Loughlin et" + NB + "al.) to test the form of the law and the "
        "glycerol friction.", 0.38),
       ("Reproduce the spreading-droplet and total-wetting tests of Buscaglia & Ausas; variable γ "
        "(Marangoni force), semi-implicit surface tension.", 0.38),
       ("Develop the three-interface model: solid-side friction from MD and the free-energy closure, "
        "energies from the mixture / EOS model.", 0.38)]
y = Y0 + 2.7
for k, (b, hh) in enumerate(nxt):
    col = ORANGE if k % 2 == 0 else DARKRED
    text(s, f"0{k + 1}", M, y, 0.6, 0.35, size=16, bold=True, color=col)
    text(s, b, M + 0.65, y + 0.03, CW - 0.7, hh, size=13.5)
    y += hh + 0.07
rect(s, 0, Y0 + 4.75, 13.333, 0.85, ORANGE)
text(s, "The equilibrium is exact, the transient is second order, the angle is a diagnostic, and the driver "
        "is the open problem.",
     M, Y0 + 4.75, CW - 0.6, 0.85, size=16, bold=True, italic=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Exact: the global balance of THEORY.md Section 2.4, for any mesh and any contact-line law, and the "
         "equilibrium mean column height (results/self_comparison_*_static.json): spread "
         f"{SC['2d_static']['h_eq_spread_rel']:.1e} (2D, 2 to 256 segments), "
         f"{SC['3d_static_hex_vertical']['h_eq_spread_rel']:.1e} (3D hexagonal, 1 to 16 rings), "
         f"{SC['3d_static_polar_vertical']['h_eq_spread_rel']:.1e} (3D polar). Second order: the transient "
         "(results/self_comparison_2d_three-interface_rise.json: "
         + ", ".join(f"{r['self_err_h_max']:.1e}" for r in RISE2["runs"][:-1]) + " on 2/3/4/8/16 segments against "
         f"32; results/mesh_independence_3d_water_linear-friction.json: 3 to 8 rings within {SELF3:.1e}) and "
         "the contact-line height at equilibrium. The transient is not machine precision. Open: the full "
         "Lagrangian driver (README.md Results 6), the channel split (results/three_interface_fit.json), the "
         "glycerol friction (results/lit_comparison.json). Next steps from README.md 'Limitations and next "
         "steps' and THEORY.md Section 7.")

# ----------------------------------------------------------------- write
prs.core_properties.title = "A mesh-independent contact line"
prs.core_properties.author = "Stefan C. Endres"
prs.core_properties.subject = ("Mesh-independent contact vertex, self-comparison and three-interface "
                               "contact-line model, ddgclib")
prs.save(OUT)
print("wrote", OUT, f"{OUT.stat().st_size / 2**20:.1f} MiB,", len(prs.slides._sldIdLst), "slides")
