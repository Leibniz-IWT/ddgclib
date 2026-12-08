#!/usr/bin/env python
"""Leibniz-IWT house-style build of the three-phase contact-line talk.

The deck is rebuilt on the departmental master carried by
``cases_mean_flow/equil_bubble/manuscript/slides/bubble_detachment_mars_iwt.pptx``
(the original departmental template is not in the repository): its slides
are dropped and new ones are laid onto the ``Inhalt`` (content) and
``1_Ende`` (title) layouts, so the IWT / Leibniz logos, the rule and the
automatic slide number are the genuine departmental assets.  Arial, title
orange EB811B, accent1 B0282C and accent6 484747 as in that deck.

Media (equations, figures, videos) come from ``make_deck_media.py``.
Notation follows ``../Three_phase_angles.pdf``.  Text markup: ``**bold**``,
``_{sub}``, ``^{sup}``.

    python cases_dynamic/capillary_rise_energy_grad/presentation/build_deck.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
RESULTS = HERE.parent / "results"
REPO = HERE.parents[2]
TEMPLATE = REPO / "cases_mean_flow/equil_bubble/manuscript/slides/bubble_detachment_mars_iwt.pptx"
OUT = HERE / "three_phase_contact_line.pptx"
MAN = json.loads((MEDIA / "manifest.json").read_text())
RED = json.loads((RESULTS / "reduced_comparison.json").read_text())

# ---------------------------------------------------------------- IWT palette
ORANGE, DARKRED, GREY = "EB811B", "B0282C", "484747"
INK, MUTED, WHITE = "1A1A1A", "6E6E6E", "FFFFFF"
CARD, CARDLINE = "F2F2F2", "C8C8C8"
SERIES_GREY, SERIES_LIGHT = "6B6B6B", "B0B0B0"      # neutral model series (figures)
FONT, MATHFONT = "Arial", "Cambria Math"
MATH_GLYPHS = "ℳ∇"                                   # not in Arial

M, RIGHT, Y0 = 0.29, 13.02, 1.25                    # content frame of the Inhalt layout
CW = RIGHT - M


def rgb(s: str) -> RGBColor:
    return RGBColor.from_string(s)


# ---------------------------------------------------------------- rich text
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
    for text, b, base in parse(s):
        for piece in re.split(f"([{MATH_GLYPHS}])", text):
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


# ---------------------------------------------------------------- presentation
prs = Presentation(str(TEMPLATE))
_layouts = prs.slide_masters[0].slide_layouts
_use = Counter(s.slide_layout.part.partname for s in prs.slides)
# the template has three identical "Inhalt" layouts; take the one its slides use
INHALT = max((lay for lay in _layouts if lay.name == "Inhalt"), key=lambda lay: _use[lay.part.partname])
ENDE = next(lay for lay in _layouts if lay.name == "1_Ende")
for sid in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)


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


# =====================================================================
#  1  TITLE                                          (departmental 1_Ende layout)
# =====================================================================
s = bare(prs.slides.add_slide(ENDE))
text(s, "Contact-line forces from the discrete wetting energy", 4.43, 1.3, 4.3, 2.0,
     size=28, bold=True, color=ORANGE)
text(s, "An exact energy-gradient model for dynamic contact angles on the simplicial "
        "complex, validated on capillary rise", 4.43, 3.0, 4.3, 1.0, size=14, bold=True)
rect(s, 4.43, 4.15, 1.3, 0.045, ORANGE)
img(s, "eq_note5", 4.43, 4.4, alt="F_b equals minus the gradient of U")
text(s, ["Stefan C. Endres", "September 2026"], 4.43, 5.15, 4.3, 0.6, size=12.5)
img(s, "fig_hero", 8.75, 1.35, w=4.3, alt="Triangulated meniscus in a capillary tube")
text(s, "Leibniz Institute for Materials Engineering (IWT), University of Bremen, Faculty "
        "of Production Engineering, Badgasteiner Straße 1, 28359 Bremen, Germany",
     4.43, 6.85, 7.6, 0.45, size=10.5, color=INK)
notes(s, "The contact-line force is computed as the exact gradient of the discrete wetting "
         "energy on the complex, F_b = -grad U. Source for everything that follows: "
         "cases_dynamic/capillary_rise_energy_grad (THEORY.md, README.md, results/).")

# =====================================================================
#  2  MOTIVATION
# =====================================================================
s = content("Two routes to the three-phase force **F**_{b}", "Motivation")
cw = (CW - 0.34) / 2
xl, xr = M, M + cw + 0.34
card(s, xl, Y0, cw, 5.15, GREY, side="top")
card(s, xr, Y0, cw, 5.15, ORANGE, side="top")
text(s, "Previous route: angle first", xl + 0.3, Y0 + 0.27, cw - 0.6, 0.35, size=15.5, bold=True)
img(s, "eq_note1", xl + 0.3, Y0 + 0.78, max_w=cw - 0.6, alt="Force from the local and equilibrium angles")
text(s, "with Θ_{Local} from the principal curvatures:", xl + 0.3, Y0 + 1.48, cw - 0.6, 0.3,
     size=13, color=MUTED)
img(s, "eq_curv", xl + 0.3, Y0 + 1.83, max_w=cw - 0.6, alt="Principal curvatures from H and K")
bullets(s, [
    "H**N**dA_{i} is exact, but Ĥ_{i} needs a division by the dual area: the pointwise step "
    "loses machine precision.",
    "No exact discrete ∫K dA is known, so the Gauss-Bonnet route stays closed.",
    "Exact only for symmetric, cap-like menisci (capillary rise, spherical droplets).",
    "Any velocity model θ(u) substituted for Θ_{Local} adds its own approximation.",
], xl + 0.3, Y0 + 2.7, cw - 0.6, 2.8, size=13.5)
text(s, "New route: energy first", xr + 0.3, Y0 + 0.27, cw - 0.6, 0.35, size=15.5, bold=True)
img(s, "eq_note5", xr + 0.3, Y0 + 0.8, alt="F_b equals minus the gradient of U")
text(s, "evaluated exactly on the complex", xr + 2.2, Y0 + 0.88, cw - 2.5, 0.3, size=13, color=MUTED)
bullets(s, [
    "Write the sharp-interface wetting energy U_{h}(**f**) as a function of the vertex "
    "positions **f**_{i}.",
    "Differentiate exactly: **F**_{b,i} = −∂U_{h}/∂**f**_{i} needs only the integrated "
    "H**N**dA_{i} and a wetted-area gradient.",
    "No K, H or κ_{1,2}, and no division by a dual area.",
    "Θ_{Local} is read off the same two vectors as a diagnostic, never used as an input.",
    "Dynamic contact-angle models enter only as contact-line friction.",
], xr + 0.3, Y0 + 1.5, cw - 0.6, 3.9, size=14)
notes(s, "Left: the earlier formulation. The integrated mean normal curvature HNdA_i is "
         "exact, but the curvature route needs the pointwise H_i = HNdA_i / dual area, and "
         "there is no exact integrated K. Right: write down the energy and differentiate it "
         "exactly on the complex; the angle becomes an output.")

# =====================================================================
#  3  CONTINUOUS PRINCIPLE
# =====================================================================
s = content("Sharp-interface wetting energy and its first variation", "Continuous principle")
img(s, "fig_schematic", M, Y0, h=5.6, alt="Contact vertex on the wall with surface pull and wetting force")
X, W = 6.85, RIGHT - 6.85
img(s, "eq_U", X, Y0 + 0.1, max_w=W, alt="Wetting energy U")
text(s, "Young's law:", X, Y0 + 0.6, 1.4, 0.3, size=14, color=MUTED)
img(s, "eq_young0", X + 1.35, Y0 + 0.6, alt="Young's law")
text(s, "First variation for a virtual displacement δ**f** of the contact line C:", X, Y0 + 1.12,
     W, 0.32, size=14)
img(s, "eq_dU", X, Y0 + 1.5, max_w=W, alt="First variation of U")
card(s, X, Y0 + 2.28, W, 0.74, ORANGE)
img(s, "eq_Fb", X + 0.25, Y0 + 2.46, max_w=W - 0.4, alt="Unbalanced Young force")
bullets(s, [
    "δA_{LG}: the surface pulls **f**_{0} along its conormal. The wall takes "
    "γ_{LG}\u00a0sin\u00a0Θ_{Local}\u00a0**n**_{w}; the in-wall part is −γ_{LG} cos\u00a0Θ_{Local} **m**.",
    "δA_{SL}: wetting more solid lowers U, giving +γ_{LG} cos\u00a0Θ_{C} **m**.",
    "No K, H or κ_{1,2} appears; Gauss-Bonnet remains a consistency check only.",
], X, Y0 + 3.25, W, 1.9, size=14)
text(s, "**m**: in-wall conormal of C pointing away from the liquid (advancing); **n**_{w}: wall "
        "normal into the fluid. Same force as the previous route, with its direction made explicit.",
     X, Y0 + 5.15, W, 0.45, size=11, color=MUTED)
notes(s, "U contains the liquid-gas area, the wetted solid area weighted by the Young relation, "
         "an optional line tension tau and the bulk terms. Its first variation at the contact "
         "line is the unbalanced Young force per unit length. During capillary rise Theta_Local "
         "> Theta_C, so the net force points along m (advancing). Sign convention: m points "
         "away from the liquid.")

# =====================================================================
#  4  DISCRETE GRADIENT
# =====================================================================
s = content("Discrete energy and its exact gradient on the complex", "Discretisation on the simplicial complex")
img(s, "eq_Uh", M, Y0 + 0.05, alt="Discrete wetting energy")
text(s, "on the liquid-gas complex ℳ with contact curve C = ∂ℳ", 6.15, Y0 + 0.1, 6.8, 0.3,
     size=13, color=MUTED)
card(s, M, Y0 + 0.55, CW, 0.95, ORANGE)
img(s, "eq_Fi", M + 0.3, Y0 + 0.7, max_w=9.45, alt="Exact gradient of the discrete energy")
text(s, "exact gradient; wall reaction removed", 10.95, Y0 + 0.78, 1.95, 0.5, size=12, bold=True,
     color=DARKRED)
rows = [
    ("01", ORANGE, "Surface pull", "integrated mean curvature", "eq_hnda",
     "The one-sided cotangent on ∂ℳ already contains the conormal pull at the contact line."),
    ("02", DARKRED, "Wetted-area gradient", "shoelace rule", "eq_asl",
     "Shoelace rule on the unrolled wall; ℓ_{i} is the dual contact-line segment of **f**_{i}. "
     "No curvature is involved."),
    ("03", ORANGE, "Young identity", "discrete, τ = 0", "eq_young",
     "The unbalanced Young force on the dual segment of **f**_{i}; Θ_{Local} is read off, "
     "never an input."),
]
for k, (n, col, lab, sub, eq, note) in enumerate(rows):
    y = Y0 + 1.65 + k * 1.35
    card(s, M, y, CW, 1.2, col)
    text(s, n, M + 0.28, y, 0.8, 1.2, size=24, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    text(s, lab, M + 1.1, y + 0.2, 2.7, 0.32, size=15, bold=True)
    text(s, sub, M + 1.1, y + 0.56, 2.7, 0.3, size=12, color=MUTED)
    img(s, eq, 4.15, y + 0.12, max_w=8.7)
    text(s, note, 4.15, y + 0.8, 8.75, 0.35, size=12, color=MUTED)
notes(s, "The force is the exact gradient of U_h; only the wall-normal part is removed by the "
         "wall reaction. 01: HNdA_i with the single cotangent on boundary edges already contains "
         "the contact-line pull (2D: the chain-end term t_next). 02: a polygon-area gradient on "
         "the developed wall defines the dual contact-line segment l_i and the direction m_i. "
         "03: Theta_Local defined from the same vectors; the identity holds to 1e-15. Finite-"
         "difference check of the gradient: 5e-11 (results/static_verification.json).")

# =====================================================================
#  5  DYNAMICS
# =====================================================================
s = content("Energy sets the force, friction sets the rate", "Dynamics")
text(s, "Contact-region momentum balance (GNBC; Qian et\u00a0al. 2003; Fullana et\u00a0al. 2024):",
     M, Y0 + 0.05, 6.2, 0.6, size=14)
img(s, "eq_gnbc", M, Y0 + 0.72, alt="GNBC momentum balance")
text(s, "β: Navier slip coefficient; ε: width of the contact region, a physical length, not a "
        "mesh parameter.", M, Y0 + 1.2, 6.2, 0.5, size=12, color=MUTED)
card(s, 6.85, Y0, RIGHT - 6.85, 1.75, ORANGE)
text(s, "Massless contact line: the mobility law", 7.15, Y0 + 0.14, 5.6, 0.32, size=14, bold=True)
img(s, "eq_mob", 7.15, Y0 + 0.58, alt="Mobility law")
text(s, "Θ_{d} is the Θ_{Local} at which friction balances the unbalanced Young force.",
     7.15, Y0 + 1.07, 5.65, 0.6, size=12.5)
text(s, "Fricke et\u00a0al. (2019): Θ_{d} changes only through the velocity gradient at the wall; the "
        "angle is a kinematic consequence, not a constitutive input.",
     M, Y0 + 1.95, CW, 0.4, size=13.5, italic=True)
tw, th_ = img(s, "eq_models", M, Y0 + 2.45, w=8.9, alt="Table of dynamic contact-angle models")
text(s, "Forward Θ_{d}(u) feeds the Washburn and spherical-cap models, inverse u_{cl}(Θ_{Local}) "
        "the DDG thin film; Ca = μu/γ_{LG}.", M, Y0 + 2.5 + th_ + 0.05, 8.95, 0.3, size=11, color=MUTED)
card(s, 9.5, Y0 + 2.45, RIGHT - 9.5, 2.88, ORANGE, side="top")
text(s, "Linear friction", 9.75, Y0 + 2.7, 3.1, 0.35, size=15.5, bold=True)
text(s, ["is the only law whose mobility form is literally the discrete force balance:",
         "ζ ℓ_{i} u_{cl,i} = **F**_{b,i}^{young} · **m**_{i}",
         "verified to 3·10^{−13} in every step of the DDG thin-film model.",
         "Cox-Voinov and Kistler describe the same dissipation with a non-linear friction."],
     9.75, Y0 + 3.15, 3.05, 2.1, size=13, gap=6)
notes(s, "The force comes from the energy, the rate from dissipation. With zeta = beta * epsilon "
         "the GNBC reduces, for a massless line, to the mobility law. Cox-Voinov and Kistler are "
         "closures of the same dissipation with a non-linear friction; in the DDG thin-film model "
         "their inverse form is used (the 'free angle' approach of Fullana et\u00a0al.): the angle is "
         "measured on the mesh, the model converts it into a contact-line speed.")

# =====================================================================
#  6  THREE MODELS
# =====================================================================
s = content("Capillary rise with three models of increasing resolution", "Test problem: capillary rise")
text(s, "All three share the column momentum balance (Poiseuille drag, plug inertia, tube radius R):",
     M, Y0 + 0.1, 7.2, 0.6, size=14)
img(s, "eq_column", 8.0, Y0 - 0.02, alt="Column momentum balance")
models = [
    ("Washburn model", "angle as a function of speed", GREY, ["eq_levA"],
     "The contact angle follows the column speed through the contact-angle law: the usual "
     "literature route.", "Tests the contact-angle law alone."),
    ("Spherical-cap model", "angle as a state variable", DARKRED, ["eq_levB"],
     "The meniscus stays a quasi-static spherical cap; its angle is driven by the mobility law. "
     "f(Θ): cap void volume over πR^{3}.", "0-D form of the Fricke et\u00a0al. (2019) kinematics."),
    ("DDG thin-film model", "discrete meniscus on the complex", ORANGE, ["eq_levC1", "eq_levC2"],
     "Interior vertices relax to the discrete Young-Laplace balance (Δp: multiplier of the "
     "volume constraint); contact vertices move at their own Θ_{Local}.",
     "2D chain (slit) and 3D triangulated cap (tube)."),
]
w3 = (CW - 2 * 0.26) / 3
for k, (name, tag, col, eqs, desc, test) in enumerate(models):
    x, y = M + k * (w3 + 0.26), Y0 + 0.9
    card(s, x, y, w3, 4.1, col, side="top")
    text(s, name, x + 0.25, y + 0.25, w3 - 0.5, 0.35, size=16, bold=True)
    text(s, tag, x + 0.25, y + 0.62, w3 - 0.5, 0.3, size=12.5, color=MUTED)
    ey = y + 1.08
    for e in eqs:
        _, eh = img(s, e, x + 0.25, ey, max_w=w3 - 0.5)
        ey += eh + 0.12
    text(s, desc, x + 0.25, ey + 0.08, w3 - 0.5, 1.6, size=13)
    text(s, test, x + 0.25, y + 3.55, w3 - 0.5, 0.45, size=12, bold=True, color=INK)
text(s, "The spherical-cap model is the converged limit of the DDG thin film; the Washburn and "
        "spherical-cap models agree to 10^{−4} in h(t) for every velocity-dependent law. Data: "
        "Heshmati & Piri (2014) as sampled by Lunowa et\u00a0al. (2022): water, soltrol and glycerol, "
        "nine fluid/radius pairs.", M, Y0 + 5.15, CW, 0.55, size=12, color=MUTED)
notes(s, "Washburn model: the angle is a function of speed. Spherical-cap model: the angle is a "
         "state variable driven by the mobility law through the cap kinematics, the 0-D version "
         "of the Fricke-Koehne-Bothe kinematic equation. DDG thin-film model: the discrete "
         "meniscus with the energy-gradient contact line, coupled to the same column balance; "
         "interior vertices are advected with the column and relax over-damped, Delta p enforces "
         "V-dot = A_cs h-dot exactly. For a 2D slit a = R/2 and mu_2 = 2/3 mu give identical "
         "dynamics.")

# =====================================================================
#  7  VERIFICATION
# =====================================================================
s = content("Exact where it must be, first order where geometry limits", "Verification")
stats = [
    ("5·10^{−11}", ORANGE, "**F**_{b,i} = −∂U_{h}/∂**f**_{i} against finite differences with "
     "Richardson extrapolation (3D cap in a tube, with line tension; FD-limited). 2D chain: "
     "2.5·10^{−12}."),
    ("2·10^{−16}", DARKRED, "Planar interface on a flat wall, Θ = 5-150°: cos\u00a0Θ_{Local} and the "
     "Young force exact; wall-normal leak exactly 0."),
    ("7·10^{−16}", GREY, "Translation invariance Σ_{i} H**N**dA_{i} = 0 on a rough open cap."),
    ("rate 1", ORANGE, "Curved meniscus: Θ_{Local} → Θ at first order, the chord angle of the "
     "boundary edges (2D arc 1.00, 3D cap 0.93-0.98)."),
]
for k, (v, col, d) in enumerate(stats):
    y = Y0 + k * 1.37
    card(s, M, y, 6.35, 1.2, col)
    text(s, v, M + 0.27, y, 2.0, 1.2, size=24, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, d, M + 2.35, y + 0.08, 3.85, 1.05, size=12.5, anchor=MSO_ANCHOR.MIDDLE)
img(s, "fig_static_convergence", 6.95, Y0, w=6.0, alt="Convergence of the discrete contact angle")
text(s, "The first-order error is geometric (chord versus tangent of the polyhedral surface), "
        "not an operator error: the force stays the exact gradient of U_{h}.",
     6.95, Y0 + 4.75, 6.05, 0.8, size=12, color=MUTED)
notes(s, "Numbers from results/static_verification.json. The planar case is the discrete "
         "statement that cos Theta_Local equals the dot product of the two discrete normals at "
         "the contact edge. On curved meshes Theta_Local is the chord angle, hence first order; "
         "spacing the 3D rings along the meridian keeps the rate near 1.")

# =====================================================================
#  8  REDUCED MODELS, WATER
# =====================================================================
KICK_AB = "Results: Washburn and spherical-cap models"
s = content("One friction coefficient reproduces rise and angle", KICK_AB)
text(s, "Water in a tube of radius R = 0.5 mm (Heshmati & Piri 2014). One parameter per "
        "contact-angle law, fitted to h(t) only.", M, Y0, CW, 0.32, size=14, color=MUTED)
img(s, "fig_reduced_water", 0.45, Y0 + 0.42, w=12.4, alt="Rise height and dynamic angle for four contact-angle laws")
msgs = [
    (SERIES_LIGHT, "**Static** Θ_{C} over-predicts the rise (L2 = 0.043): the dynamic angle matters."),
    (DARKRED, "**Kistler** (no parameter) is too slow; **Cox-Voinov** fits h(t) (L2 = 0.005) but "
              "misses the early Θ_{d}."),
    (ORANGE, "**Linear friction**: one ζ fits h(t) (L2\u00a0=\u00a03·10^{−4}) and predicts the measured "
             "Θ_{d}(t) (L2\u00a0=\u00a03·10^{−3})."),
]
for k, (col, m_) in enumerate(msgs):
    x = M + k * (w3 + 0.26)
    card(s, x, Y0 + 4.75, w3, 0.95, col)
    text(s, m_, x + 0.27, Y0 + 4.75, w3 - 0.45, 0.95, size=13, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Washburn-model curves; the spherical-cap model is identical to four digits for every "
         "velocity-dependent law (results/reduced_comparison.json). The friction coefficient is "
         "fitted to h(t) only, yet the predicted dynamic angle follows the measured angle; that "
         "is the physical check of the model.")

# =====================================================================
#  9  NINE DATASETS  (native chart, log axis)
# =====================================================================
s = content("All nine datasets: one ζ per fluid, scaling with viscosity", KICK_AB)
keys = ["water_R0.375mm", "water_R0.5mm", "water_R0.65mm", "soltrol_R0.375mm", "soltrol_R0.5mm",
        "soltrol_R0.65mm", "glycerol_R0.25mm", "glycerol_R0.5mm", "glycerol_R1mm"]
cd = CategoryChartData(number_format="0.0E+0")
cd.categories = [k.split("_R")[0] + "\n" + k.split("_R")[1].replace("mm", "") for k in keys]
styles = [("static angle", "static", SERIES_LIGHT, XL_MARKER_STYLE.CIRCLE),
          ("Cox-Voinov (fit)", "cox-voinov", DARKRED, XL_MARKER_STYLE.DIAMOND),
          ("Kistler", "kistler", SERIES_GREY, XL_MARKER_STYLE.TRIANGLE),
          ("linear friction (fit)", "linear-friction", ORANGE, XL_MARKER_STYLE.SQUARE)]
for name, key, _, _ in styles:
    cd.add_series(name, [RED[k]["models"][key]["A"]["l2_h"] for k in keys])
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(M), Inches(Y0), Inches(8.9),
                        Inches(5.65), cd).chart
ch.font.name, ch.font.size = FONT, Pt(11)
ch.has_title = True
ch.chart_title.text_frame.text = "Washburn model against experiment, by fluid and tube radius [mm]"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
ch.legend.font.size = Pt(12)
for ser, (_, _, col, mk) in zip(ch.plots[0].series, styles):
    ser.smooth = False
    ser.format.line.fill.background()
    ser.marker.style, ser.marker.size = mk, 10
    if mk == XL_MARKER_STYLE.TRIANGLE:                     # hollow, so Cox-Voinov shows through
        ser.marker.size = 12
        ser.marker.format.fill.background()
        ser.marker.format.line.width = Pt(1.75)
    else:
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
    ser.marker.format.line.color.rgb = rgb(col)
va = ch.value_axis
scaling = va._element.find(qn("c:scaling"))
scaling.insert(0, scaling.makeelement(qn("c:logBase"), {"val": "10"}))
va.minimum_scale, va.maximum_scale = 1e-5, 1.0
va.crosses = XL_AXIS_CROSSES.MINIMUM
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0E+0", False
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("E3E3E3")
va.major_gridlines.format.line.width = Pt(0.5)
va.format.line.fill.background()
va.has_title = True
va.axis_title.text_frame.text = "normalised L2 error of h(t)"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.category_axis.has_major_gridlines = False
ch.category_axis.format.line.color.rgb = rgb(CARDLINE)
X, W = 9.45, RIGHT - 9.45
text(s, "Fitted ζ (Pa s)", X, Y0 + 0.05, W, 0.35, size=15.5, bold=True)
for k, (f, v, r) in enumerate([("water", "0.031-0.048", "ζ/μ = 28-44"),
                               ("soltrol", "0.150-0.157", "ζ/μ = 58-60"),
                               ("glycerol", "86-91", "ζ/μ = 85-90")]):
    y = Y0 + 0.55 + k * 1.12
    card(s, X, y, W, 0.95, ORANGE)
    text(s, f, X + 0.27, y + 0.1, 1.3, 0.28, size=12, color=MUTED)
    text(s, r, X + 1.6, y + 0.1, W - 1.75, 0.28, size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    text(s, v, X + 0.27, y + 0.42, W - 0.4, 0.45, size=21, bold=True)
text(s, "ζ scales with the viscosity and is nearly radius independent for soltrol and glycerol. "
        "Cox-Voinov needs ln(L/λ) between 3 and 18. Imposing the measured Θ(t) gives "
        "L2 between 1·10^{−4} and 5·10^{−4}: the one-parameter friction law is as good as the measured angle itself.",
     X, Y0 + 3.85, W, 1.8, size=12.5)
notes(s, "Normalised L2 of h(t) against the measured rise, Washburn model, all nine Heshmati-Piri / "
         "Lunowa datasets (results/reduced_comparison.json). Linear friction reaches 1-3e-4 on "
         "every dataset with one fitted zeta; Cox-Voinov with fitted ln(L/lambda) 3e-3 to 3e-2; "
         "Kistler without parameter 5e-3 to 6e-2; the static angle 2e-2 to 1.3e-1.")

# =====================================================================
# 10  DDG THIN FILM
# =====================================================================
KICK_C = "Results: DDG thin-film model"
s = content("DDG thin film with the energy-gradient contact line", KICK_C)
img(s, "fig_levelC", M, Y0 - 0.05, h=5.35, alt="Rise height and discrete contact angle, DDG thin film in 2D and 3D")
text(s, "Water, R = 0.5 mm, linear friction with the fitted ζ; Θ_{Local} is read off the mesh.",
     M + 0.1, Y0 + 5.42, 7.3, 0.3, size=11, color=MUTED)
X, W = 7.85, RIGHT - 7.85
cols = [1.85, 0.75, 1.67, 0.9]
data = [
    ["2D water", "0.014", "10.75 / 10.80°", "+1.3\u00a0%"],
    ["2D soltrol", "0.015", "9.79 / 9.79°", "+1.1\u00a0%"],
    ["2D glycerol", "0.012", "5.63 / 5.63°", "+0.6\u00a0%"],
    ["3D water, 6 rings", "0.042", "10.54 / 10.80°", "+3.8\u00a0%"],
    ["3D water, 8 rings", "0.033", "10.61 / 10.80°", "+3.0\u00a0%"],
    ["3D soltrol, 6 rings", "0.040", "9.79 / 9.79°", "+2.6\u00a0%"],
    ["3D glycerol, 6 rings", "0.031", "5.63 / 5.63°", "+1.1\u00a0%"],
]
gf = s.shapes.add_table(len(data) + 1, 4, Inches(X), Inches(Y0), Inches(W), Inches(0.33 * 8))
tbl = gf.table
tblPr = gf._element.graphic.graphicData.tbl.tblPr
tblPr.set("firstRow", "0")
tblPr.set("bandRow", "0")
sid = tblPr.find(qn("a:tableStyleId"))
if sid is not None:
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # No Style, No Grid
for j, cw_ in enumerate(cols):
    tbl.columns[j].width = Inches(cw_)
for i, row in enumerate([["run", "L2 h", "Θ_{Local} end sim / exp", "h end"]] + data):
    tbl.rows[i].height = Inches(0.33)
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
        add_runs(tf.paragraphs[0], t, size=11, color=WHITE if i == 0 else INK, bold=i == 0)
card(s, X, Y0 + 2.95, W, 2.05, ORANGE)
text(s, "Checked in every step", X + 0.3, Y0 + 3.12, W - 0.5, 0.32, size=14, bold=True)
bullets(s, [
    "Young-Laplace residual of the meniscus: 10^{−6} to 10^{−3}",
    "energy chain-rule closure: 10^{−10} to 10^{−7}",
    "ζ ℓ_{i} u_{cl} = **F**_{b,i}^{young} · **m**_{i} to 3·10^{−13} while the line moves",
], X + 0.3, Y0 + 3.6, W - 0.55, 1.35, size=12.5)
notes(s, "Full experimental window from 5 % of the final rise (results/meniscus_summary.json). "
         "The L2 of h against the experiment is almost entirely the mesh error: it equals the L2 "
         "against the spherical-cap model, the converged limit of the same physics. The final "
         "angles match the measured ones; the early 3D transient is the relaxation of the "
         "initial cap.")

# =====================================================================
# 11  VIDEOS
# =====================================================================
s = content("The DDG thin film in motion", KICK_C)
vw, vh = 6.2, 6.2 * 648 / 1152
caps = [("video_levelC_2d.mp4", "poster_levelC_2d.png",
         "**2D slit**, 24 chain segments. The contact vertices (orange) move along the wall with "
         "the linear-friction law at their own Θ_{Local}; interior vertices relax to the discrete "
         "Young-Laplace balance."),
        ("video_levelC_3d.mp4", "poster_levelC_3d.png",
         "**3D tube**, 6 hex rings (127 vertices). Surface pull from the cotangent H**N**dA_{i} "
         "with one-sided boundary edges; the contact ring ∂ℳ slides along the wall.")]
for k, (v, p, cap) in enumerate(caps):
    x = M + k * (vw + CW - 2 * vw)
    s.shapes.add_movie(str(MEDIA / v), Inches(x), Inches(Y0 + 0.05), Inches(vw), Inches(vh),
                       poster_frame_image=str(MEDIA / p), mime_type="video/mp4")
    text(s, cap, x, Y0 + vh + 0.25, vw, 1.1, size=13)
text(s, "Water, R = 0.5 mm, ζ = 0.031 Pa s. Each clip covers t = 3-290 ms, about 30 times slower "
        "than real time. Click a video to play.", M, Y0 + 5.2, CW, 0.3, size=12, color=MUTED)
notes(s, "Videos are H.264 MP4 embedded in the file. Rendered from results/*_video_snapshots.npz "
         "by presentation/make_deck_media.py; the readout shows the discrete angle against the "
         "measured one.")

# =====================================================================
# 12  CONVERGENCE
# =====================================================================
s = content("Mesh convergence and what limits the accuracy", KICK_C)
_, fh = img(s, "fig_levelC_convergence", M, Y0, w=7.9,
            alt="DDG thin-film error against the spherical-cap model versus mesh size")
text(s, "Error against the spherical-cap model over the fastest 10\u00a0% of the rise "
        "(t = 3.2-32 ms). Observed rates in h: 0.94 (2D), 0.81 (3D).",
     M + 0.1, Y0 + fh + 0.1, 7.7, 0.5, size=12, color=MUTED)
X, W = 8.5, RIGHT - 8.5
blocks = [("Why first order", ORANGE, 1.3,
           "u_{cl} is driven by Θ_{Local}, the chord angle of the boundary edges (verification slide)."),
          ("Consequence", DARKRED, 2.05,
           "At practical resolution the geometric error (1-3\u00a0% in the final h) exceeds the "
           "spread between the good contact-angle laws. Model discrimination belongs to the "
           "Washburn and spherical-cap models, or needs a finer or curved-boundary mesh."),
          ("Remedy", GREY, 1.55,
           "A circular-arc reconstruction of the boundary edges makes Θ_{Local} second order; the "
           "force principle is unchanged.")]
y = Y0
for h_, col, hh, b in blocks:
    card(s, X, y, W, hh, col)
    text(s, h_, X + 0.28, y + 0.15, W - 0.45, 0.32, size=15, bold=True)
    text(s, b, X + 0.28, y + 0.55, W - 0.45, hh - 0.6, size=13)
    y += hh + 0.15
notes(s, "results/meniscus_summary.json, convergence_2d / convergence_3d. The 4-ring 3D run "
         "repeated with the per-vertex hyperct/ddgclib operator gives identical numbers, so the "
         "operator is not the limitation; the geometry of the polyhedral boundary is.")

# =====================================================================
# 13  SUMMARY
# =====================================================================
s = content("What is exact, what converges, what is modelled", "Summary")
cols3 = [("Exact (round-off)", ORANGE,
          "**F**_{b,i} = −∂U_{h}/∂**f**_{i}; the discrete Young identity; Θ_{Local} and force on "
          "planar interfaces; linear friction ≡ discrete force balance."),
         ("First order", DARKRED,
          "Θ_{Local} on curved polyhedral menisci (chord angle), so the DDG thin film converges to "
          "the spherical-cap model at first order, in 2D and 3D."),
         ("Modelled", GREY,
          "Only the dissipation (ζ, ln L/λ, ...). One ζ per fluid reproduces all nine rise curves "
          "(L2\u00a0=\u00a0(1-3)·10^{−4}) and predicts Θ_{d}(t).")]
for k, (h_, col, b) in enumerate(cols3):
    x = M + k * (w3 + 0.26)
    card(s, x, Y0, w3, 1.75, col, side="top")
    text(s, h_, x + 0.25, Y0 + 0.25, w3 - 0.5, 0.32, size=15.5, bold=True)
    text(s, b, x + 0.25, Y0 + 0.7, w3 - 0.5, 1.3, size=13.5)
text(s, "Next", M, Y0 + 2.05, 3, 0.32, size=15.5, bold=True)
nxt = ["Second-order Θ_{Local} through a curved (circular-arc) reconstruction of the boundary edges.",
       "Contact vertices in the multiphase Lagrangian solver as a GNBC on dual cells: in-wall "
       "**F**_{b,i} plus the friction −ζ ℓ_{i} **u**_{i}. A first 2D coupling (Young-Laplace "
       "pressure on the surface half-cells, mobility-law contact vertices) tracks the measured "
       "rise to within 3 to 8\u00a0% at 30 ms; longer windows are still limited by the "
       "collocated pressure flux.",
       "Replace the sharp-interface U by thermodynamic or MD-derived energies: **F**_{b} = −∇U_{h} "
       "accepts any U."]
y = Y0 + 2.5
for k, b in enumerate(nxt):
    col = ORANGE if k % 2 == 0 else DARKRED
    text(s, f"0{k + 1}", M, y, 0.6, 0.35, size=16, bold=True, color=col)
    hh = 0.85 if k == 1 else 0.4
    text(s, b, M + 0.65, y + 0.02, CW - 0.7, hh, size=13.5)
    y += hh + 0.12
rect(s, 0, Y0 + 4.75, 13.333, 0.85, ORANGE)
text(s, "The force is exact, the angle is geometry, and only the dissipation is modelled.",
     M, Y0 + 4.75, CW - 0.6, 0.85, size=17, bold=True, italic=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Exact: everything that follows from differentiating U_h. First order: the angle geometry "
         "on a polyhedral surface. Modelled: the dissipation only. The full-solver number refers "
         "to capillary_rise_2D_dynCA.py with --surface-bc yl --contact-mode mobility (README "
         "section 5); the driver has a 4 % run-to-run scatter.")

# ----------------------------------------------------------------- write
prs.core_properties.title = "Contact-line forces from the discrete wetting energy"
prs.core_properties.author = "Stefan C. Endres"
prs.core_properties.subject = "Energy-gradient three-phase contact line, ddgclib"
prs.save(OUT)
print("wrote", OUT, f"{OUT.stat().st_size / 2**20:.1f} MiB,", len(prs.slides._sldIdLst), "slides")
