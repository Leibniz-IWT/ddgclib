"""
fig_style.py
============

Shared Elsevier-like figure style for the equil_bubble single-bubble
manuscript.  Import and call ``apply_style()`` as the first non-import line of
every figure generator so that ALL data figures match:

  * serif body font, pinned to DejaVu Serif (see the note in ``apply_style``),
  * STIX math font,
  * consistent label / tick / title / legend sizes,
  * embedded (Type-42) fonts in the vector PDF.

Capitalisation policy for every title, axis label, legend entry and
annotation is sentence case: capitalise only the FIRST word, lowercase the
rest EXCEPT proper nouns and math symbols/units (kept verbatim).  That policy
lives in the individual generators; this module only fixes fonts and sizes.
"""
from __future__ import annotations

import os

import matplotlib as mpl
from matplotlib import font_manager as _fm

# The manuscript body font is Latin Modern Roman (pdffonts on
# tex_langmuir/main.pdf: LMRoman10/12-Regular, LMMathItalic10, LMMathSymbols10;
# the log shows T1/lmr).  TeX Live ships it as OpenType, but it is not
# registered with fontconfig, so matplotlib cannot find it by family name until
# the faces are added explicitly.
_LM_DIR = "/usr/share/texmf-dist/fonts/opentype/public/lm"
_LM_FACES = ("lmroman10-regular.otf", "lmroman10-italic.otf",
             "lmroman10-bold.otf", "lmroman10-bolditalic.otf")
_lm_registered = False


def _register_latin_modern() -> bool:
    """Add the Latin Modern Roman faces to matplotlib's font manager."""
    global _lm_registered
    if _lm_registered:
        return True
    found = False
    for face in _LM_FACES:
        path = os.path.join(_LM_DIR, face)
        if os.path.exists(path):
            try:
                _fm.fontManager.addfont(path)
                found = True
            except Exception:       # pragma: no cover - font loading is best effort
                pass
    _lm_registered = found
    return found


def apply_style() -> None:
    """Apply the shared manuscript figure style to the global rcParams."""
    _register_latin_modern()
    mpl.rcParams.update({
        "font.family": "serif",
        # Font pin (2026-09-17, supersedes the DejaVu Serif pin of 2026-09-15).
        # TARGET: the manuscript body font, Latin Modern Roman, registered from
        # TeX Live above.  CMU Serif (/usr/share/fonts/cmu/cmunrm.ttf) is the
        # same Computer Modern design and stands in where TeX Live is absent;
        # DejaVu Serif is the last resort.  mathtext "cm" is Computer Modern
        # maths, matching the LMMath* fonts of the body text far better than
        # the previous "stix".
        # WHY LATIN MODERN AND NOT CMU SERIF FIRST: the CMU TrueType faces have
        # no U+2212 MINUS SIGN.  Tick formatters emit mathtext of the form
        # \mathdefault{10^{-1}}, which is typeset in the TEXT font, so with CMU
        # Serif every log-scale tick label renders the minus as a missing-glyph
        # box (verified on fig3_salting_out).  The Latin Modern OTFs carry
        # U+2212, so the minus is correct and axes.unicode_minus can stay at
        # its default.  Cost: matplotlib embeds these CFF/OpenType faces in a
        # CID TrueType wrapper, so poppler prints "Mismatch between font type
        # and embedded font file" when reading the PDFs; ghostscript accepts
        # them and they render correctly.
        # NOTE: revisit at the achemso / Langmuir reformat, which sets another
        # body font.
        "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "figure.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 2.0,
    })


# Per-salt colour and line style, shared by every figure that overlays the
# electrolytes.  Colours are matplotlib defaults: C0 blue, C3 red, C1 orange.
# KCl was C2 (green) until 2026-10-01; red and green cannot be told apart by
# colour-blind readers, so it became orange.  The line styles make the three
# salts distinguishable without colour at all (greyscale print).  Dotted is
# deliberately left free: the figures use it for reference lines.
SALT_COLORS = {"KOH": "C0", "H2SO4": "C3", "KCl": "C1"}
SALT_LINESTYLES = {"KOH": "-", "H2SO4": "--", "KCl": "-."}


# Compact layout (2026-12-07, co-author request): every multi-panel manuscript
# figure is drawn at its final size, the achemso text width, with the lettering
# of Figures 12 and 13 (decomposition.py and force_diagnostics.py, --compact).
# Include these figures with width=\linewidth so the sizes below are the
# printed sizes.
COMPACT_WIDTH_IN = 6.5
COMPACT_LEGEND_FS = 8
COMPACT_SAVE_KW = {"bbox_inches": "tight", "pad_inches": 0.02}
COMPACT_DPI = 300


def apply_compact_style() -> None:
    """``apply_style()`` plus the final-size lettering of Figures 12 and 13."""
    apply_style()
    mpl.rcParams.update({
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": COMPACT_LEGEND_FS,
        "lines.linewidth": 1.3, "lines.markersize": 3.5,
        "axes.titlepad": 4, "axes.labelpad": 2,
    })
