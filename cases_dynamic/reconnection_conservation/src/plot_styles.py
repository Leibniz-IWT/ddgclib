"""Shared matplotlib style for figures written for Stefan.

Copy this file to ``<report>/figures/plot_styles.py`` when the project has no
style file yet, then import it from every plot script::

    from plot_styles import apply_style, plot_experiment, set_size_pt
    apply_style()

Encodes rules F2 to F6 of the technical-writing skill: orange first, then
blue, then the rest of the ``tab`` set. Every line gets its own line style.
Experimental data are markers with error bars and are never joined by a line.
"""

from __future__ import annotations

import colorsys
from typing import Any

import matplotlib as mpl
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.container import ErrorbarContainer
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

# Presentation colors (exact RGB requested by the user).
COLOR_BLUE: tuple[float, float, float] = (0.1216, 0.4667, 0.7059)
COLOR_ORANGE: tuple[float, float, float] = (1.0, 0.498, 0.0)

# Orange, blue, then the rest. Red comes last so that red and green only meet
# in plots with ten series (F16). Use REFERENCE for baselines (F19).
PALETTE: list[str] = [
    "tab:orange", "tab:blue", "tab:green", "tab:purple", "tab:brown",
    "tab:pink", "tab:olive", "tab:cyan", "tab:gray", "tab:red",
]
REFERENCE: str = "black"
LINESTYLES: list[Any] = [
    "-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)),
    (0, (5, 2, 1, 2, 1, 2)), (0, (8, 2)), (0, (2, 2)),
]
MARKERS: list[str] = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]


def apply_style(context: str = "paper", font_size: float | None = None) -> None:
    """Set the color and line style cycle and sensible defaults.

    ``context="paper"``: serif text at 9 pt for reports and manuscripts. Create
    the figure at its final width with ``set_size_pt`` so the size is true.
    ``context="slides"``: sans-serif text at 16 pt and thicker lines (P8).
    ``font_size`` overrides the default size of the context.
    """
    slides = context == "slides"
    mpl.rcParams.update({
        "axes.prop_cycle": cycler(color=PALETTE) + cycler(linestyle=LINESTYLES),
        "lines.linewidth": 2.6 if slides else 1.6,
        "lines.markersize": 9 if slides else 5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.family": "sans-serif" if slides else "serif",
        "font.size": font_size or (16 if slides else 9),
        "mathtext.fontset": "dejavusans" if slides else "cm",
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    })


def set_size_pt(width_pt: float, aspect: float = 0.62) -> tuple[float, float]:
    """Return a figsize in inches for a LaTeX width given in points."""
    width_in = width_pt / 72.27
    return width_in, width_in * aspect


def plot_experiment(
    ax: Axes, x: ArrayLike, y: ArrayLike, *,
    yerr: ArrayLike | None = None, xerr: ArrayLike | None = None,
    index: int = 0, **kwargs: object,
) -> ErrorbarContainer:
    """Plot experimental data as unconnected markers with optional error bars.

    ``index`` picks the marker and color so that data set ``index`` matches
    model line ``index`` drawn with the default cycle.
    """
    style: dict[str, Any] = {
        "linestyle": "none",
        "marker": MARKERS[index % len(MARKERS)],
        "color": PALETTE[index % len(PALETTE)],
        "markerfacecolor": "none",
        "capsize": 2.5,
    }
    style.update(kwargs)
    return ax.errorbar(x, y, yerr=yerr, xerr=xerr, **style)


def shade(color: ColorType, factor: float) -> tuple[float, float, float]:
    """Lighten (factor > 1) or darken (factor < 1) a color for depth cues."""
    h, lightness, s = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(h, min(1.0, max(0.0, lightness * factor)), s)
