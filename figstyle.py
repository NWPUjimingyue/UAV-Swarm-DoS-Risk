"""Shared figure style of the manuscript: STIX (Times) fonts, boxed axes with inward ticks and minor ticks, a light
grid behind the data, framed legends, one palette, and panel labels with a short title below the axes."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch, Rectangle, Wedge, Arc
from matplotlib.lines import Line2D

FONT = "STIXGeneral"   # Times-compatible, same family as the manuscript text and math (stix)
COL = {
    "Nominal": "#000000", "D-CBF": "#808080", "S-CBF": "#6a8cad", "J-CBF": "#274a78",
    "WC-RCBF": "#b5823e", "Proposed": "#9b2d30",
    "Learned": "#000000", "Learned+J-CBF": "#274a78", "Learned+Proposed": "#9b2d30", "PD+Proposed": "#808080",
    "ORCA-1.0": "#a99cc4", "ORCA-2.5": "#5e4f8c", "ORCA-2.5+Proposed": "#6e3f5f",
}
MARK = {"Nominal": "x", "D-CBF": "v", "S-CBF": "^", "J-CBF": "s", "WC-RCBF": "D", "Proposed": "o"}
INK = "#000000"; GRID = "#e4e4e4"; JAM = "#e9e9e9"; VOID = "#ededed"   # VOID: region where a bound exceeds one
BLUE_LIGHT = "#b4c7da"; BLUES = ["#b4c7da", "#6f8fb0", "#2b4a6f"]; GREY_TXT = "#555555"
# conflict orders 1, 2 and 3 (triadic conflicts): the blue ramp of the palette, darker for higher orders; edges for outlines
ORDER = {1: BLUES[0], 2: BLUES[1], 3: BLUES[2]}; ORDER_EDGE = {1: "#8aa3bd", 2: "#4f6f92", 3: "#253f5e"}
HO = ORDER[3]
# qualitative colours of individual UAV tracks: line colours of common numerical software without green and cyan
_TOL = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#a2142f", "#1f3a68", "#8c564b", "#666666", "#bb7a00"]


def _blend(h, g="#9a9a9a", w=0.40):
    a = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
    b = np.array([int(g[i:i + 2], 16) for i in (1, 3, 5)], float)
    c = (1 - w) * a + w * b
    return "#" + "".join(f"{int(round(v)):02x}" for v in c)


def tracks(n):
    """Muted track colours: the default line colours of numerical software, blended 35% towards grey."""
    return [_blend(_TOL[k % len(_TOL)], g="#7a7a7a", w=0.35) for k in range(n)]


CTRLS = ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]


# Sizes in points at the printed size (Elsevier: normal text 7 pt, sub/superscripts not below about 6 pt).
FS = 7.0            # legends, annotations, in-panel labels
FS_TICK = 7.5
FS_LABEL = 8.0
FS_LETTER = 8.5
# Layout: figures are drawn at their printed width, so includegraphics does not rescale them.
TW_IN = 468.0 / 72.27                # \textwidth of the single-column elsarticle layout (3p); full-width figures
LEFT, RIGHT, WSP, HSP, BOTTOM = 0.50, 0.04, 0.56, 0.68, 0.58   # rows leave room for the panel labels below the axes
LETTER_OFF = 0.36                                               # distance (in) of a panel label below its axes
PW3 = (TW_IN - LEFT - RIGHT - 2 * WSP) / 3     # panel width of the three-column grids
PH = 1.36                                       # panel height


def style():
    """Plain engineering style: boxed axes, inward ticks on all sides, no grid, framed legends, black text."""
    plt.rcParams.update({
        "font.family": FONT, "mathtext.fontset": "stix",
        "font.size": FS_LABEL, "axes.titlesize": FS, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK, "legend.fontsize": FS, "axes.linewidth": 0.7, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 3.0,
        "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "axes.spines.top": True,
        "axes.spines.right": True, "axes.titlelocation": "center", "axes.titlepad": 3, "axes.labelpad": 2,
        "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID, "grid.linewidth": 0.4, "grid.linestyle": "-",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "axes.axisbelow": True, "axes.edgecolor": INK,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "#3c3c3c", "legend.framealpha": 1.0,
        "legend.borderpad": 0.35, "legend.handlelength": 1.6, "legend.borderaxespad": 0.35, "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9, "legend.labelspacing": 0.25, "patch.linewidth": 0.5,
        "lines.linewidth": 1.0, "lines.markersize": 3.4, "text.color": "#000000",
        "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "standard", "axes.unicode_minus": True,
        "boxplot.flierprops.markersize": 2.0, "boxplot.flierprops.marker": "+",
    })


def grid3(nrows, top=0.16, bottom=BOTTOM, hspace=HSP):
    """Grid of nrows x 3 equal panels whose total width is the text width."""
    return grid(nrows, 3, PW3, PH, left=LEFT, right=RIGHT, wspace=WSP, hspace=hspace, bottom=bottom, top=top)


PW2 = (TW_IN - LEFT - RIGHT - WSP) / 2         # panel width of the two-column grids
PH2 = 2.0                                       # panel height of the two-column grids


def grid2(nrows=1, top=0.10, bottom=BOTTOM, hspace=HSP, ph=PH2):
    """Grid of nrows x 2 panels across the full text width (panel height ph; PH gives the height of the 3-column rows)."""
    return grid(nrows, 2, PW2, ph, left=LEFT, right=RIGHT, wspace=WSP, hspace=hspace, bottom=bottom, top=top)


def grid(nrows, ncols, panel_w, panel_h, left=0.42, right=0.08, bottom=0.36, top=0.2, wspace=0.42, hspace=0.42):
    """Figure with equal axes boxes (inches)."""
    W = left + ncols * panel_w + (ncols - 1) * wspace + right
    Hh = bottom + nrows * panel_h + (nrows - 1) * hspace + top
    fig = plt.figure(figsize=(W, Hh))
    axs = np.empty((nrows, ncols), object)
    for r in range(nrows):
        for c in range(ncols):
            x0 = left + c * (panel_w + wspace)
            y0 = Hh - top - (r + 1) * panel_h - r * hspace
            axs[r, c] = fig.add_axes([x0 / W, y0 / Hh, panel_w / W, panel_h / Hh])
    return fig, axs


def letter(ax, s, title=None, dx=None, dy=None, off=None):
    """Panel label "(a) Title" centered below the axes, under the axis label, as a subfigure caption.

    dx and dy are accepted for compatibility with older calls and ignored; off is the distance below the axes (in)."""
    lab = s if s.startswith("(") else f"({s})"
    if title:
        lab = f"{lab} {title}"
    o = LETTER_OFF if off is None else off
    ax.text(0.5, 0, lab, transform=ax.transAxes + matplotlib.transforms.ScaledTranslation(0, -o, ax.figure.dpi_scale_trans),
            fontsize=FS_LETTER, fontweight="normal", va="top", ha="center")


def nogrid(ax):
    """Panels that show a scene, a region or an image carry no grid."""
    ax.grid(False)


def categorical(ax, axis="x"):
    """Categorical axis: no minor ticks and no grid lines across the categories."""
    ax.tick_params(axis=axis, which="minor", bottom=False, top=False, left=False, right=False)
    (ax.xaxis if axis == "x" else ax.yaxis).grid(False)


def decades(ax, axis, lo, hi, step=1):
    """Log axis from 10**lo to 10**hi with labelled ticks every `step` decades and unlabelled ticks at the others."""
    import matplotlib.ticker as mt
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(mt.FixedLocator(10.0 ** np.arange(lo, hi + 1, step)))
    a.set_major_formatter(mt.LogFormatterMathtext())
    minor = [10.0 ** k for k in range(lo, hi + 1) if (k - lo) % step] if step > 1 else \
        [m * 10.0 ** k for k in range(lo - 1, hi + 1) for m in range(2, 10)]
    a.set_minor_locator(mt.FixedLocator(minor)); a.set_minor_formatter(mt.NullFormatter())


def void(ax, lo=1.0, axis="y", label=None, xy=None):
    """Shade the region in which a probability bound exceeds one (the bound says nothing there)."""
    (ax.axhspan if axis == "y" else ax.axvspan)(lo, 1e12, color=VOID, lw=0, zorder=0)
    (ax.axhline if axis == "y" else ax.axvline)(lo, color="#9a9a9a", lw=0.5, zorder=1)
    if label:
        ax.text(*xy, label, fontsize=FS - 0.5, color=GREY_TXT, ha="left", va="bottom", zorder=2)


def filled(c, ms=3.6):
    """Filled marker with a thin white rim, which separates it from lines and from neighbouring markers."""
    return dict(mfc=c, mec="white", mew=0.45, ms=ms + 0.5)


def hollow(c, ms=3.4):
    """Open marker (white face, coloured rim)."""
    return dict(mfc="white", mec=c, mew=0.85, ms=ms)


EBAR = dict(capsize=1.4, elinewidth=0.55, capthick=0.55)      # error bars of means and frequencies


def simplex(ax, x, y, order, s=1.0, col_i="#9b2d30", col_j="#274a78", fill="#2b4a6f", z=6, transform=None):
    """Small drawing of a conflict of the given order at (x, y): UAV i (filled dot) with one neighbor (order 1), two
    neighbors (order 2), or enclosed by the 2-simplex of three neighbors (order 3). s is the half-size, a number or
    a pair (sx, sy), in the units of `transform` (default: data coordinates)."""
    tr = ax.transData if transform is None else transform
    S = np.broadcast_to(np.asarray(s, float), (2,))        # half-sizes along x and y
    if order == 1:
        P = np.array([[0.95, 0.0]])
    elif order == 2:
        P = np.array([[0.8, 0.62], [0.8, -0.62]])
    else:
        ang = np.deg2rad([90, 210, 330]); P = np.stack([np.cos(ang), np.sin(ang)], 1)
    c0 = (np.array([-0.45, 0.0]) if order < 3 else np.zeros(2)) * S
    P = P * S
    if order == 3:
        ax.add_patch(Polygon(P + [x, y], closed=True, fc=fill, ec=col_j, lw=0.6, alpha=0.30, zorder=z, transform=tr, clip_on=False))
        ax.add_patch(Polygon(P + [x, y], closed=True, fill=False, ec=col_j, lw=0.6, zorder=z + 0.1, transform=tr, clip_on=False))
    for q in P:
        ax.plot([x + c0[0], x + q[0]], [y + c0[1], y + q[1]], color=col_j, lw=0.6, ls="-" if order < 3 else (0, (1.2, 1.0)),
                zorder=z + 0.2, transform=tr, clip_on=False)
        ax.plot([x + q[0]], [y + q[1]], "o", ms=2.3, mfc="white", mec=col_j, mew=0.7, zorder=z + 0.4, transform=tr, clip_on=False)
    ax.plot([x + c0[0]], [y + c0[1]], "o", ms=2.5, mfc=col_i, mec="white", mew=0.3, zorder=z + 0.5, transform=tr, clip_on=False)


def boxes(ax, data, positions, colors, width=0.5, fill_alpha=0.25, whis=(5, 95), lw=0.7, showfliers=True):
    """Box plots (median, quartiles, 5th-95th percentile whiskers, outliers as small crosses)."""
    for d, x, c in zip(data, positions, colors):
        bp = ax.boxplot([np.asarray(d)], positions=[x], widths=width, whis=whis, patch_artist=True, manage_ticks=False,
                        showfliers=showfliers,
                        boxprops=dict(facecolor=matplotlib.colors.to_rgba(c, fill_alpha), edgecolor=c, lw=lw),
                        whiskerprops=dict(color=c, lw=lw), capprops=dict(color=c, lw=lw),
                        medianprops=dict(color=INK, lw=1.1),
                        flierprops=dict(marker="+", markersize=2.4, markeredgecolor=c, markeredgewidth=0.5))
    return ax


def quad(ax, x, y, size=0.35, color="#9a3c3c", heading=0.0, alpha=1.0, z=6, lw=0.6):
    """Plain top-view quadrotor symbol: X frame, four open rotor circles, small hub."""
    c, s_ = np.cos(heading), np.sin(heading)
    for a in ([1, 1], [1, -1], [-1, 1], [-1, -1]):
        d = np.array([c * a[0] - s_ * a[1], s_ * a[0] + c * a[1]]) * size * 0.55
        ax.plot([x, x + d[0]], [y, y + d[1]], color=INK, lw=lw, alpha=alpha, zorder=z, solid_capstyle="butt")
        ax.add_patch(Circle((x + d[0], y + d[1]), size * 0.30, fc="none", ec=color, lw=lw, alpha=alpha, zorder=z + 0.1))
    ax.add_patch(Circle((x, y), size * 0.13, fc=color, ec="none", alpha=alpha, zorder=z + 0.2))


def jammer(ax, x, y, size=0.8, z=6, color="#5a5a5a"):
    """Jammer: plain antenna mast symbol."""
    h = 0.9 * size
    ax.plot([x, x], [y - 0.5 * h, y + 0.5 * h], color=color, lw=0.9, zorder=z, solid_capstyle="butt")
    ax.plot([x - 0.22 * size, x, x + 0.22 * size], [y + 0.75 * h, y + 0.5 * h, y + 0.75 * h], color=color, lw=0.9, zorder=z)
    ax.plot([x - 0.3 * size, x + 0.3 * size], [y - 0.5 * h, y - 0.5 * h], color=color, lw=0.9, zorder=z)


def ground_station(ax, x, y, size=0.8, z=6, color="#5a5a5a"):
    """Ground station: dish outline on a short mast."""
    ax.add_patch(Arc((x, y + 0.15 * size), 0.8 * size, 0.8 * size, theta1=200, theta2=340, color=color, lw=0.9, zorder=z))
    ax.plot([x, x], [y - 0.5 * size, y - 0.05 * size], color=color, lw=0.9, zorder=z)
    ax.plot([x - 0.3 * size, x + 0.3 * size], [y - 0.5 * size, y - 0.5 * size], color=color, lw=0.9, zorder=z)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
