"""Fig. 9: one physics-engine run (MuJoCo), 1 x 3 equal panels with a key of the eight vehicles above them.

The three renderings are written by mujoco_swarm.render_figure (MuJoCo offscreen renderer): (a) the flown paths of
Proposed, (b) those of D-CBF, both over 30 s, and (c) the first contact of two D-CBF vehicles, whose names and touching
rotors are marked. The key shows the eight vehicles in their rendering colours.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import figstyle as fs
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Circle

PANELS = ("engine_a.png", "engine_b.png", "engine_c.png")
# rendering colours of UAVs 1..8 (mujoco_swarm.COLORS)
RGB = [(0.70, 0.20, 0.20), (0.16, 0.36, 0.62), (0.80, 0.52, 0.10), (0.36, 0.62, 0.86),
       (0.45, 0.30, 0.60), (0.80, 0.44, 0.60), (0.55, 0.40, 0.25), (0.40, 0.40, 0.40)]
# close-up (c): image coordinates (pixels of the 828 x 622 rendering) of the cores of the contacting UAVs 4 and 8 and
# of the touching rotors, read off the rendering
C_UAV4, C_UAV8, C_CONTACT = (387, 277), (438, 345), (414, 301)


def _scale(xy, img):
    """Pixel coordinates of the 828 x 622 rendering to those of the image actually loaded."""
    h, w = img.shape[:2]
    return xy[0] * w / 828.0, xy[1] * h / 622.0


def draw(path, folder=os.path.join(HERE, "figs")):
    fs.style()
    W = fs.TW_IN
    side, gap = 0.03, 0.10
    pw = (W - 2 * side - 2 * gap) / 3; ph = pw * 0.75        # renderings are 4:3
    key_h, let_h = 0.26, 0.25
    H = key_h + ph + let_h
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_axes([(side + k * (pw + gap)) / W, let_h / H, pw / W, ph / H]) for k in range(3)]

    # ---- key of the eight vehicles (rendering colours)
    kax = fig.add_axes([0, (H - key_h) / H, 1, key_h / H]); kax.set_axis_off()
    kax.set_xlim(0, W * 72); kax.set_ylim(0, key_h * 72); kax.set_aspect("equal")
    x0 = (W * 72 - 8 * 50) / 2 + 8
    for i in range(8):
        xc, yc = x0 + 50 * i, key_h * 72 * 0.5
        fs.quad(kax, xc, yc, size=10.0, color=RGB[i], lw=0.5)
        kax.text(xc + 9, yc, f"UAV {i + 1}", fontsize=fs.FS, va="center", ha="left")

    # ---- renderings
    for k, name in enumerate(PANELS):
        ax = axs[k]
        img = mpimg.imread(os.path.join(folder, name))
        ax.imshow(img, interpolation="none")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color(fs.INK)
        if k == 2:
            u4, u8, ct = (_scale(c, img) for c in (C_UAV4, C_UAV8, C_CONTACT))
            h, w = img.shape[:2]
            box = dict(fc="white", ec=fs.INK, lw=0.4, pad=1.2)
            line = dict(arrowstyle="-", lw=0.6, color=fs.INK, shrinkA=1, shrinkB=0)
            ax.annotate("UAV 4", xy=u4, xytext=(0.16 * w, 0.22 * h), fontsize=fs.FS, ha="center", va="center",
                        arrowprops=line, bbox=box)
            ax.annotate("UAV 8", xy=u8, xytext=(0.80 * w, 0.78 * h), fontsize=fs.FS, ha="center", va="center",
                        arrowprops=line, bbox=box)
            ax.add_patch(Circle(ct, 0.035 * w, fc="none", ec=fs.INK, lw=0.9, zorder=6))
            ax.annotate("rotor contact", xy=(ct[0] + 0.035 * w, ct[1]), xytext=(0.80 * w, 0.40 * h), fontsize=fs.FS,
                        ha="center", va="center", arrowprops=line, bbox=box)
        fs.letter(ax, "abc"[k], ["Proposed, paths over 30 s", "D-CBF, paths over 30 s", "D-CBF, first contact"][k], off=0.06)
    fig.savefig(path)
    return fig
