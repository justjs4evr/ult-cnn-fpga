"""Shared helpers for figB: mm-based drawing canvas with Noto Sans CJK KR."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
from matplotlib.lines import Line2D
import numpy as np
import subprocess
from matplotlib import font_manager
for _f in ("texgyreheros-regular.otf","texgyreheros-bold.otf"):
    font_manager.fontManager.addfont(subprocess.check_output(["kpsewhich",_f]).decode().strip())

plt.rcParams.update({
    "font.family": "TeX Gyre Heros",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "savefig.dpi": 200,
    "image.composite_image": False,
})

# 공통 팔레트 (원본 계열: 남색 / 파랑 / 청록 / 주황 / 보라)
NAVY = "#1B2A41"
BLUE = "#0072B2"
TEAL = "#00876A"
ORANGE = "#C26A00"
PURPLE = "#A0527F"
RED = "#C04E00"
GRAY = "#5F6B78"
LGRAY = "#F2F2F2"
F_NAVY = "#EEF3F9"
F_BLUE = "#E6F1F8"
F_TEAL = "#E2F3EE"
F_ORANGE = "#FDF1DC"
F_YELLOW = "#FDF2CC"
F_RED = "#FCEFEF"
F_PURPLE = "#F6F2FA"
F_CHIP = "#F3F6F9"

MM = 1 / 25.4


def canvas(w_mm, h_mm):
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(h_mm, 0)  # y grows downward, units = mm
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, ec=NAVY, fc="white", lw=0.8, r=1.2, ls="-", z=2):
    style = f"round,pad=0,rounding_size={r}" if r > 0 else "square,pad=0"
    p = FancyBboxPatch((x, y), w, h, boxstyle=style, ec=ec, fc=fc, lw=lw,
                       ls=ls, zorder=z, joinstyle="round")
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=7, weight="normal", color=NAVY, ha="center",
        va="center", z=5, family=None, ls=1.25, **kw):
    t = ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
                ha=ha, va=va, zorder=z, linespacing=ls, **kw)
    if family:
        t.set_family(family)
    return t


def head(ax, p_from, p_to, color, size=1.6, z=4):
    """Solid triangular arrow head with tip at p_to."""
    (x0, y0), (x1, y1) = p_from, p_to
    d = np.array([x1 - x0, y1 - y0], float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tip = np.array([x1, y1])
    base = tip - d * size
    pts = [tip, base + n * size * 0.42, base - n * size * 0.42]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=color, lw=0.3, zorder=z))
    return base


def arrow(ax, pts, color=NAVY, lw=0.9, ls="-", hs=1.6, z=3, heads=True):
    """Polyline through pts (mm). Arrow head at the last point."""
    pts = [np.array(p, float) for p in pts]
    if heads:
        base = head(ax, pts[-2], pts[-1], color, size=hs, z=z + 1)
        line = pts[:-1] + [base]
    else:
        line = pts
    xs = [p[0] for p in line]
    ys = [p[1] for p in line]
    ax.add_line(Line2D(xs, ys, color=color, lw=lw, ls=ls, zorder=z,
                       solid_capstyle="butt", dash_capstyle="butt",
                       solid_joinstyle="miter"))


def save(fig, name):
    fig.savefig(f"{name}.pdf")
    fig.savefig(f"{name}.png", dpi=200)
    plt.close(fig)
