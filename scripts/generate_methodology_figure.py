"""Generate a publication-grade vector methodology figure for the arXiv preprint
and journal manuscript:
    Artifact-Aware Cross-Subject EEG Locomotion Decoding

Outputs (vector + high-resolution raster):
    - figures/fig_methodology_publication.pdf  (lossless vector, embedded TrueType)
    - figures/fig_methodology_publication.svg  (editable vector)
    - figures/fig_methodology_publication.png  (600 DPI print-ready raster)

All signal-processing response curves (825-tap Hamming FIR bandpass 1-40 Hz,
50 Hz zero-phase notch filter) are computed mathematically via scipy.signal.
Conceptual schematics (EEG waveforms, PSD profile, CSP bilateral dipole pattern,
downstream analysis mini-glyphs) are clearly illustrative and contain no
fabricated empirical metrics.
"""

from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Rectangle,
    Circle,
    Ellipse,
    Polygon,
    PathPatch,
    Wedge,
)
from matplotlib.path import Path as MplPath
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe


# ---------------------------------------------------------------------------
# Global publication typography & vector export settings
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,        # TrueType embedding (editable, crisp in arXiv PDF)
    "ps.fonttype": 42,
    "svg.fonttype": "none",    # Preserve selectable text in SVG
    "axes.unicode_minus": True,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

# Canvas dimensions (inches) — designed for crisp legibility when scaled to
# full text width (~6.3 in on A4 / ~7.0 in on double-column arXiv template).
FIG_W, FIG_H = 14.0, 8.8

# Cohesive, colorblind-safe, muted academic palette
C_TEXT      = "#1E293B"   # Deep charcoal slate
C_MUTED     = "#475569"   # Secondary body text
C_LIGHT_TXT = "#64748B"   # Captions & axis labels
C_BORDER    = "#CBD5E1"   # Subtle dividers
C_WHITE     = "#FFFFFF"

# Stage accent palettes (accent, soft_bg, border)
S1_ACC, S1_BG, S1_BD = "#1E3A5F", "#F4F7FB", "#94AFCB"   # Slate Navy
S2_ACC, S2_BG, S2_BD = "#0F6B75", "#F1F8F9", "#81BCC3"   # Academic Teal
S3_ACC, S3_BG, S3_BD = "#9E2A2B", "#FDF5F5", "#CE8485"   # Muted Crimson (anti-leakage)
S4_ACC, S4_BG, S4_BD = "#334155", "#F8FAFC", "#B0BCCB"   # Neutral Slate frame
S5_ACC, S5_BG, S5_BD = "#2B3440", "#F8FAFC", "#B0BCCB"   # Charcoal frame
S6_ACC, S6_BG, S6_BD = "#2C5282", "#F4F7FB", "#95B0CF"   # Steel Blue

# Feature-branch color coding (traces seamlessly Stage 4 -> Stage 5)
BA_ACC, BA_BG, BA_BD = "#364FC7", "#F2F4FD", "#96A8E4"   # Royal Indigo (PSD)
BB_ACC, BB_BG, BB_BD = "#1B6B50", "#F1F8F5", "#7FC0AA"   # Deep Emerald (CSP)
BC_ACC, BC_BG, BC_BD = "#A65B17", "#FDF7F0", "#DBA87A"   # Warm Bronze (Raw Tensor)

# Semantic colors
C_EOG   = "#D97706"   # Amber for EOG control / auxiliary
C_PD    = "#B94A48"   # Muted coral-red for PD / Walk / Test
C_HC    = "#2A6F97"   # Steel blue for HC / Rest / Train
C_VREF  = "#64748B"   # Grey for VREF
C_PASS  = "#0F766E"   # Teal-green for verified checks

# Custom diverging colormap matching classic neuroimaging RdBu_r (muted)
CMAP_TOPO = LinearSegmentedColormap.from_list(
    "neuro_div",
    ["#1D4E89", "#5B9BD5", "#F8FAFC", "#E07A5F", "#A62639"],
    N=256,
)


# ---------------------------------------------------------------------------
# Reusable geometric helpers (all coordinates in figure inches)
# ---------------------------------------------------------------------------
def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=0.07,
         ls="-", alpha=1.0, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def stage_header(ax, x, y, w, h, num, title, color, r=0.06, subtitle=None):
    """Draw a sharp academic stage header bar with a numbered circular badge."""
    # Draw header bar with flat bottom visually overlapped by stage body top edge
    rbox(ax, x, y, w, h, fc=color, ec=color, lw=0.8, r=r, zorder=4)
    # Square off bottom corners neatly
    ax.add_patch(Rectangle((x, y), w, h * 0.42, fc=color, ec="none", zorder=4))
    # Number badge
    cx, cy = x + 0.19, y + h / 2.0
    ax.add_patch(Circle((cx, cy), radius=0.105, fc="#FFFFFF", ec="none", zorder=5))
    ax.text(cx, cy, str(num), ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=color, zorder=6)
    ax.text(x + 0.36, cy, title, ha="left", va="center",
            fontsize=8.8, fontweight="bold", color="#FFFFFF", zorder=6)
    if subtitle:
        ax.text(x + w - 0.11, cy, subtitle, ha="right", va="center",
                fontsize=6.9, color="#E2E8F0", style="italic", zorder=6)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.35, ls="-",
          scale=11, style="-|>", zorder=5, rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"{style},head_length={scale*0.62},head_width={scale*0.42}",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=1.0, shrinkA=0, shrinkB=0,
        connectionstyle=conn, zorder=zorder,
        capstyle="round", joinstyle="round",
    )
    ax.add_patch(a)
    return a


def poly_arrow(ax, pts, color="#475569", lw=1.35, ls="-", scale=11, zorder=5):
    """Draw a crisp orthogonal polyline ending in an arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round",
            solid_joinstyle="round", zorder=zorder)
    # Last segment slightly overlaps second-to-last point for seamless join
    ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]],
            color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)
    # Just draw arrowhead tip cleanly
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
          color=color, lw=lw, ls="-", scale=scale, zorder=zorder)


def make_mini_ax(fig, x, y, w, h, facecolor="none"):
    """Create a child axes positioned accurately in figure inches."""
    sax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])
    sax.set_facecolor(facecolor)
    return sax


def style_clean_ax(sax, spines=("left", "bottom"), color="#64748B", lw=0.65):
    for s in ("top", "right", "left", "bottom"):
        if s in spines:
            sax.spines[s].set_color(color)
            sax.spines[s].set_linewidth(lw)
            sax.spines[s].set_visible(True)
        else:
            sax.spines[s].set_visible(False)
    sax.tick_params(colors=color, labelsize=5.5, length=2.0, width=0.55, pad=1.5)


# ---------------------------------------------------------------------------
# Anatomical 10-20 head coordinates (exact count: 60 scalp EEG + 4 EOG)
# ---------------------------------------------------------------------------
def get_60_eeg_coords():
    """Return 60 balanced scalp positions inside unit circle (x, y) approximating
    a BioSemi/10-20 international 60-channel montage (nose pointing +y)."""
    pts = []
    # Midline (9): Fpz, AFz, Fz, FCz, Cz, CPz, Pz, POz, Oz
    for y in [0.82, 0.62, 0.42, 0.21, 0.00, -0.21, -0.42, -0.62, -0.82]:
        pts.append((0.0, y))
    # Lateral symmetric pairs (25 pairs = 50) + 1 pair = wait 9 + 50 = 59; add Iz -> 60
    pts.append((0.0, -0.92))  # Iz (60th midline posterior — wait check count!)
    # Rows (symmetric left/right -> 25 pairs)
    rows = [
        (0.79, [0.22]),                          # Fp1/2 (1 pair = 2)
        (0.60, [0.23, 0.46]),                    # AF3/4, AF7/8 (2 pairs = 4)
        (0.41, [0.21, 0.42, 0.63]),              # F1/2, F3/4, F5/6 (3 pairs = 6)
        (0.21, [0.19, 0.39, 0.59, 0.79]),        # FC1/2, FC3/4, FC5/6, FT7/8 (4 pairs = 8)
        (0.00, [0.20, 0.40, 0.60, 0.80]),        # C1/2, C3/4, C5/6, T7/8 (4 pairs = 8)
        (-0.21, [0.19, 0.39, 0.59, 0.79]),       # CP1/2, CP3/4, CP5/6, TP7/8 (4 pairs = 8)
        (-0.42, [0.21, 0.42, 0.63]),             # P1/2, P3/4, P5/6 (3 pairs = 6)
        (-0.62, [0.23, 0.46]),                   # PO3/4, PO7/8 (2 pairs = 4)
        (-0.78, [0.25, 0.45]),                   # O1/2, PO9/10-like (2 pairs = 4)
    ]
    for y, xs in rows:
        for xx in xs:
            pts.append((-xx, y))
            pts.append((xx, y))
    assert len(pts) == 60, f"Expected 60 EEG sites, got {len(pts)}"
    return np.array(pts)


def draw_head_outline(ax, cx, cy, r, lw=1.05, ec="#1E293B", fc="#FFFFFF", zorder=3):
    """Draw a publication-clean top-down head schematic with nose & ears."""
    # Ears
    ear_w, ear_h = r * 0.14, r * 0.34
    for side in (-1, 1):
        ax.add_patch(Ellipse(
            (cx + side * r * 0.99, cy), width=ear_w, height=ear_h,
            fc=fc, ec=ec, lw=lw * 0.85, zorder=zorder - 0.1,
        ))
    # Nose triangle pointing +y
    nose = Polygon([
        (cx - r * 0.14, cy + r * 0.95),
        (cx, cy + r * 1.16),
        (cx + r * 0.14, cy + r * 0.95),
    ], closed=True, fc=fc, ec=ec, lw=lw * 0.9, joinstyle="round", zorder=zorder - 0.1)
    ax.add_patch(nose)
    # Main scalp circle
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, zorder=zorder))


def draw_csp_topomap(fig, x, y, w, h, show_cbar=True, title=None):
    """Render a smooth schematic bilateral sensorimotor CSP pattern topomap
    (centered over C3, Cz, C4 — minimal frontal weight) using matplotlib contourf."""
    sax = make_mini_ax(fig, x, y, w, h)
    sax.set_aspect("equal")
    sax.axis("off")

    gx = np.linspace(-1.05, 1.05, 180)
    gy = np.linspace(-1.05, 1.05, 180)
    XX, YY = np.meshgrid(gx, gy)
    RR = np.sqrt(XX**2 + YY**2)

    # Bilateral sensorimotor dipole schematic: C3 (-0.42, 0), Cz (0, 0.04), C4 (+0.42, 0)
    ZZ = (
        -0.95 * np.exp(-((XX + 0.42)**2 + (YY - 0.02)**2) / (2 * 0.25**2))
        + 0.98 * np.exp(-((XX - 0.42)**2 + (YY - 0.02)**2) / (2 * 0.25**2))
        + 0.36 * np.exp(-((XX - 0.00)**2 + (YY + 0.04)**2) / (2 * 0.18**2))
    )
    ZZ = np.where(RR <= 1.0, ZZ, np.nan)

    # Head base + nose + ears in sax data coords
    ear_w, ear_h = 0.17, 0.40
    for side in (-1, 1):
        sax.add_patch(Ellipse((side * 0.99, 0), ear_w, ear_h,
                              fc="#FFFFFF", ec="#334155", lw=0.7, zorder=1))
    sax.add_patch(Polygon([(-0.15, 0.95), (0.0, 1.18), (0.15, 0.95)],
                          closed=True, fc="#FFFFFF", ec="#334155", lw=0.7, zorder=1))
    sax.contourf(XX, YY, ZZ, levels=np.linspace(-1.05, 1.05, 31),
                 cmap=CMAP_TOPO, zorder=2, antialiased=True)
    sax.contour(XX, YY, ZZ, levels=[-0.7, -0.35, 0.35, 0.7],
                colors="#334155", linewidths=0.35, alpha=0.65, zorder=3)
    sax.add_patch(Circle((0, 0), 1.0, fc="none", ec="#1E293B", lw=0.9, zorder=4))

    # Sensor dots (subset for clean visibility at small print scale)
    pts = get_60_eeg_coords()
    sax.scatter(pts[:, 0], pts[:, 1], s=1.0, c="#1E293B", alpha=0.45,
                linewidths=0, zorder=5)
    # Highlight C3, Cz, C4
    for ex, ey in [(-0.40, 0.0), (0.0, 0.0), (0.40, 0.0)]:
        sax.scatter([ex], [ey], s=5.5, c="#FFFFFF", edgecolors="#0F172A",
                    linewidths=0.45, zorder=6)

    sax.set_xlim(-1.18, 1.18)
    sax.set_ylim(-1.14, 1.26)
    if title:
        sax.text(0.0, -1.24, title, ha="center", va="top",
                 fontsize=5.2, color=C_MUTED)
    if show_cbar:
        cb_ax = make_mini_ax(fig, x + w + 0.03, y + h * 0.14, 0.055, h * 0.72)
        grad = np.linspace(0, 1, 256).reshape(-1, 1)
        cb_ax.imshow(grad, aspect="auto", cmap=CMAP_TOPO, origin="lower",
                     extent=[0, 1, -1, 1])
        cb_ax.set_xticks([])
        cb_ax.set_yticks([])
        for sp in cb_ax.spines.values():
            sp.set_linewidth(0.45)
            sp.set_color("#64748B")
        cb_ax.text(0.5, 1.08, "+", ha="center", va="bottom",
                   fontsize=5.8, fontweight="bold", color="#A62639",
                   transform=cb_ax.get_xaxis_transform())
        cb_ax.text(0.5, -0.06, "−", ha="center", va="top",
                   fontsize=6.2, fontweight="bold", color="#1D4E89",
                   transform=cb_ax.get_xaxis_transform())


# ---------------------------------------------------------------------------
# Simple crisp vector silhouettes & scientific icons
# ---------------------------------------------------------------------------
def draw_person_sitting(ax, cx, cy, scale=1.0, color="#2A6F97", zorder=5):
    s = scale
    # Chair back & seat
    ax.plot([cx - 0.11*s, cx - 0.11*s, cx + 0.08*s],
            [cy + 0.09*s, cy - 0.05*s, cy - 0.05*s],
            color="#64748B", lw=1.4*s, solid_capstyle="round", zorder=zorder-0.2)
    ax.plot([cx - 0.10*s, cx - 0.10*s], [cy - 0.05*s, cy - 0.17*s],
            color="#64748B", lw=1.2*s, solid_capstyle="round", zorder=zorder-0.2)
    ax.plot([cx + 0.06*s, cx + 0.06*s], [cy - 0.05*s, cy - 0.17*s],
            color="#64748B", lw=1.2*s, solid_capstyle="round", zorder=zorder-0.2)
    # Head
    ax.add_patch(Circle((cx - 0.02*s, cy + 0.16*s), 0.052*s, fc=color, ec="none", zorder=zorder))
    # Torso + thigh + shin + arm
    ax.plot([cx - 0.03*s, cx - 0.04*s], [cy + 0.10*s, cy - 0.03*s],
            color=color, lw=3.0*s, solid_capstyle="round", zorder=zorder)
    ax.plot([cx - 0.04*s, cx + 0.09*s], [cy - 0.03*s, cy - 0.03*s],
            color=color, lw=2.6*s, solid_capstyle="round", zorder=zorder)
    ax.plot([cx + 0.09*s, cx + 0.12*s], [cy - 0.03*s, cy - 0.17*s],
            color=color, lw=2.4*s, solid_capstyle="round", zorder=zorder)
    ax.plot([cx - 0.02*s, cx + 0.06*s], [cy + 0.07*s, cy + 0.01*s],
            color=color, lw=1.8*s, solid_capstyle="round", zorder=zorder)


def draw_person_walking(ax, cx, cy, scale=1.0, color="#B94A48", zorder=5):
    s = scale
    # Head
    ax.add_patch(Circle((cx + 0.02*s, cy + 0.16*s), 0.052*s, fc=color, ec="none", zorder=zorder))
    # Slight forward torso
    ax.plot([cx + 0.01*s, cx - 0.03*s], [cy + 0.10*s, cy - 0.02*s],
            color=color, lw=3.0*s, solid_capstyle="round", zorder=zorder)
    # Front leg
    ax.plot([cx - 0.03*s, cx + 0.06*s, cx + 0.12*s],
            [cy - 0.02*s, cy - 0.08*s, cy - 0.17*s],
            color=color, lw=2.4*s, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    # Back leg
    ax.plot([cx - 0.03*s, cx - 0.09*s, cx - 0.13*s],
            [cy - 0.02*s, cy - 0.10*s, cy - 0.17*s],
            color=color, lw=2.4*s, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    # Swinging arms
    ax.plot([cx + 0.01*s, cx + 0.09*s], [cy + 0.08*s, cy + 0.01*s],
            color=color, lw=1.8*s, solid_capstyle="round", zorder=zorder)
    ax.plot([cx + 0.01*s, cx - 0.09*s], [cy + 0.08*s, cy + 0.02*s],
            color=color, lw=1.8*s, solid_capstyle="round", zorder=zorder)


def draw_check(ax, cx, cy, size=0.06, color="#0F766E", lw=1.35, zorder=6):
    """Crisp vector checkmark (avoids missing Unicode glyphs in Arial)."""
    s = size
    ax.plot([cx - 0.55*s, cx - 0.12*s, cx + 0.58*s],
            [cy - 0.02*s, cy - 0.48*s, cy + 0.48*s],
            color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def draw_cross(ax, cx, cy, size=0.055, color="#991B1B", lw=1.35, zorder=6):
    """Crisp vector cross mark (avoids missing Unicode glyphs in Arial)."""
    s = size * 0.52
    ax.plot([cx - s, cx + s], [cy - s, cy + s], color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    ax.plot([cx - s, cx + s], [cy + s, cy - s], color=color, lw=lw, solid_capstyle="round", zorder=zorder)


def draw_tree_glyph(ax, cx, cy, scale=1.0, color="#364FC7", zorder=5):
    s = scale
    # Edges
    for dx, dy in [(-0.07, -0.065), (0.07, -0.065)]:
        ax.plot([cx, cx + dx*s], [cy + 0.06*s, cy + dy*s + 0.06*s],
                color=color, lw=1.1*s, zorder=zorder)
    for dx in (-0.11, -0.03):
        ax.plot([cx - 0.07*s, cx + dx*s], [cy - 0.005*s, cy - 0.065*s],
                color=color, lw=0.9*s, zorder=zorder)
    for dx in (0.03, 0.11):
        ax.plot([cx + 0.07*s, cx + dx*s], [cy - 0.005*s, cy - 0.065*s],
                color=color, lw=0.9*s, zorder=zorder)
    # Nodes
    nodes = [
        (0.0, 0.06), (-0.07, -0.005), (0.07, -0.005),
        (-0.11, -0.065), (-0.03, -0.065), (0.03, -0.065), (0.11, -0.065),
    ]
    for i, (dx, dy) in enumerate(nodes):
        ax.add_patch(Circle((cx + dx*s, cy + dy*s), 0.025*s if i < 3 else 0.02*s,
                            fc=color if i == 0 else "#FFFFFF", ec=color,
                            lw=0.95*s, zorder=zorder + 0.2))


def draw_svm_glyph(ax, cx, cy, scale=1.0, color="#1B6B50", zorder=5):
    s = scale
    # Margin band
    ax.plot([cx - 0.11*s, cx + 0.11*s], [cy - 0.08*s, cy + 0.10*s],
            color=color, lw=1.4*s, zorder=zorder)
    ax.plot([cx - 0.13*s, cx + 0.07*s], [cy - 0.04*s, cy + 0.12*s],
            color=color, lw=0.6*s, ls="--", alpha=0.65, zorder=zorder)
    ax.plot([cx - 0.07*s, cx + 0.13*s], [cy - 0.12*s, cy + 0.04*s],
            color=color, lw=0.6*s, ls="--", alpha=0.65, zorder=zorder)
    # Class 0 (circles) & Class 1 (squares/triangles)
    for dx, dy in [(-0.10, 0.07), (-0.05, 0.09), (-0.09, 0.01)]:
        ax.add_patch(Circle((cx + dx*s, cy + dy*s), 0.022*s, fc=C_HC, ec="none", zorder=zorder+0.2))
    for dx, dy in [(0.08, -0.07), (0.04, -0.09), (0.10, -0.01)]:
        ax.add_patch(Circle((cx + dx*s, cy + dy*s), 0.022*s, fc=C_PD, ec="none", zorder=zorder+0.2))


def draw_cnn_blocks(ax, cx, cy, scale=1.0, color="#A65B17", with_attn=False, zorder=5):
    s = scale
    specs = [
        (-0.18, 0.045, 0.15, "#E9C49A"),
        (-0.11, 0.032, 0.125, "#D69E67"),
        (-0.05, 0.028, 0.105, "#BC7A3E"),
        (0.01,  0.024, 0.085, color),
    ]
    for dx, bw, bh, fc in specs:
        ax.add_patch(Rectangle((cx + dx*s, cy - bh*s/2), bw*s, bh*s,
                               fc=fc, ec="#FFFFFF", lw=0.5, zorder=zorder))
    if with_attn:
        # 4x4 MHSA heatmap mini-matrix
        mx, my, cell = cx + 0.065*s, cy - 0.056*s, 0.028*s
        weights = np.array([
            [0.9, 0.3, 0.5, 0.2],
            [0.2, 0.85, 0.25, 0.6],
            [0.4, 0.3, 0.92, 0.35],
            [0.15, 0.55, 0.3, 0.88],
        ])
        for i in range(4):
            for j in range(4):
                w_val = weights[i, j]
                col = plt.cm.Oranges(0.18 + 0.72 * w_val)
                ax.add_patch(Rectangle((mx + j*cell, my + (3-i)*cell),
                                       cell, cell, fc=col, ec="#FFFFFF",
                                       lw=0.25, zorder=zorder))
        ax.add_patch(Rectangle((mx, my), 4*cell, 4*cell,
                               fc="none", ec=color, lw=0.65, zorder=zorder+0.1))
    else:
        # Output dense classifier bar
        ax.add_patch(Rectangle((cx + 0.07*s, cy - 0.045*s), 0.024*s, 0.09*s,
                               fc="#475569", ec="none", zorder=zorder))
        ax.add_patch(Circle((cx + 0.13*s, cy + 0.025*s), 0.017*s, fc=C_HC, ec="none", zorder=zorder))
        ax.add_patch(Circle((cx + 0.13*s, cy - 0.025*s), 0.017*s, fc=C_PD, ec="none", zorder=zorder))
        for dy in (0.025, -0.025):
            ax.plot([cx + 0.094*s, cx + 0.113*s], [cy, cy + dy*s],
                    color="#64748B", lw=0.65, zorder=zorder-0.1)


# ---------------------------------------------------------------------------
# Main figure construction
# ---------------------------------------------------------------------------
def build_figure():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    # Full-canvas axes measured directly in inches (0..14.0, 0..8.8)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    ax.set_facecolor("#FFFFFF")

    rng = np.random.default_rng(7526)

    # =======================================================================
    # HEADER BAND (y = 8.16 .. 8.64)
    # =======================================================================
    ax.text(0.24, 8.48,
            "Artifact-Aware Cross-Subject EEG Locomotion Decoding Framework",
            ha="left", va="center", fontsize=15.0, fontweight="bold", color=C_TEXT)
    ax.text(0.24, 8.25,
            "OpenNeuro ds007526 (N = 144, 34,904 Epochs)  ·  "
            "Leakage-Free 5-Fold GroupKFold  ·  End-to-End Methodology Pipeline",
            ha="left", va="center", fontsize=7.9, color=C_MUTED)

    # Compact legend strip (top-right)
    leg_x, leg_y, leg_w, leg_h = 8.62, 8.21, 5.14, 0.34
    rbox(ax, leg_x, leg_y, leg_w, leg_h, fc="#F8FAFC", ec="#CBD5E1", lw=0.75, r=0.05)
    lx = leg_x + 0.14
    ly = leg_y + leg_h / 2.0
    ax.add_patch(Circle((lx, ly), 0.048, fc=S2_ACC, ec="none", zorder=5))
    ax.text(lx + 0.09, ly, "EEG-Only (60 ch, primary)", va="center", fontsize=6.6, color=C_TEXT)
    lx += 1.48
    ax.add_patch(Circle((lx, ly), 0.048, fc=C_EOG, ec="none", zorder=5))
    ax.text(lx + 0.09, ly, "EEG+EOG (64 ch, control)", va="center", fontsize=6.6, color=C_TEXT)
    lx += 1.49
    ax.plot([lx, lx + 0.20], [ly, ly], color=S3_ACC, lw=1.25, ls=(0, (3, 2)), zorder=5)
    ax.text(lx + 0.26, ly, "Train-fold-only fit", va="center", fontsize=6.6, color=C_TEXT)
    lx += 1.19
    arrow(ax, lx, ly, lx + 0.22, ly, color=C_MUTED, lw=1.2, scale=8.5)
    ax.text(lx + 0.28, ly, "Data flow", va="center", fontsize=6.6, color=C_TEXT)

    # Thin crisp rule below header
    ax.plot([0.24, 13.76], [8.11, 8.11], color="#CBD5E1", lw=0.85)

    # =======================================================================
    # STAGE 1: DATA ACQUISITION & CLINICAL COHORT (x=0.24..4.94, y=6.08..8.00)
    # =======================================================================
    s1x, s1y, s1w, s1h = 0.24, 6.08, 4.70, 1.92
    rbox(ax, s1x, s1y, s1w, s1h, fc=S1_BG, ec=S1_BD, lw=1.0, r=0.07)
    stage_header(ax, s1x, s1y + s1h - 0.34, s1w, 0.34, 1,
                 "DATA ACQUISITION & CLINICAL COHORT", S1_ACC)

    # -- Sub-panel 1a: Cohort stats & proportional bar --
    rbox(ax, s1x + 0.11, s1y + 0.12, 1.54, 1.36, fc=C_WHITE, ec="#CBD5E1", lw=0.75, r=0.05)
    ax.text(s1x + 0.88, s1y + 1.33, "OpenNeuro ds007526", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=S1_ACC)
    ax.text(s1x + 0.88, s1y + 1.17, "v1.0.1 · BioSemi ActiveTwo", ha="center", va="center",
            fontsize=5.8, color=C_LIGHT_TXT)
    ax.plot([s1x + 0.21, s1x + 1.55], [s1y + 1.07, s1y + 1.07], color="#E2E8F0", lw=0.65)

    ax.text(s1x + 0.88, s1y + 0.94, "N = 144 Participants", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C_TEXT)
    # Proportional cohort bar (PD 116 / 144 = 80.6%, HC 28 / 144 = 19.4%)
    bx, by, bw, bh = s1x + 0.21, s1y + 0.67, 1.34, 0.19
    pd_w = bw * (116 / 144)
    ax.add_patch(Rectangle((bx, by), pd_w, bh, fc=C_PD, ec=C_WHITE, lw=0.6, zorder=4))
    ax.add_patch(Rectangle((bx + pd_w, by), bw - pd_w, bh, fc=C_HC, ec=C_WHITE, lw=0.6, zorder=4))
    ax.text(bx + pd_w / 2, by + bh / 2, "PD: 116 (80.6%)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=C_WHITE, zorder=5)
    ax.text(bx + pd_w + (bw - pd_w) / 2, by + bh / 2, "28", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_WHITE, zorder=5)
    # Cohort stats footer
    ax.text(bx, by - 0.04, "UPDRS III: 24.8 vs 1.1", ha="left", va="top",
            fontsize=4.9, color=C_PD)
    ax.text(bx + bw, by - 0.04, "HC (19.4%)", ha="right", va="top",
            fontsize=4.85, color=C_HC, fontweight="bold")

    ax.text(s1x + 0.88, s1y + 0.425, "Age: 66.1 ± 8.9 yr  ·  94M / 50F",
            ha="center", va="center", fontsize=5.35, color=C_MUTED)
    rbox(ax, s1x + 0.18, s1y + 0.18, 1.40, 0.175, fc="#EEF2F6", ec="#CBD5E1", lw=0.55, r=0.03)
    ax.text(s1x + 0.88, s1y + 0.268, r"279 .set sessions  ·  $f_s$ = 250 Hz",
            ha="center", va="center", fontsize=5.35, fontweight="bold", color=S1_ACC)

    # -- Sub-panel 1b: Accurate 65-channel BioSemi 10-20 Montage --
    rbox(ax, s1x + 1.74, s1y + 0.12, 1.48, 1.36, fc=C_WHITE, ec="#CBD5E1", lw=0.75, r=0.05)
    ax.text(s1x + 2.48, s1y + 1.35, "65-Channel Montage", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=S1_ACC)
    hcx, hcy, hr = s1x + 2.48, s1y + 0.79, 0.39
    draw_head_outline(ax, hcx, hcy, hr, lw=0.95, ec=S1_ACC, fc="#F8FAFC")
    eeg_pts = get_60_eeg_coords()
    ax.scatter(hcx + eeg_pts[:, 0] * hr, hcy + eeg_pts[:, 1] * hr,
               s=6.0, c=S1_ACC, edgecolors="none", zorder=5)
    # 4 Orbital EOG sensors clearly placed outside the peri-orbital frontal rim
    eog_pts = [(-0.53, 1.07), (0.53, 1.07), (-0.86, 0.86), (0.86, 0.86)]
    for ex, ey in eog_pts:
        ax.scatter([hcx + ex * hr], [hcy + ey * hr],
                   s=13.5, c=C_EOG, edgecolors="#FFFFFF", linewidths=0.5, zorder=6)
    # Highlight Cz cleanly with a haloed ring and crisp offset label
    ax.scatter([hcx], [hcy], s=18, c="#FFFFFF",
               edgecolors=S1_ACC, linewidths=0.85, zorder=6)
    ax.plot([hcx + 0.03, hcx + 0.44], [hcy + 0.015, hcy + 0.08],
            color=S1_ACC, lw=0.55, zorder=6)
    ax.text(hcx + 0.46, hcy + 0.08, "Cz", fontsize=4.6, color=S1_ACC,
            fontweight="bold", va="center", ha="left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.85))
    # Pure vector-bullet caption (no double Unicode dot misalignment)
    ax.scatter([s1x + 1.88], [s1y + 0.285], s=11, c=S1_ACC, edgecolors="none", zorder=6)
    ax.text(s1x + 1.94, s1y + 0.285, "60 EEG (10–20)", ha="left", va="center",
            fontsize=5.0, color=C_TEXT)
    ax.scatter([s1x + 2.66], [s1y + 0.285], s=11, c=C_EOG, edgecolors="none", zorder=6)
    ax.text(s1x + 2.72, s1y + 0.285, "4 EOG", ha="left", va="center",
            fontsize=5.0, color=C_TEXT)
    ax.text(hcx, s1y + 0.175, "+ 1 VREF reference  (BioSemi)",
            ha="center", va="center", fontsize=4.9, color=C_LIGHT_TXT)

    # -- Sub-panel 1c: Rest vs Walk Paradigm --
    rbox(ax, s1x + 3.31, s1y + 0.12, 1.28, 1.36, fc=C_WHITE, ec="#CBD5E1", lw=0.75, r=0.05)
    ax.text(s1x + 3.95, s1y + 1.35, "Recording Tasks", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=S1_ACC)

    # Rest box
    rbox(ax, s1x + 3.39, s1y + 0.77, 1.12, 0.48, fc="#F0F7FB", ec="#9AC2D9", lw=0.65, r=0.04)
    draw_person_sitting(ax, s1x + 3.60, s1y + 1.00, scale=0.80, color=C_HC)
    ax.text(s1x + 3.79, s1y + 1.12, "Rest (y = 0)", ha="left", va="center",
            fontsize=5.9, fontweight="bold", color=C_HC)
    ax.text(s1x + 3.79, s1y + 0.99, "Eyes open · 3–5 min", ha="left", va="center",
            fontsize=4.65, color=C_MUTED)
    t_mini = np.linspace(0, 1, 80)
    w_rest = 0.022 * np.sin(2 * np.pi * 6 * t_mini) + 0.010 * np.sin(2 * np.pi * 11 * t_mini)
    ax.plot(s1x + 3.79 + t_mini * 0.63, s1y + 0.86 + w_rest, color=C_HC, lw=0.75, zorder=5)

    # Walk box
    rbox(ax, s1x + 3.39, s1y + 0.21, 1.12, 0.48, fc="#FCF3F3", ec="#DCA5A4", lw=0.65, r=0.04)
    draw_person_walking(ax, s1x + 3.60, s1y + 0.44, scale=0.80, color=C_PD)
    ax.text(s1x + 3.79, s1y + 0.56, "Walk (y = 1)", ha="left", va="center",
            fontsize=5.9, fontweight="bold", color=C_PD)
    ax.text(s1x + 3.79, s1y + 0.43, "Treadmill · 5–10 min", ha="left", va="center",
            fontsize=4.65, color=C_MUTED)
    w_walk = (0.042 * np.sin(2 * np.pi * 3.5 * t_mini)
              + 0.024 * np.sin(2 * np.pi * 14 * t_mini)
              + 0.008 * rng.standard_normal(len(t_mini)))
    ax.plot(s1x + 3.79 + t_mini * 0.63, s1y + 0.30 + w_walk, color=C_PD, lw=0.72, zorder=5)

    # Stage 1 -> Stage 2 connector
    arrow(ax, s1x + s1w, s1y + s1h * 0.46, 5.20, s1y + s1h * 0.46,
          color=S1_ACC, lw=1.7, scale=12)

    # =======================================================================
    # STAGE 2: SIGNAL PREPROCESSING & EPOCHING (x=5.20..13.76, y=6.08..8.00)
    # =======================================================================
    s2x, s2y, s2w, s2h = 5.20, 6.08, 8.56, 1.92
    rbox(ax, s2x, s2y, s2w, s2h, fc=S2_BG, ec=S2_BD, lw=1.0, r=0.07)
    stage_header(ax, s2x, s2y + s2h - 0.34, s2w, 0.34, 2,
                 "SIGNAL PREPROCESSING & MONTAGE SPLIT", S2_ACC,
                 subtitle="Automated MNE-Python Pipeline")

    cw, ch_h, cy_top = 1.90, 1.00, s2y + 0.49
    xs_2 = [s2x + 0.14, s2x + 2.27, s2x + 4.40, s2x + 6.53]

    # -- Step 2a: Drop VREF & Montage Split --
    rbox(ax, xs_2[0], cy_top, cw, ch_h, fc=C_WHITE, ec="#9CC6CB", lw=0.75, r=0.05)
    ax.text(xs_2[0] + cw/2, cy_top + ch_h - 0.13, "2a. Drop VREF & Montage",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=S2_ACC)
    ax.text(xs_2[0] + cw/2, cy_top + ch_h - 0.27, "standard_1020 coordinates",
            ha="center", va="center", fontsize=5.2, color=C_LIGHT_TXT)
    # Before -> after trace schematic
    t0 = np.linspace(0, 1, 100)
    raw_drift = 0.068 * np.sin(2*np.pi*0.7*t0) + 0.025*np.sin(2*np.pi*8*t0) + 0.015*rng.standard_normal(100)
    cln_sig = 0.035*np.sin(2*np.pi*8*t0) + 0.015*np.sin(2*np.pi*15*t0)
    ax.plot(xs_2[0] + 0.13 + t0 * 0.65, cy_top + 0.49 + raw_drift, color="#64748B", lw=0.70)
    ax.text(xs_2[0] + 0.455, cy_top + 0.34, "65 ch (w/ VREF)", ha="center", va="center",
            fontsize=4.75, color=C_LIGHT_TXT)
    arrow(ax, xs_2[0] + 0.83, cy_top + 0.49, xs_2[0] + 1.03, cy_top + 0.49,
          color=S2_ACC, lw=1.0, scale=8)
    ax.plot(xs_2[0] + 1.08 + t0 * 0.69, cy_top + 0.49 + cln_sig, color=S2_ACC, lw=0.80)
    ax.text(xs_2[0] + 1.425, cy_top + 0.34, "VREF removed", ha="center", va="center",
            fontsize=4.75, color=S2_ACC, fontweight="bold")
    # Two dual-montage pills
    rbox(ax, xs_2[0] + 0.10, cy_top + 0.075, 0.80, 0.175, fc="#E6F4F3", ec=S2_ACC, lw=0.65, r=0.035)
    ax.text(xs_2[0] + 0.50, cy_top + 0.163, "EEG-Only: 60 ch", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=S2_ACC)
    rbox(ax, xs_2[0] + 0.99, cy_top + 0.075, 0.81, 0.175, fc="#FEF3E2", ec=C_EOG, lw=0.65, r=0.035)
    ax.text(xs_2[0] + 1.395, cy_top + 0.163, "EEG+EOG: 64 ch", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="#B45309")

    # -- Step 2b: REAL 825-tap Hamming FIR Bandpass (1-40 Hz) --
    rbox(ax, xs_2[1], cy_top, cw, ch_h, fc=C_WHITE, ec="#9CC6CB", lw=0.75, r=0.05)
    ax.text(xs_2[1] + cw/2, cy_top + ch_h - 0.13, "2b. Zero-Phase FIR Bandpass",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=S2_ACC)
    ax.text(xs_2[1] + cw/2, cy_top + ch_h - 0.27, "1.0–40.0 Hz · Hamming · 825 taps",
            ha="center", va="center", fontsize=5.15, color=C_LIGHT_TXT)

    fs = 250.0
    taps = signal.firwin(825, [1.0, 40.0], pass_zero=False, fs=fs, window="hamming")
    w_f, h_f = signal.freqz(taps, worN=2048, fs=fs)
    mag_bp = np.abs(h_f) ** 2   # zero-phase filtfilt effective magnitude

    sax_bp = make_mini_ax(fig, xs_2[1] + 0.28, cy_top + 0.19, cw - 0.40, 0.46)
    mask_bp = w_f <= 55.0
    sax_bp.fill_between(w_f[mask_bp], 0, mag_bp[mask_bp], color=S2_ACC, alpha=0.16)
    sax_bp.plot(w_f[mask_bp], mag_bp[mask_bp], color=S2_ACC, lw=1.15)
    sax_bp.set_xlim(0, 55)
    sax_bp.set_ylim(-0.04, 1.16)
    sax_bp.set_xticks([0, 10, 20, 30, 40, 50])
    sax_bp.set_yticks([0, 1])
    sax_bp.set_xlabel("Frequency (Hz)", fontsize=5.0, color=C_MUTED, labelpad=1.0)
    sax_bp.set_ylabel("|H(f)|", fontsize=5.0, color=C_MUTED, labelpad=1.0)
    style_clean_ax(sax_bp)
    sax_bp.text(20.5, 0.46, "Passband\n1–40 Hz", ha="center", va="center",
                fontsize=4.9, fontweight="bold", color=S2_ACC)

    # -- Step 2c: REAL 50 Hz Zero-Phase Notch Filter --
    rbox(ax, xs_2[2], cy_top, cw, ch_h, fc=C_WHITE, ec="#9CC6CB", lw=0.75, r=0.05)
    ax.text(xs_2[2] + cw/2, cy_top + ch_h - 0.13, "2c. Zero-Phase Notch Filter",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=S2_ACC)
    ax.text(xs_2[2] + cw/2, cy_top + ch_h - 0.27, "50 Hz AC powerline suppression",
            ha="center", va="center", fontsize=5.15, color=C_LIGHT_TXT)

    b_n, a_n = signal.iirnotch(50.0, Q=22.0, fs=fs)
    w_n, h_n = signal.freqz(b_n, a_n, worN=8192, fs=fs)
    mag_n = np.abs(h_n) ** 2

    sax_n = make_mini_ax(fig, xs_2[2] + 0.28, cy_top + 0.19, cw - 0.40, 0.46)
    mask_n = (w_n >= 40.0) & (w_n <= 60.0)
    sax_n.fill_between(w_n[mask_n], 0, mag_n[mask_n], color=S2_ACC, alpha=0.14)
    sax_n.plot(w_n[mask_n], mag_n[mask_n], color=S2_ACC, lw=1.18)
    sax_n.axvline(50.0, color=C_PD, lw=0.7, ls="--", alpha=0.75)
    sax_n.set_xlim(40, 60)
    sax_n.set_ylim(-0.06, 1.16)
    sax_n.set_xticks([40, 45, 50, 55, 60])
    sax_n.set_yticks([0, 1])
    sax_n.set_xlabel("Frequency (Hz)", fontsize=5.0, color=C_MUTED, labelpad=1.0)
    sax_n.set_ylabel("|H(f)|", fontsize=5.0, color=C_MUTED, labelpad=1.0)
    style_clean_ax(sax_n)
    sax_n.annotate("50 Hz", xy=(50.1, 0.02), xytext=(53.4, 0.28),
                   fontsize=4.95, fontweight="bold", color=C_PD,
                   arrowprops=dict(arrowstyle="->", color=C_PD, lw=0.65))

    # -- Step 2d: Non-overlapping 2.0 s Epoching --
    rbox(ax, xs_2[3], cy_top, cw, ch_h, fc=C_WHITE, ec="#9CC6CB", lw=0.75, r=0.05)
    ax.text(xs_2[3] + cw/2, cy_top + ch_h - 0.13, "2d. Fixed-Length Epoching",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=S2_ACC)
    ax.text(xs_2[3] + cw/2, cy_top + ch_h - 0.27, "2.0 s windows · 0 s overlap (L=500)",
            ha="center", va="center", fontsize=5.1, color=C_LIGHT_TXT)

    # 3 segmented colored epochs stacked cleanly as a continuous trace
    ep_cols = [C_HC, S2_ACC, C_PD]
    ep_labs = [r"$E_1$ (2 s)", r"$E_2$ (2 s)", r"$E_3$ (2 s)"]
    ep_x0, ep_w = xs_2[3] + 0.13, 0.52
    for k in range(3):
        ex0 = ep_x0 + k * (ep_w + 0.04)
        rbox(ax, ex0, cy_top + 0.26, ep_w, 0.35, fc=ep_cols[k], ec="none",
             alpha=0.10, r=0.025, zorder=3)
        tt = np.linspace(0, 1, 50)
        for ch_i, yoff in enumerate([0.52, 0.43, 0.34]):
            yy = (0.020 * np.sin(2*np.pi*(3+ch_i)*tt + k*1.1)
                  + 0.008 * np.sin(2*np.pi*9*tt + ch_i))
            ax.plot(ex0 + 0.03 + tt * (ep_w - 0.06), cy_top + yoff + yy,
                    color=ep_cols[k], lw=0.68, zorder=4)
        # Bracket below each epoch
        by_br = cy_top + 0.21
        ax.plot([ex0, ex0, ex0 + ep_w, ex0 + ep_w],
                [by_br + 0.025, by_br, by_br, by_br + 0.025],
                color=ep_cols[k], lw=0.7)
        ax.text(ex0 + ep_w/2, by_br - 0.03, ep_labs[k], ha="center", va="top",
                fontsize=4.8, fontweight="bold", color=ep_cols[k])

    # Small arrows between preprocessing cards
    for k in range(3):
        arrow(ax, xs_2[k] + cw + 0.025, cy_top + ch_h * 0.49,
              xs_2[k + 1] - 0.025, cy_top + ch_h * 0.49,
              color=S2_ACC, lw=1.25, scale=9.5)

    # Unified Stage 2 bottom output strip (evenly balanced thirds)
    rbox(ax, s2x + 0.14, s2y + 0.11, s2w - 0.28, 0.27,
         fc="#FFFFFF", ec="#9CC6CB", lw=0.8, r=0.045)
    ax.text(s2x + 0.32, s2y + 0.245,
            "Output Corpus:  34,904 Balanced Epochs",
            ha="left", va="center", fontsize=6.45, fontweight="bold", color=C_TEXT)
    ax.plot([s2x + 2.93, s2x + 2.93], [s2y + 0.155, s2y + 0.335], color="#CBD5E1", lw=0.7)
    ax.text(s2x + 4.46, s2y + 0.245,
            "Rest (y = 0): 17,359 (49.7%)   |   Walk (y = 1): 17,545 (50.3%)",
            ha="center", va="center", fontsize=6.0, color=C_MUTED)
    ax.plot([s2x + 5.99, s2x + 5.99], [s2y + 0.155, s2y + 0.335], color="#CBD5E1", lw=0.7)
    ax.text(s2x + 7.21, s2y + 0.245,
            "Both montages passed: 60 ch & 64 ch",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=S2_ACC)

    # =======================================================================
    # INTER-TIER ORTHOGONAL CONDUIT (Stage 2 -> Stage 3)
    # =======================================================================
    poly_arrow(ax, [
        (s2x + s2w * 0.50, s2y),
        (s2x + s2w * 0.50, 5.89),
        (1.45, 5.89),
        (1.45, 5.71),
    ], color=C_TEXT, lw=1.5, scale=11.5)
    # Clean pill label on horizontal conduit (100% mathtext, zero missing glyphs, roomy vertical pad)
    rbox(ax, 3.84, 5.752, 4.18, 0.276, fc="#FFFFFF", ec="#CBD5E1", lw=0.75, r=0.045, zorder=6)
    ax.text(5.93, 5.89,
            r"Epoched tensors & labels:  $\{(\mathbf{X}_i,\; y_i,\; \mathrm{subject\_id})\}_{i=1}^{34{,}904}$",
            ha="center", va="center", fontsize=6.25, fontweight="bold", color=C_TEXT, zorder=7)

    # =======================================================================
    # TIER 2: LEAKAGE-FREE PIPELINE (y = 2.12 .. 5.70)
    # =======================================================================
    # Stage 3: Subject-Wise 5-Fold GroupKFold Split (x=0.24..2.66)
    s3x, s3y, s3w, s3h = 0.24, 2.12, 2.42, 3.58
    rbox(ax, s3x, s3y, s3w, s3h, fc=S3_BG, ec=S3_BD, lw=1.05, r=0.07)
    stage_header(ax, s3x, s3y + s3h - 0.34, s3w, 0.34, 3,
                 "LEAKAGE-FREE SPLIT", S3_ACC)

    ax.text(s3x + s3w/2, s3y + 3.00, "Subject-Wise 5-Fold GroupKFold",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=S3_ACC)
    ax.text(s3x + s3w/2, s3y + 2.81, "Grouped strictly by Subject ID",
            ha="center", va="center", fontsize=5.8, color=C_MUTED)

    # Crisp 5x5 fold matrix
    mat_x, mat_y = s3x + 0.62, s3y + 1.38
    cell_w, cell_h, gx_m, gy_m = 0.28, 0.195, 0.045, 0.065
    for f in range(5):
        fy = mat_y + (4 - f) * (cell_h + gy_m)
        ax.text(mat_x - 0.07, fy + cell_h/2, f"Fold {f+1}",
                ha="right", va="center", fontsize=5.7, fontweight="bold", color=C_TEXT)
        for j in range(5):
            fx = mat_x + j * (cell_w + gx_m)
            is_test = (j == f)
            fc_c = C_PD if is_test else C_HC
            rbox(ax, fx, fy, cell_w, cell_h, fc=fc_c, ec="none", r=0.025, zorder=4)
            ax.text(fx + cell_w/2, fy + cell_h/2, "T" if is_test else "Tr",
                    ha="center", va="center", fontsize=4.8, fontweight="bold",
                    color="#FFFFFF", zorder=5)

    # Matrix legend
    ax.add_patch(Rectangle((s3x + 0.20, s3y + 1.11), 0.13, 0.11, fc=C_HC, ec="none"))
    ax.text(s3x + 0.37, s3y + 1.165, "Train (~115 subj · 80%)",
            ha="left", va="center", fontsize=5.4, color=C_TEXT)
    ax.add_patch(Rectangle((s3x + 0.20, s3y + 0.92), 0.13, 0.11, fc=C_PD, ec="none"))
    ax.text(s3x + 0.37, s3y + 0.975, "Test  (~29 subj · 20%)",
            ha="left", va="center", fontsize=5.4, color=C_TEXT)

    # Zero-leakage shield pill (drawn vector checkmark)
    rbox(ax, s3x + 0.15, s3y + 0.56, s3w - 0.30, 0.24,
         fc="#FFFFFF", ec=S3_ACC, lw=0.8, r=0.04)
    draw_check(ax, s3x + 0.42, s3y + 0.68, size=0.095, color=S3_ACC, lw=1.5)
    ax.text(s3x + s3w/2 + 0.08, s3y + 0.68, "Zero Subject Overlap",
            ha="center", va="center", fontsize=6.05, fontweight="bold", color=S3_ACC)

    # Short discipline note
    ax.text(s3x + s3w/2, s3y + 0.34,
            "All scalers, CSP filters & weights\nrefitted independently per fold;\nreport 5-fold Mean ± SD.",
            ha="center", va="center", fontsize=5.2, color=C_MUTED, linespacing=1.35)

    # -----------------------------------------------------------------------
    # Outer dashed anti-leakage boundary enclosing Stages 4 & 5
    # -----------------------------------------------------------------------
    bx_o, by_o, bw_o, bh_o = 2.94, 2.12, 10.82, 3.58
    rbox(ax, bx_o, by_o, bw_o, bh_o, fc="#FAFBFD", ec=S3_ACC,
         lw=1.05, r=0.07, ls=(0, (5, 3)), zorder=1.2)

    # Train fold solid connector -> Stage 4
    arrow(ax, s3x + s3w, 4.02, 3.06, 4.02, color=C_HC, lw=1.7, scale=11)
    ax.text(2.80, 4.18, "Train", ha="center", va="bottom",
            fontsize=5.2, fontweight="bold", color=C_HC, rotation=0)

    # Held-out Test fold dashed bypass rail at bottom of anti-leakage container
    # Connects cleanly to the right vertical collector rail (y=2.285 -> x=13.48 -> y=2.72)
    # without colliding with any model card!
    arrow(ax, s3x + s3w, 2.285, 3.12, 2.285, color=C_PD, lw=1.25, ls=(0, (3, 2)), scale=9)
    rbox(ax, 3.12, 2.18, 9.72, 0.21, fc="#FDF2F2", ec="#DCA5A4", lw=0.65, r=0.035, zorder=3)
    ax.text(7.98, 2.285,
            "Held-Out Test Fold (20% unseen subjects)  ·  Bypass training  →  "
            "Frozen StandardScaler / CSP / Model Transform (no refit)  →  OOF Prediction",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=S3_ACC, zorder=4)
    # Subtle dashed taps up into Stage 4 (frozen transform) and Stage 5 (frozen inference)
    arrow(ax, 5.71, 2.39, 5.71, 2.47, color=C_PD, lw=1.0, ls=(0, (2, 1.5)), scale=6.5, zorder=4)
    arrow(ax, 11.18, 2.39, 11.18, 2.47, color=C_PD, lw=1.0, ls=(0, (2, 1.5)), scale=6.5, zorder=4)
    # Join right end cleanly into vertical collector rail (x = 13.48) below bottom card
    ax.plot([12.84, 13.48], [2.285, 2.285], color=C_PD, lw=1.15, ls=(0, (3, 2)), zorder=3)
    ax.add_patch(Circle((13.48, 2.285), 0.042, fc=C_PD, ec="#FFFFFF", lw=0.6, zorder=6))

    # =======================================================================
    # STAGE 4: FEATURE ENGINEERING & INPUT SHAPING (x=3.06..8.36)
    # =======================================================================
    s4x, s4w = 3.06, 5.30
    stage_header(ax, s4x, 5.36, s4w, 0.34, 4,
                 "FEATURE ENGINEERING & INPUT SHAPING", S4_ACC,
                 subtitle="3 Parallel Branches")
    # Thin bottom frame around Stage 4 columns
    rbox(ax, s4x, 2.47, s4w, 2.89, fc="#FFFFFF", ec=S4_BD, lw=0.8, r=0.05, zorder=1.6)

    # Vertical split bar inside Stage 4 feeding Branches A, B, C cleanly
    ax.plot([s4x + 0.08, s4x + 0.08], [2.88, 4.74], color=C_HC, lw=1.2, zorder=3)
    for y_tap in (4.74, 3.74, 2.88):
        arrow(ax, s4x + 0.08, y_tap, s4x + 0.16, y_tap, color=C_HC, lw=1.0, scale=7.5)

    # ---- BRANCH A: Spectral PSD (y = 4.16 .. 5.26, h = 1.10) ----
    ba_x, ba_y, ba_w, ba_h = s4x + 0.16, 4.16, s4w - 0.25, 1.10
    rbox(ax, ba_x, ba_y, ba_w, ba_h, fc=BA_BG, ec=BA_BD, lw=0.85, r=0.05, zorder=2.5)
    ax.add_patch(Rectangle((ba_x, ba_y + 0.04), 0.065, ba_h - 0.08,
                           fc=BA_ACC, ec="none", zorder=3))
    ax.text(ba_x + 0.14, ba_y + ba_h - 0.13,
            "Branch A  ·  Phase-Invariant PSD Features",
            ha="left", va="center", fontsize=7.0, fontweight="bold", color=BA_ACC, zorder=4)
    ax.text(ba_x + ba_w - 0.10, ba_y + ba_h - 0.13,
            "Welch (Hanning, 250 pt, 50% ovlp)",
            ha="right", va="center", fontsize=5.15, color=C_LIGHT_TXT, zorder=4)

    # Schematic 5-band PSD curve reflecting real Walk > Rest spectral elevation
    sax_psd = make_mini_ax(fig, ba_x + 0.28, ba_y + 0.20, 2.22, 0.62, facecolor="#FFFFFF")
    ff = np.linspace(0.5, 45.0, 400)
    p_rest = (2.6 * ff**-1.35
              + 0.14 * np.exp(-((ff - 10.2) / 1.9)**2)
              + 0.045 * np.exp(-((ff - 20.5) / 4.2)**2))
    p_walk = (3.4 * ff**-1.22
              + 0.24 * np.exp(-((ff - 6.0) / 2.2)**2)
              + 0.17 * np.exp(-((ff - 10.5) / 2.1)**2)
              + 0.085 * np.exp(-((ff - 22.0) / 5.0)**2)
              + 0.040 * np.exp(-((ff - 36.0) / 6.0)**2))
    bands = [
        (0.5, 4.0,  "#DCE7F7", r"$\delta$"),
        (4.0, 8.0,  "#D8EFE8", r"$\theta$"),
        (8.0, 13.0, "#F5EED2", r"$\alpha$"),
        (13.0, 30.0, "#F7E2DC", r"$\beta$"),
        (30.0, 45.0, "#E7E0F6", r"$\gamma$"),
    ]
    for f0, f1, bcol, blab in bands:
        sax_psd.axvspan(f0, f1, color=bcol, alpha=0.65, lw=0, zorder=0)
        sax_psd.text((f0 + f1) / 2, 0.87, blab, ha="center", va="center",
                     fontsize=5.8, fontweight="bold", color=C_TEXT,
                     transform=sax_psd.get_xaxis_transform(), zorder=4)
    sax_psd.semilogy(ff, p_walk, color=C_PD, lw=1.05, label="Walk", zorder=3)
    sax_psd.semilogy(ff, p_rest, color=C_HC, lw=0.95, ls="--", label="Rest", zorder=3)
    sax_psd.set_xlim(0.5, 45.0)
    sax_psd.set_ylim(0.012, 12.0)
    sax_psd.set_xticks([0.5, 4, 8, 13, 30, 45])
    sax_psd.set_xticklabels(["0.5", "4", "8", "13", "30", "45"])
    sax_psd.set_yticks([])
    sax_psd.set_xlabel("Frequency (Hz) · schematic log PSD (a.u.)", fontsize=5.0, color=C_MUTED, labelpad=1.2)
    sax_psd.set_ylabel("Power", fontsize=5.0, color=C_MUTED, labelpad=2.0)
    style_clean_ax(sax_psd)
    sax_psd.legend(loc="upper right", frameon=True, facecolor="#FFFFFF",
                   edgecolor="none", framealpha=0.82, fontsize=4.7,
                   handlelength=1.35, ncol=2, columnspacing=0.65,
                   borderpad=0.18, labelspacing=0.12, bbox_to_anchor=(0.99, 0.78))

    # Formula & StandardScaler pill (generous fraction spacing)
    ax.text(ba_x + 3.23, ba_y + 0.67,
            r"$P_{c,b} = \frac{1}{\Delta f_b}\;\int_{f_{b,\mathrm{lo}}}^{f_{b,\mathrm{hi}}} \mathrm{PSD}_c(f)\,df$",
            ha="center", va="center", fontsize=7.25, color=C_TEXT, zorder=4)
    ax.text(ba_x + 3.23, ba_y + 0.415,
            "5 canonical bands per channel",
            ha="center", va="center", fontsize=5.05, color=C_LIGHT_TXT, zorder=4)
    rbox(ax, ba_x + 2.66, ba_y + 0.14, 1.14, 0.20, fc="#FFFFFF", ec=BA_BD, lw=0.65, r=0.035, zorder=4)
    ax.text(ba_x + 3.23, ba_y + 0.24, "StandardScaler (train fit)",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=BA_ACC, zorder=5)

    # Output feature vector box
    arrow(ax, ba_x + 3.81, ba_y + 0.46, ba_x + 3.98, ba_y + 0.46, color=BA_ACC, lw=1.1, scale=8.5)
    rbox(ax, ba_x + 4.00, ba_y + 0.20, 0.94, 0.56, fc=BA_ACC, ec=BA_ACC, lw=0.7, r=0.045, zorder=4)
    ax.text(ba_x + 4.47, ba_y + 0.57, r"$\mathbf{v} \in \mathbb{R}^{300}$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(ba_x + 4.47, ba_y + 0.37, "60 ch × 5 bands",
            ha="center", va="center", fontsize=4.85, color="#E0E7FF", zorder=5)
    ax.text(ba_x + 4.47, ba_y + 0.26, "(320 w/ EOG)",
            ha="center", va="center", fontsize=4.55, color="#C7D2FE", zorder=5)

    # ---- BRANCH B: Spatial Filtering CSP (y = 3.36 .. 4.06, h = 0.70) ----
    bb_x, bb_y, bb_w, bb_h = s4x + 0.16, 3.36, s4w - 0.25, 0.70
    rbox(ax, bb_x, bb_y, bb_w, bb_h, fc=BB_BG, ec=BB_BD, lw=0.85, r=0.05, zorder=2.5)
    ax.add_patch(Rectangle((bb_x, bb_y + 0.04), 0.065, bb_h - 0.08,
                           fc=BB_ACC, ec="none", zorder=3))
    ax.text(bb_x + 0.14, bb_y + bb_h - 0.115,
            "Branch B  ·  Common Spatial Patterns (CSP)",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=BB_ACC, zorder=4)
    ax.text(bb_x + bb_w - 0.10, bb_y + bb_h - 0.115,
            "Fitted on train fold only",
            ha="right", va="center", fontsize=5.0, color=C_LIGHT_TXT, zorder=4)

    # Multi-channel input mini-waves
    tw = np.linspace(0, 1, 70)
    wcols = [C_HC, BB_ACC, C_EOG, C_PD]
    for ci, col in enumerate(wcols):
        yw = bb_y + 0.12 + ci * 0.10 + 0.024 * np.sin(2*np.pi*(3.5 + ci*0.8)*tw + ci)
        ax.plot(bb_x + 0.16 + tw * 0.85, yw, color=col, lw=0.72, zorder=4)
    arrow(ax, bb_x + 1.06, bb_y + 0.28, bb_x + 1.24, bb_y + 0.28, color=BB_ACC, lw=1.0, scale=8)

    # Eigenproblem equation box
    rbox(ax, bb_x + 1.26, bb_y + 0.09, 1.48, 0.39, fc="#FFFFFF", ec=BB_BD, lw=0.65, r=0.035, zorder=4)
    ax.text(bb_x + 2.00, bb_y + 0.35, r"$\mathbf{\Sigma}_1 \mathbf{w} = \lambda \mathbf{\Sigma}_0 \mathbf{w}$",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(bb_x + 2.00, bb_y + 0.18, r"$m = 4$ pairs (2m = 8 comps.) · log-var",
            ha="center", va="center", fontsize=4.8, color=C_MUTED, zorder=5)

    arrow(ax, bb_x + 2.77, bb_y + 0.28, bb_x + 2.94, bb_y + 0.28, color=BB_ACC, lw=1.0, scale=8)

    # Crisp schematic sensorimotor CSP topomap (cleanly lifted above label)
    draw_csp_topomap(fig, bb_x + 2.98, bb_y + 0.115, 0.45, 0.43, show_cbar=True)
    ax.text(bb_x + 3.21, bb_y + 0.032, "Cz · C3 · C4 (schem.)", ha="center", va="bottom",
            fontsize=4.35, color=C_LIGHT_TXT, zorder=6)

    arrow(ax, bb_x + 3.63, bb_y + 0.28, bb_x + 3.98, bb_y + 0.28, color=BB_ACC, lw=1.05, scale=8.5)
    rbox(ax, bb_x + 4.00, bb_y + 0.095, 0.94, 0.39, fc=BB_ACC, ec=BB_ACC, lw=0.7, r=0.045, zorder=4)
    ax.text(bb_x + 4.47, bb_y + 0.355, r"$\mathbf{f} \in \mathbb{R}^{8}$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(bb_x + 4.47, bb_y + 0.175, "8 spatial log-var",
            ha="center", va="center", fontsize=4.85, color="#D1FAE5", zorder=5)

    # ---- BRANCH C: Raw Spatiotemporal Tensor (y = 2.55 .. 3.26, h = 0.71) ----
    bc_x, bc_y, bc_w, bc_h = s4x + 0.16, 2.55, s4w - 0.25, 0.71
    rbox(ax, bc_x, bc_y, bc_w, bc_h, fc=BC_BG, ec=BC_BD, lw=0.85, r=0.05, zorder=2.5)
    ax.add_patch(Rectangle((bc_x, bc_y + 0.04), 0.065, bc_h - 0.08,
                           fc=BC_ACC, ec="none", zorder=3))
    ax.text(bc_x + 0.14, bc_y + bc_h - 0.115,
            "Branch C  ·  Raw Spatiotemporal Tensor (End-to-End DL)",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=BC_ACC, zorder=4)
    ax.text(bc_x + bc_w - 0.10, bc_y + bc_h - 0.115,
            "Channel-wise Z-score",
            ha="right", va="center", fontsize=5.0, color=C_LIGHT_TXT, zorder=4)

    # Tensor Transposition Remediation Callout
    rbox(ax, bc_x + 0.15, bc_y + 0.09, 2.66, 0.40, fc="#FFFFFF", ec=BC_BD, lw=0.7, r=0.04, zorder=4)
    ax.text(bc_x + 1.48, bc_y + 0.39, "Input-Tensor Remediation (fixes chance collapse)",
            ha="center", va="center", fontsize=5.05, fontweight="bold", color=BC_ACC, zorder=5)
    rbox(ax, bc_x + 0.26, bc_y + 0.14, 0.96, 0.18, fc="#FEE2E2", ec="#DC2626", lw=0.55, r=0.03, zorder=5)
    ax.text(bc_x + 0.675, bc_y + 0.23, "(500, 60, 1)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color="#991B1B", zorder=6)
    draw_cross(ax, bc_x + 1.115, bc_y + 0.23, size=0.075, color="#991B1B", lw=1.25)
    arrow(ax, bc_x + 1.25, bc_y + 0.23, bc_x + 1.45, bc_y + 0.23, color=BC_ACC, lw=1.05, scale=7.5, zorder=6)
    rbox(ax, bc_x + 1.48, bc_y + 0.14, 1.22, 0.18, fc="#DCFCE7", ec="#15803D", lw=0.55, r=0.03, zorder=5)
    ax.text(bc_x + 2.025, bc_y + 0.23, "(B, 1, C, 500)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color="#166534", zorder=6)
    draw_check(ax, bc_x + 2.585, bc_y + 0.23, size=0.075, color="#15803D", lw=1.3)

    # Isometric 3D tensor slab schematic (lifted slightly for crisp T=500 label)
    tx, ty = bc_x + 2.99, bc_y + 0.16
    for k in range(3):
        off = k * 0.043
        rbox(ax, tx + off, ty + off * 0.80, 0.72, 0.255,
             fc="#F6DEC0" if k < 2 else "#E8B580", ec=BC_ACC, lw=0.65, r=0.015, zorder=4 + k*0.1)
    # Mini matrix grid inside front tensor slab
    for rr in range(3):
        ax.plot([tx + 0.11, tx + 0.79], [ty + 0.12 + rr*0.06, ty + 0.12 + rr*0.06],
                color=BC_ACC, lw=0.35, alpha=0.55, zorder=4.5)
    ax.text(tx + 0.42, ty - 0.025, "T = 500", ha="center", va="top",
            fontsize=4.6, color=C_MUTED, fontweight="bold")
    ax.text(tx - 0.02, ty + 0.15, "C", ha="right", va="center",
            fontsize=4.6, color=C_MUTED, fontweight="bold")

    arrow(ax, bc_x + 3.84, bc_y + 0.29, bc_x + 3.98, bc_y + 0.29, color=BC_ACC, lw=1.05, scale=8.5)
    rbox(ax, bc_x + 4.00, bc_y + 0.095, 0.94, 0.39, fc=BC_ACC, ec=BC_ACC, lw=0.7, r=0.045, zorder=4)
    ax.text(bc_x + 4.47, bc_y + 0.35, "B × 1 × C × 500",
            ha="center", va="center", fontsize=6.05, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(bc_x + 4.47, bc_y + 0.175, "C = 60 (or 64)",
            ha="center", va="center", fontsize=4.85, color="#FFEDD5", zorder=5)

    # =======================================================================
    # STAGE 5: MODEL BENCHMARK SUITE (x=8.94..13.66, aligned row-to-row!)
    # =======================================================================
    s5x, s5w = 8.94, 4.72
    stage_header(ax, s5x, 5.36, s5w, 0.34, 5,
                 "MODEL BENCHMARK SUITE", S5_ACC,
                 subtitle="6 Evaluated Classifiers")
    rbox(ax, s5x, 2.47, s5w, 2.89, fc="#FFFFFF", ec=S5_BD, lw=0.8, r=0.05, zorder=1.6)

    mx, mw = s5x + 0.12, 4.24

    # ---- Swimlane A Models (3 PSD classifiers: y = 4.16 .. 5.26) ----
    a_cards = [
        (4.91, "XGBoost (PSD)",       "N = 100 · η = 0.10 · max_depth = 6 · sub = 0.80", "Boosted", "tree"),
        (4.535, "Random Forest (PSD)", "N = 100 · Gini split · √D feature subsampling",   "Bagging", "forest"),
        (4.16, "LinearSVC (PSD)",      "L2 penalty · C = 1.0 · linear hyperplane",        "Linear",  "svm"),
    ]
    for cy_c, name, params, tag, icon in a_cards:
        ch_c = 0.325
        rbox(ax, mx, cy_c, mw, ch_c, fc=BA_BG, ec=BA_BD, lw=0.8, r=0.045, zorder=2.5)
        ax.add_patch(Rectangle((mx, cy_c + 0.035), 0.055, ch_c - 0.07,
                               fc=BA_ACC, ec="none", zorder=3))
        if icon == "tree":
            draw_tree_glyph(ax, mx + 0.28, cy_c + ch_c/2, scale=0.82, color=BA_ACC)
        elif icon == "forest":
            draw_tree_glyph(ax, mx + 0.175, cy_c + ch_c/2 - 0.015, scale=0.46, color="#748FFC", zorder=4.5)
            draw_tree_glyph(ax, mx + 0.395, cy_c + ch_c/2 - 0.015, scale=0.46, color="#748FFC", zorder=4.5)
            draw_tree_glyph(ax, mx + 0.285, cy_c + ch_c/2 + 0.012, scale=0.62, color=BA_ACC, zorder=5.2)
        else:
            draw_svm_glyph(ax, mx + 0.28, cy_c + ch_c/2, scale=0.78, color=BA_ACC)
        ax.text(mx + 0.56, cy_c + 0.215, name, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=C_TEXT, zorder=4)
        ax.text(mx + 0.56, cy_c + 0.09, params, ha="left", va="center",
                fontsize=4.95, color=C_MUTED, zorder=4)
        rbox(ax, mx + mw - 0.72, cy_c + 0.085, 0.62, 0.155, fc="#FFFFFF", ec=BA_BD, lw=0.55, r=0.03, zorder=4)
        ax.text(mx + mw - 0.41, cy_c + 0.163, tag, ha="center", va="center",
                fontsize=4.8, fontweight="bold", color=BA_ACC, zorder=5)

    # Zero-crossing orthogonal bus: Branch A -> 3 PSD models
    bus_ax = 8.65
    ax.plot([ba_x + ba_w, bus_ax], [ba_y + 0.48, ba_y + 0.48], color=BA_ACC, lw=1.45, zorder=4)
    ax.plot([bus_ax, bus_ax], [4.32, 5.07], color=BA_ACC, lw=1.45, zorder=4)
    for ty_a in (5.07, 4.70, 4.32):
        arrow(ax, bus_ax, ty_a, mx - 0.01, ty_a, color=BA_ACC, lw=1.25, scale=8.5, zorder=5)

    # ---- Swimlane B Model (CSP + LinearSVC: y = 3.45 .. 3.97) ----
    by_c, bh_c = 3.47, 0.48
    rbox(ax, mx, by_c, mw, bh_c, fc=BB_BG, ec=BB_BD, lw=0.8, r=0.045, zorder=2.5)
    ax.add_patch(Rectangle((mx, by_c + 0.04), 0.055, bh_c - 0.08,
                           fc=BB_ACC, ec="none", zorder=3))
    draw_svm_glyph(ax, mx + 0.28, by_c + bh_c/2, scale=0.92, color=BB_ACC)
    ax.text(mx + 0.56, by_c + 0.305, "CSP + LinearSVC", ha="left", va="center",
            fontsize=7.0, fontweight="bold", color=C_TEXT, zorder=4)
    ax.text(mx + 0.56, by_c + 0.145, "L2 penalty · C = 1.0 · dual formulation (8-D log-var)",
            ha="left", va="center", fontsize=5.0, color=C_MUTED, zorder=4)
    rbox(ax, mx + mw - 1.00, by_c + 0.14, 0.90, 0.20, fc="#FFFFFF", ec=BB_BD, lw=0.55, r=0.03, zorder=4)
    ax.text(mx + mw - 0.55, by_c + 0.24, "Classical Baseline", ha="center", va="center",
            fontsize=4.75, fontweight="bold", color=BB_ACC, zorder=5)
    # Straight connector Branch B -> CSP+LinearSVC
    arrow(ax, bb_x + bb_w, bb_y + 0.35, mx - 0.01, by_c + bh_c/2,
          color=BB_ACC, lw=1.45, scale=9.5, zorder=5)

    # ---- Swimlane C Models (2 Deep Architectures: y = 2.55 .. 3.26) ----
    c_cards = [
        (2.93, "Corrected EEGNet",
         r"Temp (1,64), $F_1$=8 $\rightarrow$ DW (C,1), D=2 $\rightarrow$ Sep (1,16), $F_2$=16 $\rightarrow$ Softmax", False, "CNN"),
        (2.55, "Attention-CNN",
         r"EEGNet backbone + MHSA ($h$=4 heads, $d_k$=16) · Adam · early stop", True,  "Hybrid"),
    ]
    for cy_c, name, params, is_att, tag in c_cards:
        ch_c = 0.335
        rbox(ax, mx, cy_c, mw, ch_c, fc=BC_BG, ec=BC_BD, lw=0.8, r=0.045, zorder=2.5)
        ax.add_patch(Rectangle((mx, cy_c + 0.035), 0.055, ch_c - 0.07,
                               fc=BC_ACC, ec="none", zorder=3))
        draw_cnn_blocks(ax, mx + 0.30, cy_c + ch_c/2, scale=0.88, color=BC_ACC, with_attn=is_att)
        ax.text(mx + 0.56, cy_c + 0.22, name, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=C_TEXT, zorder=4)
        ax.text(mx + 0.56, cy_c + 0.095, params, ha="left", va="center",
                fontsize=4.68, color=C_MUTED, zorder=4)
        rbox(ax, mx + mw - 0.62, cy_c + 0.09, 0.52, 0.155, fc="#FFFFFF", ec=BC_BD, lw=0.55, r=0.03, zorder=4)
        ax.text(mx + mw - 0.36, cy_c + 0.168, tag, ha="center", va="center",
                fontsize=4.8, fontweight="bold", color=BC_ACC, zorder=5)

    # Zero-crossing orthogonal bus: Branch C -> 2 DL models
    bus_cx = 8.65
    ax.plot([bc_x + bc_w, bus_cx], [bc_y + 0.35, bc_y + 0.35], color=BC_ACC, lw=1.45, zorder=4)
    ax.plot([bus_cx, bus_cx], [2.72, 3.10], color=BC_ACC, lw=1.45, zorder=4)
    for ty_c in (3.10, 2.72):
        arrow(ax, bus_cx, ty_c, mx - 0.01, ty_c, color=BC_ACC, lw=1.25, scale=8.5, zorder=5)

    # Vertical collector rail at right edge of Stage 5 -> Stage 6
    col_x = mx + mw + 0.18
    model_ys = [5.07, 4.70, 4.32, 3.71, 3.10, 2.72]
    for my_r in model_ys:
        ax.plot([mx + mw, col_x], [my_r, my_r], color=S5_ACC, lw=1.05, zorder=4)
    ax.plot([col_x, col_x], [2.72, 5.07], color=S5_ACC, lw=1.4, zorder=4)
    # Clean exit down to Stage 6
    poly_arrow(ax, [
        (col_x, 2.72),
        (col_x, 1.97),
        (7.00, 1.97),
        (7.00, 1.85),
    ], color=S5_ACC, lw=1.5, scale=11.5, zorder=5)
    rbox(ax, 8.72, 1.88, 3.00, 0.185, fc="#FFFFFF", ec="#CBD5E1", lw=0.65, r=0.04, zorder=6)
    ax.text(10.22, 1.972,
            "Out-of-fold predictions across all 5 CV folds",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=S5_ACC, zorder=7)

    # =======================================================================
    # STAGE 6: EVALUATION & SIX DOWNSTREAM ANALYSES (x=0.24..13.76, y=0.22..1.84)
    # =======================================================================
    s6x, s6y, s6w, s6h = 0.24, 0.22, 13.52, 1.62
    rbox(ax, s6x, s6y, s6w, s6h, fc=S6_BG, ec=S6_BD, lw=1.0, r=0.07)
    stage_header(ax, s6x, s6y + s6h - 0.33, s6w, 0.33, 6,
                 "EVALUATION PROTOCOL & SIX DOWNSTREAM ANALYSES", S6_ACC,
                 subtitle="Statistical Validation · Neurophysiological Grounding · Wearable Translation")

    # Left Metrics & Statistical Testing Anchor Card
    ax_m_x, ax_m_y, ax_m_w, ax_m_h = s6x + 0.11, s6y + 0.10, 1.64, 1.09
    rbox(ax, ax_m_x, ax_m_y, ax_m_w, ax_m_h, fc="#EBF0F7", ec="#8EAAC8", lw=0.8, r=0.05)
    ax.text(ax_m_x + ax_m_w/2, ax_m_y + 0.96, "Core Metrics & Stats",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=S6_ACC)
    ax.plot([ax_m_x + 0.12, ax_m_x + ax_m_w - 0.12], [ax_m_y + 0.86, ax_m_y + 0.86],
            color="#B8CAE0", lw=0.6)
    ax.text(ax_m_x + 0.14, ax_m_y + 0.62,
            "• Accuracy\n• Balanced Acc.\n• Macro F1\n• ROC-AUC",
            ha="left", va="center", fontsize=5.4, color=C_TEXT, linespacing=1.32)
    ax.plot([ax_m_x + 0.12, ax_m_x + ax_m_w - 0.12], [ax_m_y + 0.34, ax_m_y + 0.34],
            color="#B8CAE0", lw=0.6)
    ax.text(ax_m_x + ax_m_w/2, ax_m_y + 0.175,
            "Paired t-test & Wilcoxon\nsigned-rank  (α = 0.05)",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=S6_ACC,
            linespacing=1.28)

    # 6 equal downstream analysis cards
    n_cards = 6
    gap6 = 0.13
    start6 = ax_m_x + ax_m_w + 0.13
    avail6 = s6x + s6w - 0.11 - start6
    cw6 = (avail6 - (n_cards - 1) * gap6) / n_cards
    cy6, ch6 = s6y + 0.10, 1.09

    cards6 = [
        ("6a. Artifact Sensitivity",  S2_ACC, "EEG+EOG (64 ch) vs\nEEG-Only (60 ch) · Δ & p"),
        ("6b. Clinical Stratification", C_PD, "PD (N=116) vs HC (N=28)\nBeta-ERD gait disparity"),
        ("6c. Band Ablation",          BA_ACC, "Remove-one (240-D) &\nSingle-band (60-D) RF"),
        ("6d. Wearable Montage",       BB_ACC, "60 → 14 → 6 electrodes\nFCz, C3, Cz, C4, CP1, CP2"),
        ("6e. Few-Shot Transfer",      C_HC,   "Target calibration scaling\n0% | 5% | 10% | 20% (~60 s)"),
        ("6f. XAI & Edge Latency",     BC_ACC, r"CSP $\mathbf{A}=(\mathbf{W}^{-1})^T$ patterns &" + "\nCPU timing vs <50 ms loop"),
    ]

    for idx, (ctitle, cacc, cdesc) in enumerate(cards6):
        cx6 = start6 + idx * (cw6 + gap6)
        rbox(ax, cx6, cy6, cw6, ch6, fc=C_WHITE, ec="#B8C8DC", lw=0.78, r=0.05, zorder=2.5)
        ax.add_patch(Rectangle((cx6 + 0.06, cy6 + ch6 - 0.052), cw6 - 0.12, 0.052,
                               fc=cacc, ec="none", zorder=3.5))
        ax.text(cx6 + cw6/2, cy6 + ch6 - 0.16, ctitle,
                ha="center", va="center", fontsize=6.15, fontweight="bold", color=C_TEXT, zorder=4)

        # Mini scientific vector glyphs (centered in y = cy6+0.36 .. cy6+0.84)
        gx, gy = cx6 + cw6/2, cy6 + 0.59

        if idx == 0:
            # 6a: Paired bars schematic (64 vs 60 ch) with explicit mini legend
            ax.add_patch(Rectangle((gx - 0.42, gy + 0.19), 0.07, 0.055, fc=C_EOG, ec="none"))
            ax.text(gx - 0.32, gy + 0.217, "64 ch", ha="left", va="center",
                    fontsize=4.35, color="#B45309", fontweight="bold")
            ax.add_patch(Rectangle((gx + 0.04, gy + 0.19), 0.07, 0.055, fc=S2_ACC, ec="none"))
            ax.text(gx + 0.14, gy + 0.217, "60 ch", ha="left", va="center",
                    fontsize=4.35, color=S2_ACC, fontweight="bold")

            ax.plot([gx - 0.46, gx + 0.46], [gy - 0.15, gy - 0.15], color="#64748B", lw=0.7)
            pairs = [(-0.29, 0.23, "CSP"), (0.01, 0.27, "RF"), (0.30, 0.25, "XGB")]
            for px, ph, mlab in pairs:
                ax.add_patch(Rectangle((gx + px - 0.072, gy - 0.15), 0.064, ph,
                                       fc=C_EOG, ec="none", alpha=0.90, zorder=4))
                ax.add_patch(Rectangle((gx + px + 0.004, gy - 0.15), 0.064, ph - 0.006,
                                       fc=S2_ACC, ec="none", alpha=0.92, zorder=4))
                ax.text(gx + px, gy - 0.215, mlab, ha="center", va="center",
                        fontsize=4.3, color=C_MUTED, fontweight="bold")

        elif idx == 1:
            # 6b: Dual cohort icon bars (HC vs PD schematic)
            draw_person_walking(ax, gx - 0.36, gy + 0.01, scale=0.72, color=C_HC)
            draw_person_walking(ax, gx + 0.36, gy + 0.01, scale=0.72, color=C_PD)
            ax.text(gx - 0.36, gy - 0.185, "HC", ha="center", va="center",
                    fontsize=4.8, fontweight="bold", color=C_HC)
            ax.text(gx + 0.36, gy - 0.185, "PD", ha="center", va="center",
                    fontsize=4.8, fontweight="bold", color=C_PD)
            ax.text(gx, gy + 0.03, "vs.", ha="center", va="center",
                    fontsize=5.6, fontweight="bold", color=C_LIGHT_TXT, style="italic")
            ax.plot([gx - 0.15, gx + 0.15], [gy - 0.10, gy - 0.10], color="#CBD5E1", lw=0.7)

        elif idx == 2:
            # 6c: 5 canonical frequency-band bars with γ highlighted
            blabs = [r"$\delta$", r"$\theta$", r"$\alpha$", r"$\beta$", r"$\gamma$"]
            bhs = [0.22, 0.16, 0.14, 0.20, 0.31]
            bcols = ["#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8", BA_ACC]
            ax.plot([gx - 0.48, gx + 0.48], [gy - 0.16, gy - 0.16], color="#64748B", lw=0.7)
            for bi in range(5):
                bx_b = gx - 0.41 + bi * 0.18
                ax.add_patch(Rectangle((bx_b, gy - 0.16), 0.115, bhs[bi],
                                       fc=bcols[bi], ec="none", zorder=4))
                ax.text(bx_b + 0.058, gy - 0.23, blabs[bi], ha="center", va="center",
                        fontsize=5.1, fontweight="bold",
                        color=BA_ACC if bi == 4 else C_MUTED)

        elif idx == 3:
            # 6d: Accurate mini head highlighting the exact 6-channel wearable strip
            hr6 = 0.225
            draw_head_outline(ax, gx, gy + 0.005, hr6, lw=0.75, ec="#475569", fc="#F8FAFC")
            all_p = get_60_eeg_coords()
            ax.scatter(gx + all_p[:, 0] * hr6, gy + 0.005 + all_p[:, 1] * hr6,
                       s=1.1, c="#CBD5E1", linewidths=0, zorder=4)
            # Exact 6 strip channels: FCz (0, 0.21), C3 (-0.40, 0), Cz (0, 0),
            # C4 (0.40, 0), CP1 (-0.19, -0.21), CP2 (0.19, -0.21)
            six_ch = [(0.0, 0.21), (-0.40, 0.0), (0.0, 0.0), (0.40, 0.0),
                      (-0.19, -0.21), (0.19, -0.21)]
            for sx6, sy6 in six_ch:
                ax.scatter([gx + sx6 * hr6], [gy + 0.005 + sy6 * hr6],
                           s=11.0, c=BB_ACC, edgecolors="#FFFFFF", linewidths=0.45, zorder=6)
            ax.text(gx - 0.42, gy + 0.08, "60", ha="center", fontsize=4.3, color=C_LIGHT_TXT)
            ax.text(gx + 0.42, gy + 0.08, "6 ch", ha="center", fontsize=4.5,
                    color=BB_ACC, fontweight="bold")

        elif idx == 4:
            # 6e: Rising monotonic calibration curve + shaded band (0 -> 20%)
            sax_tl = make_mini_ax(fig, cx6 + 0.34, cy6 + 0.41, cw6 - 0.56, 0.39, facecolor="#FAFBFD")
            xtl = np.array([0, 5, 10, 20])
            ytl = np.array([0.32, 0.52, 0.67, 0.85])
            sax_tl.fill_between(xtl, ytl - 0.10, ytl + 0.10, color=C_HC, alpha=0.18, lw=0)
            sax_tl.plot(xtl, ytl, "-o", color=C_HC, lw=1.15, markersize=2.6)
            sax_tl.set_xlim(-1.5, 22)
            sax_tl.set_ylim(0.08, 1.05)
            sax_tl.set_xticks([0, 5, 10, 20])
            sax_tl.set_xticklabels(["0", "5", "10", "20%"], fontsize=4.35)
            sax_tl.set_yticks([])
            sax_tl.set_ylabel("Acc.", fontsize=4.5, color=C_MUTED, labelpad=2.0)
            style_clean_ax(sax_tl, spines=("left", "bottom"), lw=0.6)

        elif idx == 5:
            # 6f: Mini CSP topomap + labeled real-time latency bars vs 50 ms loop
            draw_csp_topomap(fig, cx6 + 0.16, cy6 + 0.41, 0.40, 0.39, show_cbar=False)
            lx6, ly6, lw6 = cx6 + 0.85, cy6 + 0.46, 0.78
            ax.plot([lx6, lx6], [ly6, ly6 + 0.35], color="#94A3B8", lw=0.6)
            ax.plot([lx6, lx6 + lw6], [ly6, ly6], color="#94A3B8", lw=0.65)
            # Bars scaled visually relative to 50 ms vertical deadline (0..~115 ms schematic)
            lat_rows = [
                (0.030, 0.055, C_PASS, "XGB"),
                (0.135, 0.270, C_HC,   "RF"),
                (0.240, 0.680, BC_ACC, "DL"),
            ]
            for dy_l, frac_w, lcol, llab in lat_rows:
                ax.add_patch(Rectangle((lx6, ly6 + dy_l), lw6 * frac_w, 0.072,
                                       fc=lcol, ec="none", zorder=4))
                ax.text(lx6 - 0.035, ly6 + dy_l + 0.036, llab,
                        ha="right", va="center", fontsize=4.15, fontweight="bold", color=C_MUTED)
            # 50 ms threshold dashed line
            x50 = lx6 + lw6 * 0.45
            ax.plot([x50, x50], [ly6 - 0.015, ly6 + 0.35], color=C_PD, lw=0.85, ls="--", zorder=5)
            ax.text(x50, ly6 - 0.03, "50 ms", ha="center", va="top",
                    fontsize=4.2, fontweight="bold", color=C_PD)
            ax.text(lx6 + 0.01, ly6 - 0.03, "0", ha="left", va="top",
                    fontsize=4.0, color=C_LIGHT_TXT)

        # Card footer description
        ax.text(cx6 + cw6/2, cy6 + 0.175, cdesc, ha="center", va="center",
                fontsize=4.9, color=C_MUTED, linespacing=1.28, zorder=4)

    # Subtle transparency footnote in bottom margin
    ax.text(FIG_W / 2, 0.095,
            "Note: Filter magnitude responses (2b–2c) are computed mathematically via scipy.signal "
            "(fs = 250 Hz, zero-phase). Signal traces, PSD profiles, CSP dipole map, and Stage 6 glyphs "
            "are conceptual schematics; empirical results appear in Tables 1–10 and Figs. 2–11.",
            ha="center", va="center", fontsize=4.8, color=C_LIGHT_TXT, style="italic")

    # Save lossless vector PDF, editable SVG, and 600 DPI PNG
    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_methodology_publication.pdf"
    svg_path = out_dir / "fig_methodology_publication.svg"
    png_path = out_dir / "fig_methodology_publication.png"

    fig.savefig(pdf_path, format="pdf")
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)

    print("Saved:")
    for p in (pdf_path, svg_path, png_path):
        print(f"  {p}  ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_figure()
