#!/usr/bin/env python3
"""Render crisp vector Figure 1 (fig0_mechanism.pdf) for the flagship paper."""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch, Rectangle

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["mathtext.fontset"] = "dejavusans"

OUT = Path(__file__).resolve().parent / "fig0_mechanism.pdf"

# Specified Swiss Minimalist Palette
CANVAS = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
GRAPHITE = "#18181B"
CHARCOAL = "#334155"
SLATE = "#64748B"
COBALT = "#2563EB"
COBALT_FILL = "#EFF6FF"
COBALT_BORDER = "#93C5FD"
CRIMSON = "#DC2626"
CRIMSON_FILL = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
BAR_BG = "#FFFFFF"
BAR_MUTED = "#F1F5F9"


def rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = CARD_BG,
    ec: str = CARD_BORDER,
    lw: float = 0.85,
    r: float = 0.012,
    ls: str = "-",
    z: float = 2.0,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def circle(
    ax,
    cx: float,
    cy: float,
    ry: float,
    asp: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.0,
    z: float = 3.0,
    alpha: float = 1.0,
) -> Ellipse:
    e = Ellipse(
        (cx, cy),
        2.0 * (ry / asp),
        2.0 * ry,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(e)
    return e


def main() -> None:
    W, H = 6.30, 3.65
    asp = W / H
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor=CANVAS)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=CANVAS)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # Balanced 3-Column Grid (~35% pure open whitespace)
    # =========================================================================
    c1_x, c1_w = 0.018, 0.272  # [0.018, 0.290]
    c1_cx = c1_x + c1_w / 2.0  # 0.154

    hx, hy = 0.524, 0.520
    ry = 0.172
    rx = ry / asp  # ~0.0997 -> circle spans [0.424, 0.624]

    c3_x, c3_w = 0.754, 0.228  # [0.754, 0.982]
    c3_cx = c3_x + c3_w / 2.0  # 0.868

    # Column Headers (9.5 pt bold)
    y_hdr = 0.946
    y_sub = 0.896
    ax.text(c1_cx, y_hdr, "1 · Incompatible Donors", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=GRAPHITE)
    ax.text(hx, y_hdr, r"2 · Rigid $\mathbf{Core_{256}}$ Hub", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=GRAPHITE)
    ax.text(hx, y_sub, r"Neural GPA · $O(256)$ · zero gradient", ha="center", va="center",
            fontsize=7.3, color=SLATE)
    ax.text(c3_cx, y_hdr, "3 · Recipient Model", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=GRAPHITE)
    ax.text(c3_cx, y_sub, "Disjoint tokeniser & weights", ha="center", va="center",
            fontsize=7.5, color=SLATE)

    # =========================================================================
    # Column 1, Source A (Top Card): Neural Sequence Models
    # =========================================================================
    sa_y, sa_h = 0.424, 0.456
    rbox(ax, c1_x, sa_y, c1_w, sa_h, fc=CARD_BG, ec=CARD_BORDER, lw=0.9, r=0.016, z=1)

    ax.text(c1_cx, 0.842, "Neural Sequence Models", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=GRAPHITE, zorder=3)
    ax.text(c1_cx, 0.802, "SSM · xLSTM · RWKV-7 · MoE · Transf.", ha="center", va="center",
            fontsize=6.5, color=SLATE, zorder=3)

    # Miniature 5-layer stack inside Source A (z_A at early-mid layer l_A)
    stack1_w = 0.148
    stack1_x = c1_cx - stack1_w / 2.0 + 0.010
    stack1_cx = stack1_x + stack1_w / 2.0

    ys_a = [0.556, 0.598, 0.654, 0.692, 0.730]
    hs_a = [0.027, 0.043, 0.027, 0.027, 0.027]
    arr_y_a = ys_a[1] + hs_a[1] / 2.0  # 0.6195

    # Subtle vertical residual spine with upward flow arrow (ample clearance from prompt)
    ax.annotate("", xy=(stack1_cx, ys_a[0]), xytext=(stack1_cx, 0.502),
                arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=1.0, mutation_scale=6.5), zorder=2)
    ax.plot([stack1_cx, stack1_cx], [ys_a[0] + hs_a[0], ys_a[1]], color=CHARCOAL, lw=1.0, zorder=2)
    ax.plot([stack1_cx, stack1_cx], [ys_a[1] + hs_a[1], ys_a[-1]], color=CARD_BORDER, lw=0.9, ls="--", zorder=2)

    for idx, (yy, hh) in enumerate(zip(ys_a, hs_a)):
        if idx == 1:
            rbox(ax, stack1_x, yy, stack1_w, hh, fc=GRAPHITE, ec=GRAPHITE, lw=0.8, r=0.008, z=3)
            ax.text(stack1_cx, yy + hh / 2.0, r"$z_A$", ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color="white", zorder=4)
        else:
            rbox(ax, stack1_x, yy, stack1_w, hh, fc=BAR_BG, ec=CARD_BORDER, lw=0.7, r=0.006, z=3)

    ax.text(stack1_x - 0.008, ys_a[0] + hs_a[0] / 2.0, "L0", ha="right", va="center",
            fontsize=6.9, color=SLATE, zorder=3)
    ax.text(stack1_x - 0.008, arr_y_a, r"$\ell_A$", ha="right", va="center",
            fontsize=7.8, fontweight="bold", color=GRAPHITE, zorder=3)

    # Tiny clean prompt below stack inside Source A: Capital of [France] is -> Paris
    p_y = 0.464
    p_cx = c1_cx + 0.005  # visually centers full phrase inside card
    ax.text(p_cx - 0.056, p_y, "Capital of", ha="right", va="center", fontsize=6.8, color=CHARCOAL, zorder=3)
    rbox(ax, p_cx - 0.052, p_y - 0.020, 0.055, 0.040, fc=GRAPHITE, ec=GRAPHITE, lw=0.5, r=0.008, z=3)
    ax.text(p_cx - 0.0245, p_y, "France", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)
    ax.text(p_cx + 0.007, p_y, "is", ha="left", va="center", fontsize=6.8, color=CHARCOAL, zorder=3)
    ax.text(p_cx + 0.029, p_y, r"$\to$", ha="left", va="center", fontsize=7.2, color=SLATE, zorder=3)
    ax.text(p_cx + 0.055, p_y, "Paris", ha="left", va="center", fontsize=7.0, fontweight="bold", color=GRAPHITE, zorder=3)

    # =========================================================================
    # Column 1, Source B (Bottom Card): Zero-Text Symbolic Graph
    # =========================================================================
    sb_y, sb_h = 0.055, 0.312
    rbox(ax, c1_x, sb_y, c1_w, sb_h, fc=CARD_BG, ec=CARD_BORDER, lw=0.9, r=0.016, z=1)

    ax.text(c1_cx, 0.330, "Zero-Text Symbolic Graph", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=GRAPHITE, zorder=3)
    ax.text(c1_cx, 0.290, "Wikidata · 0 words (SVD: 0 SGD)", ha="center", va="center",
            fontsize=6.1, color=SLATE, zorder=3)

    # Clean 4-node miniature graph icon
    n_coords = [
        (c1_cx - 0.070, 0.174),  # left
        (c1_cx - 0.014, 0.228),  # top-mid
        (c1_cx - 0.014, 0.118),  # bot-mid
        (c1_cx + 0.062, 0.174),  # right (highlighted z_KG)
    ]
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    for i, j in edges:
        x0, y0 = n_coords[i]
        x1, y1 = n_coords[j]
        ec_edge = COBALT_BORDER if (i == 3 or j == 3) else CARD_BORDER
        ax.plot([x0, x1], [y0, y1], color=ec_edge, lw=1.25, zorder=2.5)

    for idx, (nx, ny) in enumerate(n_coords):
        if idx < 3:
            circle(ax, nx, ny, 0.019, asp, fc="white", ec=SLATE, lw=1.0, z=3.5)
        else:
            circle(ax, nx, ny, 0.032, asp, fc=COBALT_FILL, ec=COBALT, lw=1.35, z=3.5)
            ax.text(nx, ny, r"$z_{\mathrm{KG}}$", ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color=COBALT, zorder=4.5)

    # =========================================================================
    # Column 2: Rigid Core_256 Hub (Center Open Circle)
    # =========================================================================
    circle(ax, hx, hy, ry * 1.06, asp, fc=COBALT_FILL, ec="none", lw=0.0, z=1.5, alpha=0.85)
    circle(ax, hx, hy, ry, asp, fc="#FFFFFF", ec=COBALT, lw=1.45, z=2.0)

    # Simple faint orthogonal axes inside circle
    ax.plot([hx - 0.76 * rx, hx + 0.76 * rx], [hy, hy], color=CARD_BORDER, lw=0.85, zorder=2.5)
    ax.plot([hx, hx], [hy - 0.76 * ry, hy + 0.76 * ry], color=CARD_BORDER, lw=0.85, zorder=2.5)

    # 3 cleanly separated entity points (France, Jaws, Gold) — zero collisions
    fr_x, fr_y = hx + 0.36 * rx, hy + 0.28 * ry
    ax.plot([hx, fr_x], [hy, fr_y], color=COBALT, lw=1.25, alpha=0.85, zorder=3.5)
    ax.scatter([fr_x], [fr_y], s=26, color=COBALT, zorder=4.5)
    ax.text(fr_x + 0.06 * rx, fr_y + 0.12 * ry, "France", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=COBALT, zorder=4.5)

    jw_x, jw_y = hx - 0.40 * rx, hy + 0.24 * ry
    ax.scatter([jw_x], [jw_y], s=18, color=CHARCOAL, zorder=4.5)
    ax.text(jw_x, jw_y + 0.12 * ry, "Jaws", ha="center", va="bottom",
            fontsize=7.4, color=CHARCOAL, zorder=4.5)

    gd_x, gd_y = hx - 0.32 * rx, hy - 0.32 * ry
    ax.scatter([gd_x], [gd_y], s=18, color=CHARCOAL, zorder=4.5)
    ax.text(gd_x, gd_y - 0.12 * ry, "Gold", ha="center", va="top",
            fontsize=7.4, color=CHARCOAL, zorder=4.5)

    # Concentric curved blue rotation arrow R_m in O(256) (Lower-Right quadrant)
    rot_arc = FancyArrowPatch(
        (hx + 0.36 * rx, hy - 0.09 * ry),
        (hx + 0.12 * rx, hy - 0.33 * ry),
        connectionstyle="arc3,rad=0.36",
        arrowstyle="-|>",
        color=COBALT,
        lw=1.25,
        mutation_scale=7.5,
        zorder=4.5,
    )
    ax.add_patch(rot_arc)
    ax.text(hx + 0.44 * rx, hy - 0.46 * ry, r"$R_m \in O(256)$", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=COBALT, zorder=4.5)

    # =========================================================================
    # Column 3: Recipient Model (Right)
    # =========================================================================
    # Top output pill: ~~Berlin~~ -> [Paris]
    pill_y = 0.806
    pill_h = 0.056
    pill_w = 0.194
    rbox(ax, c3_cx - pill_w / 2.0, pill_y, pill_w, pill_h,
         fc=COBALT_FILL, ec=COBALT_BORDER, lw=0.9, r=0.024, z=2)
    bx = c3_cx - 0.052
    by = pill_y + pill_h / 2.0
    ax.text(bx, by, "Berlin", ha="center", va="center", fontsize=7.5, color=SLATE, zorder=3)
    ax.plot([bx - 0.025, bx + 0.025], [by, by], color=CHARCOAL, lw=0.95, zorder=4)
    ax.text(c3_cx - 0.008, by, r"$\to$", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=COBALT, zorder=3)
    rbox(ax, c3_cx + 0.012, pill_y + 0.007, 0.074, pill_h - 0.014,
         fc=COBALT, ec=COBALT, lw=0.5, r=0.018, z=3)
    ax.text(c3_cx + 0.049, by, "Paris", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="white", zorder=4)

    # Layer stack geometry (L0 at bottom -> L31 at top)
    stack3_w = 0.156
    stack3_x = c3_cx - stack3_w / 2.0 - 0.008  # [0.782, 0.938]
    stack3_cx = stack3_x + stack3_w / 2.0       # 0.860

    # Soft blue lower-half tint ("Open causal window") — flush top edge at closure_y
    open_y0, open_y1 = 0.246, 0.542
    ax.add_patch(Rectangle(
        (stack3_x, open_y0 + 0.010), stack3_w, (open_y1 - open_y0) - 0.010,
        facecolor=COBALT_FILL, edgecolor="none", zorder=1.4,
    ))
    rbox(ax, stack3_x, open_y0, stack3_w, 0.030,
         fc=COBALT_FILL, ec="none", lw=0.0, r=0.010, z=1.4)

    # Vertical spines (broken cleanly around "Open causal window" with arrow into \hat{z}_B)
    ys_b = [0.261, 0.403, 0.478, 0.635, 0.700]
    hs_b = [0.032, 0.048, 0.032, 0.032, 0.032]
    arr_y_b = ys_b[1] + hs_b[1] / 2.0  # 0.427

    ax.annotate("", xy=(stack3_cx, ys_b[0]), xytext=(stack3_cx, 0.214),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0, mutation_scale=7.0), zorder=2)
    ax.plot([stack3_cx, stack3_cx], [ys_b[0] + hs_b[0], 0.312], color=SLATE, lw=1.0, zorder=2)
    ax.annotate("", xy=(stack3_cx, ys_b[1]), xytext=(stack3_cx, 0.360),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0, mutation_scale=6.8), zorder=2)
    ax.annotate("", xy=(stack3_cx, pill_y - 0.003), xytext=(stack3_cx, ys_b[1] + hs_b[1]),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.25, mutation_scale=7.5), zorder=2)

    for idx, (yy, hh) in enumerate(zip(ys_b, hs_b)):
        if idx == 1:
            rbox(ax, stack3_x, yy, stack3_w, hh, fc=COBALT, ec=COBALT, lw=0.9, r=0.008, z=3.5)
            ax.text(stack3_cx, yy + hh / 2.0, r"$\hat{z}_B$", ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color="white", zorder=4.5)
        elif idx < 3:
            rbox(ax, stack3_x, yy, stack3_w, hh, fc="white", ec=COBALT_BORDER, lw=0.75, r=0.006, z=3)
        else:
            rbox(ax, stack3_x, yy, stack3_w, hh, fc=BAR_MUTED, ec=CARD_BORDER, lw=0.7, r=0.006, z=3)

    # Clean opaque soft-blue pill for "Open causal window" inside broken flow gap
    rbox(ax, stack3_x + 0.008, 0.317, stack3_w - 0.016, 0.038,
         fc=COBALT_FILL, ec="none", lw=0.0, r=0.010, z=5)
    ax.text(stack3_cx, 0.336, "Open causal window", ha="center", va="center",
            fontsize=6.3, color=COBALT, fontweight="medium", zorder=6)

    # Exact-width horizontal crimson dashed line (ZERO stubs poking out!)
    closure_y = open_y1
    ax.plot([stack3_x, stack3_x + stack3_w], [closure_y, closure_y],
            color=CRIMSON, lw=1.25, ls="--", zorder=5)

    # Opaque clean label badge right above the closure line (symmetric vertical padding)
    rbox(ax, stack3_x + 0.008, closure_y + 0.018, stack3_w - 0.016, 0.056,
         fc=CRIMSON_FILL, ec=CRIMSON_BORDER, lw=0.75, r=0.010, z=6)
    ax.text(stack3_cx, closure_y + 0.046, "Window closes\n(53–72%)",
            ha="center", va="center", fontsize=6.7, fontweight="bold",
            color=CRIMSON, linespacing=1.15, zorder=7)

    # Layer depth labels on right of stack
    ax.text(stack3_x + stack3_w + 0.008, ys_b[0] + hs_b[0] / 2.0, "L0", ha="left", va="center",
            fontsize=7.1, color=SLATE, zorder=3)
    ax.text(stack3_x + stack3_w + 0.008, arr_y_b, r"$\ell_B$", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=COBALT, zorder=3)
    ax.text(stack3_x + stack3_w + 0.008, ys_b[-1] + hs_b[-1] / 2.0, "L31", ha="left", va="center",
            fontsize=7.1, color=SLATE, zorder=3)

    # Clean prompt at bottom of Column 3
    p3_y = 0.178
    ax.text(stack3_cx - 0.046, p3_y, "Capital of", ha="right", va="center", fontsize=7.0, color=CHARCOAL)
    rbox(ax, stack3_cx - 0.042, p3_y - 0.022, 0.084, 0.044, fc="white", ec=SLATE, lw=0.85, r=0.008, z=3)
    ax.text(stack3_cx, p3_y, "Germany", ha="center", va="center", fontsize=7.0, fontweight="bold", color=GRAPHITE, zorder=4)
    ax.text(stack3_cx + 0.046, p3_y, "is", ha="left", va="center", fontsize=7.0, color=CHARCOAL)

    # =========================================================================
    # Clean Connecting Arrows & Open-Whitespace Equations
    # =========================================================================
    # 1) Source A -> Hub (encode) — centered cleanly in Gap 1 [0.290, 0.418]
    arr_enc = FancyArrowPatch(
        (c1_x + c1_w + 0.004, arr_y_a),
        (hx - rx - 0.008, hy + 0.24 * ry),
        connectionstyle="arc3,rad=-0.06",
        arrowstyle="-|>",
        color=GRAPHITE,
        lw=1.35,
        mutation_scale=9.5,
        zorder=4,
    )
    ax.add_patch(arr_enc)

    fx = 0.5 * (c1_x + c1_w + hx - 1.06 * rx)  # ~0.354, centered in open gap
    ax.text(fx, 0.700, "encode:", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=GRAPHITE)
    ax.text(fx, 0.646, r"$u = R_A\,\frac{P_A^\top(z_A - \mu_A)}{s_A}$", ha="center", va="center",
            fontsize=7.3, color=CHARCOAL)

    # Crisp train-only filter pill attached cleanly via subtle stem into the encode arrow
    ax.plot([fx, fx], [0.554, 0.596], color=CRIMSON_BORDER, lw=1.0, ls="-", zorder=2.5)
    rbox(ax, fx - 0.056, 0.498, 0.112, 0.056, fc=CRIMSON_FILL, ec=CRIMSON_BORDER, lw=0.70, r=0.011, z=3)
    ax.text(fx, 0.526, "train-only filter\n(≤5× med)", ha="center", va="center",
            fontsize=6.1, color=CRIMSON, fontweight="medium", linespacing=1.15, zorder=4)

    # 2) Source B -> Recipient directly (dashed Cobalt per-recipient O(256), bypassing neural hub)
    arr_kg = FancyArrowPatch(
        (c1_x + c1_w + 0.004, 0.174),
        (stack3_x - 0.008, arr_y_b - 0.015),
        connectionstyle="arc3,rad=0.22",
        arrowstyle="-|>",
        color=COBALT,
        lw=1.3,
        ls="--",
        mutation_scale=9.0,
        zorder=4,
    )
    ax.add_patch(arr_kg)
    ax.text(hx, 0.135, r"per-recipient $O(256)$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=COBALT)
    ax.text(hx, 0.088, "direct map (bypasses neural hub)", ha="center", va="center",
            fontsize=6.3, color=SLATE)

    # 3) Hub -> Recipient (decode) — centered cleanly in Gap 2 [0.630, 0.782]
    arr_dec = FancyArrowPatch(
        (hx + rx + 0.008, hy - 0.14 * ry),
        (stack3_x - 0.008, arr_y_b + 0.012),
        connectionstyle="arc3,rad=-0.08",
        arrowstyle="-|>",
        color=COBALT,
        lw=1.35,
        mutation_scale=9.5,
        zorder=4,
    )
    ax.add_patch(arr_dec)

    dx = 0.5 * (hx + 1.06 * rx + stack3_x)  # ~0.706, centered in open gap
    ax.text(dx, 0.556, "decode:", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=COBALT)
    ax.text(dx, 0.514, r"$\hat{z}_B = \mu_B + s_B P_B R_B^\top u$", ha="center", va="center",
            fontsize=6.9, color=COBALT)

    fig.savefig(OUT, format="pdf", bbox_inches=None, facecolor=CANVAS)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
