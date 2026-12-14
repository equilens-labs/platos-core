#!/usr/bin/env python3
"""Render crisp vector Figure 1 (fig0_mechanism.pdf) for the flagship paper."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Arc

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["mathtext.fontset"] = "dejavusans"

OUT = Path(__file__).resolve().parent / "fig0_mechanism.pdf"

# Swiss Minimalist Palette
GRAPHITE = "#18181B"
CHARCOAL = "#27272A"
SLATE = "#52525B"
MUTED = "#71717A"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_LIGHT = "#EFF6FF"
COBALT_BORDER = "#93C5FD"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
BOX_BG = "#F4F4F5"
BOX_BORDER = "#D4D4D8"
RULE = "#E4E4E7"


def rbox(ax, x, y, w, h, fc=BOX_BG, ec=BOX_BORDER, lw=0.8, r=0.012, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def main():
    fig = plt.figure(figsize=(7.6, 3.15), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # Column 1: Donor (Left)
    # =========================================================================
    c1_x, c1_w = 0.032, 0.205
    c1_cx = c1_x + c1_w / 2

    ax.text(c1_cx, 0.945, "1 · Donor (Pure 64L SSM)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=GRAPHITE)
    ax.text(c1_cx, 0.898, "Falcon-Mamba-7B · no attention", ha="center", va="center",
            fontsize=6.5, color=SLATE)
    ax.text(c1_cx, 0.822, "Native output: ", ha="right", va="center",
            fontsize=6.5, color=SLATE)
    ax.text(c1_cx, 0.822, "Paris", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=GRAPHITE)

    # Layer stack (6 blocks)
    ys = [0.27, 0.355, 0.445, 0.56, 0.645, 0.73]
    hs = [0.052, 0.052, 0.072, 0.052, 0.052, 0.052]
    # Vertical spine
    ax.plot([c1_cx, c1_cx], [0.235, 0.445], color=CHARCOAL, lw=1.1, zorder=1)
    ax.plot([c1_cx, c1_cx], [0.517, 0.785], color="#D4D4D8", lw=0.9, ls="--", zorder=1)

    for idx, (yy, hh) in enumerate(zip(ys, hs)):
        if idx == 2:
            rbox(ax, c1_x, yy, c1_w, hh, fc="#FAFAFA", ec=CHARCOAL, lw=1.15, r=0.010, z=2)
            # z_A dark pill
            rbox(ax, c1_cx - 0.018, yy + 0.012, 0.036, hh - 0.024, fc=CHARCOAL, ec=CHARCOAL, lw=0.6, r=0.008, z=4)
            ax.text(c1_cx, yy + hh / 2, r"$z_A$", ha="center", va="center",
                    fontsize=7.2, color="white", fontweight="bold", zorder=5)
        else:
            rbox(ax, c1_x, yy, c1_w, hh, fc=BOX_BG, ec=BOX_BORDER, lw=0.65, r=0.008, z=2)

    ax.text(c1_x - 0.008, ys[0] + hs[0] / 2, "L0", ha="right", va="center", fontsize=6.2, color=MUTED)
    ax.text(c1_x - 0.008, ys[2] + hs[2] / 2, r"$\ell_A$", ha="right", va="center", fontsize=7.0, fontweight="bold", color=GRAPHITE)
    ax.text(c1_x - 0.008, ys[-1] + hs[-1] / 2, "L63", ha="right", va="center", fontsize=6.2, color=MUTED)

    # Donor prompt aligned directly under c1_cx
    ax.text(c1_cx - 0.034, 0.205, "The capital of", ha="right", va="center", fontsize=6.4, color=SLATE)
    rbox(ax, c1_cx - 0.029, 0.178, 0.058, 0.054, fc=CHARCOAL, ec=CHARCOAL, lw=0.6, r=0.009, z=3)
    ax.text(c1_cx, 0.205, "France", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold", zorder=4)
    ax.text(c1_cx + 0.034, 0.205, "is", ha="left", va="center", fontsize=6.4, color=SLATE)
    ax.text(c1_cx, 0.145, "subject-final token", ha="center", va="center", fontsize=6.0, color=MUTED)

    # =========================================================================
    # Column 2: Frozen Core_256 Hub (Center)
    # =========================================================================
    hx, hy, hr = 0.50, 0.482, 0.165
    # Aspect-corrected ellipse-like circle (figure aspect 7.6 / 3.15 = 2.4127)
    asp = 7.6 / 3.15
    rx = hr / asp * 1.38
    ry = hr * 1.38

    # Soft halo + sphere
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((hx, hy), 2 * rx * 1.07, 2 * ry * 1.07, facecolor="#DBEAFE", edgecolor="none", alpha=0.35, zorder=1))
    ax.add_patch(Ellipse((hx, hy), 2 * rx, 2 * ry, facecolor="#F8FAFC", edgecolor=COBALT, linewidth=1.25, zorder=2))
    # Equator dashed arc
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(hx + rx * np.cos(th), hy + 0.28 * ry * np.sin(th), color="#CBD5E1", lw=0.7, ls="--", zorder=2.5)

    ax.text(hx, 0.945, r"2 · Frozen $\mathbf{Core_{256}}$ Hub", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=GRAPHITE)
    ax.text(hx, 0.898, "256-D consensus (4.5–7% of width)", ha="center", va="center",
            fontsize=6.5, color=SLATE)

    # Anchor triad pill
    rbox(ax, hx - 0.088, 0.790, 0.176, 0.062, fc=BOX_BG, ec=BOX_BORDER, lw=0.75, r=0.025, z=3)
    ax.text(hx, 0.821, "Llama · Mistral · Qwen", ha="center", va="center", fontsize=6.4, color=CHARCOAL, zorder=4)
    ax.plot([hx, hx], [0.790, hy + ry], color=MUTED, lw=0.8, zorder=1.5)

    # 3D axes inside sphere
    # Up axis
    ax.annotate("", xy=(hx, hy + 0.68 * ry), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.85, mutation_scale=7), zorder=3.5)
    # Right axis
    ax.annotate("", xy=(hx + 0.72 * rx, hy), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.85, mutation_scale=7), zorder=3.5)
    # Front-left axis
    ax.annotate("", xy=(hx - 0.56 * rx, hy - 0.44 * ry), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.85, mutation_scale=7), zorder=3.5)
    # Rotated frame (dashed)
    ax.plot([hx, hx - 0.30 * rx], [hy, hy + 0.63 * ry], color=MUTED, lw=0.75, ls="--", zorder=3)
    ax.plot([hx, hx + 0.64 * rx], [hy, hy + 0.28 * ry], color=MUTED, lw=0.75, ls="--", zorder=3)
    # Small O(k) arc arrow
    arc = FancyArrowPatch((hx + 0.58 * rx, hy + 0.03 * ry), (hx + 0.52 * rx, hy + 0.22 * ry),
                          connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                          color=CHARCOAL, lw=0.7, mutation_scale=6, zorder=4)
    ax.add_patch(arc)
    ax.text(hx + 0.63 * rx, hy + 0.16 * ry, "O(k)", ha="left", va="center", fontsize=6.0, color=CHARCOAL, zorder=4)

    # Vector c(France)
    vx, vy = hx + 0.34 * rx, hy + 0.34 * ry
    ax.plot([hx, vx], [hy, vy], color=COBALT, lw=1.4, zorder=4)
    ax.scatter([vx], [vy], s=18, color=COBALT, zorder=5)
    rbox(ax, vx - 0.012, vy + 0.025, 0.068, 0.048, fc=COBALT, ec=COBALT, lw=0.5, r=0.010, z=5)
    ax.text(vx + 0.022, vy + 0.049, "c (France)", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=6)

    # Other entity dots
    ax.scatter([hx - 0.44 * rx], [hy + 0.26 * ry], s=8, color=MUTED, zorder=4)
    ax.text(hx - 0.50 * rx, hy + 0.32 * ry, "Jaws", ha="right", va="center", fontsize=5.9, color=SLATE, zorder=4)
    ax.scatter([hx + 0.32 * rx], [hy - 0.38 * ry], s=8, color=MUTED, zorder=4)
    ax.text(hx + 0.38 * rx, hy - 0.38 * ry, "Bromine", ha="left", va="center", fontsize=5.9, color=SLATE, zorder=4)

    # 4 Attachment pills under sphere (clearly separating hub vs per-recipient KG)
    pills = [
        ("+ Gemma-2 GeGLU", COBALT, COBALT_DARK),
        ("+ SSM / xLSTM / RWKV", COBALT, COBALT_DARK),
        ("+ MoE & 32B (refit hub)", COBALT, COBALT_DARK),
        ("KG → model: O(256) map", CHARCOAL, CHARCOAL),
    ]
    pw_list = [0.096, 0.118, 0.116, 0.124]
    gap = 0.005
    total_pw = sum(pw_list) + gap * (len(pw_list) - 1)
    px = hx - total_pw / 2
    py = 0.145
    ph = 0.056
    for (lbl, ec, tc), pw in zip(pills, pw_list):
        rbox(ax, px, py, pw, ph, fc="white" if ec == COBALT else BOX_BG, ec=ec, lw=0.75, r=0.010, ls="--", z=3)
        ax.text(px + pw / 2, py + ph / 2, lbl, ha="center", va="center", fontsize=5.0, color=tc, fontweight="medium", zorder=4)
        # Arrow up toward sphere bottom (only for hub-attached neural models; KG uses per-recipient O(256))
        ax_x = px + pw / 2
        if ec == COBALT:
            tx = hx + (ax_x - hx) * 0.42
            ty = hy - ry * np.sqrt(max(0.05, 1 - ((tx - hx) / rx) ** 2)) - 0.014
            ax.annotate("", xy=(tx, ty), xytext=(ax_x, py + ph + 0.005),
                        arrowprops=dict(arrowstyle="-|>", color=ec, lw=0.75, ls="--", mutation_scale=7), zorder=2.5)
        px += pw + gap

    ax.text(hx, 0.112, r"Three routes evaluated separately: direct untruncated fit (Eq. 2), pairwise 256-D (Eq. 7), and frozen $\mathrm{Core}_{256}$ hub (Eq. 3–4)",
            ha="center", va="center", fontsize=5.25, color=SLATE)

    # =========================================================================
    # Arrows between Column 1 -> Hub -> Column 3
    # =========================================================================
    a1_x0, a1_x1 = c1_x + c1_w - 0.058, hx - rx - 0.010
    arr_y = ys[2] + hs[2] / 2
    ax.annotate("", xy=(a1_x1, arr_y), xytext=(c1_cx + 0.018, arr_y),
                arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=1.15, mutation_scale=9), zorder=4)
    ax.text((c1_x + c1_w + hx - rx) / 2, arr_y + 0.072, "Closed-form encode",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=GRAPHITE)
    ax.text((c1_x + c1_w + hx - rx) / 2, arr_y + 0.032, r"$s_A^{-1} R_A P_A^\top (z_A - \mu_A)$",
            ha="center", va="center", fontsize=6.4, color=SLATE)
    # Outlier filter pill
    fx = (c1_x + c1_w + hx - rx) / 2
    rbox(ax, fx - 0.084, arr_y - 0.088, 0.168, 0.054, fc=CRIMSON_BG, ec=CRIMSON_BORDER, lw=0.7, r=0.022, z=3)
    ax.text(fx, arr_y - 0.061, "● train-only outlier cap (>5×)", ha="center", va="center",
            fontsize=5.15, color=CRIMSON, fontweight="medium", zorder=4)

    # =========================================================================
    # Column 3: Recipient (Right)
    # =========================================================================
    c3_w = 0.205
    c3_x = 1.0 - 0.032 - c3_w
    c3_cx = c3_x + c3_w / 2

    ax.text(c3_cx, 0.945, "3 · Recipient (32L Transformer)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=GRAPHITE)
    ax.text(c3_cx, 0.898, "Llama-3.1-8B · incompatible vocab", ha="center", va="center",
            fontsize=6.5, color=SLATE)

    # Output flip pill: Berlin -> Paris
    rbox(ax, c3_cx - 0.086, 0.790, 0.172, 0.064, fc=COBALT_LIGHT, ec=COBALT_BORDER, lw=0.75, r=0.028, z=2)
    ax.text(c3_cx - 0.048, 0.822, "Berlin", ha="center", va="center", fontsize=6.3, color=MUTED, zorder=3)
    ax.text(c3_cx - 0.015, 0.822, r"$\to$", ha="center", va="center", fontsize=7.2, color=COBALT, fontweight="bold", zorder=3)
    rbox(ax, c3_cx + 0.004, 0.799, 0.068, 0.046, fc=COBALT, ec=COBALT, lw=0.5, r=0.018, z=3)
    ax.text(c3_cx + 0.038, 0.822, "Paris", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold", zorder=4)

    # Vertical spine in recipient
    ax.plot([c3_cx, c3_cx], [0.235, 0.445], color="#A1A1AA", lw=0.95, zorder=1)
    ax.plot([c3_cx, c3_cx], [0.517, 0.790], color=COBALT, lw=1.2, zorder=1)

    for idx, (yy, hh) in enumerate(zip(ys, hs)):
        if idx == 2:
            rbox(ax, c3_x, yy, c3_w, hh, fc=COBALT_LIGHT, ec=COBALT, lw=1.15, r=0.010, z=2)
            rbox(ax, c3_cx - 0.018, yy + 0.012, 0.036, hh - 0.024, fc=COBALT, ec=COBALT, lw=0.6, r=0.008, z=4)
            ax.text(c3_cx, yy + hh / 2, r"$\hat{z}_B$", ha="center", va="center",
                    fontsize=7.2, color="white", fontweight="bold", zorder=5)
        else:
            rbox(ax, c3_x, yy, c3_w, hh, fc=BOX_BG, ec=BOX_BORDER, lw=0.65, r=0.008, z=2)

    ax.text(c3_x + c3_w + 0.008, ys[0] + hs[0] / 2, "L0", ha="left", va="center", fontsize=6.2, color=MUTED)
    ax.text(c3_x + c3_w + 0.008, ys[2] + hs[2] / 2, r"$\ell_B$", ha="left", va="center", fontsize=7.0, fontweight="bold", color=COBALT_DARK)
    ax.text(c3_x + c3_w + 0.008, ys[-1] + hs[-1] / 2, "L31", ha="left", va="center", fontsize=6.2, color=MUTED)

    # Crystal-clear red causal-closure threshold line sitting cleanly in the gap between L_mid and upper layers
    closure_y = 0.629
    ax.plot([c3_x - 0.006, c3_x + c3_w + 0.006], [closure_y, closure_y],
            color=CRIMSON, lw=1.05, ls="--", zorder=5)
    rbox(ax, c3_cx - 0.106, closure_y - 0.023, 0.212, 0.046,
         fc=CRIMSON_BG, ec=CRIMSON_BORDER, lw=0.7, r=0.012, z=6)
    ax.text(c3_cx, closure_y, "Causal window closes (53–72% depth)",
            ha="center", va="center", fontsize=4.85, color=CRIMSON, fontweight="bold", zorder=7)

    # Decode arrow from hub to recipient
    dx = (hx + rx + c3_x) / 2
    ax.annotate("", xy=(c3_cx - 0.020, arr_y), xytext=(hx + rx + 0.010, arr_y),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.15, mutation_scale=9), zorder=4)
    ax.text(dx, arr_y + 0.072, "Closed-form decode",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=GRAPHITE)
    ax.text(dx, arr_y + 0.032, r"$s_B P_B R_B^\top c + \mu_B$",
            ha="center", va="center", fontsize=6.4, color=COBALT_DARK)
    ax.text(dx, arr_y - 0.042, "zero gradient · patch subject token",
            ha="center", va="center", fontsize=4.85, color=SLATE)

    # Recipient prompt aligned directly under c3_cx
    ax.text(c3_cx - 0.040, 0.205, "The capital of", ha="right", va="center", fontsize=6.4, color=SLATE)
    rbox(ax, c3_cx - 0.035, 0.178, 0.070, 0.054, fc="white", ec=MUTED, lw=0.8, r=0.009, z=3)
    ax.text(c3_cx, 0.205, "Germany", ha="center", va="center", fontsize=6.4, color=GRAPHITE, fontweight="bold", zorder=4)
    ax.text(c3_cx + 0.040, 0.205, "is", ha="left", va="center", fontsize=6.4, color=SLATE)
    ax.text(c3_cx, 0.145, r"overwritten at $\ell_B$ (below closure)", ha="center", va="center", fontsize=6.0, color=MUTED)

    # =========================================================================
    # Bottom Summary Strip: 4 Perfectly Aligned Equal-Width Columns (Route-Tagged)
    # =========================================================================
    ax.plot([0.032, 0.968], [0.078, 0.078], color=RULE, lw=0.8, zorder=1)
    stats = [
        ("Direct (0%-Attn RNN):", "up to 56.6% flip", GRAPHITE),
        ("Frozen Hub (Gemma↔SSM):", "44.4% / 43.8%", COBALT_DARK),
        ("Direct (Double-switch):", "15/60 vs. 0/60", COBALT_DARK),
        (r"Per-recip. O(256) (SVD$\to$SSM):", "22.6% (71% ref.)", GRAPHITE),
    ]
    col_edges = np.linspace(0.032, 0.968, 5)
    for i, (k, v, col) in enumerate(stats):
        cx = 0.5 * (col_edges[i] + col_edges[i + 1])
        # Subtle vertical divider between columns
        if i > 0:
            ax.plot([col_edges[i], col_edges[i]], [0.016, 0.060], color=RULE, lw=0.8, zorder=1)
        ax.text(cx, 0.050, k, ha="center", va="center", fontsize=5.55, fontweight="bold", color=col)
        ax.text(cx, 0.022, v, ha="center", va="center", fontsize=5.8, color=SLATE)

    fig.savefig(OUT, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
