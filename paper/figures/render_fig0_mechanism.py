#!/usr/bin/env python3
"""Render crisp vector Figure 1 (fig0_mechanism.pdf) for the flagship paper."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["mathtext.fontset"] = "dejavusans"

OUT = Path(__file__).resolve().parent / "fig0_mechanism.pdf"

# Unified Swiss Minimalist Palette
GRAPHITE = "#18181B"
CHARCOAL = "#27272A"
SLATE = "#52525B"
MUTED = "#71717A"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_LIGHT = "#EFF6FF"
COBALT_BORDER = "#BFDBFE"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
BOX_BG = "#F4F4F5"
BOX_BORDER = "#D4D4D8"
RULE = "#E2E8F0"


def rbox(ax, x, y, w, h, fc=BOX_BG, ec=BOX_BORDER, lw=0.8, r=0.012, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def main():
    W, H = 6.35, 3.20
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Shared layer stack geometry
    ys = [0.365, 0.428, 0.495, 0.582, 0.692, 0.748]
    hs = [0.041, 0.041, 0.064, 0.041, 0.041, 0.041]
    arr_y = ys[2] + hs[2] / 2  # 0.527

    # =========================================================================
    # Column 1: Donor (Left)
    # =========================================================================
    c1_x, c1_w = 0.036, 0.172
    c1_cx = c1_x + c1_w / 2  # 0.122

    ax.text(c1_cx, 0.955, "1 · Donor (Pure SSM)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=GRAPHITE)
    ax.text(c1_cx, 0.903, "Falcon-Mamba-7B · 0% attn", ha="center", va="center",
            fontsize=7.6, color=SLATE)
    ax.text(c1_cx - 0.004, 0.834, "Native:", ha="right", va="center",
            fontsize=7.6, color=SLATE)
    ax.text(c1_cx + 0.004, 0.834, "Paris", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=GRAPHITE)

    # Vertical spine
    ax.plot([c1_cx, c1_cx], [0.322, ys[2]], color=CHARCOAL, lw=1.2, zorder=1)
    ax.plot([c1_cx, c1_cx], [ys[2] + hs[2], 0.802], color="#CBD5E1", lw=0.95, ls="--", zorder=1)

    for idx, (yy, hh) in enumerate(zip(ys, hs)):
        if idx == 2:
            rbox(ax, c1_x, yy, c1_w, hh, fc="#FAFAFA", ec=CHARCOAL, lw=1.25, r=0.010, z=2)
            rbox(ax, c1_cx - 0.023, yy + 0.009, 0.046, hh - 0.018, fc=CHARCOAL, ec=CHARCOAL, lw=0.6, r=0.008, z=4)
            ax.text(c1_cx, yy + hh / 2, r"$z_A$", ha="center", va="center",
                    fontsize=8.2, color="white", fontweight="bold", zorder=5)
        else:
            rbox(ax, c1_x, yy, c1_w, hh, fc=BOX_BG, ec=BOX_BORDER, lw=0.65, r=0.008, z=2)

    ax.text(c1_x - 0.006, ys[0] + hs[0] / 2, "L0", ha="right", va="center", fontsize=7.5, color=MUTED)
    ax.text(c1_x - 0.006, ys[2] + hs[2] / 2, r"$\ell_A$", ha="right", va="center", fontsize=8.2, fontweight="bold", color=GRAPHITE)
    ax.text(c1_x - 0.006, ys[-1] + hs[-1] / 2, "L63", ha="right", va="center", fontsize=7.5, color=MUTED)

    # Donor prompt under stack
    ax.text(c1_cx - 0.040, 0.300, "Capital of", ha="right", va="center", fontsize=7.5, color=SLATE)
    rbox(ax, c1_cx - 0.036, 0.273, 0.072, 0.054, fc=CHARCOAL, ec=CHARCOAL, lw=0.6, r=0.009, z=3)
    ax.text(c1_cx, 0.300, "France", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=4)
    ax.text(c1_cx + 0.040, 0.300, "is", ha="left", va="center", fontsize=7.5, color=SLATE)
    ax.text(c1_cx, 0.246, "subject-final token", ha="center", va="center", fontsize=7.5, color=MUTED)

    # =========================================================================
    # Column 2: Frozen Core_256 Hub (Center)
    # =========================================================================
    hx, hy = 0.500, 0.532
    asp = W / H
    ry = 0.194
    rx = ry / asp  # ~0.0978 (true circle!)

    ax.add_patch(Ellipse((hx, hy), 2 * rx * 1.07, 2 * ry * 1.07,
                         facecolor="#DBEAFE", edgecolor="none", alpha=0.40, zorder=1))
    ax.add_patch(Ellipse((hx, hy), 2 * rx, 2 * ry,
                         facecolor="#F8FAFC", edgecolor=COBALT, linewidth=1.35, zorder=2))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(hx + rx * np.cos(th), hy + 0.27 * ry * np.sin(th), color="#CBD5E1", lw=0.75, ls="--", zorder=2.5)

    ax.text(hx, 0.955, r"2 · Frozen $\mathbf{Core_{256}}$ Hub", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=GRAPHITE)
    ax.text(hx, 0.903, "256-D consensus (4.5–7% width)", ha="center", va="center",
            fontsize=7.6, color=SLATE)

    # Anchor triad pill
    rbox(ax, hx - 0.118, 0.798, 0.236, 0.064, fc=BOX_BG, ec=BOX_BORDER, lw=0.75, r=0.025, z=3)
    ax.text(hx, 0.830, "Llama · Mistral · Qwen", ha="center", va="center", fontsize=7.6, color=CHARCOAL, zorder=4)
    ax.plot([hx, hx], [0.798, hy + ry], color=MUTED, lw=0.85, zorder=1.5)

    # 3D axes inside sphere
    ax.annotate("", xy=(hx, hy + 0.66 * ry), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.9, mutation_scale=7.5), zorder=3.5)
    ax.annotate("", xy=(hx + 0.70 * rx, hy), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.9, mutation_scale=7.5), zorder=3.5)
    ax.annotate("", xy=(hx - 0.56 * rx, hy - 0.44 * ry), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.9, mutation_scale=7.5), zorder=3.5)
    # Rotated frame (dashed)
    ax.plot([hx, hx - 0.30 * rx], [hy, hy + 0.60 * ry], color=MUTED, lw=0.75, ls="--", zorder=3)
    ax.plot([hx, hx + 0.62 * rx], [hy, hy + 0.27 * ry], color=MUTED, lw=0.75, ls="--", zorder=3)
    arc = FancyArrowPatch((hx + 0.54 * rx, hy + 0.04 * ry), (hx + 0.48 * rx, hy + 0.24 * ry),
                          connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                          color=CHARCOAL, lw=0.75, mutation_scale=6.5, zorder=4)
    ax.add_patch(arc)
    ax.text(hx + 0.57 * rx, hy + 0.15 * ry, "O(k)", ha="left", va="center", fontsize=7.5, color=CHARCOAL, zorder=4)

    # Vector c(France) tucked cleanly inside sphere
    vx, vy = hx + 0.22 * rx, hy + 0.28 * ry
    ax.plot([hx, vx], [hy, vy], color=COBALT, lw=1.45, zorder=4)
    ax.scatter([vx], [vy], s=20, color=COBALT, zorder=5)
    rbox(ax, vx - 0.044, vy + 0.024, 0.094, 0.052, fc=COBALT, ec=COBALT, lw=0.5, r=0.012, z=5)
    ax.text(vx + 0.003, vy + 0.050, "c(France)", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=6)

    # Other entity dots
    ax.scatter([hx - 0.44 * rx], [hy + 0.20 * ry], s=10, color=MUTED, zorder=4)
    ax.text(hx - 0.50 * rx, hy + 0.28 * ry, "Jaws", ha="right", va="center", fontsize=7.5, color=SLATE, zorder=4)
    ax.scatter([hx + 0.26 * rx], [hy - 0.40 * ry], s=10, color=MUTED, zorder=4)
    ax.text(hx + 0.34 * rx, hy - 0.44 * ry, "Br", ha="left", va="center", fontsize=7.5, color=SLATE, zorder=4)

    # =========================================================================
    # Column 3: Recipient (Right)
    # =========================================================================
    c3_w = 0.172
    c3_x = 1.0 - 0.042 - c3_w  # 0.786
    c3_cx = c3_x + c3_w / 2    # 0.872

    ax.text(c3_cx, 0.955, "3 · Recipient (Transf.)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=GRAPHITE)
    ax.text(c3_cx, 0.903, "Llama-3.1-8B · disjoint vocab", ha="center", va="center",
            fontsize=7.6, color=SLATE)

    # Output flip pill: Berlin -> Paris
    rbox(ax, c3_cx - 0.095, 0.798, 0.190, 0.064, fc=COBALT_LIGHT, ec=COBALT_BORDER, lw=0.85, r=0.028, z=2)
    ax.text(c3_cx - 0.054, 0.830, "Berlin", ha="center", va="center", fontsize=7.6, color=MUTED, zorder=3)
    ax.text(c3_cx - 0.012, 0.830, r"$\to$", ha="center", va="center", fontsize=8.2, color=COBALT, fontweight="bold", zorder=3)
    rbox(ax, c3_cx + 0.008, 0.806, 0.075, 0.048, fc=COBALT, ec=COBALT, lw=0.5, r=0.018, z=3)
    ax.text(c3_cx + 0.0455, 0.830, "Paris", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold", zorder=4)

    # Vertical spine in recipient
    ax.plot([c3_cx, c3_cx], [0.322, ys[2]], color="#94A3B8", lw=1.0, zorder=1)
    ax.plot([c3_cx, c3_cx], [ys[2] + hs[2], 0.798], color=COBALT, lw=1.25, zorder=1)

    for idx, (yy, hh) in enumerate(zip(ys, hs)):
        if idx == 2:
            rbox(ax, c3_x, yy, c3_w, hh, fc=COBALT_LIGHT, ec=COBALT, lw=1.25, r=0.010, z=2)
            rbox(ax, c3_cx - 0.023, yy + 0.009, 0.046, hh - 0.018, fc=COBALT, ec=COBALT, lw=0.6, r=0.008, z=4)
            ax.text(c3_cx, yy + hh / 2, r"$\hat{z}_B$", ha="center", va="center",
                    fontsize=8.2, color="white", fontweight="bold", zorder=5)
        else:
            rbox(ax, c3_x, yy, c3_w, hh, fc=BOX_BG, ec=BOX_BORDER, lw=0.65, r=0.008, z=2)

    ax.text(c3_x + c3_w + 0.006, ys[0] + hs[0] / 2, "L0", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.text(c3_x + c3_w + 0.006, ys[2] + hs[2] / 2, r"$\ell_B$", ha="left", va="center", fontsize=8.2, fontweight="bold", color=COBALT_DARK)
    ax.text(c3_x + c3_w + 0.006, ys[-1] + hs[-1] / 2, "L31", ha="left", va="center", fontsize=7.5, color=MUTED)

    # Subtle dashed horizontal line across recipient stack behind "Causal window closes" pill
    closure_y = 0.658
    ax.plot([c3_x - 0.028, c3_x + c3_w + 0.028], [closure_y, closure_y],
            color=CRIMSON, lw=1.15, ls="--", alpha=0.85, zorder=5)
    pill_w = 0.202
    rbox(ax, c3_cx - pill_w / 2, closure_y - 0.036, pill_w, 0.072,
         fc=CRIMSON_BG, ec=CRIMSON_BORDER, lw=0.75, r=0.014, z=6)
    ax.text(c3_cx, closure_y, "Causal window closes\n(53–72% depth)",
            ha="center", va="center", fontsize=7.0, color=CRIMSON, fontweight="bold",
            linespacing=1.15, zorder=7)

    # Recipient prompt under stack
    ax.text(c3_cx - 0.048, 0.300, "Capital of", ha="right", va="center", fontsize=7.5, color=SLATE)
    rbox(ax, c3_cx - 0.044, 0.273, 0.088, 0.054, fc="white", ec=MUTED, lw=0.85, r=0.009, z=3)
    ax.text(c3_cx, 0.300, "Germany", ha="center", va="center", fontsize=7.5, color=GRAPHITE, fontweight="bold", zorder=4)
    ax.text(c3_cx + 0.048, 0.300, "is", ha="left", va="center", fontsize=7.5, color=SLATE)
    ax.text(c3_cx, 0.246, r"patched at $\ell_B$ (< closure)", ha="center", va="center", fontsize=7.5, color=MUTED)

    # =========================================================================
    # Encode & Decode Arrows (with 8.5 pt equations & wide horizontal clearance)
    # =========================================================================
    # Left arrow: Donor -> Hub
    fx = 0.5 * (c1_x + c1_w + hx - rx)  # ~0.305
    ax.annotate("", xy=(hx - rx - 0.008, arr_y), xytext=(c1_cx + 0.024, arr_y),
                arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=1.25, mutation_scale=9.5), zorder=4)
    ax.text(fx, arr_y + 0.115, "Closed-form\nencode", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=GRAPHITE, linespacing=1.1)
    ax.text(fx, arr_y + 0.042, r"$s_A^{-1} R_A P_A^\top (z_A - \mu_A)$",
            ha="center", va="center", fontsize=8.5, color=SLATE)
    rbox(ax, fx - 0.084, arr_y - 0.094, 0.168, 0.054, fc=CRIMSON_BG, ec=CRIMSON_BORDER, lw=0.75, r=0.022, z=3)
    ax.text(fx, arr_y - 0.067, "train-only cap (>5×)", ha="center", va="center",
            fontsize=7.4, color=CRIMSON, fontweight="medium", zorder=4)

    # Right arrow: Hub -> Recipient
    dx = 0.5 * (hx + rx + c3_x)  # ~0.692
    ax.annotate("", xy=(c3_cx - 0.024, arr_y), xytext=(hx + rx + 0.008, arr_y),
                arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.25, mutation_scale=9.5), zorder=4)
    ax.text(dx - 0.004, arr_y + 0.115, "Closed-form\ndecode", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=GRAPHITE, linespacing=1.1)
    ax.text(dx - 0.004, arr_y + 0.042, r"$s_B P_B R_B^\top c + \mu_B$",
            ha="center", va="center", fontsize=8.5, color=COBALT_DARK)
    ax.text(dx - 0.024, arr_y - 0.068, "zero gradient\npatch subject",
            ha="center", va="center", fontsize=7.4, color=SLATE, linespacing=1.2)

    # =========================================================================
    # 4 Attachment Pills (cleanly routed arrows, zero overlap with cap/prompts)
    # =========================================================================
    pills = [
        ("+ Gemma-2", COBALT, COBALT_DARK, 0.128),
        ("+ SSM / xLSTM / RWKV", COBALT, COBALT_DARK, 0.228),
        ("+ MoE & 32B", COBALT, COBALT_DARK, 0.148),
        ("KG → model: O(256)", CHARCOAL, CHARCOAL, 0.204),
    ]
    gap = 0.012
    total_pw = sum(p[3] for p in pills) + gap * (len(pills) - 1)
    px = hx - total_pw / 2
    py = 0.146
    ph = 0.060

    pill_centers = []
    for i, (lbl, ec, tc, pw) in enumerate(pills):
        is_hub = (ec == COBALT)
        rbox(ax, px, py, pw, ph, fc="white" if is_hub else BOX_BG, ec=ec, lw=0.8, r=0.012, ls="--", z=3)
        ax.text(px + pw / 2, py + ph / 2, lbl, ha="center", va="center",
                fontsize=7.5, color=tc, fontweight="medium", zorder=4)
        ax_x = px + pw / 2
        pill_centers.append((ax_x, pw, is_hub))
        if i == 0:
            # Curve cleanly under the outlier-cap pill to bottom-left of hub
            p_arr = FancyArrowPatch(
                (ax_x + 0.025, py + ph + 0.004),
                (hx - 0.56 * rx, hy - 0.88 * ry),
                connectionstyle="arc3,rad=0.14",
                arrowstyle="-|>", color=ec, lw=0.8, ls="--", mutation_scale=7.5, zorder=2.5,
            )
            ax.add_patch(p_arr)
        elif i == 1:
            p_arr = FancyArrowPatch(
                (ax_x + 0.015, py + ph + 0.004),
                (hx - 0.15 * rx, hy - 1.03 * ry),
                connectionstyle="arc3,rad=0.05",
                arrowstyle="-|>", color=ec, lw=0.8, ls="--", mutation_scale=7.5, zorder=2.5,
            )
            ax.add_patch(p_arr)
        elif i == 2:
            p_arr = FancyArrowPatch(
                (ax_x - 0.010, py + ph + 0.004),
                (hx + 0.36 * rx, hy - 0.96 * ry),
                connectionstyle="arc3,rad=-0.08",
                arrowstyle="-|>", color=ec, lw=0.8, ls="--", mutation_scale=7.5, zorder=2.5,
            )
            ax.add_patch(p_arr)
        else:
            # Clean subtle dashed connector from KG -> model: O(256) to right recipient decode path (clear of text)
            kg_conn = FancyArrowPatch(
                (ax_x - 0.015, py + ph + 0.004),
                (dx + 0.058, arr_y - 0.012),
                connectionstyle="arc3,rad=-0.10",
                arrowstyle="-|>", color=SLATE, lw=0.85, ls="--", alpha=0.85,
                mutation_scale=7.5, zorder=2.5,
            )
            ax.add_patch(kg_conn)
        px += pw + gap

    # Disclaimer / route note with clean vertical breathing room
    ax.text(hx, 0.109,
            r"Evaluated separately: direct fit (Eq. 2), pairwise 256-D (Eq. 7), and frozen $\mathrm{Core}_{256}$ hub (Eq. 3–4)",
            ha="center", va="center", fontsize=7.5, color=SLATE)

    # =========================================================================
    # Bottom Summary Strip: 4 Aligned Equal-Width Columns
    # =========================================================================
    ax.plot([0.022, 0.978], [0.083, 0.083], color=RULE, lw=0.85, zorder=1)
    stats = [
        ("Direct (0%-Attn RNN)", "up to 56.6% flip", GRAPHITE),
        ("Hub (Gemma↔SSM)", "44.4% / 43.8%", COBALT_DARK),
        ("Double-switch (Direct)", "15/60 vs. 0/60", COBALT_DARK),
        ("Per-recip. O(256) KG", "22.6% (71% ref.)", GRAPHITE),
    ]
    col_edges = np.linspace(0.018, 0.982, 5)
    for i, (k, v, col) in enumerate(stats):
        cx = 0.5 * (col_edges[i] + col_edges[i + 1])
        if i > 0:
            ax.plot([col_edges[i], col_edges[i]], [0.014, 0.068], color=RULE, lw=0.85, zorder=1)
        ax.text(cx, 0.056, k, ha="center", va="center", fontsize=7.5, fontweight="bold", color=col)
        ax.text(cx, 0.024, v, ha="center", va="center", fontsize=7.6, color=SLATE)

    fig.savefig(OUT, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
