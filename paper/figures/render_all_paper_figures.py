#!/usr/bin/env python3
"""Render all redesigned, cohesive vector figures for the flagship manuscript.

Every number is read directly from archived evaluation summary JSONs or verified
experiment outputs. Native 1:1 print width (6.30 in), unified Swiss Minimalist
palette and DejaVu Sans typography matching Figure 1 (fig0_mechanism.pdf).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["mathtext.fontset"] = "dejavusans"
mpl.rcParams["axes.edgecolor"] = "#CBD5E1"
mpl.rcParams["axes.linewidth"] = 0.75

HERE = Path(__file__).resolve().parent


def _default_summaries_dir() -> Path:
    return HERE.parents[1] / "summaries"


def _resolve_phase_dirs(summaries_dir: Path) -> tuple[Path, Path]:
    base = summaries_dir.resolve()
    p1_candidates = [
        base / "2026-12-02" / "platos-key" / "reports",
        base / "pc01",
    ]
    pc06_candidates = [
        base / "2026-12-06" / "pc06" / "reports_pc06",
        base / "pc06",
    ]
    p1_dir = next((p for p in p1_candidates if p.is_dir()), None)
    pc06_dir = next((p for p in pc06_candidates if p.is_dir()), None)
    if p1_dir is None:
        tried = ", ".join(str(p) for p in p1_candidates)
        raise FileNotFoundError(f"Could not locate Phase 1 summary JSONs (tried: {tried})")
    if pc06_dir is None:
        tried = ", ".join(str(p) for p in pc06_candidates)
        raise FileNotFoundError(f"Could not locate Phase 6 summary JSONs (tried: {tried})")
    return p1_dir, pc06_dir


# Unified Swiss Minimalist Palette
GRAPHITE = "#18181B"
CHARCOAL = "#27272A"
SLATE = "#52525B"
MUTED = "#71717A"
CEIL_SLATE = "#64748B"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_BG = "#EFF6FF"
COBALT_BORDER = "#BFDBFE"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
AMBER = "#B45309"
TRACK = "#CBD5E1"
GRID = "#E2E8F0"
ZEBRA = "#F8FAFC"


def clean_ax(ax, grid_axis="x", tick_size=8.0):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=CHARCOAL, labelsize=tick_size, length=3, width=0.75)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def draw_ceiling_tick(ax, x_val: float, y: float, half_h: float = 0.23,
                      color: str = CEIL_SLATE, lw: float = 2.2, zorder: float = 3.5):
    """Crisp vertical ceiling marker (`|`) of exact data-row height."""
    ax.plot([x_val, x_val], [y - half_h, y + half_h], color=color, lw=lw,
            solid_capstyle="butt", zorder=zorder)


def beeswarm_offsets(xs: list[float], dx_thresh: float = 2.6, dy_step: float = 0.145) -> list[float]:
    """Deterministic non-overlapping vertical jitter for 1D strip dots."""
    order = np.argsort(xs)
    placed: list[tuple[float, float]] = []
    offsets = np.zeros(len(xs), dtype=float)
    candidates = [0.0, dy_step, -dy_step, 2 * dy_step, -2 * dy_step]
    for idx in order:
        x = xs[idx]
        chosen = 0.0
        for dy in candidates:
            if all(abs(x - px) >= dx_thresh or abs(dy - py) >= dy_step * 0.92 for px, py in placed):
                chosen = dy
                break
        offsets[idx] = chosen
        placed.append((x, chosen))
    return offsets.tolist()


# =============================================================================
# FIGURE 2: 7-Paradigm Architecture Overview + Masked Diffusion Context Control
# =============================================================================
def build_fig2_arch_universality():
    paradigms = [
        (
            "Dense Transformers\n(Llama · Mistral · Qwen)",
            CHARCOAL,
            [("M→L", 44.8, 52.4, 2.0), ("L→Q", 37.7, 41.5, 0.8),
             ("Q→L", 37.5, 53.5, 1.1), ("Q→M", 33.3, 45.8, 0.4)],
            "33–45%", "70–91%",
        ),
        (
            "GeGLU Transformer\n(Gemma-2-9B)",
            CHARCOAL,
            [("G→L", 45.4, 50.4, 2.1), ("M→G", 43.8, 49.2, 0.8), ("G→M", 41.0, 47.6, 0.8),
             ("L→G", 41.0, 49.0, 2.0), ("G→Q", 40.4, 42.4, 0.5), ("Q→G", 38.7, 49.1, 1.3)],
            "39–45%", "79–95%",
        ),
        (
            "128-Expert Sparse MoE\n(Qwen3-30B-A3B)",
            CHARCOAL,
            [("L→MoE", 46.0, 51.0, 1.3), ("M→MoE", 45.8, 51.4, 1.4), ("Q→MoE", 41.9, 50.3, 1.6),
             ("MoE→L", 33.4, 52.2, 1.9), ("MoE→M", 35.0, 48.0, 1.4), ("MoE→Q", 29.9, 41.2, 1.1)],
            "30–46%", "64–90%",
        ),
        (
            "Pure 64L SSM (0% attn)\n(Falcon-Mamba-7B)",
            COBALT,
            [("G→Ma", 55.2, 62.6, 1.7), ("L→Ma", 52.8, 61.4, 3.1), ("M→Ma", 49.0, 59.4, 1.6),
             ("Q→Ma", 43.1, 56.9, 2.0), ("Ma→L", 46.4, 58.2, 2.6), ("Ma→G", 44.6, 57.0, 1.8),
             ("Ma→Q", 37.1, 45.0, 1.0), ("Ma→M", 35.8, 46.0, 1.3)],
            "36–55%", "76–88%",
        ),
        (
            "Gated RNN (0% attn)\n(xLSTM-7B)",
            COBALT,
            [("M→xL", 52.2, 44.4, 1.1), ("Q→xL", 49.3, 49.5, 3.5), ("L→xL", 47.4, 62.0, 1.9),
             ("xL→L", 43.2, 54.8, 3.6), ("xL→Q", 32.3, 36.0, 1.1), ("xL→M", 18.8, 42.0, 1.3)],
            "19–52%", "45–118%",
        ),
        (
            "Delta-Rule RNN (0% attn)\n(RWKV-7-7.2B)",
            COBALT,
            [("M→RW", 56.6, 57.8, 0.7), ("L→RW", 54.0, 53.2, 1.2), ("Q→RW", 51.7, 57.8, 1.3),
             ("RW→Q", 37.5, 41.8, 0.7), ("RW→L", 33.4, 38.6, 5.5), ("RW→M", 30.0, 50.6, 1.3)],
            "30–57%", "59–102%",
        ),
        (
            "Masked Diffusion (bidir.)\n(LLaDA-8B-Base)",
            CRIMSON,
            [("LD→Q", 44.1, 47.0, 1.4), ("LD→L", 29.6, 42.7, 2.5), ("LD→M", 27.4, 37.8, 3.7),
             ("L→LD", 16.3, 17.4, 2.5), ("Q→LD", 13.0, 18.2, 5.2), ("M→LD", 12.1, 7.3, 2.1)],
            "12–44%", "in ≤16%*",
        ),
    ]

    fig = plt.figure(figsize=(6.30, 5.55), dpi=300)
    # Identical left & width for both panels so right-hand tables align cleanly
    ax1 = fig.add_axes([0.270, 0.445, 0.412, 0.418])
    ax2 = fig.add_axes([0.270, 0.082, 0.412, 0.198])

    # ---- Panel a: Range & Beeswarm Strip Plot ----
    clean_ax(ax1, "x", tick_size=8.0)
    y_pos = np.arange(len(paradigms))[::-1]
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    for idx, y in enumerate(y_pos):
        if idx % 2 == 1:
            ax1.axhspan(y - 0.48, y + 0.48, color=ZEBRA, zorder=0)

    ax1.axvspan(0, 6.0, color=CRIMSON_BG, alpha=0.85, zorder=0.5)
    ax1.text(3.0, 6.55, "Nulls", ha="center", va="bottom", fontsize=7.6, color=CRIMSON, fontweight="bold")
    ax1.axhline(3.5, color="#CBD5E1", ls="--", lw=0.8, zorder=1)
    ax1.axhline(0.5, color="#CBD5E1", ls="--", lw=0.8, zorder=1)

    # Tabular header (fixed-x right-hand column)
    col_x1, col_x2 = 1.35, 1.72
    ax1.text(col_x1, 6.62, "Range", transform=t1, ha="right", va="bottom",
             fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
    ax1.text(col_x2, 6.62, "% self", transform=t1, ha="right", va="bottom",
             fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
    ax1.plot([1.06, 1.72], [6.48, 6.48], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for idx, (label, col, pairs, rng_txt, self_txt) in enumerate(paradigms):
        y = y_pos[idx]
        rigids = [p[1] for p in pairs]
        selfs = [p[2] for p in pairs]
        rands = [p[3] for p in pairs]

        mean_self = float(np.mean(selfs))
        mean_rand = float(np.mean(rands))
        r_min, r_max, r_mean = min(rigids), max(rigids), float(np.mean(rigids))

        ax1.plot([mean_rand, mean_self], [y, y], color=TRACK, lw=1.8, zorder=1.8)
        ax1.plot([r_min, r_max], [y, y], color=col, lw=3.2, alpha=0.32, solid_capstyle="round", zorder=2.4)
        draw_ceiling_tick(ax1, mean_self, y, half_h=0.25, color=CEIL_SLATE, lw=2.2, zorder=3.2)
        dy_offs = beeswarm_offsets(rigids, dx_thresh=3.0, dy_step=0.148)
        ax1.scatter(rigids, y + np.array(dy_offs), s=34, color=col,
                    edgecolors="white", linewidths=0.7, zorder=4.2)
        draw_ceiling_tick(ax1, r_mean, y, half_h=0.22, color=GRAPHITE, lw=2.2, zorder=5.0)
        ax1.scatter([mean_rand], [y], s=28, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.65, zorder=4.8)

        txt_col = CRIMSON if col == CRIMSON else (COBALT_DARK if col == COBALT else CHARCOAL)
        fw = "bold" if col in (COBALT, CRIMSON) else "normal"
        ax1.text(col_x1, y, rng_txt, transform=t1, ha="right", va="center",
                 fontsize=8.0, color=txt_col, fontweight=fw, clip_on=False)
        ax1.text(col_x2, y, self_txt, transform=t1, ha="right", va="center",
                 fontsize=8.0, color=txt_col, fontweight=fw, clip_on=False)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[0] for p in paradigms], fontsize=8.1, color=GRAPHITE)
    ax1.set_xlim(-2.5, 62)
    ax1.set_xticks([0, 15, 30, 45, 60])
    ax1.set_ylim(-0.62, 6.85)
    ax1.set_xlabel("Held-out factual flip rate (%) — 42 directed pairs", fontsize=8.4, color=CHARCOAL, labelpad=4)

    fig.text(0.015, 0.962, "a  Rigid transfer across seven neural architectures (0% collapse)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    handles1 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=CHARCOAL, mec="white", mew=0.6, label="Attention / MoE"),
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=COBALT, mec="white", mew=0.6, label="0%-Attn SSM / RNN"),
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=CRIMSON, mec="white", mew=0.6, label="Masked diffusion"),
        Line2D([0], [0], ls="none", marker="|", ms=7.5, color=GRAPHITE, mew=2.0, label="Row mean"),
        Line2D([0], [0], ls="none", marker="|", ms=7.5, color=CEIL_SLATE, mew=2.0, label="Mean self-swap"),
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white", mew=0.6, label="Random null"),
    ]
    fig.legend(handles=handles1, loc="upper center", bbox_to_anchor=(0.48, 0.946), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=1.1, labelspacing=0.35)

    # ---- Panel b: Horizontal Dumbbell Drop Plot ----
    clean_ax(ax2, "x", tick_size=8.0)
    rows = [
        ("LLaDA (L28) → Qwen-7B", 44.1, 11.3, 7.0, "−32.8 pp", "p = 8.3×10⁻³²", CRIMSON),
        ("LLaDA (L28) → Mistral-7B", 27.4, 9.1, 10.2, "−18.2 pp", "p = 7.2×10⁻¹⁸", CRIMSON),
        ("LLaDA (L25) → Llama-8B", 29.6, 25.1, 25.3, "−4.5 pp", "L0 = 25.3%", SLATE),
    ]
    yb = np.arange(len(rows))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    for idx, y in enumerate(yb):
        if idx % 2 == 1:
            ax2.axhspan(y - 0.48, y + 0.48, color=ZEBRA, zorder=0)

    b_x1, b_x2 = 1.35, 1.72
    ax2.text(b_x1, 2.58, "Full → Pref.", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.text(b_x2, 2.58, "Test / L0", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.06, 1.72], [2.44, 2.44], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, full_v, pref_v, l0_v, delta_txt, note_txt, dcol) in enumerate(rows):
        y = yb[i]
        ax2.annotate(
            "", xy=(pref_v + 1.0, y), xytext=(full_v - 1.0, y),
            arrowprops=dict(arrowstyle="-|>", color=dcol, lw=1.6, mutation_scale=9.5, shrinkA=0, shrinkB=0),
            zorder=3.0,
        )
        draw_ceiling_tick(ax2, l0_v, y, half_h=0.25, color=CRIMSON, lw=2.2, zorder=3.5)
        ax2.scatter([full_v], [y], s=46, color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
        ax2.scatter([pref_v], [y], s=46, color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.6)

        mid_x = 0.5 * (full_v + pref_v)
        ax2.text(mid_x, y + 0.28, delta_txt, ha="center", va="bottom",
                 fontsize=8.0, color=dcol, fontweight="bold")

        ax2.text(b_x1, y, f"{full_v:.1f} → {pref_v:.1f}%", transform=t2, ha="right", va="center",
                 fontsize=7.9, color=CHARCOAL, clip_on=False)
        ax2.text(b_x2, y, note_txt, transform=t2, ha="right", va="center",
                 fontsize=7.9, color=dcol, fontweight="bold" if dcol == CRIMSON else "normal", clip_on=False)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.5, 50)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_ylim(-0.60, 2.86)
    ax2.set_xlabel("Held-out factual flip rate (%) at validation donor layer (L25/L28)", fontsize=8.4, color=CHARCOAL, labelpad=4)

    fig.text(0.015, 0.352, "b  Masked diffusion: stripping downstream context collapses transfer to L0",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    handles2 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=CHARCOAL, mec="white", mew=0.6, label="Full prompt (+ [MASK])"),
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=COBALT, mec="white", mew=0.6, label="Subject prefix only"),
        Line2D([0], [0], ls="none", marker="|", ms=7.5, color=CRIMSON, mew=2.1, label="Layer-0 baseline"),
    ]
    # Left-aligned cleanly over plot area, clear of right-hand tabular headers
    fig.legend(handles=handles2, loc="upper left", bbox_to_anchor=(0.015, 0.336), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=0.95)

    out = HERE / "fig_arch_universality.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3: 66-Fold Scale Ladder (0.5B -> 32B) & 128-Expert Sparse MoE
# =============================================================================
def build_fig3_scale_and_moe():
    dense_rows = [
        ("Llama-8B → Qwen-32B*", 50.7, 46.2, 37.7, 45.0, 2.9, "46.2%", "(91%)"),
        ("Llama-8B → Qwen-14B*", 49.2, 44.0, 34.0, 45.8, 2.3, "44.0%", "(89%)"),
        ("Qwen-14B → Llama-8B*", 54.8, 42.0, 36.6, 44.2, 2.0, "42.0%", "(77%)"),
        ("Qwen-32B → Llama-8B*", 49.5, 39.2, 34.4, 38.4, 2.2, "39.2%", "(79%)"),
        ("Qwen-0.5B → 32B (66×)", 48.3, 32.5, 33.2, 34.8, 1.6, "32.5%", "(67%)"),
        ("Qwen-0.5B → 14B (part.)", 52.1, 24.5, 19.7, 27.6, 1.7, "24.5%", "(47%)"),
    ]
    moe_rows = [
        ("Llama-8B → 30B-MoE*", 51.0, 46.0, 37.8, 45.4, 1.3, "46.0%", "(90%)"),
        ("Mistral-7B → 30B-MoE*", 51.4, 45.8, 39.0, 44.2, 1.4, "45.8%", "(89%)"),
        ("Qwen-7B → 30B-MoE*", 50.3, 41.9, 36.6, 39.5, 1.6, "41.9%", "(83%)"),
        ("30B-MoE → Llama-8B*", 52.2, 33.4, 25.6, 39.2, 1.9, "33.4%", "(64%)"),
    ]

    fig = plt.figure(figsize=(6.30, 4.95), dpi=300)
    ax1 = fig.add_axes([0.270, 0.458, 0.515, 0.390])
    ax2 = fig.add_axes([0.270, 0.105, 0.515, 0.252])

    fig.text(0.015, 0.958, "a  Dense scale ladder across a 66-fold parameter span (0.5B to 32B)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.386, "b  128-expert Sparse Mixture-of-Experts (Qwen3-30B-A3B, 8/128 active)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    leg_h = [
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc=CHARCOAL, mec="white", mew=0.6, label="Full-rank rigid"),
        Line2D([0], [0], ls="none", marker="s", ms=5.3, mfc=COBALT, mec="white", mew=0.6, label="Rank k=256"),
        Line2D([0], [0], ls="none", marker="^", ms=5.8, mfc="white", mec=AMBER, mew=1.4, label="Ridge-Affine"),
        Line2D([0], [0], ls="none", marker="|", ms=7.8, color=CEIL_SLATE, mew=2.2, label="Self-swap"),
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white", mew=0.6, label="Random null"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.505, 0.935), ncol=5,
               frameon=False, fontsize=7.9, handletextpad=0.3, columnspacing=0.85)

    for ax, rows, is_top in [(ax1, dense_rows, True), (ax2, moe_rows, False)]:
        clean_ax(ax, "x", tick_size=8.0)
        ys = np.arange(len(rows))[::-1]
        tf = blended_transform_factory(ax.transAxes, ax.transData)

        for i, (lbl, self_v, rig_v, k256_v, aff_v, rand_v, rig_s, pct_s) in enumerate(rows):
            y = ys[i]
            is_66x = "(66×)" in lbl
            if is_66x:
                ax.axhspan(y - 0.46, y + 0.46, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.6, zorder=0.2)
            elif i % 2 == 1:
                ax.axhspan(y - 0.46, y + 0.46, color=ZEBRA, zorder=0)

            ax.plot([rand_v, self_v], [y, y], color=TRACK, lw=2.0, zorder=1.8)
            draw_ceiling_tick(ax, self_v, y, half_h=0.25, color=CEIL_SLATE, lw=2.2, zorder=3.0)
            ax.scatter([rand_v], [y], s=32, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.0)
            ax.scatter([rig_v], [y], s=46, marker="o", color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
            ax.scatter([k256_v], [y], s=36, marker="s", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.7)
            ax.scatter([aff_v], [y], s=44, marker="^", facecolors="white", edgecolors=AMBER, linewidths=1.4, zorder=5.0)

            if "30B-MoE → Llama-8B" in lbl:
                ax.plot([rig_v, aff_v], [y + 0.21, y + 0.21], color=AMBER, lw=1.0, zorder=4.8)
                ax.text(0.5 * (rig_v + aff_v), y + 0.26, "+5.8 pp", ha="center", va="bottom",
                        fontsize=7.6, color=AMBER, fontweight="bold")

            tcol = COBALT_DARK if is_66x else CHARCOAL
            fw = "bold" if (is_66x or "→ Qwen-32B" in lbl or "→ 30B-MoE" in lbl) else "normal"
            ax.text(1.20, y, rig_s, transform=tf, ha="right", va="center",
                    fontsize=8.0, color=tcol, fontweight=fw, clip_on=False)
            ax.text(1.37, y, pct_s, transform=tf, ha="right", va="center",
                    fontsize=8.0, color=COBALT_DARK if is_66x else MUTED, fontweight=fw, clip_on=False)

        if is_top:
            ax.text(1.37, len(rows) - 0.36, "Rigid (% self)", transform=tf, ha="right", va="bottom",
                    fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
            ax.plot([1.05, 1.37], [len(rows) - 0.48, len(rows) - 0.48], transform=tf, color=GRID, lw=0.8, clip_on=False)

        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=GRAPHITE)
        ax.set_xlim(-2.5, 58)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_ylim(-0.62, len(rows) - 0.38)

    ax2.set_xlabel("Held-out factual flip rate (%) — fitted on jointly recalled training pairs",
                   fontsize=8.5, color=CHARCOAL, labelpad=5)

    out = HERE / "fig4_scale_ladder.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 4: Zero-Text Symbolic Knowledge Graph -> Live Neural Models
# =============================================================================
def build_fig4_symbolic_kg():
    causal_rows = [
        ("Llama-3.1-8B (L7)", 34.0, 26.0, 21.2, 8.2, 6.2),
        ("Mistral-7B (L9)", 30.2, 22.6, 16.0, 8.4, 5.4),
        ("Qwen2.5-7B (L12)", 21.8, 15.4, 14.8, 5.0, 1.6),
        ("Falcon-Mamba (L20, SSM)*", 32.0, 24.2, 22.6, 10.0, 3.8),
    ]
    ret_rows = [
        ("Llama-3.1-8B (L7)", 59.0, 57.5, 44.1, 6.7),
        ("Mistral-7B (L9)", 55.9, 54.5, 42.5, 6.7),
        ("Gemma-2-9B (L22, GeGLU)", 54.5, 53.6, 41.9, 6.7),
        ("Falcon-Mamba (L20, SSM)", 53.0, 52.8, 41.4, 6.7),
        ("Qwen2.5-7B (L12)", 50.0, 49.5, 39.3, 6.7),
    ]

    fig = plt.figure(figsize=(6.30, 5.85), dpi=300)
    # Generous vertical separation between Panel a x-label and Panel b title
    ax1 = fig.add_axes([0.280, 0.595, 0.435, 0.245])
    ax2 = fig.add_axes([0.280, 0.195, 0.435, 0.268])
    ax_q = fig.add_axes([0.020, 0.018, 0.960, 0.095])

    # Shared figure-level legend at top (ONE legend for both panels!)
    leg_h = [
        Line2D([0], [0], ls="none", marker="s", ms=5.5, mfc=CHARCOAL, mec="white", mew=0.6, label="RotatE rigid O(256)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc=COBALT, mec="white", mew=0.6, label="Zero-gradient SVD (Reg. A)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc="white", mec=COBALT, mew=1.6, label="Regime B (0% target rels)"),
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white", mew=0.6, label="Stratified null"),
        Line2D([0], [0], ls="none", marker="|", ms=7.8, color=CEIL_SLATE, mew=2.2, label="Neural-to-neural ref. (Panel a)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 0.988), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=0.9, labelspacing=0.38)

    # ---- Panel a: Causal flips ----
    fig.text(0.015, 0.882, "a  Zero-text Wikidata rewrites live neural completions (n = 500, 0.0–0.4% collapse)",
             fontsize=9.4, fontweight="bold", color=GRAPHITE)
    clean_ax(ax1, "x", tick_size=8.0)
    y1 = np.arange(len(causal_rows))[::-1]
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    col1, col2 = 1.32, 1.62
    ax1.axhline(0.5, color="#CBD5E1", ls="--", lw=0.8, zorder=1)
    ax1.text(col1, 3.56, "RotatE / SVD", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax1.text(col2, 3.56, "(% ref.)", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax1.plot([1.05, col2], [3.43, 3.43], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, ref_v, rot_v, svd_v, regb_v, null_v) in enumerate(causal_rows):
        y = y1[i]
        is_ssm = "Mamba" in lbl
        if is_ssm:
            ax1.axhspan(y - 0.45, y + 0.45, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.6, zorder=0.2)
        elif i % 2 == 1:
            ax1.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax1.plot([null_v, rot_v], [y, y], color=TRACK, lw=2.0, zorder=1.8)
        ax1.plot([rot_v, ref_v], [y, y], color="#94A3B8", lw=1.4, ls=":", zorder=1.8)
        draw_ceiling_tick(ax1, ref_v, y, half_h=0.25, color=CEIL_SLATE, lw=2.2, zorder=3.0)

        ax1.scatter([null_v], [y], s=32, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.0)
        ax1.scatter([regb_v], [y], s=42, marker="o", facecolors="white", edgecolors=COBALT, linewidths=1.6, zorder=4.3)
        ax1.scatter([rot_v], [y], s=40, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.5)
        ax1.scatter([svd_v], [y], s=42, marker="o", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.8)

        pct_r = 100.0 * rot_v / ref_v
        pct_s = 100.0 * svd_v / ref_v
        col = COBALT_DARK if is_ssm else CHARCOAL
        fw = "bold" if is_ssm else "normal"
        ax1.text(col1, y, f"{rot_v:.1f} / {svd_v:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=7.9, color=col, fontweight=fw, clip_on=False)
        ax1.text(col2, y, f"({pct_r:.0f} / {pct_s:.0f}%)", transform=t1, ha="right", va="center",
                 fontsize=7.9, color=COBALT_DARK if is_ssm else MUTED, fontweight=fw, clip_on=False)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in causal_rows], fontsize=8.2, color=GRAPHITE)
    ax1.set_xlim(-2.0, 38)
    ax1.set_xticks([0, 10, 20, 30])
    ax1.set_ylim(-0.60, 3.74)
    ax1.set_xlabel("Blind-test factual flip rate (%)", fontsize=8.4, color=CHARCOAL, labelpad=3)

    # ---- Panel b: Geometric retrieval R@5 ----
    fig.text(0.015, 0.498, "b  Rigid O(256) geometric retrieval across five architectures (n = 2,882)",
             fontsize=9.4, fontweight="bold", color=GRAPHITE)
    clean_ax(ax2, "x", tick_size=8.0)
    y2 = np.arange(len(ret_rows))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    ax2.text(col1, 4.56, "RotatE / SVD", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.text(col2, 4.56, "(Reg. B)", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.05, col2], [4.42, 4.42], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, rot_v, svd_v, regb_v, null_v) in enumerate(ret_rows):
        y = y2[i]
        if i % 2 == 1:
            ax2.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax2.plot([null_v, rot_v], [y, y], color=TRACK, lw=2.0, zorder=1.8)
        ax2.scatter([null_v], [y], s=32, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.0)
        ax2.scatter([regb_v], [y], s=42, marker="o", facecolors="white", edgecolors=COBALT, linewidths=1.6, zorder=4.3)
        ax2.scatter([rot_v], [y], s=40, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.5)
        ax2.scatter([svd_v], [y], s=38, marker="o", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.8)

        ax2.text(col1, y, f"{rot_v:.1f} / {svd_v:.1f}%", transform=t2, ha="right", va="center",
                 fontsize=7.9, color=CHARCOAL, clip_on=False)
        ax2.text(col2, y, f"({regb_v:.1f}%)", transform=t2, ha="right", va="center",
                 fontsize=7.9, color=MUTED, clip_on=False)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in ret_rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.5, 65)
    ax2.set_xticks([0, 15, 30, 45, 60])
    ax2.set_ylim(-0.60, 4.74)
    ax2.set_xlabel("Held-out within-relation retrieval R@5 (%)", fontsize=8.4, color=CHARCOAL, labelpad=3)

    # ---- Bottom Verbatim Stan Musial Callout Card (100% unclipped) ----
    ax_q.set_xlim(0, 1)
    ax_q.set_ylim(0, 1)
    ax_q.axis("off")
    ax_q.add_patch(FancyBboxPatch((0.0, 0.04), 1.0, 0.92,
                                  boxstyle="round,pad=0,rounding_size=0.08",
                                  facecolor=COBALT_BG, edgecolor=COBALT_BORDER, linewidth=0.9))
    ax_q.text(0.018, 0.70,
              'Verbatim SVD → pure-SSM Falcon-Mamba-7B (matches Llama)  |  "Stan Musial is a professional"',
              ha="left", va="center", fontsize=7.8, fontweight="bold", color=GRAPHITE)
    ax_q.text(0.018, 0.27,
              'Native: "baseball player who has played for"  →',
              ha="left", va="center", fontsize=7.8, color=SLATE)
    ax_q.text(0.982, 0.27,
              'Patched: "basketball player who has played for"',
              ha="right", va="center", fontsize=7.8, fontweight="bold", color=COBALT_DARK)

    out = HERE / "fig9_symbolic_kg.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 5: Matched-Pair Entity Identity Double-Switch (Mamba <-> Llama)
# =============================================================================
def build_fig5_entity_double_switch():
    fig = plt.figure(figsize=(6.30, 5.25), dpi=300)
    ax_ex = fig.add_axes([0.020, 0.880, 0.960, 0.100])
    ax1 = fig.add_axes([0.285, 0.440, 0.410, 0.340])
    ax2 = fig.add_axes([0.285, 0.082, 0.410, 0.195])

    # ---- Top Callout Strip (100% unclipped, right-aligned bold Cobalt outputs) ----
    ax_ex.set_xlim(0, 1)
    ax_ex.set_ylim(0, 1)
    ax_ex.axis("off")
    ax_ex.add_patch(FancyBboxPatch((0.0, 0.04), 1.0, 0.92,
                                   boxstyle="round,pad=0,rounding_size=0.08",
                                   facecolor=COBALT_BG, edgecolor=COBALT_BORDER, linewidth=0.9))
    ax_ex.text(0.018, 0.71,
               "Matched-pair test (same donor answer, distinct host answers; coarse categories score 0%):",
               ha="left", va="center", fontsize=7.8, fontweight="bold", color=COBALT_DARK)
    ax_ex.text(0.018, 0.27,
               'Donors: Jaws & Jurassic Park (Spielberg)  →  Host: "Psycho was released in" (1960)  →',
               ha="left", va="center", fontsize=7.8, color=GRAPHITE)
    ax_ex.text(0.982, 0.27,
               '"1975" & "1993"',
               ha="right", va="center", fontsize=7.9, fontweight="bold", color=COBALT_DARK)

    # ---- Panel a: Paired Directional Dumbbell / Dot-Plot ----
    fig.text(0.015, 0.842, "a  Zero-shot entity double-switching: Falcon-Mamba-7B ↔ Llama-3.1-8B",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    leg1 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc=COBALT, mec="white", mew=0.6, label="Mamba → Llama (n = 60)"),
        Line2D([0], [0], ls="none", marker="s", ms=5.4, mfc=CHARCOAL, mec="white", mew=0.6, label="Llama → Mamba (n = 59)"),
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white", mew=0.6, label="Controls (0%)"),
    ]
    fig.legend(handles=leg1, loc="upper left", bbox_to_anchor=(0.015, 0.826), ncol=3,
               frameon=False, fontsize=7.8, handletextpad=0.32, columnspacing=0.85)

    clean_ax(ax1, "x", tick_size=8.0)
    active_rows = [
        (6.0, "Self-swap reference", 71.7, 76.3, "71.7% (43/60)", "76.3% (45/59)", False),
        (5.0, "Full-rank rigid (zero-shot)", 25.0, 6.8, "25.0% (15/60)", "6.8% (4/59)", True),
        (4.0, "Full-rank rigid (re-centred)", 31.7, 15.3, "31.7% (19/60)", "15.3% (9/59)", False),
        (3.0, "Rank k=256 (zero-shot)", 11.7, 0.0, "11.7% (7/60)", "0.0% (0/59)", False),
    ]
    ctrl_rows = [
        (1.80, "Layer-0 embed control"),
        (1.10, "Crossed same-answer sibling"),
        (0.40, "5-seed random rotation"),
    ]
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    c1, c2 = 1.36, 1.70
    ax1.text(c1, 6.52, "M→L", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=COBALT_DARK, clip_on=False)
    ax1.text(c2, 6.52, "L→M", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=CHARCOAL, clip_on=False)
    ax1.plot([1.06, c2], [6.40, 6.40], transform=t1, color=GRID, lw=0.8, clip_on=False)

    ax1.axhline(2.38, color="#CBD5E1", ls="--", lw=0.85, zorder=1)

    for idx, (y, lbl, m2l, l2m, t_m2l, t_l2m, highlight) in enumerate(active_rows):
        if highlight:
            ax1.axhspan(y - 0.45, y + 0.45, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.65, zorder=0.2)
        elif idx % 2 == 0:
            ax1.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax1.plot([min(m2l, l2m), max(m2l, l2m)], [y, y], color="#94A3B8", lw=2.0, zorder=2.5)
        ax1.scatter([l2m], [y], s=40, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.2)
        ax1.scatter([m2l], [y], s=46, marker="o", color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.6)

        if highlight:
            ax1.text(m2l + 3.2, y, "Holm p = 1.2×10⁻⁴", ha="left", va="center",
                     fontsize=7.7, color=COBALT_DARK, fontweight="bold", zorder=5)

        ax1.text(c1, y, t_m2l, transform=t1, ha="right", va="center",
                 fontsize=7.8, color=COBALT_DARK, fontweight="bold" if highlight else "normal", clip_on=False)
        ax1.text(c2, y, t_l2m, transform=t1, ha="right", va="center",
                 fontsize=7.8, color=SLATE, clip_on=False)

    for y, lbl in ctrl_rows:
        ax1.scatter([0.0], [y], s=32, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.5)
        ax1.text(3.8, y, "0.0% both directions", ha="left", va="center", fontsize=7.6, color=CRIMSON)
        ax1.text(c1, y, "0.0% (0/60)", transform=t1, ha="right", va="center",
                 fontsize=7.8, color=CRIMSON, clip_on=False)
        ax1.text(c2, y, "0.0% (0/59)", transform=t1, ha="right", va="center",
                 fontsize=7.8, color=CRIMSON, clip_on=False)

    all_ys = [r[0] for r in active_rows] + [r[0] for r in ctrl_rows]
    all_lbls = [r[1] for r in active_rows] + [r[1] for r in ctrl_rows]
    ax1.set_yticks(all_ys)
    ax1.set_yticklabels(all_lbls, fontsize=8.1, color=GRAPHITE)
    ax1.set_xlim(-3.5, 84)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-0.15, 6.72)
    ax1.set_xlabel("Matched-pair double-switch rate (%) on identical host prompt", fontsize=8.3, color=CHARCOAL, labelpad=3)

    # ---- Panel b: Category Breakdown Cleveland Dot-Plot ----
    fig.text(0.015, 0.340, "b  Category breakdown (Mamba → Llama): elements and films drive switching",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    leg2 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc=COBALT, mec="white", mew=0.6, label="Zero-shot rigid"),
        Line2D([0], [0], ls="none", marker="o", ms=5.8, mfc="white", mec=COBALT_DARK, mew=1.6, label="Re-centred"),
        Line2D([0], [0], ls="none", marker="s", ms=5.3, mfc=CHARCOAL, mec="white", mew=0.6, label="k=256"),
        Line2D([0], [0], ls="none", marker="|", ms=7.8, color=CEIL_SLATE, mew=2.2, label="Self-swap"),
    ]
    # Cleanly left-aligned over plot area — zero collision with right tabular header!
    fig.legend(handles=leg2, loc="upper left", bbox_to_anchor=(0.015, 0.324), ncol=4,
               frameon=False, fontsize=7.8, handletextpad=0.28, columnspacing=0.80)

    clean_ax(ax2, "x", tick_size=8.0)
    cats = [
        ("Chemical elements (n=18)", 83.33, 33.33, 50.0, 5.56, "33.3% (6/18)", "83%"),
        ("Films (n=31)", 83.87, 29.03, 32.26, 19.35, "29.0% (9/31)", "84%"),
        ("Literary works (n=10)", 20.0, 0.0, 0.0, 0.0, "0.0% (0/10)", "20%"),
    ]
    yc = np.arange(len(cats))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    b1, b2 = 1.44, 1.70
    ax2.text(b1, 2.55, "Zero-shot", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.text(b2, 2.55, "Self", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.06, b2], [2.41, 2.41], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, self_v, rig_v, rc_v, k256_v, zs_s, sf_s) in enumerate(cats):
        y = yc[i]
        if i % 2 == 1:
            ax2.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax2.plot([0.0, self_v], [y, y], color=TRACK, lw=2.0, zorder=1.8)
        draw_ceiling_tick(ax2, self_v, y, half_h=0.26, color=CEIL_SLATE, lw=2.2, zorder=3.0)
        ax2.scatter([k256_v], [y], s=38, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.2)
        ax2.scatter([rc_v], [y], s=44, marker="o", facecolors="white", edgecolors=COBALT_DARK, linewidths=1.6, zorder=4.5)
        ax2.scatter([rig_v], [y], s=46, marker="o", color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.8)

        ax2.text(b1, y, zs_s, transform=t2, ha="right", va="center",
                 fontsize=7.9, color=COBALT_DARK if rig_v > 0 else MUTED,
                 fontweight="bold" if rig_v > 0 else "normal", clip_on=False)
        ax2.text(b2, y, sf_s, transform=t2, ha="right", va="center",
                 fontsize=7.9, color=SLATE, clip_on=False)

    ax2.set_yticks(yc)
    ax2.set_yticklabels([c[0] for c in cats], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-4.5, 105)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.62, 2.75)
    ax2.set_xlabel("Mamba → Llama double-switch rate (%) by category (1 company pair: 0/1)",
                   fontsize=8.3, color=CHARCOAL, labelpad=3)

    out = HERE / "fig8_slice_d_entity.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 6: Unified Depth Geometry — Observational mKNN vs Causal + Mid-Depth Closure
# =============================================================================
def build_fig6_depth_and_mknn(summaries_dir: Path):
    p1_dir, pc06_dir = _resolve_phase_dirs(summaries_dir)
    pair_specs = [
        ("mistral-7b-v03_to_llama31-8b.json", "Mistral-7B → Llama-8B", "Mistral L", "Llama L"),
        ("qwen25-7b_to_llama31-8b.json", "Qwen2.5-7B → Llama-8B", "Qwen L", "Llama L"),
        ("llama31-8b_to_qwen25-7b.json", "Llama-8B → Qwen2.5-7B", "Llama L", "Qwen L"),
    ]

    fig = plt.figure(figsize=(6.30, 6.05), dpi=300)
    gs_top = fig.add_gridspec(1, 3, left=0.100, right=0.880, top=0.870, bottom=0.705, wspace=0.33)
    gs_mid = fig.add_gridspec(1, 3, left=0.100, right=0.880, top=0.600, bottom=0.435, wspace=0.33)
    ax_c = fig.add_axes([0.100, 0.075, 0.868, 0.232])

    im_mknn = None
    im_flip = None
    for col_i, (fname, title, ylab, xlab) in enumerate(pair_specs):
        d = json.loads((p1_dir / fname).read_text())
        mgrid = d["mknn_grid"]
        fgrid = d["val_flip_grid"]
        opt_la = d["optimal_layers"]["donor_layer"]
        opt_lb = d["optimal_layers"]["recipient_layer"]
        bm_la, bm_lb = d["optimal_layers"]["best_mknn"]["layers"]

        m_d = sorted({int(k.split(":")[0]) for k in mgrid})
        m_r = sorted({int(k.split(":")[1]) for k in mgrid})
        M = np.array([[mgrid[f"{la}:{lb}"] for lb in m_r] for la in m_d])

        f_d = sorted({int(k.split(":")[0]) for k in fgrid})
        f_r = sorted({int(k.split(":")[1]) for k in fgrid})
        F = np.array([[100.0 * fgrid[f"{la}:{lb}"] for lb in f_r] for la in f_d])

        # Row 0: Observational mKNN
        ax_m = fig.add_subplot(gs_top[0, col_i])
        im_mknn = ax_m.imshow(M, cmap="RdPu", vmin=0.14, vmax=0.62, aspect="auto")
        ax_m.set_title(title, fontsize=8.3, fontweight="bold", color=GRAPHITE, pad=5)
        ax_m.set_xticks(range(0, len(m_r), 2))
        ax_m.set_xticklabels([f"{m_r[j]}" for j in range(0, len(m_r), 2)], fontsize=7.6)
        ax_m.set_yticks(range(0, len(m_d), 2))
        ax_m.set_yticklabels([f"{m_d[j]}" for j in range(0, len(m_d), 2)], fontsize=7.6)
        ax_m.set_ylabel(f"mKNN\n({ylab})" if col_i == 0 else ylab, fontsize=8.0, color=CHARCOAL)
        ax_m.set_xlabel(xlab, fontsize=7.8, color=SLATE, labelpad=2)
        ax_m.tick_params(length=2.2, width=0.65)
        if opt_la in m_d and opt_lb in m_r:
            ci, cj = m_d.index(opt_la), m_r.index(opt_lb)
            # Outer charcoal + crisp white inner halo preserving full interior for .xx
            ax_m.add_patch(Rectangle((cj - 0.54, ci - 0.54), 1.08, 1.08, fill=False, edgecolor="white", lw=1.8, zorder=4.8))
            ax_m.add_patch(Rectangle((cj - 0.52, ci - 0.52), 1.04, 1.04, fill=False, edgecolor=GRAPHITE, lw=1.2, zorder=5.2))
            ax_m.text(cj, ci, f".{int(round(M[ci, cj] * 100)):02d}", ha="center", va="center",
                      fontsize=6.8, color="white" if M[ci, cj] > 0.36 else GRAPHITE, fontweight="bold", zorder=6)
        if bm_la in m_d and bm_lb in m_r:
            bi, bj = m_d.index(bm_la), m_r.index(bm_lb)
            ax_m.add_patch(Rectangle((bj - 0.54, bi - 0.54), 1.08, 1.08, fill=False, edgecolor="white", lw=1.7, zorder=4.6))
            ax_m.add_patch(Rectangle((bj - 0.52, bi - 0.52), 1.04, 1.04, fill=False, edgecolor=CRIMSON, lw=1.2, ls="--", zorder=5.0))
            ax_m.text(bj, bi, f".{int(round(M[bi, bj] * 100)):02d}", ha="center", va="center",
                      fontsize=6.8, color="white", fontweight="bold", zorder=6)

        # Row 1: Causal flip %
        ax_f = fig.add_subplot(gs_mid[0, col_i])
        im_flip = ax_f.imshow(F, cmap="Blues", vmin=0, vmax=52, aspect="auto")
        ax_f.set_xticks(range(len(f_r)))
        ax_f.set_xticklabels([f"{x}" for x in f_r], fontsize=7.5)
        ax_f.set_yticks(range(len(f_d)))
        ax_f.set_yticklabels([f"{x}" for x in f_d], fontsize=7.5)
        ax_f.set_ylabel(f"Flip %\n({ylab})" if col_i == 0 else ylab, fontsize=8.0, color=CHARCOAL)
        ax_f.set_xlabel(xlab, fontsize=7.8, color=SLATE, labelpad=2)
        ax_f.tick_params(length=2.2, width=0.65)
        for r_i in range(F.shape[0]):
            for c_i in range(F.shape[1]):
                val = F[r_i, c_i]
                ax_f.text(c_i, r_i, f"{int(round(val))}", ha="center", va="center",
                          fontsize=7.2, color="white" if val >= 27 else GRAPHITE)
        if opt_la in f_d and opt_lb in f_r:
            ci, cj = f_d.index(opt_la), f_r.index(opt_lb)
            ax_f.add_patch(Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor="white", lw=2.3, zorder=4.8))
            ax_f.add_patch(Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor=GRAPHITE, lw=1.35, zorder=5.2))
        if bm_la in f_d and bm_lb in f_r:
            bi, bj = f_d.index(bm_la), f_r.index(bm_lb)
            ax_f.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor="white", lw=2.2, zorder=4.6))
            ax_f.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=CRIMSON, lw=1.35, ls="--", zorder=5.0))

    cax1 = fig.add_axes([0.900, 0.705, 0.016, 0.165])
    cb1 = fig.colorbar(im_mknn, cax=cax1)
    cb1.ax.tick_params(labelsize=7.5)
    cb1.set_label("mKNN", fontsize=8.0, color=CHARCOAL)

    cax2 = fig.add_axes([0.900, 0.435, 0.016, 0.165])
    cb2 = fig.colorbar(im_flip, cax=cax2)
    cb2.ax.tick_params(labelsize=7.5)
    cb2.set_label("Flip %", fontsize=8.0, color=CHARCOAL)

    leg_h = [
        Patch(facecolor="none", edgecolor=GRAPHITE, lw=1.6, label="Best causal transfer layer pair"),
        Patch(facecolor="none", edgecolor=CRIMSON, lw=1.6, ls="--", label="Peak surface mKNN (suboptimal site)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=2,
               frameon=False, fontsize=8.0, columnspacing=1.2)

    fig.text(0.015, 0.922, "a  Observational mKNN peaks late (L1+ grid), missing optimal causal sites",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.625, "b  Live causal donor-flip rate (%) across evaluated validation grids",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.326, "c  Mid-depth causal closure cliff across three architectures (53–72% depth)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    # ---- Panel c: Closure Cliff ----
    clean_ax(ax_c, "both", tick_size=8.0)
    curves = [
        ("llama31-8b", 32, "Llama-3.1-8B (32L Transformer)", CHARCOAL, "o"),
        ("gemma2-9b", 42, "Gemma-2-9B (42L GeGLU)", CEIL_SLATE, "s"),
        ("falcon-mamba-7b", 64, "Falcon-Mamba-7B (64L Pure SSM)", COBALT, "^"),
    ]
    ax_c.axvspan(53, 72, color=CRIMSON_BG, alpha=0.85, zorder=0)
    ax_c.axvline(53, color=CRIMSON, ls=":", lw=1.0, zorder=1)
    ax_c.axvline(72, color=CRIMSON, ls=":", lw=1.0, zorder=1)
    ax_c.text(62.5, 64.5, "Shared causal closure cliff\n(53–72% of model depth)", ha="center", va="center",
              fontsize=8.0, color=CRIMSON, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=CRIMSON_BORDER, lw=0.75), zorder=5)

    for mname, nlayers, label, col, mk in curves:
        d = json.loads((pc06_dir / f"eval_{mname}.json").read_text())
        grid = d["self_swap_val_grid"]
        xs = sorted(int(k) for k in grid)
        pct = [100.0 * x / nlayers for x in xs]
        ys = [100.0 * grid[str(x)] for x in xs]
        ax_c.plot(pct, ys, color=col, lw=1.75, marker=mk, ms=5.0, mec="white", mew=0.6, label=label, zorder=3)

    ax_c.set_xlim(0, 95)
    ax_c.set_ylim(-3, 74)
    ax_c.set_xlabel("Relative layer depth (% of total layers)", fontsize=8.4, color=CHARCOAL, labelpad=3)
    ax_c.set_ylabel("Validation self-swap (%)", fontsize=8.3, color=CHARCOAL)
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.06, 0.015), frameon=True,
                facecolor="white", framealpha=0.95, edgecolor=GRID,
                fontsize=7.5, borderpad=0.30, labelspacing=0.20)

    out = HERE / "fig_depth_and_mknn.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 7: Uncensored Causal Rank k_85 Across Scale (Section 5.3)
# =============================================================================
def build_fig7_rank_scaling():
    x_plot = np.array([896, 1536, 2048, 3584, 4950, 5270], dtype=float)
    full_k = np.array([118.8, 121.4, 184.7, 382.7, 299.2, 232.4])
    full_lo = np.array([85, 102, 127, 201, 236, 205], dtype=float)
    full_hi = np.array([231, 315, 245, 447, 384, 278], dtype=float)

    joint_k = np.array([132.5, 193.2, 178.2, 124.3, 236.3, 229.7])
    joint_lo = np.array([101, 124, 130, 105, 188, 183], dtype=float)
    joint_hi = np.array([205, 291, 225, 176, 385, 287], dtype=float)

    fig = plt.figure(figsize=(6.30, 3.65), dpi=300)
    # Compact top legend strip above axes -> zero overlap inside the plot!
    ax = fig.add_axes([0.125, 0.170, 0.850, 0.640])
    clean_ax(ax, "both", tick_size=8.2)

    ax.axvspan(4750, 5470, color=COBALT_BG, alpha=0.85, zorder=0)
    ax.text(4990, 540, "Fixed width (d = 5120)\n14B → 32B: no inflation\n(ratio 0.78–0.97)",
            ha="center", va="center", fontsize=7.8, color=COBALT_DARK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=COBALT_BORDER, lw=0.75), zorder=5)

    xs_line = np.linspace(750, 5480, 100)
    ax.plot(xs_line, 0.14 * xs_line, color=CRIMSON, ls=":", lw=1.55,
            label="Proportional ref. (k₈₅ = 0.14 d) — refuted", zorder=1.5)
    ax.text(3150, 625, "Proportional scaling fails\n(k₈₅/d: 15% → 4.5%)", ha="center", va="center",
            fontsize=8.0, color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=CRIMSON_BORDER, lw=0.75), zorder=5)

    ax.errorbar(x_plot, full_k, yerr=[full_k - full_lo, full_hi - full_k],
                color=CHARCOAL, lw=1.75, marker="o", ms=5.4, mec="white", mew=0.7,
                capsize=3.2, capthick=1.0, elinewidth=1.1,
                label="Dense full pool (32B/14B = 0.78)", zorder=3)
    ax.errorbar(x_plot, joint_k, yerr=[joint_k - joint_lo, joint_hi - joint_k],
                color=COBALT, lw=1.65, ls="--", marker="s", ms=5.2, mec="white", mew=0.7,
                capsize=3.2, capthick=1.0, elinewidth=1.1,
                label="Dense joint pool (32B/14B = 0.97)", zorder=3.5)

    ax.scatter([2048], [477.3], s=50, marker="D", color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
    ax.scatter([2048], [324.0], s=50, marker="D", color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.5)
    ax.annotate("30B-MoE (full: 477)", xy=(2075, 482.0), xytext=(2220, 535),
                fontsize=8.0, color=CHARCOAL, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("30B-MoE (joint: 324)", xy=(2005, 324.0), xytext=(800, 392),
                fontsize=8.0, color=COBALT_DARK, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.8))

    ax.text(4930, 404, "14B", ha="center", va="bottom", fontsize=8.2, color=CHARCOAL, fontweight="bold")
    ax.text(5285, 304, "32B", ha="center", va="bottom", fontsize=8.2, color=CHARCOAL, fontweight="bold")

    ax.set_xticks([896, 1536, 2048, 3584, 5120])
    ax.set_xticklabels(["896\n(0.5B)", "1536\n(1.5B)", "2048\n(3B / MoE)", "3584\n(7B)", "5120\n(14B / 32B)"], fontsize=8.0)
    ax.set_xlim(650, 5600)
    ax.set_ylim(0, 755)
    ax.set_xlabel("Donor residual hidden width d (uncensored causal PCA sweep up to k = 2,048)",
                  fontsize=8.5, color=CHARCOAL, labelpad=4)
    ax.set_ylabel("Effective causal rank k₈₅\n(95% bootstrap CI)", fontsize=8.5, color=CHARCOAL)

    fig.text(0.015, 0.945, "Effective core rank across scale: capacity inflation & proportional scaling refuted",
             fontsize=9.3, fontweight="bold", color=GRAPHITE)

    handles, labels = ax.get_legend_handles_labels()
    # Order: full pool, joint pool on row 1; proportional ref on row 2 (or 2-col compact top strip)
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.51, 0.922), ncol=2,
               frameon=False, fontsize=7.9, handlelength=2.0, columnspacing=1.2, labelspacing=0.25)

    out = HERE / "fig_rank_scaling.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render all vector figures for the Plato's Core flagship manuscript."
    )
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing evaluation summary JSONs (with pc01/ and pc06/ "
            "subdirectories)."
        ),
    )
    args = parser.parse_args()
    summaries_dir = args.summaries_dir if args.summaries_dir is not None else _default_summaries_dir()

    build_fig2_arch_universality()
    build_fig3_scale_and_moe()
    build_fig4_symbolic_kg()
    build_fig5_entity_double_switch()
    build_fig6_depth_and_mknn(summaries_dir)
    build_fig7_rank_scaling()


if __name__ == "__main__":
    main()
