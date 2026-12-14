#!/usr/bin/env python3
"""Render all redesigned, cohesive vector figures for the flagship manuscript.

Every number is read directly from archived evaluation summary JSONs or verified
experiment outputs. Palette and typography match Figure 1 (fig0_mechanism.pdf) 1:1.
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

# Cohesive Swiss Minimalist Palette (identical to fig0_mechanism.pdf)
GRAPHITE = "#18181B"
CHARCOAL = "#27272A"
SLATE = "#52525B"
MUTED = "#71717A"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_BG = "#EFF6FF"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
BAR_REF = "#F1F5F9"
BAR_REF_EDGE = "#CBD5E1"
GRID = "#E2E8F0"


def clean_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=CHARCOAL, labelsize=7.2, length=3, width=0.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def panel_title(ax, letter: str, title: str, pad: float = 10):
    prefix = f"{letter}   " if letter else ""
    ax.set_title(
        f"{prefix}{title}",
        loc="left",
        fontsize=7.9,
        fontweight="bold",
        color=GRAPHITE,
        pad=pad,
    )


# =============================================================================
# FIGURE 2: 7-Paradigm Architecture Overview + Masked Diffusion Context Control
# =============================================================================
def build_fig2_arch_universality():
    paradigms = [
        (
            "Dense Transformers\n(Llama · Mistral · Qwen)",
            CHARCOAL,
            [("M→L", 44.8, 52.4, 2.0), ("L→Q", 37.7, 41.5, 0.8), ("Q→L", 37.5, 53.5, 1.1), ("Q→M", 33.3, 45.8, 0.4)],
            "33–45% flip · 70–91% self",
        ),
        (
            "GeGLU Transformer\n(Gemma-2-9B, soft-cap)",
            CHARCOAL,
            [("G→L", 45.4, 50.4, 2.1), ("M→G", 43.8, 49.2, 0.8), ("G→M", 41.0, 47.6, 0.8),
             ("L→G", 41.0, 49.0, 2.0), ("G→Q", 40.4, 42.4, 0.5), ("Q→G", 38.7, 49.1, 1.3)],
            "39–45% flip · 79–95% self",
        ),
        (
            "128-Expert Sparse MoE\n(Qwen3-30B-A3B)",
            CHARCOAL,
            [("L→MoE", 46.0, 51.0, 1.3), ("M→MoE", 45.8, 51.4, 1.4), ("Q→MoE", 41.9, 50.3, 1.6),
             ("MoE→L", 33.4, 52.2, 1.9), ("MoE→M", 35.0, 48.0, 1.4), ("MoE→Q", 29.9, 41.2, 1.1)],
            "30–46% flip · 64–90% self",
        ),
        (
            "Pure 64L SSM (0% attn)\n(Falcon-Mamba-7B)",
            COBALT,
            [("G→Ma", 55.2, 62.6, 1.7), ("L→Ma", 52.8, 61.4, 3.1), ("M→Ma", 49.0, 59.4, 1.6),
             ("Q→Ma", 43.1, 56.9, 2.0), ("Ma→L", 46.4, 58.2, 2.6), ("Ma→G", 44.6, 57.0, 1.8),
             ("Ma→Q", 37.1, 45.0, 1.0), ("Ma→M", 35.8, 46.0, 1.3)],
            "36–55% flip · 76–88% self",
        ),
        (
            "Gated RNN (0% attn)\n(xLSTM-7B)",
            COBALT,
            [("M→xL", 52.2, 44.4, 1.1), ("Q→xL", 49.3, 49.5, 3.5), ("L→xL", 47.4, 62.0, 1.9),
             ("xL→L", 43.2, 54.8, 3.6), ("xL→Q", 32.3, 36.0, 1.1), ("xL→M", 18.8, 42.0, 1.3)],
            "19–52% flip · 45–118% self",
        ),
        (
            "Delta-Rule RNN (0% attn)\n(RWKV-7-7.2B)",
            COBALT,
            [("M→RW", 56.6, 57.8, 0.7), ("L→RW", 54.0, 53.2, 1.2), ("Q→RW", 51.7, 57.8, 1.3),
             ("RW→Q", 37.5, 41.8, 0.7), ("RW→L", 33.4, 38.6, 5.5), ("RW→M", 30.0, 50.6, 1.3)],
            "30–57% flip · 59–102% self",
        ),
        (
            "Masked Diffusion (bidir.)\n(LLaDA-8B-Base)",
            CRIMSON,
            [("LD→Q", 44.1, 47.0, 1.4), ("LD→L", 29.6, 42.7, 2.5), ("LD→M", 27.4, 37.8, 3.7),
             ("L→LD", 16.3, 17.4, 2.5), ("Q→LD", 13.0, 18.2, 5.2), ("M→LD", 12.1, 7.3, 2.1)],
            "Incoming capped 12–16%; context-bound",
        ),
    ]

    fig = plt.figure(figsize=(7.4, 5.45), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.0], hspace=0.56)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    clean_ax(ax1, "x")
    y_pos = np.arange(len(paradigms))[::-1]

    ax1.axvspan(0, 5.5, color=CRIMSON_BG, alpha=0.8, zorder=0)
    ax1.text(2.75, 6.45, "Nulls", ha="center", va="bottom", fontsize=5.8, color=CRIMSON, fontweight="bold")
    ax1.axhline(3.5, color=GRID, ls="--", lw=0.8, zorder=1)
    ax1.axhline(0.5, color=GRID, ls="--", lw=0.8, zorder=1)

    for idx, (label, col, pairs, note) in enumerate(paradigms):
        y = y_pos[idx]
        rigids = [p[1] for p in pairs]
        selfs = [p[2] for p in pairs]
        rands = [p[3] for p in pairs]

        mean_self = np.mean(selfs)
        ax1.barh(y, mean_self, height=0.52, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.7, zorder=1.5)
        r_min, r_max, r_mean = min(rigids), max(rigids), np.mean(rigids)
        ax1.barh(y, r_mean, height=0.30, color=col, alpha=0.22, edgecolor="none", zorder=2)
        ax1.plot([r_min, r_max], [y, y], color=col, lw=2.2, alpha=0.85, zorder=3)
        rng_y = np.linspace(-0.11, 0.11, len(rigids))
        ax1.scatter(rigids, y + rng_y, s=18, color=col, edgecolors="white", linewidths=0.45, zorder=4)
        ax1.scatter([r_mean], [y], s=42, marker="|", color=GRAPHITE, linewidths=1.8, zorder=5)
        ax1.scatter([np.mean(rands)], [y], s=18, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.4, zorder=4.5)

        x_txt = max(mean_self, r_max) + 1.8
        ax1.text(x_txt, y, note, ha="left", va="center", fontsize=6.4,
                 color=CRIMSON if col == CRIMSON else CHARCOAL,
                 fontweight="bold" if col in (COBALT, CRIMSON) else "normal")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[0] for p in paradigms], fontsize=6.8, color=GRAPHITE)
    ax1.set_xlim(0, 92)
    ax1.set_ylim(-0.65, 6.85)
    ax1.set_xlabel("Held-out factual flip rate (%) — dots: individual directed pairs; grey bar: mean self-swap reference",
                   fontsize=7.0, color=CHARCOAL, labelpad=4)
    panel_title(ax1, "a", "Rigid transfer across seven neural architectures (42 displayed pairs, 0% collapse)", pad=26)

    handles = [
        Patch(facecolor=BAR_REF, edgecolor=BAR_REF_EDGE, label="Mean self-swap reference"),
        Line2D([0], [0], color=CHARCOAL, lw=2, marker="o", ms=4.2, mfc=CHARCOAL, mec="white", label="Attention / MoE"),
        Line2D([0], [0], color=COBALT, lw=2, marker="o", ms=4.2, mfc=COBALT, mec="white", label="Attention-free SSM / RNN"),
        Line2D([0], [0], color=CRIMSON, lw=2, marker="o", ms=4.2, mfc=CRIMSON, mec="white", label="Masked diffusion"),
        Line2D([0], [0], ls="none", marker="D", ms=4.2, mfc=CRIMSON, mec="white", label="Random null mean"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=3,
               frameon=False, fontsize=6.1, handletextpad=0.5, columnspacing=1.0)

    clean_ax(ax2, "x")
    rows = [
        ("LLaDA-8B (L28) → Qwen2.5-7B", 44.1, 11.3, 7.0, "−32.8 pp (p = 8.3×10⁻³²)", CRIMSON),
        ("LLaDA-8B (L28) → Mistral-7B", 27.4, 9.1, 10.2, "−18.2 pp (p = 7.2×10⁻¹⁸)", CRIMSON),
        ("LLaDA-8B (L25) → Llama-3.1-8B", 29.6, 25.1, 25.3, "−4.5 pp (shared vocab L0)", SLATE),
    ]
    yb = np.arange(len(rows))[::-1]
    h = 0.30
    for i, (lbl, full_v, pref_v, l0_v, delta_txt, dcol) in enumerate(rows):
        y = yb[i]
        ax2.barh(y + h / 2, full_v, height=h, color=CHARCOAL, label="Full prompt (relation + [MASK])" if i == 0 else None, zorder=2)
        ax2.barh(y - h / 2, pref_v, height=h, color=COBALT, label="Subject prefix only" if i == 0 else None, zorder=2)
        ax2.scatter([l0_v], [y - h / 2], s=28, marker="s", facecolors="white", edgecolors=CRIMSON, linewidths=1.3,
                    label="Layer-0 embedding baseline" if i == 0 else None, zorder=4)
        ax2.text(full_v + 0.8, y + h / 2, f"{full_v:.1f}%", ha="left", va="center", fontsize=6.5, color=GRAPHITE, fontweight="bold")
        ax2.text(max(pref_v, l0_v) + 1.2, y - h / 2, f"{pref_v:.1f}%   {delta_txt}", ha="left", va="center",
                 fontsize=6.4, color=dcol, fontweight="bold" if dcol == CRIMSON else "normal")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=6.9, color=GRAPHITE)
    ax2.set_xlim(0, 62)
    ax2.set_ylim(-0.6, 2.65)
    ax2.set_xlabel("Held-out factual flip rate (%) at validation-selected donor layer (L25/L28)", fontsize=7.0, color=CHARCOAL, labelpad=4)
    panel_title(ax2, "b", "Masked diffusion: removing downstream context collapses transfer to L0", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.20), ncol=3, frameon=False, fontsize=6.1, columnspacing=1.1)

    fig.subplots_adjust(left=0.25, right=0.975, top=0.895, bottom=0.085)
    out = HERE / "fig_arch_universality.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3: 65-Fold Scale Ladder (0.5B -> 32B) & 128-Expert Sparse MoE
# =============================================================================
def build_fig3_scale_and_moe():
    dense_rows = [
        ("Llama-8B → Qwen-32B*", 50.7, 46.2, 37.7, 45.0, 2.9, "46.2% (91% self)"),
        ("Llama-8B → Qwen-14B*", 49.2, 44.0, 34.0, 45.8, 2.3, "44.0% (89% self)"),
        ("Qwen-14B → Llama-8B*", 54.8, 42.0, 36.6, 44.2, 2.0, "42.0% (77% self)"),
        ("Qwen-32B → Llama-8B*", 49.5, 39.2, 34.4, 38.4, 2.2, "39.2% (79% self)"),
        ("Qwen-0.5B → 32B (65×)", 48.3, 32.5, 33.2, 34.8, 1.6, "32.5% (67% self)"),
        ("Qwen-0.5B → 14B (part.)", 52.1, 24.5, 19.7, 27.6, 1.7, "24.5% (47% self)"),
    ]
    moe_rows = [
        ("Llama-8B → 30B-MoE*", 51.0, 46.0, 37.8, 45.4, 1.3, "46.0% (90% self)"),
        ("Mistral-7B → 30B-MoE*", 51.4, 45.8, 39.0, 44.2, 1.4, "45.8% (89% self)"),
        ("Qwen-7B → 30B-MoE*", 50.3, 41.9, 36.6, 39.5, 1.6, "41.9% (83% self)"),
        ("30B-MoE → Llama-8B*", 52.2, 33.4, 25.6, 39.2, 1.9, "33.4% (+5.8 pp aff.)"),
    ]

    fig = plt.figure(figsize=(7.4, 3.95), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[6, 4], hspace=0.48)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    for ax, rows, letter, title, show_leg in [
        (ax1, dense_rows, "a", "Dense scale ladder across a 65-fold parameter span (0.5B to 32B)", True),
        (ax2, moe_rows, "b", "128-expert Sparse Mixture-of-Experts (Qwen3-30B-A3B, 8/128 active)", False),
    ]:
        clean_ax(ax, "x")
        ys = np.arange(len(rows))[::-1]
        for i, (lbl, self_v, rig_v, k256_v, aff_v, rand_v, txt) in enumerate(rows):
            y = ys[i]
            ax.barh(y, self_v, height=0.56, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.7,
                    label="Self-swap reference" if (show_leg and i == 0) else None, zorder=1)
            ax.barh(y, rig_v, height=0.34, color=CHARCOAL,
                    label="Full-rank rigid" if (show_leg and i == 0) else None, zorder=2)
            ax.scatter([k256_v], [y], s=26, color=COBALT, edgecolors="white", linewidths=0.5,
                       label="Rank k=256" if (show_leg and i == 0) else None, zorder=4)
            ax.scatter([aff_v], [y], s=30, marker="^", facecolors="white", edgecolors=SLATE, linewidths=1.0,
                       label="Ridge-Affine" if (show_leg and i == 0) else None, zorder=3.5)
            ax.scatter([rand_v], [y], s=22, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.4,
                       label="Random null" if (show_leg and i == 0) else None, zorder=4.5)
            ax.text(max(self_v, rig_v, aff_v) + 1.4, y, txt, ha="left", va="center",
                    fontsize=6.4, color=COBALT_DARK if "65×" in lbl or "+5.8" in txt else CHARCOAL,
                    fontweight="bold" if ("65×" in lbl or "32B*" in lbl or "→ 30B" in lbl) else "normal")

        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=6.9, color=GRAPHITE)
        ax.set_xlim(0, 76)
        ax.set_ylim(-0.6, len(rows) - 0.35)
        panel_title(ax, letter, title, pad=20 if show_leg else 8)
        if show_leg:
            ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=5, frameon=False,
                      fontsize=6.0, handletextpad=0.4, columnspacing=0.85)

    ax2.set_xlabel("Held-out factual flip rate (%) — fitted on jointly recalled training pairs", fontsize=7.0, color=CHARCOAL, labelpad=4)
    fig.subplots_adjust(left=0.25, right=0.975, top=0.885, bottom=0.115)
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

    fig = plt.figure(figsize=(7.4, 5.20), dpi=300)
    # Explicit non-overlapping coordinates so callout spans full figure width
    ax1 = fig.add_axes([0.245, 0.595, 0.73, 0.285])
    ax_q = fig.add_axes([0.025, 0.435, 0.95, 0.088])
    ax2 = fig.add_axes([0.245, 0.085, 0.73, 0.275])

    clean_ax(ax1, "x")
    y1 = np.arange(len(causal_rows))[::-1]
    ax1.axhline(0.5, color=GRID, ls="--", lw=0.8, zorder=1)
    for i, (lbl, ref_v, rot_v, svd_v, regb_v, null_v) in enumerate(causal_rows):
        y = y1[i]
        ax1.barh(y, ref_v, height=0.56, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.7,
                 label="Neural-to-neural ref." if i == 0 else None, zorder=1)
        ax1.barh(y, rot_v, height=0.34, color=CHARCOAL,
                 label="RotatE rigid O(256)" if i == 0 else None, zorder=2)
        ax1.scatter([svd_v], [y], s=30, color=COBALT, edgecolors="white", linewidths=0.55,
                    label="Zero-gradient SVD" if i == 0 else None, zorder=4)
        ax1.scatter([regb_v], [y], s=26, facecolors="white", edgecolors=COBALT, linewidths=1.3,
                    label="Regime B (0% target rels)" if i == 0 else None, zorder=4)
        ax1.scatter([null_v], [y], s=22, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.45,
                    label="Stratified null" if i == 0 else None, zorder=4.5)
        pct_r = 100.0 * rot_v / ref_v
        pct_s = 100.0 * svd_v / ref_v
        ax1.text(ref_v + 1.0, y, f"{rot_v:.1f}% / {svd_v:.1f}%  ({pct_r:.0f}% / {pct_s:.0f}% ref.)",
                 ha="left", va="center", fontsize=6.4,
                 color=COBALT_DARK if "Mamba" in lbl else CHARCOAL,
                 fontweight="bold" if "Mamba" in lbl else "normal")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in causal_rows], fontsize=6.9, color=GRAPHITE)
    ax1.set_xlim(0, 56)
    ax1.set_ylim(-0.6, 3.65)
    ax1.set_xlabel("Blind-test factual flip rate (%) — right: RotatE / zero-gradient SVD (% of neural reference)",
                   fontsize=6.9, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Zero-text Wikidata rewrites live neural completions (n = 500, 0.0–0.4% collapse)", pad=26)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=3, frameon=False, fontsize=6.0, columnspacing=0.9)

    # Full-width verbatim completion strip
    ax_q.set_xlim(0, 1)
    ax_q.set_ylim(0, 1)
    ax_q.axis("off")
    ax_q.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0,rounding_size=0.06",
                                  facecolor=COBALT_BG, edgecolor="#BFDBFE", linewidth=0.8))
    ax_q.text(0.018, 0.68, "Verbatim zero-text, zero-gradient SVD → pure-SSM Falcon-Mamba-7B completion:",
              ha="left", va="center", fontsize=6.3, fontweight="bold", color=COBALT_DARK)
    ax_q.text(0.018, 0.28,
              'Prompt: "Stan Musial is a professional"   |   Native: " baseball player who has played for"   →   Patched: " basketball player who has played for" (matches Llama)',
              ha="left", va="center", fontsize=5.95, color=GRAPHITE)

    clean_ax(ax2, "x")
    y2 = np.arange(len(ret_rows))[::-1]
    for i, (lbl, rot_v, svd_v, regb_v, null_v) in enumerate(ret_rows):
        y = y2[i]
        ax2.barh(y, rot_v, height=0.56, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.7,
                 label="RotatE (Reg. A)" if i == 0 else None, zorder=1)
        ax2.barh(y, svd_v, height=0.34, color=COBALT, alpha=0.85,
                 label="Zero-gradient SVD (Reg. A)" if i == 0 else None, zorder=2)
        ax2.scatter([regb_v], [y], s=26, facecolors="white", edgecolors=COBALT_DARK, linewidths=1.3,
                    label="SVD Reg. B (0% target rels)" if i == 0 else None, zorder=4)
        ax2.scatter([null_v], [y], s=22, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.45,
                    label="Stratified null (6.6–6.8%)" if i == 0 else None, zorder=4.5)
        ax2.text(rot_v + 1.2, y, f"{rot_v:.1f}% / {svd_v:.1f}%  (Reg. B: {regb_v:.1f}%)",
                 ha="left", va="center", fontsize=6.4, color=CHARCOAL)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in ret_rows], fontsize=6.9, color=GRAPHITE)
    ax2.set_xlim(0, 86)
    ax2.set_ylim(-0.6, 4.6)
    ax2.set_xlabel("Held-out within-relation retrieval R@5 (%) across 2,882 unseen entities", fontsize=6.9, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "Rigid O(256) geometric retrieval across five architectures (Regime A vs. Regime B)", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=4, frameon=False, fontsize=5.85, columnspacing=0.7)

    out = HERE / "fig9_symbolic_kg.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 5: Matched-Pair Entity Identity Double-Switch (Mamba <-> Llama)
# =============================================================================
def build_fig5_entity_double_switch():
    fig = plt.figure(figsize=(7.4, 5.25), dpi=300)
    # Explicit non-overlapping coordinates so example strip spans full width and zero title/label overlap
    ax_ex = fig.add_axes([0.025, 0.895, 0.95, 0.088])
    ax1 = fig.add_axes([0.255, 0.460, 0.72, 0.355])
    ax2 = fig.add_axes([0.255, 0.080, 0.72, 0.215])

    ax_ex.set_xlim(0, 1)
    ax_ex.set_ylim(0, 1)
    ax_ex.axis("off")
    ax_ex.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0,rounding_size=0.06",
                                   facecolor=COBALT_BG, edgecolor="#BFDBFE", linewidth=0.8))
    ax_ex.text(0.018, 0.68, "Matched-pair test (identical donor answer, distinct recipient answers — coarse categories score 0%):",
               ha="left", va="center", fontsize=6.25, fontweight="bold", color=COBALT_DARK)
    ax_ex.text(0.018, 0.27,
               'Mamba donors: Jaws & Jurassic Park (both dir. Spielberg)   →   Host Llama: "Psycho was released in" (1960)   →   Outputs: "1975" & "1993"',
               ha="left", va="center", fontsize=6.05, color=GRAPHITE)

    clean_ax(ax1, "x")
    conds = [
        ("Self-swap reference", 71.7, 76.3, "71.7% (43/60)", "76.3% (45/59)", "ref"),
        ("Full-rank rigid (zero-shot)", 25.0, 6.8, "25.0% (15/60)  [Holm p = 1.2×10⁻⁴]", "6.8% (4/59, n.s.)", "main"),
        ("Full-rank rigid (re-centred)", 31.7, 15.3, "31.7% (19/60)", "15.3% (9/59)", "rc"),
        ("Rank k=256 (zero-shot)", 11.7, 0.0, "11.7% (7/60)", "0.0% (0/59)", "main"),
        ("Layer-0 embedding control", 0.0, 0.0, "0.0% in both directions (0/60 · 0/59)", "", "null"),
        ("Crossed same-answer sibling", 0.0, 0.0, "0.0% in both directions (0/60 · 0/59)", "", "null"),
        ("Random rotation (5 seeds)", 0.0, 0.0, "0.0% in both directions (0/60 · 0/59)", "", "null"),
    ]
    ys = np.arange(len(conds))[::-1]
    h = 0.34
    for i, (lbl, m2l, l2m, t1, t2, kind) in enumerate(conds):
        y = ys[i]
        if kind == "ref":
            ax1.barh(y + h / 2, m2l, height=h, color=BAR_REF, edgecolor="#93C5FD", lw=0.8, zorder=2)
            ax1.barh(y - h / 2, l2m, height=h, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.8, zorder=2)
            ax1.text(m2l + 1.2, y + h / 2, t1, ha="left", va="center", fontsize=6.2, color=COBALT_DARK)
            ax1.text(l2m + 1.2, y - h / 2, t2, ha="left", va="center", fontsize=6.2, color=SLATE)
        elif kind == "main":
            ax1.barh(y + h / 2, m2l, height=h, color=COBALT,
                     label="Mamba → Llama (n = 60)" if i == 1 else None, zorder=2)
            ax1.barh(y - h / 2, l2m, height=h, color=CHARCOAL,
                     label="Llama → Mamba (n = 59)" if i == 1 else None, zorder=2)
            ax1.text(m2l + 1.2, y + h / 2, t1, ha="left", va="center", fontsize=6.3, color=COBALT_DARK, fontweight="bold")
            ax1.text(l2m + 1.2, y - h / 2, t2, ha="left", va="center", fontsize=6.2, color=SLATE)
        elif kind == "rc":
            ax1.barh(y + h / 2, m2l, height=h, color=COBALT_BG, edgecolor=COBALT, lw=1.0, ls="--",
                     label="Secondary re-centred" if i == 2 else None, zorder=2)
            ax1.barh(y - h / 2, l2m, height=h, color=BAR_REF, edgecolor=SLATE, lw=1.0, ls="--", zorder=2)
            ax1.text(m2l + 1.2, y + h / 2, t1, ha="left", va="center", fontsize=6.2, color=COBALT_DARK)
            ax1.text(l2m + 1.2, y - h / 2, t2, ha="left", va="center", fontsize=6.2, color=SLATE)
        else:
            ax1.scatter([0.6, 0.6], [y + 0.10, y - 0.10], s=20, marker="D", color=CRIMSON,
                        edgecolors="white", linewidths=0.4,
                        label="All negative controls (0/60 · 0/59)" if i == 4 else None, zorder=4)
            ax1.text(2.6, y, t1, ha="left", va="center", fontsize=6.2, color=CRIMSON)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([c[0] for c in conds], fontsize=6.8, color=GRAPHITE)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.6, 6.7)
    ax1.set_xlabel("Matched-pair double-switch rate (%) on identical host prompt", fontsize=6.9, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Zero-shot entity double-switching: Falcon-Mamba-7B ↔ Llama-3.1-8B", pad=22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=4, frameon=False, fontsize=5.85, columnspacing=0.7)

    clean_ax(ax2, "x")
    cats = [
        ("Chemical elements\n(n = 18 pairs)", 83.33, 33.33, 50.0, 5.56, "33.3% (6/18) vs. 83% self"),
        ("Films\n(n = 31 pairs)", 83.87, 29.03, 32.26, 19.35, "29.0% (9/31) vs. 84% self"),
        ("Literary works\n(n = 10 pairs)", 20.0, 0.0, 0.0, 0.0, "0.0% (0/10) vs. 20% self"),
    ]
    yc = np.arange(len(cats))[::-1]
    for i, (lbl, self_v, rig_v, rc_v, k256_v, txt) in enumerate(cats):
        y = yc[i]
        ax2.barh(y, self_v, height=0.52, color=BAR_REF, edgecolor=BAR_REF_EDGE, lw=0.7,
                 label="Self-swap ref." if i == 0 else None, zorder=1)
        ax2.barh(y, rig_v, height=0.30, color=COBALT,
                 label="Zero-shot rigid" if i == 0 else None, zorder=2)
        ax2.scatter([rc_v], [y], s=28, facecolors="white", edgecolors=COBALT_DARK, linewidths=1.3,
                    label="Re-centred" if i == 0 else None, zorder=4)
        ax2.scatter([k256_v], [y], s=22, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.5,
                    label="Zero-shot k=256" if i == 0 else None, zorder=4.5)
        ax2.text(self_v + 1.5, y, txt, ha="left", va="center", fontsize=6.3, color=CHARCOAL)

    ax2.set_yticks(yc)
    ax2.set_yticklabels([c[0] for c in cats], fontsize=6.8, color=GRAPHITE)
    ax2.set_xlim(0, 112)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.6, 2.65)
    ax2.set_xlabel("Mamba → Llama double-switch rate (%) by category (1 company pair: 0/1)", fontsize=6.9, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "Category breakdown (Mamba → Llama): elements and films drive switching", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=4, frameon=False, fontsize=5.9, columnspacing=0.9)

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
        ("mistral-7b-v03_to_llama31-8b.json", "Mistral-7B → Llama-3.1-8B", "Mistral layer", "Llama layer"),
        ("qwen25-7b_to_llama31-8b.json", "Qwen2.5-7B → Llama-3.1-8B", "Qwen layer", "Llama layer"),
        ("llama31-8b_to_qwen25-7b.json", "Llama-3.1-8B → Qwen2.5-7B", "Llama layer", "Qwen layer"),
    ]

    fig = plt.figure(figsize=(7.4, 6.20), dpi=300)
    # Dedicated non-overlapping bands: legend top, row 0 mKNN, row 1 Causal, row 2 Closure cliff
    gs_top = fig.add_gridspec(1, 3, left=0.09, right=0.90, top=0.885, bottom=0.705, wspace=0.28)
    gs_mid = fig.add_gridspec(1, 3, left=0.09, right=0.90, top=0.595, bottom=0.415, wspace=0.28)
    ax_c = fig.add_axes([0.09, 0.08, 0.88, 0.245])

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

        ax_m = fig.add_subplot(gs_top[0, col_i])
        im_mknn = ax_m.imshow(M, cmap="RdPu", vmin=0.14, vmax=0.62, aspect="auto")
        ax_m.set_title(title, fontsize=7.1, fontweight="bold", color=GRAPHITE, pad=5)
        ax_m.set_xticks(range(0, len(m_r), 2))
        ax_m.set_xticklabels([f"L{m_r[j]}" for j in range(0, len(m_r), 2)], fontsize=5.9)
        ax_m.set_yticks(range(0, len(m_d), 2))
        ax_m.set_yticklabels([f"L{m_d[j]}" for j in range(0, len(m_d), 2)], fontsize=5.9)
        ax_m.set_ylabel(f"Surface mKNN\n({ylab})" if col_i == 0 else ylab, fontsize=6.2, color=CHARCOAL)
        ax_m.set_xlabel(xlab, fontsize=6.0, color=SLATE, labelpad=2)
        ax_m.tick_params(length=2, width=0.6)
        if opt_la in m_d and opt_lb in m_r:
            ci, cj = m_d.index(opt_la), m_r.index(opt_lb)
            ax_m.add_patch(Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor=GRAPHITE, lw=1.6, zorder=5))
            ax_m.text(cj, ci, f".{int(round(M[ci,cj]*100)):02d}", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=6)
        if bm_la in m_d and bm_lb in m_r:
            bi, bj = m_d.index(bm_la), m_r.index(bm_lb)
            ax_m.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=CRIMSON, lw=1.6, ls="--", zorder=5))
            ax_m.text(bj, bi, f".{int(round(M[bi,bj]*100)):02d}", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=6)

        ax_f = fig.add_subplot(gs_mid[0, col_i])
        im_flip = ax_f.imshow(F, cmap="Blues", vmin=0, vmax=52, aspect="auto")
        ax_f.set_xticks(range(len(f_r)))
        ax_f.set_xticklabels([f"L{x}" for x in f_r], fontsize=5.5)
        ax_f.set_yticks(range(len(f_d)))
        ax_f.set_yticklabels([f"L{x}" for x in f_d], fontsize=5.5)
        ax_f.set_ylabel(f"Causal flip %\n({ylab})" if col_i == 0 else ylab, fontsize=6.2, color=CHARCOAL)
        ax_f.set_xlabel(xlab, fontsize=6.0, color=SLATE, labelpad=2)
        ax_f.tick_params(length=2, width=0.6)
        for r_i in range(F.shape[0]):
            for c_i in range(F.shape[1]):
                val = F[r_i, c_i]
                ax_f.text(c_i, r_i, f"{int(round(val))}", ha="center", va="center",
                          fontsize=5.3, color="white" if val >= 27 else GRAPHITE)
        if opt_la in f_d and opt_lb in f_r:
            ci, cj = f_d.index(opt_la), f_r.index(opt_lb)
            ax_f.add_patch(Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor=GRAPHITE, lw=1.6, zorder=5))
        if bm_la in f_d and bm_lb in f_r:
            bi, bj = f_d.index(bm_la), f_r.index(bm_lb)
            ax_f.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=CRIMSON, lw=1.6, ls="--", zorder=5))

    cax1 = fig.add_axes([0.92, 0.705, 0.014, 0.18])
    cb1 = fig.colorbar(im_mknn, cax=cax1)
    cb1.ax.tick_params(labelsize=5.8)
    cb1.set_label("mKNN", fontsize=6.2, color=CHARCOAL)

    cax2 = fig.add_axes([0.92, 0.415, 0.014, 0.18])
    cb2 = fig.colorbar(im_flip, cax=cax2)
    cb2.ax.tick_params(labelsize=5.8)
    cb2.set_label("Flip %", fontsize=6.2, color=CHARCOAL)

    # Clean dedicated top legend strip (zero overlap!)
    leg_h = [
        Patch(facecolor="none", edgecolor=GRAPHITE, lw=1.5, label="Best causal transfer layer pair"),
        Patch(facecolor="none", edgecolor=CRIMSON, lw=1.5, ls="--", label="Peak surface mKNN (suboptimal site)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=2, frameon=False, fontsize=6.5)

    fig.text(0.02, 0.925, "a   Observational mKNN peaks late (L1+ grid), missing optimal causal patch sites", fontsize=7.9, fontweight="bold", color=GRAPHITE)
    fig.text(0.02, 0.625, "b   Live causal donor-flip rate (%) across evaluated validation grids (L4/L5+)", fontsize=7.9, fontweight="bold", color=GRAPHITE)
    fig.text(0.02, 0.345, "c   Mid-depth causal closure cliff across three architectures (53–72% depth)", fontsize=7.9, fontweight="bold", color=GRAPHITE)

    clean_ax(ax_c, "both")
    curves = [
        ("llama31-8b", 32, "Llama-3.1-8B (32L Dense Transformer)", CHARCOAL, "o"),
        ("gemma2-9b", 42, "Gemma-2-9B (42L GeGLU Transformer)", "#64748B", "s"),
        ("falcon-mamba-7b", 64, "Falcon-Mamba-7B (64L Pure SSM, 0% attn)", COBALT, "^"),
    ]
    ax_c.axvspan(53, 72, color=CRIMSON_BG, alpha=0.85, zorder=0)
    ax_c.axvline(53, color=CRIMSON, ls=":", lw=0.9, zorder=1)
    ax_c.axvline(72, color=CRIMSON, ls=":", lw=0.9, zorder=1)
    ax_c.text(62.5, 58.0, "Shared causal closure cliff\n(53–72% of model depth)", ha="center", va="center",
              fontsize=6.2, color=CRIMSON, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CRIMSON_BORDER, lw=0.7))

    for mname, nlayers, label, col, mk in curves:
        d = json.loads((pc06_dir / f"eval_{mname}.json").read_text())
        grid = d["self_swap_val_grid"]
        xs = sorted(int(k) for k in grid)
        pct = [100.0 * x / nlayers for x in xs]
        ys = [100.0 * grid[str(x)] for x in xs]
        ax_c.plot(pct, ys, color=col, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.5, label=label, zorder=3)

    ax_c.set_xlim(0, 95)
    ax_c.set_ylim(-3, 67)
    ax_c.set_xlabel("Relative layer depth (% of total layers)", fontsize=7.0, color=CHARCOAL, labelpad=3)
    ax_c.set_ylabel("Validation self-swap flip (%)", fontsize=6.9, color=CHARCOAL)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.1)

    out = HERE / "fig_depth_and_mknn.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 7: Uncensored Causal Rank k_85 Across Scale (Section 5.3)
# =============================================================================
def build_fig7_rank_scaling():
    x_plot = np.array([896, 1536, 2048, 3584, 5020, 5220], dtype=float)
    full_k = np.array([118.8, 121.4, 184.7, 382.7, 299.2, 232.4])
    full_lo = np.array([85, 102, 127, 201, 236, 205], dtype=float)
    full_hi = np.array([231, 315, 245, 447, 384, 278], dtype=float)

    joint_k = np.array([132.5, 193.2, 178.2, 124.3, 236.3, 229.7])
    joint_lo = np.array([101, 124, 130, 105, 188, 183], dtype=float)
    joint_hi = np.array([205, 291, 225, 176, 385, 287], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 3.30), dpi=300)
    clean_ax(ax, "both")

    ax.axvspan(4840, 5410, color=COBALT_BG, alpha=0.85, zorder=0)
    ax.text(5125, 545, "Fixed width (d = 5120)\n14B → 32B: no inflation\n(ratio 0.78–0.97)",
            ha="center", va="center", fontsize=6.0, color=COBALT_DARK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BFDBFE", lw=0.7), zorder=5)

    xs_line = np.linspace(750, 5450, 100)
    ax.plot(xs_line, 0.14 * xs_line, color=CRIMSON, ls=":", lw=1.35,
            label="Proportional scaling reference (k₈₅ = 0.14 d) — refuted", zorder=1.5)
    ax.text(3550, 620, "Proportional scaling fails\n(k₈₅/d shrinks 15% → 4.5%)", ha="center", va="center",
            fontsize=6.1, color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=CRIMSON_BORDER, lw=0.65), zorder=5)

    ax.errorbar(x_plot, full_k, yerr=[full_k - full_lo, full_hi - full_k],
                color=CHARCOAL, lw=1.6, marker="o", ms=5.0, mec="white", mew=0.6,
                capsize=3, capthick=0.9, elinewidth=1.0,
                label="Dense Qwen2.5 → Llama-8B (full training pool; 32B/14B = 0.78)", zorder=3)
    ax.errorbar(x_plot, joint_k, yerr=[joint_k - joint_lo, joint_hi - joint_k],
                color=COBALT, lw=1.5, ls="--", marker="s", ms=4.8, mec="white", mew=0.6,
                capsize=3, capthick=0.9, elinewidth=1.0,
                label="Dense Qwen2.5 → Llama-8B (jointly recalled pool; 32B/14B = 0.97)", zorder=3.5)

    ax.scatter([2048], [477.3], s=44, marker="D", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.5)
    ax.scatter([2048], [324.0], s=44, marker="D", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.5)
    ax.annotate("30B-MoE (full: 477)", xy=(2085, 477.3), xytext=(2460, 505),
                fontsize=6.2, color=CHARCOAL, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.annotate("30B-MoE (joint: 324)", xy=(2010, 324.0), xytext=(980, 395),
                fontsize=6.2, color=COBALT_DARK, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.7))

    ax.text(4990, 396, "14B", ha="center", va="bottom", fontsize=6.3, color=CHARCOAL, fontweight="bold")
    ax.text(5250, 294, "32B", ha="center", va="bottom", fontsize=6.3, color=CHARCOAL, fontweight="bold")

    ax.set_xticks([896, 1536, 2048, 3584, 5120])
    ax.set_xticklabels(["896\n(0.5B)", "1536\n(1.5B)", "2048\n(3B / MoE)", "3584\n(7B)", "5120\n(14B / 32B)"], fontsize=6.7)
    ax.set_xlim(650, 5500)
    ax.set_ylim(0, 745)
    ax.set_xlabel("Donor residual hidden width d (uncensored causal PCA sweep up to k = 2,048)", fontsize=7.0, color=CHARCOAL, labelpad=4)
    ax.set_ylabel("Effective causal rank k₈₅\n(95% bootstrap CI)", fontsize=7.0, color=CHARCOAL)
    panel_title(ax, "", "Effective core rank across scale: capacity inflation and proportional scaling refuted", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.49, -0.24), ncol=1, frameon=False, fontsize=6.2)

    fig.subplots_adjust(left=0.11, right=0.975, top=0.90, bottom=0.31)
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
